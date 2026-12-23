// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 KV format emulation (ONECAT_DSV41_KV_FP4_EMUL, test T1): rounds FP16 values onto the
// grids the official inference code stores, then hands them back as FP16. Rounding only; the cache
// layout and every reader stay as they are. Host + device, so the CPU unit test checks this source.
//
// The arithmetic follows W10's oracle (quality/tools/ref/kernel_cpu.py: fake_fp4, fake_fp8, round_e4m3,
// round_e2m1, pow2_ceil_scale), which mirrors the official tilelang kernels (inference/kernel.py):
//   kind 0  FP4 E2M1, one E4M3 scale per block:  amax >= 6*2^-9, s = E4M3(amax / 6)          (latent, block 16)
//   kind 1  FP4 E2M1, one E8M0 scale per block:  amax >= 6*2^-126, s = 2^ceil(log2(amax*(1/6))) (index k/q, 32)
//   kind 2  FP8 E4M3, one E8M0 scale per block:  amax >= 1e-4, s = 2^ceil(log2(amax*(1/448)))   (window KV, 32)
//   y = grid(clamp(x / s, -max, max)) * s in fp32, then FP16 round-to-nearest-even.
// E4M3 here saturates at +-448 like torch's float8_e4m3fn cast; E2M1 ties go to the even code.
// Divisions and products use explicit _rn intrinsics on the device, so no FMA contraction or
// approximate division can change a bit against the host build. Never compile with fast math.
#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__)
#define KVQ_HD __host__ __device__ __forceinline__
#else
#define KVQ_HD inline
#endif

namespace onecat::kvq {

enum Kind : int32_t { kFp4E4m3 = 0, kFp4E8m0 = 1, kFp8E8m0 = 2 };

KVQ_HD float div_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}

KVQ_HD float mul_rn(float a, float b) {
#if defined(__CUDA_ARCH__)
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}

KVQ_HD float rint_even(float a) {
#if defined(__CUDA_ARCH__)
  return rintf(a);
#else
  return std::nearbyint(a);  // default rounding mode: to nearest, ties to even
#endif
}

/// 2^ceil(log2(amax * max_inv)), the product rounded to fp32 first (kernel_cpu.pow2_ceil_scale).
KVQ_HD float pow2_ceil_scale(float amax, float max_inv) {
  const float v = mul_rn(amax, max_inv);
  int e = 0;
  const float m = frexpf(v, &e);  // v = m * 2^e, m in [0.5, 1)
  if (m == 0.5f) e -= 1;
  return ldexpf(1.0f, e);
}

/// fp32 -> nearest E4M3FN (ties to even, subnormals down to 2^-9, saturating at +-448) -> fp32.
KVQ_HD float round_e4m3(float x) {
  const float a = fabsf(x);
  if (a == 0.0f) return x;
  if (a >= 448.0f) return copysignf(448.0f, x);
  int e = 0;
  frexpf(a, &e);  // a in [2^(e-1), 2^e)
  int ex = e - 1;
  if (ex < -6) ex = -6;  // below the smallest normal (2^-6) the step stays 2^-9
  const int sh = ex - 3;  // 3 mantissa bits
  float r = ldexpf(rint_even(ldexpf(a, -sh)), sh);
  if (r > 448.0f) r = 448.0f;
  return copysignf(r, x);
}

/// |x| already clamped to [0, 6] -> nearest E2M1 value with kernel_cpu's tie rule, sign kept.
KVQ_HD float round_e2m1(float x) {
  const float a = fabsf(x);
  // midpoints 0.25 0.75 1.25 1.75 2.5 3.5 5.0; a tie goes to the even code (upper for 0.75, 1.75, 3.5)
  float v;
  if (a < 0.25f) v = 0.0f;
  else if (a == 0.25f) v = 0.0f;
  else if (a < 0.75f) v = 0.5f;
  else if (a == 0.75f) v = 1.0f;
  else if (a < 1.25f) v = 1.0f;
  else if (a == 1.25f) v = 1.0f;
  else if (a < 1.75f) v = 1.5f;
  else if (a == 1.75f) v = 2.0f;
  else if (a < 2.5f) v = 2.0f;
  else if (a == 2.5f) v = 2.0f;
  else if (a < 3.5f) v = 3.0f;
  else if (a == 3.5f) v = 4.0f;
  else if (a < 5.0f) v = 4.0f;
  else if (a == 5.0f) v = 4.0f;
  else v = 6.0f;
  return copysignf(v, x);
}

KVQ_HD float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }

/// Scale of one block from its absolute maximum.
KVQ_HD float block_scale(int32_t kind, float amax) {
  if (kind == kFp4E4m3) {
    amax = fmaxf(amax, 0.01171875f);  // 6 * 2^-9
    return round_e4m3(div_rn(amax, 6.0f));
  }
  if (kind == kFp4E8m0) {
    amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);  // 6 * 2^-126
    return pow2_ceil_scale(amax, static_cast<float>(1.0 / 6.0));
  }
  amax = fmaxf(amax, static_cast<float>(1e-4));
  return pow2_ceil_scale(amax, static_cast<float>(1.0 / 448.0));
}

/// One value of a block with scale `s`, in fp32 (exact: grid value times scale).
KVQ_HD float quant_value(int32_t kind, float x, float s) {
  if (kind == kFp8E8m0) return mul_rn(round_e4m3(clampf(div_rn(x, s), -448.0f, 448.0f)), s);
  return mul_rn(round_e2m1(clampf(div_rn(x, s), -6.0f, 6.0f)), s);
}

}  // namespace onecat::kvq
