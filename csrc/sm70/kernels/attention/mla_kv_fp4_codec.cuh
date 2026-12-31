// SPDX-License-Identifier: Apache-2.0
// Packed 4-bit storage of the DeepSeek-V4.1 compressed KV (ONECAT_DSV41_KV_FP4 /
// ONECAT_DSV41_KV_FP4_INDEXER). Host + device, integer and fp32 arithmetic only, so the CPU unit
// test (tests/test_kv_fp4_codec.cpp) checks the source the kernels compile.
//
// Row layout (codes and scales are separate arrays, like the INT8 store):
//   latent, 512 values: 256 B E2M1 codes + 32 B E4M3 scales (one per 16 values)  = 288 B
//   index key, 128:      64 B E2M1 codes +  4 B E8M0 scales (one per 32 values)  =  68 B
//   mixed latent (ONECAT_DSV41_KV_FP4_MIXED): values 0..447 as in the latent row, the 64 RoPE values
//   448..511 as group 7 of the INT8 store: (224 B E2M1 + 64 B INT8) + (28 B E4M3 + 4 B FP32) = 320 B
// Nibble order: low nibble = even element. Code bits: s eem (OCP FP4 E2M1).
//
// The rounding rule is not repeated here: scales and grid values come from
// dsv41_kv_quant_emul.cuh, so for every finite FP16 input
//   decode(encode(x)) == FP16(quant_value(kind, x, block_scale(kind, amax)))   bit for bit.
// Non-finite inputs never reach a scale: an infinite latent saturates at +-6 * 448, an infinite
// index key at +-6 * 2^13 (finite in FP16), and a NaN takes the code of -6 (the emulation's clamp).
#pragma once

#include <cstring>

#include "dsv41_kv_quant_emul.cuh"

namespace onecat::kvfp4 {

constexpr int32_t kLatentDim = 512, kLatentGroup = 16;
constexpr int32_t kKeyDim = 128, kKeyGroup = 32;
constexpr int32_t kLatentCodeBytes = kLatentDim / 2, kLatentScaleBytes = kLatentDim / kLatentGroup;
constexpr int32_t kKeyCodeBytes = kKeyDim / 2, kKeyScaleBytes = kKeyDim / kKeyGroup;
constexpr int32_t kRopeFirst = 448, kRopeDim = kLatentDim - kRopeFirst;  // the values apply_rope rotates
constexpr int32_t kMixedFp4CodeBytes = kRopeFirst / 2, kMixedFp4ScaleBytes = kRopeFirst / kLatentGroup;
constexpr int32_t kMixedCodeBytes = kMixedFp4CodeBytes + kRopeDim, kMixedScaleBytes = kMixedFp4ScaleBytes + 4;
static_assert(kMixedCodeBytes % 16 == 0 && kMixedFp4CodeBytes % 8 == 0 && kMixedFp4ScaleBytes % 4 == 0);

KVQ_HD uint32_t f32_bits(float x) {
#if defined(__CUDA_ARCH__)
  return __float_as_uint(x);
#else
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
#endif
}

KVQ_HD float bits_f32(uint32_t u) {
#if defined(__CUDA_ARCH__)
  return __uint_as_float(u);
#else
  float x;
  std::memcpy(&x, &u, 4);
  return x;
#endif
}

/// E2M1 grid value (0, .5, 1, 1.5, 2, 3, 4, 6 with a sign, -0 kept) -> 4-bit code.
KVQ_HD uint32_t e2m1_code(float v) {
  const uint32_t u = f32_bits(v), a = u & 0x7FFFFFFFu;
  // From 1.0 up, exponent and top mantissa bit count the codes 2..7; below it only 0 and 0.5 exist.
  const uint32_t mag = (a >= 0x3F800000u) ? ((a >> 22) - 252u) : ((a != 0u) ? 1u : 0u);
  return (u >> 31 << 3) | mag;
}

/// Positive E4M3 value (from round_e4m3) -> its byte; inverse of `e4m3_value`.
KVQ_HD uint32_t e4m3_byte(float s) {
  if (s >= 0.015625f) return (f32_bits(s) >> 20) - (120u << 3);  // normal: rebias 127 -> 7
  return static_cast<uint32_t>(static_cast<int32_t>(onecat::kvq::mul_rn(s, 512.0f)));
}

/// E4M3 byte (sign 0) -> fp32, exact for normals and subnormals.
KVQ_HD float e4m3_value(uint32_t b) {
  return onecat::kvq::mul_rn(bits_f32((b & 0x7Fu) << 20), 1.329227995784916e+36f);  // 2^120
}

/// Power of two in fp32 normal range -> E8M0 byte (exponent + 127), and back.
KVQ_HD uint32_t e8m0_byte(float s) { return (f32_bits(s) >> 23) & 0xFFu; }
KVQ_HD float e8m0_value(uint32_t b) { return bits_f32((b & 0xFFu) << 23); }

KVQ_HD uint32_t scale_byte(int32_t kind, float s) {
  return kind == onecat::kvq::kFp4E4m3 ? e4m3_byte(s) : e8m0_byte(s);
}
KVQ_HD float scale_value(int32_t kind, uint32_t b) {
  return kind == onecat::kvq::kFp4E4m3 ? e4m3_value(b) : e8m0_value(b);
}

/// Byte offsets of one scale group of row `row` in the code and scale arrays.
KVQ_HD int64_t code_offset(int32_t dim, int32_t group, int64_t row, int32_t g) {
  return row * (dim / 2) + static_cast<int64_t>(g) * (group / 2);
}
KVQ_HD int64_t scale_offset(int32_t dim, int32_t group, int64_t row, int32_t g) {
  return row * (dim / group) + g;
}

/// Block scale with the non-finite guard of the packed store (finite FP16 input: the emulation's scale).
KVQ_HD float store_scale(int32_t kind, float amax) {
  if (kind == onecat::kvq::kFp4E8m0 && !(amax <= 65504.0f)) amax = 49152.0f;  // 6 * 2^13
  return onecat::kvq::block_scale(kind, amax);
}

/// One value -> code, given the block scale.
KVQ_HD uint32_t encode_value(float x, float s) {
  using namespace onecat::kvq;
  return e2m1_code(round_e2m1(clampf(div_rn(x, s), -6.0f, 6.0f)));
}

/// Encodes one block of `n` values (16 or 32) into n/8 words and one scale byte.
KVQ_HD uint32_t encode_block(int32_t kind, const float* x, int32_t n, uint32_t* words) {
  float amax = 0.0f;
  for (int32_t i = 0; i < n; ++i) amax = fmaxf(amax, fabsf(x[i]));
  const float s = store_scale(kind, amax);
  for (int32_t w = 0; w < n / 8; ++w) {
    uint32_t v = 0u;
    for (int32_t i = 0; i < 8; ++i) v |= encode_value(x[w * 8 + i], s) << (i * 4);
    words[w] = v;
  }
  return scale_byte(kind, s);
}

// ---- INT8 group of the mixed row: the arithmetic of mla_paged_latent_write_int8_kernel ----

/// FP32 scale of 64 values from their absolute maximum.
KVQ_HD float i8_group_scale(float amax) {
  return (amax > 1e-8f) ? onecat::kvq::mul_rn(amax, 1.0f / 127.0f) : 1.0f;
}
KVQ_HD float i8_group_inv_scale(float amax) {
  return (amax > 1e-8f) ? onecat::kvq::div_rn(127.0f, amax) : 0.0f;
}
/// One value -> its INT8 code as an unsigned byte.
KVQ_HD uint32_t i8_group_code(float x, float inv_scale) {
  const float p = onecat::kvq::mul_rn(x, inv_scale);
#if defined(__CUDA_ARCH__)
  const int32_t q = __float2int_rn(p);
#else
  const int32_t q = std::isnan(p) ? 0 : static_cast<int32_t>(onecat::kvq::rint_even(p));
#endif
  return static_cast<uint32_t>(q < -127 ? -127 : (q > 127 ? 127 : q)) & 0xFFu;
}

// ---- Decode: two FP16 products per value, both operands and the first product exact ----
// `spread_pair` puts two nibbles into two FP16 patterns that read as value * 2^-14 (0.5 is the
// subnormal 0x0200). Multiplying by 2^a and then by 2^b (index key) or by the E4M3 scale (latent)
// rounds at most once, in the last product, which is the emulation's single FP16 rounding.

/// Nibbles 2k and 2k+1 of `w` as two packed FP16 patterns, each value * 2^-14.
KVQ_HD uint32_t spread_pair(uint32_t w, int32_t k) {
  const uint32_t b = w >> (8 * k);
  return ((b & 0x07u) << 9) | ((b & 0x08u) << 12) | ((b & 0x70u) << 21) | ((b & 0x80u) << 24);
}

constexpr uint32_t kH16Two14 = 0x7400u;  // FP16 2^14: undoes the 2^-14 of `spread_pair`

/// FP16 bits of 2^a and 2^b with a + b = e + 14 for the E8M0 byte of scale 2^e, 0 <= a <= 14.
/// Exact for every scale the encoder emits (2^-26 .. 2^14) and for the zero block (2^-126, b = 0.0).
KVQ_HD void e8m0_split(uint32_t byte, uint32_t& h_a, uint32_t& h_b) {
  const int32_t e14 = static_cast<int32_t>(byte & 0xFFu) - 113;
  const int32_t a = e14 < 0 ? 0 : (e14 > 14 ? 14 : e14);
  const int32_t b = e14 - a;
  h_a = static_cast<uint32_t>(a + 15) << 10;
  h_b = b < -14 ? 0u : static_cast<uint32_t>(b + 15) << 10;
}

}  // namespace onecat::kvfp4
