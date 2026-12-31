// SPDX-License-Identifier: Apache-2.0
// SM70 loads of the DeepSeek-V4.1 compressed KV, per storage format: today's INT8 rows and the packed
// rows of mla_kv_fp4_codec.cuh. Ordinary global loads and register arithmetic only (no lookup
// table, no local memory). Each helper returns FP16 values in the element order the HMMA tiles expect,
// so the kernels differ between formats in these calls and nowhere else.
#pragma once

#include "../common/sm70_common.cuh"
#include "mla_kv_fp4_codec.cuh"
#include "onecat/ops_attention_mla.h"

namespace onecat::mla_detail {

/// 8 packed E2M1 codes -> 8 FP16 values * a * b (see "Decode" in mla_kv_fp4_codec.cuh).
static __device__ __forceinline__ uint4 fp4x8_to_h2x4(uint32_t w, half2 a, half2 b) {
  uint32_t o[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint32_t raw = onecat::kvfp4::spread_pair(w, k);
    const half2 h = __hmul2(__hmul2(*reinterpret_cast<const half2*>(&raw), a), b);
    o[k] = *reinterpret_cast<const uint32_t*>(&h);
  }
  return make_uint4(o[0], o[1], o[2], o[3]);
}

static __device__ __forceinline__ uint4 dequant_i8x8_to_h2x4(uint2 raw8,
                                                             float sc) {
  const int32_t w0 = static_cast<int32_t>(raw8.x),
                w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(float(int8_t(w0 & 0xFF)) * sc,
                                     float(int8_t((w0 >> 8) & 0xFF)) * sc);
  const half2 h1 = __floats2half2_rn(float(int8_t((w0 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w0 >> 24) & 0xFF)) * sc);
  const half2 h2 = __floats2half2_rn(float(int8_t(w1 & 0xFF)) * sc,
                                     float(int8_t((w1 >> 8) & 0xFF)) * sc);
  const half2 h3 = __floats2half2_rn(float(int8_t((w1 >> 16) & 0xFF)) * sc,
                                     float(int8_t((w1 >> 24) & 0xFF)) * sc);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

/// Latent values c .. c+7 of row `row` (c a multiple of 8) from 4-bit codes. Both packed latent rows have
/// 32 B of scales, so only the bytes of a code row differ.
static_assert(onecat::kvfp4::kMixedScaleBytes == onecat::kvfp4::kLatentScaleBytes);
template <int32_t kRowCodeBytes>
static __device__ __forceinline__ uint4 mla_load_latent8_fp4(const void* codes, const void* scales,
                                                             int64_t row, int c) {
  using namespace onecat::kvfp4;
  const uint32_t w = __ldg(reinterpret_cast<const uint32_t*>(
      static_cast<const uint8_t*>(codes) + row * kRowCodeBytes + (c >> 1)));
  const uint32_t sb =
      __ldg(static_cast<const uint8_t*>(scales) + row * kLatentScaleBytes + (c >> 4));
  return fp4x8_to_h2x4(w, __half2half2(__ushort_as_half(static_cast<unsigned short>(kH16Two14))),
                       __float2half2_rn(e4m3_value(sb)));
}

/// Latent values c .. c+7 of a compressed row in format `kFmt` (`codes` / `scales` as in the desc).
template <int32_t kFmt>
static __device__ __forceinline__ uint4 mla_load_latent8(const int8_t* codes, const float* scales,
                                                         int32_t row, int c) {
  if constexpr (kFmt == ONECAT_MLA_KV_FP4_E4M3_G16) {
    return mla_load_latent8_fp4<onecat::kvfp4::kLatentCodeBytes>(codes, scales, row, c);
  } else if constexpr (kFmt == ONECAT_MLA_KV_FP4_ROPE_INT8) {
    using namespace onecat::kvfp4;
    if (c < kRopeFirst) return mla_load_latent8_fp4<kMixedCodeBytes>(codes, scales, row, c);
    const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
        codes + static_cast<int64_t>(row) * kMixedCodeBytes + kMixedFp4CodeBytes + (c - kRopeFirst)));
    const float sc = __ldg(scales + static_cast<int64_t>(row) * (kMixedScaleBytes / 4) + kMixedFp4ScaleBytes / 4);
    return dequant_i8x8_to_h2x4(raw8, sc);
  } else {
    static_assert(kFmt == ONECAT_MLA_KV_INT8_G64);
    const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(
        codes + static_cast<int64_t>(row) * onecat::kvfp4::kLatentDim + c));
    const float sc = __ldg(scales + static_cast<int64_t>(row) * 8 + (c >> 6));
    return dequant_i8x8_to_h2x4(raw8, sc);
  }
}

// ---- Index key: 16 values per load, as the INT8 scorers do ----

static __device__ __forceinline__ uint4 idx_dequant_i8x8_to_h2x4(uint2 raw8, float scale) {
  const int32_t w0 = static_cast<int32_t>(raw8.x);
  const int32_t w1 = static_cast<int32_t>(raw8.y);
  const half2 h0 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>(w0 & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w0 >> 8) & 0xFF)) * scale);
  const half2 h1 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>((w0 >> 16) & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w0 >> 24) & 0xFF)) * scale);
  const half2 h2 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>(w1 & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w1 >> 8) & 0xFF)) * scale);
  const half2 h3 = __floats2half2_rn(
      static_cast<float>(static_cast<int8_t>((w1 >> 16) & 0xFF)) * scale,
      static_cast<float>(static_cast<int8_t>((w1 >> 24) & 0xFF)) * scale);
  return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                    *reinterpret_cast<const uint32_t*>(&h1),
                    *reinterpret_cast<const uint32_t*>(&h2),
                    *reinterpret_cast<const uint32_t*>(&h3));
}

// Fast zero-I2F PRMT + FP16 HADD2/HMUL2 dequant of 8 signed int8s -> 4x half2.
// Exact for all int8 in [-128, 127]: (u8 ^ 0x80) placed into FP16 1024.0 mantissa,
// minus 1152.0 (0xE480), times FP16 scale. Extreme scales fall back to FP32 path.
static __device__ __forceinline__ uint4 idx_dequant_i8x8_fast(uint2 raw8, float scale) {
  const float asc = fabsf(scale);
  if (asc >= 1e-4f && asc <= 511.75f) {
    const uint32_t u0 = raw8.x ^ 0x80808080u;
    const uint32_t u1 = raw8.y ^ 0x80808080u;
    const uint32_t exp1024 = 0x64006400u;
    uint32_t p0, p1, p2, p3;
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p0) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p1) : "r"(u0), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7170;" : "=r"(p2) : "r"(u1), "r"(exp1024));
    asm("prmt.b32 %0, %1, %2, 0x7372;" : "=r"(p3) : "r"(u1), "r"(exp1024));
    const half2 bias = __half2half2(__ushort_as_half(0xE480u));
    const half2 sc2 = __float2half2_rn(scale);
    const half2 h0 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p0), bias), sc2);
    const half2 h1 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p1), bias), sc2);
    const half2 h2 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p2), bias), sc2);
    const half2 h3 =
        __hmul2(__hadd2(*reinterpret_cast<const half2*>(&p3), bias), sc2);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
  }
  return idx_dequant_i8x8_to_h2x4(raw8, scale);
}

/// Loads key values c .. c+15 of row `ridx`: codes to `raw`, scale to `sc`. The 4-bit format fills only
/// raw.x and raw.y and keeps its E8M0 byte in the bits of `sc`.
template <bool PackedFp4>
static __device__ __forceinline__ void idx_key_load16(const int8_t* codes, const float* scales,
                                                      int64_t ridx, int c, uint4& raw, float& sc) {
  if constexpr (PackedFp4) {
    using namespace onecat::kvfp4;
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(codes + ridx * kKeyCodeBytes + (c >> 1)));
    raw = make_uint4(w.x, w.y, 0u, 0u);
    sc = __uint_as_float(
        __ldg(reinterpret_cast<const uint8_t*>(scales) + ridx * kKeyScaleBytes + (c >> 5)));
  } else {
    raw = __ldg(reinterpret_cast<const uint4*>(codes + ridx * 128 + c));
    sc = __ldg(scales + ridx * 2 + (c >> 6));
  }
}

/// Values 8 * half .. 8 * half + 7 of an `idx_key_load16` as FP16.
template <bool PackedFp4>
static __device__ __forceinline__ uint4 idx_key_decode8(const uint4& raw, float sc, int half) {
  if constexpr (PackedFp4) {
    uint32_t ha, hb;
    onecat::kvfp4::e8m0_split(__float_as_uint(sc), ha, hb);
    return fp4x8_to_h2x4(half ? raw.y : raw.x,
                         __half2half2(__ushort_as_half(static_cast<unsigned short>(ha))),
                         __half2half2(__ushort_as_half(static_cast<unsigned short>(hb))));
  } else {
    return idx_dequant_i8x8_fast(half ? make_uint2(raw.z, raw.w) : make_uint2(raw.x, raw.y), sc);
  }
}

}  // namespace onecat::mla_detail
