// SPDX-License-Identifier: Apache-2.0
// Packed paged write of the DeepSeek-V4.1 compressed KV (latent: E2M1 + E4M3 per 16; index key: E2M1 +
// E8M0 per 32; mixed latent: E2M1 + E4M3 per 16 with the 64 RoPE values in INT8), straight from the FP16
// rows after RoPE: a value is rounded once.
// Same block table, ratio, dummy-block and token rules as mla_paged_latent_write_int8_kernel.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_dcp_int8_common.cuh"
#include "mla_kv_fp4_codec.cuh"

namespace {

using namespace onecat::mla_detail;
using namespace onecat::kvfp4;

/// Loads one scale group of FP16 values and returns its absolute maximum.
template <int32_t kGroup>
__device__ __forceinline__ float load_group(const uint4* src, uint4 (&v)[kGroup / 8]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < kGroup / 8; ++i) {
    v[i] = __ldg(src + i);
    const uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[k]));
      amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  return amax;
}

/// Packs a loaded group into kGroup / 8 words of E2M1 codes.
template <int32_t kGroup>
__device__ __forceinline__ void store_group(const uint4 (&v)[kGroup / 8], float s, uint32_t* dst) {
#pragma unroll
  for (int i = 0; i < kGroup / 8; ++i) {
    const uint32_t w[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
    uint32_t packed = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __half22float2(*reinterpret_cast<const half2*>(&w[k]));
      packed |= encode_value(f.x, s) << (k * 8) | encode_value(f.y, s) << (k * 8 + 4);
    }
    dst[i] = packed;
  }
}

/// One thread per scale group.
template <int32_t kKind, int32_t kDim, int32_t kGroup>
__global__ __launch_bounds__(32) void mla_paged_latent_write_fp4_kernel(
    const __half* __restrict__ src_fp16, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x), g = static_cast<int32_t>(threadIdx.x);
  if (tok >= num_tokens || g >= kDim / kGroup) return;
  const int32_t pos = __ldg(positions + tok);
  if (pos < 0 || ((pos + 1) % ratio != 0)) return;
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = pos / block_size;
  if (lb >= max_blocks_per_seq) return;
  const int32_t vb = __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = mla_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                          virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return;
  const int64_t row = static_cast<int64_t>(pb) * (block_size / ratio) + (pos % block_size) / ratio;
  uint4 v[kGroup / 8];
  const float amax = load_group<kGroup>(
      reinterpret_cast<const uint4*>(src_fp16 + static_cast<int64_t>(tok) * kDim + g * kGroup), v);
  const float s = store_scale(kKind, amax);
  store_group<kGroup>(v, s, reinterpret_cast<uint32_t*>(codes + code_offset(kDim, kGroup, row, g)));
  scales[scale_offset(kDim, kGroup, row, g)] = static_cast<uint8_t>(scale_byte(kKind, s));
}

/// Mixed latent row. Warp 0: one lane per FP4 scale group. Warp 1: the 64 RoPE values, two per lane, with
/// the arithmetic of the INT8 write.
__global__ __launch_bounds__(64) void mla_paged_latent_write_fp4_rope_int8_kernel(
    const __half* __restrict__ src_fp16, uint8_t* __restrict__ codes,
    uint8_t* __restrict__ scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq, const int32_t* __restrict__ positions,
    int32_t num_tokens, int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block) {
  const int32_t tok = static_cast<int32_t>(blockIdx.x), lane = static_cast<int32_t>(threadIdx.x & 31u);
  if (tok >= num_tokens) return;
  const int32_t pos = __ldg(positions + tok);
  if (pos < 0 || ((pos + 1) % ratio != 0)) return;
  const int32_t seq = __ldg(token_to_seq + tok);
  if (seq < 0) return;
  const int32_t lb = pos / block_size;
  if (lb >= max_blocks_per_seq) return;
  const int32_t vb = __ldg(block_table + static_cast<int64_t>(seq) * max_blocks_per_seq + lb);
  const int32_t pb = mla_dcp_filter_block(vb, dcp_mask, dcp_shift, dcp_rank,
                                          virtual_dummy_block, phys_dummy_block);
  if (pb < 0) return;
  const int64_t row = static_cast<int64_t>(pb) * (block_size / ratio) + (pos % block_size) / ratio;
  const __half* src = src_fp16 + static_cast<int64_t>(tok) * kLatentDim;
  uint8_t* code_row = codes + row * kMixedCodeBytes;
  uint8_t* scale_row = scales + row * kMixedScaleBytes;
  if (threadIdx.x < 32u) {
    if (lane >= kMixedFp4ScaleBytes) return;
    uint4 v[kLatentGroup / 8];
    const float amax = load_group<kLatentGroup>(reinterpret_cast<const uint4*>(src + lane * kLatentGroup), v);
    const float s = store_scale(onecat::kvq::kFp4E4m3, amax);
    store_group<kLatentGroup>(v, s, reinterpret_cast<uint32_t*>(code_row + lane * (kLatentGroup / 2)));
    scale_row[lane] = static_cast<uint8_t>(scale_byte(onecat::kvq::kFp4E4m3, s));
    return;
  }
  const float2 f = __half22float2(__ldg(reinterpret_cast<const half2*>(src + kRopeFirst) + lane));
  float amax = fmaxf(fabsf(f.x), fabsf(f.y));
#pragma unroll
  for (int delta = 16; delta > 0; delta >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, delta));
  const float inv = i8_group_inv_scale(amax);
  reinterpret_cast<uint16_t*>(code_row + kMixedFp4CodeBytes)[lane] =
      static_cast<uint16_t>(i8_group_code(f.x, inv) | i8_group_code(f.y, inv) << 8);
  if (lane == 0) *reinterpret_cast<float*>(scale_row + kMixedFp4ScaleBytes) = i8_group_scale(amax);
}

}  // namespace

namespace onecat::mla_detail {

OnecatStatus launch_mla_paged_latent_write_fp4(const OnecatPagedLatentInt8WriteDesc* desc,
                                               int32_t dcp_size, cudaStream_t cu_stream) {
  const auto launch = [&](auto fn, unsigned int threads) {
    fn<<<static_cast<unsigned int>(desc->num_tokens), threads, 0, cu_stream>>>(
        static_cast<const __half*>(desc->src_fp16), static_cast<uint8_t*>(desc->kv_cache_i8),
        reinterpret_cast<uint8_t*>(desc->kv_scales_fp32), desc->block_table, desc->token_to_seq,
        desc->positions, desc->num_tokens, desc->max_blocks_per_seq, desc->block_size, desc->ratio,
        dcp_size - 1, mla_dcp_pow2_shift(dcp_size), desc->dcp_rank, desc->virtual_dummy_block,
        desc->phys_dummy_block);
  };
  if (desc->kv_format == ONECAT_MLA_KV_FP4_E4M3_G16 && desc->dim == kLatentDim) {
    launch(mla_paged_latent_write_fp4_kernel<onecat::kvq::kFp4E4m3, kLatentDim, kLatentGroup>,
           kLatentScaleBytes);
  } else if (desc->kv_format == ONECAT_MLA_KV_FP4_ROPE_INT8 && desc->dim == kLatentDim) {
    launch(mla_paged_latent_write_fp4_rope_int8_kernel, 64);
  } else if (desc->kv_format == ONECAT_MLA_KV_FP4_E8M0_G32 && desc->dim == kKeyDim) {
    launch(mla_paged_latent_write_fp4_kernel<onecat::kvq::kFp4E8m0, kKeyDim, kKeyGroup>,
           kKeyScaleBytes);
  } else {
    onecat::detail::set_last_error(
        "onecat_attn_paged_latent_write_int8: packed formats need dim 512 (latent) or 128 (index key)");
    return ONECAT_ERR_INVALID_ARG;
  }
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_paged_latent_write_int8(packed)");
}

}  // namespace onecat::mla_detail
