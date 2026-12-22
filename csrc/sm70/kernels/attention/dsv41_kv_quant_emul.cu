// SPDX-License-Identifier: Apache-2.0
// DeepSeek-V4.1 KV format emulation (ONECAT_DSV41_KV_FP4_EMUL, test T1): in-place FP16 rounding onto
// the official FP4 / FP8 grids (dsv41_kv_quant_emul.cuh). One thread per block of 16 or 32 values.
// Row mode: x is [rows, dim]. Ring mode (ring_len > 0): rows are tokens, and token t's row is
// x[(state_slots[token_to_seq[t]] * ring_len + positions[t] % ring_len) * dim], skipped exactly
// where mla_ring_prep_fp16_kernel skips its direct ring write (pos < 0, seq < 0, slot < 0).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "../common/sm70_common.cuh"
#include "dsv41_kv_quant_emul.cuh"

namespace {

using namespace onecat::kvq;

__global__ __launch_bounds__(128) void dsv41_kv_quant_emul_kernel(
    __half* __restrict__ x, const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ state_slots, const int32_t* __restrict__ positions,
    int32_t rows, int32_t dim, int32_t block, int32_t kind, int32_t ring_len) {
  const int32_t nblk = dim / block;
  const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (gid >= static_cast<int64_t>(rows) * nblk) return;
  const int32_t row = static_cast<int32_t>(gid / nblk), b = static_cast<int32_t>(gid % nblk);
  int64_t base = static_cast<int64_t>(row) * dim;
  if (ring_len > 0) {
    const int32_t pos = __ldg(positions + row);
    if (pos < 0) return;
    const int32_t seq = __ldg(token_to_seq + row);
    if (seq < 0) return;
    const int32_t slot = __ldg(state_slots + seq);
    if (slot < 0) return;
    base = (static_cast<int64_t>(slot) * ring_len + (pos % ring_len)) * dim;
  }
  __half* p = x + base + static_cast<int64_t>(b) * block;
  float amax = 0.0f;
  for (int32_t i = 0; i < block; ++i) amax = fmaxf(amax, fabsf(__half2float(p[i])));
  const float s = block_scale(kind, amax);
  for (int32_t i = 0; i < block; ++i) p[i] = __float2half_rn(quant_value(kind, __half2float(p[i]), s));
}

}  // namespace

OnecatStatus onecat_dsv41_kv_quant_emul_fp16(const OnecatKvQuantEmulDesc* desc,
                                             OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_dsv41_kv_quant_emul_fp16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->rows <= 0) return ONECAT_OK;
  const bool ring = desc->ring_len > 0;
  if (!desc->x_fp16 || desc->dim <= 0 || (desc->block != 16 && desc->block != 32) ||
      (desc->dim % desc->block) != 0 || desc->kind < kFp4E4m3 || desc->kind > kFp8E8m0 ||
      desc->ring_len < 0 ||
      (ring && (!desc->token_to_seq || !desc->state_slots || !desc->positions))) {
    onecat::detail::set_last_error("onecat_dsv41_kv_quant_emul_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_dsv41_kv_quant_emul_fp16");
  const int64_t work = static_cast<int64_t>(desc->rows) * (desc->dim / desc->block);
  const unsigned int grid = static_cast<unsigned int>((work + 127) / 128);
  dsv41_kv_quant_emul_kernel<<<grid, 128, 0, onecat::detail::unwrap_stream(stream)>>>(
      static_cast<__half*>(desc->x_fp16), desc->token_to_seq, desc->state_slots,
      desc->positions, desc->rows, desc->dim, desc->block, desc->kind, desc->ring_len);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_dsv41_kv_quant_emul_fp16");
}
