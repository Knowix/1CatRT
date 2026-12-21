// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: DeepSeek-V4.1 Engram GGUF Q5_K 176B Row Decode
// (rows read in place from the Engram .gguf). Zero getenv, lmem == 0.

#include "mla_common.cuh"

namespace {

// One GGML block_q5_K per Engram row (256 values, 176 bytes): fp16 d, fp16 dmin,
// scales[12] (6-bit scale / min pairs, ggml get_scale_min_k4), qh[32] (the 5th bits),
// qs[128] (the low nibbles). Value i of sub-block ib = i / 32 (lane l = i % 32) is
// d * sc[ib] * q - dmin * m[ib], q = nibble (low for even ib, high for odd ib, of
// qs[32 * (ib / 2) + l]) | bit ib of qh[l] << 4 -- ggml dequantize_row_q5_K's value
// order and FP32 expression. d * sc and (d * sc) * q are exact in FP32 (<= 22
// significant bits), so only the subtraction rounds; _rn intrinsics keep it unfused.
__global__ __launch_bounds__(256, 4) void v41_engram_decode_rows_q5k_fp16_kernel(
    const uint8_t* __restrict__ raw_rows, __half* __restrict__ out_fp16,
    int32_t num_rows) {
  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int32_t i = static_cast<int32_t>(threadIdx.x);
  if (row >= num_rows) {
    return;
  }
  const uint8_t* blk = raw_rows + static_cast<int64_t>(row) * 176;
  const int32_t ib = i >> 5;
  const int32_t l = i & 31;
  const uint8_t* sc = blk + 4;
  uint32_t s;
  uint32_t m;
  if (ib < 4) {
    s = __ldg(sc + ib) & 63u;
    m = __ldg(sc + ib + 4) & 63u;
  } else {
    s = (__ldg(sc + ib + 4) & 0xFu) | ((__ldg(sc + ib - 4) >> 6) << 4);
    m = (__ldg(sc + ib + 4) >> 4) | ((__ldg(sc + ib) >> 6) << 4);
  }
  const unsigned short d_bits = static_cast<unsigned short>(
      static_cast<uint32_t>(__ldg(blk)) | (static_cast<uint32_t>(__ldg(blk + 1)) << 8));
  const unsigned short dmin_bits = static_cast<unsigned short>(
      static_cast<uint32_t>(__ldg(blk + 2)) | (static_cast<uint32_t>(__ldg(blk + 3)) << 8));
  const float d = __half2float(__ushort_as_half(d_bits));
  const float dmin = __half2float(__ushort_as_half(dmin_bits));
  const float d1 = __fmul_rn(d, static_cast<float>(s));
  const float m1 = __fmul_rn(dmin, static_cast<float>(m));
  const uint32_t ql = __ldg(blk + 48 + 32 * (ib >> 1) + l);
  const uint32_t q = ((ib & 1) ? (ql >> 4) : (ql & 0xFu)) |
                     (((static_cast<uint32_t>(__ldg(blk + 16 + l)) >> ib) & 1u) << 4);
  const float v = __fsub_rn(__fmul_rn(d1, static_cast<float>(q)), m1);
  out_fp16[static_cast<int64_t>(row) * 256 + i] = __float2half_rn(v);
}

}  // namespace

OnecatStatus onecat_ngram_embed_decode_rows_q5k_fp16(const uint8_t* raw_rows,
                                                     void* out_fp16,
                                                     int32_t num_rows,
                                                     OnecatStream stream) {
  if (num_rows <= 0) {
    return ONECAT_OK;
  }
  if (!raw_rows || !out_fp16) {
    onecat::detail::set_last_error(
        "onecat_ngram_embed_decode_rows_q5k_fp16: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_ngram_embed_decode_rows_q5k_fp16");
  }
  v41_engram_decode_rows_q5k_fp16_kernel<<<
      static_cast<unsigned int>(num_rows), 256, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      raw_rows, static_cast<__half*>(out_fp16), num_rows);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_ngram_embed_decode_rows_q5k_fp16");
}
