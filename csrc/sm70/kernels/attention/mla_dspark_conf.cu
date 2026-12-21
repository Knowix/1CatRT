// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-spec — DSpark5 Markov step with the drafter's top-1 probability
// (ONECAT_DSV41_SPEC_CONF). Same argmax and tie-break as the Markov kernels in
// mla_dspark_engram.cu (which are unchanged); adds an online-softmax sum of exp per sequence and
// a pick that writes 1 / sum_r(sum_exp_r * exp(val_r - best)). Zero getenv, lmem == 0.

#include "mla_common.cuh"

namespace {

// Copy of v41_markov_step_block_argmax_kernel (mla_dspark_engram.cu) with the same argmax and
// tie-break, plus the sum of exp(score - block max) per block in `block_sums` (online softmax on
// lane 0). LSE stays a template constant so the code reads like the original.
template <int B_MAX, bool LSE = true>
__global__ __launch_bounds__(256, (B_MAX <= 2) ? 4 : 2) void
v41_markov_step_block_argmax_lse_kernel(
    const __half* __restrict__ base_logits_fp16,
    const __half* __restrict__ markov_embed_fp16,
    const uint16_t* __restrict__ markov_head_bf16,
    const int32_t* __restrict__ prev_tokens, float* __restrict__ block_vals,
    int32_t* __restrict__ block_ids, int32_t num_seqs, int32_t block_size,
    int32_t step, int32_t local_vocab, int32_t full_vocab,
    int32_t vocab_start, float* __restrict__ block_sums) {
  // Stride-9 per 8-float lane group (32 * 9 = 288 floats) eliminates 8-way
  // SMEM bank conflicts on lane * 9 + j reads since gcd(9, 32) == 1.
  __shared__ float s_emb[B_MAX][32 * 9];
  __shared__ float s_wval[B_MAX][8];
  __shared__ int32_t s_wid[B_MAX][8];
  __shared__ float s_wsum[LSE ? B_MAX : 1][LSE ? 8 : 1];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int emb_store_idx = tid + (tid >> 3);  // (tid >> 3) * 9 + (tid & 7)
  const int64_t seq_logit_stride =
      static_cast<int64_t>(block_size) * local_vocab;
  const int32_t v_base = static_cast<int32_t>(blockIdx.x) * 32 + warp * 4;
  const int32_t rows = max(0, min(4, local_vocab - v_base));
  const uint4* w_ptr =
      reinterpret_cast<const uint4*>(
          markov_head_bf16 + static_cast<int64_t>(v_base) * 256) +
      lane;
  const int emb_base = lane * 9;

  const int32_t seq_stride = static_cast<int32_t>(gridDim.y) * B_MAX;
  for (int32_t seq_base = static_cast<int32_t>(blockIdx.y) * B_MAX;
       seq_base < num_seqs; seq_base += seq_stride) {
    const int32_t b_cnt = min(B_MAX, num_seqs - seq_base);

#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
      if (b < b_cnt) {
        int32_t prev = __ldg(prev_tokens + (seq_base + b));
        if (prev < 0 || prev >= full_vocab) prev = 0;
        s_emb[b][emb_store_idx] = __half2float(
            __ldg(markov_embed_fp16 + static_cast<int64_t>(prev) * 256 + tid));
      }
    }
    __syncthreads();

    const __half* logit_base =
        base_logits_fp16 +
        static_cast<int64_t>(seq_base * block_size + step) * local_vocab;

    float best_v[B_MAX];
    int32_t best_id[B_MAX];
    float sum_e[B_MAX];  // LSE only: sum of exp(score - best_v[b]) over this warp's rows
#pragma unroll
    for (int b = 0; b < B_MAX; ++b) {
      best_v[b] = -INFINITY;
      best_id[b] = INT_MAX;
      sum_e[b] = 0.0f;
    }

    uint4 wraw = make_uint4(0u, 0u, 0u, 0u);
    if (rows > 0) {
      wraw = __ldg(w_ptr);
    }
    for (int r = 0; r < rows; ++r) {
      uint4 wnext = make_uint4(0u, 0u, 0u, 0u);
      if (r + 1 < rows) {
        wnext = __ldg(w_ptr + (r + 1) * 32);
      }
      // 32 lanes x 8 elems = 256 dims (uint4 = 8 x uint16 BF16), unpacked once.
      const float w0 = __uint_as_float((wraw.x & 0xFFFFu) << 16);
      const float w1 = __uint_as_float(wraw.x & 0xFFFF0000u);
      const float w2 = __uint_as_float((wraw.y & 0xFFFFu) << 16);
      const float w3 = __uint_as_float(wraw.y & 0xFFFF0000u);
      const float w4 = __uint_as_float((wraw.z & 0xFFFFu) << 16);
      const float w5 = __uint_as_float(wraw.z & 0xFFFF0000u);
      const float w6 = __uint_as_float((wraw.w & 0xFFFFu) << 16);
      const float w7 = __uint_as_float(wraw.w & 0xFFFF0000u);
      const int32_t v = v_base + r;
      const int32_t gid = vocab_start + v;

#pragma unroll
      for (int b = 0; b < B_MAX; ++b) {
        if (b < b_cnt) {
          float dot = 0.0f;
          dot = fmaf(w0, s_emb[b][emb_base + 0], dot);
          dot = fmaf(w1, s_emb[b][emb_base + 1], dot);
          dot = fmaf(w2, s_emb[b][emb_base + 2], dot);
          dot = fmaf(w3, s_emb[b][emb_base + 3], dot);
          dot = fmaf(w4, s_emb[b][emb_base + 4], dot);
          dot = fmaf(w5, s_emb[b][emb_base + 5], dot);
          dot = fmaf(w6, s_emb[b][emb_base + 6], dot);
          dot = fmaf(w7, s_emb[b][emb_base + 7], dot);
          const float tot = warp_reduce_sum(dot);
          if (lane == 0) {
            const float score =
                __half2float(__ldg(
                    logit_base + static_cast<int64_t>(b) * seq_logit_stride +
                    v)) +
                tot;
            if constexpr (LSE) {
              // Online softmax: the running max is best_v[b] (same max as the argmax).
              if (score > best_v[b]) {
                sum_e[b] = sum_e[b] * __expf(best_v[b] - score) + 1.0f;
              } else {
                sum_e[b] += __expf(score - best_v[b]);
              }
            }
            if (score > best_v[b] || (score == best_v[b] && gid < best_id[b])) {
              best_v[b] = score;
              best_id[b] = gid;
            }
          }
        }
      }
      wraw = wnext;
    }

    if (lane == 0) {
#pragma unroll
      for (int b = 0; b < B_MAX; ++b) {
        if (b < b_cnt) {
          s_wval[b][warp] = best_v[b];
          s_wid[b][warp] = best_id[b];
          if constexpr (LSE) {
            s_wsum[b][warp] = sum_e[b];
          }
        }
      }
    }
    __syncthreads();
    if (tid < b_cnt) {
      const int b = tid;
      float mv = -INFINITY;
      int32_t mid = INT_MAX;
#pragma unroll
      for (int w = 0; w < 8; ++w) {
        if (s_wval[b][w] > mv || (s_wval[b][w] == mv && s_wid[b][w] < mid)) {
          mv = s_wval[b][w];
          mid = s_wid[b][w];
        }
      }
      const int64_t out_idx =
          static_cast<int64_t>(seq_base + b) * gridDim.x + blockIdx.x;
      block_vals[out_idx] = mv;
      block_ids[out_idx] = mid;
      if constexpr (LSE) {
        float se = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          if (s_wval[b][w] > -INFINITY) {
            se += s_wsum[b][w] * __expf(s_wval[b][w] - mv);
          }
        }
        block_sums[out_idx] = se;
      }
    }
    __syncthreads();
  }
}

// Pass 2, LSE variant (optb/w20-spec): same argmax and tie-break as the kernel above (strict max,
// smallest id on ties: the result does not depend on the scan order), plus the local sum of
// exp(score - local max), merged as (max, sum) pairs in a fixed order. Writes packed
// float[num_seqs * 4] = (val, id_bits, sum_exp, 0).
__device__ __forceinline__ void v41_lse_merge(float& v, int32_t& id, float& s, float ov,
                                              int32_t oid, float os) {
  if (ov == -INFINITY) return;
  if (v == -INFINITY) {
    v = ov;
    id = oid;
    s = os;
    return;
  }
  if (ov > v || (ov == v && oid < id)) {
    s = s * __expf(v - ov) + os;
    v = ov;
    id = oid;
  } else {
    s += os * __expf(ov - v);
  }
}

__global__ __launch_bounds__(256) void v41_markov_step_reduce_local_lse_kernel(
    const float* __restrict__ block_vals, const int32_t* __restrict__ block_ids,
    const float* __restrict__ block_sums, float* __restrict__ out_quad_fp32,
    int32_t num_seqs, int32_t num_blocks) {
  __shared__ float s_v[8];
  __shared__ int32_t s_id[8];
  __shared__ float s_s[8];
  const int32_t seq = static_cast<int32_t>(blockIdx.x);
  if (seq >= num_seqs) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* bv = block_vals + static_cast<int64_t>(seq) * num_blocks;
  const int32_t* bi = block_ids + static_cast<int64_t>(seq) * num_blocks;
  const float* bs = block_sums + static_cast<int64_t>(seq) * num_blocks;
  float v = -INFINITY;
  int32_t id = INT_MAX;
  float sm = 0.0f;
  for (int32_t i = tid; i < num_blocks; i += 256) {
    v41_lse_merge(v, id, sm, __ldg(bv + i), __ldg(bi + i), __ldg(bs + i));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
    const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, off);
    const float os = __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    v41_lse_merge(v, id, sm, ov, oid, os);
  }
  if (lane == 0) {
    s_v[warp] = v;
    s_id[warp] = id;
    s_s[warp] = sm;
  }
  __syncthreads();
  if (tid == 0) {
    float mv = -INFINITY;
    int32_t mid = INT_MAX;
    float ms = 0.0f;
    for (int w = 0; w < 8; ++w) v41_lse_merge(mv, mid, ms, s_v[w], s_id[w], s_s[w]);
    if (mid == INT_MAX) mid = 0;
    out_quad_fp32[seq * 4 + 0] = mv;
    out_quad_fp32[seq * 4 + 1] = __uint_as_float(static_cast<uint32_t>(mid));
    out_quad_fp32[seq * 4 + 2] = ms;
    out_quad_fp32[seq * 4 + 3] = 0.0f;
  }
}

// Pass 3, conf variant (optb/w20-spec): gathered [tp_size, num_seqs, 4] quads; same pick as
// v41_markov_pick_global_argmax_kernel, plus conf_out[seq * block_size + step] = drafter top-1
// probability = 1 / sum_r(sum_exp_r * exp(val_r - best)). Every rank computes it from the same
// gathered bytes in the same order, so all ranks hold the same value.
__global__ __launch_bounds__(64) void v41_markov_pick_global_argmax_conf_kernel(
    const float* __restrict__ gathered_quads, int32_t* __restrict__ prev_tokens,
    int32_t* __restrict__ draft_out, float* __restrict__ conf_out,
    int32_t num_seqs, int32_t tp_size, int32_t block_size, int32_t step) {
  const int32_t seq = static_cast<int32_t>(blockIdx.x) * blockDim.x +
                      static_cast<int32_t>(threadIdx.x);
  if (seq >= num_seqs) return;
  float best_v = -INFINITY;
  int32_t best_id = 0;
  for (int32_t r = 0; r < tp_size; ++r) {
    const int64_t idx = (static_cast<int64_t>(r) * num_seqs + seq) * 4;
    const float v = gathered_quads[idx + 0];
    const int32_t id = static_cast<int32_t>(__float_as_uint(gathered_quads[idx + 1]));
    if (v > best_v || (v == best_v && id < best_id)) {
      best_v = v;
      best_id = id;
    }
  }
  float total = 0.0f;
  for (int32_t r = 0; r < tp_size; ++r) {
    const int64_t idx = (static_cast<int64_t>(r) * num_seqs + seq) * 4;
    const float v = gathered_quads[idx + 0];
    if (v > -INFINITY) total += gathered_quads[idx + 2] * __expf(v - best_v);
  }
  prev_tokens[seq] = best_id;
  draft_out[static_cast<int64_t>(seq) * block_size + step] = best_id;
  conf_out[static_cast<int64_t>(seq) * block_size + step] =
      (total > 0.0f) ? (1.0f / total) : 0.0f;
}

}  // namespace

// optb/w20-spec: LSE variant of onecat_spec_markov_step_local_argmax_bf16 (rank_dim 256 only).
// Same argmax as the original; out_pair_fp32 holds 4 floats per sequence (val, id_bits, sum_exp, 0)
// and the workspace needs one more [num_seqs, num_blocks] FP32 array.
OnecatStatus onecat_spec_markov_step_local_argmax_lse_bf16(
    const OnecatSpecMarkovDesc* desc, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_lse_bf16: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_seqs = desc->num_seqs;
  const int32_t block_size = desc->block_size;
  const int32_t step = desc->step;
  const int32_t local_vocab = desc->local_vocab;
  const int32_t full_vocab = desc->full_vocab;
  const int32_t vocab_start = desc->vocab_start;
  const int32_t rank_dim = (desc->rank_dim > 0) ? desc->rank_dim : 256;
  if (num_seqs <= 0) return ONECAT_OK;
  if (!desc->base_logits_fp16 || !desc->markov_embed_fp16 ||
      !desc->markov_head_bf16 || !desc->prev_or_anchor_tokens ||
      !desc->out_pair_fp32 || !desc->workspace || local_vocab <= 0 ||
      full_vocab <= 0 || block_size <= 0 || step < 0 || step >= block_size ||
      rank_dim != 256) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_lse_bf16: invalid args (rank_dim must be 256)");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_blocks = (local_vocab + 31) / 32;
  const size_t arr_f =
      ((static_cast<size_t>(num_seqs) * num_blocks * sizeof(float) + 255u) &
       ~size_t(255u));
  const size_t arr_i =
      ((static_cast<size_t>(num_seqs) * num_blocks * sizeof(int32_t) + 255u) &
       ~size_t(255u));
  if (desc->workspace_bytes < 2 * arr_f + arr_i) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_step_local_argmax_lse_bf16: workspace too small");
    return ONECAT_ERR_OOM;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_markov_step_local_argmax_lse_bf16");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* ws = static_cast<uint8_t*>(desc->workspace);
  auto* block_vals = reinterpret_cast<float*>(ws);
  auto* block_ids = reinterpret_cast<int32_t*>(ws + arr_f);
  auto* block_sums = reinterpret_cast<float*>(ws + arr_f + arr_i);
  const auto* base_h = static_cast<const __half*>(desc->base_logits_fp16);
  const auto* emb_h = static_cast<const __half*>(desc->markov_embed_fp16);
  const auto* head_bf16 = static_cast<const uint16_t*>(desc->markov_head_bf16);
  if (num_seqs == 1) {
    const dim3 grid(static_cast<unsigned int>(num_blocks), 1u);
    v41_markov_step_block_argmax_lse_kernel<1><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start, block_sums);
  } else if (num_seqs == 2) {
    const dim3 grid(static_cast<unsigned int>(num_blocks), 1u);
    v41_markov_step_block_argmax_lse_kernel<2><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start, block_sums);
  } else {
    const dim3 grid(
        static_cast<unsigned int>(num_blocks),
        static_cast<unsigned int>(std::min<int32_t>((num_seqs + 3) / 4, 65535)));
    v41_markov_step_block_argmax_lse_kernel<4><<<grid, 256, 0, cu_stream>>>(
        base_h, emb_h, head_bf16, desc->prev_or_anchor_tokens, block_vals,
        block_ids, num_seqs, block_size, step, local_vocab, full_vocab,
        vocab_start, block_sums);
  }
  OnecatStatus st = onecat::detail::check_cuda(
      cudaGetLastError(), "v41_markov_step_block_argmax_lse_kernel");
  if (st != ONECAT_OK) return st;
  v41_markov_step_reduce_local_lse_kernel<<<static_cast<unsigned int>(num_seqs),
                                            256, 0, cu_stream>>>(
      block_vals, block_ids, block_sums, desc->out_pair_fp32, num_seqs,
      num_blocks);
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "v41_markov_step_reduce_local_lse_kernel");
}

// optb/w20-spec: pick over gathered 4-float quads + drafter top-1 probability per draft.
OnecatStatus onecat_spec_markov_pick_global_argmax_conf(
    const OnecatSpecMarkovDesc* desc, float* conf_out, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_pick_global_argmax_conf: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_seqs <= 0) return ONECAT_OK;
  if (!desc->gathered_pairs_fp32 || !desc->prev_tokens_inout ||
      !desc->draft_out || conf_out == nullptr || desc->tp_size <= 0 ||
      desc->block_size <= 0 || desc->step < 0 ||
      desc->step >= desc->block_size) {
    onecat::detail::set_last_error(
        "onecat_spec_markov_pick_global_argmax_conf: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(
        dev_guard.err, "onecat_spec_markov_pick_global_argmax_conf");
  }
  const int32_t blocks = (desc->num_seqs + 63) / 64;
  v41_markov_pick_global_argmax_conf_kernel<<<
      static_cast<unsigned int>(blocks), 64, 0,
      onecat::detail::unwrap_stream(stream)>>>(
      desc->gathered_pairs_fp32, desc->prev_tokens_inout, desc->draft_out,
      conf_out, desc->num_seqs, desc->tp_size, desc->block_size, desc->step);
  return onecat::detail::check_cuda(
      cudaGetLastError(), "onecat_spec_markov_pick_global_argmax_conf");
}

