// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w21-relax — per-row statistics of a vocab-sharded FP16 logits shard for the relaxed
// (lossy, opt-in) speculative acceptance rules (ONECAT_DSV41_SPEC_RELAX). One CTA per verify row,
// 256 threads, fixed scan order and a fixed tree reduction, so the output is deterministic.
//
// Output per row (8 FP32, `out[row * 8 + i]`):
//   0 top-1 logit        1 top-1 global id (int bits)   2 top-2 logit   3 top-2 global id (int bits)
//   4 sum exp(l - m)     5 sum exp(l - m) * (l - m)     6 logit of draft_ids[row] if this shard
//   owns it, else -inf   7 0
// with m = the row's top-1 logit (local). NaN logits are skipped (as argmax_is_better does);
// ties go to the lower id (the engine's argmax rule). An empty top-2 has id -1 and value -inf.
// The host merges the TP ranks' rows (deepseek_v41/spec_relax.rs). Zero getenv, lmem == 0.

#include "../common/sm70_common.cuh"

#include <cmath>
#include <cstdint>

namespace {

constexpr int kRelaxThreads = 256;
constexpr int kRelaxWarps = kRelaxThreads / 32;

// (v, id) strictly better than (bv, bid): larger value, then lower id; NaN never better.
__device__ __forceinline__ bool relax_better(float v, int32_t id, float bv, int32_t bid) {
  if (isnan(v) || id < 0) return false;
  if (bid < 0) return true;
  return (v > bv) || (v == bv && id < bid);
}

// Inserts (v, id) into a top-2 list (v1, i1) >= (v2, i2); ids are distinct by construction.
__device__ __forceinline__ void top2_push(float v, int32_t id, float& v1, int32_t& i1, float& v2,
                                          int32_t& i2) {
  if (relax_better(v, id, v1, i1)) {
    v2 = v1;
    i2 = i1;
    v1 = v;
    i1 = id;
  } else if (relax_better(v, id, v2, i2)) {
    v2 = v;
    i2 = id;
  }
}

__global__ __launch_bounds__(kRelaxThreads) void spec_relax_stats_fp16_kernel(
    const __half* __restrict__ logits, const int32_t* __restrict__ draft_ids,
    float* __restrict__ out, int32_t local_vocab, int32_t vocab_offset) {
  __shared__ float s_v1[kRelaxThreads];
  __shared__ int32_t s_i1[kRelaxThreads];
  __shared__ float s_v2[kRelaxThreads];
  __shared__ int32_t s_i2[kRelaxThreads];
  __shared__ float s_a[kRelaxThreads];
  __shared__ float s_b[kRelaxThreads];

  const int32_t row = static_cast<int32_t>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const __half* r = logits + static_cast<int64_t>(row) * local_vocab;

  // Pass 1: per-thread top-2 over a fixed strided slice, then a fixed tree merge.
  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = -1, i2 = -1;
  for (int32_t j = tid; j < local_vocab; j += kRelaxThreads) {
    top2_push(__half2float(r[j]), j, v1, i1, v2, i2);
  }
  s_v1[tid] = v1;
  s_i1[tid] = i1;
  s_v2[tid] = v2;
  s_i2[tid] = i2;
  __syncthreads();
  for (int s = kRelaxThreads / 2; s > 0; s >>= 1) {
    if (tid < s) {
      float a1 = s_v1[tid], a2 = s_v2[tid];
      int32_t b1 = s_i1[tid], b2 = s_i2[tid];
      top2_push(s_v1[tid + s], s_i1[tid + s], a1, b1, a2, b2);
      top2_push(s_v2[tid + s], s_i2[tid + s], a1, b1, a2, b2);
      s_v1[tid] = a1;
      s_i1[tid] = b1;
      s_v2[tid] = a2;
      s_i2[tid] = b2;
    }
    __syncthreads();
  }
  const float m = s_v1[0];
  const bool any = s_i1[0] >= 0;

  // Pass 2: sum exp(l - m) and sum exp(l - m) * (l - m), fixed tree.
  float a = 0.0f, b = 0.0f;
  if (any) {
    for (int32_t j = tid; j < local_vocab; j += kRelaxThreads) {
      const float l = __half2float(r[j]);
      if (!isnan(l) && l > -INFINITY) {
        const float d = l - m;
        const float e = expf(d);
        a += e;
        b += e * d;
      }
    }
  }
  s_a[tid] = a;
  s_b[tid] = b;
  __syncthreads();
  for (int s = kRelaxThreads / 2; s > 0; s >>= 1) {
    if (tid < s) {
      s_a[tid] += s_a[tid + s];
      s_b[tid] += s_b[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    float* o = out + static_cast<int64_t>(row) * 8;
    const int32_t d = draft_ids != nullptr ? draft_ids[row] : -1;
    float dl = -INFINITY;
    if (d >= vocab_offset && d < vocab_offset + local_vocab) {
      const float l = __half2float(r[d - vocab_offset]);
      dl = isnan(l) ? -INFINITY : l;
    }
    o[0] = any ? m : -INFINITY;
    o[1] = __int_as_float(any ? vocab_offset + s_i1[0] : -1);
    o[2] = s_i2[0] >= 0 ? s_v2[0] : -INFINITY;
    o[3] = __int_as_float(s_i2[0] >= 0 ? vocab_offset + s_i2[0] : -1);
    o[4] = s_a[0];
    o[5] = s_b[0];
    o[6] = dl;
    o[7] = 0.0f;
  }
}

inline OnecatStatus relax_invalid_arg(const char* msg) {
  onecat::detail::set_last_error("%s", msg);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" {

OnecatStatus onecat_spec_relax_stats_fp16(const void* logits, const int32_t* draft_ids, float* out,
                                          int32_t num_rows, int32_t local_vocab,
                                          int32_t vocab_offset, OnecatStream stream) {
  if (num_rows < 0 || local_vocab <= 0 || vocab_offset < 0)
    return relax_invalid_arg("onecat_spec_relax_stats_fp16: invalid dimensions");
  if (num_rows == 0) return ONECAT_OK;
  if (logits == nullptr || out == nullptr)
    return relax_invalid_arg("onecat_spec_relax_stats_fp16: null pointer");
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_spec_relax_stats_fp16");
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  spec_relax_stats_fp16_kernel<<<static_cast<unsigned int>(num_rows), kRelaxThreads, 0,
                                 cu_stream>>>(static_cast<const __half*>(logits), draft_ids, out,
                                              local_vocab, vocab_offset);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_spec_relax_stats_fp16");
}

}  // extern "C"
