// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — L2 Attention: DeepSeek-V4.1 W15 decode mHC transition in parts
// (ONECAT_DSV41_MHC_SINK_ASYNC / ONECAT_DSV41_MHC_FUSE_COLLAPSE, opt-in; the
// default transition in mla_mhc_split80.cu is unchanged).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.

#include "mla_common.cuh"

namespace {

// W15 #1 (ONECAT_DSV41_MHC_SINK_ASYNC): v41_mhc_sinkhorn_reduce80_scale_kernel split in two
// kernels so the 20-iteration Sinkhorn (warp 0) can run on a side stream. Both are copies of
// the statements above, value for value: each partial row is summed by the same code (the
// row -> warp assignment does not change a row's sum), the Sinkhorn tail and the collapse
// scale are unchanged. Outputs are bit-identical to the fused kernel by construction.
//   sink:     rows 0..24 -> out_pre / out_post / out_comb   (next transition reads them)
//   collapse: row 25     -> collapse_out_fp16               (next block reads it at once)
__global__ __launch_bounds__(256, 4) void v41_mhc_sinkhorn80_mixes26_kernel(
    const float* __restrict__ partials_fp32, const float* __restrict__ scale_fp32,
    const float* __restrict__ base_fp32, float* __restrict__ out_pre_fp32,
    float* __restrict__ out_post_fp32, float* __restrict__ out_comb_fp32,
    int32_t num_tokens, float norm_eps, float hc_eps, int32_t sinkhorn_iters) {
  __shared__ float s_m[26];

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  const float* base_p = partials_fp32 + static_cast<int64_t>(tok) * 26 * 80;
  for (int32_t c = warp; c < 25; c += 8) {
    const float* row = base_p + c * 80;
    float s = __ldg(row + lane) + __ldg(row + lane + 32);
    if (lane < 16) s += __ldg(row + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) s_m[c] = s;
  }
  __syncthreads();

  if (warp != 0) return;
  const float inv_rms = rsqrtf(s_m[24] / 20480.0f + norm_eps);
  if (lane < 4) {
    const float p = (s_m[lane] * inv_rms) * __ldg(scale_fp32 + 0) +
                    __ldg(base_fp32 + lane);
    const float q = (s_m[4 + lane] * inv_rms) * __ldg(scale_fp32 + 1) +
                    __ldg(base_fp32 + 4 + lane);
    out_pre_fp32[static_cast<int64_t>(tok) * 4 + lane] = v41_sigmoid_f32(p) + hc_eps;
    out_post_fp32[static_cast<int64_t>(tok) * 4 + lane] = 2.0f * v41_sigmoid_f32(q);
  }
  float v = 0.0f;
  if (lane < 16) {
    v = (s_m[8 + lane] * inv_rms) * __ldg(scale_fp32 + 2) +
        __ldg(base_fp32 + 8 + lane);
  }
  float rmax = v;
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 1));
  rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, 2));
  v = (lane < 16) ? expf(v - rmax) : 0.0f;

  float rsum = v;
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 1);
  rsum += __shfl_xor_sync(0xFFFFFFFFu, rsum, 2);
  v = (lane < 16) ? (v / rsum + hc_eps) : 0.0f;

  float csum = v;
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 4);
  csum += __shfl_xor_sync(0xFFFFFFFFu, csum, 8);
  v = (lane < 16) ? (v / (csum + hc_eps)) : 0.0f;

  for (int32_t it = 1; it < sinkhorn_iters; ++it) {
    float rs = v;
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 1);
    rs += __shfl_xor_sync(0xFFFFFFFFu, rs, 2);
    v = (lane < 16) ? (v / (rs + hc_eps)) : 0.0f;

    float cs = v;
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 4);
    cs += __shfl_xor_sync(0xFFFFFFFFu, cs, 8);
    v = (lane < 16) ? (v / (cs + hc_eps)) : 0.0f;
  }
  if (lane < 16) {
    out_comb_fp32[static_cast<int64_t>(tok) * 16 + lane] = v;
  }
}

__global__ __launch_bounds__(256, 4) void v41_mhc_collapse80_scale_kernel(
    const float* __restrict__ partials_fp32,
    const float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ collapse_out_fp16,
    int32_t num_tokens, float norm_eps) {
  __shared__ float s_c;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;

  if (warp == 0) {
    const float* row = partials_fp32 + static_cast<int64_t>(tok) * 26 * 80 + 25 * 80;
    float s = __ldg(row + lane) + __ldg(row + lane + 32);
    if (lane < 16) s += __ldg(row + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) s_c = s;
  }
  __syncthreads();

  const float inv_c = rsqrtf(s_c / 5120.0f + norm_eps);
  const float4* c4 = reinterpret_cast<const float4*>(
      collapse_cbuf_fp32 + static_cast<int64_t>(tok) * 5120);
  const uint2* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
  uint2* o2 = reinterpret_cast<uint2*>(
      collapse_out_fp16 + static_cast<int64_t>(tok) * 5120);
#pragma unroll
  for (int32_t i = tid; i < 1280; i += 256) {
    const float4 v = __ldg(c4 + i);
    const uint2 wu = __ldg(w2 + i);
    const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
    const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
    const half2 h0 = __floats2half2_rn(v.x * inv_c * wa.x, v.y * inv_c * wa.y);
    const half2 h1 = __floats2half2_rn(v.z * inv_c * wb.x, v.w * inv_c * wb.y);
    o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                       *reinterpret_cast<const uint32_t*>(&h1));
  }
}

// W15 #2 (ONECAT_DSV41_MHC_FUSE_COLLAPSE, with #1): v41_mhc_expand_collapse_proj80_h5120_kernel
// unchanged, statement for statement, plus a last-CTA tail that replaces the separate
// collapse-scale launch (part 2). Same values: the tail is v41_mhc_collapse80_scale_kernel's code.
template <bool BlockOutFp32>
__global__ __launch_bounds__(256, 4) void v41_mhc_expand_collapse_proj80_tail_kernel(
    const void* __restrict__ prev_block_out,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ next_fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens,
    const __half* __restrict__ norm_w_fp16, __half* __restrict__ collapse_out_fp16,
    float norm_eps, unsigned* __restrict__ tile_counters) {
  __shared__ float4 s_x[8][4][16];  // 8 KB

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);  // 0..79
  const int32_t tok_base = static_cast<int32_t>(blockIdx.y) * 8;
  const int32_t bm = min(8, num_tokens - tok_base);
  if (bm <= 0) return;

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t col_base4 = h_split * 16;  // 16 float4s = 64 floats per stream
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;

  if (warp < bm) {
    const int32_t tok = tok_base + warp;
    float xsq = 0.0f;
    float csq = 0.0f;
    if (lane < 16) {
      const int32_t idx4 = col_base4 + lane;
      const float* p = post_fp32 + static_cast<int64_t>(tok) * 4;
      const float* c = comb_fp32 + static_cast<int64_t>(tok) * 16;
      const float* cp = collapse_pre_fp32 + static_cast<int64_t>(tok) * 4;
      const float p0 = __ldg(p + 0), p1 = __ldg(p + 1), p2 = __ldg(p + 2),
                  p3 = __ldg(p + 3);
      const float cp0 = __ldg(cp + 0), cp1 = __ldg(cp + 1), cp2 = __ldg(cp + 2),
                  cp3 = __ldg(cp + 3);
      const float c00 = __ldg(c + 0), c01 = __ldg(c + 1), c02 = __ldg(c + 2),
                  c03 = __ldg(c + 3);
      const float c10 = __ldg(c + 4), c11 = __ldg(c + 5), c12 = __ldg(c + 6),
                  c13 = __ldg(c + 7);
      const float c20 = __ldg(c + 8), c21 = __ldg(c + 9), c22 = __ldg(c + 10),
                  c23 = __ldg(c + 11);
      const float c30 = __ldg(c + 12), c31 = __ldg(c + 13), c32 = __ldg(c + 14),
                  c33 = __ldg(c + 15);
      float4* b0 = reinterpret_cast<float4*>(
          hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
      const float4 r0 = b0[idx4];
      const float4 r1 = b0[H4 + idx4];
      const float4 r2 = b0[2 * H4 + idx4];
      const float4 r3 = b0[3 * H4 + idx4];
      float4 xv;
      if constexpr (BlockOutFp32) {
        xv = __ldg(reinterpret_cast<const float4*>(
                       static_cast<const float*>(prev_block_out) +
                       static_cast<int64_t>(tok) * H) +
                   idx4);
      } else {
        const uint2 xu = __ldg(reinterpret_cast<const uint2*>(
                                   static_cast<const __half*>(prev_block_out) +
                                   static_cast<int64_t>(tok) * H) +
                               idx4);
        const float2 xa = __half22float2(*reinterpret_cast<const half2*>(&xu.x));
        const float2 xb = __half22float2(*reinterpret_cast<const half2*>(&xu.y));
        xv = make_float4(xa.x, xa.y, xb.x, xb.y);
      }
      auto mix = [](float pv, float x, float a0, float a1, float a2, float a3,
                    float m0, float m1, float m2, float m3) -> float {
        return fmaf(pv, x, fmaf(m3, a3, fmaf(m2, a2, fmaf(m1, a1, m0 * a0))));
      };
      const float4 n0 = make_float4(
          mix(p0, xv.x, r0.x, r1.x, r2.x, r3.x, c00, c10, c20, c30),
          mix(p0, xv.y, r0.y, r1.y, r2.y, r3.y, c00, c10, c20, c30),
          mix(p0, xv.z, r0.z, r1.z, r2.z, r3.z, c00, c10, c20, c30),
          mix(p0, xv.w, r0.w, r1.w, r2.w, r3.w, c00, c10, c20, c30));
      const float4 n1 = make_float4(
          mix(p1, xv.x, r0.x, r1.x, r2.x, r3.x, c01, c11, c21, c31),
          mix(p1, xv.y, r0.y, r1.y, r2.y, r3.y, c01, c11, c21, c31),
          mix(p1, xv.z, r0.z, r1.z, r2.z, r3.z, c01, c11, c21, c31),
          mix(p1, xv.w, r0.w, r1.w, r2.w, r3.w, c01, c11, c21, c31));
      const float4 n2 = make_float4(
          mix(p2, xv.x, r0.x, r1.x, r2.x, r3.x, c02, c12, c22, c32),
          mix(p2, xv.y, r0.y, r1.y, r2.y, r3.y, c02, c12, c22, c32),
          mix(p2, xv.z, r0.z, r1.z, r2.z, r3.z, c02, c12, c22, c32),
          mix(p2, xv.w, r0.w, r1.w, r2.w, r3.w, c02, c12, c22, c32));
      const float4 n3 = make_float4(
          mix(p3, xv.x, r0.x, r1.x, r2.x, r3.x, c03, c13, c23, c33),
          mix(p3, xv.y, r0.y, r1.y, r2.y, r3.y, c03, c13, c23, c33),
          mix(p3, xv.z, r0.z, r1.z, r2.z, r3.z, c03, c13, c23, c33),
          mix(p3, xv.w, r0.w, r1.w, r2.w, r3.w, c03, c13, c23, c33));
      b0[idx4] = n0;
      b0[H4 + idx4] = n1;
      b0[2 * H4 + idx4] = n2;
      b0[3 * H4 + idx4] = n3;
      s_x[warp][0][lane] = n0;
      s_x[warp][1][lane] = n1;
      s_x[warp][2][lane] = n2;
      s_x[warp][3][lane] = n3;
      const float4 cv = make_float4(
          fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
          fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
          fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
          fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
      reinterpret_cast<float4*>(collapse_cbuf_fp32 + static_cast<int64_t>(tok) * H)[idx4] = cv;
      csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
      xsq = fmaf(n0.x, n0.x, fmaf(n0.y, n0.y, fmaf(n0.z, n0.z, n0.w * n0.w)));
      xsq = fmaf(n1.x, n1.x, fmaf(n1.y, n1.y, fmaf(n1.z, n1.z, fmaf(n1.w, n1.w, xsq))));
      xsq = fmaf(n2.x, n2.x, fmaf(n2.y, n2.y, fmaf(n2.z, n2.z, fmaf(n2.w, n2.w, xsq))));
      xsq = fmaf(n3.x, n3.x, fmaf(n3.y, n3.y, fmaf(n3.z, n3.z, fmaf(n3.w, n3.w, xsq))));
    }
#pragma unroll
    for (int mask = 8; mask > 0; mask >>= 1) {
      xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
      csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
    }
    if (lane == 0) {
      partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 80 + h_split] = xsq;
      partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 80 + h_split] = csq;
    }
  }
  __syncthreads();

  const int32_t s0 = lane >> 4;  // 0 or 1
  const int32_t s1 = s0 + 2;     // 2 or 3
  const int32_t col4 = lane & 15;
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const int32_t c = warp * 3 + r;
    const uint2* w_row =
        reinterpret_cast<const uint2*>(next_fn_fp16 + static_cast<int64_t>(c) * 20480);
    const uint2 wu0 = __ldg(w_row + s0 * H4 + col_base4 + col4);
    const uint2 wu1 = __ldg(w_row + s1 * H4 + col_base4 + col4);
    const float2 wa0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.x));
    const float2 wb0 = __half22float2(*reinterpret_cast<const half2*>(&wu0.y));
    const float2 wa1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.x));
    const float2 wb1 = __half22float2(*reinterpret_cast<const half2*>(&wu1.y));
    for (int m = 0; m < bm; ++m) {
      const float4 xv0 = s_x[m][s0][col4];
      const float4 xv1 = s_x[m][s1][col4];
      float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
      d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
      }
      if (lane == 0) {
        partials_fp32[(static_cast<int64_t>(tok_base + m) * 26 + c) * 80 + h_split] = d;
      }
    }
  }

  // ---- W15 #2 tail: the last of the tile's 80 CTAs runs the collapse scale of
  // v41_mhc_collapse80_scale_kernel for the tile's tokens (same statements; the
  // other CTAs' partials and cbuf slices are read through L2 after the fence +
  // counter handshake). The counter is reset in-kernel (graph replay safe).
  __shared__ unsigned s_last;
  __shared__ float s_c[8];
  __threadfence();
  __syncthreads();
  if (tid == 0) {
    const unsigned prev = atomicAdd(tile_counters + blockIdx.y, 1u);
    s_last = (prev == 79u) ? 1u : 0u;
  }
  __syncthreads();
  if (s_last == 0u) return;
  __threadfence();
  if (warp < bm) {
    const float* row =
        partials_fp32 + (static_cast<int64_t>(tok_base + warp) * 26 + 25) * 80;
    float s = __ldcg(row + lane) + __ldcg(row + lane + 32);
    if (lane < 16) s += __ldcg(row + lane + 64);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      s += __shfl_xor_sync(0xFFFFFFFFu, s, mask);
    }
    if (lane == 0) s_c[warp] = s;
  }
  __syncthreads();
  const uint2* w2 = reinterpret_cast<const uint2*>(norm_w_fp16);
  for (int32_t m = 0; m < bm; ++m) {
    const int32_t tok = tok_base + m;
    const float inv_c = rsqrtf(s_c[m] / 5120.0f + norm_eps);
    const float4* c4 = reinterpret_cast<const float4*>(
        collapse_cbuf_fp32 + static_cast<int64_t>(tok) * 5120);
    uint2* o2 = reinterpret_cast<uint2*>(
        collapse_out_fp16 + static_cast<int64_t>(tok) * 5120);
#pragma unroll
    for (int32_t i = tid; i < 1280; i += 256) {
      const float4 v = __ldcg(c4 + i);
      const uint2 wu = __ldg(w2 + i);
      const float2 wa = __half22float2(*reinterpret_cast<const half2*>(&wu.x));
      const float2 wb = __half22float2(*reinterpret_cast<const half2*>(&wu.y));
      const half2 h0 = __floats2half2_rn(v.x * inv_c * wa.x, v.y * inv_c * wa.y);
      const half2 h1 = __floats2half2_rn(v.z * inv_c * wb.x, v.w * inv_c * wb.y);
      o2[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&h0),
                         *reinterpret_cast<const uint32_t*>(&h1));
    }
  }
  if (tid == 0) tile_counters[blockIdx.y] = 0u;
}


}  // namespace

extern "C" {

// W15 #1: the proj80 decode transition (onecat_hc_transition_fp32 for H = 5120,
// 1 <= M <= 64) in three parts, so part 1 can run on a side stream.
//   part 0: v41_mhc_expand_collapse_proj80_h5120_kernel (unchanged kernel, same args)
//   part 1: Sinkhorn mixes -> out_pre / out_post / out_comb      (reads part 0's partials)
//   part 2: collapse scale -> collapse_out_fp16                   (reads part 0's partials)
// Parts 1 + 2 together = v41_mhc_sinkhorn_reduce80_scale_kernel, value for value. The caller
// orders part 1 after part 0 and every reader of out_* (and every later writer of the
// partials) after part 1. Returns ONECAT_ERR_UNSUPPORTED outside the proj80 shape range.
OnecatStatus onecat_hc_transition80_part_fp32(const OnecatHcTransitionDesc* desc,
                                              int32_t part, OnecatStream stream) {
  if (desc == nullptr) {
    onecat::detail::set_last_error("onecat_hc_transition80_part_fp32: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  if (num_tokens <= 0) return ONECAT_OK;
  if (part < 0 || part > 2 || !desc->prev_block_out || !desc->hidden_inout_fp32 ||
      !desc->prev_post_fp32 || !desc->prev_comb_fp32 ||
      !desc->collapse_pre_fp32 || !desc->collapse_norm_w_fp16 ||
      !desc->collapse_out_fp16 || !desc->collapse_cbuf_fp32 ||
      !desc->next_fn_weight_fp16 || !desc->next_scale_fp32 ||
      !desc->next_base_fp32 || !desc->out_pre_fp32 || !desc->out_post_fp32 ||
      !desc->out_comb_fp32 || !desc->ws_mixes_fp32 ||
      desc->sinkhorn_iters <= 0) {
    onecat::detail::set_last_error("onecat_hc_transition80_part_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens > 64 || desc->hidden_size != 5120 ||
      desc->ws_mixes_fp32 == desc->collapse_inv_rms_fp32) {
    onecat::detail::set_last_error(
        "onecat_hc_transition80_part_fp32: requires H=5120, 1<=M<=64, separate ws");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_transition80_part_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  if (part == 0) {
    return onecat::mla_detail::launch_v41_mhc_proj80_only(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
        desc->next_fn_weight_fp16, desc->ws_mixes_fp32, num_tokens,
        desc->prev_block_out_fp32, cu_stream);
  } else if (part == 1) {
    v41_mhc_sinkhorn80_mixes26_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                                        cu_stream>>>(
        desc->ws_mixes_fp32, desc->next_scale_fp32, desc->next_base_fp32,
        desc->out_pre_fp32, desc->out_post_fp32, desc->out_comb_fp32, num_tokens,
        desc->norm_eps, desc->hc_eps, desc->sinkhorn_iters);
  } else {
    v41_mhc_collapse80_scale_kernel<<<static_cast<unsigned>(num_tokens), 256, 0,
                                      cu_stream>>>(
        desc->ws_mixes_fp32, desc->collapse_cbuf_fp32,
        static_cast<const __half*>(desc->collapse_norm_w_fp16),
        static_cast<__half*>(desc->collapse_out_fp16), num_tokens, desc->norm_eps);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_transition80_part_fp32");
}

// W15 #2: part 0 + part 2 of onecat_hc_transition80_part_fp32 in one launch (the last
// CTA of each 8-token tile writes the collapse output). `tile_counters`: >= 8 zeroed
// uint32 per concurrent caller, left zeroed after every launch.
OnecatStatus onecat_hc_transition80_tail_fp32(const OnecatHcTransitionDesc* desc,
                                              uint32_t* tile_counters,
                                              OnecatStream stream) {
  if (desc == nullptr || tile_counters == nullptr) {
    onecat::detail::set_last_error("onecat_hc_transition80_tail_fp32: null arg");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t num_tokens = desc->num_tokens;
  if (num_tokens <= 0) return ONECAT_OK;
  if (!desc->prev_block_out || !desc->hidden_inout_fp32 || !desc->prev_post_fp32 ||
      !desc->prev_comb_fp32 || !desc->collapse_pre_fp32 ||
      !desc->collapse_norm_w_fp16 || !desc->collapse_out_fp16 ||
      !desc->collapse_cbuf_fp32 || !desc->next_fn_weight_fp16 || !desc->ws_mixes_fp32) {
    onecat::detail::set_last_error("onecat_hc_transition80_tail_fp32: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (num_tokens > 64 || desc->hidden_size != 5120 ||
      desc->ws_mixes_fp32 == desc->collapse_inv_rms_fp32) {
    onecat::detail::set_last_error(
        "onecat_hc_transition80_tail_fp32: requires H=5120, 1<=M<=64, separate ws");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(
      onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_hc_transition80_tail_fp32");
  }
  cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const dim3 g(80u, static_cast<unsigned>((num_tokens + 7) / 8));
  if (desc->prev_block_out_fp32) {
    v41_mhc_expand_collapse_proj80_tail_kernel<true><<<g, 256, 0, cu_stream>>>(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
        static_cast<const __half*>(desc->next_fn_weight_fp16), desc->ws_mixes_fp32,
        num_tokens, static_cast<const __half*>(desc->collapse_norm_w_fp16),
        static_cast<__half*>(desc->collapse_out_fp16), desc->norm_eps, tile_counters);
  } else {
    v41_mhc_expand_collapse_proj80_tail_kernel<false><<<g, 256, 0, cu_stream>>>(
        desc->prev_block_out, desc->hidden_inout_fp32, desc->prev_post_fp32,
        desc->prev_comb_fp32, desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
        static_cast<const __half*>(desc->next_fn_weight_fp16), desc->ws_mixes_fp32,
        num_tokens, static_cast<const __half*>(desc->collapse_norm_w_fp16),
        static_cast<__half*>(desc->collapse_out_fp16), desc->norm_eps, tile_counters);
  }
  return onecat::detail::check_cuda(cudaGetLastError(),
                                    "onecat_hc_transition80_tail_fp32");
}

}  // extern "C"
