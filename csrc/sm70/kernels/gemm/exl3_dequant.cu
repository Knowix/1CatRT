// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — load-time EXL3 trellis -> FP16 dequant for SM70 (dense
// projections, e.g. the K = 5 / 6 attention, shared-expert and head weights
// of ExLlamaV3 checkpoints). Runtime rate K2 = 2 * bits in 2..16 (odd = the
// half-integer mul1 rates) and runtime codebook (ExLlamaV3 cb id: 0 3INST,
// 1 MCG, 2 MUL1); decode is bit-identical to ExLlamaV3 dq_dispatch.
//   apply_hadamard = false: What (rotated basis, = ExLlamaV3 reconstruct)
//   apply_hadamard = true : W = diag(suh) H128 What H128 diag(svh) (=
//                           ExLlamaV3 get_weight_tensor), fp32 throughout,
//                           one fp16 rounding at the end.
// Columns [n_start, n_start + n_count) of the [k, n_total] matrix are written
// to out_fp16[k, ldo], or with out_transposed to out_fp16[n_count, ldo] (the
// [out, in] layout of a 1CatRT linear); slice the head in column blocks to
// bound `scratch`.
// STRICT HYGIENE: zero Torch / Python / getenv, lmem == 0B.

#include "../common/sm70_common.cuh"
#include "../common/exl3_trellis.cuh"

namespace {

using onecat::sm70::exl3::decode2;
using onecat::sm70::exl3::fwht128;
using onecat::sm70::exl3::H2U32;
using onecat::sm70::exl3::kCb3Inst;
using onecat::sm70::exl3::kCbMcg;
using onecat::sm70::exl3::kCbMul1;
using onecat::sm70::exl3::tile_elem;

constexpr int kHadWarps = 4;

// 16-bit state of ring position i of a tile at runtime rate k2 (ExLlamaV3
// frac.cu frac_window with MASK 0xAAAA for odd k2, plain (i + 1) K for even).
__device__ __forceinline__ uint32_t window_rt(const uint32_t* __restrict__ tile,
                                              int i, int k2) {
  const int tw = 4 * k2;
  const int end = (i >> 1) * k2 + ((i & 1) ? k2 : (k2 >> 1));
  int s = end - 16;
  if (s < 0) s += 128 * k2;
  const int wi = s >> 5, o = s & 31;
  const int wj = wi + 1 == tw ? 0 : wi + 1;
  return __funnelshift_l(__ldg(tile + wj), __ldg(tile + wi), o) >> 16;
}

__device__ __forceinline__ uint32_t decode2_rt(int cb, uint32_t s0, uint32_t s1) {
  if (cb == kCbMul1) return decode2<kCbMul1>(s0, s1);
  if (cb == kCbMcg) return decode2<kCbMcg>(s0, s1);
  return decode2<kCb3Inst>(s0, s1);
}

// Decode this lane's 8 positions (8 lane .. 8 lane + 7) of one tile; calls
// put(elem, value) with the row-major tile element.
template <typename Put>
__device__ __forceinline__ void decode_lane(const uint32_t* __restrict__ tile,
                                            int k2, int cb, Put put) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int j = 0; j < 8; j += 2) {
    const int p = 8 * lane + j;
    H2U32 v;
    v.u = decode2_rt(cb, window_rt(tile, p, k2), window_rt(tile, p + 1, k2));
    put(tile_elem(p), __low2half(v.h));
    put(tile_elem(p + 1), __high2half(v.h));
  }
}

// grid (ceil(tn_count / 8), k / 16), 8 warps: warp = one 16x16 tile.
__global__ void __launch_bounds__(256)
    exl3_dequant_inner_kernel(const uint32_t* __restrict__ tr,
                              half* __restrict__ out, int ntn_total,
                              int tn_start, int tn_count, int ldo, int k2,
                              int cb, bool tr_out) {
  const int tn_rel = blockIdx.x * 8 + (threadIdx.x >> 5);
  if (tn_rel >= tn_count) return;
  const int tk = blockIdx.y;
  const uint32_t* tile =
      tr + (static_cast<int64_t>(tk) * ntn_total + tn_start + tn_rel) * (4 * k2);
  const int r0 = tk * 16, c0 = tn_rel * 16;
  decode_lane(tile, k2, cb, [&](int e, half h) {
    const int r = r0 + (e >> 4), c = c0 + (e & 15);
    out[tr_out ? static_cast<int64_t>(c) * ldo + r : static_cast<int64_t>(r) * ldo + c] = h;
  });
}

// Pass 1 (rows): block = 128 rows x 32 columns; decode 16 tiles, H128 along
// k per column, scale rows by suh, write fp32 scratch [k, n_count].
// grid (n_count / 32, k / 128).
__global__ void __launch_bounds__(kHadWarps * 32)
    exl3_dequant_had_k_kernel(const uint32_t* __restrict__ tr,
                              const half* __restrict__ suh,
                              float* __restrict__ scratch, int ntn_total,
                              int tn_start, int n_count, int k2, int cb) {
  __shared__ float tl[128][33];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int kb = blockIdx.y, strip = blockIdx.x;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int r = 2 * warp + (q >> 1), t = q & 1;
    const int tk = kb * 8 + r, tn = tn_start + 2 * strip + t;
    const uint32_t* tile =
        tr + (static_cast<int64_t>(tk) * ntn_total + tn) * (4 * k2);
    decode_lane(tile, k2, cb, [&](int e, half h) {
      tl[r * 16 + (e >> 4)][t * 16 + (e & 15)] = __half2float(h);
    });
  }
  __syncthreads();
  for (int cc = 0; cc < 8; ++cc) {
    const int col = 8 * warp + cc;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = tl[4 * lane + i][col];
    fwht128(v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      tl[4 * lane + i][col] =
          v[i] * __half2float(suh[kb * 128 + 4 * lane + i]);
    }
  }
  __syncthreads();
  for (int r = warp; r < 128; r += kHadWarps) {
    scratch[static_cast<int64_t>(kb * 128 + r) * n_count + strip * 32 + lane] =
        tl[r][lane];
  }
}

// Pass 2 (columns): H128 along n per row, scale by svh, round to fp16.
// grid (ceil(n_count / 128 / 4), k).
__global__ void __launch_bounds__(kHadWarps * 32)
    exl3_dequant_had_n_kernel(const float* __restrict__ scratch,
                              const half* __restrict__ svh,
                              half* __restrict__ out, int n_start, int n_count,
                              int ldo, bool tr_out) {
  const int r = blockIdx.y;
  const int o = (blockIdx.x * kHadWarps + (threadIdx.x >> 5)) * 128 +
                (threadIdx.x & 31) * 4;
  if (o >= n_count) return;  // warp-uniform (n_count % 128 == 0)
  const float4 a = *reinterpret_cast<const float4*>(
      scratch + static_cast<int64_t>(r) * n_count + o);
  float v[4] = {a.x, a.y, a.z, a.w};
  fwht128(v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const half h = __float2half_rn(v[i] * __half2float(svh[n_start + o + i]));
    out[tr_out ? static_cast<int64_t>(o + i) * ldo + r : static_cast<int64_t>(r) * ldo + o + i] = h;
  }
}

OnecatStatus fail(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_INVALID_ARG;
}

}  // namespace

extern "C" OnecatStatus onecat_dequant_exl3_to_fp16(
    const OnecatDequantExl3Desc* desc, OnecatStream stream) {
  if (desc == nullptr) return fail("onecat_dequant_exl3_to_fp16: null desc");
  const OnecatDequantExl3Desc& d = *desc;
  if (d.k2 < 2 || d.k2 > 16 || d.codebook < kCb3Inst || d.codebook > kCbMul1 ||
      ((d.k2 & 1) && d.codebook != kCbMul1)) {
    return fail("onecat_dequant_exl3_to_fp16: k2 must be 2..16 (odd: mul1 only)");
  }
  if (d.k <= 0 || d.n_total <= 0 || d.n_count < 0 || d.n_start < 0 ||
      (d.k & 15) || (d.n_total & 15) || (d.n_start & 15) || (d.n_count & 15) ||
      d.n_start + d.n_count > d.n_total ||
      d.ldo < (d.out_transposed ? d.k : d.n_count)) {
    return fail("onecat_dequant_exl3_to_fp16: invalid shape (multiples of 16)");
  }
  if (d.n_count == 0) return ONECAT_OK;
  if (d.trellis == nullptr || d.out_fp16 == nullptr) {
    return fail("onecat_dequant_exl3_to_fp16: null pointer");
  }
  if (d.apply_hadamard &&
      ((d.k & 127) || (d.n_start & 127) || (d.n_count & 127) ||
       d.suh == nullptr || d.svh == nullptr || d.scratch == nullptr)) {
    return fail("onecat_dequant_exl3_to_fp16: hadamard needs 128-aligned k / columns, suh, svh, scratch");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_dequant_exl3_to_fp16");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  const auto* tr = static_cast<const uint32_t*>(d.trellis);
  const int ntn_total = d.n_total >> 4, tn_start = d.n_start >> 4;
  if (!d.apply_hadamard) {
    const int tn_count = d.n_count >> 4;
    exl3_dequant_inner_kernel<<<dim3((tn_count + 7) / 8, d.k >> 4), 256, 0, cs>>>(
        tr, static_cast<half*>(d.out_fp16), ntn_total, tn_start, tn_count, d.ldo,
        d.k2, d.codebook, d.out_transposed);
    return onecat::sm70::check_kernel_launch("exl3_dequant_inner");
  }
  exl3_dequant_had_k_kernel<<<dim3(d.n_count / 32, d.k / 128), kHadWarps * 32, 0, cs>>>(
      tr, static_cast<const half*>(d.suh), d.scratch, ntn_total, tn_start,
      d.n_count, d.k2, d.codebook);
  OnecatStatus st = onecat::sm70::check_kernel_launch("exl3_dequant_had_k");
  if (st != ONECAT_OK) return st;
  const int chunks = d.n_count / 128;
  exl3_dequant_had_n_kernel<<<dim3((chunks + kHadWarps - 1) / kHadWarps, d.k),
                              kHadWarps * 32, 0, cs>>>(
      d.scratch, static_cast<const half*>(d.svh), static_cast<half*>(d.out_fp16),
      d.n_start, d.n_count, d.ldo, d.out_transposed);
  return onecat::sm70::check_kernel_launch("exl3_dequant_had_n");
}
