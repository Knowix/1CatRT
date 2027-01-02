// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 (ExLlamaV3 trellis, mul1 codebook) routed-expert MoE for
// SM70, ported from 1CatAI/1CatRT PR #1792 (V1 exl3_moe_sm70.cu, commit
// 8fe588ee5) to pure CUDA and to half-bit rates: per-expert K2 = 2 * bits in
// {2, 3, 4, 5} (K = 1, 1.5, 2, 2.5). Weights are decoded on the fly from the
// trellis in ExLlamaV3's own tile layout (sm80 order, no repack) and
// multiplied with mma.m8n8k4 (fp32 accumulate); nothing is dequantized to
// memory.
//
// One slot = one (token, routed expert) pair, s = t * top_k + j; expert -1
// marks a slot this launch skips (expert parallelism).
//   pre : Xg'[s] = had128(x[t] * suh_g[e]), Xu' likewise            fp16
//   gemv: Y'[s] = X'[s] @ What[e] (gate + up in one launch)          fp32
//   mid : H[s] = had128(silu(had128(Yg') svh_g) (had128(Yu') svh_u) suh_d)
//   gemv: O'[s] = H[s] @ What_d[e]                                   fp32
//   post: out[t] = sum_j w[s] had128(O'[s]) svh_d[e]                 fp32
// with W = diag(suh) H128 What H128 diag(svh) (ExLlamaV3 get_weight_tensor).
// Every launch is shape-static and reads expert ids on the device, so the
// decode path is CUDA-graph capturable.
//
// Prefill (onecat_moe_exl3_forward_grouped, same desc and output): the slots
// are grouped per local expert into compact rows and each decoded trellis
// tile feeds the mma for all of the expert's rows (up to 64 per pass) instead
// of one slot; same k-split, k order, mma and reduction order per row as the
// per-slot gemv. It syncs once per token range to size the rows, so it is not
// graph capturable (refused while capturing). STRICT HYGIENE: zero Torch / ATen /
// c10 / Python, zero getenv, lmem == 0B on every kernel.

#include "../common/sm70_common.cuh"
#include "../common/exl3_trellis.cuh"
#include "../common/exl3_decode2.cuh"
#include "moe_exl3_layout.h"
#include "moe_exl3_rows2.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace {

using onecat::sm70::exl3::decode_column;
using onecat::sm70::exl3::fwht128;
using onecat::sm70::exl3::Geo;
using onecat::sm70::exl3::kCbMul1;
using onecat::sm70::exl3::LaneWin;
using onecat::sm70::exl3::LaneWords;
using onecat::sm70::exl3::mma884;
using onecat::sm70::exl3::perm_elem;
using onecat::sm70::exl3_layout::FwdLayout;
using onecat::sm70::exl3_layout::grouped_index_layout;
using onecat::sm70::exl3_layout::GroupedIdx;
using onecat::sm70::exl3_layout::rows_capacity;
using onecat::sm70::exl3_layout::rows_layout;
static_assert(sizeof(half) == onecat::sm70::exl3_layout::kHalfBytes, "fp16 size");

constexpr int kWarps = 4;      // gemv: warps per block, each a k-slice
constexpr int kMinBlocks = 8;  // gemv: blocks per SM (caps regs at 64; no spill)
constexpr int kPrefetch = 2;   // gemv: k-tiles whose words are in flight
constexpr int kGlueWarps = 4;  // glue kernels: one warp per 128-chunk
constexpr int kMaxKSplit = 8;
constexpr int kMaxGridY = 65535;
constexpr int kMinK2 = 2;
constexpr int kMaxK2 = 5;

// One projection of a launch (a fused gate + up launch carries two).
struct Proj {
  const uint32_t* trellis;
  const int64_t* offs;  // [E] word offset of each expert
  const int32_t* k2;    // [E] half-bit rate (unused by fixed-K2 kernels)
  const half* x;        // [S, k]
  float* y;             // [ksplit, S, n]
};

struct GemvArgs {
  Proj a, b;            // b used for blockIdx.y >= ny (second projection)
  const int32_t* slot_expert;  // per-slot mode
  const int32_t* group_expert; // grouped mode
  const int32_t* group_rows;   // [G * 8]
  int32_t ny;           // S (per-slot) or G (grouped)
  int32_t k, n, ksplit;
  int64_t split_stride; // S * n
};

// Lane roles in the m8n8k4 quad-pair layout (PR #1792): lane covers column
// c of tile t of the 32-column strip and holds A row `row`.
struct LaneRole {
  int q, t, c, row;
  __device__ __forceinline__ LaneRole() {
    const int lane = threadIdx.x & 31;
    q = (lane >> 2) & 3;
    const int nw = 8 * q + (lane >> 4) * 4 + (lane & 3);
    t = nw >> 4;
    c = nw & 15;
    row = (lane >> 4) * 4 + (lane & 3);
  }
};

__device__ __forceinline__ void warp_range(int lo, int hi, int warp, int& a,
                                           int& b) {
  const int len = hi - lo, per = (len + kWarps - 1) / kWarps;
  a = lo + min(warp * per, len);
  b = lo + min((warp + 1) * per, len);
}

// Accumulate k-tiles [a, b) of this lane's column into d; `on` gates the A
// row (activations of rows the lane does not own are zero).
template <int K2, int CB>
__device__ __forceinline__ void mma_ktiles(float (&d)[8],
                                           const uint32_t* __restrict__ p0,
                                           int64_t stride,
                                           const half* __restrict__ xr,
                                           bool on, int a, int b,
                                           const LaneWin<K2>& win) {
  for (int tk0 = a; tk0 < b; tk0 += kPrefetch) {
    LaneWords<K2> lw[kPrefetch];
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (tk0 + p < b) {
        lw[p].load(p0 + static_cast<int64_t>(tk0 + p) * stride, win);
      } else {
        lw[p].zero();
      }
    }
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      if (tk0 + p >= b) break;
      const half* xt = xr + (tk0 + p) * 16;
      const uint4 lo = on ? __ldg(reinterpret_cast<const uint4*>(xt))
                          : make_uint4(0u, 0u, 0u, 0u);
      const uint4 hi = on ? __ldg(reinterpret_cast<const uint4*>(xt + 8))
                          : make_uint4(0u, 0u, 0u, 0u);
      const uint32_t xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      uint32_t bb[4][2];
      decode_column<K2, CB>(lw[p], win.o0, bb);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        // Run u holds rows (2u, 2u+1, 2u+8, 2u+9): A = activation pairs u, u+4.
        const uint32_t av[2] = {xw[u], xw[u + 4]};
        mma884(d, av, bb[u]);
      }
    }
  }
}

// One block's share of one slot: columns n0 .. n0 + 31 of y = x @ What over
// k-tiles [tk_lo, tk_hi).
template <int K2, int CB>
__device__ __forceinline__ void gemv_slot(const uint32_t* __restrict__ tr,
                                          const half* __restrict__ xr,
                                          float* __restrict__ yr, int n0,
                                          int ntn, int tk_lo, int tk_hi,
                                          float (&red)[kWarps][32]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const LaneRole r;
  const LaneWin<K2> win(r.c);
  constexpr int kTW = Geo<K2>::kTW;
  const uint32_t* p0 = tr + static_cast<int64_t>((n0 >> 4) + r.t) * kTW;
  int a, b;
  warp_range(tk_lo, tk_hi, warp, a, b);
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  mma_ktiles<K2, CB>(d, p0, static_cast<int64_t>(ntn) * kTW, xr, r.row == 0,
                     a, b, win);
  if (lane < 16 && !(lane & 1)) {
    red[warp][8 * r.q + (lane & 2)] = d[0];
    red[warp][8 * r.q + (lane & 2) + 1] = d[1];
    red[warp][8 * r.q + 4 + (lane & 2)] = d[4];
    red[warp][8 * r.q + 4 + (lane & 2) + 1] = d[5];
  }
  __syncthreads();
  if (threadIdx.x < 32) {
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][threadIdx.x];
    yr[n0 + threadIdx.x] = acc;
  }
}

// One block's share of one group: <= 8 slots gr[0..7] (-1 = empty row) of
// one expert; the tiles are decoded once for all eight rows.
template <int K2, int CB>
__device__ __forceinline__ void gemv_group(const uint32_t* __restrict__ tr,
                                           const int32_t* __restrict__ gr,
                                           const half* __restrict__ x,
                                           float* __restrict__ y, int k, int n,
                                           int n0, int ntn, int tk_lo,
                                           int tk_hi,
                                           float (&red)[kWarps][8][32]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const LaneRole r;
  const LaneWin<K2> win(r.c);
  constexpr int kTW = Geo<K2>::kTW;
  const int slot = gr[r.row];
  const half* xr = x + static_cast<int64_t>(slot < 0 ? 0 : slot) * k;
  const uint32_t* p0 = tr + static_cast<int64_t>((n0 >> 4) + r.t) * kTW;
  int a, b;
  warp_range(tk_lo, tk_hi, warp, a, b);
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  mma_ktiles<K2, CB>(d, p0, static_cast<int64_t>(ntn) * kTW, xr, slot >= 0,
                     a, b, win);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
       [8 * r.q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[i];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < 256; e += kWarps * 32) {
    const int m = e >> 5, nn = e & 31;
    const int so = gr[m];
    if (so < 0) continue;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
    y[static_cast<int64_t>(so) * n + n0 + nn] = acc;
  }
}

__device__ __forceinline__ void ksplit_range(const GemvArgs& g, int& lo,
                                             int& hi) {
  const int ktiles = g.k >> 4;
  const int per = (ktiles + g.ksplit - 1) / g.ksplit;
  lo = min(static_cast<int>(blockIdx.z) * per, ktiles);
  hi = min(lo + per, ktiles);
}

// K2F = 0: per-expert rate from p.k2[e] (block-uniform switch); else fixed.
#define EXL3_K2_DISPATCH(K2F, KB, CALL)                            \
  if constexpr ((K2F) != 0) {                                      \
    CALL(K2F);                                                     \
  } else {                                                         \
    switch (KB) {                                                  \
      case 2: CALL(2); break;                                      \
      case 3: CALL(3); break;                                      \
      case 4: CALL(4); break;                                      \
      case 5: CALL(5); break;                                      \
      default: break;                                              \
    }                                                              \
  }

// grid (n / 32, S or 2S, ksplit): slot s multiplies expert slot_expert[s].
template <int K2F>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
    exl3_moe_gemv_kernel(const GemvArgs g) {
  int s = blockIdx.y;
  Proj p = g.a;
  if (s >= g.ny) {
    s -= g.ny;
    p = g.b;
  }
  const int e = g.slot_expert[s];
  if (e < 0) return;
  int lo, hi;
  ksplit_range(g, lo, hi);
  const uint32_t* tr = p.trellis + p.offs[e];
  const half* xr = p.x + static_cast<int64_t>(s) * g.k;
  float* yr = p.y + blockIdx.z * g.split_stride + static_cast<int64_t>(s) * g.n;
  const int n0 = blockIdx.x * 32, ntn = g.n >> 4;
  __shared__ float red[kWarps][32];
#define EXL3_SLOT(KK) gemv_slot<KK, kCbMul1>(tr, xr, yr, n0, ntn, lo, hi, red)
  EXL3_K2_DISPATCH(K2F, (K2F != 0 ? 0 : p.k2[e]), EXL3_SLOT)
#undef EXL3_SLOT
}

// grid (n / 32, G or 2G, ksplit): group g = rows group_rows[g * 8 ..] of
// expert group_expert[g].
template <int K2F>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
    exl3_moe_group_kernel(const GemvArgs g) {
  int gi = blockIdx.y;
  Proj p = g.a;
  if (gi >= g.ny) {
    gi -= g.ny;
    p = g.b;
  }
  const int32_t* gr = g.group_rows + static_cast<int64_t>(gi) * 8;
  const int e = g.group_expert[gi];
  if (e < 0 || gr[0] < 0) return;
  int lo, hi;
  ksplit_range(g, lo, hi);
  const uint32_t* tr = p.trellis + p.offs[e];
  float* yz = p.y + blockIdx.z * g.split_stride;
  const int n0 = blockIdx.x * 32, ntn = g.n >> 4;
  __shared__ float red[kWarps][8][32];
#define EXL3_GROUP(KK) \
  gemv_group<KK, kCbMul1>(tr, gr, p.x, yz, g.k, g.n, n0, ntn, lo, hi, red)
  EXL3_K2_DISPATCH(K2F, (K2F != 0 ? 0 : p.k2[e]), EXL3_GROUP)
#undef EXL3_GROUP
}

// ---- grouped (prefill) GEMM: every row of one expert per decoded tile ----
//
// One block = one expert x one 32-column strip x one k-split share. Each
// k-tile of the strip is decoded ONCE into the mma B registers and reused for
// up to MG groups of 8 rows (MG * 4 mma.m8n8k4); experts with more than 8 * MG
// rows take further passes. The k-split across warps (warp_range), the k-tile
// order of every row, the fp32 mma accumulation and the fixed w = 0..3 warp
// reduction are those of gemv_slot / gemv_group, and m8n8k4 rows are
// independent, so each row is meant to be bit-identical to the per-slot path
// (checked by test_exl3_prefill).

template <int MG>
struct RowsMinBlocks {  // caps registers at 128 / 255 (MG 2 spills at 80; ptxas -v)
  static constexpr int v = MG <= 4 ? 4 : 2;
};

struct RowsArgs {
  Proj a, b;             // b used for blockIdx.y >= ne (second projection)
  const int32_t* offs;   // [ne + 1] first compact row of each local expert
  int32_t ne;            // local experts
  int32_t k, n, ksplit;
  int64_t split_stride;  // rows * n
};

template <int K2, int CB, int MG>
__device__ __forceinline__ void gemm_rows(const uint32_t* __restrict__ tr,
                                          const half* __restrict__ x,
                                          float* __restrict__ y, int cnt, int k,
                                          int n, int n0, int ntn, int tk_lo,
                                          int tk_hi,
                                          float (&red)[kWarps][8 * MG][32]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const LaneRole r;
  const LaneWin<K2> win(r.c);
  constexpr int kTW = Geo<K2>::kTW;
  const uint32_t* p0 = tr + static_cast<int64_t>((n0 >> 4) + r.t) * kTW;
  const int64_t stride = static_cast<int64_t>(ntn) * kTW;
  int a, b;
  warp_range(tk_lo, tk_hi, warp, a, b);
  for (int r0 = 0; r0 < cnt; r0 += 8 * MG) {  // block-uniform passes
    const int ng = min(MG, (cnt - r0 + 7) >> 3);
    float d[MG][8];
#pragma unroll
    for (int gi = 0; gi < MG; ++gi) {
#pragma unroll
      for (int i = 0; i < 8; ++i) d[gi][i] = 0.f;
    }
    for (int tk0 = a; tk0 < b; tk0 += kPrefetch) {
      LaneWords<K2> lw[kPrefetch];
#pragma unroll
      for (int p = 0; p < kPrefetch; ++p) {
        if (tk0 + p < b) {
          lw[p].load(p0 + static_cast<int64_t>(tk0 + p) * stride, win);
        } else {
          lw[p].zero();
        }
      }
#pragma unroll
      for (int p = 0; p < kPrefetch; ++p) {
        if (tk0 + p >= b) break;
        uint32_t bb[4][2];
        decode_column<K2, CB>(lw[p], win.o0, bb);
#pragma unroll
        for (int gi = 0; gi < MG; ++gi) {
          if (gi >= ng) break;  // block-uniform
          const int row = r0 + 8 * gi + r.row;
          const bool on = row < cnt;
          const half* xt = x + static_cast<int64_t>(on ? row : 0) * k + (tk0 + p) * 16;
          const uint4 lo = on ? __ldg(reinterpret_cast<const uint4*>(xt))
                              : make_uint4(0u, 0u, 0u, 0u);
          const uint4 hi = on ? __ldg(reinterpret_cast<const uint4*>(xt + 8))
                              : make_uint4(0u, 0u, 0u, 0u);
          const uint32_t xw[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const uint32_t av[2] = {xw[u], xw[u + 4]};
            mma884(d[gi], av, bb[u]);
          }
        }
      }
    }
#pragma unroll
    for (int gi = 0; gi < MG; ++gi) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        red[warp][8 * gi + (lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
           [8 * r.q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[gi][i];
      }
    }
    __syncthreads();
    for (int e = threadIdx.x; e < 8 * MG * 32; e += kWarps * 32) {
      const int m = e >> 5, nn = e & 31;
      if (r0 + m >= cnt) continue;
      float acc = 0.f;
#pragma unroll
      for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
      y[static_cast<int64_t>(r0 + m) * n + n0 + nn] = acc;
    }
    __syncthreads();  // red is rewritten by the next pass
  }
}

// grid (n / 32, ne or 2 ne, ksplit): expert e's rows offs[e] .. offs[e + 1].
template <int K2F, int MG>
__global__ void __launch_bounds__(kWarps * 32, RowsMinBlocks<MG>::v)
    exl3_moe_rows_kernel(const RowsArgs g) {
  int e = blockIdx.y;
  Proj p = g.a;
  if (e >= g.ne) {
    e -= g.ne;
    p = g.b;
  }
  const int r_lo = g.offs[e], cnt = g.offs[e + 1] - r_lo;
  if (cnt <= 0) return;
  const int ktiles = g.k >> 4;
  const int per = (ktiles + g.ksplit - 1) / g.ksplit;
  const int lo = min(static_cast<int>(blockIdx.z) * per, ktiles);
  const int hi = min(lo + per, ktiles);
  const uint32_t* tr = p.trellis + p.offs[e];
  const half* x = p.x + static_cast<int64_t>(r_lo) * g.k;
  float* y = p.y + blockIdx.z * g.split_stride + static_cast<int64_t>(r_lo) * g.n;
  const int n0 = blockIdx.x * 32, ntn = g.n >> 4;
  __shared__ float red[kWarps][8 * MG][32];
#define EXL3_ROWS(KK) \
  gemm_rows<KK, kCbMul1, MG>(tr, x, y, cnt, g.k, g.n, n0, ntn, lo, hi, red)
  EXL3_K2_DISPATCH(K2F, (K2F != 0 ? 0 : p.k2[e]), EXL3_ROWS)
#undef EXL3_ROWS
}
#undef EXL3_K2_DISPATCH

// ---- glue (pre / mid / post), one warp per 128-chunk ----

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  onecat::sm70::exl3::H2U32 a, b;
  a.u = r.x;
  b.u = r.y;
  const float2 f0 = __half22float2(a.h), f1 = __half22float2(b.h);
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

__device__ __forceinline__ void store4h(half* p, const float (&v)[4]) {
  onecat::sm70::exl3::H2U32 a, b;
  a.h = __floats2half2_rn(v[0], v[1]);
  b.h = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint2*>(p) = make_uint2(a.u, b.u);
}

// Row elements o .. o + 3: natural order, or (PERM) the pair order of each 16-element k-tile that the
// decode2 kernels read (perm_elem). The stored values are the same.
template <bool PERM>
__device__ __forceinline__ void store_row4h(half* row, int o, const float (&v)[4]) {
  if constexpr (PERM) {
    onecat::sm70::exl3::H2U32 a, b;
    a.h = __floats2half2_rn(v[0], v[1]);
    b.h = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint32_t*>(row + perm_elem(o)) = a.u;
    *reinterpret_cast<uint32_t*>(row + perm_elem(o + 2)) = b.u;
  } else {
    store4h(row + o, v);
  }
}

// Widths are multiples of 128, so `o >= width` is warp-uniform and a warp
// past the end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

int glue_blocks(int width) { return (width / 128 + kGlueWarps - 1) / kGlueWarps; }

// The glue math of the grouped prefill kernels (row = compact row r): the same
// operations, in the same order, as the per-slot kernels below (left as they
// were, so their SASS is unchanged); test_exl3_moe checks the two paths agree
// bit for bit. Pointers are already at the row / expert.

// xg = had128(x * suh_g), xu = had128(x * suh_u) at columns o .. o + 3.
template <bool PERM>
__device__ __forceinline__ void pre_glue(const half* __restrict__ xt,
                                         const half* __restrict__ sg_e,
                                         const half* __restrict__ su_e,
                                         half* __restrict__ xg_r,
                                         half* __restrict__ xu_r, int o) {
  float x4[4], g[4], v[4];
  load4h(xt + o, x4);
  load4h(sg_e + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
  fwht128(v);
  store_row4h<PERM>(xg_r, o, v);
  load4h(su_e + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
  fwht128(v);
  store_row4h<PERM>(xu_r, o, v);
}

// h = had128(silu(clamp(had128(yg) svh_g)) clamp(had128(yu) svh_u) suh_d),
// summing the split-K partials (stride split_stride) in z order first.
template <bool PERM>
__device__ __forceinline__ void mid_glue(const float* __restrict__ yg_r,
                                         const float* __restrict__ yu_r,
                                         const half* __restrict__ svg_e,
                                         const half* __restrict__ svu_e,
                                         const half* __restrict__ sud_e,
                                         half* __restrict__ h_r, float limit,
                                         int ksplit, int64_t split_stride,
                                         int o) {
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f};
  float sg[4], su[4], sd[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
    const int64_t r = z * split_stride + o;
    const float4 a = *reinterpret_cast<const float4*>(yg_r + r);
    const float4 b = *reinterpret_cast<const float4*>(yu_r + r);
    g[0] += a.x; g[1] += a.y; g[2] += a.z; g[3] += a.w;
    u[0] += b.x; u[1] += b.y; u[2] += b.z; u[3] += b.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(svg_e + o, sg);
  load4h(svu_e + o, su);
  load4h(sud_e + o, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (limit > 0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store_row4h<PERM>(h_r, o, g);
}

// acc += w * had128(sum_z yd) * svh_d for one (token, expert) pair.
__device__ __forceinline__ void post_glue(const float* __restrict__ yd_r,
                                          const half* __restrict__ sv_e,
                                          float ww, int ksplit,
                                          int64_t split_stride, int o,
                                          float (&acc)[4]) {
  float v[4] = {0.f, 0.f, 0.f, 0.f}, sv[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
    const float4 a = *reinterpret_cast<const float4*>(yd_r + z * split_stride + o);
    v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
  }
  fwht128(v);
  load4h(sv_e + o, sv);
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_pre_kernel(const half* __restrict__ x, const int32_t* __restrict__ eid,
                        const half* __restrict__ suh_g,
                        const half* __restrict__ suh_u, half* __restrict__ xg,
                        half* __restrict__ xu, int k, int top_k) {
  const int s = blockIdx.y;
  const int e = eid[s];
  if (e < 0) return;
  const int o = glue_offset();
  if (o >= k) return;
  float x4[4], g[4], v[4];
  load4h(x + static_cast<int64_t>(s / top_k) * k + o, x4);
  load4h(suh_g + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
  fwht128(v);
  store4h(xg + static_cast<int64_t>(s) * k + o, v);
  load4h(suh_u + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
  fwht128(v);
  store4h(xu + static_cast<int64_t>(s) * k + o, v);
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_mid_kernel(const float* __restrict__ yg, const float* __restrict__ yu,
                        const int32_t* __restrict__ eid,
                        const half* __restrict__ svh_g,
                        const half* __restrict__ svh_u,
                        const half* __restrict__ suh_d, half* __restrict__ h,
                        int n, float limit, int ksplit, int64_t split_stride) {
  const int s = blockIdx.y;
  if (eid[s] < 0) return;
  const int o = glue_offset();
  if (o >= n) return;
  const int64_t e = static_cast<int64_t>(eid[s]) * n + o;
  float g[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f};
  float sg[4], su[4], sd[4];
  for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
    const int64_t r = z * split_stride + static_cast<int64_t>(s) * n + o;
    const float4 a = *reinterpret_cast<const float4*>(yg + r);
    const float4 b = *reinterpret_cast<const float4*>(yu + r);
    g[0] += a.x; g[1] += a.y; g[2] += a.z; g[3] += a.w;
    u[0] += b.x; u[1] += b.y; u[2] += b.z; u[3] += b.w;
  }
  fwht128(g);
  fwht128(u);
  load4h(svh_g + e, sg);
  load4h(svh_u + e, su);
  load4h(suh_d + e, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float gg = g[i] * sg[i], uu = u[i] * su[i];
    if (limit > 0.f) {  // clamped SwiGLU (DeepSeek-V4.1: gate <= limit, |up| <= limit)
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store4h(h + static_cast<int64_t>(s) * n + o, g);
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_post_kernel(const float* __restrict__ yd,
                         const int32_t* __restrict__ eid,
                         const float* __restrict__ w,
                         const half* __restrict__ svh_d, float* __restrict__ out,
                         int n, int top_k, int ksplit, int64_t split_stride) {
  const int t = blockIdx.y;
  const int o = glue_offset();
  if (o >= n) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < top_k; ++j) {
    const int s = t * top_k + j;
    const int e = eid[s];
    if (e < 0) continue;  // warp-uniform: every lane reads the same slot
    float v[4] = {0.f, 0.f, 0.f, 0.f}, sv[4];
    for (int z = 0; z < ksplit; ++z) {  // split-K partials, fixed order
      const float4 a = *reinterpret_cast<const float4*>(
          yd + z * split_stride + static_cast<int64_t>(s) * n + o);
      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
    }
    fwht128(v);
    load4h(svh_d + static_cast<int64_t>(e) * n + o, sv);
    const float ww = w[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
  }
  *reinterpret_cast<float4*>(out + static_cast<int64_t>(t) * n + o) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// ---- grouped (prefill) path: the slots of each local expert as compact rows ----
//
// route: rows are expert-major (expert 0's slots first, each expert's in
// ascending slot order), built with integer counts and a ballot scan only, so
// the layout is a pure function of the ids. offs[e] .. offs[e + 1] are expert
// e's rows; row_slot / row_expert map a row back, slot_row maps a slot to its
// row (-1: other rank or an id outside 0 .. E - 1).

constexpr int kRouteThreads = 1024;

__global__ void __launch_bounds__(kRouteThreads)
    exl3_route_count_kernel(const int32_t* __restrict__ eid, int S, int E,
                            int32_t* __restrict__ offs,
                            int32_t* __restrict__ slot_row) {
  extern __shared__ int32_t hist[];  // [E]
  for (int i = threadIdx.x; i < E; i += blockDim.x) hist[i] = 0;
  __syncthreads();
  for (int s = threadIdx.x; s < S; s += blockDim.x) {
    slot_row[s] = -1;
    const int e = eid[s];
    if (e >= 0 && e < E) atomicAdd(&hist[e], 1);  // integer count: order-free
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    int acc = 0;
    for (int e = 0; e < E; ++e) {
      offs[e] = acc;
      acc += hist[e];
    }
    offs[E] = acc;
  }
}

// One warp per local expert: a ballot scan over the slots in ascending order.
__global__ void __launch_bounds__(32)
    exl3_route_scatter_kernel(const int32_t* __restrict__ eid, int S,
                              const int32_t* __restrict__ offs,
                              int32_t* __restrict__ row_slot,
                              int32_t* __restrict__ row_expert,
                              int32_t* __restrict__ slot_row) {
  const int e = blockIdx.x, lane = threadIdx.x;
  int row = offs[e];
  for (int b = 0; b < S; b += 32) {
    const int s = b + lane;
    const bool hit = s < S && eid[s] == e;
    const unsigned m = __ballot_sync(0xffffffffu, hit);
    if (hit) {
      const int r = row + __popc(m & ((1u << lane) - 1u));
      row_slot[r] = s;
      row_expert[r] = e;
      slot_row[s] = r;
    }
    row += __popc(m);
  }
}

template <bool PERM>
__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_pre_rows_kernel(const half* __restrict__ x,
                             const int32_t* __restrict__ row_slot,
                             const int32_t* __restrict__ row_expert,
                             const half* __restrict__ suh_g,
                             const half* __restrict__ suh_u, half* __restrict__ xg,
                             half* __restrict__ xu, int k, int top_k) {
  const int r = blockIdx.y;
  const int o = glue_offset();
  if (o >= k) return;
  const int s = row_slot[r], e = row_expert[r];
  pre_glue<PERM>(x + static_cast<int64_t>(s / top_k) * k, suh_g + static_cast<int64_t>(e) * k,
           suh_u + static_cast<int64_t>(e) * k, xg + static_cast<int64_t>(r) * k,
           xu + static_cast<int64_t>(r) * k, o);
}

template <bool PERM>
__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_mid_rows_kernel(const float* __restrict__ yg,
                             const float* __restrict__ yu,
                             const int32_t* __restrict__ row_expert,
                             const half* __restrict__ svh_g,
                             const half* __restrict__ svh_u,
                             const half* __restrict__ suh_d, half* __restrict__ h,
                             int n, float limit, int ksplit, int64_t split_stride) {
  const int r = blockIdx.y;
  if (row_expert[r] < 0) return;  // never (rows are local); mirrors the per-slot kernel
  const int o = glue_offset();
  if (o >= n) return;
  const int64_t e = static_cast<int64_t>(row_expert[r]) * n;
  const int64_t rr = static_cast<int64_t>(r) * n;
  mid_glue<PERM>(yg + rr, yu + rr, svh_g + e, svh_u + e, suh_d + e, h + rr, limit, ksplit,
           split_stride, o);
}

// out[t] = sum_j over the token's local slots in j order (as the per-slot post).
__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_post_rows_kernel(const float* __restrict__ yd,
                              const int32_t* __restrict__ eid,
                              const int32_t* __restrict__ slot_row,
                              const float* __restrict__ w,
                              const half* __restrict__ svh_d,
                              float* __restrict__ out, int n, int top_k,
                              int ksplit, int64_t split_stride) {
  const int t = blockIdx.y;
  const int o = glue_offset();
  if (o >= n) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < top_k; ++j) {
    const int s = t * top_k + j;
    const int r = slot_row[s];
    if (r < 0) continue;  // warp-uniform: every lane reads the same slot
    post_glue(yd + static_cast<int64_t>(r) * n, svh_d + static_cast<int64_t>(eid[s]) * n,
              w[s], ksplit, split_stride, o, acc);
  }
  *reinterpret_cast<float4*>(out + static_cast<int64_t>(t) * n + o) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// ---- host launchers ----

OnecatStatus fail(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_INVALID_ARG;
}

template <int K2F>
void launch_gemv_t(const GemvArgs& g, bool grouped, bool two,
                   cudaStream_t st) {
  const dim3 grid(g.n / 32, two ? 2 * g.ny : g.ny, g.ksplit);
  if (grouped) {
    exl3_moe_group_kernel<K2F><<<grid, kWarps * 32, 0, st>>>(g);
  } else {
    exl3_moe_gemv_kernel<K2F><<<grid, kWarps * 32, 0, st>>>(g);
  }
}

OnecatStatus launch_gemv(const GemvArgs& g, int uniform_k2, bool grouped,
                         bool two, cudaStream_t st) {
  switch (uniform_k2) {
    case 0: launch_gemv_t<0>(g, grouped, two, st); break;
    case 2: launch_gemv_t<2>(g, grouped, two, st); break;
    case 3: launch_gemv_t<3>(g, grouped, two, st); break;
    case 4: launch_gemv_t<4>(g, grouped, two, st); break;
    case 5: launch_gemv_t<5>(g, grouped, two, st); break;
    default: return fail("exl3 gemv: uniform_k2 must be 0 or 2..5");
  }
  return onecat::sm70::check_kernel_launch("exl3_moe_gemv");
}

OnecatStatus check_gemm_shape(int k, int n, int ksplit, int ny, bool two) {
  if (k <= 0 || n <= 0 || (k & 15) || (n & 31)) {
    return fail("exl3 gemv: k must be a multiple of 16 and n of 32");
  }
  if (ksplit < 1 || ksplit > kMaxKSplit || ksplit > (k >> 4)) {
    return fail("exl3 gemv: ksplit must be 1..8 and <= k / 16");
  }
  if ((two ? 2 * ny : ny) > kMaxGridY) {
    return fail("exl3 gemv: too many slots / groups for one launch");
  }
  return ONECAT_OK;
}

FwdLayout forward_layout(const OnecatMoeExl3Desc& d) {
  return rows_layout(static_cast<size_t>(d.num_tokens) * d.top_k, d.hidden_size,
                     d.intermediate_size, d.ksplit);
}

OnecatStatus check_forward(const OnecatMoeExl3Desc* d) {
  if (d == nullptr) return fail("onecat_moe_exl3_forward: null desc");
  if (d->num_tokens < 0 || d->top_k < 0 || d->num_experts <= 0 ||
      d->hidden_size <= 0 || d->intermediate_size <= 0) {
    return fail("onecat_moe_exl3_forward: invalid dimensions");
  }
  if ((d->hidden_size & 127) || (d->intermediate_size & 127)) {
    return fail("onecat_moe_exl3_forward: hidden / intermediate must be multiples of 128");
  }
  if (d->codebook != kCbMul1) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (d->ksplit < 1 || d->ksplit > kMaxKSplit) {
    return fail("onecat_moe_exl3_forward: ksplit must be 1..8");
  }
  if (d->uniform_k2 != 0 && (d->uniform_k2 < kMinK2 || d->uniform_k2 > kMaxK2)) {
    return fail("onecat_moe_exl3_forward: uniform_k2 must be 0 or 2..5");
  }
  return ONECAT_OK;
}

bool forward_ptrs_ok(const OnecatMoeExl3Desc& d) {
  return !(d.output == nullptr || d.hidden_states == nullptr || d.expert_ids == nullptr ||
           d.expert_weights == nullptr || d.w1_trellis == nullptr ||
           d.w3_trellis == nullptr || d.w2_trellis == nullptr ||
           d.w13_offsets == nullptr || d.w2_offsets == nullptr ||
           (d.uniform_k2 == 0 && (d.w13_k2 == nullptr || d.w2_k2 == nullptr)) ||
           d.w1_suh == nullptr || d.w1_svh == nullptr || d.w3_suh == nullptr ||
           d.w3_svh == nullptr || d.w2_suh == nullptr || d.w2_svh == nullptr);
}

// ---- grouped (prefill) host side ----

constexpr int kMaxRouteExperts = 12288;  // route_count histogram: E * 4 B of smem

template <int K2F, int MG>
void launch_rows_t(const RowsArgs& g, bool two, cudaStream_t st) {
  const dim3 grid(g.n / 32, two ? 2 * g.ne : g.ne, g.ksplit);
  exl3_moe_rows_kernel<K2F, MG><<<grid, kWarps * 32, 0, st>>>(g);
}

template <int MG>
OnecatStatus launch_rows_mg(const RowsArgs& g, int uniform_k2, bool two,
                            cudaStream_t st) {
  switch (uniform_k2) {
    case 0: launch_rows_t<0, MG>(g, two, st); break;
    case 2: launch_rows_t<2, MG>(g, two, st); break;
    case 3: launch_rows_t<3, MG>(g, two, st); break;
    case 4: launch_rows_t<4, MG>(g, two, st); break;
    case 5: launch_rows_t<5, MG>(g, two, st); break;
    default: return fail("exl3 rows: uniform_k2 must be 0 or 2..5");
  }
  return onecat::sm70::check_kernel_launch("exl3_moe_rows");
}

// Groups of 8 rows per decoded tile, from the mean rows per expert. Any MG
// gives the same bits (rows are independent); it only trades registers
// (occupancy) against re-decoding the tiles for experts with more rows.
OnecatStatus launch_rows(const RowsArgs& g, int uniform_k2, int rows, bool two,
                         cudaStream_t st) {
  const int mean = (rows + g.ne - 1) / g.ne;
  if (mean <= 16) return launch_rows_mg<2>(g, uniform_k2, two, st);
  if (mean <= 32) return launch_rows_mg<4>(g, uniform_k2, two, st);
  return launch_rows_mg<8>(g, uniform_k2, two, st);
}

// The same rows GEMM on decode2's lanes (moe_exl3_rows2.cu); x in pair order. Same bits.
OnecatStatus launch_rows2(const RowsArgs& g, int uniform_k2, int groups, bool two, cudaStream_t st) {
  namespace r2 = onecat::sm70::exl3_rows2;
  const auto proj = [](const Proj& p) { return r2::Proj{p.trellis, p.offs, p.k2, p.x, p.y}; };
  return r2::launch(r2::Args{proj(g.a), proj(g.b), g.offs, g.ne, g.k, g.n, g.ksplit, uniform_k2,
                             g.split_stride},
                    groups, two, st);
}

template <bool PERM>
void launch_pre_rows(const OnecatMoeExl3Desc& d, int t0, int L, const int32_t* row_slot,
                     const int32_t* row_expert, half* xg, half* xu, cudaStream_t cs) {
  const int H = d.hidden_size;
  exl3_moe_pre_rows_kernel<PERM><<<dim3(glue_blocks(H), L), kGlueWarps * 32, 0, cs>>>(
      static_cast<const half*>(d.hidden_states) + static_cast<int64_t>(t0) * H, row_slot, row_expert,
      static_cast<const half*>(d.w1_suh), static_cast<const half*>(d.w3_suh), xg, xu, H, d.top_k);
}

template <bool PERM>
void launch_mid_rows(const OnecatMoeExl3Desc& d, int L, const float* yg, const float* yu,
                     const int32_t* row_expert, half* hb, cudaStream_t cs) {
  const int I = d.intermediate_size;
  exl3_moe_mid_rows_kernel<PERM><<<dim3(glue_blocks(I), L), kGlueWarps * 32, 0, cs>>>(
      yg, yu, row_expert, static_cast<const half*>(d.w1_svh), static_cast<const half*>(d.w3_svh),
      static_cast<const half*>(d.w2_suh), hb, I, d.swiglu_limit, d.ksplit, static_cast<int64_t>(L) * I);
}

bool stream_capturing(cudaStream_t cs) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  return cudaStreamIsCapturing(cs, &cap) == cudaSuccess &&
         cap != cudaStreamCaptureStatusNone;
}

// Tokens t0 .. t0 + nt - 1 whose L local rows are already routed into gx. decode2: the rows GEMMs run
// on moe_exl3_rows2.cu with `groups` groups of 8 rows per decoded tile, else exl3_moe_rows_kernel.
OnecatStatus grouped_run(const OnecatMoeExl3Desc& d, int t0, int nt, int L,
                         const int32_t* offs, const int32_t* slot_row,
                         const int32_t* row_slot, const int32_t* row_expert,
                         char* rws, bool decode2, int groups, cudaStream_t cs) {
  const int H = d.hidden_size, I = d.intermediate_size, top_k = d.top_k;
  const int32_t* eid = d.expert_ids + static_cast<int64_t>(t0) * top_k;
  const FwdLayout R = rows_layout(static_cast<size_t>(L), H, I, d.ksplit);
  half* xg = reinterpret_cast<half*>(rws + R.xg);
  half* xu = reinterpret_cast<half*>(rws + R.xu);
  float* yg = reinterpret_cast<float*>(rws + R.yg);
  float* yu = reinterpret_cast<float*>(rws + R.yu);
  half* hb = reinterpret_cast<half*>(rws + R.h);
  float* yd = reinterpret_cast<float*>(rws + R.yd);
  const auto rows = [&](const RowsArgs& g, bool two) {
    return decode2 ? launch_rows2(g, d.uniform_k2, groups, two, cs) : launch_rows(g, d.uniform_k2, L, two, cs);
  };
  OnecatStatus st;
  if (L > 0) {
    if (decode2) {
      launch_pre_rows<true>(d, t0, L, row_slot, row_expert, xg, xu, cs);
    } else {
      launch_pre_rows<false>(d, t0, L, row_slot, row_expert, xg, xu, cs);
    }
    if ((st = onecat::sm70::check_kernel_launch("exl3_moe_pre_rows")) != ONECAT_OK) return st;
    RowsArgs g{};
    g.a = Proj{static_cast<const uint32_t*>(d.w1_trellis), d.w13_offsets, d.w13_k2, xg, yg};
    g.b = Proj{static_cast<const uint32_t*>(d.w3_trellis), d.w13_offsets, d.w13_k2, xu, yu};
    g.offs = offs;
    g.ne = d.num_experts;
    g.k = H;
    g.n = I;
    g.ksplit = d.ksplit;
    g.split_stride = static_cast<int64_t>(L) * I;
    if ((st = rows(g, true)) != ONECAT_OK) return st;
    if (decode2) {
      launch_mid_rows<true>(d, L, yg, yu, row_expert, hb, cs);
    } else {
      launch_mid_rows<false>(d, L, yg, yu, row_expert, hb, cs);
    }
    if ((st = onecat::sm70::check_kernel_launch("exl3_moe_mid_rows")) != ONECAT_OK) return st;
    g.a = Proj{static_cast<const uint32_t*>(d.w2_trellis), d.w2_offsets, d.w2_k2, hb, yd};
    g.b = g.a;
    g.k = I;
    g.n = H;
    g.split_stride = static_cast<int64_t>(L) * H;
    if ((st = rows(g, false)) != ONECAT_OK) return st;
  }
  // L == 0: every slot_row is -1 and the post writes zeros.
  exl3_moe_post_rows_kernel<<<dim3(glue_blocks(H), nt), kGlueWarps * 32, 0, cs>>>(
      yd, eid, slot_row, d.expert_weights + static_cast<int64_t>(t0) * top_k,
      static_cast<const half*>(d.w2_svh), d.output + static_cast<int64_t>(t0) * H, H, top_k,
      d.ksplit, static_cast<int64_t>(L) * H);
  return onecat::sm70::check_kernel_launch("exl3_moe_post_rows");
}

// Log line of a grouped step whose rows do not fit the workspace and that therefore runs in several
// token ranges: same result per row, one more routing pass and expert pass per range. One counter for
// the process (all ranks). The first 8 splits are printed, then every power of two, so text that
// splits in every layer cannot flood the log.
void note_grouped_split(int device, int tokens, int rows, size_t cap, size_t workspace_bytes) {
  static std::atomic<uint64_t> splits{0};
  const uint64_t n = splits.fetch_add(1, std::memory_order_relaxed) + 1;
  if (n > 8 && (n & (n - 1)) != 0) return;
  std::fprintf(stderr,
               "[1cat-moe] EXL3 expert step split: device %d, %d tokens have %d rows on this rank, the "
               "%zu MiB workspace holds %zu; splits so far %llu\n",
               device, tokens, rows, workspace_bytes >> 20, cap, static_cast<unsigned long long>(n));
}

}  // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" OnecatStatus onecat_moe_exl3_gemv(OnecatSession sess,
                                             const OnecatMoeExl3GemvDesc* desc,
                                             OnecatStream stream) {
  if (desc == nullptr) return fail("onecat_moe_exl3_gemv: null desc");
  const bool grouped = desc->group_expert != nullptr;
  const int ny = grouped ? desc->num_groups : desc->num_slots;
  if (ny < 0 || desc->num_slots < 0) return fail("onecat_moe_exl3_gemv: negative count");
  if (ny == 0) return ONECAT_OK;
  if (desc->codebook != kCbMul1) return ONECAT_ERR_UNSUPPORTED;
  OnecatStatus st = check_gemm_shape(desc->k, desc->n, desc->ksplit, ny, false);
  if (st != ONECAT_OK) return st;
  if (desc->trellis == nullptr || desc->expert_offsets == nullptr ||
      desc->x == nullptr || desc->y == nullptr ||
      (desc->uniform_k2 == 0 && desc->expert_k2 == nullptr) ||
      (grouped ? desc->group_rows == nullptr : desc->slot_expert == nullptr)) {
    return fail("onecat_moe_exl3_gemv: null pointer");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_gemv");
  }
  GemvArgs g{};
  g.a = Proj{static_cast<const uint32_t*>(desc->trellis), desc->expert_offsets,
             desc->expert_k2, static_cast<const half*>(desc->x), desc->y};
  g.b = g.a;
  g.slot_expert = desc->slot_expert;
  g.group_expert = desc->group_expert;
  g.group_rows = desc->group_rows;
  g.ny = ny;
  g.k = desc->k;
  g.n = desc->n;
  g.ksplit = desc->ksplit;
  g.split_stride = static_cast<int64_t>(desc->num_slots) * desc->n;
  return launch_gemv(g, desc->uniform_k2, grouped, false,
                     onecat::detail::unwrap_stream(stream));
}

extern "C" OnecatStatus onecat_moe_exl3_workspace_size(
    const OnecatMoeExl3Desc* desc, size_t* out_bytes) {
  if (out_bytes == nullptr) return fail("onecat_moe_exl3_workspace_size: null out");
  const OnecatStatus st = check_forward(desc);
  if (st != ONECAT_OK) return st;
  *out_bytes = forward_layout(*desc).total;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_exl3_forward(OnecatSession sess,
                                                const OnecatMoeExl3Desc* desc,
                                                OnecatStream stream) {
  OnecatStatus st = check_forward(desc);
  if (st != ONECAT_OK) return st;
  const OnecatMoeExl3Desc& d = *desc;
  if (d.num_tokens == 0) return ONECAT_OK;
  if (!forward_ptrs_ok(d)) return fail("onecat_moe_exl3_forward: null pointer");
  const FwdLayout L = forward_layout(d);
  if (d.workspace == nullptr || d.workspace_bytes < L.total) {
    return fail("onecat_moe_exl3_forward: workspace too small");
  }
  const int S = d.num_tokens * d.top_k;
  const int H = d.hidden_size, I = d.intermediate_size;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_forward");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  char* ws = static_cast<char*>(d.workspace);
  half* xg = reinterpret_cast<half*>(ws + L.xg);
  half* xu = reinterpret_cast<half*>(ws + L.xu);
  float* yg = reinterpret_cast<float*>(ws + L.yg);
  float* yu = reinterpret_cast<float*>(ws + L.yu);
  half* hb = reinterpret_cast<half*>(ws + L.h);
  float* yd = reinterpret_cast<float*>(ws + L.yd);
  if (S == 0) {
    ONECAT_CUDA_CHECK(cudaMemsetAsync(d.output, 0,
                                      static_cast<size_t>(d.num_tokens) * H * sizeof(float), cs));
    return ONECAT_OK;
  }
  if ((st = check_gemm_shape(H, I, d.ksplit, S, true)) != ONECAT_OK) return st;
  if ((st = check_gemm_shape(I, H, d.ksplit, S, false)) != ONECAT_OK) return st;

  exl3_moe_pre_kernel<<<dim3(glue_blocks(H), S), kGlueWarps * 32, 0, cs>>>(
      static_cast<const half*>(d.hidden_states), d.expert_ids,
      static_cast<const half*>(d.w1_suh), static_cast<const half*>(d.w3_suh), xg,
      xu, H, d.top_k);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_pre")) != ONECAT_OK) return st;

  GemvArgs g{};
  g.a = Proj{static_cast<const uint32_t*>(d.w1_trellis), d.w13_offsets, d.w13_k2, xg, yg};
  g.b = Proj{static_cast<const uint32_t*>(d.w3_trellis), d.w13_offsets, d.w13_k2, xu, yu};
  g.slot_expert = d.expert_ids;
  g.ny = S;
  g.k = H;
  g.n = I;
  g.ksplit = d.ksplit;
  g.split_stride = static_cast<int64_t>(S) * I;
  if ((st = launch_gemv(g, d.uniform_k2, false, true, cs)) != ONECAT_OK) return st;

  exl3_moe_mid_kernel<<<dim3(glue_blocks(I), S), kGlueWarps * 32, 0, cs>>>(
      yg, yu, d.expert_ids, static_cast<const half*>(d.w1_svh),
      static_cast<const half*>(d.w3_svh), static_cast<const half*>(d.w2_suh), hb,
      I, d.swiglu_limit, d.ksplit, g.split_stride);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_mid")) != ONECAT_OK) return st;

  g.a = Proj{static_cast<const uint32_t*>(d.w2_trellis), d.w2_offsets, d.w2_k2, hb, yd};
  g.b = g.a;
  g.k = I;
  g.n = H;
  g.split_stride = static_cast<int64_t>(S) * H;
  if ((st = launch_gemv(g, d.uniform_k2, false, false, cs)) != ONECAT_OK) return st;

  exl3_moe_post_kernel<<<dim3(glue_blocks(H), d.num_tokens), kGlueWarps * 32, 0, cs>>>(
      yd, d.expert_ids, d.expert_weights, static_cast<const half*>(d.w2_svh),
      d.output, H, d.top_k, d.ksplit, g.split_stride);
  return onecat::sm70::check_kernel_launch("exl3_moe_post");
}

// Grouped prefill path (same desc, same output). Routes the slots into
// expert-major compact rows on the device, reads the row count back (one
// stream sync per token range, so NOT graph capturable: refused while the
// stream is capturing), then runs the rows GEMMs. A token range whose rows do
// not fit the workspace is halved until it does.
extern "C" OnecatStatus onecat_moe_exl3_grouped_workspace_size(
    const OnecatMoeExl3Desc* desc, size_t* out_bytes) {
  if (out_bytes == nullptr) {
    return fail("onecat_moe_exl3_grouped_workspace_size: null out");
  }
  const OnecatStatus st = check_forward(desc);
  if (st != ONECAT_OK) return st;
  // Exactly what the forward needs for every slot: rows_capacity() of the
  // bytes after the index arrays is then >= num_tokens * top_k (no halving).
  *out_bytes = onecat::sm70::exl3_layout::grouped_workspace_bytes(
      static_cast<size_t>(desc->num_tokens) * desc->top_k, desc->num_experts,
      desc->hidden_size, desc->intermediate_size, desc->ksplit);
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_exl3_forward_grouped(OnecatSession sess,
                                                        const OnecatMoeExl3Desc* desc,
                                                        OnecatStream stream) {
  return onecat_moe_exl3_forward_grouped2(sess, desc, 0, 0, stream);
}

extern "C" OnecatStatus onecat_moe_exl3_forward_grouped2(OnecatSession sess,
                                                         const OnecatMoeExl3Desc* desc, int32_t flags,
                                                         int32_t groups, OnecatStream stream) {
  OnecatStatus st = check_forward(desc);
  if (st != ONECAT_OK) return st;
  const bool decode2 = (flags & ONECAT_MOE_EXL3_GROUPED_DECODE2) != 0;
  if ((flags & ~ONECAT_MOE_EXL3_GROUPED_DECODE2) != 0 ||
      (groups != 0 && !(decode2 && (groups == 2 || groups == 4)))) {
    return fail("onecat_moe_exl3_forward_grouped2: unknown flags or groups (0, 2 or 4, with DECODE2)");
  }
  const OnecatMoeExl3Desc& d = *desc;
  if (d.num_tokens == 0) return ONECAT_OK;
  if (!forward_ptrs_ok(d)) return fail("onecat_moe_exl3_forward_grouped: null pointer");
  const int E = d.num_experts, H = d.hidden_size, I = d.intermediate_size;
  if (E > kMaxRouteExperts || 2 * E > kMaxGridY) {
    return fail("onecat_moe_exl3_forward_grouped: too many experts");
  }
  if ((st = check_gemm_shape(H, I, d.ksplit, 1, true)) != ONECAT_OK) return st;
  if ((st = check_gemm_shape(I, H, d.ksplit, 1, false)) != ONECAT_OK) return st;
  const size_t S_all = static_cast<size_t>(d.num_tokens) * d.top_k;
  const GroupedIdx gx = grouped_index_layout(S_all, E);
  if (d.workspace == nullptr || d.workspace_bytes < gx.total) {
    return fail("onecat_moe_exl3_forward_grouped: workspace too small");
  }
  const size_t cap = rows_capacity(d.workspace_bytes - gx.total, H, I, d.ksplit);
  if (cap < static_cast<size_t>(d.top_k)) {
    return fail("onecat_moe_exl3_forward_grouped: workspace too small for one token");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_forward_grouped");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  if (stream_capturing(cs)) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_forward_grouped: syncs the stream, not capturable");
    return ONECAT_ERR_UNSUPPORTED;
  }
  char* ws = static_cast<char*>(d.workspace);
  int32_t* offs = reinterpret_cast<int32_t*>(ws + gx.offs);
  int32_t* slot_row = reinterpret_cast<int32_t*>(ws + gx.slot_row);
  int32_t* row_slot = reinterpret_cast<int32_t*>(ws + gx.row_slot);
  int32_t* row_expert = reinterpret_cast<int32_t*>(ws + gx.row_expert);
  char* rws = ws + gx.total;
  int t0 = 0, nt = std::min(d.num_tokens, kMaxGridY);  // post_rows: grid y = tokens
  while (t0 < d.num_tokens) {
    nt = std::min(nt, d.num_tokens - t0);
    const int S = nt * d.top_k;
    const int32_t* eid = d.expert_ids + static_cast<int64_t>(t0) * d.top_k;
    exl3_route_count_kernel<<<1, kRouteThreads, E * sizeof(int32_t), cs>>>(eid, S, E, offs,
                                                                          slot_row);
    if ((st = onecat::sm70::check_kernel_launch("exl3_route_count")) != ONECAT_OK) return st;
    exl3_route_scatter_kernel<<<E, 32, 0, cs>>>(eid, S, offs, row_slot, row_expert, slot_row);
    if ((st = onecat::sm70::check_kernel_launch("exl3_route_scatter")) != ONECAT_OK) return st;
    int32_t L = 0;
    ONECAT_CUDA_CHECK(cudaMemcpyAsync(&L, offs + E, sizeof(int32_t), cudaMemcpyDeviceToHost, cs));
    ONECAT_CUDA_CHECK(cudaStreamSynchronize(cs));
    if (L < 0 || static_cast<size_t>(L) > cap || L > kMaxGridY) {
      if (nt == 1) return fail("onecat_moe_exl3_forward_grouped: rows do not fit");
      note_grouped_split(onecat::sm70::resolve_device(sess, stream), nt, L, cap, d.workspace_bytes);
      nt = (nt + 1) / 2;  // same ids, fewer tokens: route again
      continue;
    }
    if ((st = grouped_run(d, t0, nt, L, offs, slot_row, row_slot, row_expert, rws, decode2,
                          groups, cs)) !=
        ONECAT_OK) {
      return st;
    }
    t0 += nt;
  }
  return ONECAT_OK;
}
