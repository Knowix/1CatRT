// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — rows GEMM of the grouped EXL3 prefill path on decode2's class-uniform lanes.
//
// One block = one expert x 32 columns of one class x one k-split share. Each k-tile is decoded ONCE
// into the mma B registers and multiplied with up to MG groups of 8 rows of the expert; experts with
// more rows take further passes. Against exl3_moe_rows_kernel (moe_exl3.cu):
//   - the window offsets are compile-time constants (exl3_decode2.cuh), so a decode costs about half
//     the instructions, and the loop body has no branch: the group count NG of a pass is a template
//     argument, picked once per pass;
//   - words and x' of the next k-tile are in flight while this one is multiplied, in one buffer each.
// Per row nothing else changes: the same warp k-ranges, k-tile order, m8n8k4 sequence, fixed-order warp
// sum and split-K partials, and the decoded fp16 weights are the same bits. m8n8k4 rows do not see each
// other, so the output is meant to be BIT-IDENTICAL for every MG (test_exl3_rows2).
//
// The weight source is a template argument so that test_exl3_rows2 can time the same loop on weights
// that were dequantized to fp16 in memory; production uses TrellisSrc only.
#pragma once

#include "../common/exl3_decode2.cuh"
#include "moe_exl3_rows2.hpp"

namespace onecat::sm70::exl3_rows2 {

using namespace onecat::sm70::exl3;  // NOLINT: device-only implementation header

constexpr int kWarps = 4;  // warps per block, each a k-slice (as moe_exl3.cu)

// Blocks per SM: caps the registers at 96 (MG 2) / 128 (MG 4) without spilling.
template <int MG>
struct MinBlocks {
  static constexpr int v = MG <= 2 ? 5 : 4;
};

// v, recomputed where it is used: the compiler may not hoist what depends on it out of the pass loop
// (it would keep the addresses of every pass variant live at once, and spill).
__device__ __forceinline__ int fresh(int v) {
  asm volatile("" : "+r"(v));
  return v;
}

// Where a block stands: its expert's tiles, its column group and its first k-tile.
struct BlockPos {
  const uint32_t* tiles;  // the expert's words
  int ntn;                // tiles per k-tile row
  int grp;                // column group of the class
  int ktile;              // first k-tile of this warp
  int block_x;            // blockIdx.x (column block of any class)
};

// The block's expert and rows from row r0 of the expert on. Cheap (a few loads), so it is derived anew
// before and after each pass instead of staying in registers through the k-tile loop.
struct BlockRows {
  const uint32_t* tiles;
  const half* x;
  float* y;
  int cnt;         // rows left, <= 0: none
  int tk_lo, tk_hi;  // k-tiles of this split-K share
  int k2;
};

__device__ __forceinline__ BlockRows block_rows(const Args& g, int r0) {
  int e = fresh(blockIdx.y);
  const bool second = e >= g.ne;
  if (second) e -= g.ne;
  Proj p = g.a;  // by value: selecting a reference would put the kernel arguments on the stack
  if (second) p = g.b;
  const int row = g.offs[e] + r0;
  const int ktiles = g.k >> 4, per = (ktiles + g.ksplit - 1) / g.ksplit;
  BlockRows b;
  b.cnt = g.offs[e + 1] - row;
  b.tk_lo = min(static_cast<int>(blockIdx.z) * per, ktiles);
  b.tk_hi = min(b.tk_lo + per, ktiles);
  b.tiles = p.trellis + p.offs[e];
  b.x = p.x + static_cast<int64_t>(row) * g.k;
  b.y = p.y + blockIdx.z * g.split_stride + static_cast<int64_t>(row) * g.n;
  b.k2 = g.uniform_k2 != 0 ? g.uniform_k2 : p.k2[e];
  return b;
}

// The EXL3 trellis words, decoded in the loop.
template <int K2, int CLS>
struct TrellisSrc {
  using C = ClassGeo<K2, CLS>;
  static constexpr int kTW = Geo<K2>::kTW;
  struct Words {
    uint32_t w[C::kNW];
  };
  const uint32_t *p0, *p1;
  uint32_t st;  // words from one k-tile to the next
  __device__ __forceinline__ TrellisSrc(const BlockPos& b, const LaneRole2<K2, CLS>& r) {
    const uint32_t* t0 =
        b.tiles + (static_cast<int64_t>(b.ktile) * b.ntn + b.grp * C::kGroupTiles + r.tile) * kTW;
    p0 = pin_ptr(t0 + (r.word0 < 0 ? kTW - 1 : r.word0));  // word 0 (ring wrap)
    p1 = pin_ptr(t0 + (r.word0 + 1));                       // words 1 .. kNW-1
    st = static_cast<uint32_t>(b.ntn) * kTW;
  }
  __device__ __forceinline__ void load(Words& w, uint32_t ko) const {
    load_words<C::kNW>(w.w, p0, p1, ko);
  }
  __device__ __forceinline__ void weights(const Words& w, uint32_t (&b)[4][2]) const {
    decode_column2<K2, CLS, kCbMul1, C::kNW>(w.w, b);
  }
};

// 4 m8n8k4 of one k-tile for one group of 8 rows, in moe_exl3.cu's order (runs u = 0..3).
__device__ __forceinline__ void tile_mma4(float (&d)[8], const uint4& lo, const uint4& hi,
                                          const uint32_t (&b)[4][2]) {
  const uint32_t a0[2] = {lo.x, lo.y}, a1[2] = {lo.z, lo.w};
  const uint32_t a2[2] = {hi.x, hi.y}, a3[2] = {hi.z, hi.w};
  mma884(d, a0, b[0]);
  mma884(d, a1, b[1]);
  mma884(d, a2, b[2]);
  mma884(d, a3, b[3]);
}

// One pass: NG groups of 8 rows from row r0 of the expert on (the last group may be partial), the
// split-K share's k-tiles cut over the 4 warps.
template <class Src, int K2, int CLS, int MG, int NG>
__device__ __forceinline__ void rows_pass(const Args& g, int r0, float (&red)[kWarps][8 * MG][32]) {
  using C = ClassGeo<K2, CLS>;
  const int grp = static_cast<int>(blockIdx.x) / C::kNumCls;
  const int tid = fresh(threadIdx.x), lane = tid & 31, warp = tid >> 5;
  const LaneRole2<K2, CLS> r;
  const BlockRows in = block_rows(g, r0);
  // The warp's k-range, identical to moe_exl3.cu (it decides the fp32 summation order).
  const int len = in.tk_hi - in.tk_lo, per = (len + kWarps - 1) / kWarps;
  const int a = in.tk_lo + min(warp * per, len), b = in.tk_lo + min((warp + 1) * per, len);
  const Src src(BlockPos{in.tiles, g.n >> 4, grp, a, static_cast<int>(blockIdx.x)}, r);
  const int arow = (lane >> 4) * 4 + (lane & 3);          // this lane's m8n8k4 A row in each group
  const bool on_last = 8 * (NG - 1) + arow < in.cnt;         // only the last group can be partial
  const half* px = pin_ptr(in.x + static_cast<int64_t>(NG > 1 || on_last ? arow : 0) * g.k + a * 16);
  const uint32_t gst = 8u * static_cast<uint32_t>(g.k);     // elements from one group to the next
  float d[NG][8];
  uint4 xt[NG][2];
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
    for (int i = 0; i < 8; ++i) d[gi][i] = 0.f;
    xt[gi][0] = xt[gi][1] = make_uint4(0u, 0u, 0u, 0u);  // rows that do not exist stay 0
  }
  const auto load_group = [&](int gi, uint32_t xo) __attribute__((always_inline)) {
    load_x(xt[gi][0], xt[gi][1], px, xo + static_cast<uint32_t>(gi) * gst, gi + 1 < NG || on_last);
  };
  typename Src::Words w;
  uint32_t bb[4][2];
  // K-tiles in order. One buffer per input: the words and each group's x' of the next k-tile are
  // requested right after this k-tile used theirs, so they travel while the other groups multiply.
  const int nt = b - a;
  const uint32_t st = src.st;
  uint32_t ko = 0u, xo = 0u;
  if (nt > 0) {
    src.load(w, 0u);
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) load_group(gi, 0u);
  }
  for (int t = 1; t < nt; ++t) {
    src.weights(w, bb);
    ko += st;
    xo += 16u;
    src.load(w, ko);
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) {
      tile_mma4(d[gi], xt[gi][0], xt[gi][1], bb);
      load_group(gi, xo);
    }
  }
  if (nt > 0) {  // the last k-tile has no successor to load
    src.weights(w, bb);
#pragma unroll
    for (int gi = 0; gi < NG; ++gi) tile_mma4(d[gi], xt[gi][0], xt[gi][1], bb);
  }
#pragma unroll
  for (int gi = 0; gi < NG; ++gi) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      red[warp][8 * gi + (lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
         [8 * r.q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[gi][i];
    }
  }
  __syncthreads();
  const BlockRows out = block_rows(g, r0);
  const int nrows = min(out.cnt, 8 * NG);
  for (int e = fresh(threadIdx.x); e < nrows * 32; e += kWarps * 32) {
    const int m = e >> 5, nn = e & 31;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];  // fixed order, as moe_exl3.cu
    const int q = nn >> 3, jj = nn & 7;
    const int tile = C::kOdd ? 2 * q + (jj >> 2) : q;
    const int c8 = C::kOdd ? C::kB + 2 * (jj & 3) : jj;  // column of the tile half kH
    const int col = (grp * C::kGroupTiles + tile) * 16 + 8 * C::kH + c8;
    out.y[static_cast<int64_t>(m) * g.n + col] = acc;
  }
  __syncthreads();  // red is rewritten by the next pass
}

// Passes until the expert has no rows left; MG groups per pass, the rest in the last one.
template <template <int, int> class SrcT, int K2, int CLS, int MG>
__device__ __forceinline__ void rows_block(const Args& g, float (&red)[kWarps][8 * MG][32]) {
  using Src = SrcT<K2, CLS>;
  for (int r0 = 0;; r0 += 8 * MG) {  // block-uniform
    const int ng = (block_rows(g, r0).cnt + 7) >> 3;
    if (ng <= 0) return;
    if (ng == 1) {
      rows_pass<Src, K2, CLS, MG, 1>(g, r0, red);
    } else if (ng == 2 || MG == 2) {
      rows_pass<Src, K2, CLS, MG, 2>(g, r0, red);
    } else if constexpr (MG > 2) {
      if (ng == 3) {
        rows_pass<Src, K2, CLS, MG, 3>(g, r0, red);
      } else {
        rows_pass<Src, K2, CLS, MG, 4>(g, r0, red);
      }
    }
  }
}

// grid (n / 32, ne or 2 ne, ksplit). Block x = (column group, class): even K2 has 2 classes of 4-tile
// groups, odd K2 4 classes of 8-tile groups (n is a multiple of 128, so both tile the grid exactly).
template <template <int, int> class SrcT, int MG>
__device__ __forceinline__ void rows_kernel_body(const Args& g, float (&red)[kWarps][8 * MG][32]) {
  const BlockRows b = block_rows(g, 0);
  if (b.cnt <= 0) return;
  const int cls = static_cast<int>(blockIdx.x) % ((b.k2 & 1) ? 4 : 2);
#define EXL3_ROWS2(KK, CC) \
  case KK * 4 + CC: rows_block<SrcT, KK, CC, MG>(g, red); break;
  switch (b.k2 * 4 + cls) {
    EXL3_ROWS2(2, 0)
    EXL3_ROWS2(2, 1)
    EXL3_ROWS2(3, 0)
    EXL3_ROWS2(3, 1)
    EXL3_ROWS2(3, 2)
    EXL3_ROWS2(3, 3)
    EXL3_ROWS2(4, 0)
    EXL3_ROWS2(4, 1)
    EXL3_ROWS2(5, 0)
    EXL3_ROWS2(5, 1)
    EXL3_ROWS2(5, 2)
    EXL3_ROWS2(5, 3)
    default: break;
  }
#undef EXL3_ROWS2
}

}  // namespace onecat::sm70::exl3_rows2
