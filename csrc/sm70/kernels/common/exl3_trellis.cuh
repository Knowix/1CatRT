// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 trellis decode primitives for SM70 (zero Torch).
//
// Ported from csrc/sm70_turbomind/ops/exl3_moe_sm70.cu of 1CatAI/1CatRT PR
// #1792 (V1, commit 8fe588ee5) and generalised from integer bits K to
// half-bit units K2 = 2 * K, so ExLlamaV3's half-integer mul1 rates
// (K = 1.5 / 2.5 / 3.5) decode with the same code. The codebooks and the
// bit-stream conventions follow ExLlamaV3 exllamav3_ext/quant/codebook.cuh
// (decode_3inst_2), exl3_dq.cuh (dq8_half, dq4) and frac.cu.
//
// Storage (ExLlamaV3, unchanged; no repack): int16 [k/16, n/16, 8 * K2]; a
// 16x16 tile is a tail-biting ring of 128 * K2 bits held MSB-first in
// 4 * K2 little-endian uint32 words. Position i (0..255) adds D(i) bits:
//   integer K  : D(i) = K
//   K = KA + .5: D(i) = KA + (i & 1)    (exllamav3 frac_k: MASK 0xAAAA,
//                                        odd positions carry the extra bit)
// i.e. D(even) = K2 >> 1, D(odd) = (K2 + 1) >> 1 for both cases. Position
// i's state is the 16-bit window ending at ring bit S(i) = sum_{j<=i} D(j).
// Ring position p maps to tile element (row, col) by ExLlamaV3's
// tensor_core_perm (sm80 m16n8k16 B-fragment order):
//   t = p >> 3, j = p & 7, row = 2 (t & 3) + (j & 1) + 8 ((j >> 1) & 1),
//   col = (t >> 2) + 8 ((j >> 2) & 1).
// Column c is therefore four runs u = 0..3 of four positions starting at the
// EVEN position pos0 + 8u, pos0 = 32 (c & 7) + 4 (c >> 3); run u holds rows
// 2u, 2u+1, 2u+8, 2u+9 and spans 2 * K2 bits, successive runs 4 * K2 bits
// apart. Within a run the windows start at +0, +D(odd), +K2, +K2 + D(odd)
// (= 0, KA+1, 2KA+1, 3KA+2 for half K, the bfe16 offsets of dq8_half).
#pragma once

#include <cuda_fp16.h>

#include <cstdint>

namespace onecat {
namespace sm70 {
namespace exl3 {

// Codebook ids are ExLlamaV3's `cb` template argument of decode_3inst.
constexpr int kCb3Inst = 0;
constexpr int kCbMcg = 1;
constexpr int kCbMul1 = 2;
// decode2 only: mul1 without its affine step. The fp16 value is the exact
// integer h in [1024, 2044]; the weight is h * kMul1Inv + kMul1Bias.
constexpr int kCbMul1Raw = 3;
constexpr float kMul1Inv = 0.00676727294921875f;  // fp16 0x1eee
constexpr float kMul1Bias = -10.3828125f;         // fp16 0xc931

union H2U32 {
  half2 h;
  uint32_t u;
};

__device__ __forceinline__ uint32_t cb_lop3(uint32_t x) {
  asm("lop3.b32 %0, %0, 0x8fff8fff, 0x3b603b60, 0x6a;" : "+r"(x));
  return x;
}

// Two codebook values from two 16-bit states, packed as half2 bits (state s0
// in the low half). Bit-identical to ExLlamaV3 decode_3inst_2<cb>.
template <int CB>
__device__ __forceinline__ uint32_t decode2(uint32_t s0, uint32_t s1) {
  if constexpr (CB == kCbMul1Raw) {
    const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    return __byte_perm(__dp4a(x0, 0x01010101u, 0x6400u), __dp4a(x1, 0x01010101u, 0x6400u), 0x5410u);
  } else if constexpr (CB == kCbMul1) {
    const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
    const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
    H2U32 h, k_inv, k_bias, r;
    h.u = __byte_perm(sum0, sum1, 0x5410u);
    k_inv.u = 0x1eee1eeeu;   //  0.00677 = 1 / 147.7
    k_bias.u = 0xc931c931u;  // -10.39 = (-1024 - 510) * k_inv
    r.h = __hfma2(h.h, k_inv.h, k_bias.h);
    return r.u;
  } else {
    uint32_t x0, x1;
    if constexpr (CB == kCbMcg) {
      x0 = s0 * 0xCBAC1FEDu;
      x1 = s1 * 0xCBAC1FEDu;
    } else {
      x0 = s0 * 89226354u + 64248484u;
      x1 = s1 * 89226354u + 64248484u;
    }
    H2U32 a, b, r;
    a.u = cb_lop3(x0);
    b.u = cb_lop3(x1);
    r.h = __hadd2(__lows2half2(a.h, b.h), __highs2half2(a.h, b.h));
    return r.u;
  }
}

template <int K2>
struct Geo {
  static_assert(K2 >= 2 && K2 <= 16, "EXL3 rate K2 = 2 * bits must be 2..16");
  static constexpr int kTW = 4 * K2;            // uint32 words per tile
  static constexpr int kLB = 128 * K2;          // ring bits per tile
  static constexpr int kDEven = K2 >> 1;        // D(even position)
  static constexpr int kDOdd = (K2 + 1) >> 1;   // D(odd position)
  static constexpr int kOff1 = kDOdd;           // window starts inside a run
  static constexpr int kOff2 = K2;
  static constexpr int kOff3 = K2 + kDOdd;
  static constexpr int kStep = 4 * K2;          // bits between runs u, u + 1
};

// Ring bit where the 16-bit window of position i starts, in [0, kLB).
template <int K2>
__host__ __device__ __forceinline__ int window_start(int i) {
  const int end = (i >> 1) * K2 + ((i & 1) ? K2 : Geo<K2>::kDEven);
  const int s = end - 16;
  return s < 0 ? s + Geo<K2>::kLB : s;
}

// Row-major tile element (row * 16 + col) of ring position p.
__host__ __device__ __forceinline__ int tile_elem(int p) {
  const int t = p >> 3, j = p & 7;
  const int row = 2 * (t & 3) + (j & 1) + 8 * ((j >> 1) & 1);
  const int col = (t >> 2) + 8 * ((j >> 2) & 1);
  return row * 16 + col;
}

// Four positions of one run: the 32 bits starting at bit o of the MSB-first
// stream wa:wb hold all four windows (16 + kOff3 <= 32 bits for K2 <= 10).
// b0 = rows (2u, 2u+1), b1 = rows (2u+8, 2u+9) as half2 bits.
template <int K2, int CB>
__device__ __forceinline__ void decode_run4(uint32_t wa, uint32_t wb, int o,
                                            uint32_t& b0, uint32_t& b1) {
  using G = Geo<K2>;
  static_assert(16 + G::kOff3 <= 32, "run must fit one 32-bit funnel window");
  const uint32_t t = __funnelshift_l(wb, wa, o);
  const uint32_t s0 = t >> 16;
  const uint32_t s1 = (t >> (16 - G::kOff1)) & 0xffffu;
  const uint32_t s2 = (t >> (16 - G::kOff2)) & 0xffffu;
  const uint32_t s3 = (t >> (16 - G::kOff3)) & 0xffffu;
  b0 = decode2<CB>(s0, s1);
  b1 = decode2<CB>(s2, s3);
}

// The words a lane needs for its column's four runs (sm80 order): runs start
// at bit o0 + u * kStep of word 0, the last ends by bit
// 31 + 3 * kStep + 16 + kOff3.
template <int K2>
struct RunGeo {
  using G = Geo<K2>;
  static constexpr int kNW = (31 + 3 * G::kStep + 16 + G::kOff3 + 31) / 32;
  static_assert(kNW <= G::kTW, "a lane never needs more than one tile");
};

// Lane-constant window geometry for column c of a tile: word offsets (within
// the tile, already wrapped) of the kNW words and the start bit in word 0.
template <int K2>
struct LaneWin {
  static constexpr int kNW = RunGeo<K2>::kNW;
  int idx[kNW];
  int o0;
  __device__ __forceinline__ explicit LaneWin(int c) {
    const int pos0 = 32 * (c & 7) + 4 * (c >> 3);
    const int s = window_start<K2>(pos0);
    const int base = s >> 5;
    o0 = s & 31;
#pragma unroll
    for (int m = 0; m < kNW; ++m) {
      const int w = base + m;
      idx[m] = w >= Geo<K2>::kTW ? w - Geo<K2>::kTW : w;
    }
  }
};

template <int K2>
struct LaneWords {
  static constexpr int kNW = RunGeo<K2>::kNW;
  uint32_t w[kNW];
  __device__ __forceinline__ void load(const uint32_t* __restrict__ tile,
                                       const LaneWin<K2>& win) {
#pragma unroll
    for (int m = 0; m < kNW; ++m) w[m] = __ldg(tile + win.idx[m]);
  }
  __device__ __forceinline__ void zero() {
#pragma unroll
    for (int m = 0; m < kNW; ++m) w[m] = 0u;
  }
};

// Decode the four runs of this lane's column. b[u][0..1] is the m8n8k4 B
// operand for run u (rows 2u, 2u+1 | 2u+8, 2u+9). Word indices are
// compile-time, so the selects stay in registers (no local memory).
template <int K2, int CB>
__device__ __forceinline__ void decode_column(const LaneWords<K2>& lw, int o0,
                                              uint32_t (&b)[4][2]) {
  constexpr int kNW = RunGeo<K2>::kNW;
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    constexpr int kStep = Geo<K2>::kStep;
    const int ml = (kStep * u) >> 5, ol = (kStep * u) & 31;
    const int ou = o0 + ol;
    const bool carry = ou >= 32;
    // A second word past kNW is never read by the window (it lies wholly in
    // the first word then), so clamping the index is exact.
    const int i0 = ml, i1 = ml + 1 < kNW ? ml + 1 : kNW - 1;
    const int i2 = ml + 2 < kNW ? ml + 2 : kNW - 1;
    const uint32_t wa = carry ? lw.w[i1] : lw.w[i0];
    const uint32_t wb = carry ? lw.w[i2] : lw.w[i1];
    decode_run4<K2, CB>(wa, wb, ou & 31, b[u][0], b[u][1]);
  }
}

// Generic window of position i from the tile's words (any K2 <= 16, used by
// the load-time dequant path; ExLlamaV3 frac.cu frac_window semantics).
template <int K2>
__device__ __forceinline__ uint32_t window_at(const uint32_t* __restrict__ tile,
                                              int i) {
  const int s = window_start<K2>(i);
  const int wi = s >> 5, o = s & 31;
  const int wj = wi + 1 == Geo<K2>::kTW ? 0 : wi + 1;
  const uint32_t t = __funnelshift_l(__ldg(tile + wj), __ldg(tile + wi), o);
  return t >> 16;
}

__device__ __forceinline__ void mma884(float (&d)[8], const uint32_t (&a)[2],
                                       const uint32_t (&b)[2]) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
        "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// 128-point Walsh-Hadamard (Sylvester natural order, = ExLlamaV3's had_128)
// in registers: one warp per 128-chunk, lane l holds elements 4l .. 4l+3.
__device__ __forceinline__ void fwht128(float (&v)[4]) {
  const int lane = threadIdx.x & 31;
  const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3],
              d = v[2] - v[3];
  v[0] = a + c;
  v[1] = b + d;
  v[2] = a - c;
  v[3] = b - d;
#pragma unroll
  for (int dl = 1; dl < 32; dl <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float o = __shfl_xor_sync(0xffffffffu, v[i], dl);
      v[i] = (lane & dl) ? o - v[i] : v[i] + o;
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;  // 1 / sqrt(128)
}

}  // namespace exl3
}  // namespace sm70
}  // namespace onecat
