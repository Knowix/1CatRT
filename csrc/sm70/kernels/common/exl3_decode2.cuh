// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 trellis decode, "decode2" (class-uniform lanes) for SM70.
//
// Same bit stream, codebook and tile layout as exl3_trellis.cuh (ExLlamaV3
// tiles, no repack); only the lane -> column assignment and the window
// extraction change, so every decoded fp16 value is the same bits.
//
// Why: in exl3_trellis.cuh's LaneWin a lane's first window starts at bit
//   s0(c) = (16 (c & 7) + 2 (c >> 3)) K2 + D(even) - 16      (mod 128 K2)
// and the bit offset s0 & 31 differs between the lanes of a warp, so the
// funnel shift amount, the word selects (carry) and the word indices are all
// runtime values (about a third of the decode loop's SASS).
// 16 (c & 7) K2 is a multiple of 32 when (c & 7) K2 is even, so the offset
// depends only on the "class" h = c >> 3 (even K2) or (h, c & 1) (odd K2).
// A warp here covers 32 columns of ONE class: 4 tiles x 8 columns (even K2)
// or 8 tiles x 4 columns (odd K2). All bit offsets are then compile-time
// constants (immediate SHF / PRMT, no SEL), and the words a lane needs are
// kNW consecutive words of its tile, except that word 0 of the g = c & 7 == 0
// lanes wraps to the tile's last word (tail-biting ring).
#pragma once

#include "exl3_trellis.cuh"

namespace onecat {
namespace sm70 {
namespace exl3 {

// Geometry of class `CLS` (0 .. kNumCls-1) at rate K2.
template <int K2, int CLS>
struct ClassGeo {
  using G = Geo<K2>;
  static constexpr bool kOdd = (K2 & 1) != 0;
  static constexpr int kNumCls = kOdd ? 4 : 2;
  static constexpr int kGroupTiles = kOdd ? 8 : 4;  // tiles per 32-column warp group
  static constexpr int kH = kOdd ? (CLS >> 1) : CLS;
  static constexpr int kB = kOdd ? (CLS & 1) : 0;
  // First window start of the class's smallest g (= kB); g = 0 is negative.
  static constexpr int kS0 = 16 * kB * K2 + 2 * kH * K2 + G::kDEven - 16;
  static constexpr int kO0 = ((kS0 % 32) + 32) % 32;  // bit offset in word 0
  // Bits a lane reads from the start of its word 0: 4 runs, kStep apart.
  static constexpr int kSpan = kO0 + 3 * G::kStep + 16 + G::kOff3;
  static constexpr int kNW = (kSpan + 31) / 32;
  static_assert(CLS >= 0 && CLS < kNumCls, "class out of range");
  static_assert(kNW <= G::kTW, "a lane never reads more than one tile");
};

__host__ __device__ __forceinline__ constexpr int floor_div32(int v) {
  return v >= 0 ? v / 32 : -((-v + 31) / 32);
}

// Lane role in a class-uniform warp (m8n8k4 quad-pair layout: quad-pair q,
// B column j of the pair). tile = tile within the warp's group, c = column.
template <int K2, int CLS>
struct LaneRole2 {
  int q, j, tile, c, g, word0;  // word0 = first word index in the tile (may be -1)
  __device__ __forceinline__ LaneRole2() {
    using C = ClassGeo<K2, CLS>;
    const int lane = threadIdx.x & 31;
    q = (lane >> 2) & 3;
    j = (lane >> 4) * 4 + (lane & 3);
    if constexpr (C::kOdd) {
      tile = 2 * q + (j >> 2);
      g = C::kB + 2 * (j & 3);
    } else {
      tile = q;
      g = j;
    }
    c = 8 * C::kH + g;
    word0 = floor_div32(16 * g * K2 + 2 * C::kH * K2 + Geo<K2>::kDEven - 16);
  }
};

// Window (16-bit state) starting at bit P of the lane's word stream w[0..].
// Offsets 0 / 8 / 16 cost one instruction; others share a funnel shift with
// the window 16 bits away when there is one (same expression -> CSE).
template <int P, int NW>
__device__ __forceinline__ uint32_t win16(const uint32_t (&w)[NW]) {
  constexpr int i = P >> 5, r = P & 31;
  static_assert(P >= 0 && P + 16 <= NW * 32, "window outside the lane's words");
  if constexpr (r == 0) {
    return w[i] >> 16;
  } else if constexpr (r == 16) {
    return w[i] & 0xffffu;
  } else if constexpr (r == 8) {
    return __byte_perm(w[i], 0u, 0x4421);
  } else if constexpr (r < 16) {
    if constexpr (i >= 1) {
      return __funnelshift_l(w[i], w[i - 1], r + 16) & 0xffffu;
    } else {
      return (w[i] >> (16 - r)) & 0xffffu;
    }
  } else {
    return __funnelshift_l(w[i + 1], w[i], r) >> 16;
  }
}

// Window pairing plan (compile time): windows 16 or 8 bits apart share one
// funnel-shifted 32-bit "anchor" t (bits [A, A + 32) of the stream):
//   mode 0: window at A       = t >> 16
//   mode 1: window at A + 16  = t & 0xffff
//   mode 2: window at A + 8   = bytes 1..2 of t (one PRMT)
//   mode 3: no partner, win16 (1 or 2 instructions)
// Greedy over the 16 windows in stream order; deterministic. Only the
// instruction choice changes, never a value.
struct WinPlanData {
  int pos[16];
  int anchor[16];
  int mode[16];
};

template <int K2, int CLS>
__host__ __device__ constexpr WinPlanData make_win_plan() {
  using G = Geo<K2>;
  WinPlanData d{};
  const int off[4] = {0, G::kOff1, G::kOff2, G::kOff3};
  bool done[16] = {};
  for (int i = 0; i < 16; ++i) {
    d.pos[i] = ClassGeo<K2, CLS>::kO0 + (i >> 2) * G::kStep + off[i & 3];
  }
  for (int a = 0; a < 16; ++a) {
    if (done[a]) continue;
    int p16 = -1, p8 = -1;
    for (int b = a + 1; b < 16; ++b) {
      if (!done[b] && d.pos[b] == d.pos[a] + 16) p16 = b;
      if (!done[b] && d.pos[b] == d.pos[a] + 8) p8 = b;
    }
    d.anchor[a] = d.pos[a];
    d.mode[a] = (p16 < 0 && p8 < 0) ? 3 : 0;
    done[a] = true;
    if (p16 >= 0) {
      d.anchor[p16] = d.pos[a];
      d.mode[p16] = 1;
      done[p16] = true;
    }
    if (p8 >= 0) {
      d.anchor[p8] = d.pos[a];
      d.mode[p8] = 2;
      done[p8] = true;
    }
  }
  return d;
}

template <int K2, int CLS>
struct WinPlan {
  static constexpr WinPlanData kD = make_win_plan<K2, CLS>();
};

// Bits [A, A + 32) of the lane's stream (zeros past the last word; a partner
// window never reaches there: see the plan).
template <int A, int NW>
__device__ __forceinline__ uint32_t anchor32(const uint32_t (&w)[NW]) {
  constexpr int i = A >> 5, r = A & 31;
  if constexpr (r == 0) {
    return w[i];
  } else if constexpr (i + 1 < NW) {
    return __funnelshift_l(w[i + 1], w[i], r);
  } else {
    return w[i] << r;
  }
}

template <int K2, int CLS, int IDX, int NW>
__device__ __forceinline__ uint32_t plan_win(const uint32_t (&w)[NW]) {
  using Pl = WinPlan<K2, CLS>;
  constexpr int P = Pl::kD.pos[IDX], A = Pl::kD.anchor[IDX], M = Pl::kD.mode[IDX];
  if constexpr (M == 3) {
    return win16<P, NW>(w);
  } else {
    const uint32_t t = anchor32<A, NW>(w);
    if constexpr (M == 0) return t >> 16;
    else if constexpr (M == 1) return t & 0xffffu;
    else return __byte_perm(t, 0u, 0x4421);
  }
}

// Decode run U of the lane's column: b0 = rows (2U, 2U+1), b1 = rows
// (2U+8, 2U+9) as half2 bits; identical values to decode_run4.
template <int K2, int CLS, int CB, int U, int NW>
__device__ __forceinline__ void decode_run2(const uint32_t (&w)[NW], uint32_t& b0,
                                            uint32_t& b1) {
  const uint32_t s0 = plan_win<K2, CLS, 4 * U + 0, NW>(w);
  const uint32_t s1 = plan_win<K2, CLS, 4 * U + 1, NW>(w);
  const uint32_t s2 = plan_win<K2, CLS, 4 * U + 2, NW>(w);
  const uint32_t s3 = plan_win<K2, CLS, 4 * U + 3, NW>(w);
  b0 = decode2<CB>(s0, s1);
  b1 = decode2<CB>(s2, s3);
}

template <int K2, int CLS, int CB, int NW>
__device__ __forceinline__ void decode_column2(const uint32_t (&w)[NW],
                                               uint32_t (&b)[4][2]) {
  decode_run2<K2, CLS, CB, 0, NW>(w, b[0][0], b[0][1]);
  decode_run2<K2, CLS, CB, 1, NW>(w, b[1][0], b[1][1]);
  decode_run2<K2, CLS, CB, 2, NW>(w, b[2][0], b[2][1]);
  decode_run2<K2, CLS, CB, 3, NW>(w, b[3][0], b[3][1]);
}

// x' storage order of one 16-element k-tile in the decode2 path: half2
// pairs [0, 4, 1, 5, 2, 6, 3, 7], so run u's m8n8k4 A operand
// {pair u, pair u + 4} is two adjacent words (one LDG.128 holds two runs).
__host__ __device__ __forceinline__ constexpr int perm_pair_pos(int pair) {
  return pair < 4 ? 2 * pair : 2 * (pair - 4) + 1;
}

// Element index (within [0, k)) where logical element e is stored.
__host__ __device__ __forceinline__ constexpr int perm_elem(int e) {
  return (e & ~15) + 2 * perm_pair_pos((e & 15) >> 1) + (e & 1);
}

// Keeps a pointer in registers (stops nvcc re-deriving it from kernel
// parameters with 64-bit LEA chains at every load).
template <typename T>
__device__ __forceinline__ const T* pin_ptr(const T* p) {
  asm volatile("" : "+l"(p));
  return p;
}

// Words of k-tile `ko` (word offset from tile a): word 0 (ring wrap for g = 0
// lanes) and words 1 .. NW-1, consecutive.
template <int NW>
__device__ __forceinline__ void load_words(uint32_t (&w)[NW], const uint32_t* __restrict__ p0,
                                           const uint32_t* __restrict__ p1, uint32_t ko) {
  w[0] = __ldg(p0 + ko);
  const uint32_t* q = p1 + ko;
#pragma unroll
  for (int m = 1; m < NW; ++m) w[m] = __ldg(q + (m - 1));
}

__device__ __forceinline__ void load_x(uint4& lo, uint4& hi, const half* __restrict__ px,
                                       uint32_t xo, bool on) {
  if (on) {
    const uint4* q = reinterpret_cast<const uint4*>(px + xo);
    lo = __ldg(q);
    hi = __ldg(q + 1);
  }
}

}  // namespace exl3
}  // namespace sm70
}  // namespace onecat
