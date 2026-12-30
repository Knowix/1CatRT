// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — block geometry of the benchmark-only gemv3 variants
// (exl3_gemv3_variants.cuh; host + device), not used by the library: 4 warps
// share the 8 n-tiles (128 columns) of one k-tile.
//
// One k-tile group is 8 tiles x 4 K2 words = 32 K2 contiguous words = 8 K2
// uint4 (256 / 384 / 512 / 640 B for K2 = 2 / 3 / 4 / 5). Lane l loads chunk l
// and, for K2 = 5, chunk 32 + l: every byte is requested once.
// The warps decode with decode2's class-uniform lanes:
//   odd K2 : warp w = class w (4 classes of 8 tiles x 4 columns);
//   even K2: warp w = class w & 1 of tiles 4 (w >> 1) .. + 3 (2 classes of
//            4 tiles x 8 columns, twice).
// Consecutive columns of a class start K2 (odd) or K2 / 2 (even) words apart,
// so a warp's word m has bank conflicts only at K2 = 4 and at the ring wrap.
// All functions here are pure, so test_exl3_decode3_ref.cu runs the
// kernel's own index maths on the CPU.
#pragma once

#include "kernels/common/exl3_decode2.cuh"

namespace onecat {
namespace sm70 {
namespace exl3 {

constexpr int kTiles3 = 8;               // n-tiles per block
constexpr int kCols3 = 16 * kTiles3;     // columns per block
constexpr int kMaxGroupWords3 = 32 * 5;  // K2 = 5

template <int K2>
struct Tile3 {
  static constexpr bool kOdd = (K2 & 1) != 0;
  static constexpr int kTW = Geo<K2>::kTW;
  static constexpr int kGroupWords = kTiles3 * kTW;    // = 32 K2
  static constexpr int kChunks = kGroupWords / 4;      // uint4 per k-tile group
  static constexpr int kLoads = (kChunks + 31) / 32;   // LDG.128 per lane
  // Lane `lane`'s load number `m` reads uint4 lane + 32 m of the group, if any.
  __host__ __device__ __forceinline__ static constexpr bool has_chunk(int lane, int m) {
    return lane + 32 * m < kChunks;
  }
  static_assert(kGroupWords <= kMaxGroupWords3 && kLoads <= 2, "K2 must be 2..5");
};

template <int K2>
__host__ __device__ __forceinline__ constexpr int warp_class(int warp) {
  return Tile3<K2>::kOdd ? warp : (warp & 1);
}
template <int K2>
__host__ __device__ __forceinline__ constexpr int warp_tile0(int warp) {
  return Tile3<K2>::kOdd ? 0 : 4 * (warp >> 1);
}

// Word offsets of a lane inside the k-tile group: word 0 (ring wrap for the
// g = 0 lanes) and words 1 .. kNW - 1, consecutive.
template <int K2, int CLS>
__host__ __device__ __forceinline__ void lane_words3(int lane, int tile0, int& w0, int& w1) {
  const LaneRole2<K2, CLS> r(lane);
  const int base = (tile0 + r.tile) * Tile3<K2>::kTW;
  w0 = base + (r.word0 < 0 ? Tile3<K2>::kTW - 1 : r.word0);
  w1 = base + r.word0 + 1;
}

// m8n8k4 f32 D fragment: element i of `lane` is (row, block column). Same
// mapping as exl3_moe_gemv2 (its red[] index followed by its nn -> column).
__host__ __device__ __forceinline__ int d_row3(int lane, int i) {
  return (lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0);
}
template <int K2>
__host__ __device__ __forceinline__ int d_col3(int cls, int tile0, int lane, int i) {
  const int q = (lane >> 2) & 3, jj = ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1);
  if constexpr (Tile3<K2>::kOdd) {
    return (2 * q + (jj >> 2)) * 16 + 8 * (cls >> 1) + (cls & 1) + 2 * (jj & 3);
  } else {
    return (tile0 + q) * 16 + 8 * cls + jj;
  }
}

}  // namespace exl3
}  // namespace sm70
}  // namespace onecat
