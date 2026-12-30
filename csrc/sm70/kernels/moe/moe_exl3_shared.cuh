// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — device helpers shared by the EXL3 routed-expert decode2
// (moe_exl3_v2.cu) and decode3 (moe_exl3_v3.cu) kernels: slot -> local expert,
// x' loads, the per-k-tile decode + mma step, and the glue load / store order.
#pragma once

#include "../common/sm70_common.cuh"
#include "../common/exl3_decode2.cuh"

namespace onecat::sm70::exl3_moe {

using exl3::decode_column2;
using exl3::H2U32;
using exl3::kCbMul1;
using exl3::mma884;
using exl3::perm_elem;

constexpr int kGlueWarps = 4;

__device__ __forceinline__ int slot_expert(const int32_t* __restrict__ ids,
                                           const int32_t* __restrict__ map, int s) {
  const int g = ids[s];
  return (map == nullptr || g < 0) ? g : map[g];
}

// Keeps a pointer in registers (stops nvcc re-deriving it from kernel
// parameters with 64-bit LEA chains at every load).
template <typename T>
__device__ __forceinline__ const T* pin_ptr(const T* p) {
  asm volatile("" : "+l"(p));
  return p;
}

__device__ __forceinline__ void load_x(uint4& lo, uint4& hi, const half* __restrict__ px,
                                       uint32_t xo, bool on) {
  if (on) {
    const uint4* q = reinterpret_cast<const uint4*>(px + xo);
    lo = __ldg(q);
    hi = __ldg(q + 1);
  }
}

// One k-tile: decode the lane's column (4 runs) and 4 m8n8k4, in the order
// of moe_exl3.cu's mma_ktiles (u = 0..3).
template <int K2, int CLS, int NW>
__device__ __forceinline__ void tile_mma(float (&d)[8], const uint32_t (&w)[NW],
                                         const uint4& lo, const uint4& hi) {
  uint32_t bb[4][2];
  decode_column2<K2, CLS, kCbMul1, NW>(w, bb);
  const uint32_t a0[2] = {lo.x, lo.y}, a1[2] = {lo.z, lo.w};
  const uint32_t a2[2] = {hi.x, hi.y}, a3[2] = {hi.z, hi.w};
  mma884(d, a0, bb[0]);
  mma884(d, a1, bb[1]);
  mma884(d, a2, bb[2]);
  mma884(d, a3, bb[3]);
}

__device__ __forceinline__ void load4h(const half* p, float (&v)[4]) {
  const uint2 r = *reinterpret_cast<const uint2*>(p);
  H2U32 a, b;
  a.u = r.x;
  b.u = r.y;
  const float2 f0 = __half22float2(a.h), f1 = __half22float2(b.h);
  v[0] = f0.x;
  v[1] = f0.y;
  v[2] = f1.x;
  v[3] = f1.y;
}

// Elements o .. o + 3 (o % 4 == 0) of a pair-permuted row: two half2 stores.
__device__ __forceinline__ void store4h_perm(half* row, int o, const float (&v)[4]) {
  H2U32 a, b;
  a.h = __floats2half2_rn(v[0], v[1]);
  b.h = __floats2half2_rn(v[2], v[3]);
  *reinterpret_cast<uint32_t*>(row + perm_elem(o)) = a.u;
  *reinterpret_cast<uint32_t*>(row + perm_elem(o + 2)) = b.u;
}

inline int glue_blocks(int width) { return (width / 128 + kGlueWarps - 1) / kGlueWarps; }

}  // namespace onecat::sm70::exl3_moe
