// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — benchmark-only gemv3 variants for test_exl3_decode3. Not in
// lib1cat_sm70.so: the server cannot reach them.
//
// Both keep the block of the first decode3 gemv (7e0ceec5) at 4 slices: 8 n-tiles
// (128 columns) of one k-quarter, one warp per column class (exl3_tile3.cuh), one
// fp32 plane per quarter, summed in mid3 / post3. Per k-tile both run decode2's
// tile_mma. They differ in one thing, where the tile words come from:
//   A  kStaging = false  every lane loads its own words into registers, two k-tile
//                        buffers; no shared memory or barrier in the k-tile loop;
//   B  kStaging = true   each k-tile group is read once (LDG.128) into a double
//                        buffer in shared memory, 4 k-tiles per barrier, the count
//                        a compile-time constant (7e0ceec5 tested it per k-tile).
// So B against 7e0ceec5 `--slices 4` shows the per-k-tile branches, A against B the
// staging, and production gemv3 against A the block shape (gemv2's: one class, the
// quarters in one block) with the constant row stride.
// The glue is production's. Same bits as forward2. Quarters must be a multiple of
// 4 k-tiles (true for 5120 x 2304 at ksplit 1): ONECAT_ERR_UNSUPPORTED otherwise.
#pragma once

#include "exl3_tile3.cuh"
#include "kernels/moe/moe_exl3_glue3.cuh"

namespace {

namespace x3 = onecat::sm70::exl3;

constexpr int kVarBlocksPerSm = 7;
constexpr int kVarGrid = kSms * kVarBlocksPerSm;
constexpr int kVarBatch = 4;  // k-tiles per pass / shared-memory batch

using VarRed = float (&)[kRows][x3::kCols3];

__device__ __forceinline__ int var_opaque(int v) {
  asm volatile("" : "+r"(v));
  return v;
}

__device__ __forceinline__ lay::WorkItem var_item(const Gemv3Args& g, int item) {
  return lay::work_item(item, g.nproj, lay::kQuarters * g.ksplit, g.n / x3::kCols3);
}

__device__ __forceinline__ int var_num_items(const Gemv3Args& g) {
  return __ldg(&g.ctl->num_groups) * g.nproj * lay::kQuarters * g.ksplit * (g.n / x3::kCols3);
}

// This lane's share of one k-tile group (Tile3).
template <int K2>
struct VarFetch {
  uint4 a, b;
  __device__ __forceinline__ void load(const uint32_t* p, int lane) {
    const uint4* q = reinterpret_cast<const uint4*>(p) + lane;
    if (x3::Tile3<K2>::has_chunk(lane, 0)) a = __ldg(q);
    if constexpr (x3::Tile3<K2>::kLoads == 2) {
      if (x3::Tile3<K2>::has_chunk(lane, 1)) b = __ldg(q + 32);
    }
  }
  __device__ __forceinline__ void store(uint32_t* p, int lane) const {
    uint4* q = reinterpret_cast<uint4*>(p) + lane;
    if (x3::Tile3<K2>::has_chunk(lane, 0)) *q = a;
    if constexpr (x3::Tile3<K2>::kLoads == 2) {
      if (x3::Tile3<K2>::has_chunk(lane, 1)) q[32] = b;
    }
  }
};

// A: the whole k-tile loop of one warp, class CLS, words straight from global
// memory. Tiles t + 1 are requested before tile t is computed, as in gemv2.
template <int K2, int CLS>
__device__ __forceinline__ void direct_loop(float (&d)[8], const uint32_t* tp, const half* px,
                                            bool on, int64_t st, int qlen) {
  constexpr int kNW = x3::ClassGeo<K2, CLS>::kNW;
  const int tid = var_opaque(threadIdx.x);
  int w0, w1;
  x3::lane_words3<K2, CLS>(tid & 31, x3::warp_tile0<K2>(tid >> 5), w0, w1);
  const uint32_t* p0 = pin_ptr(tp + w0);
  const uint32_t* p1 = pin_ptr(tp + w1);
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xla = z4, xha = z4, xlb = z4, xhb = z4;  // rows the lane does not own stay 0
  uint32_t wa[kNW], wb[kNW];
  const auto words = [&](uint32_t(&w)[kNW], int64_t off) {
    w[0] = __ldg(p0 + off);
#pragma unroll
    for (int m = 1; m < kNW; ++m) w[m] = __ldg(p1 + off + (m - 1));
  };
  words(wa, 0);
  load_x(xla, xha, px, 0u, on);
  for (int left = qlen / kVarBatch;;) {
    words(wb, st);
    load_x(xlb, xhb, px, 16u, on);
    tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
    p0 += 2 * st;
    p1 += 2 * st;
    words(wa, 0);
    load_x(xla, xha, px, 32u, on);
    tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
    words(wb, st);
    load_x(xlb, xhb, px, 48u, on);
    tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
    if (--left == 0) break;
    p0 += 2 * st;
    p1 += 2 * st;
    px += kVarBatch * 16;
    words(wa, 0);
    load_x(xla, xha, px, 0u, on);
    tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
  }
  tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
}

// B: 4 k-tiles of one warp from the batch in shared memory. xlo:xhi = x' of the
// current k-tile; `next` = another batch follows, so the x' after this one exists.
template <int K2, int CLS>
__device__ __forceinline__ void staged_batch(float (&d)[8], const uint32_t* batch, const half* px,
                                             bool on, bool next, uint4& xlo, uint4& xhi) {
  constexpr int kNW = x3::ClassGeo<K2, CLS>::kNW;
  const int tid = var_opaque(threadIdx.x);
  int w0, w1;
  x3::lane_words3<K2, CLS>(tid & 31, x3::warp_tile0<K2>(tid >> 5), w0, w1);
  const uint32_t *s0 = batch + w0, *s1 = batch + w1;
#pragma unroll
  for (int u = 0; u < kVarBatch; ++u) {
    uint32_t w[kNW];
    w[0] = s0[u * x3::kMaxGroupWords3];
#pragma unroll
    for (int m = 1; m < kNW; ++m) w[m] = s1[u * x3::kMaxGroupWords3 + m - 1];
    const uint4 lo = xlo, hi = xhi;
    load_x(xlo, xhi, px, (u + 1) * 16u, u + 1 < kVarBatch ? on : on && next);
    tile_mma<K2, CLS, kNW>(d, w, lo, hi);
  }
}

#define EXL3_VAR_CLASSES(FN)                     \
  if constexpr (x3::Tile3<K2>::kOdd) {           \
    switch (threadIdx.x >> 5) {                  \
      case 0: FN(0); break;                      \
      case 1: FN(1); break;                      \
      case 2: FN(2); break;                      \
      default: FN(3); break;                     \
    }                                            \
  } else {                                       \
    if (((threadIdx.x >> 5) & 1) == 0) FN(0); else FN(1); \
  }

template <int K2>
__device__ __forceinline__ void staged_loop(float (&d)[8], const uint32_t* tp, const half* px,
                                            bool on, int64_t st, int qlen, uint32_t* tiles) {
  constexpr int kBatchWords = kVarBatch * x3::kMaxGroupWords3;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  VarFetch<K2> pf;
  pf.a = pf.b = make_uint4(0u, 0u, 0u, 0u);
  uint4 xlo = pf.a, xhi = pf.a;  // rows the lane does not own stay 0
  const uint32_t* mine = pin_ptr(tp + warp * st);  // this warp's k-tile of a batch
  pf.load(mine, lane);
  load_x(xlo, xhi, px, 0u, on);
  pf.store(tiles + warp * x3::kMaxGroupWords3, lane);
  for (int left = qlen / kVarBatch, cur = 0;; cur ^= 1) {
    __syncthreads();  // batch `cur` complete, the other one free
    const bool next = --left != 0;
    mine += kVarBatch * st;
    if (next) pf.load(mine, lane);
#define EXL3_VAR_BATCH(CC) staged_batch<K2, CC>(d, tiles + cur * kBatchWords, px, on, next, xlo, xhi)
    EXL3_VAR_CLASSES(EXL3_VAR_BATCH)
#undef EXL3_VAR_BATCH
    if (!next) return;
    px += kVarBatch * 16;
    pf.store(tiles + (cur ^ 1) * kBatchWords + warp * x3::kMaxGroupWords3, lane);
  }
}

template <int K2, bool kStaging>
__device__ __forceinline__ void var_body(const Gemv3Args& g, int item, uint32_t* tiles, VarRed red) {
  const int qlen = (g.k >> 4) / (lay::kQuarters * g.ksplit);
  const int64_t st = static_cast<int64_t>(g.n >> 4) * x3::Tile3<K2>::kTW;
  const uint32_t* tp;
  const half* px;
  bool on;
  {
    const int lane = threadIdx.x & 31;
    const lay::WorkItem w = var_item(g, item);
    const Proj3& p = g.p[w.proj];
    const GroupDesc* gd = g.groups + w.group;
    const int t0 = w.slice * qlen;
    tp = pin_ptr(p.trellis + __ldg(p.offs + __ldg(&gd->expert)) + t0 * st +
                 w.col * x3::kTiles3 * x3::Tile3<K2>::kTW);
    const int arow = (lane >> 4) * 4 + (lane & 3);
    on = arow < __ldg(&gd->nrows);
    const int slot = on ? __ldg(&gd->rows[arow]) : 0;
    px = pin_ptr(p.x + static_cast<int64_t>(slot) * g.k + t0 * 16);
  }
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  if constexpr (kStaging) {
    staged_loop<K2>(d, tp, px, on, st, qlen, tiles);
  } else {
#define EXL3_VAR_DIRECT(CC) direct_loop<K2, CC>(d, tp, px, on, st, qlen)
    EXL3_VAR_CLASSES(EXL3_VAR_DIRECT)
#undef EXL3_VAR_DIRECT
  }
  const int tid = var_opaque(threadIdx.x), lane = tid & 31, warp = tid >> 5;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[x3::d_row3(lane, i)][x3::d_col3<K2>(x3::warp_class<K2>(warp), x3::warp_tile0<K2>(warp), lane,
                                            i)] = 0.f + d[i];  // decode2 starts at 0 too
  }
  __syncthreads();
  const lay::WorkItem w = var_item(g, var_opaque(item));
  const GroupDesc* gd = g.groups + w.group;
  float* yp = g.p[w.proj].y + w.slice * g.plane_stride + w.col * x3::kCols3;
  const int nrows = __ldg(&gd->nrows);
  for (int e = tid; e < nrows * (x3::kCols3 / 4); e += kWarps * 32) {  // 16-byte stores
    const int m = e >> 5, c = (e & 31) * 4;
    *reinterpret_cast<float4*>(yp + static_cast<int64_t>(__ldg(&gd->rows[m])) * g.n + c) =
        *reinterpret_cast<const float4*>(&red[m][c]);
  }
}

template <bool kStaging>
__global__ void __launch_bounds__(kWarps * 32, kVarBlocksPerSm)
    exl3_moe_gemv3_variant_kernel(const Gemv3Args g) {
  __shared__ __align__(16) uint32_t tiles[kStaging ? 2 * kVarBatch * x3::kMaxGroupWords3 : 4];
  __shared__ __align__(16) float red[kRows][x3::kCols3];
  __shared__ int next_sh;
  for (int item = blockIdx.x; item < var_num_items(g);) {
    int k2;
    {
      const lay::WorkItem w = var_item(g, item);
      k2 = g.uniform_k2 != 0 ? g.uniform_k2
                             : __ldg(g.p[w.proj].k2 + __ldg(&g.groups[w.group].expert));
    }
    switch (k2) {
      case 2: var_body<2, kStaging>(g, item, tiles, red); break;
      case 3: var_body<3, kStaging>(g, item, tiles, red); break;
      case 4: var_body<4, kStaging>(g, item, tiles, red); break;
      case 5: var_body<5, kStaging>(g, item, tiles, red); break;
      default: break;
    }
    if (var_num_items(g) <= static_cast<int>(gridDim.x)) return;
    if (threadIdx.x == 0) next_sh = atomicAdd(g.counter, 1) + static_cast<int>(gridDim.x);
    __syncthreads();
    item = next_sh;
    __syncthreads();  // red and tiles are free, next_sh is read
  }
}

#undef EXL3_VAR_CLASSES

template <bool kStaging>
OnecatStatus launch_variant(const Gemv3Args& g, int S, cudaStream_t st) {
  const int64_t most = static_cast<int64_t>(S) * g.nproj * lay::kQuarters * g.ksplit * (g.n / x3::kCols3);
  const int grid = static_cast<int>(std::min<int64_t>(kVarGrid, most));
  exl3_moe_gemv3_variant_kernel<kStaging><<<grid, kWarps * 32, 0, st>>>(g);
  return onecat::sm70::check_kernel_launch("exl3_moe_gemv3_variant");
}

inline bool variant_shape_ok(const OnecatMoeExl3Desc& d) {
  const int pass = lay::kQuarters * d.ksplit * kVarBatch;
  return (d.hidden_size >> 4) % pass == 0 && (d.intermediate_size >> 4) % pass == 0;
}

// onecat_moe_exl3_workspace_size3 / _forward3 of a variant (4 planes per part).
OnecatStatus variant_workspace_size(const OnecatMoeExl3Desc* desc, size_t* out_bytes) {
  const OnecatStatus st = check_forward3(desc);
  if (st != ONECAT_OK) return st;
  if (!variant_shape_ok(*desc)) return unsupported3("gemv3 variant: k-quarters not a multiple of 4 k-tiles");
  *out_bytes = layout3(*desc, lay::kQuarters).total;
  return ONECAT_OK;
}

OnecatStatus variant_forward(bool staging, OnecatSession sess, const OnecatMoeExl3Desc* desc,
                             const int32_t* expert_map, OnecatStream stream) {
  size_t need = 0;
  const OnecatStatus st = variant_workspace_size(desc, &need);
  if (st != ONECAT_OK) return st;
  return staging ? run_forward3<lay::kQuarters>(sess, desc, expert_map, stream, launch_variant<true>)
                 : run_forward3<lay::kQuarters>(sess, desc, expert_map, stream, launch_variant<false>);
}

}  // namespace
