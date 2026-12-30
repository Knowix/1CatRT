// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 routed-expert MoE, "decode3" path for SM70
// (onecat_moe_exl3_forward3). Opt-in, for decode / verify steps (up to 256
// slots); the decode2 kernels in moe_exl3_v2.cu are unchanged.
//
// gemv3 is decode2's gemv2 block: 32 columns of one class, one k-quarter per
// warp (always 4 k-slices), words and x' loaded straight into registers with two
// k-tile buffers, the quarters added in the block. What changes:
//   - the router ids are scanned once per layer: block 0 of pre3 writes the
//     compact list of local groups (one expert, up to 8 slots). gemv2 rescans
//     the slots in every block and launches the blocks of remote slots too;
//   - a fixed launch grid whose blocks loop over the work items, so the grid does
//     not depend on the routing (CUDA graphs, no host sync). An item is resolved
//     once, before its k-tile loop;
//   - the k-tile loop runs four k-tiles per pass (a compile-time count, so no test
//     per k-tile) and the row stride is a constant: words and x' are immediate
//     offsets from three pointers advanced once per pass, where gemv2 forms three
//     64-bit addresses per k-tile. K2 = 4 also reads words 1 and 2 as one LDG.64.
//     The dequant and m8n8k4 step is decode2's own tile_mma.
//
// The output is meant to be BIT-IDENTICAL to onecat_moe_exl3_forward2 at the
// same ksplit: same weights, same fp32 chains, same order of additions.
// STRICT HYGIENE: zero Torch / ATen / c10 / Python, zero getenv, lmem == 0B.

#include "../common/sm70_common.cuh"
#include "../common/exl3_decode2.cuh"
#include "moe_exl3_glue3.cuh"
#include "moe_exl3_layout.h"
#include "moe_exl3_shared.cuh"

namespace {

using onecat::sm70::exl3::ClassGeo;
using onecat::sm70::exl3::Geo;
using onecat::sm70::exl3::LaneRole2;

constexpr int kBlocksPerSm = 8;  // <= 64 registers; the runtime-stride kernel: 7 (<= 72)
constexpr int kGemvGrid = kSms * kBlocksPerSm;
constexpr int kPass = 4;  // k-tiles per pass of the constant-stride loop

// Are words 1 and 2 of every lane of the class one aligned uint2? K2 = 4: 3 words
// per lane and word0 = 2 g - 1, odd for every g (tiles are 16-byte aligned).
template <int K2, int CLS>
constexpr bool words12_aligned() {
  return K2 == 4 && ClassGeo<K2, CLS>::kNW == 3 &&
         (onecat::sm70::exl3::floor_div32(2 * ClassGeo<K2, CLS>::kH * K2 + Geo<K2>::kDEven - 16) &
          1) != 0;
}

// Words of the k-tile `off` words past p0 / p1: word 0 (ring wrap for the g = 0
// lanes) and words 1 .. NW - 1, consecutive.
template <int K2, int CLS, int NW>
__device__ __forceinline__ void load_words3(uint32_t (&w)[NW], const uint32_t* p0,
                                            const uint32_t* p1, int64_t off) {
  w[0] = __ldg(p0 + off);
  if constexpr (words12_aligned<K2, CLS>()) {
    const uint2 v = __ldg(reinterpret_cast<const uint2*>(p1 + off));
    w[1] = v.x;
    w[2] = v.y;
  } else {
#pragma unroll
    for (int m = 1; m < NW; ++m) w[m] = __ldg(p1 + off + (m - 1));
  }
}

// A work item: 32 columns of one group's expert over one split-K part.
struct Item3 {
  const GroupDesc* gd;
  int proj, z, col;  // col = which of the n / 32 column blocks
};

__device__ __forceinline__ Item3 resolve_item(const Gemv3Args& g, int item) {
  const lay::WorkItem w = lay::work_item(item, g.nproj, g.ksplit, g.n >> 5);
  return Item3{g.groups + w.group, w.proj, w.slice, w.col};
}

__device__ __forceinline__ int num_items(const Gemv3Args& g) {
  return __ldg(&g.ctl->num_groups) * g.nproj * g.ksplit * (g.n >> 5);
}

// An opaque copy: what is derived from it is computed here, not hoisted out of
// the item loop or kept in registers across the k-tile loop (either spills).
__device__ __forceinline__ int opaque(int v) {
  asm volatile("" : "+r"(v));
  return v;
}

// One work item, class CLS (= col % number of classes). NT = n / 16 if known at
// compile time (then every quarter is a multiple of kPass k-tiles, see
// launch_gemv3), else 0.
template <int K2, int CLS, int NT>
__device__ __forceinline__ void gemv3_body(const Gemv3Args& g, int item,
                                           float (&red)[kWarps][kRows][32]) {
  using C = ClassGeo<K2, CLS>;
  constexpr int kNW = C::kNW, kTW = Geo<K2>::kTW;
  const int tid = opaque(threadIdx.x);
  const int lane = tid & 31, warp = tid >> 5;
  const LaneRole2<K2, CLS> r(lane);
  const int ntn = NT != 0 ? NT : g.n >> 4;
  const int qlen = (g.k >> 4) / (lay::kQuarters * g.ksplit);  // k-tiles per warp
  const uint32_t *p0, *p1;
  const half* px;
  bool on;  // this lane feeds one of the group's rows
  {
    const Item3 it = resolve_item(g, item);
    const Proj3& p = g.p[it.proj];
    const int t0 = (it.z * lay::kQuarters + warp) * qlen;
    const uint32_t* tile =
        p.trellis + __ldg(p.offs + __ldg(&it.gd->expert)) +
        (static_cast<int64_t>(t0) * ntn + it.col / C::kNumCls * C::kGroupTiles + r.tile) * kTW;
    p0 = pin_ptr(tile + (r.word0 < 0 ? kTW - 1 : r.word0));
    p1 = pin_ptr(tile + (r.word0 + 1));
    const int arow = (lane >> 4) * 4 + (lane & 3);  // this lane's m8n8k4 A row
    on = arow < __ldg(&it.gd->nrows);
    const int slot = on ? __ldg(&it.gd->rows[arow]) : 0;
    px = pin_ptr(p.x + static_cast<int64_t>(slot) * g.k + t0 * 16);
  }

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint32_t wa[kNW], wb[kNW];
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xla = z4, xha = z4, xlb = z4, xhb = z4;  // rows the lane does not own stay 0
  load_words3<K2, CLS>(wa, p0, p1, 0);
  load_x(xla, xha, px, 0u, on);
  if constexpr (NT != 0) {
    constexpr int kSt = NT * kTW;
    for (int left = qlen / kPass;;) {
      load_words3<K2, CLS>(wb, p0, p1, kSt);
      load_x(xlb, xhb, px, 16u, on);
      tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
      load_words3<K2, CLS>(wa, p0, p1, 2 * kSt);
      load_x(xla, xha, px, 32u, on);
      tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
      load_words3<K2, CLS>(wb, p0, p1, 3 * kSt);
      load_x(xlb, xhb, px, 48u, on);
      tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
      if (--left == 0) break;
      p0 += kPass * kSt;
      p1 += kPass * kSt;
      px += kPass * 16;
      load_words3<K2, CLS>(wa, p0, p1, 0);
      load_x(xla, xha, px, 0u, on);
      tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
    }
    tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
  } else {
    // Any n and any quarter length: gemv2's loop, runtime stride.
    const int64_t st = static_cast<int64_t>(ntn) * kTW;
    int t = 0;
    for (; t + 2 < qlen; t += 2) {
      load_words3<K2, CLS>(wb, p0, p1, st);
      load_x(xlb, xhb, px, 16u, on);
      tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
      p0 += 2 * st;
      p1 += 2 * st;
      px += 32;
      load_words3<K2, CLS>(wa, p0, p1, 0);
      load_x(xla, xha, px, 0u, on);
      tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
    }
    if (t + 1 < qlen) {
      load_words3<K2, CLS>(wb, p0, p1, st);
      load_x(xlb, xhb, px, 16u, on);
      tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
      tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
    } else {
      tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
    }
  }

  // As gemv2: D fragment -> red[warp][row][8 q + B column], then the quarters in
  // order (fixed fp32 order), one row of 32 columns per group row.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
       [8 * r.q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[i];
  }
  __syncthreads();
  const Item3 it = resolve_item(g, opaque(item));
  float* yz = g.p[it.proj].y + it.z * g.plane_stride;
  const int nrows = __ldg(&it.gd->nrows);
  for (int e = tid; e < nrows * 32; e += kWarps * 32) {
    const int m = e >> 5, nn = e & 31;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];
    const int q = nn >> 3, jj = nn & 7;
    int tl, gg;
    if constexpr (C::kOdd) {
      tl = 2 * q + (jj >> 2);
      gg = C::kB + 2 * (jj & 3);
    } else {
      tl = q;
      gg = jj;
    }
    const int col = (it.col / C::kNumCls * C::kGroupTiles + tl) * 16 + 8 * C::kH + gg;
    yz[static_cast<int64_t>(__ldg(&it.gd->rows[m])) * g.n + col] = acc;
  }
}

// Fixed grid of up to kGemvGrid blocks. Block b takes item b, then items past
// the grid from an atomic counter; every item writes its own outputs, so the
// order in which items run cannot change the result.
template <int NT>
__global__ void __launch_bounds__(kWarps * 32, NT != 0 ? kBlocksPerSm : kBlocksPerSm - 1)
    exl3_moe_gemv3_kernel(const Gemv3Args g) {
  __shared__ float red[kWarps][kRows][32];
  __shared__ int next_sh;
  for (int item = blockIdx.x; item < num_items(g);) {
    int k2, cls;
    {
      const Item3 it = resolve_item(g, item);
      k2 = g.uniform_k2 != 0 ? g.uniform_k2 : __ldg(g.p[it.proj].k2 + __ldg(&it.gd->expert));
      // Even K2: 2 classes of 4-tile column groups; odd K2: 4 of 8-tile groups (n
      // is a multiple of 128, so both tile the n / 32 column blocks exactly).
      cls = it.col % ((k2 & 1) ? 4 : 2);
    }
#define EXL3_BODY(KK, CC) gemv3_body<KK, CC, NT>(g, item, red)
#define EXL3_CLS2(KK) \
  if (cls == 0) EXL3_BODY(KK, 0); else EXL3_BODY(KK, 1);
#define EXL3_CLS4(KK)               \
  switch (cls) {                    \
    case 0: EXL3_BODY(KK, 0); break; \
    case 1: EXL3_BODY(KK, 1); break; \
    case 2: EXL3_BODY(KK, 2); break; \
    default: EXL3_BODY(KK, 3); break; \
  }
    switch (k2) {
      case 2: EXL3_CLS2(2) break;
      case 3: EXL3_CLS4(3) break;
      case 4: EXL3_CLS2(4) break;
      case 5: EXL3_CLS4(5) break;
      default: break;
    }
#undef EXL3_CLS4
#undef EXL3_CLS2
#undef EXL3_BODY
    if (num_items(g) <= static_cast<int>(gridDim.x)) return;  // the first pass covered every item
    if (threadIdx.x == 0) next_sh = atomicAdd(g.counter, 1) + static_cast<int>(gridDim.x);
    __syncthreads();  // also: every thread has finished reading red
    item = next_sh;   // written again only after the next item's barrier
  }
}

OnecatStatus launch_gemv3(const Gemv3Args& g, int S, cudaStream_t st) {
  // Most items any routing of S slots can give (no more blocks than that).
  const int64_t most = static_cast<int64_t>(S) * g.nproj * g.ksplit * (g.n >> 5);
  const int grid = static_cast<int>(std::min<int64_t>(kGemvGrid, most));
  // Constant-stride kernels for the 2304- and 5120-wide outputs when a warp's
  // k-quarter is whole passes; every other shape takes the runtime-stride one.
  const bool passes = (g.k >> 4) % (lay::kQuarters * g.ksplit * kPass) == 0;
  if (passes && g.n == 2304) {
    exl3_moe_gemv3_kernel<2304 / 16><<<grid, kWarps * 32, 0, st>>>(g);
  } else if (passes && g.n == 5120) {
    exl3_moe_gemv3_kernel<5120 / 16><<<grid, kWarps * 32, 0, st>>>(g);
  } else {
    exl3_moe_gemv3_kernel<0><<<grid, kWarps * 32, 0, st>>>(g);
  }
  return onecat::sm70::check_kernel_launch("exl3_moe_gemv3");
}

}  // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" OnecatStatus onecat_moe_exl3_workspace_size3(const OnecatMoeExl3Desc* desc,
                                                        size_t* out_bytes) {
  if (out_bytes == nullptr) return fail3("onecat_moe_exl3_workspace_size3: null out");
  const OnecatStatus st = check_forward3(desc);
  if (st != ONECAT_OK) return st;
  *out_bytes = layout3(*desc, 1).total;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_exl3_forward3(OnecatSession sess,
                                                 const OnecatMoeExl3Desc* desc,
                                                 const int32_t* expert_map, int32_t flags,
                                                 OnecatStream stream) {
  if (flags != 0) return fail3("onecat_moe_exl3_forward3: flags must be 0");
  return run_forward3<1>(sess, desc, expert_map, stream, launch_gemv3);
}
