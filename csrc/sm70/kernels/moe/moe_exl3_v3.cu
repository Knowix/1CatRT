// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 routed-expert MoE, "decode3" path for SM70
// (onecat_moe_exl3_forward3). Opt-in, for decode / verify steps (up to 256
// slots); the decode2 kernels in moe_exl3_v2.cu are unchanged.
//
// What changes against decode2 (moe_exl3_v2.cu):
//   - the router ids are scanned once per layer: block 0 of pre3 writes the
//     compact list of local groups (one expert, up to 8 slots) and of local
//     slots; no later kernel looks at a slot of another rank;
//   - one block serves all column classes of 8 n-tiles: its 4 warps read each
//     k-tile group once (contiguous LDG.128) into shared memory, two batches of
//     4 k-tiles deep, and every warp decodes its class from there;
//   - fixed launch grids whose blocks loop over the work items, so the grid does
//     not depend on the routing (CUDA graphs, no host sync), and the k range of a
//     group is cut into 4 / 2 / 1 slices by the number of local groups.
//
// The output is meant to be BIT-IDENTICAL to onecat_moe_exl3_forward2 at the
// same ksplit. Decoded weights, the m8n8k4 sequence and the glue arithmetic are
// the same code. The fp32 chains are the same too: decode2 gives each of its 4
// warps a quarter of the k range and adds the 4 results in order; here a quarter
// starts from d = 0 as well, and the quarters are added in the same order, in the
// block (one slice) or in mid3 / post3 (more slices: a plane per quarter).
// STRICT HYGIENE: zero Torch / ATen / c10 / Python, zero getenv, lmem == 0B.

#include "../common/sm70_common.cuh"
#include "../common/exl3_tile3.cuh"
#include "moe_exl3_layout.h"
#include "moe_exl3_shared.cuh"

namespace {

using namespace onecat::sm70::exl3_moe;
namespace lay = onecat::sm70::exl3_layout;
using lay::ActiveSlot;
using lay::Ctl3;
using lay::GroupDesc;
using onecat::sm70::exl3::ClassGeo;
using onecat::sm70::exl3::d_col3;
using onecat::sm70::exl3::d_row3;
using onecat::sm70::exl3::fwht128;
using onecat::sm70::exl3::kCols3;
using onecat::sm70::exl3::kMaxGroupWords3;
using onecat::sm70::exl3::lane_words3;
using onecat::sm70::exl3::Tile3;
using onecat::sm70::exl3::warp_class;
using onecat::sm70::exl3::warp_tile0;

constexpr int kSms = 80;                      // V100
constexpr int kWarps = 4;
constexpr int kBlocksPerSm = 6;               // gemv3 (regs <= 80)
constexpr int kGemvGrid = kSms * kBlocksPerSm;
constexpr int kGlueBlocksPerSm = 4;           // mid3: more registers, no spill
constexpr int kGlueGrid = kSms * 3;
constexpr int kBatch = 4;                     // k-tiles per shared-memory batch, one per warp
constexpr int kRows = lay::kGroupRows;

struct Proj3 {
  const uint32_t* trellis;
  const int64_t* offs;
  const int32_t* k2;
  const half* x;  // [S, k], pair-permuted (perm_elem)
  float* y;       // [planes, S, n]
};

struct Gemv3Args {
  Proj3 p[2];
  const Ctl3* ctl;
  const GroupDesc* groups;
  int32_t* counter;  // next work item past the first grid
  int64_t plane_stride;
  int32_t nproj, k, n, ksplit, uniform_k2;
};

// ---- gemv3 ----

// 4 k-tiles (cnt < 4 only at the end of a quarter): decode this warp's class
// from shared memory and run the m8n8k4s. xlo:xhi = x' of the current k-tile; the
// next one is requested one k-tile ahead while `left` (k-tiles of the item
// from the batch start) lasts.
template <int K2, int CLS>
__device__ __forceinline__ void batch_mma(float (&d)[8], const uint32_t* w0, const uint32_t* w1,
                                          int cnt, int left, const half* px, uint32_t& xo,
                                          bool on, uint4& xlo, uint4& xhi) {
  constexpr int kNW = ClassGeo<K2, CLS>::kNW;
#pragma unroll
  for (int u = 0; u < kBatch; ++u) {
    if (u < cnt) {
      uint32_t w[kNW];
      w[0] = w0[u * kMaxGroupWords3];
#pragma unroll
      for (int m = 1; m < kNW; ++m) w[m] = w1[u * kMaxGroupWords3 + m - 1];
      const uint4 lo = xlo, hi = xhi;
      xo += 16u;
      load_x(xlo, xhi, px, xo, on && u + 1 < left);
      tile_mma<K2, CLS, kNW>(d, w, lo, hi);
    }
  }
}

template <int K2>
__device__ __forceinline__ void lane_words_rt(int cls, int lane, int tile0, int& w0, int& w1) {
  if constexpr (Tile3<K2>::kOdd) {
    if (cls == 2) return lane_words3<K2, 2>(lane, tile0, w0, w1);
    if (cls == 3) return lane_words3<K2, 3>(lane, tile0, w0, w1);
  }
  if (cls == 0) return lane_words3<K2, 0>(lane, tile0, w0, w1);
  lane_words3<K2, 1>(lane, tile0, w0, w1);
}

// This lane's share of one k-tile group (Tile3): held in registers while the
// block computes, then stored to the idle shared-memory batch.
template <int K2>
struct Prefetch {
  uint4 a, b;
  __device__ __forceinline__ void load(const uint32_t* p, int lane) {
    const uint4* q = reinterpret_cast<const uint4*>(p) + lane;
    if (Tile3<K2>::has_chunk(lane, 0)) a = __ldg(q);
    if constexpr (Tile3<K2>::kLoads == 2) {
      if (Tile3<K2>::has_chunk(lane, 1)) b = __ldg(q + 32);
    }
  }
  __device__ __forceinline__ void store(uint32_t* p, int lane) const {
    uint4* q = reinterpret_cast<uint4*>(p) + lane;
    if (Tile3<K2>::has_chunk(lane, 0)) *q = a;
    if constexpr (Tile3<K2>::kLoads == 2) {
      if (Tile3<K2>::has_chunk(lane, 1)) q[32] = b;
    }
  }
};

struct BlockMem {
  uint32_t (*tiles)[kBatch][kMaxGroupWords3];  // [2]
  float (*red)[kCols3];                        // [kRows]
};

struct Work {
  const GroupDesc* gd;
  int proj, slice, n0;
  int per_slice;     // quarters per slice
  bool per_quarter;  // the quarters of a slice go to separate planes
};

__device__ __forceinline__ int num_items(const Gemv3Args& g) {
  return __ldg(&g.ctl->num_groups) * g.nproj * __ldg(&g.ctl->slices) * (g.n / kCols3);
}

__device__ __forceinline__ Work decode_item(const Gemv3Args& g, int item) {
  const int slices = __ldg(&g.ctl->slices);
  const lay::WorkItem w = lay::work_item(item, g.nproj, slices, g.n / kCols3);
  return Work{g.groups + w.group, w.proj, w.slice, w.col * kCols3,
              lay::kQuarters * g.ksplit / slices, lay::quarters_apart(slices, g.ksplit)};
}

// An opaque copy: what is derived from it is recomputed, not kept in registers
// across the decode loop (that spills).
__device__ __forceinline__ int opaque(int v) {
  asm volatile("" : "+r"(v));
  return v;
}

// End of quarter `qi` of an item: add d to the block's sums (or start them),
// reset d, and store the rows when the quarter closes a plane. Planes are
// indexed by quarter (per_quarter, ksplit 1) or by slice.
template <int K2>
__device__ __forceinline__ void close_quarter(const Gemv3Args& g, int item, int qi, bool last,
                                              float (&d)[8], float (*red)[kCols3]) {
  const Work wk = decode_item(g, item);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const bool fresh = wk.per_quarter || qi == 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float& r = red[d_row3(lane, i)][d_col3<K2>(warp_class<K2>(warp), warp_tile0<K2>(warp), lane, i)];
    r = (fresh ? 0.f : r) + d[i];  // 0 + q0 + q1 + ..: decode2's order
    d[i] = 0.f;
  }
  if (!wk.per_quarter && !last) return;
  __syncthreads();
  const int plane = wk.per_quarter ? wk.slice * wk.per_slice + qi : wk.slice;
  float* yp = g.p[wk.proj].y + plane * g.plane_stride + wk.n0;
  const int nrows = __ldg(&wk.gd->nrows);
  for (int e = threadIdx.x; e < nrows * (kCols3 / 4); e += kWarps * 32) {  // 16 B stores
    const int m = e >> 5, c = (e & 31) * 4;
    *reinterpret_cast<float4*>(yp + static_cast<int64_t>(__ldg(&wk.gd->rows[m])) * g.n + c) =
        *reinterpret_cast<const float4*>(&red[m][c]);
  }
}

// One work item: 8 n-tiles of one group's expert over one k-slice.
template <int K2>
__device__ __forceinline__ void gemv3_item(const Gemv3Args& g, int item, const BlockMem& mem) {
  constexpr int kTW = Tile3<K2>::kTW;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int cls = warp_class<K2>(warp);
  int w0, w1;
  lane_words_rt<K2>(cls, lane, warp_tile0<K2>(warp), w0, w1);

  const int qlen = (g.k >> 4) / (lay::kQuarters * g.ksplit);  // k-tiles per quarter
  const uint32_t st = static_cast<uint32_t>(g.n >> 4) * kTW;  // one expert < 2^31 words
  const uint32_t* tp;
  const half* px;
  bool on;  // this lane feeds one of the group's rows
  int len;
  {
    const Work wk = decode_item(g, item);
    const Proj3& p = g.p[wk.proj];
    const int t0 = wk.slice * wk.per_slice * qlen;
    len = wk.per_slice * qlen;
    tp = pin_ptr(p.trellis + __ldg(p.offs + __ldg(&wk.gd->expert)) +
                 static_cast<int64_t>(t0) * st + (wk.n0 >> 4) * kTW);
    const int arow = (lane >> 4) * 4 + (lane & 3);  // m8n8k4 A row
    on = arow < __ldg(&wk.gd->nrows);
    const int slot = on ? __ldg(&wk.gd->rows[arow]) : 0;
    px = pin_ptr(p.x + static_cast<int64_t>(slot) * g.k + t0 * 16);
  }

  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xlo = z4, xhi = z4;  // rows the lane does not own stay 0
  uint32_t xo = 0u;
  Prefetch<K2> pf;
  pf.a = pf.b = z4;

  // t = first k-tile of the current batch, qi = its quarter (both from the
  // item's start); a batch never crosses a quarter.
  int t = 0, qi = 0, cur = 0, cnt = min(kBatch, qlen);
  if (warp < cnt) pf.load(tp + static_cast<uint32_t>(warp) * st, lane);
  load_x(xlo, xhi, px, 0u, on);
  if (warp < cnt) pf.store(mem.tiles[0][warp], lane);
  for (;;) {
    __syncthreads();  // tiles[cur] complete; tiles[cur ^ 1] and red are free
    const int te = t + cnt;
    const bool qdone = te == (qi + 1) * qlen, last = te == len;
    const int ncnt = last ? 0 : min(kBatch, (qi + (qdone ? 2 : 1)) * qlen - te);
    if (warp < ncnt) pf.load(tp + static_cast<uint32_t>(te + warp) * st, lane);
    const uint32_t* s0 = &mem.tiles[cur][0][w0];
    const uint32_t* s1 = &mem.tiles[cur][0][w1];
#define EXL3_BATCH(CC) batch_mma<K2, CC>(d, s0, s1, cnt, len - t, px, xo, on, xlo, xhi)
    if constexpr (Tile3<K2>::kOdd) {
      switch (cls) {
        case 0: EXL3_BATCH(0); break;
        case 1: EXL3_BATCH(1); break;
        case 2: EXL3_BATCH(2); break;
        default: EXL3_BATCH(3); break;
      }
    } else {
      if (cls == 0) EXL3_BATCH(0); else EXL3_BATCH(1);
    }
#undef EXL3_BATCH
    if (qdone) close_quarter<K2>(g, opaque(item), qi++, last, d, mem.red);
    if (last) break;
    cur ^= 1;
    if (warp < ncnt) pf.store(mem.tiles[cur][warp], lane);
    t = te;
    cnt = ncnt;
  }
  __syncthreads();  // red / tiles are free for the next item
}

// Fixed grid of up to kGemvGrid blocks. Block b takes item b, then items past
// the grid from an atomic counter; every item writes its own outputs, so the
// order in which items run cannot change the result.
__global__ void __launch_bounds__(kWarps * 32, kBlocksPerSm)
    exl3_moe_gemv3_kernel(const Gemv3Args g) {
  __shared__ __align__(16) uint32_t tiles[2][kBatch][kMaxGroupWords3];
  __shared__ __align__(16) float red[kRows][kCols3];
  __shared__ int next_sh;
  const BlockMem mem{tiles, red};
  int item = blockIdx.x;
  for (;;) {
    if (item >= num_items(g)) return;
    int k2;
    {
      const Work wk = decode_item(g, item);
      k2 = g.uniform_k2 != 0 ? g.uniform_k2 : __ldg(g.p[wk.proj].k2 + __ldg(&wk.gd->expert));
    }
    switch (k2) {
      case 2: gemv3_item<2>(g, item, mem); break;
      case 3: gemv3_item<3>(g, item, mem); break;
      case 4: gemv3_item<4>(g, item, mem); break;
      case 5: gemv3_item<5>(g, item, mem); break;
      default: break;
    }
    if (num_items(g) <= static_cast<int>(gridDim.x)) return;  // the first pass covered every item
    if (threadIdx.x == 0) next_sh = atomicAdd(g.counter, 1) + static_cast<int>(gridDim.x);
    __syncthreads();
    item = next_sh;
    __syncthreads();
  }
}

// ---- glue: decode2's pre2 / mid2 / post2 arithmetic, op for op, over the
// local slots only ----

// Block 0 of pre3: groups, local slots, per-token ranges of the local slots,
// the slice count; resets the two gemv work counters.
struct CompactOut {
  Ctl3* ctl;
  int32_t* counters;
  GroupDesc* groups;
  ActiveSlot* active;
  int32_t* tok_off;  // [T + 1] first local slot (index into active) per token
};

__device__ __forceinline__ void compact3(const int32_t* ids, const int32_t* map, int S, int top_k,
                                         int ksplit, int force, const CompactOut& o) {
  __shared__ int32_t e[lay::kMaxSlots3], rank[lay::kMaxSlots3];
  constexpr int kThreads = kGlueWarps * 32;
  const int tid = threadIdx.x;
  for (int s = tid; s < S; s += kThreads) e[s] = slot_expert(ids, map, s);
  __syncthreads();
  for (int s = tid; s < S; s += kThreads) rank[s] = lay::slot_rank(e, s);
  __syncthreads();
  for (int s = tid; s < S; s += kThreads) {
    if (e[s] < 0) continue;
    o.active[lay::active_before(e, s)] = ActiveSlot{s, e[s]};
    if (lay::rank_leads(rank[s])) lay::fill_group(e, S, s, o.groups + lay::leaders_before(rank, s));
  }
  for (int t = tid; t * top_k <= S; t += kThreads) o.tok_off[t] = lay::active_before(e, t * top_k);
  if (tid == 0) {
    const int ng = lay::leaders_before(rank, S);
    *o.ctl = Ctl3{ng, lay::active_before(e, S), lay::pick_slices(ng, ksplit, force)};
    o.counters[0] = 0;
    o.counters[1] = 0;
  }
}

// The nth local slot (slot order), or -1. Warp-wide; e = its expert.
__device__ __forceinline__ int nth_active(const int32_t* ids, const int32_t* map, int S, int nth,
                                          int& e) {
  const int lane = threadIdx.x & 31;
  for (int c0 = 0; c0 < S; c0 += 32) {
    const int t = c0 + lane;
    const int el = t < S ? slot_expert(ids, map, t) : -1;
    const unsigned act = __ballot_sync(0xffffffffu, el >= 0);
    const int c = __popc(act);
    if (nth < c) {
      const bool hit = el >= 0 && __popc(act & ((1u << lane) - 1u)) == nth;
      const int src = __ffs(__ballot_sync(0xffffffffu, hit)) - 1;
      e = __shfl_sync(0xffffffffu, el, src);
      return c0 + src;
    }
    nth -= c;
  }
  return -1;
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_pre3_kernel(const half* __restrict__ x, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ map, const half* __restrict__ suh_g,
                         const half* __restrict__ suh_u, half* __restrict__ xg,
                         half* __restrict__ xu, int k, int S, int top_k, int ksplit, int force,
                         const CompactOut out) {
  if (blockIdx.x == 0) {
    compact3(ids, map, S, top_k, ksplit, force, out);
    return;
  }
  const int gb = ((k >> 7) + kGlueWarps - 1) / kGlueWarps;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int it = blockIdx.x - 1; it < S * gb; it += gridDim.x - 1) {
    int e = -1;
    const int s = nth_active(ids, map, S, it / gb, e);
    if (s < 0) return;  // past the last local slot
    const int o = ((it % gb) * kGlueWarps + warp) * 128 + lane * 4;
    if (o >= k) continue;
    float x4[4], g[4], v[4];
    load4h(x + static_cast<int64_t>(s / top_k) * k + o, x4);
    load4h(suh_g + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
    fwht128(v);
    store4h_perm(xg + static_cast<int64_t>(s) * k, o, v);
    load4h(suh_u + static_cast<int64_t>(e) * k + o, g);
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = x4[i] * g[i];
    fwht128(v);
    store4h_perm(xu + static_cast<int64_t>(s) * k, o, v);
  }
}

// Partials of one row in decode2's order: over the split-K parts, each part the
// in-order sum of its `per_part` planes (4 quarters, or 1 already summed).
__device__ __forceinline__ void sum_planes(const float* y, int64_t stride, int ksplit,
                                           int per_part, float (&v)[4]) {
  v[0] = v[1] = v[2] = v[3] = 0.f;
  for (int z = 0; z < ksplit; ++z) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int w = 0; w < per_part; ++w) {
      const float4 b = *reinterpret_cast<const float4*>(y + (z * per_part + w) * stride);
      a[0] += b.x; a[1] += b.y; a[2] += b.z; a[3] += b.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] += a[i];
  }
}

__global__ void __launch_bounds__(kGlueWarps * 32, kGlueBlocksPerSm)
    exl3_moe_mid3_kernel(const float* __restrict__ yg, const float* __restrict__ yu,
                         const Ctl3* __restrict__ ctl, const ActiveSlot* __restrict__ active,
                         const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                         const half* __restrict__ suh_d, half* __restrict__ h, int n, float limit,
                         int ksplit, int64_t plane_stride) {
  const int gb = ((n >> 7) + kGlueWarps - 1) / kGlueWarps;
  const int total = ctl->num_active * gb;
  const int per_part = lay::quarters_apart(ctl->slices, ksplit) ? lay::kQuarters : 1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int it = blockIdx.x; it < total; it += gridDim.x) {
    const int o = ((it % gb) * kGlueWarps + warp) * 128 + lane * 4;
    if (o >= n) continue;
    const ActiveSlot as = active[it / gb];
    const int64_t e = static_cast<int64_t>(as.expert) * n + o;
    const int64_t r = static_cast<int64_t>(as.slot) * n + o;
    float g[4], u[4], sg[4], su[4], sd[4];
    sum_planes(yg + r, plane_stride, ksplit, per_part, g);
    sum_planes(yu + r, plane_stride, ksplit, per_part, u);
    fwht128(g);
    fwht128(u);
    load4h(svh_g + e, sg);
    load4h(svh_u + e, su);
    load4h(suh_d + e, sd);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float gg = g[i] * sg[i], uu = u[i] * su[i];
      if (limit > 0.f) {
        gg = fminf(gg, limit);
        uu = fminf(fmaxf(uu, -limit), limit);
      }
      g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
    }
    fwht128(g);
    store4h_perm(h + static_cast<int64_t>(as.slot) * n, o, g);
  }
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_post3_kernel(const float* __restrict__ yd, const Ctl3* __restrict__ ctl,
                          const ActiveSlot* __restrict__ active,
                          const int32_t* __restrict__ tok_off, const float* __restrict__ w,
                          const half* __restrict__ svh_d, float* __restrict__ out, int n,
                          int ksplit, int64_t plane_stride) {
  const int t = blockIdx.y;
  const int o = (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 + (threadIdx.x & 31) * 4;
  if (o >= n) return;
  const int per_part = lay::quarters_apart(ctl->slices, ksplit) ? lay::kQuarters : 1;
  const int end = tok_off[t + 1];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int a = tok_off[t]; a < end; ++a) {  // slot order, as decode2's top_k loop
    const ActiveSlot as = active[a];
    float v[4], sv[4];
    sum_planes(yd + static_cast<int64_t>(as.slot) * n + o, plane_stride, ksplit, per_part, v);
    fwht128(v);
    load4h(svh_d + static_cast<int64_t>(as.expert) * n + o, sv);
    const float ww = w[as.slot];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
  }
  *reinterpret_cast<float4*>(out + static_cast<int64_t>(t) * n + o) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

// ---- host ----

OnecatStatus fail(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_INVALID_ARG;
}

OnecatStatus unsupported(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_UNSUPPORTED;
}

// Same descriptor checks as the other forwards (dimensions multiples of 128,
// ksplit 1..8, mul1), then decode3's own limits.
OnecatStatus check_forward3(const OnecatMoeExl3Desc* desc) {
  size_t base = 0;
  const OnecatStatus st = onecat_moe_exl3_workspace_size(desc, &base);
  if (st != ONECAT_OK) return st;
  const OnecatMoeExl3Desc& d = *desc;
  if (!lay::quarters_ok(static_cast<size_t>(d.hidden_size), static_cast<size_t>(d.ksplit)) ||
      !lay::quarters_ok(static_cast<size_t>(d.intermediate_size), static_cast<size_t>(d.ksplit))) {
    return unsupported("exl3 forward3: k / 16 must be a multiple of 4 * ksplit");
  }
  if (static_cast<int64_t>(d.num_tokens) * d.top_k > lay::kMaxSlots3) {
    return unsupported("exl3 forward3: more than 256 slots");
  }
  return ONECAT_OK;
}

lay::Fwd3Layout layout3(const OnecatMoeExl3Desc& d) {
  return lay::fwd3_layout(static_cast<size_t>(d.num_tokens), static_cast<size_t>(d.top_k),
                          static_cast<size_t>(d.hidden_size),
                          static_cast<size_t>(d.intermediate_size), static_cast<size_t>(d.ksplit));
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

OnecatStatus launch_gemv3(const Gemv3Args& g, int S, cudaStream_t st) {
  // Most items any routing of S slots can give (no more blocks than that).
  const int64_t most = static_cast<int64_t>(S) * g.nproj * lay::planes3(g.ksplit) * (g.n / kCols3);
  const int grid = static_cast<int>(std::min<int64_t>(kGemvGrid, most));
  exl3_moe_gemv3_kernel<<<grid, kWarps * 32, 0, st>>>(g);
  return onecat::sm70::check_kernel_launch("exl3_moe_gemv3");
}

}  // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" OnecatStatus onecat_moe_exl3_workspace_size3(const OnecatMoeExl3Desc* desc,
                                                        size_t* out_bytes) {
  if (out_bytes == nullptr) return fail("onecat_moe_exl3_workspace_size3: null out");
  const OnecatStatus st = check_forward3(desc);
  if (st != ONECAT_OK) return st;
  *out_bytes = layout3(*desc).total;
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_moe_exl3_forward3(OnecatSession sess,
                                                 const OnecatMoeExl3Desc* desc,
                                                 const int32_t* expert_map, int32_t flags,
                                                 OnecatStream stream) {
  OnecatStatus st = check_forward3(desc);
  if (st != ONECAT_OK) return st;
  const OnecatMoeExl3Desc& d = *desc;
  if (d.num_tokens == 0) return ONECAT_OK;
  if (d.output == nullptr || d.hidden_states == nullptr || d.expert_ids == nullptr ||
      d.expert_weights == nullptr || d.w1_trellis == nullptr || d.w3_trellis == nullptr ||
      d.w2_trellis == nullptr || d.w13_offsets == nullptr || d.w2_offsets == nullptr ||
      (d.uniform_k2 == 0 && (d.w13_k2 == nullptr || d.w2_k2 == nullptr)) ||
      d.w1_suh == nullptr || d.w1_svh == nullptr || d.w3_suh == nullptr ||
      d.w3_svh == nullptr || d.w2_suh == nullptr || d.w2_svh == nullptr) {
    return fail("onecat_moe_exl3_forward3: null pointer");
  }
  if (!aligned16(d.w1_trellis) || !aligned16(d.w3_trellis) || !aligned16(d.w2_trellis)) {
    return fail("onecat_moe_exl3_forward3: trellis buffers must be 16-byte aligned");
  }
  const lay::Fwd3Layout L = layout3(d);
  if (d.workspace == nullptr || !aligned16(d.workspace) || d.workspace_bytes < L.total) {
    return fail("onecat_moe_exl3_forward3: workspace too small or not 16-byte aligned");
  }
  const int force = (flags >> ONECAT_MOE_EXL3_F3_SLICES_SHIFT) & 7;
  const int S = d.num_tokens * d.top_k;
  const int H = d.hidden_size, I = d.intermediate_size;
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_forward3");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  if (S == 0) {
    ONECAT_CUDA_CHECK(cudaMemsetAsync(d.output, 0,
                                      static_cast<size_t>(d.num_tokens) * H * sizeof(float), cs));
    return ONECAT_OK;
  }
  char* ws = static_cast<char*>(d.workspace);
  char* rows = ws + L.rows;
  half* xg = reinterpret_cast<half*>(rows + L.r.xg);
  half* xu = reinterpret_cast<half*>(rows + L.r.xu);
  float* yg = reinterpret_cast<float*>(rows + L.r.yg);
  float* yu = reinterpret_cast<float*>(rows + L.r.yu);
  half* hb = reinterpret_cast<half*>(rows + L.r.h);
  float* yd = reinterpret_cast<float*>(rows + L.r.yd);
  const CompactOut co{reinterpret_cast<Ctl3*>(ws + L.ctl),
                      reinterpret_cast<int32_t*>(ws + L.counters),
                      reinterpret_cast<GroupDesc*>(ws + L.groups),
                      reinterpret_cast<ActiveSlot*>(ws + L.active),
                      reinterpret_cast<int32_t*>(ws + L.tok_off)};

  exl3_moe_pre3_kernel<<<1 + std::min(kGlueGrid, S * glue_blocks(H)), kGlueWarps * 32, 0, cs>>>(
      static_cast<const half*>(d.hidden_states), d.expert_ids, expert_map,
      static_cast<const half*>(d.w1_suh), static_cast<const half*>(d.w3_suh), xg, xu, H, S,
      d.top_k, d.ksplit, force, co);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_pre3")) != ONECAT_OK) return st;

  Gemv3Args g{};
  g.p[0] = Proj3{static_cast<const uint32_t*>(d.w1_trellis), d.w13_offsets, d.w13_k2, xg, yg};
  g.p[1] = Proj3{static_cast<const uint32_t*>(d.w3_trellis), d.w13_offsets, d.w13_k2, xu, yu};
  g.ctl = co.ctl;
  g.groups = co.groups;
  g.counter = co.counters;
  g.plane_stride = static_cast<int64_t>(S) * I;
  g.nproj = 2;
  g.k = H;
  g.n = I;
  g.ksplit = d.ksplit;
  g.uniform_k2 = d.uniform_k2;
  if ((st = launch_gemv3(g, S, cs)) != ONECAT_OK) return st;

  exl3_moe_mid3_kernel<<<std::min(kGlueGrid, S * glue_blocks(I)), kGlueWarps * 32, 0, cs>>>(
      yg, yu, co.ctl, co.active, static_cast<const half*>(d.w1_svh),
      static_cast<const half*>(d.w3_svh), static_cast<const half*>(d.w2_suh), hb, I,
      d.swiglu_limit, d.ksplit, g.plane_stride);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_mid3")) != ONECAT_OK) return st;

  g.p[0] = Proj3{static_cast<const uint32_t*>(d.w2_trellis), d.w2_offsets, d.w2_k2, hb, yd};
  g.p[1] = g.p[0];
  g.counter = co.counters + 1;
  g.plane_stride = static_cast<int64_t>(S) * H;
  g.nproj = 1;
  g.k = I;
  g.n = H;
  if ((st = launch_gemv3(g, S, cs)) != ONECAT_OK) return st;

  exl3_moe_post3_kernel<<<dim3(glue_blocks(H), d.num_tokens), kGlueWarps * 32, 0, cs>>>(
      yd, co.ctl, co.active, co.tok_off, d.expert_weights, static_cast<const half*>(d.w2_svh),
      d.output, H, d.ksplit, g.plane_stride);
  return onecat::sm70::check_kernel_launch("exl3_moe_post3");
}
