// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 routed-expert MoE, "decode2" path for SM70
// (onecat_moe_exl3_forward2 / onecat_moe_exl3_gemv2). Opt-in; the
// onecat_moe_exl3_forward path in moe_exl3.cu is unchanged.
//
// Same math as moe_exl3.cu, op for op, so the output is meant to be
// BIT-IDENTICAL to onecat_moe_exl3_forward at the same ksplit:
//   - every column keeps its 4 warp k-ranges (warp_range / ksplit_range
//     unchanged), the same m8n8k4 sequence (k-tile order, runs u = 0..3, the
//     same A pairs {x pair u, x pair u+4} and B rows) and the same fixed-order
//     warp sum; split-K partials, mid and post are the same code;
//   - only the lane -> column assignment (class-uniform warps,
//     exl3_decode2.cuh), the window extraction (compile-time offsets), the
//     address arithmetic (running pointers) and the x' storage order (pair
//     permuted, perm_elem) change. Decoded fp16 weights are the same bits.
// Additions:
//   - self-grouping (flag ONECAT_MOE_EXL3_F2_GROUP): slots that share an
//     expert are decoded once for up to 8 rows (m8n8k4 A rows), without a
//     separate grouping launch: the block of each 8th slot of an expert (by
//     slot order) computes that group, the others exit. Same per-row MMA
//     chain, so the same bits as per-slot (multi-row verify path, T = 2..8);
//   - expert_map: global router ids are mapped to local ids inside the
//     kernels (EP), replacing the memcpy + remap launches.
// STRICT HYGIENE: zero Torch / ATen / c10 / Python, zero getenv, lmem == 0B.

#include "../common/sm70_common.cuh"
#include "../common/exl3_trellis.cuh"
#include "../common/exl3_decode2.cuh"

namespace {

using onecat::sm70::exl3::ClassGeo;
using onecat::sm70::exl3::decode_column2;
using onecat::sm70::exl3::fwht128;
using onecat::sm70::exl3::Geo;
using onecat::sm70::exl3::H2U32;
using onecat::sm70::exl3::kCbMul1;
using onecat::sm70::exl3::LaneRole2;
using onecat::sm70::exl3::mma884;
using onecat::sm70::exl3::perm_elem;

constexpr int kWarps = 4;       // gemv: warps per block, each a k-slice (as moe_exl3.cu)
constexpr int kMinBlocks = 6;   // gemv: blocks per SM (regs <= 80; no spill)
constexpr int kRows = 8;        // m8n8k4 A rows = slots per group
constexpr int kGlueWarps = 4;
constexpr int kMaxKSplit = 8;
constexpr int kMaxGridY = 65535;
constexpr int kMinK2 = 2;
constexpr int kMaxK2 = 5;
constexpr int kMaxGroupSlots = 256;  // self-grouping scans all slots per block
constexpr int kFlagGroup = 1;

struct Proj2 {
  const uint32_t* trellis;
  const int64_t* offs;
  const int32_t* k2;
  const half* x;  // [S, k], pair-permuted per 16-element k-tile (perm_elem)
  float* y;       // [ksplit, S, n]
};

struct Gemv2Args {
  Proj2 a, b;
  const int32_t* ids;  // [S] expert per slot (global ids if map != nullptr)
  const int32_t* map;  // optional [E_global] global -> local (-1 = other rank)
  int32_t ny;          // S
  int32_t k, n, ksplit, uniform_k2, group;
  int64_t split_stride;
};

__device__ __forceinline__ int slot_expert(const int32_t* __restrict__ ids,
                                           const int32_t* __restrict__ map, int s) {
  const int g = ids[s];
  return (map == nullptr || g < 0) ? g : map[g];
}

// Identical to moe_exl3.cu (the k partition decides the fp32 summation order).
__device__ __forceinline__ void warp_range(int lo, int hi, int warp, int& a, int& b) {
  const int len = hi - lo, per = (len + kWarps - 1) / kWarps;
  a = lo + min(warp * per, len);
  b = lo + min((warp + 1) * per, len);
}

__device__ __forceinline__ void ksplit_range(const Gemv2Args& g, int& lo, int& hi) {
  const int ktiles = g.k >> 4;
  const int per = (ktiles + g.ksplit - 1) / g.ksplit;
  lo = min(static_cast<int>(blockIdx.z) * per, ktiles);
  hi = min(lo + per, ktiles);
}

// Warp 0: rows[] = the up-to-8 slots of expert e whose rank (slot order among
// the slots of e) is in [rank(s), rank(s) + 8) if rank(s) % 8 == 0, else
// *nrows = 0 (another block owns slot s's group). Deterministic.
__device__ void group_rows(const Gemv2Args& g, int s, int e, int* rows, int* nrows) {
  const int lane = threadIdx.x & 31;
  int rank = 0, total = 0;
  for (int c0 = 0; c0 < g.ny; c0 += 32) {
    const int t = c0 + lane;
    const bool m = t < g.ny && slot_expert(g.ids, g.map, t) == e;
    const unsigned bal = __ballot_sync(0xffffffffu, m);
    if (s >= c0 && s < c0 + 32) rank = total + __popc(bal & ((1u << (s - c0)) - 1u));
    total += __popc(bal);
  }
  if (rank & (kRows - 1)) {
    if (lane == 0) *nrows = 0;
    return;
  }
  const int count = min(kRows, total - rank);
  int before = 0;
  for (int c0 = 0; c0 < g.ny; c0 += 32) {
    const int t = c0 + lane;
    const bool m = t < g.ny && slot_expert(g.ids, g.map, t) == e;
    const unsigned bal = __ballot_sync(0xffffffffu, m);
    if (m) {
      const int rr = before + __popc(bal & ((1u << lane) - 1u)) - rank;
      if (rr >= 0 && rr < kRows) rows[rr] = t;
    }
    before += __popc(bal);
  }
  if (lane >= count && lane < kRows) rows[lane] = -1;
  if (lane == 0) *nrows = count;
}

// Words of k-tile `ko` (word offset from tile a): word 0 (ring wrap for g = 0
// lanes) and words 1 .. NW-1, consecutive.
// Keeps a pointer in registers (stops nvcc re-deriving it from kernel
// parameters with 64-bit LEA chains at every load).
template <typename T>
__device__ __forceinline__ const T* pin_ptr(const T* p) {
  asm volatile("" : "+l"(p));
  return p;
}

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

// One block's share: columns of class CLS in column group `grp`, rows
// rows[0 .. nrows), k-tiles [tk_lo, tk_hi) split over the 4 warps.
template <int K2, int CLS>
__device__ __forceinline__ void gemv2_body(const uint32_t* __restrict__ tr,
                                           const half* __restrict__ x,
                                           float* __restrict__ yz, int k, int n,
                                           int grp, int tk_lo, int tk_hi,
                                           const int* rows, int nrows,
                                           float (&red)[kWarps][kRows][32]) {
  using C = ClassGeo<K2, CLS>;
  constexpr int kNW = C::kNW, kTW = Geo<K2>::kTW;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const LaneRole2<K2, CLS> r;
  const int ntn = n >> 4;
  int a, b;
  warp_range(tk_lo, tk_hi, warp, a, b);
  const int64_t stride = static_cast<int64_t>(ntn) * kTW;
  const uint32_t* t0 =
      tr + (static_cast<int64_t>(a) * ntn + grp * C::kGroupTiles + r.tile) * kTW;
  const uint32_t* p0 = pin_ptr(t0 + (r.word0 < 0 ? kTW - 1 : r.word0));  // word 0 (ring wrap)
  const uint32_t* p1 = pin_ptr(t0 + (r.word0 + 1));                       // words 1 .. kNW-1
  const int arow = (lane >> 4) * 4 + (lane & 3);  // this lane's m8n8k4 A row
  const bool on = arow < nrows;
  const half* px = pin_ptr(x + static_cast<int64_t>(on ? rows[arow] : 0) * k + a * 16);
  float d[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  uint32_t wa[kNW], wb[kNW];
  const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
  uint4 xla = z4, xha = z4, xlb = z4, xhb = z4;  // rows the lane does not own stay 0
  // Tiles t = 0 .. nt-1 of [a, b) in order, one tile of lookahead. Offsets
  // are 32-bit (one expert < 2^31 words); the pair loop has no branch inside.
  const int nt = b - a;
  const uint32_t st = static_cast<uint32_t>(stride);
  int t = 0;
  uint32_t ko = 0u, xo = 0u;
  if (nt > 0) {
    load_words<kNW>(wa, p0, p1, 0u);
    load_x(xla, xha, px, 0u, on);
  }
  for (; t + 2 < nt; t += 2) {
    load_words<kNW>(wb, p0, p1, ko + st);
    load_x(xlb, xhb, px, xo + 16u, on);
    tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
    ko += 2u * st;
    xo += 32u;
    load_words<kNW>(wa, p0, p1, ko);
    load_x(xla, xha, px, xo, on);
    tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
  }
  if (t + 1 < nt) {
    load_words<kNW>(wb, p0, p1, ko + st);
    load_x(xlb, xhb, px, xo + 16u, on);
    tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
    tile_mma<K2, CLS, kNW>(d, wb, xlb, xhb);
  } else if (t < nt) {
    tile_mma<K2, CLS, kNW>(d, wa, xla, xha);
  }
  // m8n8k4 f32 D fragment -> red[warp][row][8 q + B column] (moe_exl3.cu's
  // group layout; row 0 is the per-slot result).
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    red[warp][(lane & 1) + ((i >> 1) & 1) * 2 + (lane >= 16 ? 4 : 0)]
       [8 * r.q + ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1)] = d[i];
  }
  __syncthreads();
  for (int e = threadIdx.x; e < nrows * 32; e += kWarps * 32) {
    const int m = e >> 5, nn = e & 31;
    float acc = 0.f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) acc += red[w][m][nn];  // fixed order, as moe_exl3.cu
    const int q = nn >> 3, jj = nn & 7;
    int tile, g;
    if constexpr (C::kOdd) {
      tile = 2 * q + (jj >> 2);
      g = C::kB + 2 * (jj & 3);
    } else {
      tile = q;
      g = jj;
    }
    const int col = (grp * C::kGroupTiles + tile) * 16 + 8 * C::kH + g;
    yz[static_cast<int64_t>(rows[m]) * n + col] = acc;
  }
}

#define EXL3_CLS2(KK, FN) \
  if (cls == 0) FN(KK, 0); else FN(KK, 1);
#define EXL3_CLS4(KK, FN)                \
  switch (cls) {                         \
    case 0: FN(KK, 0); break;            \
    case 1: FN(KK, 1); break;            \
    case 2: FN(KK, 2); break;            \
    default: FN(KK, 3); break;           \
  }

// grid (n / 32, S or 2S, ksplit). Block x = (column group, class): even K2
// has 2 classes of 4-tile groups, odd K2 4 classes of 8-tile groups (n is a
// multiple of 128, so both tile the grid exactly).
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
    exl3_moe_gemv2_kernel(const Gemv2Args g) {
  int s = blockIdx.y;
  Proj2 p = g.a;
  if (s >= g.ny) {
    s -= g.ny;
    p = g.b;
  }
  const int e = slot_expert(g.ids, g.map, s);
  if (e < 0) return;
  __shared__ int rows[kRows];
  __shared__ int nrows_sh;
  __shared__ float red[kWarps][kRows][32];
  if (g.group) {
    if (threadIdx.x < 32) group_rows(g, s, e, rows, &nrows_sh);
  } else if (threadIdx.x == 0) {
    rows[0] = s;
    nrows_sh = 1;
  }
  __syncthreads();
  const int nrows = nrows_sh;
  if (nrows == 0) return;
  int lo, hi;
  ksplit_range(g, lo, hi);
  const int k2 = g.uniform_k2 != 0 ? g.uniform_k2 : p.k2[e];
  const uint32_t* tr = p.trellis + p.offs[e];
  float* yz = p.y + blockIdx.z * g.split_stride;
  const int ncls = (k2 & 1) ? 4 : 2;
  const int grp = static_cast<int>(blockIdx.x) / ncls, cls = static_cast<int>(blockIdx.x) % ncls;
#define EXL3_BODY(KK, CC) \
  gemv2_body<KK, CC>(tr, p.x, yz, g.k, g.n, grp, lo, hi, rows, nrows, red)
  switch (k2) {
    case 2: EXL3_CLS2(2, EXL3_BODY) break;
    case 3: EXL3_CLS4(3, EXL3_BODY) break;
    case 4: EXL3_CLS2(4, EXL3_BODY) break;
    case 5: EXL3_CLS4(5, EXL3_BODY) break;
    default: break;
  }
#undef EXL3_BODY
}
#undef EXL3_CLS2
#undef EXL3_CLS4

// ---- glue: moe_exl3.cu's pre / mid / post with expert_map and the
// pair-permuted x' / h storage; arithmetic unchanged, op for op ----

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

__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 + (threadIdx.x & 31) * 4;
}

int glue_blocks(int width) { return (width / 128 + kGlueWarps - 1) / kGlueWarps; }

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_pre2_kernel(const half* __restrict__ x, const int32_t* __restrict__ ids,
                         const int32_t* __restrict__ map, const half* __restrict__ suh_g,
                         const half* __restrict__ suh_u, half* __restrict__ xg,
                         half* __restrict__ xu, int k, int top_k) {
  const int s = blockIdx.y;
  const int e = slot_expert(ids, map, s);
  if (e < 0) return;
  const int o = glue_offset();
  if (o >= k) return;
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

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_mid2_kernel(const float* __restrict__ yg, const float* __restrict__ yu,
                         const int32_t* __restrict__ ids, const int32_t* __restrict__ map,
                         const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                         const half* __restrict__ suh_d, half* __restrict__ h, int n,
                         float limit, int ksplit, int64_t split_stride) {
  const int s = blockIdx.y;
  const int ee = slot_expert(ids, map, s);
  if (ee < 0) return;
  const int o = glue_offset();
  if (o >= n) return;
  const int64_t e = static_cast<int64_t>(ee) * n + o;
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
    if (limit > 0.f) {
      gg = fminf(gg, limit);
      uu = fminf(fmaxf(uu, -limit), limit);
    }
    g[i] = gg / (1.f + __expf(-gg)) * uu * sd[i];
  }
  fwht128(g);
  store4h_perm(h + static_cast<int64_t>(s) * n, o, g);
}

__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_post2_kernel(const float* __restrict__ yd, const int32_t* __restrict__ ids,
                          const int32_t* __restrict__ map, const float* __restrict__ w,
                          const half* __restrict__ svh_d, float* __restrict__ out, int n,
                          int top_k, int ksplit, int64_t split_stride) {
  const int t = blockIdx.y;
  const int o = glue_offset();
  if (o >= n) return;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < top_k; ++j) {
    const int s = t * top_k + j;
    const int e = slot_expert(ids, map, s);
    if (e < 0) continue;
    float v[4] = {0.f, 0.f, 0.f, 0.f}, sv[4];
    for (int z = 0; z < ksplit; ++z) {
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

// ---- W15 #3 / #4 (opt-in, onecat_moe_exl3_forward2_fused): mid2 into the w13
// gemv2 launch and post2 into the w2 gemv2 launch. exl3_moe_gemv2_kernel's
// statements (copied, not shared, so its default build is untouched) plus a
// tail: the last block to finish a 128-column chunk (fence + counter; counters
// are reset by that block, so they are zero after every launch and graph
// replays are safe) runs mid2 / post2's statements for that chunk, reading the
// other blocks' fp32 partials through L2 (__ldcg). Chunk c of n is written by
// blocks x = 4c .. 4c+3 (n / 32 blocks of 32 columns, either class layout).
constexpr int kFuseMid = 1;
constexpr int kFusePost = 2;

struct FuseArgs {
  unsigned* ctr;  // zeroed; mid: [S][n/128], post: [T][n/128]
  int top_k;
  // mid (w13 launch): w1 / w3 svh, w2 suh, h out, SwiGLU limit
  const half* svh_g;
  const half* svh_u;
  const half* suh_d;
  half* hb;
  float limit;
  // post (w2 launch): router weights, w2 svh, fp32 out [T, H]
  const float* w;
  const half* svh_d;
  float* out;
};

// mid2 for slot s, elements o .. o+3 (one warp = one 128-element chunk).
__device__ __forceinline__ void mid2_chunk(const Gemv2Args& g, const FuseArgs& f, int s,
                                           int o) {
  const int n = g.n;
  const int ee = slot_expert(g.ids, g.map, s);
  const int64_t e = static_cast<int64_t>(ee) * n + o;
  float gg[4] = {0.f, 0.f, 0.f, 0.f}, u[4] = {0.f, 0.f, 0.f, 0.f};
  float sg[4], su[4], sd[4];
  for (int z = 0; z < g.ksplit; ++z) {  // split-K partials, fixed order
    const int64_t r = z * g.split_stride + static_cast<int64_t>(s) * n + o;
    const float4 a = __ldcg(reinterpret_cast<const float4*>(g.a.y + r));
    const float4 b = __ldcg(reinterpret_cast<const float4*>(g.b.y + r));
    gg[0] += a.x; gg[1] += a.y; gg[2] += a.z; gg[3] += a.w;
    u[0] += b.x; u[1] += b.y; u[2] += b.z; u[3] += b.w;
  }
  fwht128(gg);
  fwht128(u);
  load4h(f.svh_g + e, sg);
  load4h(f.svh_u + e, su);
  load4h(f.suh_d + e, sd);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float g2 = gg[i] * sg[i], uu = u[i] * su[i];
    if (f.limit > 0.f) {
      g2 = fminf(g2, f.limit);
      uu = fminf(fmaxf(uu, -f.limit), f.limit);
    }
    gg[i] = g2 / (1.f + __expf(-g2)) * uu * sd[i];
  }
  fwht128(gg);
  store4h_perm(f.hb + static_cast<int64_t>(s) * n, o, gg);
}

// post2 for token t, elements o .. o+3.
__device__ __forceinline__ void post2_chunk(const Gemv2Args& g, const FuseArgs& f, int t,
                                            int o) {
  const int n = g.n;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int j = 0; j < f.top_k; ++j) {
    const int s = t * f.top_k + j;
    const int e = slot_expert(g.ids, g.map, s);
    if (e < 0) continue;
    float v[4] = {0.f, 0.f, 0.f, 0.f}, sv[4];
    for (int z = 0; z < g.ksplit; ++z) {
      const float4 a = __ldcg(reinterpret_cast<const float4*>(
          g.a.y + z * g.split_stride + static_cast<int64_t>(s) * n + o));
      v[0] += a.x; v[1] += a.y; v[2] += a.z; v[3] += a.w;
    }
    fwht128(v);
    load4h(f.svh_d + static_cast<int64_t>(e) * n + o, sv);
    const float ww = f.w[s];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] += ww * v[i] * sv[i];
  }
  *reinterpret_cast<float4*>(f.out + static_cast<int64_t>(t) * n + o) =
      make_float4(acc[0], acc[1], acc[2], acc[3]);
}

__device__ __forceinline__ int local_slots(const Gemv2Args& g, int top_k, int t) {
  int c = 0;
  for (int j = 0; j < top_k; ++j) c += slot_expert(g.ids, g.map, t * top_k + j) >= 0 ? 1 : 0;
  return c;
}

#define EXL3_CLS2(KK, FN) \
  if (cls == 0) FN(KK, 0); else FN(KK, 1);
#define EXL3_CLS4(KK, FN)                \
  switch (cls) {                         \
    case 0: FN(KK, 0); break;            \
    case 1: FN(KK, 1); break;            \
    case 2: FN(KK, 2); break;            \
    default: FN(KK, 3); break;           \
  }

template <int FUSE>
__global__ void __launch_bounds__(kWarps * 32, kMinBlocks)
    exl3_moe_gemv2_fused_kernel(const Gemv2Args g, const FuseArgs f) {
  int s = blockIdx.y;
  Proj2 p = g.a;
  if (s >= g.ny) {
    s -= g.ny;
    p = g.b;
  }
  const int e = slot_expert(g.ids, g.map, s);
  if (e < 0) {
    // post2 writes zeros for a token none of whose slots is on this rank: block
    // (4c, first slot of t, z 0) does it for chunk c (no block arrives there).
    if constexpr (FUSE == kFusePost) {
      if (blockIdx.z == 0 && (blockIdx.x & 3) == 0 && (s % f.top_k) == 0 &&
          threadIdx.x < 32 && local_slots(g, f.top_k, s / f.top_k) == 0) {
        const int o = static_cast<int>(blockIdx.x >> 2) * 128 + (threadIdx.x & 31) * 4;
        *reinterpret_cast<float4*>(f.out + static_cast<int64_t>(s / f.top_k) * g.n + o) =
            make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
    return;
  }
  __shared__ int rows[kRows];
  __shared__ int nrows_sh;
  __shared__ float red[kWarps][kRows][32];
  if (g.group) {
    if (threadIdx.x < 32) group_rows(g, s, e, rows, &nrows_sh);
  } else if (threadIdx.x == 0) {
    rows[0] = s;
    nrows_sh = 1;
  }
  __syncthreads();
  const int nrows = nrows_sh;
  if (nrows == 0) return;
  int lo, hi;
  ksplit_range(g, lo, hi);
  const int k2 = g.uniform_k2 != 0 ? g.uniform_k2 : p.k2[e];
  const uint32_t* tr = p.trellis + p.offs[e];
  float* yz = p.y + blockIdx.z * g.split_stride;
  const int ncls = (k2 & 1) ? 4 : 2;
  const int grp = static_cast<int>(blockIdx.x) / ncls, cls = static_cast<int>(blockIdx.x) % ncls;
#define EXL3_BODY(KK, CC) \
  gemv2_body<KK, CC>(tr, p.x, yz, g.k, g.n, grp, lo, hi, rows, nrows, red)
  switch (k2) {
    case 2: EXL3_CLS2(2, EXL3_BODY) break;
    case 3: EXL3_CLS4(3, EXL3_BODY) break;
    case 4: EXL3_CLS2(4, EXL3_BODY) break;
    case 5: EXL3_CLS4(5, EXL3_BODY) break;
    default: break;
  }
#undef EXL3_BODY
#undef EXL3_CLS2
#undef EXL3_CLS4
  // ---- tail ----
  __shared__ int s_tok[kRows];
  __shared__ int s_cnt;
  const int c = static_cast<int>(blockIdx.x) >> 2, nch = g.n >> 7;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    int cnt = 0;
    if constexpr (FUSE == kFuseMid) {
      // Arrivals per (group leader s, chunk): 4 x-blocks x 2 projections x ksplit.
      unsigned* ctr = f.ctr + static_cast<int64_t>(s) * nch + c;
      if (atomicAdd(ctr, 1u) + 1u == 8u * static_cast<unsigned>(g.ksplit)) {
        *ctr = 0u;
        cnt = 1;
      }
    } else {
      // Arrivals per (token, chunk): its local slots x 4 x-blocks x ksplit (a
      // group never holds two slots of one token: top-k experts are distinct).
      for (int m = 0; m < nrows; ++m) {
        const int t = rows[m] / f.top_k;
        const unsigned want = static_cast<unsigned>(local_slots(g, f.top_k, t)) * 4u *
                              static_cast<unsigned>(g.ksplit);
        unsigned* ctr = f.ctr + static_cast<int64_t>(t) * nch + c;
        if (atomicAdd(ctr, 1u) + 1u == want) {
          *ctr = 0u;
          s_tok[cnt++] = t;
        }
      }
    }
    s_cnt = cnt;
  }
  __syncthreads();
  if (s_cnt == 0) return;
  __threadfence();
  const int warp = threadIdx.x >> 5, o = c * 128 + (threadIdx.x & 31) * 4;
  if constexpr (FUSE == kFuseMid) {
    for (int m = warp; m < nrows; m += kWarps) mid2_chunk(g, f, rows[m], o);
  } else {
    for (int i = warp; i < s_cnt; i += kWarps) post2_chunk(g, f, s_tok[i], o);
  }
}

// ---- host ----

OnecatStatus fail(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_INVALID_ARG;
}

OnecatStatus check_shape2(int k, int n, int ksplit, int ny, bool two) {
  if (k <= 0 || n <= 0 || (k & 15) || (n & 127)) {
    return fail("exl3 gemv2: k must be a multiple of 16 and n of 128");
  }
  if (ksplit < 1 || ksplit > kMaxKSplit || ksplit > (k >> 4)) {
    return fail("exl3 gemv2: ksplit must be 1..8 and <= k / 16");
  }
  if ((two ? 2 * ny : ny) > kMaxGridY) return fail("exl3 gemv2: too many slots for one launch");
  return ONECAT_OK;
}

OnecatStatus launch_gemv2(const Gemv2Args& g, bool two, cudaStream_t st) {
  const dim3 grid(g.n / 32, two ? 2 * g.ny : g.ny, g.ksplit);
  exl3_moe_gemv2_kernel<<<grid, kWarps * 32, 0, st>>>(g);
  return onecat::sm70::check_kernel_launch("exl3_moe_gemv2");
}

size_t align256(size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); }

}  // namespace

// ============================================================================
// Public C ABI Implementation
// ============================================================================

extern "C" OnecatStatus onecat_moe_exl3_gemv2(OnecatSession sess,
                                              const OnecatMoeExl3GemvDesc* desc,
                                              const int32_t* expert_map, int32_t flags,
                                              OnecatStream stream) {
  if (desc == nullptr) return fail("onecat_moe_exl3_gemv2: null desc");
  if (desc->group_expert != nullptr) return fail("onecat_moe_exl3_gemv2: explicit groups unsupported");
  if (desc->num_slots < 0) return fail("onecat_moe_exl3_gemv2: negative count");
  if (desc->num_slots == 0) return ONECAT_OK;
  if (desc->codebook != kCbMul1) return ONECAT_ERR_UNSUPPORTED;
  if (desc->uniform_k2 != 0 && (desc->uniform_k2 < kMinK2 || desc->uniform_k2 > kMaxK2)) {
    return fail("onecat_moe_exl3_gemv2: uniform_k2 must be 0 or 2..5");
  }
  OnecatStatus st = check_shape2(desc->k, desc->n, desc->ksplit, desc->num_slots, false);
  if (st != ONECAT_OK) return st;
  if (desc->trellis == nullptr || desc->expert_offsets == nullptr || desc->x == nullptr ||
      desc->y == nullptr || desc->slot_expert == nullptr ||
      (desc->uniform_k2 == 0 && desc->expert_k2 == nullptr)) {
    return fail("onecat_moe_exl3_gemv2: null pointer");
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_gemv2");
  }
  Gemv2Args g{};
  g.a = Proj2{static_cast<const uint32_t*>(desc->trellis), desc->expert_offsets,
              desc->expert_k2, static_cast<const half*>(desc->x), desc->y};
  g.b = g.a;
  g.ids = desc->slot_expert;
  g.map = expert_map;
  g.ny = desc->num_slots;
  g.k = desc->k;
  g.n = desc->n;
  g.ksplit = desc->ksplit;
  g.uniform_k2 = desc->uniform_k2;
  g.group = (flags & kFlagGroup) && desc->num_slots <= kMaxGroupSlots ? 1 : 0;
  g.split_stride = static_cast<int64_t>(desc->num_slots) * desc->n;
  return launch_gemv2(g, false, onecat::detail::unwrap_stream(stream));
}

extern "C" OnecatStatus onecat_moe_exl3_forward2(OnecatSession sess,
                                                 const OnecatMoeExl3Desc* desc,
                                                 const int32_t* expert_map, int32_t flags,
                                                 OnecatStream stream) {
  if (desc == nullptr) return fail("onecat_moe_exl3_forward2: null desc");
  const OnecatMoeExl3Desc& d = *desc;
  size_t need = 0;
  OnecatStatus st = onecat_moe_exl3_workspace_size(desc, &need);  // same checks + layout
  if (st != ONECAT_OK) return st;
  if (d.num_tokens == 0) return ONECAT_OK;
  if ((d.hidden_size & 127) || (d.intermediate_size & 127)) {
    return fail("onecat_moe_exl3_forward2: hidden / intermediate must be multiples of 128");
  }
  if (d.output == nullptr || d.hidden_states == nullptr || d.expert_ids == nullptr ||
      d.expert_weights == nullptr || d.w1_trellis == nullptr || d.w3_trellis == nullptr ||
      d.w2_trellis == nullptr || d.w13_offsets == nullptr || d.w2_offsets == nullptr ||
      (d.uniform_k2 == 0 && (d.w13_k2 == nullptr || d.w2_k2 == nullptr)) ||
      d.w1_suh == nullptr || d.w1_svh == nullptr || d.w3_suh == nullptr ||
      d.w3_svh == nullptr || d.w2_suh == nullptr || d.w2_svh == nullptr) {
    return fail("onecat_moe_exl3_forward2: null pointer");
  }
  if (d.workspace == nullptr || d.workspace_bytes < need) {
    return fail("onecat_moe_exl3_forward2: workspace too small");
  }
  const int S = d.num_tokens * d.top_k;
  const int H = d.hidden_size, I = d.intermediate_size;
  const size_t Sz = static_cast<size_t>(S), Z = static_cast<size_t>(d.ksplit);
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_forward2");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  // Same workspace layout as onecat_moe_exl3_forward (xg, xu, yg, yu, h, yd).
  char* ws = static_cast<char*>(d.workspace);
  size_t off = 0;
  half* xg = reinterpret_cast<half*>(ws + off); off += align256(Sz * H * sizeof(half));
  half* xu = reinterpret_cast<half*>(ws + off); off += align256(Sz * H * sizeof(half));
  float* yg = reinterpret_cast<float*>(ws + off); off += align256(Z * Sz * I * sizeof(float));
  float* yu = reinterpret_cast<float*>(ws + off); off += align256(Z * Sz * I * sizeof(float));
  half* hb = reinterpret_cast<half*>(ws + off); off += align256(Sz * I * sizeof(half));
  float* yd = reinterpret_cast<float*>(ws + off);
  if (S == 0) {
    ONECAT_CUDA_CHECK(cudaMemsetAsync(d.output, 0,
                                      static_cast<size_t>(d.num_tokens) * H * sizeof(float), cs));
    return ONECAT_OK;
  }
  if ((st = check_shape2(H, I, d.ksplit, S, true)) != ONECAT_OK) return st;
  if ((st = check_shape2(I, H, d.ksplit, S, false)) != ONECAT_OK) return st;

  exl3_moe_pre2_kernel<<<dim3(glue_blocks(H), S), kGlueWarps * 32, 0, cs>>>(
      static_cast<const half*>(d.hidden_states), d.expert_ids, expert_map,
      static_cast<const half*>(d.w1_suh), static_cast<const half*>(d.w3_suh), xg, xu, H,
      d.top_k);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_pre2")) != ONECAT_OK) return st;

  Gemv2Args g{};
  g.a = Proj2{static_cast<const uint32_t*>(d.w1_trellis), d.w13_offsets, d.w13_k2, xg, yg};
  g.b = Proj2{static_cast<const uint32_t*>(d.w3_trellis), d.w13_offsets, d.w13_k2, xu, yu};
  g.ids = d.expert_ids;
  g.map = expert_map;
  g.ny = S;
  g.k = H;
  g.n = I;
  g.ksplit = d.ksplit;
  g.uniform_k2 = d.uniform_k2;
  g.group = (flags & kFlagGroup) && S > 1 && S <= kMaxGroupSlots ? 1 : 0;
  g.split_stride = static_cast<int64_t>(S) * I;
  if ((st = launch_gemv2(g, true, cs)) != ONECAT_OK) return st;

  exl3_moe_mid2_kernel<<<dim3(glue_blocks(I), S), kGlueWarps * 32, 0, cs>>>(
      yg, yu, d.expert_ids, expert_map, static_cast<const half*>(d.w1_svh),
      static_cast<const half*>(d.w3_svh), static_cast<const half*>(d.w2_suh), hb, I,
      d.swiglu_limit, d.ksplit, g.split_stride);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_mid2")) != ONECAT_OK) return st;

  g.a = Proj2{static_cast<const uint32_t*>(d.w2_trellis), d.w2_offsets, d.w2_k2, hb, yd};
  g.b = g.a;
  g.k = I;
  g.n = H;
  g.split_stride = static_cast<int64_t>(S) * H;
  if ((st = launch_gemv2(g, false, cs)) != ONECAT_OK) return st;

  exl3_moe_post2_kernel<<<dim3(glue_blocks(H), d.num_tokens), kGlueWarps * 32, 0, cs>>>(
      yd, d.expert_ids, expert_map, d.expert_weights, static_cast<const half*>(d.w2_svh),
      d.output, H, d.top_k, d.ksplit, g.split_stride);
  return onecat::sm70::check_kernel_launch("exl3_moe_post2");
}

// W15 #3 / #4: onecat_moe_exl3_forward2 with mid2 fused into the w13 gemv2 launch
// (fuse & ONECAT_MOE_EXL3_FUSE_MID) and / or post2 into the w2 launch
// (fuse & ONECAT_MOE_EXL3_FUSE_POST); same output bits. counters: zeroed uint32,
// left zeroed; needs S * I / 128 (mid) + T * H / 128 (post) words, else
// ONECAT_ERR_UNSUPPORTED before any launch (the caller runs forward2).
extern "C" OnecatStatus onecat_moe_exl3_forward2_fused(OnecatSession sess,
                                                       const OnecatMoeExl3Desc* desc,
                                                       const int32_t* expert_map, int32_t flags,
                                                       int32_t fuse, uint32_t* counters,
                                                       int64_t counter_words,
                                                       OnecatStream stream) {
  if (desc == nullptr) return fail("onecat_moe_exl3_forward2_fused: null desc");
  const OnecatMoeExl3Desc& d = *desc;
  size_t need = 0;
  OnecatStatus st = onecat_moe_exl3_workspace_size(desc, &need);  // same checks + layout
  if (st != ONECAT_OK) return st;
  if (d.num_tokens == 0) return ONECAT_OK;
  if ((d.hidden_size & 127) || (d.intermediate_size & 127)) {
    return fail("onecat_moe_exl3_forward2_fused: hidden / intermediate must be multiples of 128");
  }
  if (d.output == nullptr || d.hidden_states == nullptr || d.expert_ids == nullptr ||
      d.expert_weights == nullptr || d.w1_trellis == nullptr || d.w3_trellis == nullptr ||
      d.w2_trellis == nullptr || d.w13_offsets == nullptr || d.w2_offsets == nullptr ||
      (d.uniform_k2 == 0 && (d.w13_k2 == nullptr || d.w2_k2 == nullptr)) ||
      d.w1_suh == nullptr || d.w1_svh == nullptr || d.w3_suh == nullptr ||
      d.w3_svh == nullptr || d.w2_suh == nullptr || d.w2_svh == nullptr) {
    return fail("onecat_moe_exl3_forward2_fused: null pointer");
  }
  if (d.workspace == nullptr || d.workspace_bytes < need) {
    return fail("onecat_moe_exl3_forward2_fused: workspace too small");
  }
  const int S = d.num_tokens * d.top_k;
  const int H = d.hidden_size, I = d.intermediate_size;
  const size_t Sz = static_cast<size_t>(S), Z = static_cast<size_t>(d.ksplit);
  const bool fmid = (fuse & 1) != 0, fpost = (fuse & 2) != 0;
  const int64_t mid_words = fmid ? static_cast<int64_t>(S) * (I >> 7) : 0;
  const int64_t post_words = fpost ? static_cast<int64_t>(d.num_tokens) * (H >> 7) : 0;
  if ((fuse & ~3) != 0 || counters == nullptr || mid_words + post_words > counter_words) {
    onecat::detail::set_last_error(
        "onecat_moe_exl3_forward2_fused: bad fuse bits or counters too small");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_moe_exl3_forward2_fused");
  }
  const cudaStream_t cs = onecat::detail::unwrap_stream(stream);
  // Same workspace layout as onecat_moe_exl3_forward (xg, xu, yg, yu, h, yd).
  char* ws = static_cast<char*>(d.workspace);
  size_t off = 0;
  half* xg = reinterpret_cast<half*>(ws + off); off += align256(Sz * H * sizeof(half));
  half* xu = reinterpret_cast<half*>(ws + off); off += align256(Sz * H * sizeof(half));
  float* yg = reinterpret_cast<float*>(ws + off); off += align256(Z * Sz * I * sizeof(float));
  float* yu = reinterpret_cast<float*>(ws + off); off += align256(Z * Sz * I * sizeof(float));
  half* hb = reinterpret_cast<half*>(ws + off); off += align256(Sz * I * sizeof(half));
  float* yd = reinterpret_cast<float*>(ws + off);
  if (S == 0) {
    ONECAT_CUDA_CHECK(cudaMemsetAsync(d.output, 0,
                                      static_cast<size_t>(d.num_tokens) * H * sizeof(float), cs));
    return ONECAT_OK;
  }
  if ((st = check_shape2(H, I, d.ksplit, S, true)) != ONECAT_OK) return st;
  if ((st = check_shape2(I, H, d.ksplit, S, false)) != ONECAT_OK) return st;

  exl3_moe_pre2_kernel<<<dim3(glue_blocks(H), S), kGlueWarps * 32, 0, cs>>>(
      static_cast<const half*>(d.hidden_states), d.expert_ids, expert_map,
      static_cast<const half*>(d.w1_suh), static_cast<const half*>(d.w3_suh), xg, xu, H,
      d.top_k);
  if ((st = onecat::sm70::check_kernel_launch("exl3_moe_pre2")) != ONECAT_OK) return st;

  Gemv2Args g{};
  g.a = Proj2{static_cast<const uint32_t*>(d.w1_trellis), d.w13_offsets, d.w13_k2, xg, yg};
  g.b = Proj2{static_cast<const uint32_t*>(d.w3_trellis), d.w13_offsets, d.w13_k2, xu, yu};
  g.ids = d.expert_ids;
  g.map = expert_map;
  g.ny = S;
  g.k = H;
  g.n = I;
  g.ksplit = d.ksplit;
  g.uniform_k2 = d.uniform_k2;
  g.group = (flags & kFlagGroup) && S > 1 && S <= kMaxGroupSlots ? 1 : 0;
  g.split_stride = static_cast<int64_t>(S) * I;
  FuseArgs fa{};
  fa.top_k = d.top_k;
  fa.svh_g = static_cast<const half*>(d.w1_svh);
  fa.svh_u = static_cast<const half*>(d.w3_svh);
  fa.suh_d = static_cast<const half*>(d.w2_suh);
  fa.hb = hb;
  fa.limit = d.swiglu_limit;
  fa.w = d.expert_weights;
  fa.svh_d = static_cast<const half*>(d.w2_svh);
  fa.out = d.output;
  if (fmid) {
    fa.ctr = reinterpret_cast<unsigned*>(counters);
    exl3_moe_gemv2_fused_kernel<kFuseMid>
        <<<dim3(g.n / 32, 2 * g.ny, g.ksplit), kWarps * 32, 0, cs>>>(g, fa);
    if ((st = onecat::sm70::check_kernel_launch("exl3_moe_gemv2_fused(mid)")) != ONECAT_OK)
      return st;
  } else {
    if ((st = launch_gemv2(g, true, cs)) != ONECAT_OK) return st;
    exl3_moe_mid2_kernel<<<dim3(glue_blocks(I), S), kGlueWarps * 32, 0, cs>>>(
        yg, yu, d.expert_ids, expert_map, static_cast<const half*>(d.w1_svh),
        static_cast<const half*>(d.w3_svh), static_cast<const half*>(d.w2_suh), hb, I,
        d.swiglu_limit, d.ksplit, g.split_stride);
    if ((st = onecat::sm70::check_kernel_launch("exl3_moe_mid2")) != ONECAT_OK) return st;
  }

  g.a = Proj2{static_cast<const uint32_t*>(d.w2_trellis), d.w2_offsets, d.w2_k2, hb, yd};
  g.b = g.a;
  g.k = I;
  g.n = H;
  g.split_stride = static_cast<int64_t>(S) * H;
  if (fpost) {
    fa.ctr = reinterpret_cast<unsigned*>(counters) + mid_words;
    exl3_moe_gemv2_fused_kernel<kFusePost>
        <<<dim3(g.n / 32, g.ny, g.ksplit), kWarps * 32, 0, cs>>>(g, fa);
    return onecat::sm70::check_kernel_launch("exl3_moe_gemv2_fused(post)");
  }
  if ((st = launch_gemv2(g, false, cs)) != ONECAT_OK) return st;
  exl3_moe_post2_kernel<<<dim3(glue_blocks(H), d.num_tokens), kGlueWarps * 32, 0, cs>>>(
      yd, d.expert_ids, expert_map, d.expert_weights, static_cast<const half*>(d.w2_svh),
      d.output, H, d.top_k, d.ksplit, g.split_stride);
  return onecat::sm70::check_kernel_launch("exl3_moe_post2");
}
