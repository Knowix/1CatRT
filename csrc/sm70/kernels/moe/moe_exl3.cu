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
// decode path is CUDA-graph capturable. STRICT HYGIENE: zero Torch / ATen /
// c10 / Python, zero getenv, lmem == 0B on every kernel.

#include "../common/sm70_common.cuh"
#include "../common/exl3_trellis.cuh"

namespace {

using onecat::sm70::exl3::decode_column;
using onecat::sm70::exl3::fwht128;
using onecat::sm70::exl3::Geo;
using onecat::sm70::exl3::kCbMul1;
using onecat::sm70::exl3::LaneWin;
using onecat::sm70::exl3::LaneWords;
using onecat::sm70::exl3::mma884;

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

// Widths are multiples of 128, so `o >= width` is warp-uniform and a warp
// past the end exits whole (no shuffle with missing lanes).
__device__ __forceinline__ int glue_offset() {
  return (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 +
         (threadIdx.x & 31) * 4;
}

int glue_blocks(int width) { return (width / 128 + kGlueWarps - 1) / kGlueWarps; }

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

size_t align256(size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); }

struct FwdLayout {
  size_t xg, xu, yg, yu, h, yd, total;
};

FwdLayout forward_layout(const OnecatMoeExl3Desc& d) {
  const size_t S = static_cast<size_t>(d.num_tokens) * d.top_k;
  const size_t H = d.hidden_size, I = d.intermediate_size, Z = d.ksplit;
  FwdLayout L{};
  size_t off = 0;
  L.xg = off; off += align256(S * H * sizeof(half));
  L.xu = off; off += align256(S * H * sizeof(half));
  L.yg = off; off += align256(Z * S * I * sizeof(float));
  L.yu = off; off += align256(Z * S * I * sizeof(float));
  L.h = off;  off += align256(S * I * sizeof(half));
  L.yd = off; off += align256(Z * S * H * sizeof(float));
  L.total = off;
  return L;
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
  if (d.output == nullptr || d.hidden_states == nullptr || d.expert_ids == nullptr ||
      d.expert_weights == nullptr || d.w1_trellis == nullptr ||
      d.w3_trellis == nullptr || d.w2_trellis == nullptr ||
      d.w13_offsets == nullptr || d.w2_offsets == nullptr ||
      (d.uniform_k2 == 0 && (d.w13_k2 == nullptr || d.w2_k2 == nullptr)) ||
      d.w1_suh == nullptr || d.w1_svh == nullptr || d.w3_suh == nullptr ||
      d.w3_svh == nullptr || d.w2_suh == nullptr || d.w2_svh == nullptr) {
    return fail("onecat_moe_exl3_forward: null pointer");
  }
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
