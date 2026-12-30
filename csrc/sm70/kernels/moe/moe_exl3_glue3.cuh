// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
//
// 1CatRT V2 — EXL3 decode3 path: everything around the gemv kernel. pre3 (slot
// compaction and x'), mid3, post3 and the host sequence of one forward, with the
// gemv launch passed in. moe_exl3_v3.cu includes it for the production path;
// tests/exl3_gemv3_variants.cuh for the benchmark-only gemv variants.
//
// PP = fp32 planes the gemv stores per split-K part: 1 (the part's 4 k-quarters
// are added in the gemv block, as decode2 does) or 4 (one plane per quarter, added
// here in the same order).
#pragma once

#include "../common/sm70_common.cuh"
#include "../common/exl3_decode2.cuh"
#include "moe_exl3_layout.h"
#include "moe_exl3_shared.cuh"

namespace {

using namespace onecat::sm70::exl3_moe;
namespace lay = onecat::sm70::exl3_layout;
using lay::ActiveSlot;
using lay::Ctl3;
using lay::GroupDesc;
using onecat::sm70::exl3::fwht128;

constexpr int kSms = 80;             // V100
constexpr int kWarps = 4;            // gemv blocks: 4 warps
constexpr int kRows = lay::kGroupRows;
constexpr int kGlueBlocksPerSm = 4;  // mid3
constexpr int kGlueGrid = kSms * 3;

struct Proj3 {
  const uint32_t* trellis;
  const int64_t* offs;
  const int32_t* k2;
  const half* x;  // [S, k], pair-permuted (perm_elem)
  float* y;       // [ksplit * PP, S, n]
};

struct Gemv3Args {
  Proj3 p[2];
  const Ctl3* ctl;
  const GroupDesc* groups;
  int32_t* counter;  // next work item past the first grid
  int64_t plane_stride;
  int32_t nproj, k, n, ksplit, uniform_k2;
};

// ---- decode2's pre2 / mid2 / post2 arithmetic, op for op, over the
// local slots only ----

// Block 0 of pre3: groups, local slots, per-token ranges of the local slots;
// resets the two gemv work counters.
struct CompactOut {
  Ctl3* ctl;
  int32_t* counters;
  GroupDesc* groups;
  ActiveSlot* active;
  int32_t* tok_off;  // [T + 1] first local slot (index into active) per token
};

__device__ __forceinline__ void compact3(const int32_t* ids, const int32_t* map, int S, int top_k,
                                         const CompactOut& o) {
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
    *o.ctl = Ctl3{ng, lay::active_before(e, S)};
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
                         half* __restrict__ xu, int k, int S, int top_k, const CompactOut out) {
  if (blockIdx.x == 0) {
    compact3(ids, map, S, top_k, out);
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
// in-order sum of its PP planes (1: summed in the gemv block; 4: one per k-quarter).
template <int PP>
__device__ __forceinline__ void sum_planes(const float* y, int64_t stride, int ksplit,
                                           float (&v)[4]) {
  v[0] = v[1] = v[2] = v[3] = 0.f;
  for (int z = 0; z < ksplit; ++z) {
    const float4 p = *reinterpret_cast<const float4*>(y + z * PP * stride);
    float a[4] = {p.x, p.y, p.z, p.w};
#pragma unroll
    for (int w = 1; w < PP; ++w) {
      const float4 b = *reinterpret_cast<const float4*>(y + (z * PP + w) * stride);
      a[0] += b.x; a[1] += b.y; a[2] += b.z; a[3] += b.w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] += a[i];
  }
}

template <int PP>
__global__ void __launch_bounds__(kGlueWarps * 32, kGlueBlocksPerSm)
    exl3_moe_mid3_kernel(const float* __restrict__ yg, const float* __restrict__ yu,
                         const Ctl3* __restrict__ ctl, const ActiveSlot* __restrict__ active,
                         const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                         const half* __restrict__ suh_d, half* __restrict__ h, int n, float limit,
                         int ksplit, int64_t plane_stride) {
  const int gb = ((n >> 7) + kGlueWarps - 1) / kGlueWarps;
  const int total = ctl->num_active * gb;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int it = blockIdx.x; it < total; it += gridDim.x) {
    const int o = ((it % gb) * kGlueWarps + warp) * 128 + lane * 4;
    if (o >= n) continue;
    const ActiveSlot as = active[it / gb];
    const int64_t e = static_cast<int64_t>(as.expert) * n + o;
    const int64_t r = static_cast<int64_t>(as.slot) * n + o;
    float g[4], u[4], sg[4], su[4], sd[4];
    sum_planes<PP>(yg + r, plane_stride, ksplit, g);
    sum_planes<PP>(yu + r, plane_stride, ksplit, u);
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

template <int PP>
__global__ void __launch_bounds__(kGlueWarps * 32)
    exl3_moe_post3_kernel(const float* __restrict__ yd, const ActiveSlot* __restrict__ active,
                          const int32_t* __restrict__ tok_off, const float* __restrict__ w,
                          const half* __restrict__ svh_d, float* __restrict__ out, int n,
                          int ksplit, int64_t plane_stride) {
  const int t = blockIdx.y;
  const int o = (blockIdx.x * kGlueWarps + (threadIdx.x >> 5)) * 128 + (threadIdx.x & 31) * 4;
  if (o >= n) return;
  const int end = tok_off[t + 1];
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  for (int a = tok_off[t]; a < end; ++a) {  // slot order, as decode2's top_k loop
    const ActiveSlot as = active[a];
    float v[4], sv[4];
    sum_planes<PP>(yd + static_cast<int64_t>(as.slot) * n + o, plane_stride, ksplit, v);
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

inline OnecatStatus fail3(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_INVALID_ARG;
}

inline OnecatStatus unsupported3(const char* msg) {
  onecat::detail::set_last_error(msg);
  return ONECAT_ERR_UNSUPPORTED;
}

// Same descriptor checks as the other forwards (dimensions multiples of 128,
// ksplit 1..8, mul1), then decode3's own limits.
inline OnecatStatus check_forward3(const OnecatMoeExl3Desc* desc) {
  size_t base = 0;
  const OnecatStatus st = onecat_moe_exl3_workspace_size(desc, &base);
  if (st != ONECAT_OK) return st;
  const OnecatMoeExl3Desc& d = *desc;
  if (!lay::quarters_ok(static_cast<size_t>(d.hidden_size), static_cast<size_t>(d.ksplit)) ||
      !lay::quarters_ok(static_cast<size_t>(d.intermediate_size), static_cast<size_t>(d.ksplit))) {
    return unsupported3("exl3 forward3: k / 16 must be a multiple of 4 * ksplit");
  }
  if (static_cast<int64_t>(d.num_tokens) * d.top_k > lay::kMaxSlots3) {
    return unsupported3("exl3 forward3: more than 256 slots");
  }
  return ONECAT_OK;
}

inline lay::Fwd3Layout layout3(const OnecatMoeExl3Desc& d, int pp) {
  return lay::fwd3_layout(static_cast<size_t>(d.num_tokens), static_cast<size_t>(d.top_k),
                          static_cast<size_t>(d.hidden_size),
                          static_cast<size_t>(d.intermediate_size),
                          static_cast<size_t>(d.ksplit) * pp);
}

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// One forward: pre3, gemv (w1 and w3), mid3, gemv (w2), post3. `launch(args, S,
// stream)` starts the gemv.
template <int PP, typename Launch>
OnecatStatus run_forward3(OnecatSession sess, const OnecatMoeExl3Desc* desc,
                          const int32_t* expert_map, OnecatStream stream, const Launch& launch) {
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
    return fail3("onecat_moe_exl3_forward3: null pointer");
  }
  if (!aligned16(d.w1_trellis) || !aligned16(d.w3_trellis) || !aligned16(d.w2_trellis)) {
    return fail3("onecat_moe_exl3_forward3: trellis buffers must be 16-byte aligned");
  }
  const lay::Fwd3Layout L = layout3(d, PP);
  if (d.workspace == nullptr || !aligned16(d.workspace) || d.workspace_bytes < L.total) {
    return fail3("onecat_moe_exl3_forward3: workspace too small or not 16-byte aligned");
  }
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
      d.top_k, co);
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
  if ((st = launch(g, S, cs)) != ONECAT_OK) return st;

  exl3_moe_mid3_kernel<PP><<<std::min(kGlueGrid, S * glue_blocks(I)), kGlueWarps * 32, 0, cs>>>(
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
  if ((st = launch(g, S, cs)) != ONECAT_OK) return st;

  exl3_moe_post3_kernel<PP><<<dim3(glue_blocks(H), d.num_tokens), kGlueWarps * 32, 0, cs>>>(
      yd, co.active, co.tok_off, d.expert_weights, static_cast<const half*>(d.w2_svh),
      d.output, H, d.ksplit, g.plane_stride);
  return onecat::sm70::check_kernel_launch("exl3_moe_post3");
}

}  // namespace
