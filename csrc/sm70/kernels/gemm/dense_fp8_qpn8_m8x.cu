// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — FP8-QPN8 M = 1..8 "exact" balanced GEMV (SM70), opt-in.
//
// Same per-element arithmetic as fp8_qpn8_proj_m8_sm70_kernel (dense_fp8_qpn8_sota.cu, the M <= 8 path of
// launch_fp8_qpn8_small_m), so the output is meant to be bit-identical to it:
//   - the same split-K slice count S per shape (m8x_split_like_small_m mirrors the launcher), the same slice
//     bounds (per = G16 / S, last slice takes the rest), the same HMMA884 sequence per 16-wide k group,
//   - per block_k: total = fma(blk, scale * 256, total) in FP32, blk reset (zero-HMUL2 inner loop),
//   - output = __float2half_rn(0.0f + p_0 + p_1 + ... + p_{S-1}), slices summed in index order.
// What changes is only WHERE and WHEN the work runs:
//   - work unit = (32-column tile, k-slice); units are dealt round-robin over a fixed grid (<= 2 CTAs per SM),
//     so every SM gets the same number of units within one (the old grids of 72 / 112 / 128 / 256 CTAs left
//     SMs with 1 vs 2 CTAs or a second partial wave);
//   - each warp streams its units' 16-byte code loads, activations and block scales through a register ring
//     kDepth deep (the old loop had one code load in flight and a dependent scale load every block_k);
//   - slice partials (only the m live rows) go to `workspace`; the last warp to finish a tile (counter per
//     tile, atomicAdd only elects it, the sum order is fixed) adds them in order and writes FP16. The counter
//     is reset by that warp, so the buffer must be zeroed once and is graph-replay safe. Different streams
//     that run this kernel concurrently need disjoint counter and workspace buffers.
// Optional SiLU-pair epilogue (`silu_inter > 0`): weights = [gate rows; up rows] (DeepSeek shared gate_up),
// output = silu(fp16(gate)) * fp16(up) with the SwiGLU clamp, exactly as silu_and_mul_fp16_kernel computes it
// from the rounded GEMV outputs (one launch and one FP16 round trip less, same rounding points).
//
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero getenv(). Ring slots are compile-time indexed (lmem 0).

#include "dense_tiled_hmma.cuh"

namespace {

using onecat::sm70::apply_swiglu_limit;
using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;
using onecat::sm70::MmaAcc8;
using onecat::sm70::silu_f32;
using onecat::sm70::dense_detail::MultiOutPod;
using onecat::sm70::dense_detail::MultiWeightPod;
using onecat::sm70::dense_detail::ResolvedWeightTile;
using onecat::sm70::dense_detail::resolve_out_tile;
using onecat::sm70::dense_detail::resolve_weight_tile;
using onecat::sm70::nvfp4_detail::pack_h2_u32;
namespace wload = onecat::sm70::wload;

constexpr int kM8xWarps = 8;
constexpr int kM8xThreads = kM8xWarps * 32;
constexpr int kM8xMaxCtas = 160;  // 2 per SM on the 80-SM V100

struct M8xArgs {
  const half* input;
  MultiWeightPod mw;
  MultiOutPod mo;
  int32_t n_total;
  int32_t k;
  int32_t m;
  int32_t split;       // S
  int32_t grouped2;    // input [2, m, k]: tiles of the upper half read the second block
  int32_t silu_inter;  // > 0: SiLU-pair epilogue, output [m, silu_inter]
  float silu_limit;
  float* ws;           // [num_units, m, 32] FP32 partials
  uint32_t* counters;  // [n_tiles] (SiLU pair: [n_tiles / 2]), zero between launches
  int32_t num_units;
};

// Per-unit addressing, identical to fp8_qpn8_proj_m8_sm70_kernel with TileCols = 32 (mapped_lane == lane).
struct M8xUnit {
  const uint4* code_ptr;   // at group g, lane offset applied
  const float* scale_row;  // block-scale row of this 32-row tile
  const half* a_ptr;       // at group g, row safe_row
  int32_t g;
  int32_t g_end;
  int32_t tile;
  int32_t slice;
  bool valid;
};

__device__ __forceinline__ M8xUnit m8x_unit(const M8xArgs& p, int32_t u, int lane) {
  M8xUnit r{};
  r.valid = false;
  if (u >= p.num_units) return r;
  const int32_t tile = u / p.split;
  const int32_t w = u - tile * p.split;
  const int32_t global_col0 = tile * 32;
  const ResolvedWeightTile wt = resolve_weight_tile(p.mw, global_col0);
  if (!wt.valid) return r;
  const int32_t k = p.k;
  const int32_t groups_k16 = k >> 4;
  const int32_t per_warp = groups_k16 / p.split;
  const int32_t g_begin = w * per_warp;
  const int32_t g_end = (w + 1 == p.split) ? groups_k16 : (g_begin + per_warp);
  const int32_t local_tile = wt.local_row0 >> 5;
  const int32_t bn = (p.mw.block_n > 0) ? p.mw.block_n : 128;
  const int32_t bk = (p.mw.block_k > 0) ? p.mw.block_k : 128;
  const int32_t num_kb = ceil_div(k, bk);
  const int32_t nb = (bn == 128) ? (wt.local_row0 >> 7) : (wt.local_row0 / bn);
  const int local_row = (lane & 3) + ((lane & 16) ? 4 : 0);
  const int safe_row = (local_row < p.m) ? local_row : 0;
  const half* a_base = p.input;
  if (p.grouped2 && global_col0 >= (p.n_total >> 1)) {
    a_base += static_cast<size_t>(p.m) * static_cast<size_t>(k);
  }
  r.code_ptr = reinterpret_cast<const uint4*>(wt.codes) +
               (static_cast<size_t>(local_tile) * groups_k16 + g_begin) * 32u + lane;
  r.scale_row = reinterpret_cast<const float*>(wt.scales) + static_cast<size_t>(nb) * num_kb;
  r.a_ptr = a_base + static_cast<size_t>(safe_row) * k + static_cast<size_t>(g_begin) * 16;
  r.g = g_begin;
  r.g_end = g_end;
  r.tile = tile;
  r.slice = w;
  r.valid = g_begin < g_end;
  return r;
}

struct M8xSlot {
  uint4 q;
  uint4 a01;
  uint4 a23;
  float sc;  // block scale of the slot's k group (raw; *256 at use, as the reference kernel)
};

// Walks one warp's units: u = cta + G * (warp + 8 * i), i = 0, 1, ...
struct M8xCursor {
  M8xUnit cur;
  int32_t i;
  int32_t base;    // cta + G * warp
  int32_t stride;  // G * 8
  __device__ __forceinline__ void start(const M8xArgs& p, int lane) {
    i = 0;
    // Every unit has >= 1 group: the host requires S <= K / 16.
    cur = m8x_unit(p, base, lane);
  }
  __device__ __forceinline__ void advance(const M8xArgs& p, int lane) {
    ++cur.g;
    cur.code_ptr += 32;
    cur.a_ptr += 16;
    if (cur.g >= cur.g_end) {
      ++i;
      cur = m8x_unit(p, base + i * stride, lane);
    }
  }
};

__device__ __forceinline__ void m8x_load(M8xSlot& s, const M8xUnit& c, int32_t gpk_shift,
                                         int32_t gpk) {
  s.q = __ldg(c.code_ptr);
  s.a01 = __ldg(reinterpret_cast<const uint4*>(c.a_ptr));
  s.a23 = __ldg(reinterpret_cast<const uint4*>(c.a_ptr + 8));
  const int32_t kb = (gpk_shift >= 0) ? (c.g >> gpk_shift) : (c.g / gpk);
  s.sc = __ldg(c.scale_row + kb);
}

__device__ __forceinline__ void m8x_mma(MmaAcc8& blk, const M8xSlot& s) {
  half2 w0, w1, w2, w3;
  wload::dequant_fp8_qpn8_x8(make_uint2(s.q.x, s.q.y), w0, w1, w2, w3);
  blk.mma(s.a01.x, s.a01.y, pack_h2_u32(w0), pack_h2_u32(w1));
  blk.mma(s.a01.z, s.a01.w, pack_h2_u32(w2), pack_h2_u32(w3));
  wload::dequant_fp8_qpn8_x8(make_uint2(s.q.z, s.q.w), w0, w1, w2, w3);
  blk.mma(s.a23.x, s.a23.y, pack_h2_u32(w0), pack_h2_u32(w1));
  blk.mma(s.a23.z, s.a23.w, pack_h2_u32(w2), pack_h2_u32(w3));
}

__device__ __forceinline__ void m8x_fma_scale(MmaAcc8& dst, const MmaAcc8& src, float sc) {
  dst.v0 = fmaf(src.v0, sc, dst.v0);
  dst.v1 = fmaf(src.v1, sc, dst.v1);
  dst.v2 = fmaf(src.v2, sc, dst.v2);
  dst.v3 = fmaf(src.v3, sc, dst.v3);
  dst.v4 = fmaf(src.v4, sc, dst.v4);
  dst.v5 = fmaf(src.v5, sc, dst.v5);
  dst.v6 = fmaf(src.v6, sc, dst.v6);
  dst.v7 = fmaf(src.v7, sc, dst.v7);
}

// Sum of the S slice partials of tile `tile` at element e (row * 32 + col), in slice order from 0.0f.
__device__ __forceinline__ float m8x_tile_sum(const M8xArgs& p, int32_t tile, int e) {
  const size_t row_elems = static_cast<size_t>(p.m) * 32u;
  const float* src = p.ws + static_cast<size_t>(tile) * p.split * row_elems + e;
  float sum = 0.0f;
  for (int32_t w = 0; w < p.split; ++w) {
    sum += __ldcg(src + static_cast<size_t>(w) * row_elems);
  }
  return sum;
}

// Unit finished: publish its partial, and if it was the last slice of its tile (or tile pair), reduce.
__device__ __forceinline__ void m8x_finish(const M8xArgs& p, const M8xUnit& c, const MmaAcc8& total,
                                           float* s_part, int lane) {
  total.store_smem_tile<32>(s_part, 0, lane);
  __syncwarp();
  const int32_t row_elems = p.m * 32;
  float* dst_part = p.ws + (static_cast<size_t>(c.tile) * p.split + c.slice) * row_elems;
  for (int e = lane; e < row_elems; e += 32) {
    dst_part[e] = s_part[e];
  }
  __threadfence();
  __syncwarp();
  const int32_t n_tiles = p.n_total >> 5;
  const bool pair = p.silu_inter > 0;
  const int32_t half_tiles = n_tiles >> 1;
  const int32_t ctr = pair ? (c.tile % half_tiles) : c.tile;
  const uint32_t arrivals = static_cast<uint32_t>(pair ? 2 * p.split : p.split);
  uint32_t old = 0;
  if (lane == 0) {
    old = atomicAdd(p.counters + ctr, 1u);
  }
  old = __shfl_sync(0xffffffffu, old, 0);
  if (old + 1u == arrivals) {
    __threadfence();
    if (pair) {
      half* out = p.mo.outs[0];
      for (int e = lane; e < row_elems; e += 32) {
        const int row = e >> 5;
        const int col = ctr * 32 + (e & 31);
        // GEMV outputs rounded to FP16 first, as the unfused path stores them.
        float gate = __half2float(__float2half_rn(m8x_tile_sum(p, ctr, e)));
        float up = __half2float(__float2half_rn(m8x_tile_sum(p, ctr + half_tiles, e)));
        apply_swiglu_limit(gate, up, p.silu_limit);
        out[static_cast<size_t>(row) * p.silu_inter + col] = __float2half_rn(silu_f32(gate) * up);
      }
    } else {
      half* dst = nullptr;
      int32_t dst_stride = 0;
      int32_t dst_col0 = 0;
      resolve_out_tile(p.mo, c.tile * 32, dst, dst_stride, dst_col0);
      if (dst != nullptr) {
        for (int e = lane; e < row_elems; e += 32) {
          const int row = e >> 5;
          dst[static_cast<size_t>(row) * dst_stride + dst_col0 + (e & 31)] =
              __float2half_rn(m8x_tile_sum(p, c.tile, e));
        }
      }
    }
    if (lane == 0) {
      atomicExch(p.counters + ctr, 0u);
    }
  }
  __syncwarp();
}

template <int kDepth>
__global__ __launch_bounds__(kM8xThreads, 2) void fp8_qpn8_m8x_sm70_kernel(M8xArgs p) {
  __shared__ float s_part[kM8xWarps][8 * 32];
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int32_t G = static_cast<int32_t>(gridDim.x);
  const int32_t bk = (p.mw.block_k > 0) ? p.mw.block_k : 128;
  const int32_t gpk = bk >> 4;
  const int32_t gpk_shift = ((gpk & (gpk - 1)) == 0) ? (31 - __clz(gpk)) : -1;

  M8xCursor f;  // fetch side, kDepth groups ahead
  f.base = static_cast<int32_t>(blockIdx.x) + G * warp;
  f.stride = G * kM8xWarps;
  f.start(p, lane);
  M8xCursor c = f;  // compute side

  M8xSlot ring[kDepth];
#pragma unroll
  for (int s = 0; s < kDepth; ++s) {
    if (f.cur.valid) {
      m8x_load(ring[s], f.cur, gpk_shift, gpk);
      f.advance(p, lane);
    }
  }

  MmaAcc8 total;
  total.zero();
  MmaAcc8 blk;
  blk.zero();
  bool live = c.cur.valid;
  while (live) {
#pragma unroll
    for (int s = 0; s < kDepth; ++s) {
      if (live) {
        m8x_mma(blk, ring[s]);
        const int32_t g = c.cur.g;
        const bool unit_end = (g + 1 == c.cur.g_end);
        const bool kb_end = (gpk_shift >= 0) ? (((g + 1) & (gpk - 1)) == 0) : (((g + 1) % gpk) == 0);
        if (kb_end || unit_end) {
          m8x_fma_scale(total, blk, ring[s].sc * 256.0f);
          blk.zero();
        }
        if (unit_end) {
          m8x_finish(p, c.cur, total, s_part[warp], lane);
          total.zero();
        }
        if (f.cur.valid) {
          m8x_load(ring[s], f.cur, gpk_shift, gpk);
          f.advance(p, lane);
        }
        c.advance(p, lane);
        live = c.cur.valid;
      }
    }
  }
}

// S chosen by launch_fp8_qpn8_small_m (M <= 8, no SiLU fusion, no BA, no DirectPush) and by the M <= 8 branch of
// onecat_gemm_fp8_grouped2_sm70. 0 = that path is not a fp8_qpn8_proj_m8 launch.
int32_t m8x_split_like_small_m(int32_t n_out, int32_t k, bool grouped2) {
  const int32_t n_tiles = n_out >> 5;
  const int32_t g = k >> 4;
  if (grouped2) {
    if ((g % 16) == 0 && n_tiles < 120 && g >= 32) return 16;
    if ((g % 16) == 0 && g >= 128) return 16;
    return 8;
  }
  if (k == 5120) {
    if (n_tiles < 80 || n_out == 3072 || n_out == 3584) return 16;
    if (n_tiles > 160) return 8;
    return 16;
  }
  if (k == 4352 && (g % 16) == 0) return 16;
  if (k == 1536 && (g % 12) == 0) return 12;
  if ((g % 16) == 0 && n_tiles < 120 && g >= 32) return 16;
  if ((g % 16) == 0 && n_tiles <= 160 && g >= 128) return 16;
  if ((g % 12) == 0) return 12;
  if ((g % 8) == 0) return 8;
  if ((g % 4) == 0) return 4;
  return 0;
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp8_qpn8_m8x_sm70(OnecatSession sess,
                                                      const OnecatGemmFp8M8xDesc* d,
                                                      OnecatStream stream) {
  if (sess == nullptr || d == nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp8_qpn8_m8x_sm70: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (d->m <= 0 || d->m > 8 || d->k <= 0 || (d->k % 16) != 0 || d->num_weights < 1 ||
      d->num_weights > 4 || d->num_outs < 1 || d->num_outs > 4 || d->input == nullptr ||
      d->w_codes == nullptr || d->w_scales == nullptr || d->w_n_list == nullptr ||
      d->outputs == nullptr || d->counters == nullptr ||
      (reinterpret_cast<uintptr_t>(d->input) & 15u) != 0u) {
    onecat::detail::set_last_error("onecat_gemm_fp8_qpn8_m8x_sm70: bad arguments");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int32_t bn = (d->block_n > 0) ? d->block_n : 128;
  const int32_t bk = (d->block_k > 0) ? d->block_k : 128;
  if ((bn % 32) != 0 || (bk % 16) != 0) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  MultiWeightPod mw{};
  int32_t total_n = 0;
  for (int i = 0; i < d->num_weights; ++i) {
    const int32_t wn = d->w_n_list[i];
    if (wn <= 0 || (wn % 32) != 0 || (wn % bn) != 0 || d->w_codes[i] == nullptr ||
        d->w_scales[i] == nullptr) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    mw.codes[i] = d->w_codes[i];
    mw.scales[i] = d->w_scales[i];
    mw.global_scales[i] = 1.0f;
    mw.w_n[i] = wn;
    total_n += wn;
    mw.w_end[i] = total_n;
  }
  mw.num_weights = d->num_weights;
  mw.total_n = total_n;
  mw.block_n = bn;
  mw.block_k = bk;
  const bool grouped2 = d->grouped2 != 0;
  const bool pair = d->silu_inter > 0;
  if ((grouped2 && (d->num_weights != 1 || ((total_n >> 1) % 32) != 0)) ||
      (pair && (d->num_weights != 1 || d->num_outs != 1 || grouped2 || total_n != 2 * d->silu_inter ||
                (d->silu_inter % 32) != 0))) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  MultiOutPod mo{};
  int32_t out_total = 0;
  for (int i = 0; i < d->num_outs; ++i) {
    const int32_t on = (d->out_n_list != nullptr) ? d->out_n_list[i] : total_n;
    if (d->outputs[i] == nullptr || on <= 0 || (on % 32) != 0) {
      return ONECAT_ERR_UNSUPPORTED;
    }
    mo.outs[i] = static_cast<half*>(d->outputs[i]);
    mo.out_n[i] = on;
    out_total += on;
    mo.out_end[i] = out_total;
  }
  mo.num_outs = d->num_outs;
  if (!pair && out_total != total_n) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t split = m8x_split_like_small_m(total_n, d->k, grouped2);
  const int32_t groups_k16 = d->k >> 4;
  if (split <= 0 || split > groups_k16) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int32_t n_tiles = total_n >> 5;
  const int32_t num_units = n_tiles * split;
  const size_t ws_need = static_cast<size_t>(num_units) * static_cast<size_t>(d->m) * 32u * 4u;
  const int32_t ctr_need = pair ? (n_tiles >> 1) : n_tiles;
  if (d->workspace == nullptr || d->workspace_bytes < ws_need || d->counters_len < ctr_need) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::sm70::resolve_device(sess, stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_gemm_fp8_qpn8_m8x_sm70");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  M8xArgs p{};
  p.input = static_cast<const half*>(d->input);
  p.mw = mw;
  p.mo = mo;
  p.n_total = total_n;
  p.k = d->k;
  p.m = d->m;
  p.split = split;
  p.grouped2 = grouped2 ? 1 : 0;
  p.silu_inter = pair ? d->silu_inter : 0;
  p.silu_limit = d->silu_limit;
  p.ws = static_cast<float*>(d->workspace);
  p.counters = d->counters;
  p.num_units = num_units;

  int32_t ctas = (d->ctas > 0) ? d->ctas : kM8xMaxCtas;
  ctas = (ctas < num_units) ? ctas : num_units;
  const dim3 grid(static_cast<unsigned>(ctas), 1u);
  if (d->depth == 2) {
    fp8_qpn8_m8x_sm70_kernel<2><<<grid, kM8xThreads, 0, cu_stream>>>(p);
  } else if (d->depth == 6) {
    fp8_qpn8_m8x_sm70_kernel<6><<<grid, kM8xThreads, 0, cu_stream>>>(p);
  } else {
    fp8_qpn8_m8x_sm70_kernel<4><<<grid, kM8xThreads, 0, cu_stream>>>(p);
  }
  return check_kernel_launch("fp8_qpn8_m8x_sm70_kernel");
}
