// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — L2 Attention: One-Head-Group SM70 HMMA884 Flash-MLA DCP
// Attention (16 heads of one DCP head group against one key shard).
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
//
// The 16-head cut of `mla_dcp_int8_fused64_hmma_kernel<false, false>`: the same
// key compaction, KV tile loads, swizzles, MMA lane roles, online-softmax update
// and epilogue rounding, restricted to the 16 heads of one group. Every per-head
// value goes through the same instruction sequence as in the 64-head kernel (the
// conditional rescale multiplies unchanged heads by exactly 1.0f there), so the
// output equals the 64-head kernel's slot for that group byte for byte. Used by
// the prefill "local KV" path, which needs one group per shard, not four.

#include "mla_dcp_int8_common.cuh"

namespace {

using namespace onecat::mla_detail;

constexpr int kDynSmem16 = static_cast<int>(
    sizeof(half) * ((16 + 16) * 512) + sizeof(float) * (16 * 20) +
    sizeof(half) * (16 * 24));

std::atomic<uint32_t> g_smem_mask_g16[kMlaKvFormats]{};  // per OnecatMlaKvFormat

// 128 threads (4 warps), one CTA per token. QK: warp -> (wm = warp >> 1: 8 heads,
// wk = warp & 1: d half), as in the 64-head kernel. PV: each warp covers two
// 64-column d slices x two 8-head octets.
//
// A packed format (kFmt != INT8) loads each key tile straight into shared memory. INT8 keeps its prefetch of
// the next tile, which holds 32 registers through the MMAs; with a packed decode on top it would pass 128.
template <int32_t kFmt>
__global__ __launch_bounds__(128, 2) void mla_dcp_int8_group16_hmma_kernel(
    const __half* __restrict__ q_fp16, const __half* __restrict__ win_ring_fp16,
    const __half* __restrict__ kv_normed_fp16,
    const int8_t* __restrict__ comp_cache_i8,
    const float* __restrict__ comp_scales_fp32,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_seq,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ topk_indices, __half* __restrict__ out_fp16,
    float* __restrict__ lse_fp32, int32_t num_tokens, int32_t token_offset,
    int32_t max_blocks_per_seq, int32_t block_size, int32_t ratio,
    int32_t window_size, int32_t win_ring_len, int32_t topk, int32_t dcp_size,
    int32_t dcp_mask, int32_t dcp_shift, int32_t dcp_rank,
    int32_t virtual_dummy_block, int32_t phys_dummy_block, float softmax_scale) {
  constexpr int H = 16, D = 512, KC = 16, NT = 128;
  constexpr int QKLD = 20, PLD = 24;
  extern __shared__ unsigned char dsm[];
  __half* qs = reinterpret_cast<__half*>(dsm);                           // 16,384 B
  __half* ks = reinterpret_cast<__half*>(dsm + sizeof(__half) * H * D);  // 16,384 B
  float* s_qk = reinterpret_cast<float*>(
      dsm + sizeof(__half) * (H + KC) * D);                              //  1,280 B
  __half* ps = reinterpret_cast<__half*>(
      dsm + sizeof(__half) * (H + KC) * D + sizeof(float) * H * QKLD);   //    768 B
  __shared__ int32_t s_win_pos[128], s_comp_rows[512];
  __shared__ int32_t s_local_win_n, s_local_comp_n;
  __shared__ int32_t s_q_start, s_first_pos;
  __shared__ const __half* s_slot_ring;
  __shared__ float run_m[H], run_l[H], alpha_sh[H];
  __shared__ unsigned any_rescale;

  const int32_t tok = static_cast<int32_t>(blockIdx.x);
  if (tok >= num_tokens || dcp_size != 4) return;
  const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;

  if (warp == 0) {
    const int32_t global_tok = token_offset + tok;
    const int32_t seq = __ldg(token_to_seq + tok);
    const int32_t pos = __ldg(positions + global_tok);
    const int32_t slot = (seq >= 0) ? __ldg(state_slots + seq) : -1;
    mla_dcp_compact_keys(lane, seq, pos, slot, tok, window_size, ratio,
                         block_size, max_blocks_per_seq, topk, dcp_mask,
                         dcp_shift, dcp_rank, virtual_dummy_block,
                         phys_dummy_block, comp_cache_i8, comp_scales_fp32,
                         block_table, topk_indices, s_win_pos, s_comp_rows,
                         s_local_win_n, s_local_comp_n);
    if (lane == 0) {
      const int32_t q_start = (seq >= 0) ? __ldg(query_start_loc + seq) : 0;
      s_q_start = q_start;
      s_first_pos = (seq >= 0 && kv_normed_fp16 != nullptr)
                        ? __ldg(positions + q_start)
                        : INT_MAX;
      s_slot_ring = (slot >= 0)
                        ? (win_ring_fp16 +
                           static_cast<int64_t>(slot) * win_ring_len * D)
                        : nullptr;
    }
  }
  // Q [num_tokens, 16, 512] of this group, XOR-swizzled like the 64-head kernel.
  for (int i = tid; i < H * (D / 8); i += NT) {
    const int h = i >> 6, c = (i & 63) << 3;
    *reinterpret_cast<uint4*>(qs + h * D + (c ^ ((h & 7) << 3))) =
        __ldg(reinterpret_cast<const uint4*>(
            q_fp16 + (static_cast<size_t>(tok) * H + h) * D + c));
  }
  if (tid < H) {
    run_m[tid] = -1e30f;
    run_l[tid] = 0.0f;
  }
  __syncthreads();

  const int32_t kb_end = s_local_win_n + s_local_comp_n;
  __half* const o_tok = out_fp16 + static_cast<size_t>(tok) * H * D;
  if (kb_end <= 0) {
    if (tid < H) lse_fp32[static_cast<size_t>(tok) * H + tid] = -1e30f;
    for (int i = tid; i < H * (D / 8); i += NT)
      reinterpret_cast<uint4*>(o_tok)[i] = make_uint4(0u, 0u, 0u, 0u);
    return;
  }

  const int quad = (lane >> 2) & 3;
  const int in_quad = (lane & 3) | ((lane & 16) >> 2);
  const int r_even = ((lane & 16) >> 2) + (lane & 1), r_odd = r_even + 2;

  float o[2][2][2][8];  // [d slice][head octet][d half][mma accum]
#pragma unroll
  for (int ds = 0; ds < 2; ++ds)
#pragma unroll
    for (int hm = 0; hm < 2; ++hm)
#pragma unroll
      for (int dn = 0; dn < 2; ++dn)
#pragma unroll
        for (int i = 0; i < 8; ++i) o[ds][hm][dn][i] = 0.0f;

  constexpr bool kPrefetch = kFmt == ONECAT_MLA_KV_INT8_G64;
  constexpr int kLoads = kPrefetch ? 8 : 4;  // uint4 loads in flight per thread
  auto load_kv_tile = [&](int32_t kb_cur, int32_t cnt_cur, int first, uint4 (&dst)[kLoads]) {
    const int32_t lwin = s_local_win_n;
    const int32_t fpos = s_first_pos;
    const int32_t qst = s_q_start;
    const __half* const sring = s_slot_ring;
#pragma unroll
    for (int u = 0; u < kLoads; ++u) {
      const int i = tid + (first + u) * NT, j = i >> 6, c = (i & 63) << 3;
      if (j < cnt_cur) {
        const int32_t ki = kb_cur + j;
        if (ki < lwin) {
          const int32_t wp = s_win_pos[ki];
          const __half* src =
              (kv_normed_fp16 != nullptr && wp >= fpos)
                  ? (kv_normed_fp16 +
                     static_cast<int64_t>(qst + (wp - fpos)) * D + c)
                  : (sring + static_cast<int64_t>(wp % win_ring_len) * D + c);
          dst[u] = __ldg(reinterpret_cast<const uint4*>(src));
        } else {
          const int32_t row = s_comp_rows[ki - lwin];
          dst[u] = mla_load_latent8<kFmt>(comp_cache_i8, comp_scales_fp32, row, c);
        }
      } else {
        dst[u] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  auto store_kv_tile = [&](int first, const uint4 (&src)[kLoads]) {
#pragma unroll
    for (int u = 0; u < kLoads; ++u) {
      const int i = tid + (first + u) * NT, j = i >> 6, c = (i & 63) << 3;
      *reinterpret_cast<uint4*>(ks + j * D + (c ^ ((j & 7) << 3))) = src[u];
    }
  };

  uint4 kv[kLoads];
  if constexpr (kPrefetch) load_kv_tile(0, min(KC, kb_end), 0, kv);

  for (int32_t kb = 0; kb < kb_end; kb += KC) {
    const int32_t count = min(KC, kb_end - kb);
    if constexpr (kPrefetch) {
      store_kv_tile(0, kv);
    } else {
      for (int first = 0; first < 8; first += kLoads) {
        load_kv_tile(kb, count, first, kv);
        store_kv_tile(first, kv);
      }
    }
    if (tid == 0) any_rescale = 0u;
    __syncthreads();
    if constexpr (kPrefetch) {
      if (kb + KC < kb_end) load_kv_tile(kb + KC, min(KC, kb_end - (kb + KC)), 0, kv);
    }

    // Q[16,512] @ K[16,512]^T
    {
      const int wm = warp >> 1, wk = warp & 1;
      const int q_h = wm * 8 + in_quad, q_swz = (q_h & 7) << 3;
      const int k_r = (quad & 1) * 8 + in_quad, k_swz = (k_r & 7) << 3;
      const int d_base = wk * 256 + (quad >> 1) * 128;
      const int c_col16 = (quad & 1) * 8 + (lane & 2);
      float s[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const __half* q_row = qs + q_h * D;
      const __half* k_row = ks + k_r * D;
#pragma unroll 2
      for (int d = 0; d < 128; d += 8) {
        const int c0 = d_base + d;
        const uint4 q01 = *reinterpret_cast<const uint4*>(q_row + (c0 ^ q_swz));
        const uint4 k01 = *reinterpret_cast<const uint4*>(k_row + (c0 ^ k_swz));
        mla_mma_m8n8k4_rc(s, q01.x, q01.y, k01.x, k01.y);
        mla_mma_m8n8k4_rc(s, q01.z, q01.w, k01.z, k01.w);
      }
#pragma unroll
      for (int i = 0; i < 8; ++i)
        s[i] += __shfl_xor_sync(0xFFFFFFFFu, s[i], 8);
      const int he = wm * 8 + r_even, ho = wm * 8 + r_odd;
      if (wk == 1 && quad < 2) {
        s_qk[he * QKLD + c_col16 + 0] = s[0];
        s_qk[he * QKLD + c_col16 + 1] = s[1];
        s_qk[he * QKLD + c_col16 + 4] = s[4];
        s_qk[he * QKLD + c_col16 + 5] = s[5];
        s_qk[ho * QKLD + c_col16 + 0] = s[2];
        s_qk[ho * QKLD + c_col16 + 1] = s[3];
        s_qk[ho * QKLD + c_col16 + 4] = s[6];
        s_qk[ho * QKLD + c_col16 + 5] = s[7];
      }
      __syncthreads();

      if (wk == 0) {
        auto finish_row = [&](int h, float v0, float v1, float v2, float v3) {
          const float sv0 =
              (c_col16 + 0 < count)
                  ? ((v0 + s_qk[h * QKLD + c_col16 + 0]) * softmax_scale)
                  : -INFINITY;
          const float sv1 =
              (c_col16 + 1 < count)
                  ? ((v1 + s_qk[h * QKLD + c_col16 + 1]) * softmax_scale)
                  : -INFINITY;
          const float sv2 =
              (c_col16 + 4 < count)
                  ? ((v2 + s_qk[h * QKLD + c_col16 + 4]) * softmax_scale)
                  : -INFINITY;
          const float sv3 =
              (c_col16 + 5 < count)
                  ? ((v3 + s_qk[h * QKLD + c_col16 + 5]) * softmax_scale)
                  : -INFINITY;
          float mx = fmaxf(fmaxf(sv0, sv1), fmaxf(sv2, sv3));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
          mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 4));
          const float m_old = run_m[h], l_old = run_l[h];
          const float m_new = (l_old > 0.0f) ? fmaxf(m_old, mx) : mx;
          const float e0 = (c_col16 + 0 < count) ? __expf(sv0 - m_new) : 0.0f;
          const float e1 = (c_col16 + 1 < count) ? __expf(sv1 - m_new) : 0.0f;
          const float e2 = (c_col16 + 4 < count) ? __expf(sv2 - m_new) : 0.0f;
          const float e3 = (c_col16 + 5 < count) ? __expf(sv3 - m_new) : 0.0f;
          float ls = (e0 + e1) + (e2 + e3);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 2);
          ls += __shfl_xor_sync(0xFFFFFFFFu, ls, 4);
          if (quad < 2) {
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 0) =
                __floats2half2_rn(e0, e1);
            *reinterpret_cast<half2*>(ps + h * PLD + c_col16 + 4) =
                __floats2half2_rn(e2, e3);
          }
          if (quad == 0 && (lane & 2) == 0) {
            const bool chg = (l_old > 0.0f) && (m_new > m_old);
            const float a = chg ? __expf(m_old - m_new) : 1.0f;
            if (chg) any_rescale = 1u;
            alpha_sh[h] = a;
            run_l[h] = l_old * a + ls;
            run_m[h] = m_new;
          }
        };
        finish_row(he, s[0], s[1], s[4], s[5]);
        finish_row(ho, s[2], s[3], s[6], s[7]);
      }
      __syncthreads();
    }

    // Conditional rescale + P[16,16] @ V[16,512]
    {
      const int v_k_sub = lane & 3, v_col_sub = quad * 8 + ((lane & 16) >> 2);
      if (any_rescale) {
#pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
          const float ae = alpha_sh[hm * 8 + r_even];
          const float ao = alpha_sh[hm * 8 + r_odd];
#pragma unroll
          for (int ds = 0; ds < 2; ++ds)
#pragma unroll
            for (int dn = 0; dn < 2; ++dn) {
              o[ds][hm][dn][0] *= ae;
              o[ds][hm][dn][1] *= ae;
              o[ds][hm][dn][4] *= ae;
              o[ds][hm][dn][5] *= ae;
              o[ds][hm][dn][2] *= ao;
              o[ds][hm][dn][3] *= ao;
              o[ds][hm][dn][6] *= ao;
              o[ds][hm][dn][7] *= ao;
            }
        }
      }
      const int k_lim = (count + 3) & ~3;
      for (int ks_sub = 0; ks_sub < k_lim; ks_sub += 4) {
        const int vr = ks_sub + v_k_sub, v_swz = (vr & 7) << 3;
        uint2 pa[2];
#pragma unroll
        for (int hm = 0; hm < 2; ++hm)
          pa[hm] = *reinterpret_cast<const uint2*>(
              ps + (hm * 8 + in_quad) * PLD + ks_sub);
#pragma unroll
        for (int ds = 0; ds < 2; ++ds) {
          const int d_warp = (ds * 4 + warp) * 64;
          const uint2 vv0 = *reinterpret_cast<const uint2*>(
              ks + vr * D + ((d_warp + v_col_sub) ^ v_swz));
          const uint2 vv1 = *reinterpret_cast<const uint2*>(
              ks + vr * D + ((d_warp + 32 + v_col_sub) ^ v_swz));
#pragma unroll
          for (int hm = 0; hm < 2; ++hm) {
            mla_mma_m8n8k4_rr(o[ds][hm][0], pa[hm].x, pa[hm].y, vv0.x, vv0.y);
            mla_mma_m8n8k4_rr(o[ds][hm][1], pa[hm].x, pa[hm].y, vv1.x, vv1.y);
          }
        }
      }
      __syncthreads();
    }
  }

  // Epilogue: same rounding as the 64-head kernel's local (non-P2P) epilogue.
  if (tid < H) {
    const float lv = run_l[tid];
    lse_fp32[static_cast<size_t>(tok) * H + tid] =
        (lv > 0.0f) ? (run_m[tid] + logf(lv)) : -1e30f;
  }
  const int c_col32 = quad * 8 + (lane & 2);
#pragma unroll
  for (int hm = 0; hm < 2; ++hm) {
    const int h0 = hm * 8 + r_even, h2 = hm * 8 + r_odd;
    const float inv0 = (run_l[h0] > 0.0f) ? (1.0f / run_l[h0]) : 0.0f;
    const float inv2 = (run_l[h2] > 0.0f) ? (1.0f / run_l[h2]) : 0.0f;
#pragma unroll
    for (int ds = 0; ds < 2; ++ds) {
      const int d_warp = (ds * 4 + warp) * 64;
      __half* dst0 = o_tok + h0 * D + d_warp + c_col32;
      __half* dst2 = o_tok + h2 * D + d_warp + c_col32;
#pragma unroll
      for (int dn = 0; dn < 2; ++dn) {
        const int doff = dn * 32;
        *reinterpret_cast<half2*>(dst0 + doff + 0) = __floats2half2_rn(
            o[ds][hm][dn][0] * inv0, o[ds][hm][dn][1] * inv0);
        *reinterpret_cast<half2*>(dst0 + doff + 4) = __floats2half2_rn(
            o[ds][hm][dn][4] * inv0, o[ds][hm][dn][5] * inv0);
        *reinterpret_cast<half2*>(dst2 + doff + 0) = __floats2half2_rn(
            o[ds][hm][dn][2] * inv2, o[ds][hm][dn][3] * inv2);
        *reinterpret_cast<half2*>(dst2 + doff + 4) = __floats2half2_rn(
            o[ds][hm][dn][6] * inv2, o[ds][hm][dn][7] * inv2);
      }
    }
  }
}

}  // namespace

OnecatStatus onecat_attn_mla_dcp_int8_one_group(OnecatSession sess,
                                                const OnecatMlaDcpInt8AttnDesc* desc,
                                                OnecatStream stream) {
  if (!desc) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_one_group: null desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->num_tokens <= 0) return ONECAT_OK;
  // Same argument rules as onecat_attn_mla_dcp_int8, plus the 64-head kernel's own
  // domain: dcp_size 4 and at least 16 tokens (fewer go to the split-K kernel there).
  if (!desc->q_fp16 || !desc->win_ring_fp16 || !desc->token_to_seq ||
      !desc->query_start_loc || !desc->state_slots || !desc->positions ||
      !desc->out_local_fp16 || !desc->lse_local_fp32 || desc->local_q_heads != 16 ||
      desc->head_dim != 512 || desc->block_size <= 0 || desc->window_size <= 0 ||
      desc->win_ring_len <= 0 || (desc->ratio != 0 && desc->ratio != 1 && desc->ratio != 2) ||
      (desc->ratio > 0 && (!desc->block_table || desc->max_blocks_per_seq <= 0)) ||
      desc->dcp_size != 4 || desc->dcp_rank < 0 || desc->dcp_rank >= 4 ||
      desc->num_tokens < 16 || !mla_latent_format_ok(desc->kv_format)) {
    onecat::detail::set_last_error("onecat_attn_mla_dcp_int8_one_group: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const int target_dev = (sess != nullptr) ? onecat::detail::unwrap_device(sess)
                                           : onecat::detail::unwrap_stream_device(stream);
  onecat::detail::ScopedDevice dev_guard(target_dev);
  if (dev_guard.err != cudaSuccess)
    return onecat::detail::check_cuda(dev_guard.err, "onecat_attn_mla_dcp_int8_one_group");
  const uint32_t dev_bit = (target_dev >= 0 && target_dev < 32) ? (1u << target_dev) : 0u;
  const auto launch = [&](auto fn, std::atomic<uint32_t>& smem_mask) {
    mla_ensure_max_smem(fn, smem_mask, dev_bit, kDynSmem16);
    fn<<<static_cast<unsigned int>(desc->num_tokens), 128, kDynSmem16,
         onecat::detail::unwrap_stream(stream)>>>(
      static_cast<const __half*>(desc->q_fp16), static_cast<const __half*>(desc->win_ring_fp16),
      static_cast<const __half*>(desc->kv_normed_fp16),
      static_cast<const int8_t*>(desc->comp_cache_i8), desc->comp_scales_fp32,
      desc->block_table, desc->token_to_seq, desc->query_start_loc, desc->state_slots,
      desc->positions, desc->topk_indices, static_cast<__half*>(desc->out_local_fp16),
      desc->lse_local_fp32, desc->num_tokens, desc->token_offset, desc->max_blocks_per_seq,
      desc->block_size, desc->ratio, desc->window_size, desc->win_ring_len, desc->topk, 4, 3,
      2, desc->dcp_rank, desc->virtual_dummy_block, desc->phys_dummy_block,
      desc->softmax_scale);
  };
  mla_for_latent_format(desc->kv_format, [&](auto fmt) {
    launch(mla_dcp_int8_group16_hmma_kernel<decltype(fmt)::value>, g_smem_mask_g16[fmt]);
  });
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_attn_mla_dcp_int8_one_group");
}
