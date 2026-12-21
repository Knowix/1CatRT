// SPDX-License-Identifier: Apache-2.0
// W13 lever 3, auditor check L3-2: single-GPU kernel test for the prefill "local KV" path.
//
// One GPU, no communicator, no peer access. Four DCP shards are built on the one device with the real
// INT8 write kernel. For every rank r and shard s it compares, byte for byte, BEFORE the LSE merge:
//   today:    onecat_attn_mla_dcp_int8 with dcp_rank = s on shard s's own cache, the original block
//             table and all four Q head groups real (what rank s computes today), slot r of its output;
//   emulated: the same call on rank r: s == r on the main cache with the original table, s != r on the
//             shadow (filled by the same write kernel through the remapped table), Q group r real and
//             the other groups zero (or random with --other random), slot r of its output.
// Then the merged output (combine) of both recv layouts. Two negative controls must differ: a wrong
// dcp_rank on one emulated launch, and flipped shadow rows.
//
// Lever 3.1 (onecat_attn_mla_dcp_int8_one_group): for rows >= 16, rank r's 16-head launch per shard s
// (Q = group r only, same caches and tables as the emulated launch) must equal today's slot r of shard s
// byte for byte (O and LSE), and the merged output of those slots must equal today's. For rows < 16 the
// call must refuse (ONECAT_ERR_INVALID_ARG). With --time N, the 240-row case also times N launches each
// of the 64-head launch and the one-group launch (wall clock around a stream sync).
//
// Manual target (not a CTest): it uses a GPU. Run only under the lab GPU lock with the pre-flight and
// the GATE 3 watcher (lab-notes/optb/prefill-comm/LEVER3-RUNLIST.md, step L3-2).
//
// Usage: test_mla_dcp_localkv [--rows 1,8,15,16,32,240] [--ctx 4000] [--seed N] [--other zero|random]
//                             [--device 0] [--time N]

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kBs = 16, kDcp = 4, kMask = 3, kShift = 2, kHeads = 16, kD = 512, kTopk = 512;
constexpr int kWin = 128, kRing = 144;

#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)
#define OK(x)                                                                         \
  do {                                                                                \
    OnecatStatus s_ = (x);                                                            \
    if (s_ != ONECAT_OK) {                                                            \
      std::fprintf(stderr, "onecat status %d at %s:%d: %s\n", static_cast<int>(s_), __FILE__, \
                   __LINE__, onecat_last_error());                           \
      std::exit(2);                                                                   \
    }                                                                                 \
  } while (0)

// The kernels run on the session's compute stream, which is created cudaStreamNonBlocking: it does NOT wait
// for work on the legacy default stream. cudaMemset is asynchronous, and cudaMemcpy from pageable host memory
// may return before the data reaches the device, so every setup write below ends with a device-wide sync
// before any kernel can read the buffer.
void h2d(void* d, const void* h, size_t n) {
  CK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
  CK(cudaDeviceSynchronize());
}
template <typename T>
T* dalloc(size_t n) {
  void* p = nullptr;
  CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
  CK(cudaDeviceSynchronize());
  return static_cast<T*>(p);
}
template <typename T>
T* dupload(const std::vector<T>& h) {
  T* d = dalloc<T>(h.size());
  h2d(d, h.data(), h.size() * sizeof(T));
  return d;
}
std::vector<__half> rand_half(size_t n, std::mt19937_64& rng, float amp) {
  std::uniform_real_distribution<float> u(-amp, amp);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half(u(rng));
  return v;
}

struct Case {
  int ratio, rows, ctx;
};

struct Shared {
  OnecatSession sess;
  OnecatStream stream;
  void* workspace;
  size_t workspace_bytes;
};

// Remap rule of localkv_plan.rs::remap_row: foreign live block vb of owner s -> (j << 2) | s, j = index
// among the foreign blocks in logical order; own blocks unchanged.
std::vector<int32_t> remap(const std::vector<int32_t>& row, int nb, int rank, int* foreign) {
  std::vector<int32_t> out = row;
  int j = 0;
  for (int lb = 0; lb < nb; ++lb) {
    const int owner = row[lb] & kMask;
    if (owner == rank) continue;
    out[lb] = (j << kShift) | owner;
    ++j;
  }
  *foreign = j;
  return out;
}

void write_cache(const Shared& sh, const __half* latent, int8_t* cache, float* scales,
                 const int32_t* table, const int32_t* t2s, const int32_t* pos, int ntok, int mbps,
                 int ratio, int rank, int vdummy, int pdummy) {
  OnecatPagedLatentInt8WriteDesc w{};
  w.src_fp16 = latent;
  w.kv_cache_i8 = cache;
  w.kv_scales_fp32 = scales;
  w.block_table = table;
  w.token_to_seq = t2s;
  w.positions = pos;
  w.num_tokens = ntok;
  w.max_blocks_per_seq = mbps;
  w.block_size = kBs;
  w.ratio = ratio;
  w.dim = kD;
  w.dcp_size = kDcp;
  w.dcp_rank = rank;
  w.virtual_dummy_block = vdummy;
  w.phys_dummy_block = pdummy;
  OK(onecat_attn_paged_latent_write_int8(&w, sh.stream));
}

struct Attn {
  const __half* q;
  const __half* ring;
  const __half* kvn;
  const int32_t* t2s;
  const int32_t* qsl;
  const int32_t* slots;
  const int32_t* pos;
  const int32_t* topk;
  int rows, mbps, ratio, vdummy;
  float scale;
};

OnecatMlaDcpInt8AttnDesc make_desc(const Shared& sh, const Attn& a, const int8_t* cache,
                                   const float* scales, const int32_t* table, int rank, int pdummy,
                                   uint8_t* out, size_t o_slice, size_t slot_bytes) {
  OnecatMlaDcpInt8AttnDesc d{};
  d.q_fp16 = a.q;
  d.win_ring_fp16 = a.ring;
  d.kv_normed_fp16 = a.kvn;
  d.comp_cache_i8 = cache;
  d.comp_scales_fp32 = scales;
  d.block_table = table;
  d.token_to_seq = a.t2s;
  d.query_start_loc = a.qsl;
  d.state_slots = a.slots;
  d.positions = a.pos;
  d.topk_indices = a.topk;
  d.out_local_fp16 = out;
  d.lse_local_fp32 = reinterpret_cast<float*>(out + o_slice);
  d.workspace = sh.workspace;
  d.workspace_bytes = sh.workspace_bytes;
  d.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
  d.num_tokens = a.rows;
  d.token_offset = 0;
  d.local_q_heads = kHeads;
  d.head_dim = kD;
  d.max_blocks_per_seq = a.mbps;
  d.block_size = kBs;
  d.ratio = a.ratio;
  d.window_size = kWin;
  d.win_ring_len = kRing;
  d.topk = kTopk;
  d.dcp_size = kDcp;
  d.dcp_rank = rank;
  d.virtual_dummy_block = a.vdummy;
  d.phys_dummy_block = pdummy;
  d.softmax_scale = a.scale;
  return d;
}

void attend(const Shared& sh, const Attn& a, const int8_t* cache, const float* scales,
            const int32_t* table, int rank, int pdummy, uint8_t* out, size_t o_slice,
            size_t slot_bytes) {
  const OnecatMlaDcpInt8AttnDesc d =
      make_desc(sh, a, cache, scales, table, rank, pdummy, out, o_slice, slot_bytes);
  OK(onecat_attn_mla_dcp_int8(sh.sess, &d, sh.stream));
}

// Lever 3.1: one group's Q [rows, 16, 512] against shard `rank`; O at out, LSE at out + o_slice.
OnecatStatus attend_group(const Shared& sh, const Attn& a, const int8_t* cache, const float* scales,
                          const int32_t* table, int rank, int pdummy, uint8_t* out, size_t o_slice) {
  const OnecatMlaDcpInt8AttnDesc d =
      make_desc(sh, a, cache, scales, table, rank, pdummy, out, o_slice, 0);
  return onecat_attn_mla_dcp_int8_one_group(sh.sess, &d, sh.stream);
}

size_t count_diff(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t off,
                  size_t n) {
  size_t d = 0;
  for (size_t i = 0; i < n; ++i) d += a[off + i] != b[off + i];
  return d;
}

// Returns the number of failed comparisons (0 = pass). Negative controls are counted as failures when
// they do NOT differ.
int run_case(const Shared& sh, const Case& c, uint64_t seed, bool other_random, int time_reps) {
  std::mt19937_64 rng(seed);
  const int ctx = c.ctx, rows = c.rows, ratio = c.ratio, p0 = ctx - rows;
  const int nb = (ctx + kBs - 1) / kBs, mbps = nb + 2;
  const int phys = nb + 1;  // per shard pool (last = dummy)
  const int vdummy = phys * kDcp, pdummy = phys;
  const int comp_bs = kBs / ratio;

  // Block table: random owner per logical block, unique physical block per owner.
  std::vector<int32_t> table(mbps, vdummy);
  std::vector<std::vector<int>> free_phys(kDcp);
  for (int s = 0; s < kDcp; ++s) {
    for (int p = 0; p < phys - 1; ++p) free_phys[s].push_back(p);
    std::shuffle(free_phys[s].begin(), free_phys[s].end(), rng);
  }
  for (int lb = 0; lb < nb; ++lb) {
    const int owner = static_cast<int>(rng() % kDcp);
    const int p = free_phys[owner].back();
    free_phys[owner].pop_back();
    table[lb] = (p << kShift) | owner;
  }

  // Inputs: compressed latent of every position, window ring, current chunk's normed KV, Q, top-k.
  auto h_latent = rand_half(static_cast<size_t>(ctx) * kD, rng, 2.0f);
  auto h_ring = rand_half(static_cast<size_t>(kRing) * kD, rng, 2.0f);
  auto h_kvn = rand_half(static_cast<size_t>(rows) * kD, rng, 2.0f);
  auto h_q = rand_half(static_cast<size_t>(kDcp) * rows * kHeads * kD, rng, 0.5f);
  std::vector<int32_t> h_pos_all(ctx), h_t2s_all(ctx, 0), h_pos(rows), h_t2s(rows, 0);
  for (int i = 0; i < ctx; ++i) h_pos_all[i] = i;
  for (int i = 0; i < rows; ++i) h_pos[i] = p0 + i;
  std::vector<int32_t> h_qsl = {0, rows}, h_slots = {0};
  std::vector<int32_t> h_topk(static_cast<size_t>(rows) * kTopk, -1);
  for (int t = 0; t < rows; ++t) {
    const int limit = (p0 + t + 1) / ratio;
    std::vector<int32_t> all(limit);
    for (int i = 0; i < limit; ++i) all[i] = i;
    std::shuffle(all.begin(), all.end(), rng);
    for (int i = 0; i < std::min(limit, kTopk); ++i) h_topk[static_cast<size_t>(t) * kTopk + i] = all[i];
  }

  __half* d_latent = dupload(h_latent);
  __half* d_ring = dupload(h_ring);
  __half* d_kvn = dupload(h_kvn);
  __half* d_q = dupload(h_q);
  int32_t* d_table = dupload(table);
  int32_t* d_pos_all = dupload(h_pos_all);
  int32_t* d_t2s_all = dupload(h_t2s_all);
  int32_t* d_pos = dupload(h_pos);
  int32_t* d_t2s = dupload(h_t2s);
  int32_t* d_qsl = dupload(h_qsl);
  int32_t* d_slots = dupload(h_slots);
  int32_t* d_topk = dupload(h_topk);

  const size_t rows_per_shard = static_cast<size_t>(phys) * comp_bs;
  std::vector<int8_t*> main_i8(kDcp);
  std::vector<float*> main_sc(kDcp);
  for (int s = 0; s < kDcp; ++s) {
    main_i8[s] = dalloc<int8_t>(rows_per_shard * kD);
    main_sc[s] = dalloc<float>(rows_per_shard * 8);
    write_cache(sh, d_latent, main_i8[s], main_sc[s], d_table, d_t2s_all, d_pos_all, ctx, mbps,
                ratio, s, vdummy, pdummy);
  }

  const size_t o_slice = static_cast<size_t>(rows) * kHeads * kD * 2;
  const size_t lse_slice = static_cast<size_t>(rows) * kHeads * 4;
  const size_t slot_bytes = (o_slice + lse_slice + 15) / 16 * 16;
  uint8_t* d_out = dalloc<uint8_t>(kDcp * slot_bytes);
  uint8_t* d_recv = dalloc<uint8_t>(kDcp * slot_bytes);
  uint8_t* d_grp = dalloc<uint8_t>(slot_bytes);
  __half* d_merged = dalloc<__half>(static_cast<size_t>(rows) * kHeads * kD);
  auto h_sink = std::vector<float>(kHeads);
  for (auto& x : h_sink) x = static_cast<float>(static_cast<int>(rng() % 200) - 100) / 50.0f;
  float* d_sink = dupload(h_sink);
  const Attn base{d_q, d_ring, d_kvn, d_t2s, d_qsl, d_slots, d_pos, d_topk, rows, mbps, ratio,
                  vdummy, 1.0f / std::sqrt(static_cast<float>(kD))};

  auto fetch = [&](uint8_t* src, size_t n) {
    std::vector<uint8_t> h(n);
    OK(onecat_stream_sync(sh.stream));
    CK(cudaMemcpy(h.data(), src, n, cudaMemcpyDeviceToHost));
    return h;
  };
  auto merge = [&]() {
    OnecatMlaDcpCombineDesc m{};
    m.out_partials_fp16 = d_recv;
    m.lse_partials_fp32 = reinterpret_cast<const float*>(d_recv + o_slice);
    m.attn_sink_fp32 = d_sink;
    m.cos_sin_cache = nullptr;
    m.positions = d_pos;
    m.out_fp16 = d_merged;
    m.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
    m.num_tokens = rows;
    m.num_q_heads = kHeads;
    m.head_dim = kD;
    m.num_shards = kDcp;
    m.max_position = 0;
    m.group2_layout = 0;
    m.out_group_stride_tokens = rows;
    m.out_token_offset = 0;
    OK(onecat_attn_mla_dcp_combine_invrope(&m, sh.stream));
    return fetch(reinterpret_cast<uint8_t*>(d_merged), static_cast<size_t>(rows) * kHeads * kD * 2);
  };

  // Today: shard s's output (all four groups) for every s.
  std::vector<std::vector<uint8_t>> today(kDcp);
  for (int s = 0; s < kDcp; ++s) {
    attend(sh, base, main_i8[s], main_sc[s], d_table, s, pdummy, d_out, o_slice, slot_bytes);
    today[s] = fetch(d_out, kDcp * slot_bytes);
  }

  int fails = 0;
  for (int r = 0; r < kDcp; ++r) {
    int foreign = 0;
    const std::vector<int32_t> rtable = remap(table, nb, r, &foreign);
    int32_t* d_rtable = dupload(rtable);
    const size_t sh_rows = static_cast<size_t>(foreign + 1) * comp_bs;
    int8_t* sh_i8 = dalloc<int8_t>(sh_rows * kD);
    float* sh_sc = dalloc<float>(sh_rows * 8);
    for (int s = 0; s < kDcp; ++s) {
      if (s != r)
        write_cache(sh, d_latent, sh_i8, sh_sc, d_rtable, d_t2s_all, d_pos_all, ctx, mbps, ratio, s,
                    vdummy, foreign);
    }
    // Emulated Q: own group real, others zero (or random).
    std::vector<__half> hq(h_q.size(), __float2half(0.0f));
    if (other_random) hq = rand_half(h_q.size(), rng, 0.5f);
    const size_t gsz = static_cast<size_t>(rows) * kHeads * kD;
    std::copy(h_q.begin() + r * gsz, h_q.begin() + (r + 1) * gsz, hq.begin() + r * gsz);
    __half* d_qe = dupload(hq);
    Attn emu = base;
    emu.q = d_qe;

    std::vector<uint8_t> recv_today(kDcp * slot_bytes), recv_emu(kDcp * slot_bytes);
    for (int s = 0; s < kDcp; ++s) {
      const bool own = s == r;
      attend(sh, emu, own ? main_i8[r] : sh_i8, own ? main_sc[r] : sh_sc, own ? d_table : d_rtable, s,
             own ? pdummy : foreign, d_out, o_slice, slot_bytes);
      const std::vector<uint8_t> got = fetch(d_out, kDcp * slot_bytes);
      const size_t base_off = static_cast<size_t>(r) * slot_bytes;
      const size_t od = count_diff(today[s], got, base_off, o_slice);
      const size_t ld = count_diff(today[s], got, base_off + o_slice, lse_slice);
      std::printf("  ratio %d rows %3d rank %d shard %d: O %zu/%zu bytes differ, LSE %zu/%zu\n", ratio,
                  rows, r, s, od, o_slice, ld, lse_slice);
      if (od || ld) ++fails;
      std::memcpy(recv_today.data() + s * slot_bytes, today[s].data() + base_off, slot_bytes);
      std::memcpy(recv_emu.data() + s * slot_bytes, got.data() + base_off, slot_bytes);
    }
    h2d(d_recv, recv_today.data(), recv_today.size());
    const std::vector<uint8_t> m_today = merge();
    h2d(d_recv, recv_emu.data(), recv_emu.size());
    const std::vector<uint8_t> m_emu = merge();
    const size_t md = count_diff(m_today, m_emu, 0, m_today.size());
    std::printf("  ratio %d rows %3d rank %d merged: %zu/%zu bytes differ\n", ratio, rows, r, md,
                m_today.size());
    if (md) ++fails;

    // Lever 3.1: one-group launches of rank r (Q group r of the real Q), written straight to a slot.
    Attn grp = base;
    grp.q = d_q + static_cast<size_t>(r) * gsz;
    if (rows >= 16) {
      std::vector<uint8_t> recv_grp(kDcp * slot_bytes);
      for (int s = 0; s < kDcp; ++s) {
        const bool own = s == r;
        CK(cudaMemset(d_grp, 0xA5, slot_bytes));  // poison: every byte must be written
        CK(cudaDeviceSynchronize());
        OK(attend_group(sh, grp, own ? main_i8[r] : sh_i8, own ? main_sc[r] : sh_sc,
                        own ? d_table : d_rtable, s, own ? pdummy : foreign, d_grp, o_slice));
        const std::vector<uint8_t> got = fetch(d_grp, slot_bytes);
        const size_t base_off = static_cast<size_t>(r) * slot_bytes;
        std::vector<uint8_t> ref(today[s].begin() + base_off, today[s].begin() + base_off + slot_bytes);
        const size_t od = count_diff(ref, got, 0, o_slice);
        const size_t ld = count_diff(ref, got, o_slice, lse_slice);
        std::printf("  ratio %d rows %3d rank %d shard %d one-group: O %zu/%zu bytes differ, LSE %zu/%zu\n",
                    ratio, rows, r, s, od, o_slice, ld, lse_slice);
        if (od || ld) ++fails;
        std::memcpy(recv_grp.data() + s * slot_bytes, got.data(), o_slice + lse_slice);
        std::memcpy(recv_grp.data() + s * slot_bytes + o_slice + lse_slice,
                    ref.data() + o_slice + lse_slice, slot_bytes - o_slice - lse_slice);
      }
      h2d(d_recv, recv_grp.data(), recv_grp.size());
      const std::vector<uint8_t> m_grp = merge();
      const size_t gd = count_diff(m_today, m_grp, 0, m_today.size());
      std::printf("  ratio %d rows %3d rank %d one-group merged: %zu/%zu bytes differ\n", ratio, rows, r,
                  gd, m_today.size());
      if (gd) ++fails;
      if (time_reps > 0 && r == 0 && rows == 240) {
        auto wall_us = [&](auto&& launch) {
          launch();
          OK(onecat_stream_sync(sh.stream));
          const auto t0 = std::chrono::steady_clock::now();
          for (int i = 0; i < time_reps; ++i) launch();
          OK(onecat_stream_sync(sh.stream));
          const auto t1 = std::chrono::steady_clock::now();
          return std::chrono::duration<double, std::micro>(t1 - t0).count() / time_reps;
        };
        const double t64 = wall_us([&] {
          attend(sh, emu, sh_i8, sh_sc, d_rtable, 1, foreign, d_out, o_slice, slot_bytes);
        });
        const double t16 = wall_us([&] {
          OK(attend_group(sh, grp, sh_i8, sh_sc, d_rtable, 1, foreign, d_grp, o_slice));
        });
        std::printf("  ratio %d rows %3d timing (%d reps, foreign shard): 64-head %.1f us, one-group "
                    "%.1f us per launch\n",
                    ratio, rows, time_reps, t64, t16);
      }
    } else {
      const OnecatStatus st = attend_group(sh, grp, main_i8[r], main_sc[r], d_table, r, pdummy, d_grp,
                                           o_slice);
      std::printf("  ratio %d rows %3d rank %d one-group refuses rows < 16: status %d (want %d)\n", ratio,
                  rows, r, static_cast<int>(st), static_cast<int>(ONECAT_ERR_INVALID_ARG));
      if (st != ONECAT_ERR_INVALID_ARG) ++fails;
    }

    // Negative controls (rank 0 only): wrong dcp_rank on a foreign shard; flipped shadow rows.
    if (r == 0) {
      const int s = 1;
      attend(sh, emu, sh_i8, sh_sc, d_rtable, (s + 1) % kDcp, foreign, d_out, o_slice, slot_bytes);
      const std::vector<uint8_t> wrong = fetch(d_out, kDcp * slot_bytes);
      const size_t n1 = count_diff(today[s], wrong, 0, o_slice + lse_slice);
      // Flip every byte of the shadow's foreign rows: every foreign top-k key then reads a changed value.
      std::vector<int8_t> blk(static_cast<size_t>(foreign) * comp_bs * kD);
      OK(onecat_stream_sync(sh.stream));
      CK(cudaMemcpy(blk.data(), sh_i8, blk.size(), cudaMemcpyDeviceToHost));
      for (auto& b : blk) b = static_cast<int8_t>(b ^ 0x5A);
      h2d(sh_i8, blk.data(), blk.size());
      attend(sh, emu, sh_i8, sh_sc, d_rtable, s, foreign, d_out, o_slice, slot_bytes);
      const std::vector<uint8_t> flipped = fetch(d_out, kDcp * slot_bytes);
      const size_t n2 = count_diff(today[s], flipped, 0, o_slice + lse_slice);
      std::printf("  ratio %d rows %3d negative controls: wrong shard %zu bytes differ, flipped shadow "
                  "%zu bytes differ (both must be > 0)\n",
                  ratio, rows, n1, n2);
      if (n1 == 0 || n2 == 0) ++fails;
    }
    OK(onecat_stream_sync(sh.stream));
    CK(cudaFree(d_qe));
    CK(cudaFree(sh_i8));
    CK(cudaFree(sh_sc));
    CK(cudaFree(d_rtable));
  }

  OK(onecat_stream_sync(sh.stream));
  for (int s = 0; s < kDcp; ++s) {
    CK(cudaFree(main_i8[s]));
    CK(cudaFree(main_sc[s]));
  }
  for (void* p : {static_cast<void*>(d_latent), static_cast<void*>(d_ring), static_cast<void*>(d_kvn),
                  static_cast<void*>(d_q), static_cast<void*>(d_table), static_cast<void*>(d_pos_all),
                  static_cast<void*>(d_t2s_all), static_cast<void*>(d_pos), static_cast<void*>(d_t2s),
                  static_cast<void*>(d_qsl), static_cast<void*>(d_slots), static_cast<void*>(d_topk),
                  static_cast<void*>(d_out), static_cast<void*>(d_recv), static_cast<void*>(d_merged),
                  static_cast<void*>(d_grp),
                  static_cast<void*>(d_sink)})
    CK(cudaFree(p));
  return fails;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> rows = {1, 8, 15, 16, 32, 240};
  int ctx = 4000, device = 0, time_reps = 0;
  uint64_t seed = 20261219;
  bool other_random = false;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--rows") {
      rows.clear();
      size_t p = 0;
      while (p < v.size()) {
        const size_t q = v.find(',', p);
        rows.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
        if (q == std::string::npos) break;
        p = q + 1;
      }
    } else if (k == "--ctx") {
      ctx = std::atoi(v.c_str());
    } else if (k == "--seed") {
      seed = std::strtoull(v.c_str(), nullptr, 10);
    } else if (k == "--other") {
      other_random = v == "random";
    } else if (k == "--device") {
      device = std::atoi(v.c_str());
    } else if (k == "--time") {
      time_reps = std::atoi(v.c_str());
    } else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  for (int r : rows) {
    if (r < 1 || r > 240 || r >= ctx) {
      std::fprintf(stderr, "rows must be in [1, 240] and below ctx\n");
      return 2;
    }
  }
  Shared sh{};
  OK(onecat_session_create(device, &sh.sess));
  sh.stream = onecat_session_compute_stream(sh.sess);
  sh.workspace_bytes = 64ull << 20;
  CK(cudaMalloc(&sh.workspace, sh.workspace_bytes));
  std::printf("L3-2 local-KV kernel test: device %d, ctx %d, seed %llu, other groups %s\n", device, ctx,
              static_cast<unsigned long long>(seed), other_random ? "random" : "zero");
  int fails = 0, cases = 0;
  for (int ratio : {1, 2}) {
    for (int r : rows) {
      fails += run_case(sh, Case{ratio, r, ctx}, seed + 1000ull * ratio + r, other_random, time_reps);
      ++cases;
    }
  }
  CK(cudaFree(sh.workspace));
  onecat_session_destroy(sh.sess);
  std::printf("L3-2 summary: %d cases, %d failed comparisons -> %s\n", cases, fails,
              fails == 0 ? "ALL OK" : "FAIL");
  return fails == 0 ? 0 : 1;
}
