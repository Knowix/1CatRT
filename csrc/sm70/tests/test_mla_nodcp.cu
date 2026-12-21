// SPDX-License-Identifier: Apache-2.0
// W18 (ONECAT_DSV41_NODCP): single-GPU accuracy + timing check of the DeepSeek-V4.1 compressed-KV
// attention WITHOUT decode context parallelism, against today's DCP-4 path.
//
// One GPU, no communicator, no peer access. The same logical KV (INT8 group-64 compressed rows written
// by the real write kernel), window ring, current-step normed KV, Q (64 heads = 4 groups of 16), top-k
// lists and attention sinks feed three computations of rank r's 16 heads (group r):
//   DCP-A : today. Four shard caches (dcp 4, random owner per logical block, table A). For every shard s
//           the 64-head launch with dcp_rank s; slot r of the four shard outputs is merged by the
//           combine with num_shards 4 (what the O+LSE all_to_all + combine produce on rank r).
//   DCP-B : the same with a different random owner table B: the same math with another key partition.
//           |B - A| is the rounding noise of a partition change (the noise floor).
//   NODCP : one whole cache (dcp 1, plain physical block ids, table F), group r's Q only, one 16-head
//           launch with dcp_size 1, combine with num_shards 1 (what a rank runs under the switch).
// Verdict per case: max|NODCP - A| <= max(2 x max|B - A|, 2^-10 x max|A|) (rounding-order drift only)
// and a negative control (group r+1's Q) must differ by far more. Not a bit-identity test: the key
// partition and the split-K boundaries change the fp32 summation order, by design.
// Timing: per launch (cudaEvent, --iters reps after warm-up) of one rank's DCP-4 shard launch (64 heads
// over a quarter of the keys) vs the NODCP launch (16 heads over all keys), and of both combines.
//
// Manual target (not a CTest): it uses a GPU. Run only under the lab GPU lock with the pre-flight
// (4 GPUs empty, 150 W cap) and the GATE 3 AER watcher (lab-notes/optb/w18-nodcp/PROPOSAL.md, step G1).
//
// Usage: test_mla_nodcp [--rows 1,3,8,16,32,240] [--ctx 16384] [--seed N] [--iters 200] [--device 0]

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kBs = 16, kDcp = 4, kShift = 2, kHeads = 16, kD = 512, kTopk = 512;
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

// The session's compute stream is non-blocking: every setup write ends with a device-wide sync
// (same rule as test_mla_dcp_localkv.cu).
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

struct Shared {
  OnecatSession sess;
  OnecatStream stream;
  void* workspace;
  size_t workspace_bytes;
};

void write_cache(const Shared& sh, const __half* latent, int8_t* cache, float* scales,
                 const int32_t* table, const int32_t* t2s, const int32_t* pos, int ntok, int mbps,
                 int ratio, int dcp, int rank, int vdummy, int pdummy) {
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
  w.dcp_size = dcp;
  w.dcp_rank = rank;
  w.virtual_dummy_block = vdummy;
  w.phys_dummy_block = pdummy;
  OK(onecat_attn_paged_latent_write_int8(&w, sh.stream));
}

struct Attn {
  const __half* ring;
  const __half* kvn;
  const int32_t* t2s;
  const int32_t* qsl;
  const int32_t* slots;
  const int32_t* pos;
  const int32_t* topk;
  int rows, mbps, ratio;
  float scale;
};

void attend(const Shared& sh, const Attn& a, const __half* q, const int8_t* cache, const float* scales,
            const int32_t* table, int dcp, int rank, int vdummy, int pdummy, uint8_t* out,
            size_t o_slice, size_t slot_bytes) {
  OnecatMlaDcpInt8AttnDesc d{};
  d.q_fp16 = q;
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
  d.dcp_size = dcp;
  d.dcp_rank = rank;
  d.virtual_dummy_block = vdummy;
  d.phys_dummy_block = pdummy;
  d.softmax_scale = a.scale;
  OK(onecat_attn_mla_dcp_int8(sh.sess, &d, sh.stream));
}

void combine(const Shared& sh, const uint8_t* recv, size_t o_slice, size_t slot_bytes, int rows,
             int shards, const float* sink, const int32_t* pos, __half* merged) {
  OnecatMlaDcpCombineDesc m{};
  m.out_partials_fp16 = recv;
  m.lse_partials_fp32 = reinterpret_cast<const float*>(recv + o_slice);
  m.attn_sink_fp32 = sink;
  m.cos_sin_cache = nullptr;
  m.positions = pos;
  m.out_fp16 = merged;
  m.peer_stride_bytes = static_cast<int64_t>(slot_bytes);
  m.num_tokens = rows;
  m.num_q_heads = kHeads;
  m.head_dim = kD;
  m.num_shards = shards;
  m.max_position = 0;
  m.group2_layout = 0;
  m.out_group_stride_tokens = rows;
  m.out_token_offset = 0;
  OK(onecat_attn_mla_dcp_combine_invrope(&m, sh.stream));
}

std::vector<float> fetch_half(const Shared& sh, const __half* d, size_t n) {
  std::vector<__half> h(n);
  OK(onecat_stream_sync(sh.stream));
  CK(cudaMemcpy(h.data(), d, n * sizeof(__half), cudaMemcpyDeviceToHost));
  std::vector<float> f(n);
  for (size_t i = 0; i < n; ++i) f[i] = __half2float(h[i]);
  return f;
}
std::vector<uint8_t> fetch_bytes(const Shared& sh, const uint8_t* d, size_t n) {
  std::vector<uint8_t> h(n);
  OK(onecat_stream_sync(sh.stream));
  CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost));
  return h;
}

struct Diff {
  double max_abs = 0.0, mean_abs = 0.0;
  size_t differ = 0;
  bool finite = true;
};
Diff diff(const std::vector<float>& a, const std::vector<float>& b) {
  Diff d;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) d.finite = false;
    const double e = std::fabs(static_cast<double>(a[i]) - b[i]);
    d.max_abs = std::max(d.max_abs, e);
    d.mean_abs += e;
    d.differ += a[i] != b[i];
  }
  d.mean_abs /= std::max<size_t>(a.size(), 1);
  return d;
}
double max_abs(const std::vector<float>& a) {
  double m = 0.0;
  for (float x : a) m = std::max(m, static_cast<double>(std::fabs(x)));
  return m;
}

// Random-owner DCP-4 table (unique physical block per owner, as the shard-aligned pool would hold).
std::vector<int32_t> dcp_table(int nb, int mbps, int phys, int vdummy, std::mt19937_64& rng) {
  std::vector<int32_t> t(mbps, vdummy);
  std::vector<std::vector<int>> free_phys(kDcp);
  for (int s = 0; s < kDcp; ++s) {
    for (int p = 0; p < phys - 1; ++p) free_phys[s].push_back(p);
    std::shuffle(free_phys[s].begin(), free_phys[s].end(), rng);
  }
  for (int lb = 0; lb < nb; ++lb) {
    const int owner = static_cast<int>(rng() % kDcp);
    const int p = free_phys[owner].back();
    free_phys[owner].pop_back();
    t[lb] = (p << kShift) | owner;
  }
  return t;
}

template <typename F>
float time_us(const Shared& sh, int iters, F f) {
  for (int i = 0; i < 10; ++i) f();
  OnecatEvent e0 = nullptr, e1 = nullptr;
  OK(onecat_event_create(sh.sess, true, &e0));
  OK(onecat_event_create(sh.sess, true, &e1));
  OK(onecat_event_record(e0, sh.stream));
  for (int i = 0; i < iters; ++i) f();
  OK(onecat_event_record(e1, sh.stream));
  OK(onecat_event_sync(e1));
  float us = 0.0f;
  OK(onecat_event_elapsed_us(e0, e1, &us));
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
  return us / static_cast<float>(iters);
}

int run_case(const Shared& sh, int ratio, int rows, int ctx, uint64_t seed, int iters) {
  std::mt19937_64 rng(seed);
  const int p0 = ctx - rows;
  const int nb = (ctx + kBs - 1) / kBs, mbps = nb + 2;
  const int phys = nb + 1;                            // per DCP shard (last = dummy)
  const int vdummy = phys * kDcp, pdummy = phys;      // DCP-4 dummies
  const int f_phys = nb + 1, f_dummy = nb;            // whole cache: phys == virtual, dummy last
  const int comp_bs = kBs / ratio;

  const std::vector<int32_t> table_a = dcp_table(nb, mbps, phys, vdummy, rng);
  const std::vector<int32_t> table_b = dcp_table(nb, mbps, phys, vdummy, rng);
  std::vector<int32_t> table_f(mbps, f_dummy);
  {
    std::vector<int32_t> ids(nb);
    for (int i = 0; i < nb; ++i) ids[i] = i;
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int lb = 0; lb < nb; ++lb) table_f[lb] = ids[lb];
  }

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
  std::vector<float> h_sink(kHeads);
  for (auto& x : h_sink) x = static_cast<float>(static_cast<int>(rng() % 200) - 100) / 50.0f;

  __half* d_latent = dupload(h_latent);
  __half* d_ring = dupload(h_ring);
  __half* d_kvn = dupload(h_kvn);
  __half* d_q = dupload(h_q);
  int32_t* d_ta = dupload(table_a);
  int32_t* d_tb = dupload(table_b);
  int32_t* d_tf = dupload(table_f);
  int32_t* d_pos_all = dupload(h_pos_all);
  int32_t* d_t2s_all = dupload(h_t2s_all);
  int32_t* d_pos = dupload(h_pos);
  int32_t* d_t2s = dupload(h_t2s);
  int32_t* d_qsl = dupload(h_qsl);
  int32_t* d_slots = dupload(h_slots);
  int32_t* d_topk = dupload(h_topk);
  float* d_sink = dupload(h_sink);

  // Caches: four shards for each of A and B, one whole cache for NODCP.
  const size_t shard_rows = static_cast<size_t>(phys) * comp_bs;
  const size_t whole_rows = static_cast<size_t>(f_phys) * comp_bs;
  std::vector<int8_t*> ca(kDcp), cb(kDcp);
  std::vector<float*> sa(kDcp), sb(kDcp);
  for (int s = 0; s < kDcp; ++s) {
    ca[s] = dalloc<int8_t>(shard_rows * kD);
    sa[s] = dalloc<float>(shard_rows * 8);
    cb[s] = dalloc<int8_t>(shard_rows * kD);
    sb[s] = dalloc<float>(shard_rows * 8);
    write_cache(sh, d_latent, ca[s], sa[s], d_ta, d_t2s_all, d_pos_all, ctx, mbps, ratio, kDcp, s,
                vdummy, pdummy);
    write_cache(sh, d_latent, cb[s], sb[s], d_tb, d_t2s_all, d_pos_all, ctx, mbps, ratio, kDcp, s,
                vdummy, pdummy);
  }
  int8_t* cf = dalloc<int8_t>(whole_rows * kD);
  float* sf = dalloc<float>(whole_rows * 8);
  write_cache(sh, d_latent, cf, sf, d_tf, d_t2s_all, d_pos_all, ctx, mbps, ratio, 1, 0, f_dummy,
              f_dummy);

  const size_t o_slice = static_cast<size_t>(rows) * kHeads * kD * 2;
  const size_t lse_slice = static_cast<size_t>(rows) * kHeads * 4;
  const size_t slot_bytes = (o_slice + lse_slice + 15) / 16 * 16;
  const size_t gsz = static_cast<size_t>(rows) * kHeads * kD;
  const size_t out_elems = gsz;
  uint8_t* d_out = dalloc<uint8_t>(kDcp * slot_bytes);
  uint8_t* d_recv = dalloc<uint8_t>(kDcp * slot_bytes);
  __half* d_merged = dalloc<__half>(out_elems);
  const Attn base{d_ring, d_kvn, d_t2s, d_qsl, d_slots, d_pos, d_topk, rows, mbps, ratio,
                  1.0f / std::sqrt(static_cast<float>(kD))};

  // DCP merged output of every rank for a set of shard caches + table.
  auto dcp_merged = [&](const std::vector<int8_t*>& c, const std::vector<float*>& sc,
                        const int32_t* table) {
    std::vector<std::vector<uint8_t>> shard_out(kDcp);
    for (int s = 0; s < kDcp; ++s) {
      attend(sh, base, d_q, c[s], sc[s], table, kDcp, s, vdummy, pdummy, d_out, o_slice, slot_bytes);
      shard_out[s] = fetch_bytes(sh, d_out, kDcp * slot_bytes);
    }
    std::vector<std::vector<float>> merged(kDcp);
    for (int r = 0; r < kDcp; ++r) {
      std::vector<uint8_t> recv(kDcp * slot_bytes);
      for (int s = 0; s < kDcp; ++s)
        std::memcpy(recv.data() + s * slot_bytes, shard_out[s].data() + r * slot_bytes, slot_bytes);
      h2d(d_recv, recv.data(), recv.size());
      combine(sh, d_recv, o_slice, slot_bytes, rows, kDcp, d_sink, d_pos, d_merged);
      merged[r] = fetch_half(sh, d_merged, out_elems);
    }
    return merged;
  };
  auto nodcp_merged = [&](int group) {
    attend(sh, base, d_q + group * gsz, cf, sf, d_tf, 1, 0, f_dummy, f_dummy, d_out, o_slice,
           slot_bytes);
    combine(sh, d_out, o_slice, slot_bytes, rows, 1, d_sink, d_pos, d_merged);
    return fetch_half(sh, d_merged, out_elems);
  };

  const auto ma = dcp_merged(ca, sa, d_ta);
  const auto mb = dcp_merged(cb, sb, d_tb);
  int fails = 0;
  for (int r = 0; r < kDcp; ++r) {
    const auto mn = nodcp_merged(r);
    const auto neg = nodcp_merged((r + 1) % kDcp);
    const Diff ab = diff(ma[r], mb[r]);
    const Diff an = diff(ma[r], mn);
    const Diff ag = diff(ma[r], neg);
    const double scale = max_abs(ma[r]);
    const double tol = std::max(2.0 * ab.max_abs, scale / 1024.0);
    const bool pass = an.finite && ab.finite && an.max_abs <= tol && ag.max_abs > 16.0 * tol;
    std::printf("  ratio %d rows %3d rank %d: |A| max %.4g | B-A max %.3g mean %.3g (%zu differ) | "
                "NODCP-A max %.3g mean %.3g (%zu/%zu differ) | tol %.3g | neg ctl max %.3g -> %s\n",
                ratio, rows, r, scale, ab.max_abs, ab.mean_abs, ab.differ, an.max_abs, an.mean_abs,
                an.differ, out_elems, tol, ag.max_abs, pass ? "OK" : "FAIL");
    if (!pass) ++fails;
  }

  // Timing: one rank's work per layer, without communication.
  const float t_dcp = time_us(sh, iters, [&] {
    attend(sh, base, d_q, ca[0], sa[0], d_ta, kDcp, 0, vdummy, pdummy, d_out, o_slice, slot_bytes);
  });
  const float t_nodcp = time_us(sh, iters, [&] {
    attend(sh, base, d_q, cf, sf, d_tf, 1, 0, f_dummy, f_dummy, d_out, o_slice, slot_bytes);
  });
  const float t_comb4 = time_us(sh, iters, [&] {
    combine(sh, d_recv, o_slice, slot_bytes, rows, kDcp, d_sink, d_pos, d_merged);
  });
  const float t_comb1 = time_us(sh, iters, [&] {
    combine(sh, d_out, o_slice, slot_bytes, rows, 1, d_sink, d_pos, d_merged);
  });
  std::printf("  TIMING ratio %d rows %3d ctx %d: attn DCP-4 shard launch %.2f us, NODCP launch %.2f us "
              "(delta %+.2f); combine 4 shards %.2f us, 1 shard %.2f us\n",
              ratio, rows, ctx, t_dcp, t_nodcp, t_nodcp - t_dcp, t_comb4, t_comb1);

  OK(onecat_stream_sync(sh.stream));
  for (int s = 0; s < kDcp; ++s) {
    for (void* p : {static_cast<void*>(ca[s]), static_cast<void*>(sa[s]), static_cast<void*>(cb[s]),
                    static_cast<void*>(sb[s])})
      CK(cudaFree(p));
  }
  for (void* p : {static_cast<void*>(cf), static_cast<void*>(sf), static_cast<void*>(d_latent),
                  static_cast<void*>(d_ring), static_cast<void*>(d_kvn), static_cast<void*>(d_q),
                  static_cast<void*>(d_ta), static_cast<void*>(d_tb), static_cast<void*>(d_tf),
                  static_cast<void*>(d_pos_all), static_cast<void*>(d_t2s_all),
                  static_cast<void*>(d_pos), static_cast<void*>(d_t2s), static_cast<void*>(d_qsl),
                  static_cast<void*>(d_slots), static_cast<void*>(d_topk), static_cast<void*>(d_sink),
                  static_cast<void*>(d_out), static_cast<void*>(d_recv), static_cast<void*>(d_merged)})
    CK(cudaFree(p));
  return fails;
}

std::vector<int> parse_list(const std::string& v) {
  std::vector<int> out;
  size_t p = 0;
  while (p < v.size()) {
    const size_t q = v.find(',', p);
    out.push_back(std::atoi(v.substr(p, q == std::string::npos ? std::string::npos : q - p).c_str()));
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<int> rows = {1, 3, 8, 16, 32, 240};
  int ctx = 16384, device = 0, iters = 200;
  uint64_t seed = 20261220;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i], v = argv[i + 1];
    if (k == "--rows") rows = parse_list(v);
    else if (k == "--ctx") ctx = std::atoi(v.c_str());
    else if (k == "--seed") seed = std::strtoull(v.c_str(), nullptr, 10);
    else if (k == "--iters") iters = std::atoi(v.c_str());
    else if (k == "--device") device = std::atoi(v.c_str());
    else {
      std::fprintf(stderr, "unknown option %s\n", k.c_str());
      return 2;
    }
  }
  for (int r : rows) {
    if (r < 1 || r > 240 || r >= ctx || iters < 1) {
      std::fprintf(stderr, "rows must be in [1, 240] and below ctx; iters >= 1\n");
      return 2;
    }
  }
  Shared sh{};
  OK(onecat_session_create(device, &sh.sess));
  sh.stream = onecat_session_compute_stream(sh.sess);
  sh.workspace_bytes = 64ull << 20;
  CK(cudaMalloc(&sh.workspace, sh.workspace_bytes));
  std::printf("W18 no-DCP attention test: device %d, ctx %d, seed %llu, iters %d\n", device, ctx,
              static_cast<unsigned long long>(seed), iters);
  int fails = 0, cases = 0;
  for (int ratio : {1, 2}) {
    for (int r : rows) {
      fails += run_case(sh, ratio, r, ctx, seed + 1000ull * ratio + r, iters);
      ++cases;
    }
  }
  CK(cudaFree(sh.workspace));
  onecat_session_destroy(sh.sess);
  std::printf("W18 summary: %d cases x 4 ranks, %d failed -> %s\n", cases, fails,
              fails == 0 ? "ALL OK" : "FAIL");
  return fails == 0 ? 0 : 1;
}
