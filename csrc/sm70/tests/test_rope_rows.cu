// SPDX-License-Identifier: Apache-2.0
// One step's RoPE rows copied out of a host-mapped table (onecat_rope_gather_rows_fp32) and read per token, against the
// same kernels reading the host table by position: every output must be bit-identical.
//   - the gathered rows equal the host rows, with positions below 0 and past the table end clamped;
//   - ring prep (Q, ring and normed KV), tail-64 RoPE and the combine + inverse RoPE (1 and 4 shards);
//   - one captured CUDA graph, replayed with other positions, follows them (a stale row would differ).
// Ends with the time of one decode step's worth of launches, both ways. Needs one GPU. Usage: test_rope_rows [device]

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kMaxPos = 65536, kHeads = 16, kD = 512, kRing = 144, kMaxRows = 64, kShards = 4, kLayers = 40;

#define CK(x)                                                                                     \
  do {                                                                                            \
    cudaError_t e_ = (x);                                                                         \
    if (e_ != cudaSuccess) {                                                                      \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);     \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)
#define OK(x)                                                                                     \
  do {                                                                                            \
    if ((x) != ONECAT_OK) {                                                                       \
      std::fprintf(stderr, "onecat error at %s:%d: %s\n", __FILE__, __LINE__, onecat_last_error()); \
      std::exit(2);                                                                               \
    }                                                                                             \
  } while (0)

int g_fail = 0;
std::mt19937_64 g_rng(20270101);

template <typename T>
struct Buf {
  T* p = nullptr;
  size_t n;
  explicit Buf(size_t count) : n(count) { CK(cudaMalloc(&p, n * sizeof(T))); }
  ~Buf() { cudaFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  void put(const std::vector<T>& h) { CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
  std::vector<T> get(size_t count) const {
    std::vector<T> h(count);
    CK(cudaMemcpy(h.data(), p, count * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

// Finite FP16 values in (-4, 4) as raw bits.
std::vector<uint16_t> random_half(size_t n) {
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = static_cast<uint16_t>(g_rng() & 0xC3FFu) | static_cast<uint16_t>((g_rng() % 17) << 10);
  return v;
}

struct Out {
  std::vector<uint16_t> q, kv, ring, tail, comb1, comb4;
  bool operator==(const Out& o) const {
    return q == o.q && kv == o.kv && ring == o.ring && tail == o.tail && comb1 == o.comb1 && comb4 == o.comb4;
  }
};

struct Rig {
  OnecatSession sess{};
  OnecatStream stream{};
  cudaStream_t cs{};
  float* host = nullptr;  // host-mapped table, CPU address
  float* table = nullptr;  // the same table, GPU address
  Buf<uint16_t> q{size_t(kMaxRows) * kHeads * kD}, kv{size_t(kMaxRows) * kD}, kv_out{size_t(kMaxRows) * kD}, norm{kD};
  Buf<uint16_t> ring{size_t(kMaxRows) * kRing * kD}, tail{size_t(kMaxRows) * kHeads * 128};
  Buf<uint16_t> part{size_t(kShards) * kMaxRows * (kHeads * kD + 2 * kHeads)};
  Buf<uint16_t> comb1{size_t(kMaxRows) * kHeads * kD}, comb4{size_t(kMaxRows) * kHeads * kD};
  Buf<float> sink{kHeads}, rows{size_t(kMaxRows) * 64};
  Buf<int32_t> pos{kMaxRows}, ids{kMaxRows};
  std::vector<uint16_t> h_q, h_kv, h_tail;

  void reset() {
    q.put(h_q);
    kv.put(h_kv);
    tail.put(h_tail);
    CK(cudaMemset(ring.p, 0, ring.n * 2));
    CK(cudaMemset(kv_out.p, 0, kv_out.n * 2));
    CK(cudaDeviceSynchronize());
  }
  void gather(int n) { OK(onecat_rope_gather_rows_fp32(table, pos.p, rows.p, n, kMaxPos, stream)); }
  void ring_prep(int n, bool staged, bool direct) {
    OnecatMlaRingPrepDesc d{};
    d.q_inout = q.p;
    d.kv_raw_fp16 = kv.p;
    d.kv_norm_w_fp16 = norm.p;
    d.kv_normed_out_fp16 = kv_out.p;
    d.win_ring_fp16 = direct ? ring.p : nullptr;
    d.cos_sin_cache = staged ? rows.p : table;
    d.token_to_seq = ids.p;  // every row has its own sequence and ring
    d.state_slots = ids.p;
    d.positions = pos.p;
    d.num_tokens = n;
    d.num_q_heads = kHeads;
    d.head_dim = kD;
    d.win_ring_len = kRing;
    d.max_position = kMaxPos;
    d.norm_eps = 1e-20f;
    d.direct_ring_write = direct;
    d.rope_row_per_token = staged;
    OK(onecat_attn_mla_ring_prep_fp16(&d, stream));
  }
  void combine(int n, bool staged, int shards, uint16_t* out) {
    OnecatMlaDcpCombineDesc d{};
    d.out_partials_fp16 = part.p;
    d.lse_partials_fp32 = reinterpret_cast<const float*>(part.p + size_t(n) * kHeads * kD);
    d.attn_sink_fp32 = sink.p;
    d.cos_sin_cache = staged ? rows.p : table;
    d.positions = staged ? ids.p : pos.p;
    d.out_fp16 = out;
    d.peer_stride_bytes = int64_t(n) * (kHeads * kD * 2 + kHeads * 4);
    d.num_tokens = n;
    d.num_q_heads = kHeads;
    d.head_dim = kD;
    d.num_shards = shards;
    d.max_position = kMaxPos;
    d.group2_layout = 1;
    d.out_group_stride_tokens = n;
    OK(onecat_attn_mla_dcp_combine_invrope(&d, stream));
  }
  void step(int n, bool staged) {
    if (staged) gather(n);
    ring_prep(n, staged, n <= 16);
    OnecatRopeTailDesc t{};
    t.x_inout = tail.p;
    t.cos_sin_cache = staged ? rows.p : table;
    t.positions = staged ? ids.p : pos.p;
    t.num_tokens = n;
    t.num_heads = kHeads;
    t.head_dim = 128;
    t.max_position = kMaxPos;
    OK(onecat_rope_apply_tail64_fp16(&t, stream));
    combine(n, staged, 1, comb1.p);
    combine(n, staged, kShards, comb4.p);
  }
  Out read(int n) {
    CK(cudaStreamSynchronize(cs));
    const size_t o = size_t(n) * kHeads * kD;
    return {q.get(o), kv_out.get(size_t(n) * kD), ring.get(ring.n), tail.get(size_t(n) * kHeads * 128), comb1.get(o), comb4.get(o)};
  }
};

std::vector<int32_t> positions(int n, int kind) {
  std::vector<int32_t> p(n);
  const int32_t base = static_cast<int32_t>(g_rng() % (kMaxPos - kMaxRows));
  for (int i = 0; i < n; ++i) {
    p[i] = kind == 0 ? base + i : static_cast<int32_t>(g_rng() % kMaxPos);  // one chat's verify rows | several chats
  }
  if (kind == 2) {  // edges: both clamps, both table ends
    const int32_t edge[] = {-1, kMaxPos, 0, kMaxPos - 1, -7, kMaxPos + 99};
    for (int i = 0; i < n; ++i) p[i] = edge[(i + n) % 6];
  }
  return p;
}

void report(bool ok, const char* what, int n, int kind) {
  std::printf("[%s] %s, %d rows, positions %s\n", ok ? " OK " : "FAIL", what, n,
              kind == 0 ? "consecutive" : kind == 1 ? "random" : "at the edges");
  g_fail += !ok;
}

double step_us(Rig& r, int n, bool staged) {
  std::vector<double> t;
  for (int i = 0; i < 60; ++i) {
    CK(cudaStreamSynchronize(r.cs));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, r.cs));
    for (int k = 0; k < 2 && staged; ++k) r.gather(n);  // two tables
    for (int l = 0; l < kLayers; ++l) {
      r.ring_prep(n, staged, true);
      r.combine(n, staged, 1, r.comb1.p);
    }
    CK(cudaEventRecord(b, r.cs));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    if (i >= 10) t.push_back(ms * 1e3);
  }
  std::nth_element(t.begin(), t.begin() + t.size() / 2, t.end());
  return t[t.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  const int device = argc > 1 ? std::atoi(argv[1]) : 0;
  CK(cudaSetDevice(device));
  Rig r;
  OK(onecat_session_create(device, &r.sess));
  r.stream = onecat_session_compute_stream(r.sess);
  r.cs = reinterpret_cast<cudaStream_t>(r.stream);
  CK(cudaHostAlloc(reinterpret_cast<void**>(&r.host), size_t(kMaxPos) * 256, cudaHostAllocMapped));
  CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&r.table), r.host, 0));

  std::vector<int32_t> ids(kMaxRows);
  for (int i = 0; i < kMaxRows; ++i) ids[i] = i;
  r.ids.put(ids);
  std::vector<float> sink(kHeads);
  for (auto& x : sink) x = static_cast<float>(g_rng() % 1000) * 1e-3f;
  r.sink.put(sink);
  r.h_q = random_half(r.q.n);
  r.h_kv = random_half(r.kv.n);
  r.h_tail = random_half(r.tail.n);
  r.norm.put(random_half(kD));

  for (const bool compressed : {false, true}) {
    OK(onecat_rope_init_cache(r.table, kMaxPos, compressed, r.stream));
    CK(cudaStreamSynchronize(r.cs));
    for (const int n : {1, 2, 3, 4, 5, 6, 10, 15, 16, 17, 64}) {
      // Partials of four shards: [n, heads, 512] FP16, then [n, heads] FP32 log-sum-exp.
      std::vector<uint16_t> part;
      for (int s = 0; s < kShards; ++s) {
        const auto o = random_half(size_t(n) * kHeads * kD);
        part.insert(part.end(), o.begin(), o.end());
        for (int i = 0; i < n * kHeads; ++i) {
          const float l = static_cast<float>(g_rng() % 4000) * 1e-3f;
          uint16_t w[2];
          std::memcpy(w, &l, 4);
          part.insert(part.end(), w, w + 2);
        }
      }
      r.part.put(part);

      cudaGraph_t graph;
      cudaGraphExec_t exec;
      r.pos.put(positions(n, 1));
      CK(cudaDeviceSynchronize());
      CK(cudaStreamBeginCapture(r.cs, cudaStreamCaptureModeThreadLocal));
      r.step(n, true);
      CK(cudaStreamEndCapture(r.cs, &graph));
      CK(cudaGraphInstantiate(&exec, graph, 0));

      for (const int kind : {0, 1, 2}) {
        const auto p = positions(n, kind);
        r.pos.put(p);
        r.reset();
        r.step(n, false);
        const Out want = r.read(n);
        r.reset();
        r.step(n, true);
        const Out eager = r.read(n);
        bool rows_ok = true;
        const auto got = r.rows.get(size_t(n) * 64);
        for (int i = 0; i < n; ++i) {
          const int64_t c = std::min(std::max(p[i], 0), kMaxPos - 1);
          rows_ok &= std::memcmp(got.data() + i * 64, r.host + c * 64, 256) == 0;
        }
        report(rows_ok, "gathered rows", n, kind);
        report(eager == want, "staged kernels", n, kind);
        CK(cudaMemset(r.rows.p, 0xFF, r.rows.n * 4));  // NaN rows: the replay must copy its own
        r.reset();
        CK(cudaGraphLaunch(exec, r.cs));
        report(r.read(n) == want, "graph replay", n, kind);
      }
      // Control: rows of other positions must change the outputs.
      r.pos.put(positions(n, 0));
      r.reset();
      r.step(n, false);
      const Out a = r.read(n);
      r.pos.put(positions(n, 0));
      r.reset();
      r.step(n, false);
      const Out b = r.read(n);
      report(!(a.q == b.q) && !(a.comb1 == b.comb1), "control (other positions differ)", n, 0);
      CK(cudaGraphExecDestroy(exec));
      CK(cudaGraphDestroy(graph));
    }
  }
  for (const int n : {1, 2, 3, 5}) {
    r.pos.put(positions(n, 1));
    const double host = step_us(r, n, false), card = step_us(r, n, true);
    std::printf("time: %d rows, %d layers of ring prep + combine: host table %.0f us, staged rows %.0f us\n", n, kLayers, host, card);
  }
  CK(cudaFreeHost(r.host));
  std::printf("%s\n", g_fail ? "FAILED" : "ALL PASS");
  return g_fail ? 1 : 0;
}
