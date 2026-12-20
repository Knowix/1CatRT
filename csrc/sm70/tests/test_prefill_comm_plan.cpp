// SPDX-License-Identifier: Apache-2.0
// CPU-only CTest for the pipelined pair-first TP4 prefill collectives
// (comm/nvlink_prefill_bulk.cuh). It runs THE SAME protocol code the GPU kernel
// runs (pc_run_block) on CPU threads: 4 ranks x `slots` blocks, real shared
// inboxes, flags with release/acquire, acks, parities, rounds, per-block
// counters, and checks every output byte against the flat semantics:
//   all_gather / all_to_all: the moved bytes;
//   all_reduce: a literal re-implementation of the flat RS+AG kernels' per-element
//   arithmetic (p2p_allreduce_rs_ag_fp32/fp16_kernel), bit for bit.
// Also: wire bytes per link class, the size rule, the env parsers, a negative
// control (pair-first rounding order differs from flat), and the abort path.
#define PC_PROTOCOL_ONLY 1
#include "comm/nvlink_prefill_bulk.cuh"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace onecat::comm {  // lib1cat_sm70 (pure host functions)
bool prefill_comm_fits(int op, uint64_t n, size_t elem_bytes) noexcept;
bool pc_parse_ops(const std::string& s, uint32_t* ops) noexcept;
bool pc_parse_piece(const std::string& s, size_t* piece) noexcept;
bool pc_parse_slots(const std::string& s, size_t piece, int32_t* slots) noexcept;
bool pc_parse_max_bytes(const std::string& s, size_t* max_bytes) noexcept;
}  // namespace onecat::comm

using namespace onecat::comm;

static int g_fail = 0;
#define EXPECT(c, ...)                                   \
  do {                                                   \
    if (!(c)) {                                          \
      ++g_fail;                                          \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__);   \
      std::printf(__VA_ARGS__);                          \
      std::printf("\n");                                 \
    }                                                    \
  } while (0)

// ---- IEEE half <-> float (bit exact, RN-even) ----
static float h2f(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  uint32_t f;
  if (e == 0) {
    if (m == 0) {
      f = s;
    } else {  // subnormal
      int sh = 0;
      uint32_t mm = m;
      while (!(mm & 0x400u)) { mm <<= 1; ++sh; }
      f = s | ((127 - 15 - sh + 1) << 23) | ((mm & 0x3FFu) << 13);
    }
  } else if (e == 31) {
    f = s | 0x7F800000u | (m << 13);
  } else {
    f = s | ((e + 127 - 15) << 23) | (m << 13);
  }
  float r;
  std::memcpy(&r, &f, 4);
  return r;
}
static uint16_t f2h_rn(float x) {
  uint32_t f;
  std::memcpy(&f, &x, 4);
  const uint32_t s = (f >> 16) & 0x8000u;
  const uint32_t a = f & 0x7FFFFFFFu;
  if (a >= 0x7F800000u) return static_cast<uint16_t>(s | 0x7C00u | (a > 0x7F800000u ? 0x200u : 0u));
  if (a >= 0x477FF000u) return static_cast<uint16_t>(s | 0x7C00u);  // rounds to inf
  if (a < 0x38800000u) {  // subnormal half or zero: value = a_float; half ulp = 2^-24
    float v;
    uint32_t au = a;
    std::memcpy(&v, &au, 4);
    const float q = v * 16777216.0f;  // exact scale by 2^24
    const float r = std::nearbyint(q);  // RN-even (default rounding mode)
    return static_cast<uint16_t>(s | static_cast<uint32_t>(r));
  }
  const uint32_t e = (a >> 23) - 127 + 15;
  const uint32_t m = a & 0x7FFFFFu;
  uint32_t h = (e << 10) | (m >> 13);
  const uint32_t rem = m & 0x1FFFu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
  return static_cast<uint16_t>(s | h);
}

// ---- CPU block context ----
struct Sim;
struct CpuCtx {
  Sim* sim;
  int rank;
  int tid() const { return 0; }
  int nthr() const { return 1; }
  void sync() const {}
  bool spin(const uint32_t* f, uint32_t tag, bool ge) const;
  bool wait_eq(const uint32_t* f, uint32_t tag) const { return spin(f, tag, false); }
  bool wait_ge(const uint32_t* f, uint32_t tag) const { return spin(f, tag, true); }
  bool aborted() const;
  void publish(uint32_t* f, uint32_t v) const {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    __atomic_store_n(f, v, __ATOMIC_RELEASE);
  }
  void copy(uint8_t* dr, uint8_t* dl, const uint8_t* s, size_t n, bool) const;
  void fill_ff(uint8_t* d, size_t n) const { std::memset(d, 0xFF, n); }
  float ldf32(const uint8_t* p, size_t i, bool) const {
    float v;
    std::memcpy(&v, p + 4 * i, 4);
    return v;
  }
  float ldf16(const uint8_t* p, size_t i, bool) const {
    uint16_t h;
    std::memcpy(&h, p + 2 * i, 2);
    return h2f(h);
  }
  void stf32(uint8_t* p, size_t i, float v) const { std::memcpy(p + 4 * i, &v, 4); }
  void stf16_rn(uint8_t* p, size_t i, float v) const {
    const uint16_t h = f2h_rn(v);
    std::memcpy(p + 2 * i, &h, 2);
  }
  float add(float x, float y) const {
    volatile float r = x + y;  // one IEEE single add (SSE), never fused
    return r;
  }
  uint32_t load_ctr(const uint32_t* c) const { return __atomic_load_n(c, __ATOMIC_ACQUIRE); }
  void store_ctr(uint32_t* c, uint32_t v) const { __atomic_store_n(c, v, __ATOMIC_RELEASE); }
};

struct RankMem {
  std::vector<uint8_t> a, b, scratch;  // inboxes
  std::vector<uint32_t> ack, last, ctr;
};

struct Sim {
  int pos[4];  // rank -> position
  int piece = 32768;
  std::atomic<uint32_t> abort{0};
  long long timeout_ms = 20000;
  RankMem m[4];
  // wire accounting: bytes written into a peer's in-pair inbox / cross inbox, per writer
  std::atomic<uint64_t> pair_bytes[4], cross_bytes[4], other_bytes[4];
  PcArgs args[4];

  explicit Sim(const int p[4], int pc, int slots = 0) : piece(pc) {
    for (int r = 0; r < 4; ++r) {
      pos[r] = p[r];
      m[r].a.assign(kPcInboxBytes, 0);
      m[r].b.assign(kPcInboxBytes, 0);
      m[r].scratch.assign(kPcRoundBytes, 0);
      m[r].ack.assign(kPcAckWords, 0);
      m[r].last.assign(kPcAckWords, 0);
      m[r].ctr.assign(kPcMaxSlots, 0);
      pair_bytes[r] = cross_bytes[r] = other_bytes[r] = 0;
    }
    int at[4];
    for (int r = 0; r < 4; ++r) at[pos[r]] = r;
    for (int r = 0; r < 4; ++r) {
      PcArgs a{};
      const int q = at[pos[r] ^ 1], x = at[pos[r] ^ 2], y = at[pos[r] ^ 3];
      a.a_data = m[r].a.data();
      a.a_flags = reinterpret_cast<const uint32_t*>(m[r].a.data() + kPcInboxDataBytes);
      a.b_data = m[r].b.data();
      a.b_flags = reinterpret_cast<const uint32_t*>(m[r].b.data() + kPcInboxDataBytes);
      a.q_a_data = m[q].a.data();
      a.q_a_flags = reinterpret_cast<uint32_t*>(m[q].a.data() + kPcInboxDataBytes);
      a.x_b_data = m[x].b.data();
      a.x_b_flags = reinterpret_cast<uint32_t*>(m[x].b.data() + kPcInboxDataBytes);
      a.ack_mine = m[r].ack.data();
      a.ack_q = m[q].ack.data();
      a.ack_x = m[x].ack.data();
      a.last = m[r].last.data();
      a.ctr = m[r].ctr.data();
      a.scratch = m[r].scratch.data();
      a.abort_flag = reinterpret_cast<uint32_t*>(&abort);
      a.rank = r;
      a.rank_q = q;
      a.rank_x = x;
      a.rank_y = y;
      a.piece = piece;
      a.slots = slots ? slots : static_cast<int32_t>(kPcRoundBytes / static_cast<size_t>(piece));
      args[r] = a;
    }
  }
  int owner_of(const uint8_t* p, bool* is_a) const {
    for (int r = 0; r < 4; ++r) {
      if (p >= m[r].a.data() && p < m[r].a.data() + m[r].a.size()) { *is_a = true; return r; }
      if (p >= m[r].b.data() && p < m[r].b.data() + m[r].b.size()) { *is_a = false; return r; }
    }
    return -1;
  }
  // Run one call on all ranks (skip_rank: that rank does not take part).
  void run(int op, uint64_t n, const std::vector<const void*>& in, const std::vector<void*>& out,
           int vec16, int skip_rank = -1) {
    std::vector<std::thread> th;
    for (int r = 0; r < 4; ++r) {
      if (r == skip_rank) continue;
      PcArgs a = args[r];
      a.in = in[r];
      a.out = out[r];
      a.n = n;
      a.op = op;
      a.vec16 = vec16;
      for (int b = 0; b < a.slots; ++b) {
        th.emplace_back([this, a, b, r]() {
          CpuCtx c{this, r};
          pc_run_block(c, a, b);
        });
      }
    }
    for (auto& t : th) t.join();
  }
};

bool CpuCtx::spin(const uint32_t* f, uint32_t tag, bool ge) const {
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t k = 0;; ++k) {
    const uint32_t v = __atomic_load_n(f, __ATOMIC_ACQUIRE);
    if (ge ? (static_cast<int32_t>(v - tag) >= 0) : (v == tag)) return true;
    if ((k & 63u) == 63u) {
      if (sim->abort.load()) return false;
      if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(sim->timeout_ms)) {
        sim->abort.store(1);
        return false;
      }
      std::this_thread::yield();
    }
  }
}
bool CpuCtx::aborted() const { return sim->abort.load() != 0; }
void CpuCtx::copy(uint8_t* dr, uint8_t* dl, const uint8_t* s, size_t n, bool) const {
  if (dr) {
    bool is_a = false;
    const int o = sim->owner_of(dr, &is_a);
    const PcArgs& me = sim->args[rank];
    if (o == me.rank_q && is_a) {
      sim->pair_bytes[rank] += n;
    } else if (o == me.rank_x && !is_a) {
      sim->cross_bytes[rank] += n;
    } else {
      sim->other_bytes[rank] += n;  // must stay 0: never the diagonal, never own inbox
    }
    std::memcpy(dr, s, n);
  }
  if (dl) std::memcpy(dl, s, n);
}

// ---- Flat reference: literal per-element arithmetic of the RS+AG kernels ----
static void ref_ar_f32(const std::vector<std::vector<float>>& x, std::vector<float>& out) {
  const size_t n = x[0].size();
  out.assign(n, 0.0f);
  for (size_t i = 0; i < n; ++i) {
    volatile float acc = 0.0f;
    for (int p = 0; p < 4; ++p) acc = acc + x[p][i];
    out[i] = acc;
  }
}
// p2p_allreduce_rs_ag_fp16_kernel: VEC16 -> chunks of kMaxChunk halves, per chunk
// vec_count = chunk >> 3 uint4 (8 halves) start from unpack(x0); tail and the
// scalar (non-VEC16) path start from 0.0f; one __float2half_rn at the end.
static void ref_ar_f16(const std::vector<std::vector<uint16_t>>& x, bool vec16,
                       std::vector<uint16_t>& out) {
  const size_t n = x[0].size();
  out.assign(n, 0);
  const size_t W = 4;
  const size_t kMaxSliceVec = ((kPcFlatStageSlotBytes / 16) - 2) / W;
  const size_t kMaxSliceScalar = (kPcFlatStageSlotBytes / 2) / W;
  const size_t kMaxChunk = vec16 ? (kMaxSliceVec * W * 8) : (kMaxSliceScalar * W);
  for (size_t off = 0; off < n; off += kMaxChunk) {
    const size_t chunk = std::min(kMaxChunk, n - off);
    const size_t body = vec16 ? ((chunk >> 3) << 3) : 0;
    for (size_t k = 0; k < chunk; ++k) {
      const size_t i = off + k;
      volatile float acc;
      if (k < body) {
        acc = h2f(x[0][i]);
        for (int p = 1; p < 4; ++p) acc = acc + h2f(x[p][i]);
      } else {
        acc = 0.0f;
        for (int p = 0; p < 4; ++p) acc = acc + h2f(x[p][i]);
      }
      out[i] = f2h_rn(acc);
    }
  }
}

static uint32_t mix32(uint32_t v) {
  v ^= v >> 16; v *= 0x7feb352du; v ^= v >> 15; v *= 0x846ca68bu; v ^= v >> 16;
  return v;
}
static uint8_t gen_byte(int src, int dst, size_t b, uint32_t call) {
  return static_cast<uint8_t>(mix32(static_cast<uint32_t>(b) * 0x9E3779B1u ^
                                    mix32(call * 16u + static_cast<uint32_t>(src * 4 + dst) + 0x5151u)));
}

struct Stats { uint64_t calls = 0, bad = 0; };

static void run_copy(Sim& sim, bool a2a, size_t S, uint32_t call, int in_off, bool inplace,
                     Stats& st, bool print_bytes = false) {
  std::vector<std::vector<uint8_t>> inb(4), outb(4);
  std::vector<const void*> in(4);
  std::vector<void*> out(4);
  for (int r = 0; r < 4; ++r) {
    outb[r].assign(4 * S + 64, 0xA5);
    if (inplace) {
      uint8_t* dst = outb[r].data() + 16 + r * S;
      for (size_t b = 0; b < S; ++b) dst[b] = gen_byte(r, 0, b, call);
      in[r] = dst;
      out[r] = outb[r].data() + 16;
    } else {
      inb[r].assign((a2a ? 4 * S : S) + 64, 0);
      uint8_t* s = inb[r].data() + in_off;
      for (int d = 0; d < (a2a ? 4 : 1); ++d)
        for (size_t b = 0; b < S; ++b) s[d * S + b] = gen_byte(r, d, b, call);
      in[r] = s;
      out[r] = outb[r].data() + in_off;
    }
  }
  uint64_t pb0[4], cb0[4];
  for (int r = 0; r < 4; ++r) { pb0[r] = sim.pair_bytes[r]; cb0[r] = sim.cross_bytes[r]; }
  sim.run(a2a ? kPcAllToAll : kPcAllGather, S, in, out, 0);
  uint64_t bad = 0;
  for (int r = 0; r < 4; ++r) {
    const uint8_t* o = static_cast<const uint8_t*>(out[r]);
    for (int src = 0; src < 4; ++src)
      for (size_t b = 0; b < S; ++b)
        if (o[src * S + b] != gen_byte(src, a2a ? r : 0, b, call)) ++bad;
  }
  ++st.calls;
  st.bad += bad;
  EXPECT(bad == 0, "%s S=%zu off=%d inplace=%d piece=%d: %llu wrong bytes", a2a ? "a2a" : "ag", S,
         in_off, inplace ? 1 : 0, sim.piece, (unsigned long long)bad);
  for (int r = 0; r < 4; ++r) {
    const uint64_t pb = sim.pair_bytes[r] - pb0[r], cb = sim.cross_bytes[r] - cb0[r];
    EXPECT(pb == 2 * S, "%s rank %d in-pair bytes %llu != 2S", a2a ? "a2a" : "ag", r,
           (unsigned long long)pb);
    EXPECT(cb == (a2a ? 2 : 1) * S, "%s rank %d cross bytes %llu", a2a ? "a2a" : "ag", r,
           (unsigned long long)cb);
    if (print_bytes && r == 0)
      std::printf("  wire %-3s S=%zu: per rank in-pair %llu B (%.2f S), cross %llu B (%.2f S)\n",
                  a2a ? "a2a" : "ag", S, (unsigned long long)pb, double(pb) / double(S),
                  (unsigned long long)cb, double(cb) / double(S));
  }
}

static float rnd_f32(std::mt19937& g, size_t i) {
  const uint32_t k = g();
  if ((k & 1023u) == 3u) return -0.0f;
  if ((k & 1023u) == 5u) return 0.0f;
  if ((k & 1023u) == 7u) return 1.0e-40f * static_cast<float>((k >> 12) & 255u);  // subnormal
  const float mag = std::ldexp(1.0f, static_cast<int>((k >> 10) % 40u) - 20);
  return ((k >> 9) & 1u ? -1.0f : 1.0f) * mag * (1.0f + static_cast<float>((k >> 16) & 0xFFFFu) / 65536.0f) +
         static_cast<float>(i & 3u) * 1e-7f;
}
static uint16_t rnd_f16(std::mt19937& g) {
  const uint32_t k = g();
  if ((k & 255u) == 3u) return 0x8000u;  // -0
  if ((k & 255u) == 5u) return 0x0000u;
  if ((k & 255u) == 7u) return static_cast<uint16_t>((k >> 8) & 0x83FFu);  // subnormal
  uint16_t h = static_cast<uint16_t>(k >> 8);
  if (((h >> 10) & 0x1Fu) == 0x1Fu) h &= 0xBFFFu;  // no inf/nan
  return h;
}

static void run_ar(Sim& sim, bool f16, size_t N, bool vec16, bool inplace, uint32_t seed,
                   Stats& st, bool print_bytes = false, bool neg_zero_block = false) {
  std::mt19937 g(seed);
  std::vector<std::vector<float>> xf(4);
  std::vector<std::vector<uint16_t>> xh(4);
  for (int r = 0; r < 4; ++r) {
    if (f16) {
      xh[r].resize(N);
      for (size_t i = 0; i < N; ++i) xh[r][i] = rnd_f16(g);
    } else {
      xf[r].resize(N);
      for (size_t i = 0; i < N; ++i) xf[r][i] = rnd_f32(g, i);
    }
  }
  if (neg_zero_block && f16) {  // all four -0 at body and tail positions: sign of zero depends on start
    for (size_t i : {size_t(0), size_t(1), N - 1, N - 2, N / 2}) for (int r = 0; r < 4; ++r) xh[r][i] = 0x8000u;
  }
  if (neg_zero_block && !f16) {
    for (size_t i : {size_t(0), N - 1, N / 2}) for (int r = 0; r < 4; ++r) xf[r][i] = -0.0f;
  }
  const size_t eb = f16 ? 2 : 4;
  std::vector<std::vector<uint8_t>> inb(4), outb(4);
  std::vector<const void*> in(4);
  std::vector<void*> out(4);
  for (int r = 0; r < 4; ++r) {
    inb[r].assign(N * eb + 64, 0);
    uint8_t* s = inb[r].data() + (vec16 ? 16 : 2);
    std::memcpy(s, f16 ? static_cast<const void*>(xh[r].data()) : static_cast<const void*>(xf[r].data()), N * eb);
    in[r] = s;
    if (inplace) {
      out[r] = s;
    } else {
      outb[r].assign(N * eb + 64, 0xA5);
      out[r] = outb[r].data() + (vec16 ? 16 : 2);
    }
  }
  uint64_t pb0[4], cb0[4];
  for (int r = 0; r < 4; ++r) { pb0[r] = sim.pair_bytes[r]; cb0[r] = sim.cross_bytes[r]; }
  sim.run(f16 ? kPcAllReduceF16 : kPcAllReduceF32, N, in, out, vec16 ? 1 : 0);
  uint64_t bad = 0;
  if (f16) {
    std::vector<uint16_t> ref;
    ref_ar_f16(xh, vec16, ref);
    for (int r = 0; r < 4; ++r) {
      const auto* o = static_cast<const uint8_t*>(out[r]);
      for (size_t i = 0; i < N; ++i) {
        uint16_t v;
        std::memcpy(&v, o + 2 * i, 2);
        if (v != ref[i]) ++bad;
      }
    }
  } else {
    std::vector<float> ref;
    ref_ar_f32(xf, ref);
    for (int r = 0; r < 4; ++r) {
      const auto* o = static_cast<const uint8_t*>(out[r]);
      for (size_t i = 0; i < N; ++i)
        if (std::memcmp(o + 4 * i, &ref[i], 4) != 0) ++bad;
    }
  }
  ++st.calls;
  st.bad += bad;
  EXPECT(bad == 0, "ar%s N=%zu vec16=%d inplace=%d piece=%d: %llu wrong elements", f16 ? "16" : "32",
         N, vec16 ? 1 : 0, inplace ? 1 : 0, sim.piece, (unsigned long long)bad);
  uint64_t pt = 0, ct = 0;
  for (int r = 0; r < 4; ++r) { pt += sim.pair_bytes[r] - pb0[r]; ct += sim.cross_bytes[r] - cb0[r]; }
  // per element: in-pair raw (2 x eb) + results (2 x eb); cross s01 (4) + result (eb)
  EXPECT(pt == N * eb * 4, "ar in-pair bytes %llu", (unsigned long long)pt);
  EXPECT(ct == N * (4 + eb), "ar cross bytes %llu", (unsigned long long)ct);
  if (print_bytes)
    std::printf("  wire ar%s N=%zu (B=%zu): all ranks in-pair %llu B (%.2f B), cross %llu B (%.2f B); "
                "pair-A switch uplink up %.2f B, down %.2f B\n",
                f16 ? "16" : "32", N, N * eb, (unsigned long long)pt, double(pt) / double(N * eb),
                (unsigned long long)ct, double(ct) / double(N * eb), f16 ? 2.0 : 1.0, 1.0);
}

int main() {
  const int ident[4] = {0, 1, 2, 3};
  const int perm[4] = {0, 2, 1, 3};  // pairs (rank0, rank2) and (rank1, rank3)

  // 1. Pure rules from the library.
  EXPECT(prefill_comm_fits(kPcAllGather, 65536, 1), "ag 64 KiB fits");
  EXPECT(!prefill_comm_fits(kPcAllGather, 65535, 1), "ag below min");
  EXPECT(!prefill_comm_fits(kPcAllGather, 20480, 1), "decode size stays flat");
  EXPECT(!prefill_comm_fits(kPcAllToAll, kPcMaxCallBytes + 1, 1), "a2a above max");
  EXPECT(!prefill_comm_fits(kPcAllReduceF32, 131072, 4), "ar at oneshot max stays flat");
  EXPECT(prefill_comm_fits(kPcAllReduceF32, 131073, 4), "ar above oneshot max");
  EXPECT(prefill_comm_fits(kPcAllReduceF16, 2621440, 2), "ar16 prefill chunk");
  EXPECT(!prefill_comm_fits(kPcAllReduceF16, 2621440, 4), "ar16 wrong elem bytes");
  EXPECT(!prefill_comm_fits(kPcAllReduceF32, (kPcMaxCallBytes / 4) + 1, 4), "ar above max");
  uint32_t ops = 0;
  size_t piece = 0;
  // bits: ag 1, a2a 2, ar16 4, ar32 8; "ar" = ar16 + ar32;
  // empty = all (the unchanged default: every op)
  EXPECT(pc_parse_ops("", &ops) && ops == 15u, "ops default");
  EXPECT(pc_parse_ops("ag,ar", &ops) && ops == 13u, "ops list");
  EXPECT(pc_parse_ops("ag,a2a,ar", &ops) && ops == 15u, "ops all named = default");
  EXPECT(pc_parse_ops("ar16", &ops) && ops == 4u, "ops ar16 only");
  EXPECT(pc_parse_ops("ar32", &ops) && ops == 8u, "ops ar32 only");
  EXPECT(pc_parse_ops("ag,a2a,ar32", &ops) && ops == 11u, "ops hybrid H1");
  EXPECT(pc_parse_ops("ar16,ar32", &ops) && ops == 12u, "ops ar16 + ar32 = ar");
  EXPECT(pc_parse_ops("ag,a2a", &ops) && ops == 3u, "ops hybrid H0");
  EXPECT(!pc_parse_ops("ag,xx", &ops), "ops bad");
  EXPECT(!pc_parse_ops("ar64", &ops) && !pc_parse_ops("AR32", &ops), "ops bad all_reduce token");
  EXPECT(!pc_parse_ops(",", &ops), "ops empty list item only");
  EXPECT(pc_parse_piece("", &piece) && piece == kPcPieceDefault, "piece default");
  EXPECT(pc_parse_piece("131072", &piece) && piece == 131072u, "piece max");
  EXPECT(!pc_parse_piece("262144", &piece) && !pc_parse_piece("20000", &piece), "piece bad");
  int32_t slots = 0;
  EXPECT(pc_parse_slots("", 32768, &slots) && slots == 32, "slots default");
  EXPECT(pc_parse_slots("2", 16384, &slots) && slots == 2, "slots 2");
  EXPECT(!pc_parse_slots("16", 131072, &slots), "slots x piece over 1 MiB");
  EXPECT(!pc_parse_slots("6", 16384, &slots) && !pc_parse_slots("1", 16384, &slots), "slots bad");
  size_t mb = 0;
  EXPECT(pc_parse_max_bytes("", &mb) && mb == kPcMaxCallBytes, "max default");
  EXPECT(pc_parse_max_bytes("262144", &mb) && mb == 262144u, "max set");
  EXPECT(!pc_parse_max_bytes("1000", &mb) && !pc_parse_max_bytes("134217728", &mb), "max bad");
  // FP16 start rule vs the literal flat chunk loop
  {
    uint64_t mism = 0;
    const size_t kc = (((kPcFlatStageSlotBytes / 16) - 2) / 4) * 4 * 8;
    for (uint64_t N : {uint64_t(131073), uint64_t(131080), uint64_t(2621440), uint64_t(kc + 13), uint64_t(2 * kc + 5)}) {
      for (uint64_t c0 = 0; c0 < N; c0 += kc) {
        const uint64_t chunk = std::min<uint64_t>(kc, N - c0);
        const uint64_t body = (chunk >> 3) << 3;
        for (uint64_t k : {uint64_t(0), body ? body - 1 : 0, body, chunk - 1}) {
          if (k >= chunk) continue;
          if (pc_f16_zero_start(c0 + k, N, true) != (k >= body)) ++mism;
        }
      }
      if (!pc_f16_zero_start(5, N, false)) ++mism;
    }
    EXPECT(mism == 0, "pc_f16_zero_start mismatches %llu", (unsigned long long)mism);
  }

  Stats st;
  // 2. Copy collectives, both position maps, every piece size; DeepSeek prefill sizes:
  //    Q all_gather 240 rows x 16,384 B, tail 32 rows; O+LSE all_to_all 240 x 16,448;
  //    indexer top-k pairs 512 x 4,096; Engram 512 x 12,800; plus odd sizes.
  uint32_t call = 1;
  for (int pm = 0; pm < 2; ++pm) {
    for (int pc : {16384, 32768, 65536, 131072}) {
      Sim sim(pm ? perm : ident, pc);
      const bool pr = pm == 0 && pc == 32768;
      run_copy(sim, false, 240 * 16384, call++, 16, false, st, pr);
      run_copy(sim, true, 240 * 16448, call++, 16, false, st, pr);
      run_copy(sim, false, 32 * 16384, call++, 16, false, st);
      run_copy(sim, true, 32 * 16448, call++, 16, false, st);
      run_copy(sim, false, 65536, call++, 1, false, st);              // unaligned bytes
      run_copy(sim, true, 65536 + 4, call++, 4, false, st);           // u32 path
      run_copy(sim, false, kPcRoundBytes + 48, call++, 16, false, st);  // 2 rounds, tiny second
      run_copy(sim, false, 512 * 12800, call++, 16, true, st);        // in place, 7 rounds
      if (pc == 32768) run_copy(sim, false, 512 * 4096, call++, 16, false, st);
    }
  }
  // 3. all_reduce, rank-order arithmetic, every piece size (identity positions only).
  for (int pc : {16384, 32768, 65536, 131072}) {
    Sim sim(ident, pc);
    const bool pr = pc == 32768;
    run_ar(sim, false, 512 * 5120, true, true, 11u + pc, st, pr, true);   // MoE combine, in place
    run_ar(sim, true, 512 * 5120, true, true, 12u + pc, st, pr, true);    // MLA out, in place
    run_ar(sim, false, 496 * 5120, true, false, 13u + pc, st);
    run_ar(sim, true, 131073, true, false, 14u + pc, st, false, true);    // body + tail
    run_ar(sim, true, 131081, false, false, 15u + pc, st, false, true);   // scalar path
    run_ar(sim, false, 131075, false, true, 16u + pc, st, false, true);
  }
  // 3b. Narrow windows (safety ramp settings): 2 and 4 slots of 16 KiB.
  for (int sl : {2, 4}) {
    Sim sim(perm, 16384, sl);
    run_copy(sim, false, 240 * 16384 + 16, call++, 16, false, st);
    run_copy(sim, true, 32 * 16448, call++, 16, false, st);
    Sim sim2(ident, 16384, sl);
    run_ar(sim2, false, 200003, true, false, 300u + sl, st, false, true);
    run_ar(sim2, true, 512 * 5120, true, true, 310u + sl, st, false, true);
  }
  {
    Sim sim(ident, 65536);  // FP16 beyond one flat chunk (two VEC16 chunks, tail in each)
    const size_t kc = (((kPcFlatStageSlotBytes / 16) - 2) / 4) * 4 * 8;
    run_ar(sim, true, kc + 21, true, false, 99u, st, false, true);
  }
  // 4. Mixed sequence on one group: counters, parities and the last-push acks
  //    across ops whose slot usage differs (all_reduce roles skip planes).
  {
    Sim sim(ident, 32768);
    std::mt19937 g(7);
    for (int k = 0; k < 48; ++k) {
      const int op = static_cast<int>(g() % 4u);
      if (op == 0) run_copy(sim, false, 65536 + 16 * (g() % 200000u), call++, 16, false, st);
      if (op == 1) run_copy(sim, true, 65536 + 16 * (g() % 100000u), call++, 16, false, st);
      if (op == 2) run_ar(sim, false, 131073 + (g() % 900000u), (g() & 1u) != 0, (g() & 2u) != 0, g(), st);
      if (op == 3) run_ar(sim, true, 131073 + (g() % 900000u), (g() & 1u) != 0, (g() & 2u) != 0, g(), st);
    }
    uint64_t other = 0;
    for (int r = 0; r < 4; ++r) other += sim.other_bytes[r];
    EXPECT(other == 0, "bytes written outside partner/cross inboxes: %llu", (unsigned long long)other);
  }
  std::printf("copy + reduce calls: %llu, wrong bytes/elements: %llu\n", (unsigned long long)st.calls,
              (unsigned long long)st.bad);

  // 5. Negative control: the pair-first rounding order (x0+x1)+(x2+x3) is NOT the
  //    flat order; the reference must tell them apart on the same data.
  {
    std::mt19937 g(5);
    size_t diff = 0;
    const size_t N = 1 << 16;
    for (size_t i = 0; i < N; ++i) {
      float x[4];
      for (float& v : x) v = rnd_f32(g, i);
      volatile float flat = 0.0f;
      for (float v : x) flat = flat + v;
      volatile float s01 = x[0] + x[1], s23 = x[2] + x[3];
      volatile float pf = s01 + s23;
      if (std::memcmp((const void*)&flat, (const void*)&pf, 4) != 0) ++diff;
    }
    std::printf("negative control: (x0+x1)+(x2+x3) differs from flat order on %zu of %zu elements\n", diff, N);
    EXPECT(diff > 0, "negative control did not detect a different summation order");
  }
  // 6. Abort: rank 3 skips one call; ranks 0-2 must time out, raise the abort word,
  //    and leave only 0xFF in every output byte; the next call on an aborted group
  //    fails at once.
  {
    Sim sim(ident, 65536);
    sim.timeout_ms = 300;
    const size_t S = 3 * 65536;
    std::vector<std::vector<uint8_t>> inb(4, std::vector<uint8_t>(S, 7)), outb(4, std::vector<uint8_t>(4 * S, 0));
    std::vector<const void*> in(4);
    std::vector<void*> out(4);
    for (int r = 0; r < 4; ++r) { in[r] = inb[r].data(); out[r] = outb[r].data(); }
    const auto t0 = std::chrono::steady_clock::now();
    sim.run(kPcAllGather, S, in, out, 0, 3);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    uint64_t not_ff = 0;
    for (int r = 0; r < 3; ++r) for (uint8_t v : outb[r]) not_ff += v != 0xFFu;
    std::printf("abort test: ranks 0-2 returned after %.2f s, abort=%u, non-0xFF output bytes %llu\n",
                sec, sim.abort.load(), (unsigned long long)not_ff);
    EXPECT(sim.abort.load() == 1u, "abort word not raised");
    EXPECT(not_ff == 0, "stale output after abort");
    EXPECT(sec < 5.0, "abort took too long");
    for (int r = 0; r < 4; ++r) std::fill(outb[r].begin(), outb[r].end(), 0);
    sim.run(kPcAllGather, 65536, in, out, 0);
    uint64_t nff2 = 0;
    for (int r = 0; r < 4; ++r) for (size_t i = 0; i < 4 * 65536; ++i) nff2 += outb[r][i] != 0xFFu;
    EXPECT(nff2 == 0, "call after abort not 0xFF (%llu)", (unsigned long long)nff2);
  }

  if (g_fail == 0) {
    std::printf("ALL OK (0 failures)\n");
    return 0;
  }
  std::printf("%d FAILURES\n", g_fail);
  return 1;
}
