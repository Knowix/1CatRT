// SPDX-License-Identifier: Apache-2.0
// CPU test of the tag-free wire of the hierarchical TP4 all-reduce (comm/nvlink_hier_bare.cuh).
// No GPU work: the per-thread protocol steps of the kernels run here as coroutines on four
// model cards. Every pushed word travels as two separate 32-bit stores that land in random
// order and at random times, threads run in random order, and each card starts its next call as
// soon as its own threads are done, so cards drift apart like the real streams do.
#define ONECAT_BARE_HD inline
#include "comm/nvlink_hier_bare.cuh"

#include <cuda_fp16.h>
#include <ucontext.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using namespace onecat::comm;

namespace {

int g_fail = 0;
#define EXPECT(c, ...)                        \
  do {                                        \
    if (!(c)) {                               \
      if (++g_fail <= 20) {                   \
        std::printf("FAIL %s:%d ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);             \
        std::printf("\n");                    \
      }                                       \
    }                                         \
  } while (0)

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 7;
  g_rng ^= g_rng << 17;
  return static_cast<uint32_t>(g_rng >> 16);
}
uint32_t rnd(uint32_t m) { return rnd() % m; }

float bf(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t fb(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }
float hf(uint32_t b) { return __half2float(__ushort_as_half(static_cast<unsigned short>(b))); }
uint16_t fh(float f) { return __half_as_ushort(__float2half_rn(f)); }

constexpr int kThreads = 128;
constexpr size_t kSlot = 4096;  // words per parity in the model
constexpr int kMaxBlocks = 8;

struct Store { uint32_t* p; uint32_t v; };
std::vector<Store> g_wire;      // stores on their way
long g_lost_at = -1, g_pushed = 0;  // drop the n-th pushed lane (negative control)

void land(size_t i) {
  *g_wire[i].p = g_wire[i].v;
  g_wire[i] = g_wire.back();
  g_wire.pop_back();
}

struct Model;
Model* g_model = nullptr;

struct Coro {
  ucontext_t ctx;
  std::vector<char> stack;
  bool done = true;
  bool ok = true;
};

struct Model {
  // Per card: three inboxes (in-pair A, in-pair B, cross), two parities, per-block counters.
  std::vector<uint64_t> box[4][3];
  uint32_t ctr[4][kMaxBlocks] = {};
  ucontext_t sched;
  Coro* cur = nullptr;
  bool dead = false;  // nothing can move any more: waits return false (the spin bound)
  Model() {
    for (auto& c : box) for (auto& b : c) b.assign(2 * kSlot, kBareEmpty64);
  }
};

struct HostM {
  void push(uint64_t* p, uint64_t w) const {
    auto* l = reinterpret_cast<uint32_t*>(p);
    for (int j = 0; j < 2; ++j) {
      if (g_pushed++ == g_lost_at) continue;
      g_wire.push_back({l + j, static_cast<uint32_t>(w >> (32 * j))});
    }
  }
  bool recv(uint64_t* p, uint64_t& w) const {
    for (;;) {
      std::memcpy(&w, p, 8);
      if (bare_full(w)) { *p = kBareEmpty64; return true; }
      if (g_model->dead) return false;
      swapcontext(&g_model->cur->ctx, &g_model->sched);
    }
  }
  uint64_t add2(uint64_t x, uint64_t y) const {
    return static_cast<uint64_t>(fb(bf(uint32_t(x)) + bf(uint32_t(y)))) |
           static_cast<uint64_t>(fb(bf(uint32_t(x >> 32)) + bf(uint32_t(y >> 32)))) << 32;
  }
  uint64_t addend(uint64_t w, uint32_t h) const {
    return static_cast<uint64_t>(fb(bf(uint32_t(w)) + hf(h & 0xFFFFu))) |
           static_cast<uint64_t>(fb(bf(uint32_t(w >> 32)) + hf(h >> 16))) << 32;
  }
  uint64_t sum4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) const {
    uint64_t r = 0;
    for (int j = 0; j < 4; ++j) {
      const int s = 16 * j;
      const float v = (hf(uint32_t(a >> s) & 0xFFFFu) + hf(uint32_t(b >> s) & 0xFFFFu)) +
                      (hf(uint32_t(c >> s) & 0xFFFFu) + hf(uint32_t(d >> s) & 0xFFFFu));
      r |= static_cast<uint64_t>(fh(v)) << s;
    }
    return r;
  }
};

struct Job {  // one thread of one launch
  BareArgs a;
  size_t base;
  int t, fmt;    // 0 = FP16, 1 = FP32, 2 = FP32 + addend
  bool alive;    // the block's counter was not dead when the launch started
  Coro* c;
};

void body(unsigned lo, unsigned hi) {
  Job* j = reinterpret_cast<Job*>((static_cast<uintptr_t>(hi) << 32) | lo);
  HostM m;
  bool ok = false;
  if (j->fmt == 0) {
    BareF16Thread x;
    x.load(j->a, j->t);
    if (j->alive) {
      x.push_raw(j->a, j->base, m);
      ok = x.relay(j->a, j->base, m) && x.finish(j->a, j->base, m) &&
           x.forward(j->a, j->base, m) && x.take(j->a, j->base, m);
    }
  } else {
    BareF32Thread x;
    if (j->fmt == 2) x.load<true>(j->a, j->t, m); else x.load<false>(j->a, j->t, m);
    if (j->alive) {
      x.push_raw(j->a, j->base, m);
      ok = x.pair_sum(j->a, j->base, m) && x.finish(j->a, j->base, m) &&
           x.take(j->a, j->base, m);
    }
  }
  j->c->ok = ok;
  j->c->done = true;
  swapcontext(&j->c->ctx, &g_model->sched);
}

uint32_t pattern(bool f32) {
  const uint32_t k = rnd(40);
  if (k == 0) return f32 ? kBareEmpty : 0xFFFFu;  // the reserved lane value
  if (k == 1) return f32 ? 0x80000000u : 0x8000u;
  if (k == 2) return f32 ? rnd(0x800000u) : rnd(0x400u);  // denormals
  if (k == 3) return f32 ? 0x7F800000u : 0x7C00u;
  return f32 ? (rnd() & 0x80000000u) | ((110u + rnd(20)) << 23) | rnd(0x800000u)
             : (rnd() & 0x8000u) | ((5u + rnd(20)) << 10) | rnd(0x400u);
}
bool is_nan(uint32_t b, bool f32) {
  return f32 ? (b & 0x7FFFFFFFu) > 0x7F800000u : (b & 0x7FFFu) > 0x7C00u;
}

struct Call {
  int count, fmt;
  bool inplace, shift;  // shift: buffers off 8-byte alignment
  std::vector<uint32_t> in[4], add[4];
};

// Runs the calls of one format class on all four cards; returns the number of wrong elements
// (values that are neither right nor NaN count twice as `stale`).
long run(const std::vector<Call>& calls, long* stale, bool* all_ok) {
  auto md = std::make_unique<Model>();
  g_model = md.get();
  g_wire.clear();
  g_pushed = 0;
  HostM host;
  long bad = 0;
  *stale = 0;
  *all_ok = true;
  struct Card {
    size_t call = 0;
    bool open = false;
    std::vector<Coro> co;
    std::vector<Job> job;
    std::vector<int> live;
    bool aborted = false;  // the abort word was set when the launch started
    std::vector<uint64_t> ibuf, obuf, abuf;
    char *ip = nullptr, *op = nullptr;
  } card[4];
  auto start = [&](int p) {
    Card& c = card[p];
    const Call& k = calls[c.call];
    const int es = k.fmt ? 4 : 2, off = k.shift ? es : 0;
    c.ibuf.assign(static_cast<size_t>(k.count) * es / 8 + 3, 0);
    c.obuf = c.ibuf;
    c.abuf.assign(static_cast<size_t>(k.count) / 4 + 2, 0);
    c.ip = reinterpret_cast<char*>(c.ibuf.data()) + off;
    c.op = k.inplace ? c.ip : reinterpret_cast<char*>(c.obuf.data()) + off;
    for (int i = 0; i < k.count; ++i) {
      std::memcpy(c.ip + i * es, &k.in[p][i], es);
      if (k.fmt == 2) std::memcpy(reinterpret_cast<char*>(c.abuf.data()) + i * 2, &k.add[p][i], 2);
    }
    const int blocks = hier_bare_blocks(k.count, k.fmt != 0, kThreads);
    const int n = blocks * kThreads;
    c.co.resize(n);
    c.job.resize(n);
    c.live.resize(n);
    for (int t = 0; t < n; ++t) {
      Job& j = c.job[t];
      const int b = t / kThreads;
      j = Job{};
      j.a.in = c.ip;
      j.a.out = c.op;
      j.a.add = c.abuf.data();
      j.a.pair0_mine = md->box[p][0].data();
      j.a.pair1_mine = md->box[p][1].data();
      j.a.cross_mine = md->box[p][2].data();
      j.a.pair0_peer = md->box[p ^ 1][0].data();
      j.a.pair1_peer = md->box[p ^ 1][1].data();
      j.a.cross_peer = md->box[p ^ 2][2].data();
      j.a.count = k.count;
      j.a.pos = p;
      j.a.al8 = ((reinterpret_cast<uintptr_t>(c.ip) | reinterpret_cast<uintptr_t>(c.op)) & 7u) == 0;
      j.base = (md->ctr[p][b] & 1u) * kSlot;
      j.t = t;
      j.fmt = k.fmt;
      j.alive = (md->ctr[p][b] & kBareDeadCtr) == 0;
      j.c = &c.co[t];
      if (c.co[t].stack.empty()) c.co[t].stack.resize(24 << 10);
      c.co[t].done = false;
      getcontext(&c.co[t].ctx);
      c.co[t].ctx.uc_stack.ss_sp = c.co[t].stack.data();
      c.co[t].ctx.uc_stack.ss_size = c.co[t].stack.size();
      c.co[t].ctx.uc_link = nullptr;
      const auto v = reinterpret_cast<uintptr_t>(&j);
      makecontext(&c.co[t].ctx, reinterpret_cast<void (*)()>(body), 2,
                  static_cast<unsigned>(v), static_cast<unsigned>(v >> 32));
      c.live[t] = t;
    }
    c.aborted = md->dead;
    c.open = true;
  };
  auto finish = [&](int p) {
    Card& c = card[p];
    const Call& k = calls[c.call];
    const bool f32 = k.fmt != 0;
    // End of the kernel: one failed thread, or an earlier abort, poisons and kills the block.
    for (size_t b = 0; b < c.job.size() / kThreads; ++b) {
      bool ok = !c.aborted;
      for (int t = 0; t < kThreads; ++t) ok = ok && c.co[b * kThreads + t].ok;
      for (int t = 0; t < kThreads && !ok; ++t) {
        const Job& j = c.job[b * kThreads + t];
        if (f32) {
          BareF32Thread x;
          x.load<false>(j.a, j.t, host);
          x.poison(j.a);
        } else {
          BareF16Thread x;
          x.load(j.a, j.t);
          x.poison(j.a);
        }
      }
      md->ctr[p][b] = bare_next(md->ctr[p][b], ok);
    }
    for (int i = 0; i < k.count; ++i) {
      uint32_t got = 0, want;
      std::memcpy(&got, c.op + i * (f32 ? 4 : 2), f32 ? 4 : 2);
      if (f32) {
        float x[4];
        for (int r = 0; r < 4; ++r) {
          x[r] = bf(k.in[r][i]);
          if (k.fmt == 2) x[r] += hf(k.add[r][i]);
        }
        want = fb((x[0] + x[1]) + (x[2] + x[3]));
      } else {
        want = fh((hf(k.in[0][i]) + hf(k.in[1][i])) + (hf(k.in[2][i]) + hf(k.in[3][i])));
      }
      const bool same = got == want || (is_nan(got, f32) && is_nan(want, f32));
      bad += !same;
      *stale += !same && !is_nan(got, f32);
    }
    for (auto& q : c.co) *all_ok = *all_ok && q.ok;
    c.open = false;
    ++c.call;
  };
  int idle = 0;
  for (;;) {
    bool any = false;
    for (int p = 0; p < 4; ++p) any = any || card[p].open || card[p].call < calls.size();
    if (!any) break;
    const int p = rnd(4);
    Card& c = card[p];
    bool moved = false;
    if (!c.open && c.call < calls.size()) { start(p); moved = true; }
    for (int q = 0; c.open && q < 64 && !c.live.empty(); ++q) {
      const size_t i = rnd(static_cast<uint32_t>(c.live.size()));
      Coro& co = c.co[c.live[i]];
      md->cur = &co;
      swapcontext(&md->sched, &co.ctx);
      if (co.done) { c.live[i] = c.live.back(); c.live.pop_back(); moved = true; }
    }
    if (c.open && c.live.empty()) { finish(p); moved = true; }
    for (uint32_t q = rnd(96); q > 0 && !g_wire.empty(); --q) {
      land(rnd(static_cast<uint32_t>(g_wire.size())));
      moved = true;
    }
    idle = (moved || !g_wire.empty()) ? 0 : idle + 1;
    if (idle > 20000) md->dead = true;
  }
  if (*all_ok) {  // every word was taken and its slot emptied again
    while (!g_wire.empty()) land(g_wire.size() - 1);
    for (auto& cd : md->box) for (auto& b : cd) for (uint64_t w : b) EXPECT(w == kBareEmpty64, "slot not empty");
  }
  return bad;
}

std::vector<Call> make_calls(int n, bool f32, int max_count) {
  std::vector<Call> v(n);
  for (auto& k : v) {
    k.fmt = f32 ? 1 + static_cast<int>(rnd(2)) : 0;
    k.count = rnd(4) == 0 ? 1 + static_cast<int>(rnd(40)) : 1 + static_cast<int>(rnd(max_count));
    k.inplace = rnd(2);
    k.shift = rnd(4) == 0;
    for (int r = 0; r < 4; ++r) {
      k.in[r].resize(k.count);
      for (auto& b : k.in[r]) b = pattern(f32);
      k.add[r].resize(k.count);
      for (auto& b : k.add[r]) b = pattern(false);
    }
  }
  return v;
}

void test_codec() {
  for (int i = 0; i < 2000000; ++i) {
    uint64_t w = (static_cast<uint64_t>(rnd()) << 32) | rnd();
    if (i % 3 == 0) w |= 0xFFFFFFFFull;
    if (i % 5 == 0) w |= 0xFFFFFFFFull << 32;
    const uint64_t f = bare_fix(w);
    EXPECT(bare_full(f), "fixed word looks empty");
    for (int j = 0; j < 2; ++j) {
      const uint32_t a = static_cast<uint32_t>(w >> (32 * j)), b = static_cast<uint32_t>(f >> (32 * j));
      if (a != kBareEmpty) { EXPECT(a == b, "payload changed %08x %08x", a, b); continue; }
      EXPECT(is_nan(b, true) && is_nan(b >> 16, false) && is_nan(b & 0xFFFFu, false),
             "reserved lane is no longer a NaN: %08x", b);
    }
  }
  EXPECT(!bare_full(kBareEmpty64) && !bare_full(0xFFFFFFFF00000000ull) && !bare_full(0xFFFFFFFFull),
         "half-empty word taken");
  std::printf("codec: 2,000,000 words checked\n");
}

void test_plan() {
  for (size_t b = 2; b <= kHierArMultiRowMaxBytes + 4096; b += 2) {
    for (int f32 = 0; f32 < 2; ++f32) {
      if (f32 && b % 4) continue;
      size_t ch = 0;
      const int n = hier_bare_plan(b, f32, &ch);
      EXPECT((n > 0) == (b <= kHierArMultiRowMaxBytes), "plan %zu f32 %d -> %d", b, f32, n);
      if (n <= 0) continue;
      size_t sum = 0;
      for (int i = 0; i < n; ++i) {
        const size_t len = hier_chunk_len(b, ch, n, i);
        sum += len;
        const size_t el = len / (f32 ? 4 : 2);
        const size_t cross = f32 ? len / 2 + 256 : len * 3 / 4 + 768;
        EXPECT(len > 0 && len <= (f32 ? kHierBareF32Bytes : kHierBareF16Bytes), "len %zu", len);
        EXPECT(cross <= 41984, "cross burst %zu for %zu", cross, len);
        EXPECT(hier_bare_blocks(el, f32, kThreads) <= 64, "blocks for %zu", len);
        const size_t units = f32 ? (el + 1) / 2 : (el + 3) / 4;
        EXPECT(static_cast<size_t>(hier_bare_blocks(el, f32, kThreads)) * kThreads * (f32 ? 2 : 4) >=
                   units, "grid too small for %zu", len);
      }
      EXPECT(sum == b, "chunks of %zu add up to %zu", b, sum);
    }
  }
  EXPECT(hier_bare_plan(81920, true, nullptr) == 1, "4 FP32 rows in one launch");
  EXPECT(hier_bare_plan(51200, false, nullptr) == 1, "5 FP16 rows in one launch");
  std::printf("plan: every size up to %zu B checked\n", kHierArMultiRowMaxBytes);
}

}  // namespace

// Optional argument: rounds of the model test (each: 24 calls); the lost-store runs scale too.
int main(int argc, char** argv) {
  const int rounds = argc > 1 ? std::max(1, std::atoi(argv[1])) : 5, lost = 4 * rounds;
  test_codec();
  test_plan();
  long calls = 0, bad = 0;
  for (int round = 0; round < rounds; ++round) {
    for (int f32 = 0; f32 < 2; ++f32) {
      const auto v = make_calls(12, f32, f32 ? 1100 : 3000);
      long stale = 0;
      bool ok = false;
      bad += run(v, &stale, &ok);
      EXPECT(ok, "a wait never ended (f32 %d round %d)", f32, round);
      calls += static_cast<long>(v.size());
    }
  }
  EXPECT(bad == 0, "%ld wrong elements", bad);
  std::printf("model: %ld calls on 4 cards, %ld wrong elements\n", calls, bad);
  // Negative control: one lost 32-bit store must end as a timeout, never as a wrong number.
  long timeouts = 0;
  for (int i = 0; i < lost; ++i) {
    const auto v = make_calls(3, i & 1, 600);
    long stale = 0;
    bool ok = true;
    g_lost_at = rnd(40);
    run(v, &stale, &ok);
    g_lost_at = -1;
    timeouts += !ok;
    EXPECT(stale == 0, "lost store gave %ld wrong numbers", stale);
  }
  EXPECT(timeouts * 5 >= lost * 4, "only %ld of %d lost stores were noticed", timeouts, lost);
  std::printf("lost store: %ld of %d runs timed out\n", timeouts, lost);
  std::printf("test_hier_bare: %s\n", g_fail ? "FAIL" : "PASS");
  return g_fail ? 1 : 0;
}
