// SPDX-License-Identifier: Apache-2.0
// Packed FP32 wire of the hierarchical TP4 all-reduce (ONECAT_HIER_TP4_F32PACK),
// CPU checks (no GPU):
//  1. 20M random and special 3 x 32-bit patterns through pack / unpack, bit exact.
//  2. Tags: both words carry the 16-bit tag, no payload bit reaches it, a receiver
//     refuses every other tag, and a one-word loss or a stale word is a timeout.
//  3. Launch plan for every size: switch off = the plan of the plain path; switch on
//     = in-cap launches whose bytes per link never exceed today's worst launch.
//  4. Protocol model on 4 virtual ranks, plain vs packed wire (and the fused FP16
//     add vs a separate add), words delivered in random order: equal bits. Lost and
//     stale words must end in NaN outputs.
//  5. Tag reuse over 200,000 irregular calls with the re-stamp rule.
//  6. Switch values, and the entry points of lib1cat_sm70 with the switch off.
#include "comm/nvlink_hier_f32pack.cuh"
#include "onecat/comm.h"
#include "onecat/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace onecat::comm {
// Internal symbols of lib1cat_sm70.
bool hier_tp4_call_fits(size_t count, OnecatDtype dtype) noexcept;
int hier_tp4_f32pack_state(OnecatComm comm);
OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t count, OnecatDtype dtype, OnecatStream stream);
}  // namespace onecat::comm

namespace {

using namespace onecat::comm;

constexpr int kThreads = 128;
constexpr int kMaxBlocks = 64;
constexpr int kPlane = 2 * kMaxBlocks * kThreads;
constexpr uint32_t kStampMask = 0x3FFEu;
constexpr uint32_t kNan = 0x7FC00000u;

int g_fail = 0;

void report(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? " OK " : "FAIL", what);
  g_fail += !ok;
}

struct Rng {  // xorshift64*
  uint64_t s;
  uint64_t next() {
    s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
  }
  uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
  uint32_t below(uint32_t m) { return u32() % m; }
};

float as_f(uint32_t b) { float f; std::memcpy(&f, &b, 4); return f; }
uint32_t as_u(float f) { uint32_t b; std::memcpy(&b, &f, 4); return b; }

// FP32 add with one NaN for every NaN result, as the GPU has it; x86 keeps the payload of
// one operand, and which one is the compiler's choice.
float fadd(float a, float b) {
  const float v = a + b;
  return v != v ? as_f(0x7FFFFFFFu) : v;
}

float h2f(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t e = (h >> 10) & 31u, m = h & 1023u;
  if (e == 31u) return as_f(sign | 0x7F800000u | (m << 13));
  if (e != 0u) return as_f(sign | ((e + 112u) << 23) | (m << 13));
  const float v = static_cast<float>(m) * 5.9604644775390625e-8f;  // m * 2^-24
  return sign ? -v : v;
}

bool take(uint64_t w, uint32_t tag) { return (w >> 48) == (tag & 0xFFFFu); }  // receiver rule

// ---------------------------------------------------------------- 1. round trip
void test_round_trip() {
  static const uint32_t special[] = {0u, 0x80000000u, 1u, 0x807FFFFFu, 0x00800000u, 0x3F800000u,
                                     0x7F7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                                     0x7F800001u, 0xFFFFFFFFu, 0x0000FFFFu, 0xFFFF0000u};
  constexpr uint32_t ns = sizeof(special) / sizeof(special[0]);
  long bad = 0, n = 0;
  auto one = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t tag) {
    uint32_t o[3];
    const uint64_t w0 = hier_f32p_w0(a, b, tag), w1 = hier_f32p_w1(b, c, tag);
    hier_f32p_unpack(w0, w1, o);
    bad += o[0] != a || o[1] != b || o[2] != c || !take(w0, tag) || !take(w1, tag);
    ++n;
  };
  for (uint32_t i = 0; i < ns * ns * ns; ++i)
    one(special[i % ns], special[i / ns % ns], special[i / ns / ns], i * 7919u);
  const long nspecial = n;
  Rng g{0x1CA7F32Bu};
  for (long i = 0; i < 20000000; ++i) {
    const uint64_t r = g.next(), q = g.next();
    one(static_cast<uint32_t>(r), static_cast<uint32_t>(r >> 32), static_cast<uint32_t>(q),
        static_cast<uint32_t>(q >> 32));
  }
  char what[200];
  std::snprintf(what, sizeof what, "round trip: %ld special + %ld random patterns, %ld not bit exact",
                nspecial, n - nspecial, bad);
  report(bad == 0 && n - nspecial == 20000000, what);
}

// ---------------------------------------------------------------- 2. tags
void test_tag_words() {
  long leak = 0, wrong = 0;
  for (uint32_t t = 0; t < 65536; ++t) {
    leak += hier_f32p_w0(0xFFFFFFFFu, 0xFFFFFFFFu, t) >> 48 != t;
    leak += hier_f32p_w1(0xFFFFFFFFu, 0xFFFFFFFFu, t) >> 48 != t;
    leak += hier_f32p_w0(0u, 0u, t | 0xABCD0000u) != static_cast<uint64_t>(t) << 48;
    leak += hier_f32p_w1(0u, 0u, t | 0xABCD0000u) != static_cast<uint64_t>(t) << 48;
    for (uint32_t d = 1; d <= 16386; d += (d < 64 ? 1 : 257))  // any age a stale word can have
      wrong += take(hier_f32p_w0(d, t, t - d), t) + take(hier_f32p_w1(d, t, t - d), t);
  }
  char what[200];
  std::snprintf(what, sizeof what, "tags: %ld payload / tag overlaps, %ld older words accepted", leak,
                wrong);
  report(leak == 0 && wrong == 0, what);
  // One flipped payload bit must show up in exactly one value (the compare can fail).
  long missed = 0;
  Rng g{77u};
  for (int bit = 0; bit < 96; ++bit) {
    const uint32_t v[3] = {g.u32(), g.u32(), g.u32()};
    uint64_t w[2] = {hier_f32p_w0(v[0], v[1], 5u), hier_f32p_w1(v[1], v[2], 5u)};
    w[bit / 48] ^= 1ull << (bit % 48);
    uint32_t o[3];
    hier_f32p_unpack(w[0], w[1], o);
    const uint32_t d[3] = {o[0] ^ v[0], o[1] ^ v[1], o[2] ^ v[2]};
    missed += d[bit / 32] != 1u << (bit % 32) || (d[0] | d[1] | d[2]) != d[bit / 32];
  }
  std::snprintf(what, sizeof what, "negative control: 96 single-bit wire errors, %ld not seen", missed);
  report(missed == 0, what);
}

// ---------------------------------------------------------------- 3. launch plan, wire bytes
struct Wire { long cross, pair, cross_stamp, pair_stamp; int blocks; };

// Bytes per direction and link of one launch of `n` FP32 values, `words` words per unit.
Wire wire_of(size_t n, long words) {
  const long units = static_cast<long>((n + 2) / 3);
  long own[2] = {0, 0};
  const long full = units / 64;
  own[0] = full * 32 + std::min(units % 64, 32L);
  own[1] = full * 32 + std::max(units % 64 - 32, 0L);
  const int npairs = static_cast<int>(((units + 31) / 32 + 1) / 2);
  const int blocks = (npairs * 32 + kThreads - 1) / kThreads;
  const long w = words * 8, slots = static_cast<long>(blocks) * kThreads;
  return Wire{std::max(own[0], own[1]) * w, units * w, slots * w, 2 * slots * w, blocks};
}

void test_plan() {
  Wire old_max{0, 0, 0, 0, 0}, new_max = old_max;
  auto grow = [](Wire& m, const Wire& w) {
    m.cross = std::max(m.cross, w.cross);
    m.pair = std::max(m.pair, w.pair);
    m.cross_stamp = std::max(m.cross_stamp, w.cross_stamp);
    m.pair_stamp = std::max(m.pair_stamp, w.pair_stamp);
    m.blocks = std::max(m.blocks, w.blocks);
  };
  long off_diff = 0, bad = 0, more = 0, sizes = 0;
  for (size_t b = 2; b <= kHierArMultiRowMaxBytes + 4096; b += 2) {
    size_t c0 = 0, c1 = 0;
    const int32_t off = hier_ar_plan(b, false, &c0);
    // The plain path: one launch up to 40,960 B, else hier_chunk_plan.
    int32_t want = 1;
    c1 = b;
    if (b > 40960) {
      c1 = 0;
      want = hier_chunk_plan(b, 40960, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks, &c1);
    }
    off_diff += off != want || c0 != c1;
    if (b % 4 != 0) continue;
    const int32_t on = hier_ar_plan(b, true, &c1);
    bad += (on > 0) != (b <= kHierArMultiRowMaxBytes);
    if (on <= 0) continue;
    ++sizes;
    more += on > off;
    size_t sum = 0;
    for (int32_t i = 0; i < on; ++i) {
      const size_t len = hier_chunk_len(b, c1, on, i);
      bad += len == 0 || len > kHierF32PackArBytes || len % 4 != 0 || (i > 0 && c1 % 16 != 0);
      grow(new_max, wire_of(len / 4, 2));
      sum += len;
    }
    bad += sum != b;
    for (int32_t i = 0; i < off; ++i)
      grow(old_max, wire_of(hier_chunk_len(b, c0, off, i) / 4, 3));
  }
  char what[320];
  std::snprintf(what, sizeof what, "switch off: plan differs from the plain path at %ld sizes", off_diff);
  report(off_diff == 0, what);
  std::snprintf(what, sizeof what, "switch on: %ld FP32 sizes, %ld rule violations, %ld need more launches",
                sizes, bad, more);
  report(bad == 0 && more == 0, what);
  std::snprintf(what, sizeof what,
                "worst launch, bytes per link and direction, plain -> packed: cross %ld -> %ld, in-pair "
                "%ld -> %ld, re-stamp cross %ld -> %ld, in-pair %ld -> %ld, blocks %d -> %d",
                old_max.cross, new_max.cross, old_max.pair, new_max.pair, old_max.cross_stamp,
                new_max.cross_stamp, old_max.pair_stamp, new_max.pair_stamp, old_max.blocks,
                new_max.blocks);
  report(new_max.cross <= old_max.cross && new_max.pair <= old_max.pair &&
             new_max.cross_stamp <= old_max.cross_stamp && new_max.pair_stamp <= old_max.pair_stamp &&
             new_max.blocks <= kMaxBlocks, what);
  // 1..8 rows of 5,120 FP32: launches and cross bytes of the largest launch.
  static const int32_t want_on[8] = {1, 1, 1, 2, 2, 2, 3, 3}, want_off[8] = {1, 1, 2, 2, 3, 3, 4, 4};
  bool ok = true;
  for (int t = 1; t <= 8; ++t) {
    size_t c0 = 0, c1 = 0;
    const int32_t off = hier_ar_plan(20480u * t, false, &c0), on = hier_ar_plan(20480u * t, true, &c1);
    ok = ok && on == want_on[t - 1] && off == want_off[t - 1];
    std::printf("       %d rows %6d B: plain %d x %zu B (cross %ld B), packed %d x %zu B (cross %ld B)\n", t,
                20480 * t, off, c0, wire_of(c0 / 4, 3).cross, on, c1, wire_of(c1 / 4, 2).cross);
  }
  report(ok, "launches at 1..8 rows");
}

// ---------------------------------------------------------------- 4. protocol model
struct Net {  // one word class of the 4 ranks: L1, L2, L3 inboxes, 2 parities x 3 planes
  std::vector<uint64_t> box[4][3];
  Net() {
    for (auto& r : box) for (auto& b : r) b.assign(2u * 3u * kPlane, 0ull);
  }
};
struct Store { int rank, level; size_t at; uint64_t v; };

enum Fault { kNone, kLost, kStale };

// One call on 4 virtual ranks (position = rank). Words of a level arrive in random order.
// Returns false when a receiver timed out; that block's outputs are NaN on that rank.
bool model_call(Net& net, bool packed, uint32_t seq, int n, const std::vector<uint32_t> (&in)[4],
                const std::vector<uint16_t>* add, std::vector<uint32_t> (&out)[4], Rng& g, Fault fault) {
  const uint32_t tag = seq + 1u;
  const int nunits = (n + 2) / 3, words = packed ? 2 : 3;
  const size_t base = static_cast<size_t>(seq & 1u) * 3u * kPlane;
  std::vector<Store> q;
  auto owner = [](int u) { return (u >> 5) & 1; };
  auto push = [&](int rank, int level, int u, const uint32_t (&b)[3]) {
    uint64_t w[3];
    if (packed) {
      w[0] = hier_f32p_w0(b[0], b[1], tag);
      w[1] = hier_f32p_w1(b[1], b[2], tag);
    } else {
      for (int j = 0; j < 3; ++j) w[j] = b[j] | (static_cast<uint64_t>(tag) << 32);
    }
    for (int j = 0; j < words; ++j)
      q.push_back(Store{rank, level, base + static_cast<size_t>(j) * kPlane + static_cast<size_t>(u), w[j]});
  };
  auto deliver = [&](bool faulty) {
    for (size_t i = q.size(); i > 1; --i) std::swap(q[i - 1], q[g.below(static_cast<uint32_t>(i))]);
    if (faulty && fault == kLost) q.pop_back();
    if (faulty && fault == kStale) q.back().v = (q.back().v & 0xFFFFFFFFFFFFull) |
                                               (static_cast<uint64_t>((tag - 2u) & 0xFFFFu) << 48);
    for (const Store& s : q) net.box[s.rank][s.level][s.at] = s.v;
    q.clear();
  };
  auto recv = [&](int rank, int level, int u, uint32_t (&b)[3]) {
    uint64_t w[3];
    bool ok = true;
    for (int j = 0; j < words; ++j) {
      w[j] = net.box[rank][level][base + static_cast<size_t>(j) * kPlane + static_cast<size_t>(u)];
      ok = ok && (packed ? take(w[j], tag) : static_cast<uint32_t>(w[j] >> 32) == tag);
    }
    if (packed) hier_f32p_unpack(w[0], w[1], b);
    else for (int j = 0; j < 3; ++j) b[j] = static_cast<uint32_t>(w[j]);
    return ok;
  };
  auto load = [&](int r, int u, uint32_t (&b)[3]) {
    for (int j = 0; j < 3; ++j) {
      const int e = u * 3 + j;
      b[j] = e < n ? in[r][e] : 0u;
      if (add && e < n) b[j] = as_u(fadd(as_f(b[j]), h2f(add[r][e])));
    }
  };
  bool all = true;
  std::vector<char> dead[4];
  for (auto& d : dead) d.assign(static_cast<size_t>(nunits / 256 + 1), 0);  // per block
  auto fail = [&](int r, int u) { dead[r][u / 256] = 1; all = false; };
  uint32_t b[3];
  for (int r = 0; r < 4; ++r)
    for (int u = 0; u < nunits; ++u)
      if (owner(u) != (r & 1)) { load(r, u, b); push(r ^ 1, 0, u, b); }
  deliver(false);
  std::vector<float> part[4];
  for (int r = 0; r < 4; ++r) {
    part[r].assign(static_cast<size_t>(nunits) * 3, 0.0f);
    for (int u = 0; u < nunits; ++u) {
      if (owner(u) != (r & 1)) continue;
      uint32_t m[3], p[3], s[3];
      load(r, u, m);
      if (!recv(r, 0, u, p)) { fail(r, u); continue; }
      for (int j = 0; j < 3; ++j) {
        part[r][u * 3 + j] = fadd(as_f(m[j]), as_f(p[j]));
        s[j] = as_u(part[r][u * 3 + j]);
      }
      push(r ^ 2, 1, u, s);
    }
  }
  deliver(true);
  auto store = [&](int r, int u, const uint32_t (&v)[3]) {
    for (int j = 0; j < 3; ++j) if (u * 3 + j < n) out[r][u * 3 + j] = v[j];
  };
  for (int r = 0; r < 4; ++r)
    for (int u = 0; u < nunits; ++u) {
      if (owner(u) != (r & 1)) continue;
      uint32_t p[3], f[3];
      if (!recv(r, 1, u, p)) { fail(r, u); continue; }
      for (int j = 0; j < 3; ++j) f[j] = as_u(fadd(part[r][u * 3 + j], as_f(p[j])));
      store(r, u, f);
      push(r ^ 1, 2, u, f);
    }
  deliver(false);
  for (int r = 0; r < 4; ++r)
    for (int u = 0; u < nunits; ++u) {
      if (owner(u) == (r & 1)) continue;
      uint32_t f[3];
      if (!recv(r, 2, u, f)) { fail(r, u); continue; }
      store(r, u, f);
    }
  const uint32_t nan[3] = {kNan, kNan, kNan};
  for (int r = 0; r < 4; ++r)
    for (int u = 0; u < nunits; ++u) if (dead[r][u / 256]) store(r, u, nan);
  return all;
}

void test_protocol() {
  Net plain, packed, fused;
  Rng g{0xF32FACEu};
  long calls = 0, elems = 0, diff = 0, diff_add = 0, ranks = 0, timeouts = 0;
  auto fill = [&](std::vector<uint32_t> (&in)[4], std::vector<uint16_t>* add, int n) {
    for (int r = 0; r < 4; ++r) {
      in[r].resize(n);
      add[r].resize(n);
      for (int i = 0; i < n; ++i) {
        const uint32_t h = g.u32();
        in[r][i] = (h & 63u) == 0u ? h : ((h & 0x807FFFFFu) | ((117u + (h >> 7) % 14u) << 23));
        add[r][i] = static_cast<uint16_t>(g.u32());
      }
    }
  };
  for (int c = 0; c < 1500; ++c) {
    const uint32_t sel = g.below(4u);
    const int n = sel == 0 ? 1 + static_cast<int>(g.below(400u))
                           : (sel == 1 ? 5120 * (1 + static_cast<int>(g.below(3u)))
                                       : 1 + static_cast<int>(g.below(15360u)));
    std::vector<uint32_t> in[4], o0[4], o1[4], o2[4], o3[4], sum[4];
    std::vector<uint16_t> add[4];
    fill(in, add, n);
    for (int r = 0; r < 4; ++r) {
      o0[r].assign(n, 0u); o1[r] = o0[r]; o2[r] = o0[r]; o3[r] = o0[r];
      sum[r].resize(n);
      for (int i = 0; i < n; ++i) sum[r][i] = as_u(fadd(as_f(in[r][i]), h2f(add[r][i])));
    }
    const uint32_t s = static_cast<uint32_t>(c);
    bool ok = model_call(plain, false, 2 * s, n, in, nullptr, o0, g, kNone);
    ok = model_call(packed, true, s, n, in, nullptr, o1, g, kNone) && ok;
    ok = model_call(plain, false, 2 * s + 1, n, sum, nullptr, o2, g, kNone) && ok;
    ok = model_call(fused, true, s, n, in, add, o3, g, kNone) && ok;
    timeouts += !ok;
    for (int r = 0; r < 4; ++r) {
      diff += std::memcmp(o0[r].data(), o1[r].data(), static_cast<size_t>(n) * 4) != 0;
      diff_add += std::memcmp(o2[r].data(), o3[r].data(), static_cast<size_t>(n) * 4) != 0;
      ranks += std::memcmp(o1[0].data(), o1[r].data(), static_cast<size_t>(n) * 4) != 0;
    }
    ++calls;
    elems += n;
  }
  char what[260];
  std::snprintf(what, sizeof what,
                "protocol model: %ld calls (%ld values), packed vs plain %ld, fused add vs separate add "
                "%ld, rank vs rank %ld outputs differ, %ld timeouts",
                calls, elems, diff, diff_add, ranks, timeouts);
  report(diff == 0 && diff_add == 0 && ranks == 0 && timeouts == 0, what);
  // One lost or stale cross word: a receiver times out and its whole block is NaN; nothing
  // else than the right value or NaN is ever written.
  for (Fault f : {kLost, kStale}) {
    long returned = 0, wrong = 0, nans = 0;
    for (int c = 0; c < 200; ++c) {
      Net net;
      const int n = 1 + static_cast<int>(g.below(15360u));
      std::vector<uint32_t> in[4], want[4], out[4];
      std::vector<uint16_t> add[4];
      fill(in, add, n);
      for (int r = 0; r < 4; ++r) {
        for (int i = 0; i < n; ++i) if ((in[r][i] & 0x7F800000u) == 0x7F800000u) in[r][i] = 0u;
        want[r].assign(n, 0u);
        out[r].assign(n, 0x11111111u);
      }
      model_call(net, true, 0u, n, in, nullptr, want, g, kNone);
      model_call(net, true, 1u, n, in, nullptr, out, g, kNone);
      model_call(net, true, 2u, n, in, nullptr, out, g, kNone);
      for (auto& o : out) std::fill(o.begin(), o.end(), 0x11111111u);
      returned += model_call(net, true, 3u, n, in, nullptr, out, g, f);
      for (int r = 0; r < 4; ++r)
        for (int i = 0; i < n; ++i) {
          nans += out[r][i] == kNan;
          wrong += out[r][i] != kNan && out[r][i] != want[r][i];
        }
    }
    std::snprintf(what, sizeof what,
                  "%s cross word, 200 calls: %ld calls ended without a timeout, %ld NaN outputs, %ld "
                  "outputs neither right nor NaN",
                  f == kLost ? "lost" : "stale", returned, nans, wrong);
    report(returned == 0 && nans > 0 && wrong == 0, what);
  }
}

// ---------------------------------------------------------------- 5. tag reuse
long tag_model(const std::vector<int>& units, bool restamp, long* reads) {
  std::vector<uint32_t> ctr(kMaxBlocks, 0), slot(2u * kMaxBlocks * kThreads, 0);
  long alias = 0;
  for (int nunits : units) {
    const int blocks = (((nunits + 31) / 32 + 1) / 2 * 32 + kThreads - 1) / kThreads;
    for (int b = 0; b < blocks; ++b) {
      const uint32_t seq = ctr[b], tag = seq + 1;
      const bool stamp = restamp && (seq & kStampMask) == 0u;
      for (int t = 0; t < kThreads; ++t) {
        const int g = b * kThreads + t, u = ((g >> 5) << 6) | (g & 31);  // owner bit 0
        uint32_t& w = slot[(seq & 1u) * kMaxBlocks * kThreads + static_cast<uint32_t>(g)];
        if (u < nunits) {
          alias += (w & 0xFFFFu) == (tag & 0xFFFFu);
          ++*reads;
          w = tag;
        } else if (stamp) {
          w = tag;
        }
      }
      ctr[b] = seq + 1;
    }
  }
  return alias;
}

void test_tag_reuse() {
  std::vector<int> units;
  Rng g{4242u};
  for (int i = 0; i < 200000; ++i) {
    const size_t bytes = 4u * (1u + g.below(static_cast<uint32_t>(kHierArMultiRowMaxBytes / 4)));
    size_t c = 0;
    const int32_t n = hier_ar_plan(bytes, true, &c);
    for (int32_t k = 0; k < n; ++k)
      units.push_back(static_cast<int>((hier_chunk_len(bytes, c, n, k) / 4 + 2) / 3));
  }
  // Worst case for a 16-bit tag: a slot of block 0 left alone for exactly 65,536 calls.
  units.push_back(256);
  for (int i = 0; i < 65535; ++i) units.push_back(1);
  units.push_back(256);
  long r1 = 0, r0 = 0;
  const long with_rule = tag_model(units, true, &r1), without = tag_model(units, false, &r0);
  char what[200];
  std::snprintf(what, sizeof what, "tag reuse, %zu packed launches: aliased reads with re-stamp %ld of "
                "%ld, without (control, must be > 0) %ld", units.size(), with_rule, r1, without);
  report(with_rule == 0 && without > 0, what);
}

// ---------------------------------------------------------------- 6. switch, entry points
void test_switch() {
  struct Case { const char *pack, *add; bool p, a, u; };
  static const Case cs[] = {
      {nullptr, nullptr, false, false, false}, {"", "", false, false, false},
      {"0", "1", false, false, false},         {"off", nullptr, false, false, false},
      {nullptr, "1", false, false, false},     {"1", nullptr, true, true, false},
      {"on", "", true, true, false},           {"1", "1", true, true, false},
      {"1", "0", true, false, false},          {"1", "off", true, false, false},
      {"2", nullptr, false, false, true},      {"yes", "1", false, false, true},
      {"1", "x", true, false, true},
  };
  long bad = 0;
  for (const Case& c : cs) {
    const HierF32PackSwitch s = hier_f32pack_parse(c.pack, c.add);
    bad += s.pack != c.p || s.add != c.a || s.unknown != c.u;
  }
  char what[200];
  std::snprintf(what, sizeof what, "switch values: %ld of %zu wrong", bad, sizeof(cs) / sizeof(cs[0]));
  report(bad == 0, what);
  bad = 0;
  for (size_t n = 1; n <= 65536; ++n)
    bad += hier_tp4_call_fits(n, ONECAT_DTYPE_FP32) != (n * 4 <= 40960);
  std::snprintf(what, sizeof what, "FP32 sizes taken by one plain call unchanged: %ld differ", bad);
  report(bad == 0, what);
  float f = 0.0f;
  const OnecatStatus a = hier_tp4_all_reduce(nullptr, &f, &f, 1, ONECAT_DTYPE_FP32, nullptr);
  const OnecatStatus b = onecat_comm_hier_all_reduce_add_fp32(nullptr, &f, &f, &f, 1, nullptr);
  report(a == ONECAT_ERR_UNSUPPORTED && b == ONECAT_ERR_INVALID_ARG &&
             hier_tp4_f32pack_state(nullptr) == 0,
         "entry points without a comm group refuse before any GPU work");
}

}  // namespace

int main() {
  test_round_trip();
  test_tag_words();
  test_plan();
  test_protocol();
  test_tag_reuse();
  test_switch();
  std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL OK" : "FAILED", g_fail);
  return g_fail == 0 ? 0 : 1;
}
