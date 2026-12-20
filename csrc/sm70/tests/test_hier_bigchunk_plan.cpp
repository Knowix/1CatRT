// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — ONECAT_HIER_BIGCHUNK (option 2, auditor CHECKPOINT-12):
// CPU checks for gate O2-C (no GPU).
//  1. Switch parsing: off / x2 / x4, every other value unknown (= off).
//  2. Off plan == today's plan, byte for byte: for every even total up to past both
//     multi-row ceilings, hier_bigchunk_plan(big = 1) returns exactly what
//     hier_chunk_plan returns (count and chunk length); the per-call launch counts of
//     the saved R1 / R2 rung plans (arlaunch-ar-R1/R2.out) are reproduced.
//  3. x2 / x4 plans: every eligible total is covered exactly by <= max_chunks launches
//     of <= big x cap bytes at 16-byte offsets; refusals (in-cap totals, totals above
//     the ceiling, factors other than 1/2/4).
//  4. Wire bytes per launch (exact model of the kernels' pushes, per rank and link):
//     off reproduces the CP-10 numbers of arwire.out; x2 / x4 stay at or under the
//     CHECKPOINT-12 ceilings in normal and re-stamp launches, for every format and both
//     gather collectives, at every launch length the plans make.
//  5. Grid: every launch fits the kernel instantiation the factor selects (all-reduce
//     64 / 64 / 128 blocks, gather 32 / 64 / 128) and its inbox plane, and stays
//     within the co-resident limit (4 blocks of 128 threads per SM, 80 SMs: 320).
//  6. Tag model at the larger grids: 16-bit tags, per-block counters, verify mix of
//     random T = 1..8 rows per step: 0 aliased reads with the re-stamp rule.
#include "comm/nvlink_hier_chunk.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using onecat::comm::hier_ar_grid_blocks;
using onecat::comm::hier_bigchunk_parse;
using onecat::comm::hier_bigchunk_plan;
using onecat::comm::hier_chunk_len;
using onecat::comm::hier_chunk_plan;
using onecat::comm::hier_gather_grid_blocks;
using onecat::comm::hier_restamp_count;
using onecat::comm::kHgMultiRowMaxChunks;
using onecat::comm::kHgMultiRowMaxSliceBytes;
using onecat::comm::kHierArMultiRowMaxBytes;
using onecat::comm::kHierArMultiRowMaxChunks;

constexpr size_t kArCap = 40960;  // kHierMaxBytes
constexpr size_t kGCap = 20480;   // kHgMaxSliceBytes
constexpr int kThreads = 128;
constexpr uint32_t kStampMask = 0x3FFEu;
constexpr int kResident = 4 * 80;  // __launch_bounds__(128, 4) x 80 SMs (V100)

int g_fail = 0;

void report(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? " OK " : "FAIL", what);
  g_fail += !ok;
}

uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// ------------------------------------------------------------------ 1. parsing
void test_parse() {
  struct P { const char* v; int32_t want; };
  const P cases[] = {{nullptr, 1}, {"", 1}, {"0", 1}, {"off", 1}, {"x2", 2}, {"x4", 4},
                     {"max", -1}, {"x3", -1}, {"x8", -1}, {"X2", -1}, {"2", -1}, {"4", -1},
                     {"on", -1}, {"x2 ", -1}, {"1", -1}};
  int bad = 0;
  for (const P& c : cases) bad += hier_bigchunk_parse(c.v) != c.want;
  char what[160];
  std::snprintf(what, sizeof what, "ONECAT_HIER_BIGCHUNK parsing: %zu values (off/x2/x4, "
                "\"max\" and others unknown), %d wrong", sizeof cases / sizeof cases[0], bad);
  report(bad == 0, what);
}

// ------------------------------------------- 2. off plan == today's plan (byte for byte)
struct Kind { const char* name; size_t cap, ceil; int32_t maxc; };
const Kind kAr{"all-reduce", kArCap, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks};
const Kind kG{"gather slice", kGCap, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks};

void test_off_equal() {
  long totals = 0, bad = 0;
  for (const Kind& k : {kAr, kG}) {
    for (size_t t = 2; t <= k.ceil + 4096; t += 2) {
      size_t c0 = 7, c1 = 7;
      const int32_t n0 = hier_chunk_plan(t, k.cap, k.ceil, k.maxc, &c0);
      const int32_t n1 = hier_bigchunk_plan(t, k.cap, 1, k.ceil, k.maxc, &c1);
      bad += n0 != n1 || c0 != c1;
      ++totals;
    }
  }
  char what[200];
  std::snprintf(what, sizeof what, "switch off: plan == hier_chunk_plan (count and chunk) for "
                "%ld even totals (all-reduce + gather, to ceiling + 4 KiB): %ld differ", totals,
                bad);
  report(bad == 0, what);
}

// Launches of one call of b bytes on the all-reduce path with multi-row on (0 = flat).
long ar_launches(size_t b, int32_t big) {
  if (b <= kArCap) return 1;
  return hier_bigchunk_plan(b, kArCap, big, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks,
                            nullptr);
}

void test_rung_counts() {
  // bench_hier_tp4 "rows T": FP16 of 5,120 T elements then FP32 of 5,120 T, alternating.
  // arlaunch-ar-R1.out / R2.out (ed27662dd): rows 2 / 4 / 8 at 400,000 calls ->
  // 400,000 / 600,000 / 1,200,000 launches; rows 1 / 2 at 200,000 -> 200,000.
  struct R { int T; long calls, want_off; long want_x2, want_x4; };
  const R rows[] = {{1, 200000, 200000, 200000, 200000},
                    {2, 400000, 400000, 400000, 400000},
                    {3, 400000, 600000, 400000, 400000},
                    {4, 400000, 600000, 400000, 400000},
                    {8, 400000, 1200000, 600000, 400000}};
  int bad = 0;
  char line[200];
  for (const R& r : rows) {
    const size_t b16 = 5120u * 2u * static_cast<size_t>(r.T);
    const size_t b32 = 5120u * 4u * static_cast<size_t>(r.T);
    long got[3];
    const int32_t bigs[3] = {1, 2, 4};
    for (int i = 0; i < 3; ++i)
      got[i] = r.calls / 2 * (ar_launches(b16, bigs[i]) + ar_launches(b32, bigs[i]));
    const bool ok = got[0] == r.want_off && got[1] == r.want_x2 && got[2] == r.want_x4;
    bad += !ok;
    std::snprintf(line, sizeof line, "  rows %d x %ld calls: launches off %ld (want %ld) x2 %ld "
                  "(want %ld) x4 %ld (want %ld)", r.T, r.calls, got[0], r.want_off, got[1],
                  r.want_x2, got[2], r.want_x4);
    std::printf("%s%s\n", line, ok ? "" : "  <-- WRONG");
  }
  report(bad == 0, "rung launch counts: off reproduces arlaunch-ar-R1/R2.out; x2 / x4 as planned");
}

// ------------------------------------------------------------ 3. x2 / x4 plans
void test_big_plans() {
  long calls = 0, bad = 0, refusals_bad = 0;
  for (const Kind& k : {kAr, kG}) {
    for (int32_t big : {2, 4}) {
      const size_t bcap = k.cap * static_cast<size_t>(big);
      for (size_t t = 2; t <= k.ceil + 4096; t += 2) {
        size_t c = 0;
        const int32_t n = hier_bigchunk_plan(t, k.cap, big, k.ceil, k.maxc, &c);
        const int32_t n_off = hier_chunk_plan(t, k.cap, k.ceil, k.maxc, nullptr);
        if (n_off == 0) {  // in-cap or above the ceiling: no multi-row plan either way
          refusals_bad += n != 0;
          continue;
        }
        ++calls;
        if (n < 1 || n > k.maxc || n > n_off) { ++bad; continue; }
        size_t sum = 0;
        for (int32_t i = 0; i < n; ++i) {
          const size_t off = static_cast<size_t>(i) * c;
          const size_t len = hier_chunk_len(t, c, n, i);
          bad += len == 0 || len > bcap || len % 2 != 0 || off % 16 != 0;
          sum += len;
        }
        bad += sum != t;
        // Fewest launches: one when it fits, else ceil(t / bcap).
        bad += static_cast<size_t>(n) != (t + bcap - 1) / bcap;
      }
    }
  }
  int other = 0;
  for (int32_t big : {0, 3, 5, 8, -1})
    other += hier_bigchunk_plan(kArCap * 2, kArCap, big, kHierArMultiRowMaxBytes,
                                kHierArMultiRowMaxChunks, nullptr) != (big <= 1 ? 2 : 0);
  char what[240];
  std::snprintf(what, sizeof what, "x2 / x4 plans: %ld multi-row totals, %ld rule violations "
                "(cover, <= big x cap, 16-B offsets, fewest launches); refusals at/below cap "
                "and above ceiling %ld wrong; other factors %d wrong", calls, bad, refusals_bad,
                other);
  report(bad == 0 && refusals_bad == 0 && other == 0, what);
}

// -------------------------------------------------------------- 4. wire bytes
enum Fmt { kF16Exact, kF16Fast, kF32 };
struct Wire { long inpair, across; };

// All-reduce launch of `bytes` (format f), rank with own_bit `ob`, grid as launched;
// stamp = re-stamp launch (every thread of the grid pushes).
Wire ar_wire(size_t bytes, Fmt f, int ob, bool stamp) {
  const size_t esz = f == kF32 ? 4 : 2;
  const int count = static_cast<int>(bytes / esz);
  const int nunits = (count + 2) / 3;
  const int blocks = hier_ar_grid_blocks(static_cast<size_t>(count));
  const long w1 = f == kF32 ? 3 : 1;
  const long w2 = f == kF32 ? 3 : (f == kF16Exact ? 2 : 1);
  long l1 = 0, l3 = 0, l2 = 0;
  for (int t = 0; t < blocks * kThreads; ++t) {
    const int lane = t & 31, pg = t >> 5;
    const int u_own = (((pg << 1) | ob) << 5) | lane;
    const int u_prt = (((pg << 1) | (ob ^ 1)) << 5) | lane;
    l1 += (u_prt < nunits || stamp) ? w1 : 0;
    l3 += (u_own < nunits || stamp) ? w1 : 0;
    l2 += (u_own < nunits || stamp) ? w2 : 0;
  }
  return Wire{8 * (l1 + l3), 8 * l2};
}

// Gather launch of `len` bytes per slice: per rank, in-pair = planes 0 and 1 of the
// partner's in-pair inbox, across = plane 0 (and plane 1 for all_to_all) of the cross
// partner's inbox.
Wire g_wire(size_t len, bool a2a, bool stamp) {
  const int nunits = static_cast<int>((len / 2 + 2) / 3);
  const int blocks = hier_gather_grid_blocks(len);
  long ip = 0, ac = 0;
  for (int u = 0; u < blocks * kThreads; ++u) {
    const bool push = u < nunits || stamp;
    ip += push ? 2 : 0;
    ac += push ? (a2a ? 2 : 1) : 0;
  }
  return Wire{8 * ip, 8 * ac};
}

void test_wire_off() {
  // arwire.out (CP-10, ed27662dd): exact all-reduce at 40,960 B.
  const Wire a0 = ar_wire(40960, kF16Exact, 0, false), a1 = ar_wire(40960, kF16Exact, 1, false);
  const Wire as = ar_wire(40960, kF16Exact, 0, true);
  const Wire b0 = ar_wire(40960, kF32, 0, false), b1 = ar_wire(40960, kF32, 1, false);
  const Wire bs = ar_wire(40960, kF32, 0, true);
  const Wire g = g_wire(20480, true, false), gs = g_wire(20480, true, true);
  const bool ok = a0.inpair == 54616 && a0.across == 54784 && a1.inpair == 54616 &&
                  a1.across == 54448 && as.inpair == 55296 && as.across == 55296 &&
                  b0.inpair == 81936 && b0.across == 41232 && b1.inpair == 81936 &&
                  b1.across == 40704 && bs.inpair == 86016 && bs.across == 43008 &&
                  g.inpair == 54624 && g.across == 54624 && gs.inpair == 55296 &&
                  gs.across == 55296;
  char what[400];
  std::snprintf(what, sizeof what,
                "switch off, wire per launch at the cap == CP-10 (arwire.out): FP16x in-pair "
                "%ld/%ld across %ld/%ld re-stamp %ld/%ld | FP32 in-pair %ld/%ld across %ld/%ld "
                "re-stamp %ld/%ld | gather a2a %ld/%ld re-stamp %ld/%ld",
                a0.inpair, a1.inpair, a0.across, a1.across, as.inpair, as.across, b0.inpair,
                b1.inpair, b0.across, b1.across, bs.inpair, bs.across, g.inpair, g.across,
                gs.inpair, gs.across);
  report(ok, what);
}

struct Ceil { long inpair, across, rs_inpair, rs_across; };

void test_wire_big() {
  // CHECKPOINT-12 ceilings per launch and link.
  const Ceil c2{163872, 109568, 172032, 110592};
  const Ceil c4{327744, 219136, 344064, 221184};
  for (int32_t big : {2, 4}) {
    const Ceil& c = big == 2 ? c2 : c4;
    long worst[4] = {0, 0, 0, 0};
    long viol = 0, mono = 0, lens = 0;
    char line[240];
    // Launch lengths the plans make (all-reduce: per dtype step; gather: even).
    for (int f = 0; f < 3; ++f) {
      const size_t esz = f == kF32 ? 4 : 2;
      std::vector<size_t> L;
      for (size_t t = kArCap + esz; t <= kHierArMultiRowMaxBytes; t += esz) {
        size_t ch = 0;
        const int32_t n = hier_bigchunk_plan(t, kArCap, big, kHierArMultiRowMaxBytes,
                                             kHierArMultiRowMaxChunks, &ch);
        for (int32_t i = 0; i < n; ++i) L.push_back(hier_chunk_len(t, ch, n, i));
      }
      std::sort(L.begin(), L.end());
      L.erase(std::unique(L.begin(), L.end()), L.end());
      lens += static_cast<long>(L.size());
      // Wire is non-decreasing in the launch length: check on a sample, then take the
      // largest length (the maximum over all launches).
      long prev = -1;
      for (size_t i = 0; i < L.size(); i += 97) {
        const Wire w = ar_wire(L[i], static_cast<Fmt>(f), 0, false);
        mono += w.inpair < prev;
        prev = w.inpair;
      }
      const size_t lmax = L.back();
      for (int ob = 0; ob < 2; ++ob) {
        const Wire w = ar_wire(lmax, static_cast<Fmt>(f), ob, false);
        const Wire s = ar_wire(lmax, static_cast<Fmt>(f), ob, true);
        worst[0] = std::max(worst[0], w.inpair);
        worst[1] = std::max(worst[1], w.across);
        worst[2] = std::max(worst[2], s.inpair);
        worst[3] = std::max(worst[3], s.across);
        viol += w.inpair > c.inpair || w.across > c.across || s.inpair > c.rs_inpair ||
                s.across > c.rs_across;
        if (ob == 0) {
          std::snprintf(line, sizeof line, "  x%d all-reduce %s max launch %zu B (%d blocks): "
                        "in-pair %ld across %ld | re-stamp %ld / %ld", big,
                        f == kF16Exact ? "FP16x" : (f == kF16Fast ? "FP16f" : "FP32 "), lmax,
                        hier_ar_grid_blocks(lmax / esz), w.inpair, w.across, s.inpair,
                        s.across);
          std::printf("%s\n", line);
        }
      }
    }
    for (int a2a = 0; a2a < 2; ++a2a) {
      std::vector<size_t> L;
      for (size_t t = kGCap + 2; t <= kHgMultiRowMaxSliceBytes; t += 2) {
        size_t ch = 0;
        const int32_t n = hier_bigchunk_plan(t, kGCap, big, kHgMultiRowMaxSliceBytes,
                                             kHgMultiRowMaxChunks, &ch);
        for (int32_t i = 0; i < n; ++i) L.push_back(hier_chunk_len(t, ch, n, i));
      }
      std::sort(L.begin(), L.end());
      L.erase(std::unique(L.begin(), L.end()), L.end());
      lens += static_cast<long>(L.size());
      long prev = -1;
      for (size_t i = 0; i < L.size(); i += 97) {
        const Wire w = g_wire(L[i], a2a != 0, false);
        mono += w.inpair < prev;
        prev = w.inpair;
      }
      const size_t lmax = L.back();
      const Wire w = g_wire(lmax, a2a != 0, false), s = g_wire(lmax, a2a != 0, true);
      worst[0] = std::max(worst[0], w.inpair);
      worst[1] = std::max(worst[1], w.across);
      worst[2] = std::max(worst[2], s.inpair);
      worst[3] = std::max(worst[3], s.across);
      viol += w.inpair > c.inpair || w.across > c.across || s.inpair > c.rs_inpair ||
              s.across > c.rs_across;
      std::snprintf(line, sizeof line, "  x%d gather %s max launch %zu B/slice (%d blocks): "
                    "in-pair %ld across %ld | re-stamp %ld / %ld", big, a2a ? "a2a" : "ag ",
                    lmax, hier_gather_grid_blocks(lmax), w.inpair, w.across, s.inpair,
                    s.across);
      std::printf("%s\n", line);
    }
    char what[300];
    std::snprintf(what, sizeof what, "x%d wire per launch and link over %ld launch lengths: "
                  "worst in-pair %ld (<= %ld) across %ld (<= %ld) re-stamp %ld (<= %ld) / %ld "
                  "(<= %ld); monotone-sample breaks %ld", big, lens, worst[0], c.inpair,
                  worst[1], c.across, worst[2], c.rs_inpair, worst[3], c.rs_across, mono);
    report(viol == 0 && mono == 0, what);
  }
}

// ------------------------------------------------------------------- 5. grid
void test_grid() {
  long bad = 0;
  int worst_ar[3] = {0, 0, 0}, worst_g[3] = {0, 0, 0};
  const int32_t bigs[3] = {1, 2, 4};
  for (int bi = 0; bi < 3; ++bi) {
    const int32_t big = bigs[bi];
    const int ar_max = big == 4 ? 128 : 64;      // kHierMaxBlocks(Big)
    const long ar_plane = 2L * ar_max * kThreads;  // inbox plane in units
    const int g_max = 32 * big;                  // kHgMaxBlocks x big
    for (size_t esz : {static_cast<size_t>(2), static_cast<size_t>(4)}) {
      for (size_t t = esz; t <= kHierArMultiRowMaxBytes; t += esz) {
        size_t ch = 0;
        int32_t n = t <= kArCap ? 1
                                : hier_bigchunk_plan(t, kArCap, big, kHierArMultiRowMaxBytes,
                                                     kHierArMultiRowMaxChunks, &ch);
        if (t <= kArCap) ch = t;
        for (int32_t i = 0; i < n; ++i) {
          const size_t len = n == 1 ? t : hier_chunk_len(t, ch, n, i);
          const size_t count = len / esz;
          const int blocks = hier_ar_grid_blocks(count);
          const long nunits = static_cast<long>((count + 2) / 3);
          worst_ar[bi] = std::max(worst_ar[bi], blocks);
          // Highest unit index a thread of the grid touches: 2 x threads - 1.
          bad += blocks > ar_max || blocks > kResident || nunits > ar_plane ||
                 2L * blocks * kThreads > ar_plane;
        }
      }
    }
    for (size_t t = 2; t <= kHgMultiRowMaxSliceBytes; t += 2) {
      size_t ch = 0;
      int32_t n = t <= kGCap ? 1
                             : hier_bigchunk_plan(t, kGCap, big, kHgMultiRowMaxSliceBytes,
                                                  kHgMultiRowMaxChunks, &ch);
      if (t <= kGCap) ch = t;
      for (int32_t i = 0; i < n; ++i) {
        const size_t len = n == 1 ? t : hier_chunk_len(t, ch, n, i);
        const int blocks = hier_gather_grid_blocks(len);
        worst_g[bi] = std::max(worst_g[bi], blocks);
        bad += blocks > g_max || blocks > kResident;
      }
    }
  }
  char what[260];
  std::snprintf(what, sizeof what, "grid per launch (all sizes, off / x2 / x4): all-reduce max "
                "%d / %d / %d blocks (limit 64 / 64 / 128), gather max %d / %d / %d (limit 32 / "
                "64 / 128), co-resident limit %d: %ld violations", worst_ar[0], worst_ar[1],
                worst_ar[2], worst_g[0], worst_g[1], worst_g[2], kResident, bad);
  report(bad == 0 && worst_ar[0] == 27 && worst_g[0] == 27, what);
}

// ------------------------------------------------------------ 6. tag model
// One counter per block; block b owns units [b * upb, (b + 1) * upb) of each parity
// slot; a launch reads (then writes) the units below nunits and, on a re-stamp launch,
// writes every unit of its grid. Returns reads that would see the expected 16-bit tag
// before it was written in this launch.
long tag_model(const std::vector<int>& units, int upb, int max_blocks, bool restamp,
               long* reads) {
  std::vector<uint32_t> ctr(max_blocks, 0);
  std::vector<uint32_t> slot(2 * static_cast<size_t>(max_blocks) * upb, 0);
  long alias = 0;
  for (int nunits : units) {
    const int blocks = (nunits + upb - 1) / upb;
    for (int b = 0; b < blocks; ++b) {
      const uint32_t seq = ctr[b], tag = seq + 1;
      const bool stamp = restamp && (seq & kStampMask) == 0u;
      uint32_t* s = slot.data() + (seq & 1u) * static_cast<size_t>(max_blocks) * upb;
      for (int u = b * upb; u < (b + 1) * upb; ++u) {
        if (u < nunits) {
          alias += (s[u] & 0xFFFFu) == (tag & 0xFFFFu);
          ++*reads;
          s[u] = tag;
        } else if (stamp) {
          s[u] = tag;
        }
      }
      ctr[b] = seq + 1;
    }
  }
  return alias;
}

void test_tags() {
  for (int32_t big : {2, 4}) {
    // Verify mix: random T = 1..8 per step, 40 layers. All-reduce FP16 class: the
    // 5,120 T MLA output; gather all_to_all class: O+LSE 16,448 T per slice.
    std::vector<int> ar_units, g_units;
    uint32_t lcg = 2026u + static_cast<uint32_t>(big);
    for (int step = 0; step < 2400; ++step) {
      lcg = lcg * 1664525u + 1013904223u;
      const size_t T = 1 + mix32(lcg) % 8;
      for (int l = 0; l < 40; ++l) {
        const size_t ab = 10240 * T;
        size_t ch = 0;
        int32_t n = ab <= kArCap ? 1
                                 : hier_bigchunk_plan(ab, kArCap, big, kHierArMultiRowMaxBytes,
                                                      kHierArMultiRowMaxChunks, &ch);
        for (int32_t i = 0; i < n; ++i) {
          const size_t len = n == 1 ? ab : hier_chunk_len(ab, ch, n, i);
          ar_units.push_back(static_cast<int>((len / 2 + 2) / 3));
        }
        if (l < 2) continue;
        const size_t gb = 16448 * T;
        n = gb <= kGCap ? 1
                        : hier_bigchunk_plan(gb, kGCap, big, kHgMultiRowMaxSliceBytes,
                                             kHgMultiRowMaxChunks, &ch);
        for (int32_t i = 0; i < n; ++i) {
          const size_t len = n == 1 ? gb : hier_chunk_len(gb, ch, n, i);
          g_units.push_back(static_cast<int>((len / 2 + 2) / 3));
        }
      }
    }
    const int ar_max = big == 4 ? 128 : 64;
    long r1 = 0, r0 = 0, q1 = 0, q0 = 0;
    // All-reduce: a block of 128 threads owns 2 x 128 units (own + partner groups).
    const long a_with = tag_model(ar_units, 2 * kThreads, ar_max, true, &r1);
    const long a_without = tag_model(ar_units, 2 * kThreads, ar_max, false, &r0);
    const long g_with = tag_model(g_units, kThreads, 32 * big, true, &q1);
    const long g_without = tag_model(g_units, kThreads, 32 * big, false, &q0);
    char what[300];
    std::snprintf(what, sizeof what, "x%d tag model, verify mix (2,400 steps, T = 1..8): "
                  "all-reduce %zu launches, aliased reads %ld of %ld (without re-stamp %ld); "
                  "gather a2a %zu launches, aliased %ld of %ld (without re-stamp %ld)", big,
                  ar_units.size(), a_with, r1, a_without, g_units.size(), g_with, q1,
                  g_without);
    report(a_with == 0 && g_with == 0, what);
  }
  // Negative control: the full grid, then 65,535 launches of the same grid that use
  // only the first unit of the last block, then the full grid again: the last block's
  // other units still hold the tag written 65,536 launches earlier (same parity, same
  // 16-bit tag), so without re-stamp they alias.
  for (int32_t big : {2, 4}) {
    const int ar_max = big == 4 ? 128 : 64;
    const int full = ar_max * 2 * kThreads;
    std::vector<int> u;
    u.push_back(full);
    for (int i = 0; i < 65535; ++i) u.push_back(full - 2 * kThreads + 1);
    u.push_back(full);
    long r1 = 0, r0 = 0;
    const long with = tag_model(u, 2 * kThreads, ar_max, true, &r1);
    const long without = tag_model(u, 2 * kThreads, ar_max, false, &r0);
    char what[200];
    std::snprintf(what, sizeof what, "x%d tag negative control (last block's top units idle for "
                  "65,535 launches): aliased reads without re-stamp %ld (must be > 0), with "
                  "re-stamp %ld", big, without, with);
    report(without > 0 && with == 0, what);
  }
  // Re-stamp counter used in the harness reports.
  const bool ok = hier_restamp_count(0, 1) == 1 && hier_restamp_count(0, 2) == 2 &&
                  hier_restamp_count(0, 16384) == 2 && hier_restamp_count(0, 16385) == 3 &&
                  hier_restamp_count(2, 16384) == 0 && hier_restamp_count(16383, 16386) == 2 &&
                  hier_restamp_count(0, 1000000) == 124 && hier_restamp_count(5, 5) == 0;
  report(ok, "re-stamp launch count (counter values 0, 1 mod 16,384) on fixed ranges");
}

}  // namespace

int main() {
  test_parse();
  test_off_equal();
  test_rung_counts();
  test_big_plans();
  test_wire_off();
  test_wire_big();
  test_grid();
  test_tags();
  std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL OK" : "FAILED", g_fail);
  return g_fail == 0 ? 0 : 1;
}
