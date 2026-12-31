// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Multi-row chunking of the switch-aware TP4 collectives:
// CPU checks (no GPU).
//  1. Chunk plan (comm/nvlink_hier_chunk.cuh), exhaustive over every even size
//     up to past the ceilings: chunks cover the call exactly, each <= the
//     per-call cap, 16-byte offsets, <= 4 (all-reduce) / 7 (gather) chunks,
//     and no plan at or below the cap or above the ceiling.
//  2. Multi-row eligibility rules compiled into lib1cat_sm70
//     (hier_tp4_multirow_fits, hier_gather_multirow_fits) against a model, and
//     the no-group refusal of the entry points at multi-row sizes.
//  3. Route model of a chunked (strided) all_gather / all_to_all on 4 virtual
//     ranks for 8 position maps at the 2-8 row DeepSeek V4.1 sizes: every
//     output byte equals the flat result, only p^1 / p^2 links are used.
//     Negative control: a chunk launched with stride = chunk length.
//  4. Tag model over a verify mix (random T = 1..8 rows per step, every call
//     chunked): 0 aliased reads with the re-stamp rule.
#include "comm/nvlink_hier_chunk.cuh"
#include "onecat/comm.h"
#include "onecat/types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace onecat::comm {
// Internal symbols of lib1cat_sm70.
bool hier_tp4_multirow_fits(size_t count, OnecatDtype dtype, const void* send_buf,
                            const void* recv_buf) noexcept;
bool hier_gather_multirow_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                               int32_t rank, bool all_to_all) noexcept;
OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t count, OnecatDtype dtype, OnecatStream stream);
OnecatStatus hier_tp4_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
OnecatStatus hier_tp4_all_to_all(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
}  // namespace onecat::comm

namespace {

using onecat::comm::hier_chunk_len;
using onecat::comm::hier_chunk_plan;
using onecat::comm::kHgMultiRowMaxChunks;
using onecat::comm::kHgMultiRowMaxSliceBytes;
using onecat::comm::kHierArMultiRowMaxBytes;
using onecat::comm::kHierArMultiRowMaxChunks;

constexpr size_t kArCap = 40960;  // kHierMaxBytes
constexpr size_t kGCap = 20480;   // kHgMaxSliceBytes
constexpr int kThreads = 128;
constexpr int kMaxBlocks = 32;
constexpr uint32_t kStampMask = 0x3FFEu;

int g_fail = 0;

void report(bool ok, const char* fmt_what) {
  std::printf("[%s] %s\n", ok ? " OK " : "FAIL", fmt_what);
  g_fail += !ok;
}

uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// ---------------------------------------------------------------- 1. chunk plan
// Returns rule violations of one plan; *chunked = plan made.
long plan_violations(size_t total, size_t cap, size_t ceiling, int32_t maxc, size_t gran,
                     bool* chunked, int32_t* nout) {
  size_t c = 0;
  const int32_t n = hier_chunk_plan(total, cap, ceiling, maxc, &c);
  *chunked = n != 0;
  *nout = n;
  const bool want = total > cap && total <= ceiling;
  long bad = (n != 0) != want;
  if (n == 0) return bad;
  size_t sum = 0;
  for (int32_t i = 0; i < n; ++i) {
    const size_t off = static_cast<size_t>(i) * c;
    const size_t len = hier_chunk_len(total, c, n, i);
    bad += off != sum;                 // contiguous cover
    bad += off % 16 != 0;              // alignment kept
    bad += len == 0 || len > cap;      // every chunk an in-cap call
    bad += len % gran != 0;            // whole elements / halves
    sum += len;
  }
  bad += sum != total;
  bad += n < 2 || n > maxc;
  return bad;
}

void test_plan() {
  long bad = 0, plans = 0;
  int32_t maxn = 0;
  for (size_t s = 2; s <= kHgMultiRowMaxSliceBytes + 4096; s += 2) {
    bool ch = false;
    int32_t n = 0;
    bad += plan_violations(s, kGCap, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks, 2, &ch, &n);
    plans += ch;
    if (n > maxn) maxn = n;
  }
  char what[200];
  std::snprintf(what, sizeof what,
                "gather plan, every even slice 2..%zu B: %ld chunked plans, max %d chunks, %ld "
                "rule violations",
                kHgMultiRowMaxSliceBytes + 4096, plans, maxn, bad);
  report(bad == 0 && plans == (long)(kHgMultiRowMaxSliceBytes - kGCap) / 2 && maxn == 7, what);
  for (size_t esz : {2u, 4u}) {
    bad = 0; plans = 0; maxn = 0;
    for (size_t b = esz; b <= kHierArMultiRowMaxBytes + 8192; b += esz) {
      bool ch = false;
      int32_t n = 0;
      bad += plan_violations(b, kArCap, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks, esz,
                             &ch, &n);
      plans += ch;
      if (n > maxn) maxn = n;
    }
    std::snprintf(what, sizeof what,
                  "all-reduce plan, every %s payload %zu..%zu B: %ld chunked plans, max %d chunks, "
                  "%ld rule violations",
                  esz == 2 ? "FP16" : "FP32", esz, kHierArMultiRowMaxBytes + 8192, plans, maxn, bad);
    report(bad == 0 && plans == (long)((kHierArMultiRowMaxBytes - kArCap) / esz) && maxn == 4,
           what);
  }
  // The DeepSeek V4.1 verify sizes split into the T = 1 shapes where possible.
  struct Want { size_t total, cap, ceil; int32_t maxc; int32_t n; size_t chunk; };
  const Want ws[] = {
      {2 * 16384, kGCap, kHgMultiRowMaxSliceBytes, 7, 2, 16384},   // Q gather, 2 rows
      {3 * 16448, kGCap, kHgMultiRowMaxSliceBytes, 7, 3, 16448},   // O+LSE a2a, 3 rows
      {8 * 16448, kGCap, kHgMultiRowMaxSliceBytes, 7, 7, 18800},   // O+LSE a2a, 8 rows
      {2 * 12800, kGCap, kHgMultiRowMaxSliceBytes, 7, 2, 12800},   // Engram, 2 rows
      {6 * 4096, kGCap, kHgMultiRowMaxSliceBytes, 7, 2, 12288},    // top-k pairs, 6 rows
      {2 * 20480, kArCap, kHierArMultiRowMaxBytes, 4, 0, 0},       // MoE FP32, 2 rows: one call
      {3 * 20480, kArCap, kHierArMultiRowMaxBytes, 4, 2, 30720},   // MoE FP32, 3 rows
      {8 * 20480, kArCap, kHierArMultiRowMaxBytes, 4, 4, 40960},   // MoE FP32, 8 rows
      {5 * 10240, kArCap, kHierArMultiRowMaxBytes, 4, 2, 25600},   // MLA FP16, 5 rows
      {8 * 10240, kArCap, kHierArMultiRowMaxBytes, 4, 2, 40960},   // MLA FP16, 8 rows
  };
  bad = 0;
  for (const Want& w : ws) {
    size_t c = 0;
    const int32_t n = hier_chunk_plan(w.total, w.cap, w.ceil, w.maxc, &c);
    const bool ok = n == w.n && (n == 0 || c == w.chunk);
    if (!ok) std::printf("       plan %zu / cap %zu: n %d chunk %zu (want %d x %zu)\n", w.total,
                         w.cap, n, c, w.n, w.chunk);
    bad += !ok;
  }
  std::snprintf(what, sizeof what, "verify-size plans (Q 2 rows = 2 x 16,384, a2a 3 rows = 3 x 16,448, "
                "FP32 8 rows = 4 x 40,960, ...): %ld wrong", bad);
  report(bad == 0, what);
}

// ---------------------------------------------------------------- 2. lib rules
void test_rules() {
  using onecat::comm::hier_gather_multirow_fits;
  using onecat::comm::hier_tp4_multirow_fits;
  static std::vector<unsigned char> buf(16u * kHgMultiRowMaxSliceBytes + 1024);
  unsigned char* base = buf.data() + (256 - (reinterpret_cast<uintptr_t>(buf.data()) & 255u));
  unsigned char* recv = base;
  unsigned char* send = base + 8u * kHgMultiRowMaxSliceBytes;  // disjoint for all sizes
  long bad = 0;
  for (size_t s = 0; s <= kHgMultiRowMaxSliceBytes + 4096; ++s) {
    const bool want = s % 2 == 0 && s > kGCap && s <= kHgMultiRowMaxSliceBytes;
    bad += hier_gather_multirow_fits(s, send, recv, 2, false) != want;
    bad += hier_gather_multirow_fits(s, send, recv, 2, true) != want;
  }
  char what[240];
  std::snprintf(what, sizeof what, "hier_gather_multirow_fits, every slice 0..%zu B, both "
                "collectives: %ld mismatches", kHgMultiRowMaxSliceBytes + 4096, bad);
  report(bad == 0, what);
  const size_t S = 32768;
  struct Case { const char* name; bool got; bool want; };
  const Case cs[] = {
      {"ag in place (send = recv + rank*S)", hier_gather_multirow_fits(S, recv + 3 * S, recv, 3, false), true},
      {"ag in place, wrong rank slot", hier_gather_multirow_fits(S, recv + 3 * S, recv, 1, false), false},
      {"ag partial overlap", hier_gather_multirow_fits(S, recv + 100, recv, 0, false), false},
      {"a2a in place", hier_gather_multirow_fits(S, recv, recv, 0, true), false},
      {"a2a send right after recv", hier_gather_multirow_fits(S, recv + 4 * S, recv, 0, true), true},
      {"a2a 2-byte overlap", hier_gather_multirow_fits(S, recv + 4 * S - 2, recv, 0, true), false},
      {"send odd address", hier_gather_multirow_fits(S, send + 1, recv, 0, false), false},
      {"null recv", hier_gather_multirow_fits(S, send, nullptr, 0, false), false},
      {"rank 4", hier_gather_multirow_fits(S, send, recv, 4, false), false},
      {"AR FP16 8 rows in place", hier_tp4_multirow_fits(40960, ONECAT_DTYPE_FP16, recv, recv), true},
      {"AR FP32 8 rows disjoint", hier_tp4_multirow_fits(40960, ONECAT_DTYPE_FP32, send, recv), true},
      {"AR FP32 2 rows (one in-cap call, not multi-row)", hier_tp4_multirow_fits(10240, ONECAT_DTYPE_FP32, recv, recv), false},
      {"AR FP32 above the ceiling (163,844 B)", hier_tp4_multirow_fits(40961, ONECAT_DTYPE_FP32, recv, recv), false},
      {"AR FP16 partial overlap", hier_tp4_multirow_fits(30000, ONECAT_DTYPE_FP16, recv + 2, recv), false},
      {"AR FP32 misaligned (2 bytes)", hier_tp4_multirow_fits(20000, ONECAT_DTYPE_FP32, recv + 2, recv + 2), false},
      {"AR UINT8", hier_tp4_multirow_fits(60000, ONECAT_DTYPE_UINT8, recv, recv), false},
  };
  for (const Case& c : cs) {
    std::snprintf(what, sizeof what, "%s -> %s", c.name, c.got ? "multi-row" : "flat");
    report(c.got == c.want, what);
  }
  bad = 0;
  for (size_t n = 0; n <= kHierArMultiRowMaxBytes / 2 + 2048; ++n) {
    bad += hier_tp4_multirow_fits(n, ONECAT_DTYPE_FP16, recv, recv) !=
           (n * 2 > kArCap && n * 2 <= kHierArMultiRowMaxBytes);
    bad += hier_tp4_multirow_fits(n, ONECAT_DTYPE_FP32, recv, recv) !=
           (n * 4 > kArCap && n * 4 <= kHierArMultiRowMaxBytes);
  }
  std::snprintf(what, sizeof what, "hier_tp4_multirow_fits, every FP16 / FP32 count 0..%zu: %ld "
                "mismatches", kHierArMultiRowMaxBytes / 2 + 2048, bad);
  report(bad == 0, what);
  const OnecatStatus a = onecat::comm::hier_tp4_all_gather(nullptr, send, recv, S, nullptr);
  const OnecatStatus b = onecat::comm::hier_tp4_all_to_all(nullptr, send, recv, S, nullptr);
  const OnecatStatus c = onecat::comm::hier_tp4_all_reduce(nullptr, recv, recv, 40960,
                                                           ONECAT_DTYPE_FP32, nullptr);
  const bool ok = a == ONECAT_ERR_UNSUPPORTED && b == ONECAT_ERR_UNSUPPORTED &&
                  c == ONECAT_ERR_UNSUPPORTED;
  std::snprintf(what, sizeof what, "entry points without a comm group at multi-row sizes -> %d / %d "
                "/ %d (want %d UNSUPPORTED)", (int)a, (int)b, (int)c, (int)ONECAT_ERR_UNSUPPORTED);
  report(ok, what);
}

// ---------------------------------------------------------------- 3. chunked route model
struct Word { uint64_t payload; bool valid; };

// One kernel call of `len` bytes per slice, rank slices `stride` bytes apart, on the
// byte views in[r] + off / out[r] + off (the multi-row launch). Same push / wait /
// forward plan as the kernel (and test_hier_gather_plan's route model).
bool kernel_call(const int pos[4], bool a2a, const std::vector<std::vector<uint8_t>>& in,
                 std::vector<std::vector<uint8_t>>& out, size_t off, size_t len, size_t stride,
                 long* bad_links) {
  int rank_at[4];
  for (int r = 0; r < 4; ++r) rank_at[pos[r]] = r;
  const int nhalf = (int)(len / 2), nunits = (nhalf + 2) / 3;
  std::vector<std::vector<std::vector<Word>>> A(
      4, std::vector<std::vector<Word>>(2, std::vector<Word>(nunits, Word{0, false}))),
      B = A;
  auto ld = [&](const std::vector<uint8_t>& v, size_t o, int u) {
    uint64_t w = 0;
    for (int j = 0; j < 3; ++j) {
      const int h = 3 * u + j;
      if (h < nhalf) w |= (uint64_t)(v[o + 2 * h] | (v[o + 2 * h + 1] << 8)) << (16 * j);
    }
    return w;
  };
  auto st = [&](std::vector<uint8_t>& v, size_t o, int u, uint64_t w) {
    for (int j = 0; j < 3; ++j) {
      const int h = 3 * u + j;
      if (h < nhalf) {
        v[o + 2 * h] = (uint8_t)(w >> (16 * j));
        v[o + 2 * h + 1] = (uint8_t)(w >> (16 * j + 8));
      }
    }
  };
  auto push = [&](int from, int to, std::vector<std::vector<std::vector<Word>>>& box, int plane,
                  int u, uint64_t w) {
    const int d = pos[from] ^ pos[to];
    if (d != 1 && d != 2) ++*bad_links;
    box[to][plane][u] = Word{w, true};
  };
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1], x = rank_at[pos[r] ^ 2], y = rank_at[pos[r] ^ 3];
    for (int u = 0; u < nunits; ++u) {
      push(r, q, A, 0, u, ld(in[r], off + (a2a ? (size_t)q * stride : 0), u));
      push(r, x, B, 0, u, ld(in[r], off + (a2a ? (size_t)x * stride : 0), u));
      if (a2a) push(r, x, B, 1, u, ld(in[r], off + (size_t)y * stride, u));
    }
  }
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1];
    for (int u = 0; u < nunits; ++u) {
      const Word& fw = B[r][a2a ? 1 : 0][u];
      if (!fw.valid) return false;
      push(r, q, A, 1, u, fw.payload);
    }
  }
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1], x = rank_at[pos[r] ^ 2], y = rank_at[pos[r] ^ 3];
    for (int u = 0; u < nunits; ++u) {
      if (!B[r][0][u].valid || !A[r][0][u].valid || !A[r][1][u].valid) return false;
      st(out[r], off + (size_t)x * stride, u, B[r][0][u].payload);
      st(out[r], off + (size_t)q * stride, u, A[r][0][u].payload);
      st(out[r], off + (size_t)y * stride, u, A[r][1][u].payload);
      st(out[r], off + (size_t)r * stride, u, ld(in[r], off + (a2a ? (size_t)r * stride : 0), u));
    }
  }
  return true;
}

// Whole multi-row call: returns wrong bytes vs the flat result, -1 on a missing word.
long chunked_call(const int pos[4], bool a2a, size_t S, uint32_t seed, long* bad_links,
                  bool bug_stride = false) {
  size_t c = 0;
  const int32_t n = hier_chunk_plan(S, kGCap, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks, &c);
  if (n == 0) return -2;
  const size_t in_bytes = a2a ? 4 * S : S;
  std::vector<std::vector<uint8_t>> in(4, std::vector<uint8_t>(in_bytes)),
      out(4, std::vector<uint8_t>(4 * S, 0xAB));
  for (int r = 0; r < 4; ++r)
    for (size_t i = 0; i < in_bytes; ++i) in[r][i] = (uint8_t)mix32((uint32_t)(i * 4 + r) ^ seed);
  for (int32_t i = 0; i < n; ++i) {
    const size_t len = hier_chunk_len(S, c, n, i);
    if (!kernel_call(pos, a2a, in, out, (size_t)i * c, len, bug_stride ? len : S, bad_links)) {
      return -1;
    }
  }
  long bad = 0;
  for (int r = 0; r < 4; ++r)
    for (int s = 0; s < 4; ++s)
      for (size_t b = 0; b < S; ++b) {
        const uint8_t want = a2a ? in[s][(size_t)r * S + b] : in[s][b];
        bad += out[r][(size_t)s * S + b] != want;
      }
  return bad;
}

void test_routes() {
  static const int perms[][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {1, 0, 3, 2}, {2, 3, 0, 1},
                                 {3, 1, 2, 0}, {1, 3, 0, 2}, {2, 0, 3, 1}, {0, 3, 2, 1}};
  std::vector<size_t> sizes;
  for (int T = 2; T <= 8; ++T) {
    sizes.push_back(16384u * T);  // Q all_gather
    sizes.push_back(16448u * T);  // O+LSE all_to_all
    if (12800u * T <= kHgMultiRowMaxSliceBytes) sizes.push_back(12800u * T);  // Engram
    if (4096u * T > kGCap) sizes.push_back(4096u * T);  // top-k pairs
  }
  sizes.push_back(kGCap + 2);
  sizes.push_back(kHgMultiRowMaxSliceBytes);
  uint32_t lcg = 4242u;
  for (int k = 0; k < 8; ++k) {
    lcg = lcg * 1664525u + 1013904223u;
    sizes.push_back(kGCap + 2 + 2 * (mix32(lcg) % ((kHgMultiRowMaxSliceBytes - kGCap - 2) / 2)));
  }
  long calls = 0, bad = 0, links = 0, missing = 0;
  for (const auto& p : perms)
    for (int a2a = 0; a2a < 2; ++a2a)
      for (size_t s : sizes) {
        const long b = chunked_call(p, a2a != 0, s, (uint32_t)calls * 7919u, &links);
        if (b < 0) ++missing; else bad += b;
        ++calls;
      }
  char what[240];
  std::snprintf(what, sizeof what, "chunked route model: %ld calls (8 position maps x 2 collectives x "
                "%zu sizes, 2-8 rows): wrong bytes %ld, diagonal/self pushes %ld, missing words "
                "or no plan %ld", calls, sizes.size(), bad, links, missing);
  report(bad == 0 && links == 0 && missing == 0, what);
  long nl = 0;
  const long nb = chunked_call(perms[0], true, 3 * 16448, 7u, &nl, true);
  const long nb2 = chunked_call(perms[1], false, 2 * 16384, 9u, &nl, true);
  std::snprintf(what, sizeof what, "negative control (chunks launched with stride = chunk length): "
                "wrong bytes a2a %ld, ag %ld (must be > 0)", nb, nb2);
  report(nb > 0 && nb2 > 0, what);
}

// ---------------------------------------------------------------- 4. tag model
long tag_model(const std::vector<size_t>& plan, bool restamp, long* reads) {
  std::vector<uint32_t> ctr(kMaxBlocks, 0);
  std::vector<uint32_t> slot(2 * kMaxBlocks * kThreads, 0);
  long alias = 0;
  for (size_t s : plan) {
    const int nunits = (int)((s / 2 + 2) / 3);
    const int blocks = (nunits + kThreads - 1) / kThreads;
    for (int b = 0; b < blocks; ++b) {
      const uint32_t seq = ctr[b], tag = seq + 1;
      const bool stamp = restamp && (seq & kStampMask) == 0u;
      for (int t = 0; t < kThreads; ++t) {
        const int u = b * kThreads + t;
        uint32_t& w = slot[(seq & 1u) * kMaxBlocks * kThreads + u];
        if (u < nunits) {
          if ((w & 0xFFFFu) == (tag & 0xFFFFu)) ++alias;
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

void test_tags() {
  // Verify steps: random T in 1..8 per step; each per-step call of one class (all_gather
  // here; the all_to_all class has its own counters and the same shape) becomes its chunk
  // sequence. 3,000 steps.
  std::vector<size_t> plan;
  uint32_t lcg = 31337u;
  auto add = [&](size_t s) {
    size_t c = 0;
    const int32_t n = hier_chunk_plan(s, kGCap, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks, &c);
    if (s <= kGCap) { plan.push_back(s); return; }
    for (int32_t i = 0; i < n; ++i) plan.push_back(hier_chunk_len(s, c, n, i));
  };
  for (int step = 0; step < 3000; ++step) {
    lcg = lcg * 1664525u + 1013904223u;
    const size_t T = 1 + mix32(lcg) % 8;
    for (int l = 0; l < 40; ++l) {
      const bool idx = l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
      if (l == 1 || l == 14) add(12800 * T);
      if (idx) { add(2080 * T); add(4096 * T); }
      if (l >= 2) add(16384 * T);
    }
  }
  long r1 = 0, r0 = 0;
  const long with_rule = tag_model(plan, true, &r1);
  const long without = tag_model(plan, false, &r0);
  char what[240];
  std::snprintf(what, sizeof what, "tag model, verify mix (3,000 steps, T = 1..8, %zu calls after "
                "chunking): aliased reads with re-stamp %ld of %ld (without re-stamp %ld)",
                plan.size(), with_rule, r1, without);
  report(with_rule == 0, what);
}

}  // namespace

int main() {
  test_plan();
  test_rules();
  test_routes();
  test_tags();
  std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL OK" : "FAILED", g_fail);
  return g_fail == 0 ? 0 : 1;
}
