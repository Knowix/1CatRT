// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pair-first TP4 all_gather / all_to_all: CPU checks (no GPU).
//  1. Eligibility rule compiled into lib1cat_sm70 (size cap, parity, alignment,
//     overlap, in-place) and the no-group refusal of both entry points.
//  2. Route model: the kernel's push / wait / forward plan replayed on 4 virtual
//     ranks for every position-to-rank mapping the PCI probe can produce, at the
//     DeepSeek V4.1 decode sizes and random sizes. Every output byte must equal
//     the flat result, and only in-pair (p^1) and cross (p^2) links may be used.
//  3. Tag model: per-block counters, double-buffered slots and the 16-bit tag
//     re-stamp rule over > 2 x 65,536 calls, including the adversarial pattern
//     (one large call, 65,535 small ones, a large one again). With the re-stamp
//     rule there must be 0 aliased reads; without it (negative control) > 0.
#include "onecat/comm.h"
#include "onecat/types.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace onecat::comm {
// Internal symbols of lib1cat_sm70 (csrc/sm70/comm/nvlink_hier_gather.cuh).
bool hier_gather_call_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                           int32_t rank, bool all_to_all) noexcept;
OnecatStatus hier_tp4_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
OnecatStatus hier_tp4_all_to_all(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
}  // namespace onecat::comm

namespace {

constexpr int kThreads = 128;     // kHgThreads
constexpr int kMaxBlocks = 32;    // kHgMaxBlocks
constexpr size_t kCap = 20480;    // kHgMaxSliceBytes
constexpr uint32_t kStampMask = 0x3FFEu;

int g_fail = 0;

void expect(bool got, bool want, const char* what) {
  std::printf("[%s] %s -> %s\n", got == want ? " OK " : "FAIL", what, got ? "pair-first" : "flat");
  if (got != want) ++g_fail;
}

uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}

// ---------------------------------------------------------------- 1. eligibility
void test_fits() {
  using onecat::comm::hier_gather_call_fits;
  alignas(256) static unsigned char buf[8 * 65536];
  unsigned char* recv = buf;
  unsigned char* send = buf + 4 * 65536;
  const size_t sizes[] = {2080, 4096, 12800, 16384, 16448};
  for (size_t s : sizes) {
    char what[96];
    std::snprintf(what, sizeof what, "all_gather %zu B/slice (engine size)", s);
    expect(hier_gather_call_fits(s, send, recv, 1, false), true, what);
    std::snprintf(what, sizeof what, "all_to_all %zu B/slice (engine size)", s);
    expect(hier_gather_call_fits(s, send, recv, 1, true), true, what);
  }
  expect(hier_gather_call_fits(20480, send, recv, 0, false), true, "all_gather 20,480 B (cap)");
  expect(hier_gather_call_fits(20482, send, recv, 0, false), false, "all_gather 20,482 B (cap + 2)");
  expect(hier_gather_call_fits(20480, send, recv, 0, true), true, "all_to_all 20,480 B (cap)");
  expect(hier_gather_call_fits(20482, send, recv, 0, true), false, "all_to_all 20,482 B (cap + 2)");
  expect(hier_gather_call_fits(0, send, recv, 0, false), false, "0 bytes");
  expect(hier_gather_call_fits(2081, send, recv, 0, false), false, "odd byte count 2,081");
  expect(hier_gather_call_fits(2, send, recv, 0, false), true, "2 bytes (one half)");
  expect(hier_gather_call_fits(4096, send + 1, recv, 0, false), false, "send not 2-byte aligned");
  expect(hier_gather_call_fits(4096, send, recv + 1, 0, true), false, "recv not 2-byte aligned");
  expect(hier_gather_call_fits(4096, nullptr, recv, 0, false), false, "null send");
  expect(hier_gather_call_fits(4096, send, recv, 4, false), false, "rank 4");
  expect(hier_gather_call_fits(4096, recv + 2 * 4096, recv, 2, false), true,
         "all_gather exactly in place (send = recv + rank * S)");
  expect(hier_gather_call_fits(4096, recv + 2 * 4096, recv, 1, false), false,
         "all_gather send inside recv, wrong rank slot");
  expect(hier_gather_call_fits(4096, recv + 100, recv, 0, false), false,
         "all_gather partial overlap");
  expect(hier_gather_call_fits(4096, recv, recv, 0, true), false, "all_to_all in place");
  expect(hier_gather_call_fits(4096, recv + 4 * 4096 - 2, recv, 0, true), false,
         "all_to_all 2-byte overlap at the end of recv");
  expect(hier_gather_call_fits(4096, recv + 4 * 4096, recv, 0, true), true,
         "all_to_all send right after recv");
  // Exhaustive size boundary.
  int bad = 0;
  for (size_t s = 0; s <= 65536; ++s) {
    const bool want = s >= 2 && s <= kCap && (s & 1u) == 0;
    bad += hier_gather_call_fits(s, send, recv, 3, false) != want;
    bad += hier_gather_call_fits(s, send, recv, 3, true) != want;
  }
  std::printf("[%s] exhaustive 0..65536 bytes, both collectives: %d mismatches\n",
              bad ? "FAIL" : " OK ", bad);
  g_fail += bad != 0;
  const OnecatStatus a = onecat::comm::hier_tp4_all_gather(nullptr, send, recv, 4096, nullptr);
  const OnecatStatus b = onecat::comm::hier_tp4_all_to_all(nullptr, send, recv, 4096, nullptr);
  const bool ok = a == ONECAT_ERR_UNSUPPORTED && b == ONECAT_ERR_UNSUPPORTED;
  std::printf("[%s] entry points without a comm group -> %d / %d (want %d UNSUPPORTED)\n",
              ok ? " OK " : "FAIL", (int)a, (int)b, (int)ONECAT_ERR_UNSUPPORTED);
  g_fail += !ok;
}

// ---------------------------------------------------------------- 2. route model
struct Word { uint64_t payload; bool valid; };

// One call on 4 virtual ranks. pos[r] = position of rank r. Returns mismatching bytes.
long route_once(const int pos[4], bool a2a, size_t S, uint32_t seed, long* bad_links,
                bool bug = false) {
  int rank_at[4];
  for (int r = 0; r < 4; ++r) rank_at[pos[r]] = r;
  const int nhalf = (int)(S / 2), nunits = (nhalf + 2) / 3;
  const size_t in_bytes = a2a ? 4 * S : S;
  std::vector<std::vector<uint8_t>> in(4, std::vector<uint8_t>(in_bytes)), out(4, std::vector<uint8_t>(4 * S, 0xAB));
  for (int r = 0; r < 4; ++r)
    for (size_t i = 0; i < in_bytes; ++i) in[r][i] = (uint8_t)mix32((uint32_t)(i * 4 + r) ^ seed);
  // Inboxes: A[rank][plane][unit], B[rank][plane][unit].
  std::vector<std::vector<std::vector<Word>>> A(4, std::vector<std::vector<Word>>(2, std::vector<Word>(nunits))),
      B = A;
  auto unit_ld = [&](const std::vector<uint8_t>& v, size_t off, int u) {
    uint64_t w = 0;
    for (int j = 0; j < 3; ++j) {
      const int h = 3 * u + j;
      if (h < nhalf) w |= (uint64_t)(v[off + 2 * h] | (v[off + 2 * h + 1] << 8)) << (16 * j);
    }
    return w;
  };
  auto unit_st = [&](std::vector<uint8_t>& v, size_t off, int u, uint64_t w) {
    for (int j = 0; j < 3; ++j) {
      const int h = 3 * u + j;
      if (h < nhalf) {
        v[off + 2 * h] = (uint8_t)(w >> (16 * j));
        v[off + 2 * h + 1] = (uint8_t)(w >> (16 * j + 8));
      }
    }
  };
  auto push = [&](int from, int to, std::vector<std::vector<std::vector<Word>>>& box, int plane, int u,
                  uint64_t w) {
    const int d = pos[from] ^ pos[to];
    if (d != 1 && d != 2) ++*bad_links;  // only in-pair and cross-partner links
    box[to][plane][u] = Word{w, true};
  };
  // Phase 1 (own data only), all ranks.
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1], x = rank_at[pos[r] ^ 2], y = rank_at[pos[r] ^ 3];
    for (int u = 0; u < nunits; ++u) {
      const uint64_t dq = unit_ld(in[r], a2a ? (size_t)q * S : 0, u);
      const uint64_t dx = unit_ld(in[r], a2a ? (size_t)x * S : 0, u);
      push(r, q, A, 0, u, dq);
      push(r, x, B, 0, u, dx);
      if (a2a) push(r, x, B, 1, u, unit_ld(in[r], (size_t)y * S, u));
    }
  }
  // Phase 2: wait for the cross words, forward to the partner.
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1];
    for (int u = 0; u < nunits; ++u) {
      const Word& fw = B[r][(a2a && !bug) ? 1 : 0][u];  // bug: a2a forwards the wrong plane
      if (!fw.valid) return -1;
      push(r, q, A, 1, u, fw.payload);
    }
  }
  // Phase 3: outputs.
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[pos[r] ^ 1], x = rank_at[pos[r] ^ 2], y = rank_at[pos[r] ^ 3];
    for (int u = 0; u < nunits; ++u) {
      if (!B[r][0][u].valid || !A[r][0][u].valid || !A[r][1][u].valid) return -1;
      unit_st(out[r], (size_t)x * S, u, B[r][0][u].payload);
      unit_st(out[r], (size_t)q * S, u, A[r][0][u].payload);
      unit_st(out[r], (size_t)y * S, u, A[r][1][u].payload);
      unit_st(out[r], (size_t)r * S, u, unit_ld(in[r], a2a ? (size_t)r * S : 0, u));
    }
  }
  // Flat reference.
  long bad = 0;
  for (int r = 0; r < 4; ++r)
    for (int i = 0; i < 4; ++i)
      for (size_t b = 0; b < S; ++b) {
        const uint8_t want = a2a ? in[i][(size_t)r * S + b] : in[i][b];
        bad += out[r][(size_t)i * S + b] != want;
      }
  return bad;
}

void test_routes() {
  static const int perms[][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {1, 0, 3, 2}, {2, 3, 0, 1},
                                 {3, 1, 2, 0}, {1, 3, 0, 2}, {2, 0, 3, 1}, {0, 3, 2, 1}};
  const size_t engine[] = {2080, 4096, 12800, 16384, 16448, 20480, 2, 4, 6, 8, 10};
  long calls = 0, bad = 0, links = 0, missing = 0;
  uint32_t lcg = 12345u;
  for (const auto& p : perms) {
    for (int a2a = 0; a2a < 2; ++a2a) {
      for (size_t s : engine) {
        const long b = route_once(p, a2a != 0, s, (uint32_t)calls * 7919u, &links);
        if (b < 0) ++missing; else bad += b;
        ++calls;
      }
      for (int k = 0; k < 24; ++k) {
        lcg = lcg * 1664525u + 1013904223u;
        const size_t s = 2 * (1 + mix32(lcg) % (kCap / 2));
        const long b = route_once(p, a2a != 0, s, lcg, &links);
        if (b < 0) ++missing; else bad += b;
        ++calls;
      }
    }
  }
  const bool ok = bad == 0 && links == 0 && missing == 0;
  std::printf("[%s] route model: %ld calls (8 position maps x 2 collectives x 35 sizes): wrong bytes %ld,"
              " diagonal/self pushes %ld, missing words %ld\n",
              ok ? " OK " : "FAIL", calls, bad, links, missing);
  g_fail += !ok;
  // Negative control: an all_to_all that forwards the wrong cross plane must be caught.
  long nl = 0;
  const long nb = route_once(perms[0], true, 16448, 99u, &nl, true);
  std::printf("[%s] route model negative control (a2a forwards plane 0 instead of 1): wrong bytes %ld"
              " (must be > 0)\n", nb > 0 ? " OK " : "FAIL", nb);
  g_fail += !(nb > 0);
}

// ---------------------------------------------------------------- 3. tag model
// One directed link and one class: per-block counters, slots [parity][unit] hold
// the full 32-bit tag of their last write. A read aliases when the stale word's
// 16-bit tag equals the expected one. All 4 slot kinds of a unit (A0, A1, B0, B1)
// follow the same writer rule, so one slot array stands for each of them.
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
          // The reader may look before this call's word lands: a stale word must not match.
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
  // DeepSeek V4.1 TP4 decode, one token (94 calls): 38 x (Q 16,384 + O/LSE 16,448),
  // 8 x (indexer Q+W 2,080 + top-k pairs 4,096), 2 x Engram 12,800.
  std::vector<size_t> token;
  for (int l = 0; l < 40; ++l) {
    const bool idx = l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
    if (l == 1 || l == 14) token.push_back(12800);
    if (idx) { token.push_back(2080); token.push_back(4096); }
    if (l >= 2) { token.push_back(16384); token.push_back(16448); }
  }
  std::vector<size_t> engine;
  for (int k = 0; k < 2800; ++k) engine.insert(engine.end(), token.begin(), token.end());
  std::vector<size_t> adv;  // the alias pattern for an unused slot
  adv.push_back(20480);
  for (int k = 0; k < 65535; ++k) adv.push_back(2080);
  adv.push_back(20480);
  for (int k = 0; k < 65536; ++k) adv.push_back(k % 7 == 0 ? 20480 : 2);
  std::vector<size_t> rnd;
  uint32_t lcg = 777u;
  for (int k = 0; k < 300000; ++k) {
    lcg = lcg * 1664525u + 1013904223u;
    const uint32_t m = mix32(lcg);
    rnd.push_back((m & 15u) == 0 ? 20480 : 2 * (1 + (m >> 4) % ((m & 16u) ? 64u : (kCap / 2))));
  }
  struct Case { const char* name; const std::vector<size_t>* p; };
  const Case cases[] = {{"engine decode mix (2,800 tokens, 263,200 calls)", &engine},
                        {"adversarial (large, 65,535 small, large, 65,536 mixed)", &adv},
                        {"random sizes (300,000 calls)", &rnd}};
  for (const Case& c : cases) {
    long r1 = 0, r0 = 0;
    const long with_rule = tag_model(*c.p, true, &r1);
    const long without = tag_model(*c.p, false, &r0);
    const bool ok = with_rule == 0;
    std::printf("[%s] tag model, %s: aliased reads with re-stamp %ld of %ld; without re-stamp "
                "(negative control) %ld\n",
                ok ? " OK " : "FAIL", c.name, with_rule, r1, without);
    g_fail += !ok;
    if (c.p == &adv && without == 0) {
      std::printf("[FAIL] negative control did not alias on the adversarial pattern\n");
      ++g_fail;
    }
  }
}

}  // namespace

int main() {
  test_fits();
  test_routes();
  test_tags();
  std::printf("%s (%d failures)\n", g_fail == 0 ? "ALL OK" : "FAILED", g_fail);
  return g_fail == 0 ? 0 : 1;
}
