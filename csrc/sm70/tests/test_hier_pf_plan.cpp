// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Pair-first DCP O+LSE exchange (ONECAT_DSV41_DCP_PAIRFIRST): CPU checks (no GPU).
//  1. C entry points refuse without a comm group (exchange UNSUPPORTED, peers UNSUPPORTED and
//     -1 outputs) and the merge entry rejects bad arguments before any CUDA call.
//  2. Route model: in-pair hop (planes 0/1 = my slots for rank_q / rank_y), merge (slot 0 with my
//     slot for me, slot 1 with my slot for rank_x), cross hop (slot 1 -> cross partner's slot 2),
//     replayed on 4 virtual ranks for all 24 position-to-rank mappings. Slots 0 and 2 of every
//     rank must hold all four shards' partials for that rank exactly once, and only in-pair (p^1)
//     and cross (p^2) links may carry data.
//  3. Size plan at the DeepSeek V4.1 decode slot (16,448 B/row) for 1..8 rows: chunks per hop and
//     the largest launch on the wire (8-byte word per 6 payload bytes, re-stamp launches included)
//     inside the accepted CP-10 per-launch limits (in-pair 81,936 B / 86,016 B re-stamp; across
//     54,784 B / 55,296 B re-stamp); 9 rows must not fit.
//  4. Merge arithmetic: the merge kernel's FP32 sequence (empty shards, in-place o == b) replayed
//     on the CPU, then the 2-shard combine, against a float64 reference: <= 2 FP16 ulps of the
//     contributing magnitude (today's 4-shard combine: <= 0.51), and two empty shards give
//     LSE -1e30 and O 0.
#include "onecat/comm.h"
#include "onecat/ops_attention_mla.h"
#include "onecat/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "comm/nvlink_hier_chunk.cuh"

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
  std::printf("[%s] %s\n", ok ? " OK " : "FAIL", what);
  if (!ok) ++g_fail;
}

// ---------------------------------------------------------------- 1. refusals
void test_refusals() {
  alignas(256) static unsigned char buf[4 * 16448 * 2];
  check(onecat_comm_hier_pf_exchange(nullptr, buf, buf + 4 * 16448, 16448, 16448, 0, nullptr) ==
            ONECAT_ERR_UNSUPPORTED,
        "exchange without a comm -> UNSUPPORTED (engine falls back to all_to_all)");
  int32_t q = 7, x = 7, y = 7;
  const OnecatStatus st = onecat_comm_hier_pf_peers(nullptr, &q, &x, &y);
  check(st == ONECAT_ERR_UNSUPPORTED && q == -1 && x == -1 && y == -1,
        "peers without a comm -> UNSUPPORTED, outputs -1");
  check(onecat_comm_hier_pf_peers(nullptr, nullptr, &x, &y) == ONECAT_ERR_INVALID_ARG,
        "peers with a null output -> INVALID_ARG");
  const int64_t lse_off = 16384;  // 1 token x 16 heads x 512 x 2 B
  check(onecat_attn_mla_dcp_pair_merge(buf, buf, buf, nullptr, nullptr, nullptr, lse_off, 0, 16, 1,
                                       nullptr) == ONECAT_OK,
        "merge with 0 tokens -> OK, no launch");
  check(onecat_attn_mla_dcp_pair_merge(nullptr, buf, buf, nullptr, nullptr, nullptr, lse_off, 1, 16,
                                       1, nullptr) == ONECAT_ERR_INVALID_ARG,
        "merge with a null input -> INVALID_ARG");
  check(onecat_attn_mla_dcp_pair_merge(buf, buf, buf, buf, buf, nullptr, lse_off, 1, 16, 2,
                                       nullptr) == ONECAT_ERR_INVALID_ARG,
        "merge, 2 groups, null second output -> INVALID_ARG");
  check(onecat_attn_mla_dcp_pair_merge(buf, buf, buf, nullptr, nullptr, nullptr, lse_off - 16, 1,
                                       16, 1, nullptr) == ONECAT_ERR_INVALID_ARG,
        "merge with LSE inside the O block -> INVALID_ARG");
  check(onecat_attn_mla_dcp_pair_merge(buf + 2, buf, buf, nullptr, nullptr, nullptr, lse_off, 1,
                                       16, 1, nullptr) == ONECAT_ERR_INVALID_ARG,
        "merge with a misaligned input -> INVALID_ARG");
  check(onecat_attn_mla_dcp_pair_merge(buf, buf, buf, nullptr, nullptr, nullptr, lse_off, 1, 16, 3,
                                       nullptr) == ONECAT_ERR_INVALID_ARG,
        "merge with 3 groups -> INVALID_ARG");
}

// ---------------------------------------------------------------- 2. route model
using Partial = std::set<int>;  // set of source shards merged into one partial (for one dest rank)

void test_routes() {
  int perm[4] = {0, 1, 2, 3};
  int maps = 0, bad = 0, bad_links = 0;
  do {
    int pos[4], rank_at[4];
    for (int r = 0; r < 4; ++r) {
      pos[r] = perm[r];
      rank_at[perm[r]] = r;
    }
    int rq[4], rx[4], ry[4];
    for (int r = 0; r < 4; ++r) {
      rq[r] = rank_at[pos[r] ^ 1];
      rx[r] = rank_at[pos[r] ^ 2];
      ry[r] = rank_at[pos[r] ^ 3];
    }
    // send[r][j]: shard r's partial for rank j; dest[...] tracks which rank a partial is for.
    struct Slot { Partial src; int dest = -1; };
    Slot send[4][4], recv[4][4];
    for (int r = 0; r < 4; ++r)
      for (int j = 0; j < 4; ++j) send[r][j] = {Partial{r}, j};
    auto link_ok = [&](int a, int b, int want_xor) {
      if ((pos[a] ^ pos[b]) != want_xor) ++bad_links;
    };
    // 1. in-pair hop: I push plane 0 = send[rank_q], plane 1 = send[rank_y] to rank_q; the
    //    receiver stores plane 0 -> slot 0, plane 1 -> slot 1.
    for (int r = 0; r < 4; ++r) {
      const int to = rq[r];
      link_ok(r, to, 1);
      recv[to][0] = send[r][rq[r]];
      recv[to][1] = send[r][ry[r]];
    }
    // 2. merge: slot 0 += send[r][r]; slot 1 += send[r][rank_x] (dest must agree).
    for (int r = 0; r < 4; ++r) {
      Slot m0 = recv[r][0], m1 = recv[r][1];
      if (m0.dest != r || m1.dest != rx[r]) ++bad;
      for (int s : send[r][r].src) if (!m0.src.insert(s).second) ++bad;
      for (int s : send[r][rx[r]].src) if (!m1.src.insert(s).second) ++bad;
      recv[r][0] = m0;
      recv[r][1] = m1;
    }
    // 3. cross hop: slot 1 -> cross partner's slot 2.
    Slot got[4];
    for (int r = 0; r < 4; ++r) {
      link_ok(r, rx[r], 2);
      got[rx[r]] = recv[r][1];
    }
    for (int r = 0; r < 4; ++r) recv[r][2] = got[r];
    // Combine reads slots 0 and 2: all four shards for me, each once.
    for (int r = 0; r < 4; ++r) {
      if (recv[r][0].dest != r || recv[r][2].dest != r) ++bad;
      Partial all = recv[r][0].src;
      for (int s : recv[r][2].src) if (!all.insert(s).second) ++bad;
      if (all.size() != 4 || recv[r][0].src.size() != 2 || recv[r][2].src.size() != 2) ++bad;
    }
    ++maps;
  } while (std::next_permutation(perm, perm + 4));
  char what[160];
  std::snprintf(what, sizeof what,
                "route model: %d mappings, %d wrong slots, %d hops on a non p^1 / p^2 link", maps,
                bad, bad_links);
  check(maps == 24 && bad == 0 && bad_links == 0, what);
}

// ---------------------------------------------------------------- 3. size plan
void test_sizes() {
  using namespace onecat::comm;
  constexpr size_t kSlotRow = 16448;  // 16 heads x 512 x 2 B (O) + 16 x 4 B (LSE)
  constexpr size_t kCap = 20480;      // kHgMaxSliceBytes
  constexpr size_t kInPair = 81936, kInPairStamp = 86016, kAcross = 54784, kAcrossStamp = 55296;
  auto wire = [](size_t len, int planes) {  // 8-byte words of 3 payload halves
    return static_cast<size_t>(planes) * ((len / 2u + 2u) / 3u) * 8u;
  };
  for (int rows = 1; rows <= 9; ++rows) {
    const size_t total = kSlotRow * static_cast<size_t>(rows);
    size_t chunk = total;
    int32_t n = 1;
    if (total > kCap) n = hier_chunk_plan(total, kCap, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks,
                                          &chunk);
    const bool fits = n > 0;
    size_t maxlen = 0;
    for (int32_t i = 0; i < n; ++i) {
      const size_t len = n == 1 ? total : hier_chunk_len(total, chunk, n, i);
      if (len > maxlen) maxlen = len;
    }
    // in-pair hop: 2 planes always (the re-stamp writes the same 2 planes); cross hop: 1 plane,
    // 2 on a re-stamp launch.
    const size_t ip = wire(maxlen, 2), cr = wire(maxlen, 1), cr_st = wire(maxlen, 2);
    char what[200];
    if (rows <= 8) {
      std::snprintf(what, sizeof what,
                    "%d row(s): %zu B/slot, %d launch(es)/hop, max launch in-pair %zu B (<= %zu), "
                    "across %zu B / re-stamp %zu B (<= %zu / %zu)",
                    rows, total, n, ip, kInPair, cr, cr_st, kAcross, kAcrossStamp);
      check(fits && maxlen <= kCap && maxlen % 2 == 0 && ip <= kInPair && ip <= kInPairStamp &&
                cr <= kAcross && cr_st <= kAcrossStamp,
            what);
    } else {
      std::snprintf(what, sizeof what, "%d rows: %zu B/slot does not fit (falls back)", rows,
                    total);
      check(!fits, what);
    }
  }
}

// ---------------------------------------------------------------- 4. merge arithmetic
float rf16(float x) {  // round to nearest even FP16, back to float (normal + subnormal range)
  if (!std::isfinite(x)) return x;
  const float a = std::fabs(x);
  if (a >= 65520.0f) return std::copysign(INFINITY, x);
  int e;
  std::frexp(a, &e);
  const int exp = e - 1 < -14 ? -14 : e - 1;
  const float q = std::ldexp(1.0f, exp - 10);
  return std::copysign(std::nearbyint(a / q) * q, x);
}
double ulp16(double v) {
  const double a = std::fabs(v);
  if (a < 6.103515625e-05) return 5.960464477539063e-08;
  int e;
  std::frexp(a, &e);
  return std::ldexp(1.0, e - 11);
}

// Mirrors mla_dcp_pair_merge_kernel (thread 0 weights, per-dim fmaf a then b, one rounding).
void merge(float la, const float* Oa, float lb, const float* Ob, int D, float* Oo, float* Lo) {
  const bool ea = la > -1e20f, eb = lb > -1e20f;
  float m = -1e30f;
  if (ea) m = std::fmax(m, la);
  if (eb) m = std::fmax(m, lb);
  const float wa = ea ? std::exp(la - m) : 0.0f, wb = eb ? std::exp(lb - m) : 0.0f, z = wa + wb;
  const float inv = z > 0.0f ? 1.0f / z : 0.0f;
  const float L = z > 0.0f ? m + std::log(z) : -1e30f;
  for (int d = 0; d < D; ++d) {
    float acc = 0.0f;
    if (wa != 0.0f) acc = std::fma(wa, Oa[d], acc);
    if (wb != 0.0f) acc = std::fma(wb, Ob[d], acc);
    Oo[d] = rf16(acc * inv);  // Oo may alias Ob: Ob[d] is read before Oo[d] is written
  }
  *Lo = L;
}
// Mirrors mla_dcp_combine_invrope_kernel without the RoPE tail.
void combine(int ns, const float* lse, const float* const* O, float sink, int D, float* out) {
  float g = sink;
  for (int s = 0; s < ns; ++s) if (lse[s] > -1e20f) g = std::fmax(g, lse[s]);
  float z = sink > -1e20f ? std::exp(sink - g) : 0.0f, w[4];
  for (int s = 0; s < ns; ++s) {
    w[s] = lse[s] > -1e20f ? std::exp(lse[s] - g) : 0.0f;
    z += w[s];
  }
  const float inv = z > 0.0f ? 1.0f / z : 0.0f;
  for (int d = 0; d < D; ++d) {
    float a = 0.0f;
    for (int s = 0; s < ns; ++s) if (w[s] != 0.0f) a = std::fma(w[s], O[s][d], a);
    out[d] = rf16(a * inv);
  }
}

void test_merge() {
  constexpr int D = 512;
  std::mt19937 rng(20261220);
  std::normal_distribution<float> nO(0.0f, 1.0f), nL(6.0f, 3.0f), nS(0.0f, 2.0f);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  double max_now = 0, max_pf = 0;
  std::vector<float> O(4 * D), now(D), pf(D), slot0(D), slot2(D);
  for (int t = 0; t < 2048; ++t) {
    float lse[4];
    const float sink = nS(rng);
    for (int s = 0; s < 4; ++s) {
      lse[s] = u(rng) < 0.15f ? -1e30f : nL(rng);
      for (int d = 0; d < D; ++d) O[s * D + d] = rf16((t % 3 == 0 ? 30.0f : 1.0f) * nO(rng));
    }
    const float* Op[4] = {&O[0], &O[D], &O[2 * D], &O[3 * D]};
    combine(4, lse, Op, sink, D, now.data());
    // Rank 0 view: pair (0, 1) merged here, pair (2, 3) merged on rank 2 and sent across.
    std::vector<float> in_place(Op[1], Op[1] + D);  // slot 0 holds the partner's partial
    float L0, L2;
    merge(lse[0], Op[0], lse[1], in_place.data(), D, in_place.data(), &L0);
    merge(lse[2], Op[2], lse[3], Op[3], D, slot2.data(), &L2);
    const float* Pp[2] = {in_place.data(), slot2.data()};
    const float L[2] = {L0, L2};
    combine(2, L, Pp, sink, D, pf.data());
    double g = sink;
    for (int s = 0; s < 4; ++s) if (lse[s] > -1e20f) g = std::fmax(g, double(lse[s]));
    double z = std::exp(double(sink) - g), w[4];
    for (int s = 0; s < 4; ++s) {
      w[s] = lse[s] > -1e20f ? std::exp(double(lse[s]) - g) : 0.0;
      z += w[s];
    }
    for (int d = 0; d < D; ++d) {
      double r = 0, mag = 0;
      for (int s = 0; s < 4; ++s) {
        r += w[s] * O[s * D + d];
        mag += w[s] * std::fabs(O[s * D + d]);
      }
      r /= z;
      mag /= z;
      const double ul = ulp16(std::fmax(mag, std::fabs(r)));
      max_now = std::fmax(max_now, std::fabs(now[d] - r) / ul);
      max_pf = std::fmax(max_pf, std::fabs(pf[d] - r) / ul);
    }
  }
  char what[160];
  std::snprintf(what, sizeof what,
                "merge + 2-shard combine vs float64: max %.3f FP16 ulps of magnitude (<= 2; "
                "4-shard today %.3f, <= 0.51)",
                max_pf, max_now);
  check(max_pf <= 2.0 && max_now <= 0.51, what);
  float Oe[D], Le;
  std::vector<float> junk(D, 123.0f);
  merge(-1e30f, junk.data(), -1e30f, junk.data(), D, Oe, &Le);
  bool zero = true;
  for (int d = 0; d < D; ++d) zero = zero && Oe[d] == 0.0f;
  check(Le == -1e30f && zero, "two empty shards -> LSE -1e30, O 0 (garbage O never read)");
}

}  // namespace

int main() {
  test_refusals();
  test_routes();
  test_sizes();
  test_merge();
  std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "PASSED", g_fail, g_fail == 1 ? "" : "s");
  return g_fail ? 1 : 0;
}
