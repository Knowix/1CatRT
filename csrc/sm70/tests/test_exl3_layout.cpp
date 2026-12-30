// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — CPU test (no GPU, no CUDA call) of the EXL3 MoE workspace layout:
//   1. onecat_moe_exl3_grouped_workspace_size(desc) gives a workspace whose
//      row capacity after the index arrays (the same rows_capacity() the
//      grouped forward uses) is exactly num_tokens * top_k, for T = 1 .. 512
//      at top_k 6 and several expert counts / shapes / ksplits, so the forward
//      never refuses ("too small for one token") or halves at that size; one
//      byte less holds one row less (the size is tight).
//   2. rows_capacity(bytes) is maximal: rows_layout(c) fits, rows_layout(c+1)
//      does not, over a sweep of byte counts.
//   3. onecat_moe_exl3_workspace_size (per-slot) still equals rows_layout(S).
//   4. decode3 (onecat_moe_exl3_forward3): the workspace size equals fwd3_layout,
//      arrays do not overlap, unsupported shapes are refused; the kernel's
//      compaction functions give the reference groups (build_groups_ref) for
//      T = 1 .. 8, E = 384, EP4 maps, 0 local experts, shared experts and more
//      than 8 slots per expert; its work items cover every (group, projection,
//      quarter, column group) once; its quarters are decode2's warp ranges.
// Regression for 09ae5814a, where capacity was (bytes - 6 * 256) / row_bytes
// and the query's exact size held S - 1 rows (T = 1 refused).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/types.h"

#include "kernels/moe/moe_exl3_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <vector>

namespace {

namespace lay = onecat::sm70::exl3_layout;

int g_failures = 0;
long g_checks = 0;

#define EXPECT(cond, ...)                                         \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(cond)) {                                                \
      if (g_failures < 20) {                                      \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                        \
        std::fprintf(stderr, "\n");                               \
      }                                                           \
      ++g_failures;                                               \
    }                                                             \
  } while (0)

OnecatMoeExl3Desc shape_desc(int T, int top_k, int E, int H, int I, int Z) {
  OnecatMoeExl3Desc d{};  // size queries read dimensions only
  d.num_tokens = T;
  d.num_experts = E;
  d.top_k = top_k;
  d.hidden_size = H;
  d.intermediate_size = I;
  d.ksplit = Z;
  d.uniform_k2 = 0;
  d.codebook = 2;  // mul1
  return d;
}

struct Shape {
  int H, I, Z, E;
};

void test_grouped_size_vs_capacity() {
  const Shape shapes[] = {
      {5120, 2304, 1, 96},  {5120, 2304, 2, 96}, {5120, 2304, 4, 384}, {5120, 2304, 8, 8},
      {1024, 512, 1, 8},    {1024, 512, 2, 8},   {1024, 512, 4, 8},    {128, 128, 1, 1},
  };
  const int top_k = 6;
  for (const Shape& sh : shapes) {
    long bad = 0;
    for (int T = 1; T <= 512; ++T) {
      const OnecatMoeExl3Desc d = shape_desc(T, top_k, sh.E, sh.H, sh.I, sh.Z);
      size_t bytes = 0;
      const OnecatStatus st = onecat_moe_exl3_grouped_workspace_size(&d, &bytes);
      EXPECT(st == ONECAT_OK, "size query status %d (T=%d)", static_cast<int>(st), T);
      const size_t S = static_cast<size_t>(T) * top_k;
      const size_t idx = lay::grouped_index_layout(S, sh.E).total;
      EXPECT(bytes > idx, "T=%d: size %zu <= index arrays %zu", T, bytes, idx);
      const size_t cap = lay::rows_capacity(bytes - idx, sh.H, sh.I, sh.Z);
      const size_t cap_less = lay::rows_capacity(bytes - idx - 1, sh.H, sh.I, sh.Z);
      const bool ok = cap == S && cap >= static_cast<size_t>(top_k) && cap_less == S - 1;
      EXPECT(ok, "H=%d I=%d Z=%d E=%d T=%d: size %zu -> capacity %zu (want %zu), -1 B -> %zu",
             sh.H, sh.I, sh.Z, sh.E, T, bytes, cap, S, cap_less);
      bad += !ok;
    }
    std::printf("[%s] grouped workspace size vs row capacity H=%d I=%d ksplit=%d E=%3d top_k=%d, T=1..512: %ld mismatches\n",
                bad ? "FAIL" : "PASS", sh.H, sh.I, sh.Z, sh.E, top_k, bad);
  }
}

void test_capacity_maximal() {
  std::mt19937_64 rng(0x1A70);
  const Shape shapes[] = {{5120, 2304, 1, 96}, {1024, 512, 4, 8}, {128, 128, 1, 1}};
  for (const Shape& sh : shapes) {
    long bad = 0;
    const size_t per_row = lay::row_bytes(sh.H, sh.I, sh.Z);
    for (int i = 0; i < 20000; ++i) {
      // around row boundaries and arbitrary sizes up to ~4K rows
      const size_t rows = rng() % 4096;
      const size_t bytes = (i & 1) ? rows * per_row + rng() % (8 * 256)
                                   : static_cast<size_t>(rng() % (4096 * per_row));
      const size_t c = lay::rows_capacity(bytes, sh.H, sh.I, sh.Z);
      const bool fits = lay::rows_layout(c, sh.H, sh.I, sh.Z).total <= bytes;
      const bool maximal = lay::rows_layout(c + 1, sh.H, sh.I, sh.Z).total > bytes;
      bad += !(fits && maximal);
      EXPECT(fits && maximal, "bytes %zu -> capacity %zu (fits %d, maximal %d)", bytes, c, fits, maximal);
    }
    std::printf("[%s] rows_capacity exact and maximal H=%d I=%d ksplit=%d: %ld of 20000 byte counts wrong\n",
                bad ? "FAIL" : "PASS", sh.H, sh.I, sh.Z, bad);
  }
}

void test_per_slot_size() {
  long bad = 0;
  for (int T = 1; T <= 512; ++T) {
    const OnecatMoeExl3Desc d = shape_desc(T, 6, 96, 5120, 2304, 1);
    size_t bytes = 0;
    const OnecatStatus st = onecat_moe_exl3_workspace_size(&d, &bytes);
    const bool ok = st == ONECAT_OK &&
                    bytes == lay::rows_layout(static_cast<size_t>(T) * 6, 5120, 2304, 1).total;
    bad += !ok;
    EXPECT(ok, "per-slot size T=%d: %zu", T, bytes);
  }
  std::printf("[%s] per-slot workspace size == rows_layout(T * top_k), T=1..512: %ld mismatches\n",
              bad ? "FAIL" : "PASS", bad);
}

// ---- decode3 ----

void test_fwd3_size() {
  long bad = 0;
  const Shape shapes[] = {{5120, 2304, 1, 96}, {5120, 2304, 2, 96}, {5120, 2304, 4, 384}, {1024, 512, 8, 8}};
  for (const Shape& sh : shapes) {
    for (int T = 1; T <= 42; ++T) {
      const OnecatMoeExl3Desc d = shape_desc(T, 6, sh.E, sh.H, sh.I, sh.Z);
      size_t bytes = 0;
      const OnecatStatus st = onecat_moe_exl3_workspace_size3(&d, &bytes);
      const lay::Fwd3Layout L = lay::fwd3_layout(T, 6, sh.H, sh.I, sh.Z);
      const size_t S = static_cast<size_t>(T) * 6;
      const bool ends = L.counters >= L.ctl + sizeof(lay::Ctl3) && L.groups >= L.counters + 8 &&
                        L.active >= L.groups + S * sizeof(lay::GroupDesc) &&
                        L.tok_off >= L.active + S * sizeof(lay::ActiveSlot) &&
                        L.rows >= L.tok_off + (static_cast<size_t>(T) + 1) * 4 &&
                        L.total == L.rows + L.r.total &&
                        L.r.total == lay::rows_layout(S, sh.H, sh.I, sh.Z == 1 ? 4 : sh.Z).total;
      const bool ok = st == ONECAT_OK && bytes == L.total && ends && L.rows % 256 == 0;
      bad += !ok;
      EXPECT(ok, "decode3 size H=%d I=%d Z=%d T=%d: %zu, layout %zu", sh.H, sh.I, sh.Z, T, bytes, L.total);
    }
  }
  struct Bad {
    int T, H, I, Z;
    OnecatStatus want;
  };
  // UNSUPPORTED = decode2 takes it; INVALID_ARG = no EXL3 forward does (not had128 blocks).
  for (const Bad& b : {Bad{43, 5120, 2304, 1, ONECAT_ERR_UNSUPPORTED} /* 258 slots */,
                       Bad{1, 5120, 2304, 8, ONECAT_ERR_UNSUPPORTED} /* 144 / 32 */,
                       Bad{1, 5120, 576, 1, ONECAT_ERR_INVALID_ARG}}) {
    const OnecatMoeExl3Desc d = shape_desc(b.T, 6, 96, b.H, b.I, b.Z);
    size_t bytes = 0;
    const bool ok = onecat_moe_exl3_workspace_size3(&d, &bytes) == b.want;
    bad += !ok;
    EXPECT(ok, "decode3 status for T=%d H=%d I=%d Z=%d", b.T, b.H, b.I, b.Z);
  }
  std::printf("[%s] decode3 workspace size == fwd3_layout, no overlap, unsupported shapes refused: %ld wrong\n",
              bad ? "FAIL" : "PASS", bad);
}

// Reference compaction, written from the definition: walk the slots; a slot
// joins the open group of its expert, or opens one when there is none or it is
// full. Groups are in the order of their first slot.
std::vector<lay::GroupDesc> build_groups_ref(const std::vector<int32_t>& e) {
  std::vector<lay::GroupDesc> out;
  std::map<int32_t, size_t> open;
  for (int s = 0; s < static_cast<int>(e.size()); ++s) {
    if (e[s] < 0) continue;
    const auto it = open.find(e[s]);
    if (it == open.end() || out[it->second].nrows == 8) {
      open[e[s]] = out.size();
      out.push_back({e[s], 1, {s, -1, -1, -1, -1, -1, -1, -1}});
    } else {
      lay::GroupDesc& g = out[it->second];
      g.rows[g.nrows++] = s;
    }
  }
  return out;
}

// The kernel's compact3 phases, thread by thread in a shuffled order.
bool compaction_ok(const std::vector<int32_t>& e, std::mt19937_64& rng) {
  const int S = static_cast<int>(e.size());
  std::vector<int> order(S);
  std::iota(order.begin(), order.end(), 0);
  std::shuffle(order.begin(), order.end(), rng);
  std::vector<int32_t> rank(S);
  for (const int s : order) rank[s] = lay::slot_rank(e.data(), s);
  const int ng = lay::leaders_before(rank.data(), S), na = lay::active_before(e.data(), S);
  std::vector<lay::GroupDesc> got(ng, lay::GroupDesc{-7, -7, {}});
  std::vector<int> active(na, -7);
  for (const int s : order) {
    if (e[s] < 0) continue;
    active[lay::active_before(e.data(), s)] = s;
    if (lay::rank_leads(rank[s])) lay::fill_group(e.data(), S, s, &got[lay::leaders_before(rank.data(), s)]);
  }
  const std::vector<lay::GroupDesc> ref = build_groups_ref(e);
  std::vector<int> aref;
  for (int s = 0; s < S; ++s) {
    if (e[s] >= 0) aref.push_back(s);
  }
  return active == aref && got.size() == ref.size() &&
         std::equal(got.begin(), got.end(), ref.begin(), [](const lay::GroupDesc& a, const lay::GroupDesc& b) {
           return a.expert == b.expert && a.nrows == b.nrows && std::equal(a.rows, a.rows + 8, b.rows);
         });
}

void test_compaction() {
  std::mt19937_64 rng(0x88);
  const int G = 384, top_k = 6;
  long bad = 0, cases = 0;
  const auto run = [&](const std::vector<int32_t>& e, const char* what) {
    const bool ok = compaction_ok(e, rng);
    ++cases;
    bad += !ok;
    EXPECT(ok, "compaction of %zu slots (%s)", e.size(), what);
  };
  for (const int T : {1, 2, 3, 4, 5, 8}) {
    for (int seed = 0; seed < 200; ++seed) {
      std::vector<int32_t> ids;
      for (int t = 0; t < T; ++t) {
        std::vector<int32_t> perm(seed % 3 ? G : 12);  // every third seed: heavy sharing
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        ids.insert(ids.end(), perm.begin(), perm.begin() + top_k);
      }
      for (int rank = 0; rank < 4; ++rank) {  // EP4 expert_map: owner = id % 4
        std::vector<int32_t> e(ids.size());
        for (size_t s = 0; s < ids.size(); ++s) e[s] = ids[s] % 4 == rank ? ids[s] / 4 : -1;
        run(e, "EP4");
      }
      run(ids, "all local");
    }
    const size_t S = static_cast<size_t>(T) * top_k;
    run(std::vector<int32_t>(S, -1), "0 local experts");
    std::vector<int32_t> one(S, -1);
    for (int t = 0; t < T; ++t) one[t * top_k + (t % top_k)] = 5;
    run(one, "every token on one expert");
    run(std::vector<int32_t>(S, 7), "all slots on one expert");
  }
  run(std::vector<int32_t>(lay::kMaxSlots3, 3), "256 slots on one expert");
  // By hand: 9 slots of one expert are a group of 8 and a group of 1.
  const auto nine = build_groups_ref(std::vector<int32_t>(9, 4));
  EXPECT(nine.size() == 2 && nine[0].nrows == 8 && nine[1].nrows == 1 && nine[1].rows[0] == 8, "9-slot split");
  std::printf("[%s] decode3 compaction == build_groups_ref: %ld of %ld cases wrong\n", bad ? "FAIL" : "PASS",
              bad, cases);
}

void test_work_items() {
  long bad = 0;
  for (const int Z : {1, 2, 4}) {
    for (const int nproj : {1, 2}) {
      for (int G = 0; G <= 48; ++G) {
        for (const int force : {0, 1, 2, 4}) {
          const int slices = lay::pick_slices(G, Z, force), ncol = nproj == 2 ? 18 : 40;
          const int planes = lay::planes3(Z), Q = lay::kQuarters * Z;
          const bool apart = lay::quarters_apart(slices, Z);
          bool ok = slices >= 1 && slices <= planes && Q % slices == 0 && (Z == 1 || slices == Z);
          std::vector<int> hits(static_cast<size_t>(G) * nproj * Q * ncol, 0);
          for (int it = 0; ok && it < G * nproj * slices * ncol; ++it) {
            const lay::WorkItem w = lay::work_item(it, nproj, slices, ncol);
            ok = w.group < G && w.proj < nproj && w.slice < slices && w.col < ncol;
            for (int q = w.slice * (Q / slices); ok && q < (w.slice + 1) * (Q / slices); ++q) {
              // Not apart: a slice is one split-K part (its 4 quarters share plane z).
              ok = (apart ? q : w.slice) < planes && (apart || q / lay::kQuarters == w.slice);
              if (ok) ++hits[((static_cast<size_t>(w.group) * nproj + w.proj) * Q + q) * ncol + w.col];
            }
          }
          for (const int h : hits) ok = ok && h == 1;
          bad += !ok;
          EXPECT(ok, "work items Z=%d nproj=%d G=%d slices=%d", Z, nproj, G, slices);
        }
      }
    }
  }
  std::printf("[%s] decode3 work items cover every quarter once, within the planes: %ld wrong\n",
              bad ? "FAIL" : "PASS", bad);
}

// decode2's k partition (ksplit_range, then warp_range), as in moe_exl3_v2.cu.
void test_quarters() {
  long bad = 0;
  for (const int k : {512, 1024, 2304, 5120}) {
    for (int Z = 1; Z <= 8; ++Z) {
      if (!lay::quarters_ok(k, Z)) continue;
      const int kt = k / 16, per = (kt + Z - 1) / Z, qlen = kt / (lay::kQuarters * Z);
      for (int z = 0; z < Z; ++z) {
        const int lo = std::min(z * per, kt), hi = std::min(lo + per, kt), len = hi - lo, pw = (len + 3) / 4;
        for (int w = 0; w < 4; ++w) {
          const int a = lo + std::min(w * pw, len), b = lo + std::min((w + 1) * pw, len), q = z * 4 + w;
          const bool ok = a == q * qlen && b == (q + 1) * qlen;
          bad += !ok;
          EXPECT(ok, "k=%d Z=%d quarter %d: decode2 [%d, %d), decode3 [%d, %d)", k, Z, q, a, b, q * qlen,
                 (q + 1) * qlen);
        }
      }
    }
  }
  EXPECT(lay::quarters_ok(5120, 1) && lay::quarters_ok(2304, 1) && lay::quarters_ok(2304, 4), "live shapes");
  std::printf("[%s] decode3 quarters == decode2 warp k-ranges: %ld wrong\n", bad ? "FAIL" : "PASS", bad);
}

}  // namespace

int main() {
  test_grouped_size_vs_capacity();
  test_capacity_maximal();
  test_per_slot_size();
  test_fwd3_size();
  test_compaction();
  test_work_items();
  test_quarters();
  if (g_failures == 0) {
    std::printf("\n[PASS] test_exl3_layout (%ld checks)\n", g_checks);
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_layout: %d of %ld checks failed\n", g_failures, g_checks);
  return 1;
}
