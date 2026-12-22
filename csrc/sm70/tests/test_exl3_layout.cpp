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
// Regression for 09ae5814a, where capacity was (bytes - 6 * 256) / row_bytes
// and the query's exact size held S - 1 rows (T = 1 refused).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/types.h"

#include "kernels/moe/moe_exl3_layout.h"

#include <cstdint>
#include <cstdio>
#include <random>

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

}  // namespace

int main() {
  test_grouped_size_vs_capacity();
  test_capacity_maximal();
  test_per_slot_size();
  if (g_failures == 0) {
    std::printf("\n[PASS] test_exl3_layout (%ld checks)\n", g_checks);
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_layout: %d of %ld checks failed\n", g_failures, g_checks);
  return 1;
}
