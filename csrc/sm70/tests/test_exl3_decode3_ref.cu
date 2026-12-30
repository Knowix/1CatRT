// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — CPU reference test of the EXL3 decode3 block geometries (no GPU, no
// CUDA call): the index maths and window extraction are the kernels' own functions
// (exl3_decode2.cuh; exl3_tile3.cuh for the benchmark variants), run for all lanes,
// against a transcription of ExLlamaV3's bit stream.
//   0. production gemv3 (one class, 32 columns per block): the words every lane
//      loads give the reference weights, the four column blocks of a 128-column
//      group cover it once with the output columns the kernel stores to, and at
//      K2 = 4 words 1 and 2 are one aligned pair (read as uint2).
// Benchmark variants (test_exl3_decode3 --variant), 128 columns per block:
//   1. every uint4 of a k-tile group is loaded exactly once, into its own place;
//   2. the 16 windows of every lane, taken from the shared-memory image, give the
//      FP16 weights of the reference bit for bit; all 8 x 256 weights of the block
//      appear once (K2 = 2..5, every class);
//   3. the m8n8k4 D fragments cover 8 rows x 128 columns once, and the columns of a
//      quad pair are the ones its lanes decode;
//   4. perm_elem is a bijection and puts run u's A operand {pair u, pair u + 4} in
//      adjacent words;
//   5. the 32-lane butterfly of fwht128 is the 128-point Walsh-Hadamard transform.
// The mul1 codebook step itself (decode2<>) and the mma are device instructions: the
// table here is its transcription; test_exl3_decode3 checks them on a V100.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "tests/exl3_tile3.cuh"

#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace x3 = onecat::sm70::exl3;

int g_failures = 0;
long g_checks = 0;

#define EXPECT(cond, ...)                                           \
  do {                                                              \
    ++g_checks;                                                     \
    if (!(cond)) {                                                  \
      if (g_failures < 20) {                                        \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__);                          \
        std::fprintf(stderr, "\n");                                 \
      }                                                             \
      ++g_failures;                                                 \
    }                                                               \
  } while (0)

// ---- reference: ExLlamaV3 frac_k / tensor_core_perm / decode_3inst<mul1> ----

uint16_t h_bits(__half h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
float h2f(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

uint16_t ref_mul1(uint32_t s) {
  const uint32_t x = s * 0x83DCD12Du;
  const uint32_t sum = 0x6400u + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
  return h_bits(__double2half(static_cast<double>(h2f(static_cast<uint16_t>(sum))) * h2f(0x1eee) + h2f(0xc931)));
}

// Row-major 16 x 16 weights of one tile of 4 K2 words.
std::vector<uint16_t> ref_tile(const uint32_t* words, int k2) {
  std::vector<uint16_t> w(256);
  const int nw = 4 * k2, R = 32 * nw, ka = k2 >> 1;
  int end = 0;
  for (int i = 0; i < 256; ++i) {
    end += ka + ((k2 & 1) ? (i & 1) : 0);  // odd positions carry the half bit
    const int start = (end - 16 + R) % R, wi = start >> 5, o = start & 31;
    const uint64_t v = (static_cast<uint64_t>(words[wi]) << 32) | words[(wi + 1) % nw];
    const int t = i / 8, j = i % 8;
    const int row = (t % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1), col = t / 4 + 8 * (j >> 2);
    w[row * 16 + col] = ref_mul1(static_cast<uint32_t>((v >> (48 - o)) & 0xffffu));
  }
  return w;
}

// ---- the kernel's lanes ----

template <int K2, int CLS, int... I>
void lane_states(const uint32_t (&w)[x3::ClassGeo<K2, CLS>::kNW], uint32_t (&s)[16],
                 std::integer_sequence<int, I...>) {
  ((s[I] = x3::plan_win<K2, CLS, I, x3::ClassGeo<K2, CLS>::kNW>(w)), ...);
}

struct Block {
  std::vector<std::vector<uint16_t>> ref;  // 8 tiles
  std::vector<int> seen;                   // [8 * 256] weights
  std::vector<int> cells;                  // [8 * 128] D cells
  long wrong = 0;
};

template <int K2, int CLS>
void check_warp(int warp, const uint32_t* smem, Block& b) {
  constexpr int kNW = x3::ClassGeo<K2, CLS>::kNW;
  const int tile0 = x3::warp_tile0<K2>(warp);
  int bcol[4][8];
  for (int lane = 0; lane < 32; ++lane) {
    int w0, w1;
    x3::lane_words3<K2, CLS>(lane, tile0, w0, w1);
    uint32_t w[kNW], s[16];
    w[0] = smem[w0];
    for (int m = 1; m < kNW; ++m) w[m] = smem[w1 + m - 1];
    lane_states<K2, CLS>(w, s, std::make_integer_sequence<int, 16>{});
    const x3::LaneRole2<K2, CLS> r(lane);
    const int tile = tile0 + r.tile;
    bcol[r.q][r.j] = tile * 16 + r.c;
    for (int i = 0; i < 16; ++i) {
      // decode_run2: b[u][0] = rows 2u, 2u + 1; b[u][1] = rows 2u + 8, 2u + 9.
      const int u = i >> 2, row = 2 * u + (i & 1) + ((i & 2) ? 8 : 0);
      const uint16_t got = ref_mul1(s[i]), want = b.ref[tile][row * 16 + r.c];
      b.wrong += got != want;
      EXPECT(got == want, "K2=%d class %d warp %d lane %d window %d: %04x, want %04x", K2, CLS, warp, lane, i,
             got, want);
      ++b.seen[tile * 256 + row * 16 + r.c];
    }
  }
  for (int lane = 0; lane < 32; ++lane) {
    for (int i = 0; i < 8; ++i) {
      const int row = x3::d_row3(lane, i), col = x3::d_col3<K2>(CLS, tile0, lane, i);
      const int jj = ((i >> 2) & 1) * 4 + (lane & 2) + (i & 1);
      const bool ok = row >= 0 && row < 8 && col >= 0 && col < x3::kCols3 && col == bcol[(lane >> 2) & 3][jj];
      EXPECT(ok, "K2=%d class %d lane %d D[%d] -> row %d col %d", K2, CLS, lane, i, row, col);
      if (ok) ++b.cells[row * x3::kCols3 + col];
    }
  }
}

// Production: column block `cls` of an 8-n-tile group at `global` (gemv3_body's
// tile / word / output-column maths; C::kNumCls * 32 columns per class group).
template <int K2, int CLS>
void check_production(const uint32_t* global, const std::vector<std::vector<uint16_t>>& ref,
                      std::vector<int>& seen, std::vector<int>& cols, long& wrong) {
  using C = x3::ClassGeo<K2, CLS>;
  constexpr int kNW = C::kNW, kTW = x3::Geo<K2>::kTW;
  for (int block = CLS; block < 4; block += C::kNumCls) {
    const int group = block / C::kNumCls * C::kGroupTiles;
    int bcol[4][8];
    for (int lane = 0; lane < 32; ++lane) {
      const x3::LaneRole2<K2, CLS> r(lane);
      const int tile = group + r.tile, at = tile * kTW;
      uint32_t w[kNW], s[16];
      w[0] = global[at + (r.word0 < 0 ? kTW - 1 : r.word0)];
      for (int m = 1; m < kNW; ++m) w[m] = global[at + r.word0 + m];
      EXPECT(r.word0 + kNW <= kTW, "K2=%d class %d lane %d reads past its tile", K2, CLS, lane);
      EXPECT(K2 != 4 || kNW != 3 || (at + r.word0 + 1) % 2 == 0, "class %d lane %d: uint2 not aligned", CLS,
             lane);
      lane_states<K2, CLS>(w, s, std::make_integer_sequence<int, 16>{});
      bcol[r.q][r.j] = tile * 16 + r.c;
      for (int i = 0; i < 16; ++i) {
        const int row = 2 * (i >> 2) + (i & 1) + ((i & 2) ? 8 : 0);
        const bool same = ref_mul1(s[i]) == ref[tile][row * 16 + r.c];
        wrong += !same;
        EXPECT(same, "production K2=%d class %d lane %d window %d", K2, CLS, lane, i);
        ++seen[tile * 256 + row * 16 + r.c];
      }
    }
    for (int nn = 0; nn < 32; ++nn) {  // the column gemv3 stores red[..][nn] to
      const int q = nn >> 3, jj = nn & 7;
      const int tl = C::kOdd ? 2 * q + (jj >> 2) : q, gg = C::kOdd ? C::kB + 2 * (jj & 3) : jj;
      const int col = (group + tl) * 16 + 8 * C::kH + gg;
      EXPECT(col == bcol[q][jj], "production K2=%d class %d: column %d stored to %d", K2, CLS, bcol[q][jj], col);
      ++cols[col & 127];
    }
  }
}

template <int K2>
void check_rate(std::mt19937_64& rng) {
  using T = x3::Tile3<K2>;
  Block b;
  b.seen.assign(8 * 256, 0);
  b.cells.assign(8 * x3::kCols3, 0);
  std::vector<int> pseen(8 * 256, 0), pcols(128, 0);
  long rounds = 0, pwrong = 0;
  for (; rounds < 64; ++rounds) {
    std::vector<uint32_t> global(T::kGroupWords), smem(x3::kMaxGroupWords3, 0xDEADBEEFu);
    for (auto& v : global) v = static_cast<uint32_t>(rng());
    std::vector<int> loads(T::kGroupWords, 0);
    for (int lane = 0; lane < 32; ++lane) {
      for (int m = 0; m < T::kLoads; ++m) {
        if (!T::has_chunk(lane, m)) continue;
        for (int c = 0; c < 4; ++c) {
          const int at = 4 * (lane + 32 * m) + c;
          smem[at] = global[at];
          ++loads[at];
        }
      }
    }
    for (const int n : loads) EXPECT(n == 1, "K2=%d: a word is loaded %d times", K2, n);
    b.ref.clear();
    for (int t = 0; t < 8; ++t) b.ref.push_back(ref_tile(global.data() + t * T::kTW, K2));
    check_production<K2, 0>(global.data(), b.ref, pseen, pcols, pwrong);
    check_production<K2, 1>(global.data(), b.ref, pseen, pcols, pwrong);
    if constexpr (T::kOdd) {
      check_production<K2, 2>(global.data(), b.ref, pseen, pcols, pwrong);
      check_production<K2, 3>(global.data(), b.ref, pseen, pcols, pwrong);
    }
    for (int warp = 0; warp < 4; ++warp) {
      const int cls = x3::warp_class<K2>(warp);
      EXPECT(cls >= 0 && cls < (x3::ClassGeo<K2, 0>::kNumCls), "K2=%d warp %d class %d", K2, warp, cls);
      if (cls == 0) check_warp<K2, 0>(warp, smem.data(), b);
      if (cls == 1) check_warp<K2, 1>(warp, smem.data(), b);
      if constexpr (T::kOdd) {
        if (cls == 2) check_warp<K2, 2>(warp, smem.data(), b);
        if (cls == 3) check_warp<K2, 3>(warp, smem.data(), b);
      }
    }
  }
  bool ponce = true;
  for (const int n : pseen) ponce = ponce && n == rounds;
  for (const int n : pcols) ponce = ponce && n == rounds;
  EXPECT(ponce, "production K2=%d: weights or columns not covered exactly once", K2);
  std::printf("[%s] production K2=%d: %ld of %ld weights differ, coverage %s\n",
              pwrong == 0 && ponce ? "PASS" : "FAIL", K2, pwrong, rounds * 8 * 256, ponce ? "exact" : "WRONG");
  bool once = true;
  for (const int n : b.seen) once = once && n == rounds;
  for (const int n : b.cells) once = once && n == rounds;
  EXPECT(once, "K2=%d: weights or D cells not covered exactly once", K2);
  std::printf("[%s] variants K2=%d: %ld random k-tile groups, %d classes: %ld of %ld weights differ, coverage %s\n",
              b.wrong == 0 && once ? "PASS" : "FAIL", K2, rounds, x3::ClassGeo<K2, 0>::kNumCls, b.wrong,
              rounds * 8 * 256, once ? "exact" : "WRONG");
}

void check_perm() {
  std::vector<int> hit(5120, 0);
  for (int e = 0; e < 5120; ++e) {
    const int p = x3::perm_elem(e);
    EXPECT(p >= 0 && p < 5120 && (p >> 4) == (e >> 4), "perm_elem(%d) = %d", e, p);
    ++hit[p];
  }
  for (const int h : hit) EXPECT(h == 1, "perm_elem is not a bijection");
  for (int u = 0; u < 4; ++u) {  // half2 word 2u = pair u, word 2u + 1 = pair u + 4
    EXPECT(x3::perm_elem(2 * u) == 4 * u && x3::perm_elem(2 * u + 1) == 4 * u + 1, "pair %d", u);
    EXPECT(x3::perm_elem(2 * u + 8) == 4 * u + 2 && x3::perm_elem(2 * u + 9) == 4 * u + 3, "pair %d", u + 4);
  }
  std::printf("[%s] perm_elem\n", g_failures ? "FAIL" : "PASS");
}

// Transcription of fwht128 with the shuffles made explicit; small integers, so
// every sum is exact and the comparison is of bits.
void check_fwht(std::mt19937_64& rng) {
  long bad = 0;
  for (int round = 0; round < 50; ++round) {
    float in[128], v[32][4];
    for (float& x : in) x = static_cast<float>(static_cast<int>(rng() % 201) - 100);
    for (int l = 0; l < 32; ++l) {
      const float a = in[4 * l] + in[4 * l + 1], b = in[4 * l] - in[4 * l + 1];
      const float c = in[4 * l + 2] + in[4 * l + 3], d = in[4 * l + 2] - in[4 * l + 3];
      v[l][0] = a + c;
      v[l][1] = b + d;
      v[l][2] = a - c;
      v[l][3] = b - d;
    }
    for (int dl = 1; dl < 32; dl <<= 1) {
      float o[32][4];
      std::memcpy(o, v, sizeof(v));
      for (int l = 0; l < 32; ++l) {
        for (int i = 0; i < 4; ++i) v[l][i] = (l & dl) ? o[l ^ dl][i] - o[l][i] : o[l][i] + o[l ^ dl][i];
      }
    }
    for (int r = 0; r < 128; ++r) {
      float want = 0.f;
      for (int c = 0; c < 128; ++c) want += __builtin_parity(r & c) ? -in[c] : in[c];
      bad += v[r / 4][r % 4] != want;
    }
  }
  EXPECT(bad == 0, "fwht128 butterfly: %ld wrong", bad);
  std::printf("[%s] fwht128 butterfly == Sylvester H128: %ld wrong\n", bad ? "FAIL" : "PASS", bad);
}

}  // namespace

int main() {
  std::mt19937_64 rng(0xD3);
  check_rate<2>(rng);
  check_rate<3>(rng);
  check_rate<4>(rng);
  check_rate<5>(rng);
  check_perm();
  check_fwht(rng);
  if (g_failures == 0) {
    std::printf("\n[PASS] test_exl3_decode3_ref (%ld checks)\n", g_checks);
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_decode3_ref: %d of %ld checks failed\n", g_failures, g_checks);
  return 1;
}
