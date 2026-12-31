// SPDX-License-Identifier: Apache-2.0
// CPU-only CTest of the row-owned residual transports: runs the code of comm/nvlink_row_owned.cuh that the GPU
// kernels run, with 4 ranks x B blocks as threads, shared stage buffers and release / acquire flags, over a chain of
// calls that alternate the two stage slots as the generation counter does. Checked:
//   - the owner's packed rows equal a literal copy of the flat all_reduce arithmetic, bit for bit (FP32, and FP16 with
//     one rounding), for every step length of the engine and every first row; packed rows outside the range stay;
//   - the gather writes every row of the range on every card, with one copy and with three, and nothing outside it;
//   - no word of a stage buffer is written by two ranks in one call, and no write lands outside a sender's room;
//   - the layout places every row once, as row_owned_layout.h says, and splits every end of a step evenly;
//   - packing a buffer in place by rising blocks (the engine's first split of a step) loses nothing;
//   - negative controls: another adding order, and one flipped input bit, are found.
#include "comm/nvlink_row_owned.cuh"
#include "row_owned_layout.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace onecat::comm;

namespace {
int g_fail = 0;
#define EXPECT(c, ...)                                 \
  do {                                                 \
    if (!(c)) {                                        \
      ++g_fail;                                        \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

struct W16 {
  uint32_t w[4];
};

float half_to_float(uint16_t h) {
  const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
  float f;
  if (e == 0) {
    f = std::ldexp(static_cast<float>(m), -24);
  } else {
    const uint32_t u = e == 31 ? 0x7F800000u | (m << 13) : ((e + 112) << 23) | (m << 13);
    std::memcpy(&f, &u, 4);
  }
  uint32_t u;
  std::memcpy(&u, &f, 4);
  u |= s;
  std::memcpy(&f, &u, 4);
  return f;
}

// Round to nearest, ties to even (as __float2half_rn); finite inputs.
uint16_t float_to_half(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint16_t s = static_cast<uint16_t>((u >> 16) & 0x8000u);
  const float a = std::fabs(f);
  if (a >= 65520.0f) return s | 0x7C00u;
  if (a < std::ldexp(1.0f, -14)) return s | static_cast<uint16_t>(std::nearbyint(std::ldexp(a, 24)));
  int e;
  const float m = std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
  const uint32_t q = static_cast<uint32_t>(std::nearbyint(std::ldexp(m, 11)));  // 1024..2048
  return s | static_cast<uint16_t>(((e + 13) << 10) + q);
}

struct Stage {
  std::vector<W16> in[2][kRoRanks];
  std::vector<std::atomic<uint8_t>> owner[2][kRoRanks];  // 1 + writer of a word in the current call
  std::vector<std::atomic<uint32_t>> flag[2][kRoRanks];  // [block * 4 + from]
  std::atomic<long> clash{0}, outside{0};
};

template <bool HALF>
struct CpuCtx {
  using V = W16;
  struct Acc {
    float a[HALF ? 8 : 4];
  };
  uint32_t first, step;
  Stage* st;
  int self, block;
  uint32_t gen;

  void put(V* p, V v) const {
    const uint32_t s = gen & 1u;
    bool hit = false;
    for (int r = 0; r < kRoRanks; ++r) {
      const W16* b = st->in[s][r].data();
      if (p >= b && p < b + kRoStageWords) {
        const uint8_t was = st->owner[s][r][static_cast<size_t>(p - b)].exchange(static_cast<uint8_t>(self + 1));
        st->clash += was != 0;
        hit = true;
      }
    }
    if (!hit) {
      ++st->outside;
      return;
    }
    *p = v;
  }
  V get(const V* p) const { return *p; }
  void barrier() const {
    auto* f = st->flag[gen & 1u];
    for (int p = 0; p < kRoRanks; ++p)
      if (p != self) f[p][static_cast<size_t>(block * kRoRanks + self)].store(gen, std::memory_order_release);
    for (int p = 0; p < kRoRanks; ++p)
      if (p != self)
        while (static_cast<int32_t>(f[self][static_cast<size_t>(block * kRoRanks + p)].load(
                                        std::memory_order_acquire) -
                                    gen) < 0)
          std::this_thread::yield();
  }
  Acc zero() const { return Acc{}; }
  void add(Acc& r, V v, bool is_rank0) const {
    if constexpr (HALF) {
      uint16_t h[8];
      std::memcpy(h, &v, 16);
      for (int i = 0; i < 8; ++i) r.a[i] = is_rank0 ? half_to_float(h[i]) : r.a[i] + half_to_float(h[i]);
    } else {
      float f[4];
      std::memcpy(f, &v, 16);
      for (int i = 0; i < 4; ++i) r.a[i] += f[i];
    }
  }
  V pack(const Acc& r) const {
    V v;
    if constexpr (HALF) {
      uint16_t h[8];
      for (int i = 0; i < 8; ++i) h[i] = float_to_half(r.a[i]);
      std::memcpy(&v, h, 16);
    } else {
      std::memcpy(&v, r.a, 16);
    }
    return v;
  }
};

constexpr int kBlocks = 3;

template <bool HALF, class F>
void run_all(Stage& st, uint32_t gen, F body) {
  for (int r = 0; r < kRoRanks; ++r)
    for (auto& o : st.owner[gen & 1u][r]) o.store(0, std::memory_order_relaxed);
  std::vector<std::thread> t;
  for (int r = 0; r < kRoRanks; ++r)
    for (int b = 0; b < kBlocks; ++b)
      t.emplace_back([&, r, b] {
        CpuCtx<HALF> c{static_cast<uint32_t>(b), kBlocks, &st, r, b, gen};
        W16* box[kRoRanks];
        for (int p = 0; p < kRoRanks; ++p) box[p] = st.in[gen & 1u][p].data();
        body(c, box, r);
      });
  for (auto& x : t) x.join();
}

std::vector<W16> random_words(size_t n, bool half, std::mt19937& g) {
  std::vector<W16> v(n);
  std::normal_distribution<float> d(0.0f, 1.0f);
  for (auto& w : v) {
    if (half) {
      uint16_t h[8];
      for (auto& x : h) x = g() % 97 == 0 ? 0x8000u : float_to_half(d(g) * (g() % 5 == 0 ? 1e-6f : 3.0f));
      std::memcpy(&w, h, 16);
    } else {
      float f[4];
      for (auto& x : f) x = g() % 97 == 0 ? -0.0f : d(g) * (g() % 5 == 0 ? 1e-7f : 3.0f);
      std::memcpy(&w, f, 16);
    }
  }
  return v;
}

// The flat kernels' arithmetic for one 16-byte word (nvlink_allreduce.cu), written out; `order` only for the control.
W16 flat_sum(const W16* v, bool half, const int* order) {
  W16 out;
  if (half) {
    uint16_t h[4][8], o[8];
    std::memcpy(h, v, 64);
    for (int i = 0; i < 8; ++i) {
      float a = half_to_float(h[order[0]][i]);
      for (int p = 1; p < 4; ++p) a += half_to_float(h[order[p]][i]);
      o[i] = float_to_half(a);
    }
    std::memcpy(&out, o, 16);
  } else {
    float f[4][4], o[4];
    std::memcpy(f, v, 64);
    for (int i = 0; i < 4; ++i) {
      float a = 0.0f;
      for (int p = 0; p < 4; ++p) a += f[order[p]][i];
      o[i] = a;
    }
    std::memcpy(&out, o, 16);
  }
  return out;
}

constexpr int kFlatOrder[4] = {0, 1, 2, 3};

// Rows [first, rows) of a step; `gw` words per group of 16 rows.
template <bool HALF>
void scatter_case(Stage& st, uint32_t& gen, int first, int rows, uint32_t gw, std::mt19937& g) {
  using namespace ro_layout;
  const RoRange rg{gw, static_cast<uint32_t>(first / kGroup), static_cast<uint32_t>(rows / kGroup)};
  const size_t room = static_cast<size_t>(kSlice / kGroup) * gw;
  std::vector<W16> x[kRoRanks], y[kRoRanks], was[kRoRanks];
  for (int r = 0; r < kRoRanks; ++r) {
    x[r] = random_words(static_cast<size_t>(rows / kGroup) * gw, HALF, g);
    was[r] = y[r] = random_words(room, HALF, g);
  }
  ++gen;
  run_all<HALF>(st, gen, [&](auto& c, W16* const* box, int r) {
    ro_scatter_add(c, box, x[r].data() + static_cast<size_t>(rg.first) * gw, y[r].data(), rg, r);
  });
  size_t wrong = 0, touched = 0, other_order = 0, seen = 0;
  constexpr int swapped[4] = {0, 2, 1, 3};
  std::vector<char> written(room * kRoRanks, 0);
  for (int group = first / kGroup; group < rows / kGroup; ++group) {
    const int q = pos_dealt(group * kGroup), r = owner(q);
    for (size_t i = 0; i < gw; ++i) {
      const size_t from = static_cast<size_t>(group) * gw + i, to = static_cast<size_t>(q % kSlice / kGroup) * gw + i;
      const W16 v[4] = {x[0][from], x[1][from], x[2][from], x[3][from]};
      const W16 want = flat_sum(v, HALF, kFlatOrder), alt = flat_sum(v, HALF, swapped);
      wrong += std::memcmp(&y[r][to], &want, 16) != 0;
      other_order += std::memcmp(&y[r][to], &alt, 16) != 0;
      written[static_cast<size_t>(r) * room + to] = 1;
      ++seen;
    }
  }
  for (size_t i = 0; i < written.size(); ++i)
    touched += !written[i] && std::memcmp(&y[i / room][i % room], &was[i / room][i % room], 16) != 0;
  EXPECT(wrong == 0 && touched == 0, "scatter %s rows %d..%d: %zu wrong words, %zu foreign words changed",
         HALF ? "fp16" : "fp32", first, rows, wrong, touched);
  if (seen > 4096)
    EXPECT(other_order > 0, "control: the order 0,2,1,3 was not told apart (%s)", HALF ? "fp16" : "fp32");
}

template <bool ONCE>
size_t gather_case(Stage& st, uint32_t& gen, int first, int rows, uint32_t gw, bool flip, std::mt19937& g) {
  using namespace ro_layout;
  const RoRange rg{gw, static_cast<uint32_t>(first / kGroup), static_cast<uint32_t>(rows / kGroup)};
  const size_t base = static_cast<size_t>(rg.first) * gw, end = static_cast<size_t>(rg.end) * gw;
  const std::vector<W16> truth = random_words(end + 7, false, g);
  std::vector<W16> packed[kRoRanks], b[kRoRanks];
  for (int r = 0; r < kRoRanks; ++r) {
    packed[r] = random_words(static_cast<size_t>(kSlice / kGroup) * gw, false, g);
    b[r] = random_words(end + 7, false, g);
    for (size_t i = 0; i < b[r].size(); ++i)
      if (i < base || i >= end) b[r][i] = truth[i];  // outside the range: must stay
  }
  for (int group = first / kGroup; group < rows / kGroup; ++group) {
    const int q = pos_dealt(group * kGroup);
    std::copy_n(truth.begin() + static_cast<long>(group) * gw, gw, packed[owner(q)].begin() + static_cast<long>(q % kSlice / kGroup) * gw);
  }
  if (flip) {
    const int q = pos_dealt(rows - kGroup);
    packed[owner(q)][static_cast<size_t>(q % kSlice / kGroup) * gw].w[0] ^= 1u;
  }
  ++gen;
  run_all<true>(st, gen, [&](auto& c, W16* const* box, int r) {
    ro_gather<ONCE>(c, box, packed[r].data(), b[r].data() + base, rg, r);
  });
  size_t wrong = 0;
  for (int r = 0; r < kRoRanks; ++r)
    for (size_t i = 0; i < truth.size(); ++i) wrong += std::memcmp(&b[r][i], &truth[i], 16) != 0;
  return wrong;
}
}  // namespace

int main() {
  std::mt19937 g(20261221);
  Stage st;
  for (int s = 0; s < 2; ++s)
    for (int r = 0; r < kRoRanks; ++r) {
      st.in[s][r].assign(kRoStageWords, W16{});
      st.owner[s][r] = std::vector<std::atomic<uint8_t>>(kRoStageWords);
      st.flag[s][r] = std::vector<std::atomic<uint32_t>>(static_cast<size_t>(kBlocks * kRoRanks));
    }
  uint32_t gen = 0;

  // The half conversions of this test, against every FP16 value.
  int conv = 0;
  for (uint32_t h = 0; h < 65536; ++h)
    if (((h >> 10) & 31u) != 31u) conv += float_to_half(half_to_float(static_cast<uint16_t>(h))) != h;
  EXPECT(conv == 0, "half round trip: %d wrong", conv);

  {
    using namespace ro_layout;
    std::vector<int> seen(kRows, 0);
    for (int r = 0; r < kRows; ++r) ++seen[static_cast<size_t>(pos_dealt(r))];
    for (int q = 0; q < kRows; ++q) EXPECT(seen[static_cast<size_t>(q)] == 1, "packed row %d used %d times", q, seen[static_cast<size_t>(q)]);
    for (int end = kGroup; end <= kRows; end += kGroup)
      for (int first = 0; first < end; first += kGroup) {
        constexpr uint32_t gw = 7;
        const RoRange rg{gw, static_cast<uint32_t>(first / kGroup), static_cast<uint32_t>(end / kGroup)};
        uint32_t sum = 0, lo = ~0u;
        for (int p = 0; p < kRanks; ++p) {
          const uint32_t n = ro_words(rg, p), w0 = ro_lo(p, rg.first) * gw;
          sum += n;
          lo = n < lo ? n : lo;
          for (uint32_t w = w0; w < w0 + n; ++w) {
            const int row = first + static_cast<int>(ro_at(rg, p, w) / gw) * kGroup;
            EXPECT(ro_at(rg, p, w) % gw == w % gw && row < end &&
                       pos_dealt(row) == p * kSlice + static_cast<int>(w / gw) * kGroup,
                   "rows %d..%d: packed word %u of card %d", first, end, w, p);
          }
        }
        EXPECT(sum == static_cast<uint32_t>(end - first) / 16u * gw && ro_most(rg) - lo <= gw,
               "rows %d..%d: %u words, cards hold %u to %u", first, end, sum, lo, ro_most(rg));
      }
    for (int p = 0; p < kRanks; ++p) {  // row_owned.rs, pack_rows: block 4 i + p to block i, i rising
      std::vector<int> v(kRows / kGroup);
      for (int i = 0; i < kRows / kGroup; ++i) v[static_cast<size_t>(i)] = i;
      for (int i = 0; i < kSlice / kGroup; ++i) v[static_cast<size_t>(i)] = v[static_cast<size_t>(4 * i + p)];
      for (int i = 0; i < kSlice / kGroup; ++i)
        EXPECT(v[static_cast<size_t>(i)] == 4 * i + p, "in-place packing, card %d, block %d holds %d", p, i, v[static_cast<size_t>(i)]);
    }
  }

  // Every step length and first row of the engine, narrow rows (the full width moves the same indices further).
  for (int rows = 400; rows <= 512; rows += 16)
    for (int first = 0; first < rows; first += 16) {
      scatter_case<false>(st, gen, first, rows, 9, g);
      scatter_case<true>(st, gen, first, rows, 5, g);
      EXPECT(gather_case<true>(st, gen, first, rows, 5, false, g) == 0, "gather, one copy, rows %d..%d", first, rows);
      EXPECT(gather_case<false>(st, gen, first, rows, 5, false, g) == 0, "gather, three copies, rows %d..%d", first, rows);
    }
  scatter_case<false>(st, gen, 0, 512, 16 * 1280, g);  // the engine's MoE sum: 5,120 FP32 per row
  scatter_case<true>(st, gen, 112, 496, 16 * 640, g);  // the engine's attention sum: 5,120 FP16 per row
  EXPECT(gather_case<true>(st, gen, 368, 496, 16 * 1920, false, g) == 0, "gather of a drafter capture");
  EXPECT(gather_case<true>(st, gen, 0, 496, 40, true, g) == 4, "control: a flipped bit must reach all four ranks");
  EXPECT(gather_case<false>(st, gen, 480, 496, 40, true, g) == 4, "control: a flipped bit, three copies, one group");
  EXPECT(st.clash == 0 && st.outside == 0, "stage words written twice %ld, outside %ld", st.clash.load(),
         st.outside.load());
  std::printf("test_row_owned_plan: %u calls, %d failures\n", gen, g_fail);
  return g_fail ? 1 : 0;
}
