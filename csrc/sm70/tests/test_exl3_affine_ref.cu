// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// 1CatRT V2 — CPU check of the mul1 "affine hoist" maths (no GPU, no CUDA call):
//   y = sum_k w_k x_k,  w = h kInv + kBias   ->   y = kInv sum_k h_k x_k + kBias sum_k x_k
//   1. over all 65,536 states: h is an integer in [1024, 2044] that fp16 holds
//      exactly; the current kernel's fp16 weight is that affine value rounded.
//   2. dot products against fp64, k = 128 .. 81,920, four m8n8k4 slices of fp32
//      accumulation as in gemv2: the current kernel, (a) hoist with kInv applied to
//      the fp32 sum (what the kernels do), (b) hoist with x' kInv rounded to fp16,
//      (c) hoist with sum_k x' taken before x' is rounded to fp16. (a) must beat the
//      current kernel at every k; its error grows about as sqrt(k) (fp32 rounding).
//   3. split-K: the whole-row bias on partial 0 equals per-partial biases.
//   4. the bias has to go in before the output H128: afterwards it is not a constant.
// The mma's internal rounding is not documented; test_exl3_affine_hoist measures it.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "kernels/common/exl3_trellis.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using onecat::sm70::exl3::kMul1Bias;
using onecat::sm70::exl3::kMul1Inv;

int g_failures = 0;

#define EXPECT(cond, ...)                                       \
  do {                                                          \
    if (!(cond)) {                                              \
      std::fprintf(stderr, "[FAIL] line %d: ", __LINE__);       \
      std::fprintf(stderr, __VA_ARGS__);                        \
      std::fprintf(stderr, "\n");                               \
      ++g_failures;                                             \
    }                                                           \
  } while (0)

float bits_f(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}
float r16(double v) { return __half2float(__double2half(v)); }

int mul1_h(uint32_t s) {
  const uint32_t x = s * 0x83DCD12Du;
  return static_cast<int>(1024 + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24));
}
double affine(double h) { return h * static_cast<double>(kMul1Inv) + static_cast<double>(kMul1Bias); }

void test_codebook() {
  EXPECT(kMul1Inv == bits_f(0x1eee) && kMul1Bias == bits_f(0xc931), "constants are not the fp16 values");
  int lo = 1 << 20, hi = 0;
  double worst = 0.0, sum2 = 0.0, err2 = 0.0;
  for (uint32_t s = 0; s < 65536; ++s) {
    const int h = mul1_h(s);
    lo = std::min(lo, h);
    hi = std::max(hi, h);
    // decode2 builds the fp16 bit pattern 0x6400 + byte sum: one ulp = 1 in [1024, 2048).
    EXPECT(bits_f(static_cast<uint16_t>(0x6400 + h - 1024)) == static_cast<float>(h), "h %d not exact", h);
    const double w = affine(h), e = r16(w) - w;
    worst = std::max(worst, std::fabs(e));
    sum2 += w * w;
    err2 += e * e;
  }
  EXPECT(lo >= 1024 && hi <= 2044, "h out of range: %d .. %d", lo, hi);
  std::printf("[INFO] mul1: h in [%d, %d], weight RMS %.4f, step %.5f; fp16 rounding of the weight: max %.2e, relative RMS %.2e\n",
              lo, hi, std::sqrt(sum2 / 65536), kMul1Inv, worst, std::sqrt(err2 / sum2));
}

struct Err {
  double e2 = 0.0, y2 = 0.0, worst = 0.0;
  void add(double y, double ref) {
    e2 += (y - ref) * (y - ref);
    y2 += ref * ref;
    worst = std::max(worst, std::fabs(y - ref));
  }
  double rel() const { return std::sqrt(e2 / y2); }
};

void test_dot() {
  std::mt19937_64 rng(0xAF);
  std::normal_distribution<double> nd(0.0, 0.02);  // x' scale of the EXL3 MoE layers
  std::printf("[INFO] relative RMS error of y against fp64 on the stored fp16 x'\n");
  std::printf("[INFO] %8s %12s %12s %12s %12s\n", "k", "current", "(a) fp32", "(b) fp16 x", "(c) raw sum");
  for (const int k : {128, 512, 2304, 5120, 20480, 81920}) {
    Err cur, a, b, c;
    for (int rep = 0; rep < 400; ++rep) {
      double ref = 0.0, raw_sum = 0.0;
      float sc[4] = {}, sh[4] = {}, sb[4] = {}, sx = 0.f;
      for (int i = 0; i < k; ++i) {
        const double x_exact = nd(rng);
        const float x = r16(x_exact), xb = r16(static_cast<double>(x) * kMul1Inv);
        const int h = mul1_h(static_cast<uint32_t>(rng() & 0xffffu));
        const int slice = static_cast<int>(4LL * i / k);
        sc[slice] = std::fma(r16(affine(h)), x, sc[slice]);
        sh[slice] = std::fma(static_cast<float>(h), x, sh[slice]);
        sb[slice] = std::fma(static_cast<float>(h), xb, sb[slice]);
        sx += x;
        raw_sum += x_exact;
        ref += affine(h) * static_cast<double>(x);
      }
      auto total = [](const float (&s)[4]) { return ((s[0] + s[1]) + s[2]) + s[3]; };
      cur.add(total(sc), ref);
      a.add(std::fma(total(sh), kMul1Inv, sx * kMul1Bias), ref);
      b.add(total(sb) + sx * kMul1Bias, ref);
      c.add(std::fma(total(sh), kMul1Inv, static_cast<float>(raw_sum) * kMul1Bias), ref);
    }
    std::printf("[INFO] %8d %12.2e %12.2e %12.2e %12.2e\n", k, cur.rel(), a.rel(), b.rel(), c.rel());
    EXPECT(a.rel() < 0.25 * cur.rel(), "hoist (a) is not clearly more exact than the current kernel at k = %d", k);
    EXPECT(a.rel() < 5e-5, "hoist (a) relative error %.2e at k = %d", a.rel(), k);
  }
}

void test_split_and_hadamard() {
  std::mt19937_64 rng(0xB1);
  std::normal_distribution<float> nd(0.f, 0.02f);
  constexpr int k = 2304, n = 128;
  std::vector<float> x(k);
  for (float& v : x) v = r16(nd(rng));
  std::vector<double> ref(n, 0.0), before(n), after(n);
  std::vector<int> h(static_cast<size_t>(k) * n);
  for (int& v : h) v = mul1_h(static_cast<uint32_t>(rng() & 0xffffu));
  double sx = 0.0;
  for (const float v : x) sx += v;
  for (const int ks : {1, 2, 4, 5, 8}) {  // 144 k-tiles: 5 and 4 do not align with 128-chunks
    const int per = (k / 16 + ks - 1) / ks * 16;
    for (int c = 0; c < n; ++c) {
      double whole = kMul1Bias * sx, each = 0.0, y = 0.0;
      for (int z = 0; z < ks; ++z) {
        double p = 0.0, px = 0.0;
        for (int i = z * per; i < std::min((z + 1) * per, k); ++i) {
          p += static_cast<double>(h[static_cast<size_t>(i) * n + c]) * x[i];
          px += x[i];
        }
        whole += kMul1Inv * p;
        each += kMul1Inv * p + kMul1Bias * px;
      }
      for (int i = 0; i < k; ++i) y += affine(h[static_cast<size_t>(i) * n + c]) * x[i];
      EXPECT(std::fabs(whole - each) < 1e-9 && std::fabs(whole - y) < 1e-9, "split-K %d column %d", ks, c);
      ref[c] = y;
      before[c] = whole;
      after[c] = whole - kMul1Bias * sx;
    }
  }
  auto had = [](std::vector<double>& v) {
    for (int l = 1; l < n; l *= 2)
      for (int i = 0; i < n; ++i)
        if (!(i & l)) {
          const double p = v[i], q = v[i | l];
          v[i] = p + q;
          v[i | l] = p - q;
        }
    for (double& e : v) e /= std::sqrt(128.0);
  };
  had(ref);
  had(before);
  had(after);
  double eb = 0.0, ea = 0.0;
  for (int c = 0; c < n; ++c) {
    eb = std::max(eb, std::fabs(before[c] - ref[c]));
    ea = std::max(ea, std::fabs(after[c] + kMul1Bias * sx - ref[c]));
  }
  EXPECT(eb < 1e-9, "bias before H128: error %.2e", eb);
  EXPECT(ea > 1e-3, "bias after H128 should be wrong (error %.2e)", ea);
  std::printf("[INFO] split-K 1/2/4/5/8 exact; bias before H128: max error %.1e, after H128 (wrong): %.1e\n", eb, ea);
}

}  // namespace

int main() {
  test_codebook();
  test_dot();
  test_split_and_hadamard();
  if (g_failures == 0) {
    std::printf("[PASS] test_exl3_affine_ref\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_exl3_affine_ref: %d failure(s)\n", g_failures);
  return 1;
}
