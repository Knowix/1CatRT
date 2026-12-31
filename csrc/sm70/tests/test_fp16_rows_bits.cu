// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-row-kernel — one GPU, no communicator: does a row get the same bits whatever the number
// of rows in the call? For the six FP16 GEMMs of a DeepSeek-V4.1 decode step (the shapes below), random
// FP16 inputs, rows = 1..8: row r of every call is compared with row r of the 4-row call (rows 4..7: with
// the same input placed at row 0 of a 4-row call). Prints the differing elements and the median launch time.
//
// Verdict (exit code): ratio-2 compressor, rows 2..8 all equal exactly when ONECAT_DSV41_COMP_ROWS8=1; with
// the switch off 5..8 rows must differ (control: the test can see the fault). The switch is read once per
// process, so run it twice. The other lines are information: which products depend on the row count.
//
// Manual target: run only under the lab GPU lock with the pre-flight.
// Usage: test_fp16_rows_bits [--iters 200] [--seed N] [--device 0]
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
#define CK(x)                                                                                       \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);       \
      std::exit(2);                                                                                 \
    }                                                                                               \
  } while (0)
#define OK(x)                                                                                       \
  do {                                                                                              \
    OnecatStatus s_ = (x);                                                                          \
    if (s_ != ONECAT_OK) {                                                                          \
      std::fprintf(stderr, "onecat status %d at %s:%d: %s\n", static_cast<int>(s_), __FILE__,       \
                   __LINE__, onecat_last_error());                                                  \
      std::exit(2);                                                                                 \
    }                                                                                               \
  } while (0)

struct Shape {
  const char* name;
  int n, k;
  bool f32;
  float alpha;
};
const Shape kShapes[] = {
    {"compressor r2 wkv/wgate", 512, 5120, true, 1.0f}, {"compressor r1 wkv", 512, 5120, false, 1.0f},
    {"indexer wk", 128, 512, false, 1.0f},              {"indexer wq_b", 4096, 1280, false, 1.0f},
    {"indexer weights_proj", 32, 5120, true, 1.0f / 64.0f}, {"lm_head shard", 32320, 5120, false, 1.0f}};

std::vector<__half> random_half(size_t n, float sigma, std::mt19937_64& rng) {
  std::normal_distribution<float> d(0.0f, sigma);
  std::vector<__half> v(n);
  for (auto& x : v) x = __float2half(d(rng));
  return v;
}
}  // namespace

int main(int argc, char** argv) {
  int iters = 200, device = 0;
  uint64_t seed = 20261221;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--iters")) iters = std::max(1, std::atoi(argv[i + 1]));
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[i + 1], nullptr, 10);
    else if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
    else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  const char* env = std::getenv("ONECAT_DSV41_COMP_ROWS8");
  const bool on = env != nullptr && !std::strcmp(env, "1");
  CK(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  OK(onecat_session_create(device, &sess));
  const OnecatStream st = onecat_session_compute_stream(sess);
  OnecatEvent e0 = nullptr, e1 = nullptr;
  OK(onecat_event_create(sess, true, &e0));
  OK(onecat_event_create(sess, true, &e1));
  std::mt19937_64 rng(seed);
  int comp_bad_2_4 = 0, comp_bad_5_8 = 0;
  std::printf("# COMP_ROWS8=%d iters=%d seed=%llu\n#shape\trows\tdiff_elems\tof\tmedian_us\n", on, iters,
              static_cast<unsigned long long>(seed));
  for (const Shape& s : kShapes) {
    const size_t esz = s.f32 ? 4 : 2, nk = static_cast<size_t>(s.n) * s.k, row = static_cast<size_t>(s.n) * esz;
    const auto w = random_half(nk, 0.02f, rng);
    const auto x = random_half(static_cast<size_t>(8) * s.k, 1.0f, rng);
    void *dw = nullptr, *dx = nullptr, *dy = nullptr;
    CK(cudaMalloc(&dw, nk * 2));
    CK(cudaMalloc(&dx, static_cast<size_t>(12) * s.k * 2));  // rows 0..7, then 0..3 again for the 4-row call at row 4
    CK(cudaMalloc(&dy, 8 * row));
    CK(cudaMemcpy(dw, w.data(), nk * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(static_cast<char*>(dx) + x.size() * 2, x.data(), static_cast<size_t>(4) * s.k * 2,
                  cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
    auto call = [&](int first, int m) {
      OnecatGemmFp16Desc d{};
      d.a = static_cast<const char*>(dx) + static_cast<size_t>(first) * s.k * 2;
      d.b = dw;
      d.c = dy;
      d.m = m;
      d.n = s.n;
      d.k = s.k;
      d.alpha = s.alpha;
      d.beta = 0.0f;
      d.out_fp32 = s.f32;
      d.accumulate_fp32 = true;
      OK(onecat_gemm_fp16(sess, &d, st));
    };
    auto fetch = [&](int m) {
      std::vector<uint8_t> h(m * row);
      CK(cudaDeviceSynchronize());
      CK(cudaMemcpy(h.data(), dy, h.size(), cudaMemcpyDeviceToHost));
      return h;
    };
    // Reference: rows 0..3 and 4..7, each as a 4-row call.
    std::vector<uint8_t> ref;
    for (int first : {0, 4}) {
      call(first, 4);
      const auto h = fetch(4);
      ref.insert(ref.end(), h.begin(), h.end());
    }
    for (int m = 1; m <= 8; ++m) {
      CK(cudaMemset(dy, 0x7f, 8 * row));
      call(0, m);
      const auto h = fetch(m);
      size_t diff = 0;
      for (size_t e = 0; e < static_cast<size_t>(m) * s.n; ++e) diff += std::memcmp(&h[e * esz], &ref[e * esz], esz) != 0;
      std::vector<float> us;
      for (int i = 0; i < iters + 10; ++i) {
        OK(onecat_event_record(e0, st));
        call(0, m);
        OK(onecat_event_record(e1, st));
        OK(onecat_stream_sync(st));
        float t = 0.0f;
        OK(onecat_event_elapsed_us(e0, e1, &t));
        if (i >= 10) us.push_back(t);
      }
      std::nth_element(us.begin(), us.begin() + us.size() / 2, us.end());
      std::printf("%s\t%d\t%zu\t%zu\t%.1f\n", s.name, m, diff, static_cast<size_t>(m) * s.n, us[us.size() / 2]);
      if (&s == &kShapes[0] && m >= 2) (m <= 4 ? comp_bad_2_4 : comp_bad_5_8) += diff != 0;
    }
    CK(cudaFree(dw));
    CK(cudaFree(dx));
    CK(cudaFree(dy));
  }
  const bool pass = comp_bad_2_4 == 0 && (on ? comp_bad_5_8 == 0 : comp_bad_5_8 == 4);
  std::printf("test_fp16_rows_bits: %s (switch %s: compressor r2 calls that differ, 2-4 rows %d, 5-8 rows %d of 4)\n",
              pass ? "PASS" : "FAIL", on ? "on" : "off", comp_bad_2_4, comp_bad_5_8);
  onecat_event_destroy(e0);
  onecat_event_destroy(e1);
  onecat_session_destroy(sess);
  return pass ? 0 : 1;
}
