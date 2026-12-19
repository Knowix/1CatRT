// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — EXL3 trellis (ExLlamaV3) SM70 test & roofline suite:
//   1. codebook: device decode2<cb> == host reference for all 65536 states
//      (3INST, MCG, MUL1).
//   2. onecat_dequant_exl3_to_fp16 (What) bit-exact vs a host transcription
//      of ExLlamaV3 frac.cu / codebook.cuh / tensor_core_perm for every rate
//      K2 = 2..8, 10, 12, 14, 16 (K = 1 .. 8, half-integer 1.5 / 2.5 / 3.5),
//      plus column slicing; with apply_hadamard vs host fp64 reconstruct.
//   3. onecat_moe_exl3_gemv: one-hot inputs reproduce What bit-exactly for
//      K2 = 2..5 (per-slot, grouped, mixed-rate and uniform launches); random
//      inputs at DeepSeek-V4.1 expert shapes vs fp64 matmul over What.
//   4. onecat_moe_exl3_forward (mixed rates, -1 slots, swiglu clamp) vs host.
//   5. Optional: `test_exl3_moe --real <dir>` repeats 2-4 on real checkpoint
//      tensors, plus 10-repeat bit-determinism of every forward variant; `--bench` (or `--bench-only`) times the fused gemv / forward on one V100;
//      `--bench-ep <rates>` times an EP4-shaped decode layer (see bench_ep).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/common/exl3_trellis.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK_OK(expr)                                                     \
  do {                                                                     \
    OnecatStatus _st = (expr);                                             \
    if (_st != ONECAT_OK) {                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n",     \
                   __FILE__, __LINE__, #expr, static_cast<int>(_st),       \
                   onecat_last_error());                                   \
      ++g_failures;                                                        \
      return false;                                                        \
    }                                                                      \
  } while (0)

#define CHECK_CUDA(expr)                                                   \
  do {                                                                     \
    cudaError_t _e = (expr);                                               \
    if (_e != cudaSuccess) {                                               \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> cuda=%s\n", __FILE__,      \
                   __LINE__, #expr, cudaGetErrorString(_e));               \
      ++g_failures;                                                        \
      return false;                                                        \
    }                                                                      \
  } while (0)

#define EXPECT(cond, ...)                                                  \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);          \
      std::fprintf(stderr, __VA_ARGS__);                                   \
      std::fprintf(stderr, "\n");                                          \
      ++g_failures;                                                        \
      ok = false;                                                          \
    }                                                                      \
  } while (0)

constexpr int kCb3Inst = 0, kCbMcg = 1, kCbMul1 = 2;

// ---------------------------------------------------------------------------
// Host reference (transcribed from ExLlamaV3 sources, independent of the
// device helpers in exl3_trellis.cuh)
// ---------------------------------------------------------------------------

uint16_t h_bits(__half h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
__half bits_h(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return h;
}
float h2f(uint16_t b) { return __half2float(bits_h(b)); }

// codebook.cuh decode_3inst<cb>: one value from a 16-bit state, fp16 bits.
// fp16 hfma / hadd round once; the exact operand sums fit a double.
uint16_t ref_decode(int cb, uint32_t s) {
  if (cb == kCbMul1) {
    const uint32_t x = s * 0x83DCD12Du;
    const uint32_t sum = 0x6400u + (x & 0xffu) + ((x >> 8) & 0xffu) +
                         ((x >> 16) & 0xffu) + (x >> 24);
    const double h = h2f(static_cast<uint16_t>(sum));
    const double r = h * h2f(0x1eee) + h2f(0xc931);
    return h_bits(__double2half(r));
  }
  uint32_t x = cb == kCbMcg ? s * 0xCBAC1FEDu : s * 89226354u + 64248484u;
  x = (x & 0x8fff8fffu) ^ 0x3b603b60u;
  const double r = static_cast<double>(h2f(static_cast<uint16_t>(x & 0xffff))) +
                   static_cast<double>(h2f(static_cast<uint16_t>(x >> 16)));
  return h_bits(__double2half(r));
}

// exllamav3 exl3_lib/quantize.py tensor_core_perm: ring position -> row-major
// tile element.
std::vector<int> ref_perm() {
  std::vector<int> p(256);
  for (int t = 0; t < 32; ++t) {
    const int r0 = (t % 4) * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
    const int c0 = t / 4, c1 = c0 + 8;
    const int v[8] = {r0 * 16 + c0, r1 * 16 + c0, r2 * 16 + c0, r3 * 16 + c0,
                      r0 * 16 + c1, r1 * 16 + c1, r2 * 16 + c1, r3 * 16 + c1};
    for (int j = 0; j < 8; ++j) p[t * 8 + j] = v[j];
  }
  return p;
}

// frac.cu: D(i) = KA + bit (i mod 16) of MASK; S(i) = prefix sum; window =
// ring bits [S(i) - 16, S(i)) MSB-first. Integer K = MASK 0, half K = 0xAAAA
// (exllamav3 frac_k). For integer K this is exl3_dq.cuh dq(): start bit
// t * K + K - 16 (checked in test_reference_self_consistency).
struct RefRate {
  int ka;
  uint32_t mask;
  int bpb;  // bits per 16 positions
  explicit RefRate(int k2) {
    ka = k2 >> 1;
    mask = (k2 & 1) ? 0xAAAAu : 0u;
    bpb = 16 * ka + ((k2 & 1) ? 8 : 0);
  }
  int s_end(int i) const {
    int s = (i >> 4) * bpb;
    for (int j = 0; j <= (i & 15); ++j) s += ka + ((mask >> j) & 1);
    return s;
  }
};

uint32_t ref_window(const uint32_t* words, int nw, int start) {
  const int R = nw * 32;
  start %= R;
  if (start < 0) start += R;
  const int wi = start >> 5, o = start & 31;
  const uint64_t v = (static_cast<uint64_t>(words[wi]) << 32) | words[(wi + 1) % nw];
  return static_cast<uint32_t>((v >> (48 - o)) & 0xFFFFu);
}

// What [k, n] (fp16 bits) of an ExLlamaV3 trellis int16 [k/16, n/16, 8 K2].
std::vector<uint16_t> ref_dequant(const std::vector<uint16_t>& tr, int k, int n,
                                  int k2, int cb) {
  static const std::vector<int> perm = ref_perm();
  const RefRate rr(k2);
  const int nw = 4 * k2, ntn = n / 16;
  std::vector<int> start(256);
  for (int i = 0; i < 256; ++i) start[i] = rr.s_end(i) - 16;
  std::vector<uint16_t> lut(65536);
  for (uint32_t s = 0; s < 65536; ++s) lut[s] = ref_decode(cb, s);
  std::vector<uint16_t> w(static_cast<size_t>(k) * n);
  std::vector<uint32_t> words(nw);
  for (int tk = 0; tk < k / 16; ++tk) {
    for (int tn = 0; tn < ntn; ++tn) {
      const uint16_t* t16 = tr.data() + (static_cast<size_t>(tk) * ntn + tn) * 2 * nw;
      for (int m = 0; m < nw; ++m) {  // little-endian uint32 view of the int16 pairs
        words[m] = static_cast<uint32_t>(t16[2 * m]) | (static_cast<uint32_t>(t16[2 * m + 1]) << 16);
      }
      for (int i = 0; i < 256; ++i) {
        const int e = perm[i];
        w[static_cast<size_t>(tk * 16 + e / 16) * n + tn * 16 + e % 16] =
            lut[ref_window(words.data(), nw, start[i])];
      }
    }
  }
  return w;
}

void ref_fwht128(double* v, size_t stride) {
  for (int h = 1; h < 128; h <<= 1) {
    for (int i = 0; i < 128; i += 2 * h) {
      for (int j = i; j < i + h; ++j) {
        const double a = v[j * stride], b = v[(j + h) * stride];
        v[j * stride] = a + b;
        v[(j + h) * stride] = a - b;
      }
    }
  }
  for (int i = 0; i < 128; ++i) v[i * stride] *= 0.08838834764831845;
}

// ExLlamaV3 get_weight_tensor in fp64: had_l, *suh, had_r, *svh.
std::vector<double> ref_reconstruct(const std::vector<uint16_t>& what, int k, int n,
                                    const std::vector<uint16_t>& suh,
                                    const std::vector<uint16_t>& svh) {
  std::vector<double> w(what.size());
  for (size_t i = 0; i < w.size(); ++i) w[i] = h2f(what[i]);
  for (int kb = 0; kb < k; kb += 128) {
    for (int c = 0; c < n; ++c) ref_fwht128(&w[static_cast<size_t>(kb) * n + c], n);
  }
  for (int r = 0; r < k; ++r) {
    const double s = h2f(suh[r]);
    for (int c = 0; c < n; ++c) w[static_cast<size_t>(r) * n + c] *= s;
    for (int cb = 0; cb < n; cb += 128) ref_fwht128(&w[static_cast<size_t>(r) * n + cb], 1);
    for (int c = 0; c < n; ++c) w[static_cast<size_t>(r) * n + c] *= h2f(svh[c]);
  }
  return w;
}

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) p = nullptr;
  }
  // The ops run on the session's cudaStreamNonBlocking streams, which do not
  // order against the legacy stream: a pageable H2D cudaMemcpy may return
  // before its DMA lands, so finish it before any op can read the buffer.
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (p) cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }
  ~Dev() { if (p) cudaFree(p); }
  void assign(const std::vector<T>& h) {  // replace the buffer with a copy of h
    if (p) cudaFree(p);
    p = nullptr;
    n = h.size();
    if (cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) p = nullptr;
    if (p) cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  std::vector<T> get() const {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
  }
};

std::vector<uint16_t> random_trellis(std::mt19937_64& rng, int k, int n, int k2) {
  std::vector<uint16_t> t(static_cast<size_t>(k / 16) * (n / 16) * 8 * k2);
  for (auto& v : t) v = static_cast<uint16_t>(rng() & 0xffffu);
  return t;
}

// Sign-and-scale vector like ExLlamaV3 suh / svh (|s| in [lo, hi]).
std::vector<uint16_t> random_scales(std::mt19937_64& rng, int n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> s(n);
  for (auto& v : s) v = h_bits(__float2half_rn((rng() & 1) ? u(rng) : -u(rng)));
  return s;
}

std::vector<uint16_t> random_x(std::mt19937_64& rng, size_t count, float scale) {
  std::normal_distribution<float> nd(0.f, scale);
  std::vector<uint16_t> x(count);
  for (auto& v : x) v = h_bits(__float2half_rn(nd(rng)));
  return x;
}

__global__ void decode_all_kernel(uint16_t* out, int cb) {
  const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;  // pairs (s, s ^ 1)
  if (s >= 65536 / 2) return;
  using namespace onecat::sm70::exl3;
  uint32_t r;
  if (cb == kCbMul1) r = decode2<kCbMul1>(2 * s, 2 * s + 1);
  else if (cb == kCbMcg) r = decode2<kCbMcg>(2 * s, 2 * s + 1);
  else r = decode2<kCb3Inst>(2 * s, 2 * s + 1);
  out[2 * s] = static_cast<uint16_t>(r & 0xffff);
  out[2 * s + 1] = static_cast<uint16_t>(r >> 16);
}

struct ErrStat {
  double max_abs = 0, max_ref = 0, max_rel = 0, sse = 0, ssr = 0;
  void add(double got, double ref) {
    const double e = std::fabs(got - ref);
    max_abs = std::max(max_abs, e);
    max_ref = std::max(max_ref, std::fabs(ref));
    if (std::fabs(ref) > 1e-3) max_rel = std::max(max_rel, e / std::fabs(ref));
    sse += e * e;
    ssr += ref * ref;
  }
  double norm_rel() const { return ssr > 0 ? std::sqrt(sse / ssr) : std::sqrt(sse); }
};

// Bar for an fp32-accumulated dot product of length k against an fp64
// reference over the same fp16 operands: the rounding error of a k-term fp32
// sum grows like u * sqrt(k) (u = 2^-24, random-walk model), so the relative
// norm error must stay below u * sqrt(k) (4.3e-6 at k = 5120).
double fp32_sum_bound(int k) { return std::ldexp(1.0, -24) * std::sqrt(static_cast<double>(k)); }

// ONECAT_MOE_EXL3_DOT_HFMA2 bar (vs fp64 over the same fp16 operands): each
// 16-row k-tile partial is summed in fp16 (two HFMA2 chains of 4 + one HADD2,
// about 5 roundings of at most u = 2^-11 relative each), then accumulated in
// fp32. Independent rounding errors give norm_rel ~ u / sqrt(3) * sqrt(5)
// ~= 6e-4 (THEORETICAL); the bar allows about 3x that.
constexpr double kDotNormBar = 2e-3;
constexpr double kDotAbsBar = 1e-2;

// ---------------------------------------------------------------------------
// 1-2: codebook and dequant
// ---------------------------------------------------------------------------

bool test_reference_self_consistency() {
  bool ok = true;
  for (int bits = 1; bits <= 8; ++bits) {  // frac.cu ring == exl3_dq.cuh dq() for integer K
    const RefRate rr(2 * bits);
    for (int i = 0; i < 256; ++i) {
      EXPECT(rr.s_end(i) - 16 == i * bits + bits - 16, "integer K=%d pos %d", bits, i);
    }
  }
  for (int ka = 1; ka <= 3; ++ka) {  // dq8_half: window 7 of lane l ends at (4l + 4) * (2KA + 1)
    const RefRate rr(2 * ka + 1);
    for (int lane = 0; lane < 32; ++lane) {
      const int b2 = 2 * ka + 1, e7 = (4 * lane + 4) * b2;
      EXPECT(rr.s_end(8 * lane + 7) == e7, "half KA=%d lane %d", ka, lane);
      EXPECT(rr.s_end(8 * lane + 6) == e7 - (ka + 1), "half KA=%d w6", ka);
      EXPECT(rr.s_end(8 * lane + 5) == e7 - (2 * ka + 1), "half KA=%d w5", ka);
      EXPECT(rr.s_end(8 * lane + 4) == e7 - (3 * ka + 2), "half KA=%d w4", ka);
    }
  }
  std::printf("[%s] reference self-consistency (frac.cu ring vs dq / dq8_half offsets)\n",
              ok ? "PASS" : "FAIL");
  return ok;
}

bool test_codebooks() {
  bool ok = true;
  Dev<uint16_t> d(65536);
  for (int cb : {kCb3Inst, kCbMcg, kCbMul1}) {
    decode_all_kernel<<<128, 256>>>(d.p, cb);
    CHECK_CUDA(cudaDeviceSynchronize());
    const auto got = d.get();
    int bad = 0;
    for (uint32_t s = 0; s < 65536; ++s) bad += got[s] != ref_decode(cb, s);
    EXPECT(bad == 0, "codebook %d: %d of 65536 states differ", cb, bad);
    std::printf("[%s] codebook cb=%d: device == host for 65536 states (%d differ)\n",
                bad ? "FAIL" : "PASS", cb, bad);
  }
  return ok;
}

bool run_dequant(const std::vector<uint16_t>& tr, int k, int n, int k2, int cb,
                 int n_start, int n_count, const char* label, OnecatStream stream,
                 double* max_err_out = nullptr, bool transposed = false) {
  bool ok = true;
  const auto ref = ref_dequant(tr, k, n, k2, cb);
  Dev<uint16_t> dtr(tr), dout(static_cast<size_t>(k) * n_count);
  OnecatDequantExl3Desc d{};
  d.trellis = dtr.p;
  d.out_fp16 = dout.p;
  d.k = k;
  d.n_total = n;
  d.n_start = n_start;
  d.n_count = n_count;
  d.ldo = transposed ? k : n_count;
  d.k2 = k2;
  d.codebook = cb;
  d.apply_hadamard = false;
  d.out_transposed = transposed;
  CHECK_OK(onecat_dequant_exl3_to_fp16(&d, stream));
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto got = dout.get();
  size_t bad = 0;
  double max_err = 0;
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < n_count; ++c) {
      const uint16_t g = transposed ? got[static_cast<size_t>(c) * k + r]
                                    : got[static_cast<size_t>(r) * n_count + c];
      const uint16_t e = ref[static_cast<size_t>(r) * n + n_start + c];
      if (g != e && bad < 4) {
        std::fprintf(stderr, "  %s mismatch r=%d c=%d (tile %d,%d elem %d) got %04x want %04x\n", label,
                     r, n_start + c, r / 16, (n_start + c) / 16, (r % 16) * 16 + (n_start + c) % 16, g, e);
      }
      bad += g != e;
      max_err = std::max(max_err, static_cast<double>(std::fabs(h2f(g) - h2f(e))));
    }
  }
  EXPECT(bad == 0, "%s: %zu fp16 values differ (max abs err %.3g)", label, bad, max_err);
  std::printf("[%s] dequant What %-28s k=%d n=%d cols=[%d,%d) K2=%d cb=%d%s: %zu/%zu differ, max_abs_err=%.3g\n",
              bad ? "FAIL" : "PASS", label, k, n, n_start, n_start + n_count, k2, cb,
              transposed ? " transposed" : "", bad,
              static_cast<size_t>(k) * n_count, max_err);
  if (max_err_out) *max_err_out = max_err;
  return ok;
}

bool run_dequant_had(const std::vector<uint16_t>& tr, const std::vector<uint16_t>& suh,
                     const std::vector<uint16_t>& svh, int k, int n, int k2,
                     const char* label, OnecatStream stream, bool transposed = false) {
  bool ok = true;
  const auto what = ref_dequant(tr, k, n, k2, kCbMul1);
  const auto ref = ref_reconstruct(what, k, n, suh, svh);
  Dev<uint16_t> dtr(tr), dsuh(suh), dsvh(svh), dout(static_cast<size_t>(k) * n);
  Dev<float> scratch(static_cast<size_t>(k) * n);
  OnecatDequantExl3Desc d{};
  d.trellis = dtr.p;
  d.suh = dsuh.p;
  d.svh = dsvh.p;
  d.out_fp16 = dout.p;
  d.scratch = scratch.p;
  d.k = k;
  d.n_total = n;
  d.n_start = 0;
  d.n_count = n;
  d.ldo = transposed ? k : n;
  d.k2 = k2;
  d.codebook = kCbMul1;
  d.apply_hadamard = true;
  d.out_transposed = transposed;
  CHECK_OK(onecat_dequant_exl3_to_fp16(&d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto got = dout.get();
  ErrStat es;
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < n; ++c) {
      const size_t gi = transposed ? static_cast<size_t>(c) * k + r : static_cast<size_t>(r) * n + c;
      es.add(h2f(got[gi]), ref[static_cast<size_t>(r) * n + c]);
    }
  }
  EXPECT(es.max_abs <= 1e-3, "%s: reconstruct max abs err %.3g > 1e-3", label, es.max_abs);
  std::printf("[%s] dequant W=diag(suh)H.What.H diag(svh) %-20s k=%d n=%d K2=%d%s: max_abs_err=%.3g (max|W|=%.3g, norm_rel=%.3g)\n",
              es.max_abs <= 1e-3 ? "PASS" : "FAIL", label, k, n, k2, transposed ? " transposed" : "",
              es.max_abs, es.max_ref,
              es.norm_rel());
  return ok;
}

bool test_dequant(OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0xE13D);
  // DeepSeek-V4.1 shapes: routed gate / up [5120 x 2304] at K = 1 .. 2.5, dense
  // K = 5 / 6 at the same shape (shared expert), smaller shapes for the rest.
  for (int k2 : {2, 3, 4, 5, 10, 12}) {
    const auto tr = random_trellis(rng, 5120, 2304, k2);
    ok = run_dequant(tr, 5120, 2304, k2, kCbMul1, 0, 2304, "[320,144] mul1", stream) && ok;
  }
  for (int k2 : {6, 7, 8, 14, 16}) {
    const auto tr = random_trellis(rng, 512, 384, k2);
    ok = run_dequant(tr, 512, 384, k2, kCbMul1, 0, 384, "[32,24] mul1", stream) && ok;
  }
  for (int cb : {kCb3Inst, kCbMcg}) {
    for (int k2 : {2, 4, 6, 10, 12}) {
      const auto tr = random_trellis(rng, 512, 384, k2);
      ok = run_dequant(tr, 512, 384, k2, cb, 0, 384, "[32,24] 3inst/mcg", stream) && ok;
    }
  }
  {  // column slicing (head-style)
    const auto tr = random_trellis(rng, 256, 1024, 12);
    ok = run_dequant(tr, 256, 1024, 12, kCbMul1, 0, 1024, "slice-full", stream) && ok;
    ok = run_dequant(tr, 256, 1024, 12, kCbMul1, 384, 256, "slice", stream) && ok;
    ok = run_dequant(tr, 256, 1024, 12, kCbMul1, 384, 256, "slice", stream, nullptr, true) && ok;
  }
  {  // [out, in] (transposed) output with the Hadamard path
    const auto tr = random_trellis(rng, 512, 384, 10);
    const auto suh = random_scales(rng, 512, 0.005f, 0.05f);
    const auto svh = random_scales(rng, 384, 0.005f, 0.05f);
    ok = run_dequant_had(tr, suh, svh, 512, 384, 10, "[32,24]", stream, true) && ok;
  }
  for (int k2 : {10, 12, 3, 5}) {
    const auto tr = random_trellis(rng, 5120, 2304, k2);
    const auto suh = random_scales(rng, 5120, 0.005f, 0.05f);
    const auto svh = random_scales(rng, 2304, 0.005f, 0.05f);
    ok = run_dequant_had(tr, suh, svh, 5120, 2304, k2, "[320,144]", stream) && ok;
  }
  return ok;
}

// ---------------------------------------------------------------------------
// 3: fused gemv
// ---------------------------------------------------------------------------

struct ExpertSet {
  std::vector<uint16_t> words16;  // concatenated trellises
  std::vector<int64_t> offs;      // uint32-word offsets
  std::vector<int32_t> k2;
  std::vector<std::vector<uint16_t>> what;  // host What per expert
};

ExpertSet make_experts(std::mt19937_64& rng, int k, int n, const std::vector<int>& rates,
                       bool host_what = true) {
  ExpertSet s;
  for (int r : rates) {
    const auto tr = random_trellis(rng, k, n, r);
    s.offs.push_back(static_cast<int64_t>(s.words16.size() / 2));
    s.k2.push_back(r);
    s.words16.insert(s.words16.end(), tr.begin(), tr.end());
    if (host_what) s.what.push_back(ref_dequant(tr, k, n, r, kCbMul1));
  }
  return s;
}

struct GemvRun {
  int k, n, ksplit, uniform_k2;
  bool grouped;
  uint32_t flags = 0;  // ONECAT_MOE_EXL3_DOT_HFMA2 | ONECAT_MOE_EXL3_STRIP_MAJOR
};

// ExLlamaV3 native [k/16, n/16, 8 k2] -> strip-major [n/32, k/16, 2, 8 k2]
// (tile contents unchanged), per expert; offsets stay valid.
std::vector<uint16_t> to_strip_major(const std::vector<uint16_t>& w, const std::vector<int64_t>& offs,
                                     const std::vector<int32_t>& rates, int k, int n) {
  std::vector<uint16_t> o(w.size());
  const int kt = k / 16, nt = n / 16;
  for (size_t e = 0; e < offs.size(); ++e) {
    const size_t tw = 8 * static_cast<size_t>(rates[e]);  // uint16 per tile
    const size_t b = static_cast<size_t>(offs[e]) * 2;
    for (int tk = 0; tk < kt; ++tk) {
      for (int tn = 0; tn < nt; ++tn) {
        const size_t src = b + (static_cast<size_t>(tk) * nt + tn) * tw;
        const size_t dst = b + ((static_cast<size_t>(tn / 2) * kt + tk) * 2 + (tn & 1)) * tw;
        std::copy(w.begin() + src, w.begin() + src + tw, o.begin() + dst);
      }
    }
  }
  return o;
}

const char* flag_name(uint32_t f) {
  static char buf[64];
  std::snprintf(buf, sizeof buf, "%s%s%s%s", f ? "" : "mma", (f & ONECAT_MOE_EXL3_DOT_HFMA2) ? "dot" : "",
                (f & ONECAT_MOE_EXL3_GROUP_TOKENS) ? "+group" : "", (f & ONECAT_MOE_EXL3_STRIP_MAJOR) ? "+strip" : "");
  return buf;
}

// y[s] = x[s] @ What[slot_expert[s]] through the C ABI; returns summed partials.
bool run_gemv(const ExpertSet& es, const std::vector<int32_t>& slot_expert,
              const std::vector<uint16_t>& x, const GemvRun& g,
              std::vector<float>& y_out, OnecatStream stream) {
  const int S = static_cast<int>(slot_expert.size());
  Dev<uint16_t> dtr((g.flags & ONECAT_MOE_EXL3_STRIP_MAJOR)
                        ? to_strip_major(es.words16, es.offs, es.k2, g.k, g.n)
                        : es.words16),
      dx(x);
  Dev<int64_t> doffs(es.offs);
  Dev<int32_t> dk2(es.k2), dslot(slot_expert);
  Dev<float> dy(static_cast<size_t>(g.ksplit) * S * g.n);
  CHECK_CUDA(cudaMemset(dy.p, 0, dy.n * sizeof(float)));
  CHECK_CUDA(cudaDeviceSynchronize());  // legacy-stream memset vs non-blocking op stream
  std::vector<int32_t> gexp, grows;
  if (g.grouped) {  // bucket slots by expert, <= 8 rows per group
    for (int e = 0; e < static_cast<int>(es.offs.size()); ++e) {
      std::vector<int> rows;
      for (int s = 0; s < S; ++s) if (slot_expert[s] == e) rows.push_back(s);
      for (size_t i = 0; i < rows.size(); i += 8) {
        gexp.push_back(e);
        for (size_t m = 0; m < 8; ++m) grows.push_back(i + m < rows.size() ? rows[i + m] : -1);
      }
    }
  }
  Dev<int32_t> dgexp(gexp), dgrows(grows);
  OnecatMoeExl3GemvDesc d{};
  d.trellis = dtr.p;
  d.expert_offsets = doffs.p;
  d.expert_k2 = g.uniform_k2 ? nullptr : dk2.p;
  d.slot_expert = dslot.p;
  d.group_expert = g.grouped ? dgexp.p : nullptr;
  d.group_rows = g.grouped ? dgrows.p : nullptr;
  d.x = dx.p;
  d.y = dy.p;
  d.num_slots = S;
  d.num_groups = static_cast<int32_t>(gexp.size());
  d.k = g.k;
  d.n = g.n;
  d.ksplit = g.ksplit;
  d.uniform_k2 = g.uniform_k2;
  d.codebook = kCbMul1;
  d.flags = g.flags;
  CHECK_OK(onecat_moe_exl3_gemv(nullptr, &d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto y = dy.get();
  y_out.assign(static_cast<size_t>(S) * g.n, 0.f);
  for (int z = 0; z < g.ksplit; ++z) {
    for (size_t i = 0; i < y_out.size(); ++i) y_out[i] += y[z * y_out.size() + i];
  }
  return true;
}

bool test_gemv_onehot(OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0x0E1);
  const int k = 256, n = 64;
  const std::vector<int> rates = {2, 3, 4, 5};
  const ExpertSet es = make_experts(rng, k, n, rates);
  // slot s = expert (s / k), one-hot at row s % k: y[s] must be What row exactly
  const int S = k * static_cast<int>(rates.size());
  std::vector<int32_t> slot_expert(S);
  std::vector<uint16_t> x(static_cast<size_t>(S) * k, 0);
  for (int s = 0; s < S; ++s) {
    slot_expert[s] = s / k;
    x[static_cast<size_t>(s) * k + s % k] = h_bits(__float2half_rn(1.f));
  }
  constexpr uint32_t kDot = ONECAT_MOE_EXL3_DOT_HFMA2, kStrip = ONECAT_MOE_EXL3_STRIP_MAJOR;
  for (const GemvRun g : {GemvRun{k, n, 1, 0, false}, GemvRun{k, n, 3, 0, false},
                          GemvRun{k, n, 1, 0, true}, GemvRun{k, n, 2, 0, true},
                          GemvRun{k, n, 1, 0, false, kStrip}, GemvRun{k, n, 2, 0, true, kStrip},
                          GemvRun{k, n, 1, 0, false, kDot}, GemvRun{k, n, 3, 0, false, kDot | kStrip}}) {
    std::vector<float> y;
    if (!run_gemv(es, slot_expert, x, g, y, stream)) return false;
    size_t bad = 0;
    for (int s = 0; s < S; ++s) {
      const auto& w = es.what[s / k];
      for (int c = 0; c < n; ++c) {
        bad += y[static_cast<size_t>(s) * n + c] != h2f(w[static_cast<size_t>(s % k) * n + c]);
      }
    }
    EXPECT(bad == 0, "one-hot gemv (ksplit %d grouped %d): %zu values differ", g.ksplit, g.grouped, bad);
    std::printf("[%s] fused gemv one-hot, mixed K2={2,3,4,5} ksplit=%d %s %s: %zu/%d values differ from What\n",
                bad ? "FAIL" : "PASS", g.ksplit, g.grouped ? "grouped" : "per-slot", flag_name(g.flags), bad, S * n);
  }
  for (int r : rates) {  // uniform-rate kernels
    const ExpertSet eu = make_experts(rng, k, n, {r, r});
    std::vector<int32_t> se(2 * k);
    for (int s = 0; s < 2 * k; ++s) se[s] = s / k;
    std::vector<float> y;
    for (int mode = 0; mode < 3; ++mode) {
      const bool grouped = mode == 1;
      const uint32_t fl = mode == 2 ? kDot : 0u;
      if (!run_gemv(eu, se, std::vector<uint16_t>(x.begin(), x.begin() + 2 * k * k),
                    GemvRun{k, n, 1, r, grouped, fl}, y, stream)) {
        return false;
      }
      size_t bad = 0;
      for (int s = 0; s < 2 * k; ++s) {
        for (int c = 0; c < n; ++c) {
          bad += y[static_cast<size_t>(s) * n + c] !=
                 h2f(eu.what[s / k][static_cast<size_t>(s % k) * n + c]);
        }
      }
      EXPECT(bad == 0, "one-hot uniform K2=%d: %zu differ", r, bad);
      std::printf("[%s] fused gemv one-hot, uniform K2=%d %s %s: %zu/%d differ\n", bad ? "FAIL" : "PASS",
                  r, grouped ? "grouped" : "per-slot", flag_name(fl), bad, 2 * k * n);
    }
  }
  return ok;
}

bool test_gemv_random(OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0x5EED);
  for (const int k2 : {2, 3, 4, 5}) {
    for (const auto& shape : {std::pair<int, int>{5120, 2304}, std::pair<int, int>{2304, 5120}}) {
      const int k = shape.first, n = shape.second, S = 8;
      const ExpertSet es = make_experts(rng, k, n, {k2, k2, k2});
      std::vector<int32_t> slot_expert(S);
      for (int s = 0; s < S; ++s) slot_expert[s] = s % 3;
      const auto x = random_x(rng, static_cast<size_t>(S) * k, 1.f);
      std::vector<double> ref(static_cast<size_t>(S) * n, 0.0);
      for (int s = 0; s < S; ++s) {
        const auto& w = es.what[slot_expert[s]];
        double* yr = &ref[static_cast<size_t>(s) * n];
        for (int r = 0; r < k; ++r) {
          const double xv = h2f(x[static_cast<size_t>(s) * k + r]);
          const uint16_t* wr = &w[static_cast<size_t>(r) * n];
          for (int c = 0; c < n; ++c) yr[c] += xv * h2f(wr[c]);
        }
      }
      std::vector<float> y_native;
      for (const GemvRun g : {GemvRun{k, n, 1, 0, false}, GemvRun{k, n, 4, k2, false},
                              GemvRun{k, n, 1, 0, true},
                              GemvRun{k, n, 1, 0, false, ONECAT_MOE_EXL3_STRIP_MAJOR},
                              GemvRun{k, n, 1, 0, false, ONECAT_MOE_EXL3_DOT_HFMA2},
                              GemvRun{k, n, 4, k2, false, ONECAT_MOE_EXL3_DOT_HFMA2}}) {
        std::vector<float> y;
        if (!run_gemv(es, slot_expert, x, g, y, stream)) return false;
        if (g.ksplit == 1 && !g.grouped && g.flags == 0) y_native = y;
        if (g.flags == ONECAT_MOE_EXL3_STRIP_MAJOR) {  // same arithmetic, other address map
          size_t diff = 0;
          for (size_t i = 0; i < y.size(); ++i) diff += y[i] != y_native[i];
          EXPECT(diff == 0, "strip-major gemv K2=%d: %zu values differ from native", k2, diff);
        }
        ErrStat st;
        for (size_t i = 0; i < y.size(); ++i) st.add(y[i], ref[i]);
        const bool dot = (g.flags & ONECAT_MOE_EXL3_DOT_HFMA2) != 0;
        const bool pass = dot ? (st.norm_rel() <= kDotNormBar && st.max_abs <= kDotAbsBar * st.max_ref)
                              : (st.max_abs <= 1e-5 * st.max_ref + 1e-6 &&
                                 st.norm_rel() <= fp32_sum_bound(k));
        EXPECT(pass, "random gemv K2=%d k=%d n=%d: max_abs=%.3g max_ref=%.3g", k2, k, n, st.max_abs, st.max_ref);
        std::printf("[%s] fused gemv vs fp64 matmul over What, K2=%d k=%d n=%d S=%d ksplit=%d %s%s %s: max_abs=%.3g (max|y|=%.3g) max_rel=%.3g norm_rel=%.3g\n",
                    pass ? "PASS" : "FAIL", k2, k, n, S, g.ksplit, g.grouped ? "grouped" : "per-slot",
                    g.uniform_k2 ? " uniform" : " mixed", flag_name(g.flags), st.max_abs, st.max_ref,
                    st.max_rel, st.norm_rel());
      }
    }
  }
  return ok;
}

// ---------------------------------------------------------------------------
// 4: full forward
// ---------------------------------------------------------------------------

struct MoeWeights {
  int H, I, E;
  ExpertSet w1, w3, w2;
  std::vector<uint16_t> s1u, s1v, s3u, s3v, s2u, s2v;  // [E, dim] fp16 bits
};

double silu_clamped(double g, double u, double limit, double* uu) {
  if (limit > 0) {
    g = std::min(g, limit);
    u = std::min(std::max(u, -limit), limit);
  }
  *uu = u;
  return g / (1.0 + std::exp(-g));
}

// Host forward. round16 = emulate the kernel's fp16 storage of X' and H.
std::vector<double> ref_forward(const MoeWeights& m, const std::vector<uint16_t>& x,
                                const std::vector<int32_t>& ids, const std::vector<float>& wts,
                                int T, int top_k, float limit, bool round16) {
  const int H = m.H, I = m.I;
  auto rnd = [&](double v) { return round16 ? static_cast<double>(__half2float(__double2half(v))) : v; };
  std::vector<double> out(static_cast<size_t>(T) * H, 0.0);
  std::vector<double> xg(H), xu(H), yg(I), yu(I), h(I), yd(H);
  for (int t = 0; t < T; ++t) {
    for (int j = 0; j < top_k; ++j) {
      const int e = ids[t * top_k + j];
      if (e < 0) continue;
      for (int i = 0; i < H; ++i) {
        const double xv = h2f(x[static_cast<size_t>(t) * H + i]);
        xg[i] = xv * h2f(m.s1u[static_cast<size_t>(e) * H + i]);
        xu[i] = xv * h2f(m.s3u[static_cast<size_t>(e) * H + i]);
      }
      for (int b = 0; b < H; b += 128) { ref_fwht128(&xg[b], 1); ref_fwht128(&xu[b], 1); }
      for (int i = 0; i < H; ++i) { xg[i] = rnd(xg[i]); xu[i] = rnd(xu[i]); }
      std::fill(yg.begin(), yg.end(), 0.0);
      std::fill(yu.begin(), yu.end(), 0.0);
      const auto& wg = m.w1.what[e];
      const auto& wu = m.w3.what[e];
      for (int r = 0; r < H; ++r) {
        for (int c = 0; c < I; ++c) {
          yg[c] += xg[r] * h2f(wg[static_cast<size_t>(r) * I + c]);
          yu[c] += xu[r] * h2f(wu[static_cast<size_t>(r) * I + c]);
        }
      }
      for (int b = 0; b < I; b += 128) { ref_fwht128(&yg[b], 1); ref_fwht128(&yu[b], 1); }
      for (int c = 0; c < I; ++c) {
        double uu;
        const double g = yg[c] * h2f(m.s1v[static_cast<size_t>(e) * I + c]);
        const double u = yu[c] * h2f(m.s3v[static_cast<size_t>(e) * I + c]);
        const double sg = silu_clamped(g, u, limit, &uu);
        const double gg = limit > 0 ? std::min(g, static_cast<double>(limit)) : g;
        (void)gg;
        h[c] = sg * uu * h2f(m.s2u[static_cast<size_t>(e) * I + c]);
      }
      for (int b = 0; b < I; b += 128) ref_fwht128(&h[b], 1);
      for (int c = 0; c < I; ++c) h[c] = rnd(h[c]);
      std::fill(yd.begin(), yd.end(), 0.0);
      const auto& wd = m.w2.what[e];
      for (int r = 0; r < I; ++r) {
        for (int c = 0; c < H; ++c) yd[c] += h[r] * h2f(wd[static_cast<size_t>(r) * H + c]);
      }
      for (int b = 0; b < H; b += 128) ref_fwht128(&yd[b], 1);
      const double w = wts[t * top_k + j];
      for (int c = 0; c < H; ++c) {
        out[static_cast<size_t>(t) * H + c] += w * yd[c] * h2f(m.s2v[static_cast<size_t>(e) * H + c]);
      }
    }
  }
  return out;
}

struct FwdInputs {
  std::vector<uint16_t> x;
  std::vector<int32_t> ids;  // local expert ids, -1 = not this rank
  std::vector<float> wts;
};

FwdInputs make_inputs(const MoeWeights& m, int T, int top_k, unsigned seed, bool drop_one = true) {
  std::mt19937_64 rng(seed);
  FwdInputs in;
  const int E = m.E, S = T * top_k;
  in.x = random_x(rng, static_cast<size_t>(T) * m.H, 1.f);
  in.ids.resize(S);
  in.wts.resize(S);
  for (int t = 0; t < T; ++t) {
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < top_k; ++j) {
      in.ids[t * top_k + j] = perm[j % E];
      in.wts[t * top_k + j] = 0.1f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
    }
  }
  if (drop_one && S > 2) in.ids[1] = -1;  // a slot owned by another rank
  return in;
}

// One forward through the C ABI. use_map: pass global ids 4 e + 1 with an
// expert_map [4 E] (global 4 e + 2 = an expert of another rank, map -1).
bool gpu_forward(const MoeWeights& m, const FwdInputs& in, int T, int top_k, float limit,
                 int ksplit, uint32_t flags, bool use_map, std::vector<float>& out,
                 OnecatSession sess, OnecatStream stream) {
  const int H = m.H, I = m.I, E = m.E;
  const bool strip = (flags & ONECAT_MOE_EXL3_STRIP_MAJOR) != 0;
  std::vector<int32_t> ids = in.ids, map;
  if (use_map) {
    map.assign(static_cast<size_t>(4) * E, -1);
    for (int e = 0; e < E; ++e) map[4 * e + 1] = e;
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = ids[i] >= 0 ? 4 * ids[i] + 1 : 4 * (static_cast<int>(i) % E) + 2;
  }
  Dev<uint16_t> dx(in.x);
  Dev<uint16_t> d1(strip ? to_strip_major(m.w1.words16, m.w1.offs, m.w1.k2, H, I) : m.w1.words16);
  Dev<uint16_t> d3(strip ? to_strip_major(m.w3.words16, m.w3.offs, m.w3.k2, H, I) : m.w3.words16);
  Dev<uint16_t> d2(strip ? to_strip_major(m.w2.words16, m.w2.offs, m.w2.k2, I, H) : m.w2.words16);
  Dev<uint16_t> s1u(m.s1u), s1v(m.s1v), s3u(m.s3u), s3v(m.s3v), s2u(m.s2u), s2v(m.s2v);
  Dev<int64_t> o13(m.w1.offs), o2(m.w2.offs);
  Dev<int32_t> k13(m.w1.k2), k2(m.w2.k2), dids(ids), dmap(use_map ? map : std::vector<int32_t>(1, 0));
  Dev<float> dw(in.wts), dout(static_cast<size_t>(T) * H);
  OnecatMoeExl3Desc d{};
  d.hidden_states = dx.p;
  d.expert_ids = dids.p;
  d.expert_weights = dw.p;
  d.w1_trellis = d1.p;
  d.w3_trellis = d3.p;
  d.w2_trellis = d2.p;
  d.w13_offsets = o13.p;
  d.w13_k2 = k13.p;
  d.w2_offsets = o2.p;
  d.w2_k2 = k2.p;
  d.w1_suh = s1u.p;
  d.w1_svh = s1v.p;
  d.w3_suh = s3u.p;
  d.w3_svh = s3v.p;
  d.w2_suh = s2u.p;
  d.w2_svh = s2v.p;
  d.output = dout.p;
  d.num_tokens = T;
  d.num_experts = E;
  d.top_k = top_k;
  d.hidden_size = H;
  d.intermediate_size = I;
  d.ksplit = ksplit;
  d.uniform_k2 = 0;
  d.codebook = kCbMul1;
  d.swiglu_limit = limit;
  d.flags = flags;
  d.expert_map = use_map ? dmap.p : nullptr;
  size_t ws_bytes = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &ws_bytes));
  Dev<uint8_t> ws(ws_bytes);
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  CHECK_OK(onecat_moe_exl3_forward(sess, &d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  return true;
}

bool run_forward(const MoeWeights& m, int T, int top_k, float limit, int ksplit,
                 unsigned seed, const char* label, OnecatSession sess, OnecatStream stream,
                 uint32_t flags = 0) {
  bool ok = true;
  const FwdInputs in = make_inputs(m, T, top_k, seed);
  std::vector<float> got;
  if (!gpu_forward(m, in, T, top_k, limit, ksplit, flags, false, got, sess, stream)) return false;
  const auto ref16 = ref_forward(m, in.x, in.ids, in.wts, T, top_k, limit, true);
  const auto ref64 = ref_forward(m, in.x, in.ids, in.wts, T, top_k, limit, false);
  ErrStat a, b;
  for (size_t i = 0; i < got.size(); ++i) { a.add(got[i], ref16[i]); b.add(got[i], ref64[i]); }
  const bool dot = (flags & ONECAT_MOE_EXL3_DOT_HFMA2) != 0;
  const double bar = dot ? 3e-3 : 1e-3;
  const bool pass = a.norm_rel() <= bar && a.max_abs <= 1e-2 * a.max_ref;
  EXPECT(pass, "%s forward: norm_rel %.3g max_abs %.3g max_ref %.3g", label, a.norm_rel(), a.max_abs, a.max_ref);
  std::printf("[%s] forward %-14s T=%d top_k=%d ksplit=%d limit=%.1f %-10s: vs fp16-staged ref max_abs=%.3g (max|y|=%.3g) norm_rel=%.3g | vs pure fp64 ref max_abs=%.3g norm_rel=%.3g\n",
              pass ? "PASS" : "FAIL", label, T, top_k, ksplit, limit, flag_name(flags), a.max_abs,
              a.max_ref, a.norm_rel(), b.max_abs, b.norm_rel());
  return ok;
}

// Paths that must not change a single bit: token grouping (same per-row MMA
// chain), strip-major tiles (same arithmetic, other addresses), the expert
// map (EP ids), and their combination, against the plain per-slot forward.
bool test_forward_variants(const MoeWeights& m, int T, int top_k, int ksplit, unsigned seed,
                           const char* label, OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  const FwdInputs in = make_inputs(m, T, top_k, seed);
  std::vector<float> base;
  if (!gpu_forward(m, in, T, top_k, 10.f, ksplit, 0, false, base, sess, stream)) return false;
  struct V { uint32_t flags; bool map; };
  constexpr uint32_t kG = ONECAT_MOE_EXL3_GROUP_TOKENS, kS = ONECAT_MOE_EXL3_STRIP_MAJOR;
  for (const V v : {V{kG, false}, V{kS, false}, V{0, true}, V{kG | kS, true}}) {
    std::vector<float> y;
    if (!gpu_forward(m, in, T, top_k, 10.f, ksplit, v.flags, v.map, y, sess, stream)) return false;
    size_t diff = 0;
    for (size_t i = 0; i < y.size(); ++i) diff += y[i] != base[i];
    EXPECT(diff == 0, "%s forward %s%s: %zu values differ from per-slot", label, flag_name(v.flags),
           v.map ? "+map" : "", diff);
    std::printf("[%s] forward %-14s T=%d top_k=%d ksplit=%d %s%s == per-slot mma: %zu/%zu values differ\n",
                diff ? "FAIL" : "PASS", label, T, top_k, ksplit, flag_name(v.flags), v.map ? "+map" : "",
                diff, y.size());
  }
  return ok;
}

// Run-to-run determinism: the forward has no float atomics (split-K partials
// and the top-k expert combine are summed in a fixed order, the token grouping
// is an integer scan), so every repeat must give the same bits. Each repeat
// allocates fresh buffers and a fresh workspace. The FNV-1a hash is printed so
// two processes can be compared too.
uint64_t fnv1a(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const auto* b = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * sizeof(float); ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

bool test_determinism(const MoeWeights& m, const char* label, int reps, OnecatSession sess,
                      OnecatStream stream) {
  bool ok = true;
  constexpr uint32_t kD = ONECAT_MOE_EXL3_DOT_HFMA2, kG = ONECAT_MOE_EXL3_GROUP_TOKENS,
                     kS = ONECAT_MOE_EXL3_STRIP_MAJOR;
  struct V { uint32_t flags; bool map; };
  for (const int T : {1, 4, 8}) {
    const FwdInputs in = make_inputs(m, T, 4, 41 + T);
    for (const int ks : {1, 2, 4}) {
      for (const V v : {V{0, false}, V{kD, false}, V{kG, false}, V{kG | kS, true}}) {
        std::vector<float> first, y;
        if (!gpu_forward(m, in, T, 4, 10.f, ks, v.flags, v.map, first, sess, stream)) return false;
        int bad = 0;
        for (int r = 1; r < reps; ++r) {
          if (!gpu_forward(m, in, T, 4, 10.f, ks, v.flags, v.map, y, sess, stream)) return false;
          bad += std::memcmp(y.data(), first.data(), y.size() * sizeof(float)) != 0;
        }
        EXPECT(bad == 0, "%s determinism T=%d ksplit=%d %s%s: %d of %d repeats differ", label, T, ks,
               flag_name(v.flags), v.map ? "+map" : "", bad, reps - 1);
        std::printf("[%s] determinism %-14s T=%d top_k=4 ksplit=%d %-12s%-4s: %d/%d repeats differ from repeat 0, fnv1a=%016llx\n",
                    bad ? "FAIL" : "PASS", label, T, ks, flag_name(v.flags), v.map ? "+map" : "", bad,
                    reps - 1, static_cast<unsigned long long>(fnv1a(first)));
      }
    }
  }
  return ok;
}

bool test_forward(OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0xF0D);
  MoeWeights m;
  m.H = 5120;
  m.I = 2304;
  m.E = 6;
  const std::vector<int> r13 = {2, 3, 4, 3, 2, 3}, r2 = {3, 5, 4, 5, 3, 4};
  m.w1 = make_experts(rng, m.H, m.I, r13);
  m.w3 = make_experts(rng, m.H, m.I, r13);
  m.w2 = make_experts(rng, m.I, m.H, r2);
  m.s1u = random_scales(rng, m.E * m.H, 0.005f, 0.03f);
  m.s3u = random_scales(rng, m.E * m.H, 0.005f, 0.03f);
  m.s1v = random_scales(rng, m.E * m.I, 0.2f, 1.f);
  m.s3v = random_scales(rng, m.E * m.I, 0.2f, 1.f);
  m.s2u = random_scales(rng, m.E * m.I, 0.005f, 0.03f);
  m.s2v = random_scales(rng, m.E * m.H, 0.2f, 1.f);
  bool ok = run_forward(m, 4, 6, 10.f, 1, 11, "mixed-K2", sess, stream);
  ok = run_forward(m, 3, 4, 0.f, 2, 12, "mixed-K2", sess, stream) && ok;
  ok = run_forward(m, 4, 6, 10.f, 1, 11, "mixed-K2", sess, stream, ONECAT_MOE_EXL3_DOT_HFMA2) && ok;
  // T = 9 with top_k 6 of 6 experts: every expert has 9 slots -> 2 groups each
  ok = test_forward_variants(m, 9, 6, 1, 13, "mixed-K2", sess, stream) && ok;
  ok = test_forward_variants(m, 4, 5, 2, 14, "mixed-K2", sess, stream) && ok;
  return ok;
}

// ---------------------------------------------------------------------------
// 5: real checkpoint tensors (optional) and microbenchmark
// ---------------------------------------------------------------------------

bool read_file(const std::string& path, std::vector<uint16_t>& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(static_cast<size_t>(sz) / 2);
  const size_t got = std::fread(out.data(), 1, static_cast<size_t>(sz), f);
  std::fclose(f);
  return got == static_cast<size_t>(sz);
}

// <dir>/real_tensors.txt lines: <name> <k> <n> <k2>; files <name>.{trellis,suh,svh}.bin
bool test_real(const std::string& dir, OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  FILE* f = std::fopen((dir + "/real_tensors.txt").c_str(), "r");
  if (!f) {
    std::fprintf(stderr, "[FAIL] cannot open %s/real_tensors.txt\n", dir.c_str());
    ++g_failures;
    return false;
  }
  char name[256];
  int k, n, k2;
  std::mt19937_64 rng(0x4EA1);
  while (std::fscanf(f, "%255s %d %d %d", name, &k, &n, &k2) == 4) {
    std::vector<uint16_t> tr, suh, svh;
    const std::string base = dir + "/" + name;
    if (!read_file(base + ".trellis.bin", tr) || !read_file(base + ".suh.bin", suh) ||
        !read_file(base + ".svh.bin", svh)) {
      EXPECT(false, "missing files for %s", name);
      continue;
    }
    EXPECT(tr.size() == static_cast<size_t>(k / 16) * (n / 16) * 8 * k2, "%s: trellis size", name);
    double e0 = 0;
    ok = run_dequant(tr, k, n, k2, kCbMul1, 0, n, name, stream, &e0) && ok;
    suh.resize(k);
    svh.resize(n);
    ok = run_dequant_had(tr, suh, svh, k, n, k2, name, stream) && ok;
    if (k2 >= 2 && k2 <= 5) {
      ExpertSet es;
      es.words16 = tr;
      es.offs = {0};
      es.k2 = {k2};
      es.what.push_back(ref_dequant(tr, k, n, k2, kCbMul1));
      // T = 1 / 4 / 8 rows through this expert: default MMA path and the
      // DOT_HFMA2 path, both vs fp64 over What (the DOT error bar on real data).
      for (const int S : {1, 4, 8}) {
        const std::vector<int32_t> se(S, 0);
        const auto x = random_x(rng, static_cast<size_t>(S) * k, 1.f);
        std::vector<double> ref(static_cast<size_t>(S) * n, 0.0);
        for (int s = 0; s < S; ++s) {
          for (int r = 0; r < k; ++r) {
            const double xv = h2f(x[static_cast<size_t>(s) * k + r]);
            for (int c = 0; c < n; ++c) ref[static_cast<size_t>(s) * n + c] += xv * h2f(es.what[0][static_cast<size_t>(r) * n + c]);
          }
        }
        for (const uint32_t fl : {0u, ONECAT_MOE_EXL3_DOT_HFMA2}) {
          std::vector<float> y;
          if (!run_gemv(es, se, x, GemvRun{k, n, 1, 0, false, fl}, y, stream)) return false;
          ErrStat st;
          for (size_t i = 0; i < y.size(); ++i) st.add(y[i], ref[i]);
          const bool pass = fl ? (st.norm_rel() <= kDotNormBar && st.max_abs <= kDotAbsBar * st.max_ref)
                               : (st.max_abs <= 1e-5 * st.max_ref + 1e-6 &&
                                  st.norm_rel() <= fp32_sum_bound(k));
          EXPECT(pass, "%s real gemv %s max_abs %.3g norm_rel %.3g", name, flag_name(fl), st.max_abs, st.norm_rel());
          std::printf("[%s] fused gemv real %-34s K2=%d T=%d %-4s: max_abs=%.3g (max|y|=%.3g) max_rel=%.3g norm_rel=%.3g\n",
                      pass ? "PASS" : "FAIL", name, k2, S, flag_name(fl), st.max_abs, st.max_ref, st.max_rel,
                      st.norm_rel());
        }
      }
    }
  }
  std::fclose(f);
  // Real experts 0..3 of layer 0 through the full forward (if all present).
  MoeWeights m;
  m.H = 5120;
  m.I = 2304;
  m.E = 4;
  bool have = true;
  for (int e = 0; e < m.E && have; ++e) {
    const char* proj[3] = {"w1", "w3", "w2"};
    for (int p = 0; p < 3 && have; ++p) {
      const std::string base = dir + "/layers.0.ffn.experts." + std::to_string(e) + "." + proj[p];
      std::vector<uint16_t> tr, su, sv;
      have = read_file(base + ".trellis.bin", tr) && read_file(base + ".suh.bin", su) &&
             read_file(base + ".svh.bin", sv);
      if (!have) break;
      const int k = p < 2 ? m.H : m.I, n = p < 2 ? m.I : m.H;
      const int r = static_cast<int>(tr.size() / (static_cast<size_t>(k / 16) * (n / 16) * 8));
      ExpertSet& es = p == 0 ? m.w1 : p == 1 ? m.w3 : m.w2;
      es.offs.push_back(static_cast<int64_t>(es.words16.size() / 2));
      es.k2.push_back(r);
      es.words16.insert(es.words16.end(), tr.begin(), tr.end());
      es.what.push_back(ref_dequant(tr, k, n, r, kCbMul1));
      auto& vu = p == 0 ? m.s1u : p == 1 ? m.s3u : m.s2u;
      auto& vv = p == 0 ? m.s1v : p == 1 ? m.s3v : m.s2v;
      vu.insert(vu.end(), su.begin(), su.end());
      vv.insert(vv.end(), sv.begin(), sv.end());
    }
  }
  if (have) {
    std::printf("[INFO] real layer-0 experts 0..3 rates: w13 K2 = %d %d %d %d, w2 K2 = %d %d %d %d\n",
                m.w1.k2[0], m.w1.k2[1], m.w1.k2[2], m.w1.k2[3], m.w2.k2[0], m.w2.k2[1], m.w2.k2[2], m.w2.k2[3]);
    for (const int T : {1, 4, 8}) {
      for (const uint32_t fl : {0u, ONECAT_MOE_EXL3_DOT_HFMA2, ONECAT_MOE_EXL3_GROUP_TOKENS}) {
        if (T == 1 && fl == ONECAT_MOE_EXL3_GROUP_TOKENS) continue;
        ok = run_forward(m, T, 4, 10.f, 1, 21 + T, "real L0 e0-3", sess, stream, fl) && ok;
      }
    }
    ok = test_forward_variants(m, 8, 4, 1, 31, "real L0 e0-3", sess, stream) && ok;
    ok = test_determinism(m, "real L0 e0-3", 10, sess, stream) && ok;
  }
  return ok;
}

bool bench(OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0xBE);
  const int H = 5120, I = 2304, E = 64, top_k = 6;
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaStream_t cs = nullptr;
  std::printf("\n[BENCH] one V100, E=%d experts per rate, hidden=%d inter=%d top_k=%d; GB/s = trellis bytes read per call (each slot re-reads its expert) / time; HBM2 peak 900 GB/s\n",
              E, H, I, top_k);
  for (const int k2 : {2, 3, 4, 5}) {
    const std::vector<int> rates(E, k2);
    const ExpertSet w1 = make_experts(rng, H, I, rates, false);
    const ExpertSet w3 = make_experts(rng, H, I, rates, false);
    const ExpertSet w2 = make_experts(rng, I, H, rates, false);
    Dev<uint16_t> d1(w1.words16), d3(w3.words16), d2(w2.words16);
    Dev<int64_t> o13(w1.offs), o2(w2.offs);
    Dev<int32_t> kk(w1.k2);
    const auto su = random_scales(rng, E * H, 0.005f, 0.03f), sv = random_scales(rng, E * I, 0.2f, 1.f);
    const auto su2 = random_scales(rng, E * I, 0.005f, 0.03f), sv2 = random_scales(rng, E * H, 0.2f, 1.f);
    Dev<uint16_t> dsu(su), dsv(sv), dsu2(su2), dsv2(sv2);
    const double proj_bytes = static_cast<double>(H) * I * k2 / 16.0;  // bytes per expert projection
    for (const int T : {1, 4, 8}) {
      const int S = T * top_k;
      std::vector<int32_t> ids(S);
      std::vector<float> wts(S, 0.2f);
      for (int t = 0; t < T; ++t) {
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int j = 0; j < top_k; ++j) ids[t * top_k + j] = perm[j];
      }
      std::vector<int> uniq(ids.begin(), ids.end());
      std::sort(uniq.begin(), uniq.end());
      const int nuniq = static_cast<int>(std::unique(uniq.begin(), uniq.end()) - uniq.begin());
      Dev<int32_t> dids(ids);
      Dev<float> dw(wts), dout(static_cast<size_t>(T) * H);
      const auto x = random_x(rng, static_cast<size_t>(T) * H, 1.f);
      Dev<uint16_t> dx(x);
      for (const int ksplit : {1, 2, 4}) {
        OnecatMoeExl3Desc d{};
        d.hidden_states = dx.p; d.expert_ids = dids.p; d.expert_weights = dw.p;
        d.w1_trellis = d1.p; d.w3_trellis = d3.p; d.w2_trellis = d2.p;
        d.w13_offsets = o13.p; d.w13_k2 = kk.p; d.w2_offsets = o2.p; d.w2_k2 = kk.p;
        d.w1_suh = dsu.p; d.w1_svh = dsv.p; d.w3_suh = dsu.p; d.w3_svh = dsv.p;
        d.w2_suh = dsu2.p; d.w2_svh = dsv2.p; d.output = dout.p;
        d.num_tokens = T; d.num_experts = E; d.top_k = top_k; d.hidden_size = H;
        d.intermediate_size = I; d.ksplit = ksplit; d.uniform_k2 = 0; d.codebook = kCbMul1;
        d.swiglu_limit = 10.f;
        size_t wsb = 0;
        CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
        Dev<uint8_t> ws(wsb);
        d.workspace = ws.p;
        d.workspace_bytes = wsb;
        // gemv-only timing on the gate projection workspace input
        OnecatMoeExl3GemvDesc g{};
        Dev<uint16_t> gx(random_x(rng, static_cast<size_t>(S) * H, 1.f));
        Dev<float> gy(static_cast<size_t>(ksplit) * S * I);
        g.trellis = d1.p; g.expert_offsets = o13.p; g.expert_k2 = kk.p; g.slot_expert = dids.p;
        g.x = gx.p; g.y = gy.p; g.num_slots = S; g.k = H; g.n = I; g.ksplit = ksplit;
        g.codebook = kCbMul1;
        const int iters = 200;
        float ms_gemv[3] = {0, 0, 0}, ms_fwdv[3] = {0, 0, 0};
        for (int u = 0; u < 3; ++u) {
          g.uniform_k2 = u == 1 ? k2 : 0;
          g.flags = u == 2 ? ONECAT_MOE_EXL3_DOT_HFMA2 : 0u;
          for (int w = 0; w < 10; ++w) CHECK_OK(onecat_moe_exl3_gemv(sess, &g, stream));
          CHECK_CUDA(cudaDeviceSynchronize());
          cudaEventRecord(e0, cs);
          for (int it = 0; it < iters; ++it) CHECK_OK(onecat_moe_exl3_gemv(nullptr, &g, nullptr));
          cudaEventRecord(e1, cs);
          CHECK_CUDA(cudaEventSynchronize(e1));
          cudaEventElapsedTime(&ms_gemv[u], e0, e1);
          ms_gemv[u] /= iters;
        }
        const uint32_t fwd_flags[3] = {0u, ONECAT_MOE_EXL3_DOT_HFMA2, ONECAT_MOE_EXL3_GROUP_TOKENS};
        for (int u = 0; u < 3; ++u) {
          d.flags = fwd_flags[u];
          for (int w = 0; w < 10; ++w) CHECK_OK(onecat_moe_exl3_forward(nullptr, &d, nullptr));
          CHECK_CUDA(cudaDeviceSynchronize());
          cudaEventRecord(e0, cs);
          for (int it = 0; it < iters; ++it) CHECK_OK(onecat_moe_exl3_forward(nullptr, &d, nullptr));
          cudaEventRecord(e1, cs);
          CHECK_CUDA(cudaEventSynchronize(e1));
          cudaEventElapsedTime(&ms_fwdv[u], e0, e1);
          ms_fwdv[u] /= iters;
        }
        const double ms_fwd = ms_fwdv[0];
        const double gemv_bytes = S * proj_bytes, fwd_bytes = 3.0 * S * proj_bytes;
        std::printf("[BENCH] K=%.1f (K2=%d) T=%d S=%2d uniq=%2d ksplit=%d | gate gemv mixed %7.1f us %6.1f GB/s, uniform %7.1f us %6.1f GB/s, dot %7.1f us %6.1f GB/s | forward %7.1f us %6.1f GB/s (unique-expert bytes %6.1f GB/s), dot %7.1f us, group %7.1f us\n",
                    k2 / 2.0, k2, T, S, nuniq, ksplit, ms_gemv[0] * 1e3, gemv_bytes / ms_gemv[0] / 1e6,
                    ms_gemv[1] * 1e3, gemv_bytes / ms_gemv[1] / 1e6, ms_gemv[2] * 1e3,
                    gemv_bytes / ms_gemv[2] / 1e6, ms_fwd * 1e3,
                    fwd_bytes / ms_fwd / 1e6, 3.0 * nuniq * proj_bytes / ms_fwd / 1e6, ms_fwdv[1] * 1e3,
                    ms_fwdv[2] * 1e3);
      }
    }
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return true;
}

}  // namespace

// EP4-shaped decode benchmark: each of 4 GPUs owns whole experts (owner =
// global id % 4, 96 of 384), every token picks 6 distinct experts uniformly.
// All 4 owners run here, one after another, on one V100; per routing draw the
// layer's MoE time is the slowest owner (the ranks run in parallel). Expert
// rates come from <rates> (lines "e k2_w13 k2_w2", e.g. Mia layer 0); trellis
// contents are random (speed does not depend on them).
bool bench_ep(const std::string& rates_path, OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  const int H = 5120, I = 2304, NE = 384, NO = 4, top_k = 6, draws = 64;
  std::vector<int> r13(NE, 3), r2(NE, 3);
  {
    FILE* f = std::fopen(rates_path.c_str(), "r");
    if (!f) {
      std::fprintf(stderr, "[FAIL] cannot open %s\n", rates_path.c_str());
      ++g_failures;
      return false;
    }
    int e, a, b, n = 0;
    while (std::fscanf(f, "%d %d %d", &e, &a, &b) == 3) {
      if (e >= 0 && e < NE) { r13[e] = a; r2[e] = b; ++n; }
    }
    std::fclose(f);
    EXPECT(n == NE, "rates file has %d of %d experts", n, NE);
  }
  struct Owner {
    std::vector<int32_t> map, k13, k2;
    std::vector<int64_t> o13, o2;
    Dev<uint32_t> w1, w3, w2;
    Dev<uint16_t> su1, sv1, su3, sv3, su2, sv2;
    Dev<int64_t> do13, do2;
    Dev<int32_t> dk13, dk2, dmap;
    double bytes = 0;
  };
  std::vector<Owner> own(NO);
  uint64_t st = 0x9E3779B97F4A7C15ull;
  auto fill = [&](Dev<uint32_t>& d, size_t words) {  // xorshift junk, device-side size only matters
    std::vector<uint32_t> h(words);
    for (auto& v : h) { st ^= st << 13; st ^= st >> 7; st ^= st << 17; v = static_cast<uint32_t>(st); }
    d.assign(h);
  };
  std::mt19937_64 rng(0xEB4);
  for (int o = 0; o < NO; ++o) {
    Owner& w = own[o];
    w.map.assign(NE, -1);
    int64_t a13 = 0, a2 = 0;
    for (int e = o; e < NE; e += NO) {
      w.map[e] = static_cast<int32_t>(w.k13.size());
      w.k13.push_back(r13[e]);
      w.k2.push_back(r2[e]);
      w.o13.push_back(a13);
      w.o2.push_back(a2);
      a13 += static_cast<int64_t>(H / 16) * (I / 16) * 4 * r13[e];
      a2 += static_cast<int64_t>(I / 16) * (H / 16) * 4 * r2[e];
    }
    const int El = static_cast<int>(w.k13.size());
    w.bytes = 4.0 * (2 * a13 + a2);
    fill(w.w1, a13);
    fill(w.w3, a13);
    fill(w.w2, a2);
    auto sc = [&](Dev<uint16_t>& d, int n, float lo, float hi) {
      d.assign(random_scales(rng, n, lo, hi));
    };
    sc(w.su1, El * H, 0.005f, 0.03f); sc(w.su3, El * H, 0.005f, 0.03f); sc(w.su2, El * I, 0.005f, 0.03f);
    sc(w.sv1, El * I, 0.2f, 1.f); sc(w.sv3, El * I, 0.2f, 1.f); sc(w.sv2, El * H, 0.2f, 1.f);
    w.do13.assign(w.o13);
    w.do2.assign(w.o2);
    w.dk13.assign(w.k13);
    w.dk2.assign(w.k2);
    w.dmap.assign(w.map);
  }
  std::printf("\n[EPBENCH] EP4 on one V100: 4 owners x 96 experts (owner = id %% 4), rates from %s, uniform 6-of-384 routing, %d draws per T; layer time = slowest owner per draw\n",
              rates_path.c_str(), draws);
  for (int o = 0; o < NO; ++o) {
    std::printf("[EPBENCH] owner %d: routed bytes %.1f MiB (w1+w3+w2 trellis)\n", o, own[o].bytes / 1048576.0);
  }
  struct Cfg { uint32_t flags; int ksplit; };
  constexpr uint32_t kD = ONECAT_MOE_EXL3_DOT_HFMA2, kG = ONECAT_MOE_EXL3_GROUP_TOKENS;
  const Cfg cfgs[] = {{0, 1}, {0, 2}, {0, 4}, {kD, 1}, {kD, 2}, {kD, 4}, {kG, 1}, {kG, 2}, {kG, 4}};
  cudaStream_t cs = nullptr;
  for (const int T : {1, 4, 8}) {
    const int S = T * top_k;
    // routing draws: global ids, 6 distinct per token
    std::vector<std::vector<int32_t>> ids(draws, std::vector<int32_t>(S));
    std::vector<double> local_slots(NO, 0.0);
    int max_local = 0;
    for (int r = 0; r < draws; ++r) {
      for (int t = 0; t < T; ++t) {
        std::vector<int> pick;
        while (static_cast<int>(pick.size()) < top_k) {
          const int e = static_cast<int>(rng() % NE);
          if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int j = 0; j < top_k; ++j) ids[r][t * top_k + j] = pick[j];
      }
      for (int o = 0; o < NO; ++o) {
        int c = 0;
        for (int v : ids[r]) c += v % NO == o;
        local_slots[o] += c;
        max_local = std::max(max_local, c);
      }
    }
    std::vector<int32_t> flat;
    for (const auto& v : ids) flat.insert(flat.end(), v.begin(), v.end());
    Dev<int32_t> dids(flat);
    const auto x = random_x(rng, static_cast<size_t>(T) * H, 1.f);
    Dev<uint16_t> dx(x);
    Dev<float> dw(std::vector<float>(S, 1.f / top_k)), dout(static_cast<size_t>(T) * H);
    std::printf("[EPBENCH] T=%d: mean local slots per owner %.2f %.2f %.2f %.2f (of %d), max %d\n", T,
                local_slots[0] / draws, local_slots[1] / draws, local_slots[2] / draws, local_slots[3] / draws,
                S, max_local);
    for (const Cfg c : cfgs) {
      if ((c.flags & kG) && T == 1) continue;
      OnecatMoeExl3Desc d{};
      d.hidden_states = dx.p; d.expert_weights = dw.p; d.output = dout.p;
      d.num_tokens = T; d.top_k = top_k; d.hidden_size = H; d.intermediate_size = I;
      d.ksplit = c.ksplit; d.uniform_k2 = 0; d.codebook = kCbMul1; d.swiglu_limit = 10.f;
      d.flags = c.flags;
      d.num_experts = NE / NO;
      size_t wsb = 0;
      CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
      Dev<uint8_t> ws(wsb);
      d.workspace = ws.p;
      d.workspace_bytes = wsb;
      auto set_owner = [&](int o, int r) {
        Owner& w = own[o];
        d.expert_ids = dids.p + static_cast<size_t>(r) * S;
        d.expert_map = w.dmap.p;
        d.w1_trellis = w.w1.p; d.w3_trellis = w.w3.p; d.w2_trellis = w.w2.p;
        d.w13_offsets = w.do13.p; d.w13_k2 = w.dk13.p; d.w2_offsets = w.do2.p; d.w2_k2 = w.dk2.p;
        d.w1_suh = w.su1.p; d.w1_svh = w.sv1.p; d.w3_suh = w.su3.p; d.w3_svh = w.sv3.p;
        d.w2_suh = w.su2.p; d.w2_svh = w.sv2.p;
      };
      for (int r = 0; r < 4; ++r) {  // warm-up
        for (int o = 0; o < NO; ++o) { set_owner(o, r); CHECK_OK(onecat_moe_exl3_forward(sess, &d, nullptr)); }
      }
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<cudaEvent_t> ev(static_cast<size_t>(draws) * NO * 2);
      for (auto& e : ev) cudaEventCreate(&e);
      for (int r = 0; r < draws; ++r) {
        for (int o = 0; o < NO; ++o) {
          set_owner(o, r);
          cudaEventRecord(ev[(r * NO + o) * 2], cs);
          CHECK_OK(onecat_moe_exl3_forward(nullptr, &d, nullptr));
          cudaEventRecord(ev[(r * NO + o) * 2 + 1], cs);
        }
      }
      CHECK_CUDA(cudaDeviceSynchronize());
      std::vector<double> mx(draws), all;
      double sum_owner = 0;
      for (int r = 0; r < draws; ++r) {
        double m = 0;
        for (int o = 0; o < NO; ++o) {
          float ms = 0;
          cudaEventElapsedTime(&ms, ev[(r * NO + o) * 2], ev[(r * NO + o) * 2 + 1]);
          m = std::max(m, ms * 1e3);
          sum_owner += ms * 1e3;
          all.push_back(ms * 1e3);
        }
        mx[r] = m;
      }
      for (auto& e : ev) cudaEventDestroy(e);
      std::sort(mx.begin(), mx.end());
      std::sort(all.begin(), all.end());
      double mean_mx = 0;
      for (double v : mx) mean_mx += v;
      mean_mx /= draws;
      std::printf("[EPBENCH] T=%d %-10s ksplit=%d | per-layer slowest owner: mean %7.1f us, p50 %7.1f, p90 %7.1f | one owner: mean %6.1f us, min %6.1f | 40 layers: %6.2f ms/step, %6.2f ms/token (THEORETICAL projection, routed MoE only)\n",
                  T, flag_name(c.flags), c.ksplit, mean_mx, mx[draws / 2], mx[draws * 9 / 10],
                  sum_owner / (draws * NO), all.front(), 40.0 * mean_mx / 1e3, 40.0 * mean_mx / 1e3 / T);
    }
  }
  return ok;
}

int main(int argc, char** argv) {
  std::string real_dir, ep_rates;
  bool do_bench = false, bench_only = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--real") && i + 1 < argc) real_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--bench")) do_bench = true;
    else if (!std::strcmp(argv[i], "--bench-only")) do_bench = bench_only = true;
    else if (!std::strcmp(argv[i], "--bench-ep") && i + 1 < argc) { ep_rates = argv[++i]; bench_only = true; }
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  bool ok = true;
  if (!bench_only) {
    ok = test_reference_self_consistency() && ok;
    ok = test_codebooks() && ok;
    ok = test_dequant(stream) && ok;
    ok = test_gemv_onehot(stream) && ok;
    ok = test_gemv_random(stream) && ok;
    ok = test_forward(sess, stream) && ok;
  }
  if (!real_dir.empty()) ok = test_real(real_dir, sess, stream) && ok;
  if (do_bench) ok = bench(sess, stream) && ok;
  if (!ep_rates.empty()) ok = bench_ep(ep_rates, sess, stream) && ok;
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_exl3_moe\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_moe: %d failure(s)\n", g_failures);
  return 1;
}
