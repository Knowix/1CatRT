// SPDX-License-Identifier: Apache-2.0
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
//      tensors; `--bench` (or `--bench-only`) times the fused gemv / forward on one V100.
//   6. onecat_moe_exl3_forward_grouped (prefill): bit-identical to the per-slot
//      forward on every case of 4 / 5 (same bars vs host) and on skewed
//      routing, EP -1 slots, all-remote steps, uniform rates, ksplit 1 / 2 / 4
//      and a small workspace (token-range halving); `--bench-prefill` times
//      both paths at T = 512 / 1024 / 2048 with 96 local experts.
//   7. `--split96` (alone): one prefill step of the engine (512 tokens, top 6, 96 local experts of
//      DeepSeek-V4.1 shape) with the 96 MiB workspace of ONECAT_DSV41_WORKSPACE_MIB=96. Most cases
//      need more rows than fit, so the step is split; bit-identical to the per-slot forward and to
//      the unsplit grouped step.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/common/exl3_trellis.cuh"
#include "kernels/moe/moe_exl3_layout.h"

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
                 double* max_err_out = nullptr) {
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
  d.ldo = n_count;
  d.k2 = k2;
  d.codebook = cb;
  d.apply_hadamard = false;
  CHECK_OK(onecat_dequant_exl3_to_fp16(&d, stream));
  CHECK_CUDA(cudaStreamSynchronize(nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto got = dout.get();
  size_t bad = 0;
  double max_err = 0;
  for (int r = 0; r < k; ++r) {
    for (int c = 0; c < n_count; ++c) {
      const uint16_t g = got[static_cast<size_t>(r) * n_count + c];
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
  std::printf("[%s] dequant What %-28s k=%d n=%d cols=[%d,%d) K2=%d cb=%d: %zu/%zu differ, max_abs_err=%.3g\n",
              bad ? "FAIL" : "PASS", label, k, n, n_start, n_start + n_count, k2, cb, bad,
              static_cast<size_t>(k) * n_count, max_err);
  if (max_err_out) *max_err_out = max_err;
  return ok;
}

bool run_dequant_had(const std::vector<uint16_t>& tr, const std::vector<uint16_t>& suh,
                     const std::vector<uint16_t>& svh, int k, int n, int k2,
                     const char* label, OnecatStream stream) {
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
  d.ldo = n;
  d.k2 = k2;
  d.codebook = kCbMul1;
  d.apply_hadamard = true;
  CHECK_OK(onecat_dequant_exl3_to_fp16(&d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto got = dout.get();
  ErrStat es;
  for (size_t i = 0; i < got.size(); ++i) es.add(h2f(got[i]), ref[i]);
  EXPECT(es.max_abs <= 1e-3, "%s: reconstruct max abs err %.3g > 1e-3", label, es.max_abs);
  std::printf("[%s] dequant W=diag(suh)H.What.H diag(svh) %-20s k=%d n=%d K2=%d: max_abs_err=%.3g (max|W|=%.3g, norm_rel=%.3g)\n",
              es.max_abs <= 1e-3 ? "PASS" : "FAIL", label, k, n, k2, es.max_abs, es.max_ref,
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
};

// y[s] = x[s] @ What[slot_expert[s]] through the C ABI; returns summed partials.
bool run_gemv(const ExpertSet& es, const std::vector<int32_t>& slot_expert,
              const std::vector<uint16_t>& x, const GemvRun& g,
              std::vector<float>& y_out, OnecatStream stream) {
  const int S = static_cast<int>(slot_expert.size());
  Dev<uint16_t> dtr(es.words16), dx(x);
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
  for (const GemvRun g : {GemvRun{k, n, 1, 0, false}, GemvRun{k, n, 3, 0, false},
                          GemvRun{k, n, 1, 0, true}, GemvRun{k, n, 2, 0, true}}) {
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
    std::printf("[%s] fused gemv one-hot, mixed K2={2,3,4,5} ksplit=%d %s: %zu/%d values differ from What\n",
                bad ? "FAIL" : "PASS", g.ksplit, g.grouped ? "grouped" : "per-slot", bad, S * n);
  }
  for (int r : rates) {  // uniform-rate kernels
    const ExpertSet eu = make_experts(rng, k, n, {r, r});
    std::vector<int32_t> se(2 * k);
    for (int s = 0; s < 2 * k; ++s) se[s] = s / k;
    std::vector<float> y;
    for (bool grouped : {false, true}) {
      if (!run_gemv(eu, se, std::vector<uint16_t>(x.begin(), x.begin() + 2 * k * k),
                    GemvRun{k, n, 1, r, grouped}, y, stream)) {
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
      std::printf("[%s] fused gemv one-hot, uniform K2=%d %s: %zu/%d differ\n", bad ? "FAIL" : "PASS",
                  r, grouped ? "grouped" : "per-slot", bad, 2 * k * n);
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
      for (const GemvRun g : {GemvRun{k, n, 1, 0, false}, GemvRun{k, n, 4, k2, false},
                              GemvRun{k, n, 1, 0, true}}) {
        std::vector<float> y;
        if (!run_gemv(es, slot_expert, x, g, y, stream)) return false;
        ErrStat st;
        for (size_t i = 0; i < y.size(); ++i) st.add(y[i], ref[i]);
        const bool pass = st.max_abs <= 1e-5 * st.max_ref + 1e-6 &&
                          st.norm_rel() <= fp32_sum_bound(k);
        EXPECT(pass, "random gemv K2=%d k=%d n=%d: max_abs=%.3g max_ref=%.3g", k2, k, n, st.max_abs, st.max_ref);
        std::printf("[%s] fused gemv vs fp64 matmul over What, K2=%d k=%d n=%d S=%d ksplit=%d %s%s: max_abs=%.3g (max|y|=%.3g) max_rel=%.3g norm_rel=%.3g\n",
                    pass ? "PASS" : "FAIL", k2, k, n, S, g.ksplit, g.grouped ? "grouped" : "per-slot",
                    g.uniform_k2 ? " uniform" : " mixed", st.max_abs, st.max_ref, st.max_rel, st.norm_rel());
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

size_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
  return n;
}

// d through onecat_moe_exl3_forward_grouped into a fresh output; ws_bytes 0 =
// the no-halving size, else that many bytes (exercises the range halving).
bool run_grouped(const OnecatMoeExl3Desc& d0, size_t ws_bytes, std::vector<float>& out,
                 OnecatSession sess, OnecatStream stream) {
  OnecatMoeExl3Desc d = d0;
  if (ws_bytes == 0) CHECK_OK(onecat_moe_exl3_grouped_workspace_size(&d, &ws_bytes));
  Dev<uint8_t> ws(ws_bytes);
  Dev<float> dout(static_cast<size_t>(d.num_tokens) * d.hidden_size);
  CHECK_CUDA(cudaMemset(dout.p, 0xff, dout.n * sizeof(float)));  // NaN: unwritten rows show
  CHECK_CUDA(cudaDeviceSynchronize());
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  d.output = dout.p;
  CHECK_OK(onecat_moe_exl3_forward_grouped(sess, &d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  return true;
}

bool run_forward(const MoeWeights& m, int T, int top_k, float limit, int ksplit,
                 unsigned seed, const char* label, OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(seed);
  const int H = m.H, I = m.I, E = m.E, S = T * top_k;
  const auto x = random_x(rng, static_cast<size_t>(T) * H, 1.f);
  std::vector<int32_t> ids(S);
  std::vector<float> wts(S);
  for (int t = 0; t < T; ++t) {
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < top_k; ++j) {
      ids[t * top_k + j] = perm[j % E];
      wts[t * top_k + j] = 0.1f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
    }
  }
  if (S > 2) ids[1] = -1;  // a slot owned by another rank
  Dev<uint16_t> dx(x), d1(m.w1.words16), d3(m.w3.words16), d2(m.w2.words16);
  Dev<uint16_t> s1u(m.s1u), s1v(m.s1v), s3u(m.s3u), s3v(m.s3v), s2u(m.s2u), s2v(m.s2v);
  Dev<int64_t> o13(m.w1.offs), o2(m.w2.offs);
  Dev<int32_t> k13(m.w1.k2), k2(m.w2.k2), dids(ids);
  Dev<float> dw(wts), dout(static_cast<size_t>(T) * H);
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
  size_t ws_bytes = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &ws_bytes));
  Dev<uint8_t> ws(ws_bytes);
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  CHECK_OK(onecat_moe_exl3_forward(sess, &d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  const auto got = dout.get();
  const auto ref16 = ref_forward(m, x, ids, wts, T, top_k, limit, true);
  const auto ref64 = ref_forward(m, x, ids, wts, T, top_k, limit, false);
  ErrStat a, b;
  for (size_t i = 0; i < got.size(); ++i) { a.add(got[i], ref16[i]); b.add(got[i], ref64[i]); }
  const bool pass = a.norm_rel() <= 1e-3 && a.max_abs <= 1e-2 * a.max_ref;
  EXPECT(pass, "%s forward: norm_rel %.3g max_abs %.3g max_ref %.3g", label, a.norm_rel(), a.max_abs, a.max_ref);
  std::printf("[%s] forward %-14s T=%d top_k=%d ksplit=%d limit=%.1f: vs fp16-staged ref max_abs=%.3g (max|y|=%.3g) norm_rel=%.3g | vs pure fp64 ref max_abs=%.3g norm_rel=%.3g\n",
              pass ? "PASS" : "FAIL", label, T, top_k, ksplit, limit, a.max_abs, a.max_ref,
              a.norm_rel(), b.max_abs, b.norm_rel());
  // 6: the grouped prefill path on the same inputs must give the same bits.
  std::vector<float> grp;
  if (!run_grouped(d, 0, grp, sess, stream)) return false;
  const size_t diff = bit_diffs(got, grp);
  EXPECT(diff == 0, "%s grouped forward: %zu of %zu values differ from per-slot", label, diff, got.size());
  ErrStat c;
  for (size_t i = 0; i < grp.size(); ++i) c.add(grp[i], ref16[i]);
  std::printf("[%s] grouped %-14s T=%d top_k=%d ksplit=%d: bit-identical to per-slot (%zu of %zu differ); vs fp16-staged ref max_abs=%.3g norm_rel=%.3g\n",
              diff ? "FAIL" : "PASS", label, T, top_k, ksplit, diff, got.size(), c.max_abs, c.norm_rel());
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
      const int S = 4;
      const std::vector<int32_t> se(S, 0);
      const auto x = random_x(rng, static_cast<size_t>(S) * k, 1.f);
      std::vector<double> ref(static_cast<size_t>(S) * n, 0.0);
      for (int s = 0; s < S; ++s) {
        for (int r = 0; r < k; ++r) {
          const double xv = h2f(x[static_cast<size_t>(s) * k + r]);
          for (int c = 0; c < n; ++c) ref[static_cast<size_t>(s) * n + c] += xv * h2f(es.what[0][static_cast<size_t>(r) * n + c]);
        }
      }
      std::vector<float> y;
      if (!run_gemv(es, se, x, GemvRun{k, n, 1, 0, false}, y, stream)) return false;
      ErrStat st;
      for (size_t i = 0; i < y.size(); ++i) st.add(y[i], ref[i]);
      const bool pass = st.max_abs <= 1e-5 * st.max_ref + 1e-6 &&
                        st.norm_rel() <= fp32_sum_bound(k);
      EXPECT(pass, "%s real gemv max_abs %.3g norm_rel %.3g", name, st.max_abs, st.norm_rel());
      std::printf("[%s] fused gemv real %-34s K2=%d: max_abs=%.3g (max|y|=%.3g) max_rel=%.3g norm_rel=%.3g\n",
                  pass ? "PASS" : "FAIL", name, k2, st.max_abs, st.max_ref, st.max_rel, st.norm_rel());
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
    ok = run_forward(m, 4, 4, 10.f, 1, 21, "real L0 e0-3", sess, stream) && ok;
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
        float ms_gemv[2] = {0, 0}, ms_fwd = 0;
        for (int u = 0; u < 2; ++u) {
          g.uniform_k2 = u ? k2 : 0;
          for (int w = 0; w < 10; ++w) CHECK_OK(onecat_moe_exl3_gemv(sess, &g, stream));
          CHECK_CUDA(cudaDeviceSynchronize());
          cudaEventRecord(e0, cs);
          for (int it = 0; it < iters; ++it) CHECK_OK(onecat_moe_exl3_gemv(nullptr, &g, nullptr));
          cudaEventRecord(e1, cs);
          CHECK_CUDA(cudaEventSynchronize(e1));
          cudaEventElapsedTime(&ms_gemv[u], e0, e1);
          ms_gemv[u] /= iters;
        }
        for (int w = 0; w < 10; ++w) CHECK_OK(onecat_moe_exl3_forward(nullptr, &d, nullptr));
        CHECK_CUDA(cudaDeviceSynchronize());
        cudaEventRecord(e0, cs);
        for (int it = 0; it < iters; ++it) CHECK_OK(onecat_moe_exl3_forward(nullptr, &d, nullptr));
        cudaEventRecord(e1, cs);
        CHECK_CUDA(cudaEventSynchronize(e1));
        cudaEventElapsedTime(&ms_fwd, e0, e1);
        ms_fwd /= iters;
        const double gemv_bytes = S * proj_bytes, fwd_bytes = 3.0 * S * proj_bytes;
        std::printf("[BENCH] K=%.1f (K2=%d) T=%d S=%2d uniq=%2d ksplit=%d | gate gemv mixed %7.1f us %6.1f GB/s, uniform %7.1f us %6.1f GB/s | forward %7.1f us %6.1f GB/s (unique-expert bytes %6.1f GB/s)\n",
                    k2 / 2.0, k2, T, S, nuniq, ksplit, ms_gemv[0] * 1e3, gemv_bytes / ms_gemv[0] / 1e6,
                    ms_gemv[1] * 1e3, gemv_bytes / ms_gemv[1] / 1e6, ms_fwd * 1e3,
                    fwd_bytes / ms_fwd / 1e6, 3.0 * nuniq * proj_bytes / ms_fwd / 1e6);
      }
    }
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return true;
}


// ---------------------------------------------------------------------------
// 6: grouped prefill path vs per-slot (bit equality) on prefill-shaped routing
// ---------------------------------------------------------------------------

// Device copies of a MoeWeights and a desc over them (output / workspace unset).
struct DevMoe {
  Dev<uint16_t> d1, d3, d2, s1u, s1v, s3u, s3v, s2u, s2v;
  Dev<int64_t> o13, o2;
  Dev<int32_t> k13, k2;
  explicit DevMoe(const MoeWeights& m)
      : d1(m.w1.words16), d3(m.w3.words16), d2(m.w2.words16), s1u(m.s1u), s1v(m.s1v),
        s3u(m.s3u), s3v(m.s3v), s2u(m.s2u), s2v(m.s2v), o13(m.w1.offs), o2(m.w2.offs),
        k13(m.w1.k2), k2(m.w2.k2) {}
  OnecatMoeExl3Desc desc(const MoeWeights& m, const void* x, const int32_t* ids,
                         const float* w, int T, int top_k, int ksplit, int uniform_k2,
                         float limit) const {
    OnecatMoeExl3Desc d{};
    d.hidden_states = x; d.expert_ids = ids; d.expert_weights = w;
    d.w1_trellis = d1.p; d.w3_trellis = d3.p; d.w2_trellis = d2.p;
    d.w13_offsets = o13.p; d.w13_k2 = uniform_k2 ? nullptr : k13.p;
    d.w2_offsets = o2.p; d.w2_k2 = uniform_k2 ? nullptr : k2.p;
    d.w1_suh = s1u.p; d.w1_svh = s1v.p; d.w3_suh = s3u.p; d.w3_svh = s3v.p;
    d.w2_suh = s2u.p; d.w2_svh = s2v.p;
    d.num_tokens = T; d.num_experts = m.E; d.top_k = top_k;
    d.hidden_size = m.H; d.intermediate_size = m.I; d.ksplit = ksplit;
    d.uniform_k2 = uniform_k2; d.codebook = kCbMul1; d.swiglu_limit = limit;
    return d;
  }
};

MoeWeights make_moe(std::mt19937_64& rng, int H, int I, const std::vector<int>& r13,
                    const std::vector<int>& r2, bool host_what) {
  MoeWeights m;
  m.H = H;
  m.I = I;
  m.E = static_cast<int>(r13.size());
  m.w1 = make_experts(rng, H, I, r13, host_what);
  m.w3 = make_experts(rng, H, I, r13, host_what);
  m.w2 = make_experts(rng, I, H, r2, host_what);
  m.s1u = random_scales(rng, m.E * H, 0.005f, 0.03f);
  m.s3u = random_scales(rng, m.E * H, 0.005f, 0.03f);
  m.s1v = random_scales(rng, m.E * I, 0.2f, 1.f);
  m.s3v = random_scales(rng, m.E * I, 0.2f, 1.f);
  m.s2u = random_scales(rng, m.E * I, 0.005f, 0.03f);
  m.s2v = random_scales(rng, m.E * H, 0.2f, 1.f);
  return m;
}

// Router-like ids over E_global experts (distinct per token); ids >= E_local
// belong to other ranks (-1). skew: expert 0 is in every token.
void make_ids(std::mt19937_64& rng, int T, int top_k, int e_global, int e_local, bool skew,
              std::vector<int32_t>& ids, std::vector<float>& wts) {
  ids.assign(static_cast<size_t>(T) * top_k, -1);
  wts.assign(ids.size(), 0.f);
  std::vector<int> perm(e_global);
  for (int t = 0; t < T; ++t) {
    for (int e = 0; e < e_global; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    if (skew) std::swap(perm[0], *std::find(perm.begin(), perm.end(), 0));
    for (int j = 0; j < top_k; ++j) {
      const int g = perm[j % e_global];
      ids[t * top_k + j] = g < e_local ? g : -1;
      wts[t * top_k + j] = 0.1f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
    }
  }
}

bool run_per_slot(const OnecatMoeExl3Desc& d0, std::vector<float>& out, OnecatSession sess,
                  OnecatStream stream) {
  OnecatMoeExl3Desc d = d0;
  size_t wsb = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
  Dev<uint8_t> ws(wsb);
  Dev<float> dout(static_cast<size_t>(d.num_tokens) * d.hidden_size);
  d.workspace = ws.p;
  d.workspace_bytes = wsb;
  d.output = dout.p;
  CHECK_OK(onecat_moe_exl3_forward(sess, &d, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  return true;
}

bool test_grouped(OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0x6A0F);
  const int H = 1024, I = 512;  // whole had128 blocks; small so the cases stay fast
  const MoeWeights mixed = make_moe(rng, H, I, {2, 3, 4, 5, 3, 2, 5, 4}, {5, 4, 3, 2, 2, 3, 4, 5}, false);
  const MoeWeights unif = make_moe(rng, H, I, std::vector<int>(8, 3), std::vector<int>(8, 3), false);
  const DevMoe dm(mixed), du(unif);
  struct Case {
    const char* name;
    int T, top_k, e_global, ksplit, uniform_k2;
    bool skew;
    size_t ws_rows;  // 0 = no-halving workspace, else index + this many rows
  };
  const Case cases[] = {
      {"one token", 1, 6, 8, 1, 0, false, 0},
      {"skew MG4 passes", 37, 6, 8, 1, 0, true, 0},       // expert 0: 37 rows, 2 passes
      {"EP 1/4 MG2", 13, 4, 32, 1, 0, false, 0},
      {"EP 3/4 MG8 ksplit2", 200, 6, 11, 2, 0, true, 0},  // expert 0: 200 rows, 4 passes
      {"ksplit4 uniform", 64, 6, 8, 4, 3, false, 0},
      {"all remote", 9, 6, 64, 1, 0, false, 0},           // e_local 8 of 64: some tokens 0 rows
      {"halving", 200, 6, 8, 1, 0, true, 50},            // 50 rows: ranges of <= 8 tokens
  };
  for (const Case& c : cases) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, c.T, c.top_k, c.e_global, 8, c.skew, ids, wts);
    if (!std::strcmp(c.name, "all remote")) {
      for (int j = 0; j < c.top_k; ++j) ids[j] = -1;  // token 0 entirely on other ranks
    }
    const auto x = random_x(rng, static_cast<size_t>(c.T) * H, 1.f);
    Dev<uint16_t> dx(x);
    Dev<int32_t> dids(ids);
    Dev<float> dw(wts);
    const DevMoe& w = c.uniform_k2 ? du : dm;
    const MoeWeights& m = c.uniform_k2 ? unif : mixed;
    const OnecatMoeExl3Desc d = w.desc(m, dx.p, dids.p, dw.p, c.T, c.top_k, c.ksplit, c.uniform_k2, 10.f);
    std::vector<float> ref, grp;
    if (!run_per_slot(d, ref, sess, stream)) return false;
    size_t wsb = 0;
    if (c.ws_rows) {  // the op's layout: 4 index arrays, then 6 row arrays padded to 256 B
      auto a256 = [](size_t v) { return (v + 255) / 256 * 256; };
      const size_t S = static_cast<size_t>(c.T) * c.top_k;
      const size_t idx = a256((m.E + 1) * 4) + 3 * a256(S * 4);
      const size_t per_row = 2 * H * 2 + 2 * c.ksplit * I * 4 + I * 2 + c.ksplit * H * 4;
      wsb = idx + 6 * 256 + c.ws_rows * per_row;
    }
    if (!run_grouped(d, wsb, grp, sess, stream)) return false;
    int rows = 0;
    for (int32_t e : ids) rows += e >= 0;
    const size_t diff = bit_diffs(ref, grp);
    EXPECT(diff == 0, "grouped %s: %zu of %zu values differ", c.name, diff, ref.size());
    std::printf("[%s] grouped vs per-slot %-20s T=%3d top_k=%d local rows=%4d ksplit=%d %s ws=%s: %zu of %zu values differ\n",
                diff ? "FAIL" : "PASS", c.name, c.T, c.top_k, rows, c.ksplit,
                c.uniform_k2 ? "uniform" : "mixed  ", c.ws_rows ? "small" : "full ", diff, ref.size());
  }
  // Refusal: a workspace below one token's rows. (The capture refusal uses the
  // cudaStreamIsCapturing guard of moe_softcap_swiglu.cu; not exercised here.)
  {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, 4, 6, 8, 8, false, ids, wts);
    Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(4) * H, 1.f));
    Dev<int32_t> dids(ids);
    Dev<float> dw(wts), dout(static_cast<size_t>(4) * H);
    Dev<uint8_t> ws(4096);
    OnecatMoeExl3Desc d = dm.desc(mixed, dx.p, dids.p, dw.p, 4, 6, 1, 0, 10.f);
    d.output = dout.p;
    d.workspace = ws.p;
    d.workspace_bytes = 4096;
    const OnecatStatus st = onecat_moe_exl3_forward_grouped(sess, &d, stream);
    EXPECT(st == ONECAT_ERR_INVALID_ARG, "grouped: tiny workspace not refused (status %d)", static_cast<int>(st));
    std::printf("[%s] grouped refuses a workspace below one token's rows (status %d)\n",
                st == ONECAT_ERR_INVALID_ARG ? "PASS" : "FAIL", static_cast<int>(st));
  }
  return ok;
}

// Prefill-shaped timing: 96 local experts of 384 (EP4), top_k 6, DeepSeek-V4.1
// expert shapes, synthetic rates; per-slot forward vs grouped at T tokens.
bool bench_prefill() {
  bool ok = true;
  std::mt19937_64 rng(0xB0F);
  const int H = 5120, I = 2304, E = 96, top_k = 6, e_global = 384;
  std::vector<int> r13(E), r2(E);
  for (int e = 0; e < E; ++e) {  // synthetic mix around Mia's 1.55 bpw: mostly K2 3
    r13[e] = (e % 8 == 0) ? 2 : (e % 8 == 1) ? 4 : 3;
    r2[e] = (e % 8 == 2) ? 2 : (e % 8 == 3) ? 4 : 3;
  }
  const MoeWeights m = make_moe(rng, H, I, r13, r2, false);
  const DevMoe dm(m);
  double w_bytes = 0;  // trellis bytes of all local experts (one full read)
  for (int e = 0; e < E; ++e) w_bytes += (2.0 * r13[e] + r2[e]) * H * I / 16.0;
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  std::printf("\n[BENCH-PREFILL] one V100, E_local=%d of %d, top_k=%d, H=%d I=%d, local trellis %.1f MB; synthetic rates (K2 2/3/4 mix)\n",
              E, e_global, top_k, H, I, w_bytes / 1e6);
  for (const int T : {512, 1024, 2048}) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, T, top_k, e_global, E, false, ids, wts);
    int rows = 0;
    for (int32_t e : ids) rows += e >= 0;
    Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * H, 1.f));
    Dev<int32_t> dids(ids);
    Dev<float> dw(wts), dout(static_cast<size_t>(T) * H);
    OnecatMoeExl3Desc d = dm.desc(m, dx.p, dids.p, dw.p, T, top_k, 1, 0, 10.f);
    d.output = dout.p;
    size_t ws_slot = 0, ws_grp = 0;
    CHECK_OK(onecat_moe_exl3_workspace_size(&d, &ws_slot));
    CHECK_OK(onecat_moe_exl3_grouped_workspace_size(&d, &ws_grp));
    Dev<uint8_t> ws(std::max(ws_slot, ws_grp));
    d.workspace = ws.p;
    d.workspace_bytes = ws.n;
    float ms[2] = {0, 0};
    std::vector<float> outs[2];
    cudaStream_t cs = nullptr;  // as bench(): ops on the legacy stream, events there too
    for (int path = 0; path < 2; ++path) {
      const int iters = path ? 10 : 3;
      for (int w = 0; w < 2; ++w) {
        CHECK_OK(path ? onecat_moe_exl3_forward_grouped(nullptr, &d, nullptr)
                      : onecat_moe_exl3_forward(nullptr, &d, nullptr));
      }
      CHECK_CUDA(cudaDeviceSynchronize());
      cudaEventRecord(e0, cs);
      for (int it = 0; it < iters; ++it) {
        CHECK_OK(path ? onecat_moe_exl3_forward_grouped(nullptr, &d, nullptr)
                      : onecat_moe_exl3_forward(nullptr, &d, nullptr));
      }
      cudaEventRecord(e1, cs);
      CHECK_CUDA(cudaEventSynchronize(e1));
      cudaEventElapsedTime(&ms[path], e0, e1);
      ms[path] /= iters;
      outs[path] = dout.get();
    }
    const size_t diff = bit_diffs(outs[0], outs[1]);
    EXPECT(diff == 0, "bench T=%d: grouped differs from per-slot in %zu values", T, diff);
    std::printf("[BENCH-PREFILL] T=%4d local rows=%5d (%.1f per expert) | per-slot %8.2f ms (%6.1f us/token) | grouped %7.2f ms (%6.1f us/token, %6.1f GB/s of one trellis read) | x%.1f | bits %s\n",
                T, rows, static_cast<double>(rows) / E, ms[0], ms[0] * 1e3 / T, ms[1],
                ms[1] * 1e3 / T, w_bytes / ms[1] / 1e6, ms[0] / ms[1], diff ? "DIFFER" : "identical");
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return ok;
}

// The grouped step at the engine's prefill size with a 96 MiB workspace (see 7 at the top).
bool test_split96(OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0x96A0);
  const int H = 5120, I = 2304, E = 96, T = 512, top_k = 6, S = T * top_k;
  const size_t ws96 = size_t{96} << 20;
  namespace lay = onecat::sm70::exl3_layout;
  const size_t cap = lay::rows_capacity(ws96 - lay::grouped_index_layout(S, E).total, H, I, 1);
  std::vector<int> r13(E), r2(E);
  for (int e = 0; e < E; ++e) {  // the mix of bench_prefill()
    r13[e] = (e % 8 == 0) ? 2 : (e % 8 == 1) ? 4 : 3;
    r2[e] = (e % 8 == 2) ? 2 : (e % 8 == 3) ? 4 : 3;
  }
  const MoeWeights m = make_moe(rng, H, I, r13, r2, false);
  const DevMoe dm(m);
  struct Case {
    const char* name;
    int e_global;  // experts over all ranks; 0 = every token picks the same 6 local experts
    bool must_split;
  };
  const Case cases[] = {
      {"evenly spread", 384, false},   // about 768 rows, as in ordinary text
      {"46 percent on this rank", 208, false},  // about 1,418 rows, under the limit of 1,572
      {"60 percent on this rank", 160, true},
      {"all on this rank", 96, true},
      {"one repeated token", 0, true},
  };
  for (const Case& c : cases) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, T, top_k, c.e_global ? c.e_global : E, E, false, ids, wts);
    if (!c.e_global) {
      for (int s = top_k; s < S; ++s) {
        ids[s] = ids[s % top_k];
        wts[s] = wts[s % top_k];
      }
    }
    size_t rows = 0;
    for (int32_t e : ids) rows += e >= 0;
    Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * H, 1.f));
    Dev<int32_t> dids(ids);
    Dev<float> dw(wts);
    const OnecatMoeExl3Desc d = dm.desc(m, dx.p, dids.p, dw.p, T, top_k, 1, 0, 10.f);
    std::vector<float> ref, whole, part;
    if (!run_per_slot(d, ref, sess, stream)) return false;
    if (!run_grouped(d, 0, whole, sess, stream)) return false;
    if (!run_grouped(d, ws96, part, sess, stream)) return false;
    const size_t d1 = bit_diffs(ref, part), d2 = bit_diffs(whole, part);
    EXPECT((rows > cap) == c.must_split, "split96 %s: %zu rows, %zu fit", c.name, rows, cap);
    EXPECT(d1 == 0 && d2 == 0, "split96 %s: %zu / %zu values differ", c.name, d1, d2);
    std::printf("[%s] split96 %-24s T=%d rows on this rank=%zu, 96 MiB hold %zu -> %s: %zu values differ from "
                "per-slot, %zu from the unsplit step, of %zu\n",
                d1 || d2 || (rows > cap) != c.must_split ? "FAIL" : "PASS", c.name, T, rows, cap,
                rows > cap ? "split" : "whole", d1, d2, ref.size());
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  std::string real_dir;
  bool do_bench = false, bench_only = false, do_bench_prefill = false, split96 = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--real") && i + 1 < argc) real_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--bench")) do_bench = true;
    else if (!std::strcmp(argv[i], "--bench-only")) do_bench = bench_only = true;
    else if (!std::strcmp(argv[i], "--bench-prefill")) do_bench_prefill = bench_only = true;
    else if (!std::strcmp(argv[i], "--split96")) split96 = bench_only = true;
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
    ok = test_grouped(sess, stream) && ok;
  }
  if (!real_dir.empty()) ok = test_real(real_dir, sess, stream) && ok;
  if (do_bench) ok = bench(sess, stream) && ok;
  if (do_bench_prefill) ok = bench_prefill() && ok;
  if (split96) ok = test_split96(sess, stream) && ok;
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_exl3_moe\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_moe: %d failure(s)\n", g_failures);
  return 1;
}
