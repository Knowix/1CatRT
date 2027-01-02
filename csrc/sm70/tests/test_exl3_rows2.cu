// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — the decode2 rows GEMM of the grouped EXL3 prefill path (ONECAT_MOE_EXL3_GROUPED_DECODE2):
//   1. bit equality with onecat_moe_exl3_forward_grouped on mixed / uniform rates, ksplit 1 / 2 / 4,
//      skewed routing (several passes per expert), remote slots and a workspace that forces token-range
//      halving, for 2 and 4 groups per decode; bad flags are refused.
//   2. `--bench`: DeepSeek-V4.1 expert shapes (96 local of 384 experts, top 6) with routing as skewed as
//      the served model's (log-normal, sigma 1.5: about 31 experts without rows at 240 tokens), at
//      T = 240 / 272 (the halves of a prompt step) and 512, all paths, bits compared again. Then the same
//      loop on experts that were dequantized to fp16 in device memory once ("fp16 tiles"): what a
//      dequantize-once-per-chunk scratch would cost to read. Needs about 9 GB of free device memory.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/moe/moe_exl3_rows2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace onecat::sm70::exl3_rows2 {
namespace {

// ---- experts dequantized to fp16: per expert, k-tile and column block, the mma B operands of the 32
// lanes (8 words each, as two 16-byte halves so that a warp reads 512 contiguous bytes twice) ----

constexpr int kBlockWords = 256;  // 32 columns x 16 rows of fp16

template <int K2, int CLS>
struct Fp16Src {
  struct Words {
    uint4 v[2];
  };
  const uint32_t* p;
  uint32_t st;
  __device__ __forceinline__ Fp16Src(const BlockPos& b, const LaneRole2<K2, CLS>&) {
    st = static_cast<uint32_t>(b.ntn / 2) * kBlockWords;
    p = pin_ptr(b.tiles + static_cast<int64_t>(b.ktile) * st + b.block_x * kBlockWords +
                (threadIdx.x & 31) * 4);
  }
  __device__ __forceinline__ void load(Words& w, uint32_t ko) const {
    const uint32_t* q = p + ko;
    w.v[0] = __ldg(reinterpret_cast<const uint4*>(q));
    w.v[1] = __ldg(reinterpret_cast<const uint4*>(q + 128));
  }
  __device__ __forceinline__ void weights(const Words& w, uint32_t (&b)[4][2]) const {
    b[0][0] = w.v[0].x; b[0][1] = w.v[0].y; b[1][0] = w.v[0].z; b[1][1] = w.v[0].w;
    b[2][0] = w.v[1].x; b[2][1] = w.v[1].y; b[3][0] = w.v[1].z; b[3][1] = w.v[1].w;
  }
};

template <template <int, int> class SrcT, int MG>
__global__ void __launch_bounds__(kWarps * 32, MinBlocks<MG>::v) rows2_test_kernel(const Args g) {
  __shared__ float red[kWarps][8 * MG][32];
  rows_kernel_body<SrcT, MG>(g, red);
}

template <int K2, int CLS>
__device__ void fill_block(const uint32_t* tiles, uint32_t* out, int ntn) {
  const LaneRole2<K2, CLS> r;
  const int grp = blockIdx.x / ClassGeo<K2, CLS>::kNumCls;
  const TrellisSrc<K2, CLS> src(BlockPos{tiles, ntn, grp, static_cast<int>(blockIdx.y), 0}, r);
  typename TrellisSrc<K2, CLS>::Words w;
  uint32_t b[4][2];
  src.load(w, 0u);
  src.weights(w, b);
  uint32_t* o = out + (static_cast<int64_t>(blockIdx.y) * (ntn / 2) + blockIdx.x) * kBlockWords + threadIdx.x * 4;
  for (int i = 0; i < 4; ++i) {
    o[i] = b[i >> 1][i & 1];
    o[128 + i] = b[2 + (i >> 1)][i & 1];
  }
}

// grid (n / 32, k / 16): one expert's tiles as Fp16Src reads them.
__global__ void fill_kernel(const uint32_t* tiles, uint32_t* out, int ntn, int k2) {
  const int cls = blockIdx.x % ((k2 & 1) ? 4 : 2);
#define FILL(KK, CC) case KK * 4 + CC: fill_block<KK, CC>(tiles, out, ntn); break;
  switch (k2 * 4 + cls) {
    FILL(2, 0) FILL(2, 1) FILL(3, 0) FILL(3, 1) FILL(3, 2) FILL(3, 3)
    FILL(4, 0) FILL(4, 1) FILL(5, 0) FILL(5, 1) FILL(5, 2) FILL(5, 3)
    default: break;
  }
#undef FILL
}

}  // namespace
}  // namespace onecat::sm70::exl3_rows2

namespace {

namespace r2 = onecat::sm70::exl3_rows2;
int g_failures = 0;

#define CHECK_OK(expr)                                                                           \
  do {                                                                                           \
    const OnecatStatus st_ = (expr);                                                             \
    if (st_ != ONECAT_OK) {                                                                      \
      std::fprintf(stderr, "[FAIL] line %d: %s -> %d '%s'\n", __LINE__, #expr,                   \
                   static_cast<int>(st_), onecat_last_error());                                  \
      ++g_failures;                                                                              \
      return false;                                                                              \
    }                                                                                            \
  } while (0)
#define CHECK_CUDA(expr)                                                                         \
  do {                                                                                           \
    const cudaError_t e_ = (expr);                                                               \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "[FAIL] line %d: %s -> %s\n", __LINE__, #expr, cudaGetErrorString(e_)); \
      ++g_failures;                                                                              \
      return false;                                                                              \
    }                                                                                            \
  } while (0)

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(1, n * sizeof(T))) != cudaSuccess) {
      std::fprintf(stderr, "[FAIL] cudaMalloc of %zu bytes\n", n * sizeof(T));
      std::exit(1);
    }
  }
  explicit Dev(const std::vector<T>& v) : Dev(v.size()) {
    cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  ~Dev() { cudaFree(p); }
  std::vector<T> get() const {
    std::vector<T> v(n);
    cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return v;
  }
};

uint16_t h_bits(float f) {
  const __half h = __float2half_rn(f);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

std::vector<uint16_t> random_scales(std::mt19937_64& rng, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> s(n);
  for (auto& v : s) v = h_bits((rng() & 1) ? u(rng) : -u(rng));
  return s;
}

std::vector<uint16_t> random_x(std::mt19937_64& rng, size_t n) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(n);
  for (auto& v : x) v = h_bits(nd(rng));
  return x;
}

// One projection of every expert: random trellis words (every bit pattern is a valid tile).
struct ExpertWords {
  std::vector<uint32_t> words;
  std::vector<int64_t> offs;
  std::vector<int32_t> k2;
  ExpertWords(std::mt19937_64& rng, int k, int n, const std::vector<int>& rates) {
    for (int r : rates) {
      offs.push_back(static_cast<int64_t>(words.size()));
      k2.push_back(r);
      const size_t count = static_cast<size_t>(k / 16) * (n / 16) * 4 * r;
      for (size_t i = 0; i < count; ++i) words.push_back(static_cast<uint32_t>(rng()));
    }
  }
};

struct Layer {
  int H, I, E;
  ExpertWords h1, h3, h2;
  Dev<uint32_t> w1, w3, w2;
  Dev<int64_t> o13, o2;
  Dev<int32_t> k13, k2;
  Dev<uint16_t> s1u, s1v, s3u, s3v, s2u, s2v;
  Layer(std::mt19937_64& rng, int H_, int I_, const std::vector<int>& r13, const std::vector<int>& r2)
      : H(H_), I(I_), E(static_cast<int>(r13.size())), h1(rng, H, I, r13), h3(rng, H, I, r13),
        h2(rng, I, H, r2), w1(h1.words), w3(h3.words), w2(h2.words), o13(h1.offs), o2(h2.offs),
        k13(h1.k2), k2(h2.k2), s1u(random_scales(rng, static_cast<size_t>(E) * H, 0.005f, 0.03f)),
        s1v(random_scales(rng, static_cast<size_t>(E) * I, 0.2f, 1.f)),
        s3u(random_scales(rng, static_cast<size_t>(E) * H, 0.005f, 0.03f)),
        s3v(random_scales(rng, static_cast<size_t>(E) * I, 0.2f, 1.f)),
        s2u(random_scales(rng, static_cast<size_t>(E) * I, 0.005f, 0.03f)),
        s2v(random_scales(rng, static_cast<size_t>(E) * H, 0.2f, 1.f)) {}
  OnecatMoeExl3Desc desc(const uint16_t* x, const int32_t* ids, const float* wts, int T, int top_k,
                         int ksplit, int uniform_k2) const {
    OnecatMoeExl3Desc d{};
    d.hidden_states = x; d.expert_ids = ids; d.expert_weights = wts;
    d.w1_trellis = w1.p; d.w3_trellis = w3.p; d.w2_trellis = w2.p;
    d.w13_offsets = o13.p; d.w13_k2 = k13.p; d.w2_offsets = o2.p; d.w2_k2 = k2.p;
    d.w1_suh = s1u.p; d.w1_svh = s1v.p; d.w3_suh = s3u.p; d.w3_svh = s3v.p;
    d.w2_suh = s2u.p; d.w2_svh = s2v.p;
    d.num_tokens = T; d.num_experts = E; d.top_k = top_k; d.hidden_size = H; d.intermediate_size = I;
    d.ksplit = ksplit; d.uniform_k2 = uniform_k2; d.codebook = 2 /* mul1 */; d.swiglu_limit = 10.f;
    return d;
  }
};

// Distinct experts per token, drawn by weight; experts at and past `local` belong to other ranks (-1).
void make_ids(std::mt19937_64& rng, int T, int top_k, int experts, int local, double sigma,
              std::vector<int32_t>& ids, std::vector<float>& wts) {
  std::normal_distribution<double> nd;
  std::vector<double> w(experts);
  for (auto& v : w) v = std::exp(sigma * nd(rng));
  std::discrete_distribution<int> pick(w.begin(), w.end());
  ids.clear();
  wts.clear();
  for (int t = 0; t < T; ++t) {
    std::vector<int> seen;
    while (static_cast<int>(seen.size()) < top_k) {
      const int e = pick(rng);
      if (std::find(seen.begin(), seen.end(), e) == seen.end()) seen.push_back(e);
    }
    for (int e : seen) {
      ids.push_back(e < local ? e : -1);
      wts.push_back(0.1f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f);
    }
  }
}

size_t bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return std::max(a.size(), b.size());
  size_t n = 0;
  for (size_t i = 0; i < a.size(); ++i) n += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
  return n;
}

// groups < 0: the first rows kernel (flags 0).
bool run(OnecatMoeExl3Desc d, size_t ws_bytes, int groups, std::vector<float>& out, OnecatSession sess,
         OnecatStream stream) {
  Dev<uint8_t> ws(ws_bytes);
  Dev<float> dout(static_cast<size_t>(d.num_tokens) * d.hidden_size);
  CHECK_CUDA(cudaMemset(dout.p, 0xff, dout.n * sizeof(float)));  // NaN: unwritten rows show
  d.workspace = ws.p;
  d.workspace_bytes = ws_bytes;
  d.output = dout.p;
  CHECK_OK(groups < 0 ? onecat_moe_exl3_forward_grouped(sess, &d, stream)
                      : onecat_moe_exl3_forward_grouped2(sess, &d, ONECAT_MOE_EXL3_GROUPED_DECODE2,
                                                         groups, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  return true;
}

bool test_bits(OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x2026);
  const Layer mixed(rng, 1024, 512, {2, 3, 4, 5, 3, 2, 5, 4}, {5, 4, 3, 2, 2, 3, 4, 5});
  const Layer uni3(rng, 1024, 512, std::vector<int>(8, 3), std::vector<int>(8, 3));
  const Layer uni4(rng, 512, 1024, std::vector<int>(8, 4), std::vector<int>(8, 4));
  struct Case {
    const char* name;
    const Layer* m;
    int T, top_k, experts, ksplit, uniform_k2;
    double sigma;
    bool small_ws;
  };
  const Case cases[] = {
      {"one token", &mixed, 1, 6, 8, 1, 0, 0., false},
      {"8 rows each", &mixed, 8, 8, 8, 1, 0, 0., false},
      {"9 rows each", &mixed, 9, 8, 8, 1, 0, 0., false},
      {"partial third group", &mixed, 21, 8, 8, 1, 0, 0., false},
      {"full fourth group", &mixed, 32, 8, 8, 1, 0, 0., false},
      {"passes of 32 + 1", &mixed, 33, 8, 8, 1, 0, 0., false},
      {"skew, 3/4 local", &mixed, 240, 6, 11, 1, 0, 1.5, false},
      {"skew, 1/4 local", &mixed, 200, 6, 32, 1, 0, 1.5, false},
      {"ksplit 2", &mixed, 77, 6, 11, 2, 0, 1., false},
      {"ksplit 4, uniform 3", &uni3, 64, 6, 8, 4, 3, 0., false},
      {"uniform 4, wide out", &uni4, 50, 6, 9, 1, 4, 1., false},
      {"token ranges", &mixed, 200, 6, 8, 1, 0, 1., true},
  };
  for (const Case& c : cases) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, c.T, c.top_k, c.experts, c.m->E, c.sigma, ids, wts);
    const Dev<uint16_t> x(random_x(rng, static_cast<size_t>(c.T) * c.m->H));
    const Dev<int32_t> dids(ids);
    const Dev<float> dw(wts);
    const OnecatMoeExl3Desc d = c.m->desc(x.p, dids.p, dw.p, c.T, c.top_k, c.ksplit, c.uniform_k2);
    size_t ws = 0;
    CHECK_OK(onecat_moe_exl3_grouped_workspace_size(&d, &ws));
    if (c.small_ws) ws /= 7;
    std::vector<float> ref, got;
    if (!run(d, ws, -1, ref, sess, stream)) return false;
    for (const int groups : {0, 2, 4}) {
      if (!run(d, ws, groups, got, sess, stream)) return false;
      const size_t diff = bit_diffs(ref, got);
      g_failures += diff != 0;
      std::printf("[%s] %-20s T=%3d ksplit=%d groups=%d: %zu of %zu values differ\n", diff ? "FAIL" : "PASS",
                  c.name, c.T, c.ksplit, groups, diff, ref.size());
    }
  }
  // Flags, on a step without tokens (nothing runs): the good pairs pass, the others are refused.
  const OnecatMoeExl3Desc d = mixed.desc(nullptr, nullptr, nullptr, 0, 1, 1, 0);
  constexpr int kD2 = ONECAT_MOE_EXL3_GROUPED_DECODE2;
  const struct { int flags, groups; OnecatStatus want; } pairs[] = {
      {0, 0, ONECAT_OK},   {kD2, 0, ONECAT_OK},  {kD2, 2, ONECAT_OK},
      {kD2, 4, ONECAT_OK}, {2, 0, ONECAT_ERR_INVALID_ARG}, {0, 4, ONECAT_ERR_INVALID_ARG},
      {kD2, 3, ONECAT_ERR_INVALID_ARG}};
  for (const auto& p : pairs) {
    const OnecatStatus got = onecat_moe_exl3_forward_grouped2(sess, &d, p.flags, p.groups, stream);
    g_failures += got != p.want;
    std::printf("[%s] flags %d groups %d -> status %d\n", got == p.want ? "PASS" : "FAIL", p.flags, p.groups,
                static_cast<int>(got));
  }
  return true;
}

// ---- bench ----

struct Timer {
  cudaEvent_t a, b;
  Timer() { cudaEventCreate(&a); cudaEventCreate(&b); }
  ~Timer() { cudaEventDestroy(a); cudaEventDestroy(b); }
  template <class F>
  double ms(int iters, F f) {
    f();
    cudaDeviceSynchronize();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float t = 0;
    cudaEventElapsedTime(&t, a, b);
    return t / iters;
  }
};

template <template <int, int> class SrcT, int MG>
void launch_test(const r2::Args& g, bool two) {
  r2::rows2_test_kernel<SrcT, MG><<<dim3(g.n / 32, two ? 2 * g.ne : g.ne, g.ksplit), r2::kWarps * 32>>>(g);
}

bool bench() {
  std::mt19937_64 rng(0xB0F);
  const int H = 5120, I = 2304, E = 96, top_k = 6;
  // Rates as counted in one layer of the served checkpoint (384 experts).
  const int n13[6] = {0, 0, 91, 256, 31, 6}, n2[6] = {0, 0, 48, 174, 65, 97};
  const auto rates = [&](const int (&n)[6]) {
    std::vector<int> v;
    for (int k2 = 2; k2 <= 5; ++k2) v.insert(v.end(), n[k2], k2);
    std::shuffle(v.begin(), v.end(), rng);
    v.resize(E);
    return v;
  };
  const auto r13 = rates(n13), r2v = rates(n2);
  const Layer m(rng, H, I, r13, r2v);
  const double weights = 3.0 * H * I * E;
  std::printf("[BENCH] %d local experts of 384, H=%d I=%d: trellis %.0f MB, as fp16 %.0f MB per layer and card\n",
              E, H, I, (m.w1.n + m.w3.n + m.w2.n) * 4e-6, weights * 2e-6);
  // The experts as fp16 tiles.
  const size_t ew = static_cast<size_t>(H) * I / 2;  // words per expert and projection
  Dev<uint32_t> f1(ew * E), f3(ew * E), f2(ew * E);
  std::vector<int64_t> fo(E);
  for (int e = 0; e < E; ++e) fo[e] = static_cast<int64_t>(ew) * e;
  const Dev<int64_t> dfo(fo);
  Timer tm;
  const double fill_ms = tm.ms(1, [&] {
    for (int e = 0; e < E; ++e) {
      r2::fill_kernel<<<dim3(I / 32, H / 16), 32>>>(m.w1.p + m.h1.offs[e], f1.p + fo[e], I / 16, r13[e]);
      r2::fill_kernel<<<dim3(I / 32, H / 16), 32>>>(m.w3.p + m.h3.offs[e], f3.p + fo[e], I / 16, r13[e]);
      r2::fill_kernel<<<dim3(H / 32, I / 16), 32>>>(m.w2.p + m.h2.offs[e], f2.p + fo[e], H / 16, r2v[e]);
    }
  });
  CHECK_CUDA(cudaGetLastError());
  std::printf("[BENCH] dequantizing them once: %.2f ms per layer\n", fill_ms);
  for (const int T : {240, 272, 512}) {
    std::vector<int32_t> ids;
    std::vector<float> wts;
    make_ids(rng, T, top_k, 384, E, 1.5, ids, wts);
    std::vector<int32_t> cnt(E + 1, 0), offs(E + 1, 0);
    for (int32_t e : ids) if (e >= 0) ++cnt[e];
    int groups = 0, pass2 = 0, pass4 = 0, empty = 0;
    for (int e = 0; e < E; ++e) {
      const int g = (cnt[e] + 7) / 8;
      offs[e + 1] = offs[e] + cnt[e];
      groups += g; pass2 += (g + 1) / 2; pass4 += (g + 3) / 4; empty += g == 0;
    }
    const int L = offs[E];
    const Dev<uint16_t> x(random_x(rng, static_cast<size_t>(T) * H));
    const Dev<int32_t> dids(ids), doffs(offs);
    const Dev<float> dw(wts);
    Dev<float> dout(static_cast<size_t>(T) * H);
    OnecatMoeExl3Desc d = m.desc(x.p, dids.p, dw.p, T, top_k, 1, 0);
    size_t wsb = 0;
    CHECK_OK(onecat_moe_exl3_grouped_workspace_size(&d, &wsb));
    Dev<uint8_t> ws(wsb);
    d.output = dout.p; d.workspace = ws.p; d.workspace_bytes = wsb;
    std::printf("[BENCH] T=%d: %d rows, %d experts without rows, %d groups of 8, decodes per tile set: %d (2 groups) %d (4 groups)\n",
                T, L, empty, groups, pass2, pass4);
    std::vector<float> ref;
    OnecatStatus st = ONECAT_OK;
    const auto forward = [&](int flags, int groups_per) {
      const double ms = tm.ms(20, [&] { st = onecat_moe_exl3_forward_grouped2(nullptr, &d, flags, groups_per, nullptr); });
      const auto got = dout.get();
      if (ref.empty()) ref = got;
      const size_t diff = bit_diffs(ref, got);
      g_failures += diff != 0;
      std::printf("[BENCH]   whole routed MoE, %-28s %7.3f ms  bits %s\n",
                  flags == 0 ? "current rows kernel" : groups_per == 2 ? "decode2, 2 groups" : "decode2, 4 groups",
                  ms, diff ? "DIFFER" : "identical");
    };
    for (int rep = 0; rep < 2; ++rep) {
      forward(0, 0);
      forward(ONECAT_MOE_EXL3_GROUPED_DECODE2, 2);
      forward(ONECAT_MOE_EXL3_GROUPED_DECODE2, 4);
    }
    CHECK_OK(st);
    // Only the two rows GEMM launches, on compact rows of random x': trellis against fp16 tiles.
    const Dev<uint16_t> xr(random_x(rng, static_cast<size_t>(L) * H));
    Dev<float> ya(static_cast<size_t>(L) * H), yb(static_cast<size_t>(L) * I);
    const auto half_p = [](const Dev<uint16_t>& v) { return reinterpret_cast<const half*>(v.p); };
    std::vector<float> y_ref[2];
    const auto gemms = [&](const char* name, bool fp16, auto launch) {
      const r2::Args w13{{fp16 ? f1.p : m.w1.p, fp16 ? dfo.p : m.o13.p, m.k13.p, half_p(xr), ya.p},
                         {fp16 ? f3.p : m.w3.p, fp16 ? dfo.p : m.o13.p, m.k13.p, half_p(xr), yb.p},
                         doffs.p, E, H, I, 1, 0, static_cast<int64_t>(L) * I};
      const r2::Args w2{{fp16 ? f2.p : m.w2.p, fp16 ? dfo.p : m.o2.p, m.k2.p, half_p(xr), ya.p}, {},
                        doffs.p, E, I, H, 1, 0, static_cast<int64_t>(L) * H};
      const double a = tm.ms(20, [&] { launch(w13, true); });
      const auto got13 = yb.get();
      const double b = tm.ms(20, [&] { launch(w2, false); });
      const auto got2 = ya.get();
      if (y_ref[0].empty()) { y_ref[0] = got13; y_ref[1] = got2; }
      const size_t diff = bit_diffs(y_ref[0], got13) + bit_diffs(y_ref[1], got2);
      g_failures += diff != 0;
      std::printf("[BENCH]   rows GEMMs only, %-28s gate+up %6.3f ms, down %6.3f ms, sum %6.3f ms  bits %s\n",
                  name, a, b, a + b, diff ? "DIFFER" : "identical");
    };
    gemms("trellis, 4 groups", false, [](const r2::Args& g, bool two) { launch_test<r2::TrellisSrc, 4>(g, two); });
    gemms("fp16 tiles, 4 groups", true, [](const r2::Args& g, bool two) { launch_test<r2::Fp16Src, 4>(g, two); });
    CHECK_CUDA(cudaGetLastError());
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "no session: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(sess);
  bool ok = test_bits(sess, stream);
  if (ok && argc > 1 && !std::strcmp(argv[1], "--bench")) ok = bench();
  onecat_session_destroy(sess);
  std::printf("%s test_exl3_rows2\n", ok && g_failures == 0 ? "[PASS]" : "[FAIL]");
  return ok && g_failures == 0 ? 0 : 1;
}
