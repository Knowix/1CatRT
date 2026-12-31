// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — mul1 affine hoist (ONECAT_MOE_EXL3_F2_AFFINE_HOIST) against the
// decode2 path (forward2 + GROUP, live ONECAT_EXL3_DECODE2=7), one V100. See --help.
//   1. default path: forward2 without the flag is still BIT-IDENTICAL to
//      onecat_moe_exl3_forward.
//   2. hoisted path, several layer shapes, K2 = 2..5, T = 1..8, ksplit 1 / 2 / 4,
//      distinct / shared / one-expert / all-remote routings: rerun, expert_map and
//      GROUP do not change its bits; nothing is written past the workspace; a
//      replayed CUDA graph follows new ids; output close to decode2.
//   3. errors of both arms against an fp64 reference (exact integer h, kInv and
//      kBias, no fp16 weight rounding): every gemv on its own stored fp16 input, and
//      the whole layer. --real DIR repeats it on real layer-0 experts.
//   4. --bench-ep: an EP4 layer on one V100 (4 owners x 96 experts, uniform 6-of-384),
//      decode2 against hoist, each with the library's register bound and with >= 8
//      blocks per SM (exl3_gemv2_occ8_variant.cu, not in the library).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "kernels/common/exl3_decode2.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern "C" OnecatStatus exl3_occ8_forward2(OnecatSession sess, const OnecatMoeExl3Desc* desc,
                                           const int32_t* expert_map, int32_t flags,
                                           OnecatStream stream);

namespace {

namespace x3 = onecat::sm70::exl3;

constexpr int kTopK = 6;
constexpr int kGroup = ONECAT_MOE_EXL3_F2_GROUP;
constexpr int kHoist = ONECAT_MOE_EXL3_F2_AFFINE_HOIST;
constexpr size_t kGuard = 4096;
constexpr float kLimit = 10.f;
int g_failures = 0;

enum Arm { kArmDecode2, kArmHoist, kArmDecode2Occ8, kArmHoistOcc8, kArms };
const char* const kArmName[] = {"decode2", "hoist", "decode2-occ8", "hoist-occ8"};

OnecatStatus arm_forward(Arm a, OnecatSession sess, const OnecatMoeExl3Desc* d, const int32_t* map,
                         OnecatStream stream) {
  const int flags = kGroup | (a == kArmHoist || a == kArmHoistOcc8 ? kHoist : 0);
  return a >= kArmDecode2Occ8 ? exl3_occ8_forward2(sess, d, map, flags, stream)
                              : onecat_moe_exl3_forward2(sess, d, map, flags, stream);
}

#define CHECK_OK(expr)                                                                     \
  do {                                                                                     \
    const OnecatStatus st_ = (expr);                                                       \
    if (st_ != ONECAT_OK) {                                                                \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(st_), onecat_last_error());                     \
      ++g_failures;                                                                        \
      return false;                                                                        \
    }                                                                                      \
  } while (0)
#define CHECK_CUDA(expr)                                                                \
  do {                                                                                  \
    const cudaError_t e_ = (expr);                                                      \
    if (e_ != cudaSuccess) {                                                            \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> cuda=%s\n", __FILE__, __LINE__, #expr,  \
                   cudaGetErrorString(e_));                                             \
      ++g_failures;                                                                     \
      return false;                                                                     \
    }                                                                                   \
  } while (0)

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) {
      std::fprintf(stderr, "[FAIL] cudaMalloc of %zu bytes\n", count * sizeof(T));
      std::exit(1);
    }
  }
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) { put(h); }
  ~Dev() { cudaFree(p); }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void put(const std::vector<T>& h) {
    if (!h.empty()) cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }
  std::vector<T> get() const {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
  }
};

uint16_t f16(float v) {
  const __half h = __float2half_rn(v);
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}
double f64(uint16_t b) {
  __half h;
  std::memcpy(&h, &b, 2);
  return __half2float(h);
}

std::vector<uint16_t> scales(std::mt19937_64& rng, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> s(n);
  for (auto& v : s) v = f16((rng() & 1) ? u(rng) : -u(rng));
  return s;
}

// ---- one layer: host copy (for the fp64 reference) and device copy ----

struct Host {
  int H, I;
  std::vector<int32_t> k13, k2;
  std::vector<uint32_t> w[3];  // w1, w3, w2 trellis words
  std::vector<int64_t> o13, o2;
  std::vector<uint16_t> su[3], sv[3];
  int E() const { return static_cast<int>(k13.size()); }
  size_t words(int r) const { return static_cast<size_t>(H / 16) * (I / 16) * 4 * r; }
  void offsets() {
    int64_t a = 0, b = 0;
    for (size_t e = 0; e < k13.size(); ++e) {
      o13.push_back(a);
      o2.push_back(b);
      a += static_cast<int64_t>(words(k13[e]));
      b += static_cast<int64_t>(words(k2[e]));
    }
  }
};

Host random_layer(std::mt19937_64& rng, int H, int I, const std::vector<int32_t>& r13,
                  const std::vector<int32_t>& r2) {
  Host m{};
  m.H = H;
  m.I = I;
  m.k13 = r13;
  m.k2 = r2;
  m.offsets();
  for (int p = 0; p < 3; ++p) {
    size_t n = 0;
    for (const int r : p == 2 ? r2 : r13) n += m.words(r);
    m.w[p].resize(n);
    for (auto& v : m.w[p]) v = static_cast<uint32_t>(rng());
    m.su[p] = scales(rng, r13.size() * (p == 2 ? I : H), 0.005f, 0.03f);
    m.sv[p] = scales(rng, r13.size() * (p == 2 ? H : I), 0.2f, 1.f);
  }
  return m;
}

struct Layer {
  int H, I, E;
  Dev<uint32_t> w1, w3, w2;
  Dev<int64_t> o13, o2;
  Dev<int32_t> k13, k2;
  Dev<uint16_t> s1u, s1v, s3u, s3v, s2u, s2v;
  explicit Layer(const Host& m)
      : H(m.H), I(m.I), E(m.E()), w1(m.w[0]), w3(m.w[1]), w2(m.w[2]), o13(m.o13), o2(m.o2), k13(m.k13),
        k2(m.k2), s1u(m.su[0]), s1v(m.sv[0]), s3u(m.su[1]), s3v(m.sv[1]), s2u(m.su[2]), s2v(m.sv[2]) {}
  OnecatMoeExl3Desc desc(int T, int ksplit, const uint16_t* x, const int32_t* ids, const float* w,
                         float* out) const {
    OnecatMoeExl3Desc d{};
    d.hidden_states = x;
    d.expert_ids = ids;
    d.expert_weights = w;
    d.w1_trellis = w1.p;
    d.w3_trellis = w3.p;
    d.w2_trellis = w2.p;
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
    d.output = out;
    d.num_tokens = T;
    d.num_experts = E;
    d.top_k = kTopK;
    d.hidden_size = H;
    d.intermediate_size = I;
    d.ksplit = ksplit;
    d.codebook = 2;  // mul1
    d.swiglu_limit = kLimit;
    return d;
  }
};

std::vector<uint16_t> hidden(std::mt19937_64& rng, int T, int H) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(static_cast<size_t>(T) * H);
  for (auto& v : x) v = f16(nd(rng));
  return x;
}

std::vector<float> weights(std::mt19937_64& rng, int T) {
  std::vector<float> w(static_cast<size_t>(T) * kTopK);
  for (auto& v : w) v = 0.05f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
  return w;
}

enum Routing { kDistinct, kShared, kOneExpert, kRemote, kRoutings };
const char* const kRoutingName[] = {"distinct", "shared", "one-expert", "all-remote"};

// Local ids (-1 = other rank); about 1 in 4 slots is remote where it applies.
std::vector<int32_t> route(std::mt19937_64& rng, int E, int T, Routing r, bool remote = true) {
  std::vector<int32_t> ids;
  for (int t = 0; t < T; ++t) {
    std::vector<int32_t> perm(r == kShared ? std::min(E, 7) : E);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < kTopK; ++j) {
      if (r == kRemote) ids.push_back(-1);
      else if (r == kOneExpert) ids.push_back(E / 2);
      else ids.push_back(remote && rng() % 4 == 0 ? -1 : perm[j % perm.size()]);
    }
  }
  return ids;
}

struct Result {
  std::vector<float> out;
  std::vector<uint8_t> ws;
};

// flags < 0: the original onecat_moe_exl3_forward.
bool run(const Layer& m, int T, int ksplit, int flags, const Dev<uint16_t>& x, const Dev<int32_t>& ids,
         const Dev<int32_t>* map, const Dev<float>& w, OnecatSession sess, OnecatStream stream, Result& r) {
  Dev<float> dout(static_cast<size_t>(T) * m.H);
  cudaMemset(dout.p, 0x7f, dout.n * sizeof(float));
  OnecatMoeExl3Desc d = m.desc(T, ksplit, x.p, ids.p, w.p, dout.p);
  size_t bytes = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &bytes));
  Dev<uint8_t> ws(bytes + kGuard);
  cudaMemset(ws.p, 0xA5, ws.n);  // stale workspace content must not matter
  d.workspace = ws.p;
  d.workspace_bytes = bytes;
  if (flags < 0) CHECK_OK(onecat_moe_exl3_forward(sess, &d, stream));
  else CHECK_OK(onecat_moe_exl3_forward2(sess, &d, map ? map->p : nullptr, flags, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  r.out = dout.get();
  r.ws = ws.get();
  if (std::any_of(r.ws.end() - kGuard, r.ws.end(), [](uint8_t b) { return b != 0xA5; })) {
    std::fprintf(stderr, "[FAIL] write past the workspace (T=%d ksplit=%d flags=%d)\n", T, ksplit, flags);
    ++g_failures;
    return false;
  }
  return true;
}

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// ---- error statistics ----

struct Err {
  double e2 = 0, r2 = 0, e1 = 0, worst = 0, rel1 = 0, relworst = 0;
  size_t n = 0;
  void add(double y, double ref) {
    const double e = std::fabs(y - ref), q = e / std::max(std::fabs(ref), 1e-30);
    e2 += e * e;
    r2 += ref * ref;
    e1 += e;
    worst = std::max(worst, e);
    rel1 += q;
    relworst = std::max(relworst, q);
    ++n;
  }
  double rel_rms() const { return r2 > 0 ? std::sqrt(e2 / r2) : 0.0; }
  void print(const char* what, const char* arm) const {
    std::printf("[ERR] %-22s %-18s rms(ref) %.3e | abs mean %.2e max %.2e | relative RMS %.2e, max/rms(ref) %.2e | elementwise relative mean %.2e max %.1e\n",
                what, arm, std::sqrt(r2 / n), e1 / n, worst, rel_rms(), worst / std::sqrt(r2 / n), rel1 / n, relworst);
  }
};

// ---- fp64 reference ----

// Exact weights h kInv + kBias of one k x n matrix, row major.
std::vector<double> weights64(const uint32_t* tr, int k, int n, int k2) {
  std::vector<double> w(static_cast<size_t>(k) * n);
  const int tw = 4 * k2;
  for (int tk = 0; tk < k / 16; ++tk) {
    for (int tn = 0; tn < n / 16; ++tn) {
      const uint32_t* t = tr + (static_cast<size_t>(tk) * (n / 16) + tn) * tw;
      for (int p = 0; p < 256; ++p) {
        const int end = (p >> 1) * k2 + ((p & 1) ? k2 : (k2 >> 1));
        const int s = (end - 16 + 32 * tw) % (32 * tw), i = s >> 5, o = s & 31;
        const uint64_t v = (static_cast<uint64_t>(t[i]) << 32) | t[(i + 1) % tw];
        const uint32_t x = static_cast<uint32_t>((v >> (48 - o)) & 0xffffu) * 0x83DCD12Du;
        const int h = 1024 + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
        const int e = x3::tile_elem(p);
        w[static_cast<size_t>(tk * 16 + e / 16) * n + tn * 16 + e % 16] =
            h * static_cast<double>(x3::kMul1Inv) + static_cast<double>(x3::kMul1Bias);
      }
    }
  }
  return w;
}

void had64(double* v, int n) {
  for (int b = 0; b < n; b += 128) {
    for (int l = 1; l < 128; l *= 2)
      for (int i = 0; i < 128; ++i)
        if (!(i & l)) {
          const double p = v[b + i], q = v[b + (i | l)];
          v[b + i] = p + q;
          v[b + (i | l)] = p - q;
        }
    for (int i = 0; i < 128; ++i) v[b + i] /= std::sqrt(128.0);
  }
}

std::vector<double> gemv64(const std::vector<double>& w, const std::vector<double>& x, int n) {
  std::vector<double> y(n, 0.0);
  for (size_t i = 0; i < x.size(); ++i)
    for (int c = 0; c < n; ++c) y[c] += x[i] * w[i * n + c];
  return y;
}

size_t align256(size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); }

// Both arms against fp64: each gemv on the fp16 input the arm itself stored, and the layer.
bool test_error(const Host& h, const char* label, int T, int ksplit, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x66);
  const Layer m(h);
  const int H = h.H, I = h.I, S = T * kTopK;
  const std::vector<uint16_t> hx = hidden(rng, T, H);
  const std::vector<float> hw = weights(rng, T);
  const std::vector<int32_t> ids = route(rng, h.E(), T, kDistinct, false);
  const Dev<uint16_t> x(hx);
  const Dev<float> w(hw);
  const Dev<int32_t> dids(ids);
  Result r[2], base;
  if (!run(m, T, ksplit, -1, x, dids, nullptr, w, sess, stream, base)) return false;
  if (!run(m, T, ksplit, kGroup, x, dids, nullptr, w, sess, stream, r[0])) return false;
  if (!run(m, T, ksplit, kGroup | kHoist, x, dids, nullptr, w, sess, stream, r[1])) return false;
  // Workspace: xg, xu, yg, yu, h, yd. The hoisted arm reuses the start of xg, whose
  // values are the default arm's (pre is the same code).
  const size_t bx = align256(static_cast<size_t>(S) * H * 2), by = align256(static_cast<size_t>(ksplit) * S * I * 4);
  const size_t off_y[3] = {2 * bx, 2 * bx + by, 2 * bx + 2 * by + align256(static_cast<size_t>(S) * I * 2)};
  const size_t off_x[3] = {0, bx, 2 * bx + 2 * by};
  Err eg[3][2], el[2], hd, hdg[3];
  std::vector<double> out(static_cast<size_t>(T) * H, 0.0);
  for (int s = 0; s < S; ++s) {
    const int e = ids[s], t = s / kTopK;
    std::vector<double> y[3];
    std::vector<double> mid(I);
    for (int p = 0; p < 3; ++p) {  // w1, w3, w2
      const int k = p == 2 ? I : H, n = p == 2 ? H : I, r2 = p == 2 ? h.k2[e] : h.k13[e];
      const std::vector<double> wt = weights64(h.w[p].data() + (p == 2 ? h.o2[e] : h.o13[e]), k, n, r2);
      double got0[2] = {};
      std::vector<double> ref[2];
      for (int a = 0; a < 2; ++a) {
        const uint8_t* ws = r[p < 2 ? 0 : a].ws.data() + off_x[p];
        const uint16_t* xs = reinterpret_cast<const uint16_t*>(ws) + static_cast<size_t>(s) * k;
        std::vector<double> xi(k);
        for (int i = 0; i < k; ++i) xi[i] = f64(xs[x3::perm_elem(i)]);
        ref[a] = p < 2 && a == 1 ? ref[0] : gemv64(wt, xi, n);
      }
      for (int c = 0; c < n; ++c) {
        for (int a = 0; a < 2; ++a) {
          const float* yv = reinterpret_cast<const float*>(r[a].ws.data() + off_y[p]);
          float v = 0.f;
          for (int z = 0; z < ksplit; ++z) v += yv[(static_cast<size_t>(z) * S + s) * n + c];
          eg[p][a].add(v, ref[a][c]);
          got0[a] = v;
        }
        hdg[p].add(got0[1], got0[0]);
      }
      // the layer in fp64, no rounding of x' or h
      std::vector<double> xi(k);
      for (int i = 0; i < k; ++i)
        xi[i] = (p == 2 ? mid[i] : f64(hx[static_cast<size_t>(t) * H + i])) * f64(h.su[p][static_cast<size_t>(e) * k + i]);
      had64(xi.data(), k);
      y[p] = gemv64(wt, xi, n);
      had64(y[p].data(), n);
      for (int c = 0; c < n; ++c) y[p][c] *= f64(h.sv[p][static_cast<size_t>(e) * n + c]);
      if (p == 1) {
        for (int c = 0; c < I; ++c) {
          const double g = std::min(y[0][c], static_cast<double>(kLimit));
          const double u = std::max(std::min(y[1][c], static_cast<double>(kLimit)), -static_cast<double>(kLimit));
          mid[c] = g / (1.0 + std::exp(-g)) * u;
        }
      }
    }
    for (int c = 0; c < H; ++c) out[static_cast<size_t>(t) * H + c] += hw[s] * y[2][c];
  }
  for (size_t i = 0; i < out.size(); ++i) {
    el[0].add(r[0].out[i], out[i]);
    el[1].add(r[1].out[i], out[i]);
    hd.add(r[1].out[i], r[0].out[i]);
  }
  std::printf("[ERR] ---- %s: H=%d I=%d T=%d ksplit=%d\n", label, H, I, T, ksplit);
  const char* const pn[3] = {"gemv w1 (gate)", "gemv w3 (up)", "gemv w2 (down)"};
  bool ok = same(base.out, r[0].out);
  if (!ok) std::fprintf(stderr, "[FAIL] forward2 != forward (default path)\n");
  for (int p = 0; p < 3; ++p) {
    eg[p][0].print(pn[p], "decode2 vs fp64");
    eg[p][1].print(pn[p], "hoist vs fp64");
    hdg[p].print(pn[p], "hoist vs decode2");
    ok = ok && eg[p][1].rel_rms() < 0.5 * eg[p][0].rel_rms();
  }
  el[0].print("full MoE output", "decode2 vs fp64");
  el[1].print("full MoE output", "hoist vs fp64");
  hd.print("full MoE output", "hoist vs decode2");
  ok = ok && el[1].rel_rms() < 1.1 * el[0].rel_rms() && hd.rel_rms() < 2e-3;
  g_failures += !ok;
  std::printf("[%s] %s: default path bit-identical; hoisted gemv closer to fp64 than decode2, layer no worse\n",
              ok ? "PASS" : "FAIL", label);
  return ok;
}

bool test_paths(const Host& h, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x33);
  const Layer m(h);
  bool ok = true;
  std::vector<int32_t> map(3 * m.E, -1);  // global 3 e + 2 -> local e
  for (int e = 0; e < m.E; ++e) map[3 * e + 2] = e;
  const Dev<int32_t> dmap(map);
  double worst = 0.0;
  int cases = 0;
  for (const int T : {1, 2, 3, 4, 8}) {
    const Dev<uint16_t> x(hidden(rng, T, m.H));
    const Dev<float> w(weights(rng, T));
    for (int r = 0; r < kRoutings; ++r) {
      const std::vector<int32_t> ids = route(rng, m.E, T, static_cast<Routing>(r));
      std::vector<int32_t> glob(ids.size());
      for (size_t s = 0; s < ids.size(); ++s) glob[s] = ids[s] < 0 ? static_cast<int32_t>(3 * (s % m.E)) : 3 * ids[s] + 2;
      const Dev<int32_t> dids(ids), dglob(glob);
      for (const int ks : {1, 2, 4}) {
        Result v1, d2, d2m, a, b, c, e;
        if (!run(m, T, ks, -1, x, dids, nullptr, w, sess, stream, v1)) return false;
        if (!run(m, T, ks, kGroup, x, dids, nullptr, w, sess, stream, d2)) return false;
        if (!run(m, T, ks, kGroup, x, dglob, &dmap, w, sess, stream, d2m)) return false;
        if (!run(m, T, ks, kGroup | kHoist, x, dids, nullptr, w, sess, stream, a)) return false;
        if (!run(m, T, ks, kGroup | kHoist, x, dids, nullptr, w, sess, stream, b)) return false;
        if (!run(m, T, ks, kGroup | kHoist, x, dglob, &dmap, w, sess, stream, c)) return false;
        if (!run(m, T, ks, kHoist, x, dids, nullptr, w, sess, stream, e)) return false;
        Err d;
        for (size_t i = 0; i < a.out.size(); ++i) d.add(a.out[i], d2.out[i]);
        worst = std::max(worst, d.rel_rms());
        const bool base = same(v1.out, d2.out) && same(v1.out, d2m.out), det = same(a.out, b.out);
        const bool mp = same(a.out, c.out), gr = same(a.out, e.out), close = d.rel_rms() < 2e-3;
        const bool good = base && det && mp && gr && close;
        ok = ok && good;
        g_failures += !good;
        ++cases;
        if (!good)
          std::printf("[FAIL] H=%d I=%d T=%d ksplit=%d %s: default bits %d, hoist rerun %d map %d group %d, vs decode2 %.2e\n",
                      m.H, m.I, T, ks, kRoutingName[r], base, det, mp, gr, d.rel_rms());
      }
    }
  }
  std::printf("[%s] H=%d I=%d: %d cases (T, ksplit, routing): default path == forward bit for bit; hoist same bits on rerun / expert_map / no GROUP; worst relative RMS difference to decode2 %.2e\n",
              ok ? "PASS" : "FAIL", m.H, m.I, cases, worst);
  return ok;
}

bool test_graph(const Host& h, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x44);
  const Layer m(h);
  const int T = 4;
  const Dev<uint16_t> x(hidden(rng, T, m.H));
  const Dev<float> w(weights(rng, T));
  Dev<int32_t> ids(route(rng, m.E, T, kDistinct));
  Dev<float> out(static_cast<size_t>(T) * m.H);
  OnecatMoeExl3Desc d = m.desc(T, 1, x.p, ids.p, w.p, out.p);
  size_t bytes = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &bytes));
  Dev<uint8_t> ws(bytes);
  d.workspace = ws.p;
  d.workspace_bytes = bytes;
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  const OnecatStatus st = onecat_moe_exl3_forward2(sess, &d, nullptr, kGroup | kHoist, stream);
  CHECK_OK(onecat_graph_end_capture(cache, 1, stream));
  CHECK_OK(st);
  bool ok = true;
  for (const Routing r : {kDistinct, kOneExpert, kRemote, kShared, kDistinct}) {
    ids.put(route(rng, m.E, T, r));
    CHECK_OK(onecat_graph_launch(cache, 1, stream));
    CHECK_OK(onecat_stream_sync(stream));
    const std::vector<float> got = out.get();
    Result ref;
    if (!run(m, T, 1, kGroup | kHoist, x, ids, nullptr, w, sess, stream, ref)) return false;
    ok = ok && same(ref.out, got);
  }
  g_failures += !ok;
  std::printf("[%s] replayed CUDA graph of the hoisted path == direct call for 5 new routings\n", ok ? "PASS" : "FAIL");
  onecat_graph_cache_destroy(cache);
  return ok;
}

bool read_bin(const std::string& path, void* out, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  const size_t got = std::fread(out, 1, bytes, f);
  std::fclose(f);
  return got == bytes;
}

// Real layer-0 experts 0..3 as test_exl3_decode2 --real reads them; rates from l0_rates.txt.
bool test_real(const std::string& dir, OnecatSession sess, OnecatStream stream) {
  Host m{};
  m.H = 5120;
  m.I = 2304;
  FILE* f = std::fopen((dir + "/l0_rates.txt").c_str(), "r");
  int e, a, b;
  while (f && m.k13.size() < 4 && std::fscanf(f, "%d %d %d", &e, &a, &b) == 3) {
    m.k13.push_back(a);
    m.k2.push_back(b);
  }
  if (f) std::fclose(f);
  bool ok = m.k13.size() == 4;
  if (ok) m.offsets();
  for (int i = 0; ok && i < 4; ++i) {
    for (int p = 0; p < 3; ++p) {
      const std::string base = dir + "/layers.0.ffn.experts." + std::to_string(i) + (p == 0 ? ".w1" : p == 1 ? ".w3" : ".w2");
      const size_t at = m.w[p].size(), n = m.words(p == 2 ? m.k2[i] : m.k13[i]);
      const size_t k = p == 2 ? m.I : m.H, c = p == 2 ? m.H : m.I;
      m.w[p].resize(at + n);
      m.su[p].resize((i + 1) * k);
      m.sv[p].resize((i + 1) * c);
      ok = ok && read_bin(base + ".trellis.bin", m.w[p].data() + at, n * 4) &&
           read_bin(base + ".suh.bin", m.su[p].data() + i * k, k * 2) &&
           read_bin(base + ".svh.bin", m.sv[p].data() + i * c, c * 2);
    }
  }
  if (!ok) {
    std::fprintf(stderr, "[FAIL] real tensors not readable in %s\n", dir.c_str());
    ++g_failures;
    return false;
  }
  return test_error(m, "real layer-0 experts 0-3", 2, 1, sess, stream);
}

// ---- benchmark (the test_exl3_decode3 EP4 harness of PR #91) ----

template <typename F>
double time_us(const F& f, int n) {
  for (int i = 0; i < 3; ++i) f();
  cudaDeviceSynchronize();
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < n; ++i) f();
  cudaDeviceSynchronize();
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / n;
}

struct BenchOpts {
  std::string rates = "l0_rates.txt";
  int rounds = 5, first = 0;
  std::vector<int> rows = {1, 2, 3, 4, 8};
  std::vector<int> arms = {0, 1, 2, 3};  // [0] is the reference
};

bool bench_ep(const BenchOpts& opt, OnecatSession sess) {
  const int G = 384, owners = 4, draws = 16, na = static_cast<int>(opt.arms.size());
  std::vector<int32_t> r13(G, 3), r2(G, 3);
  if (FILE* f = std::fopen(opt.rates.c_str(), "r")) {
    int e, a, b;
    while (std::fscanf(f, "%d %d %d", &e, &a, &b) == 3) {
      if (e >= 0 && e < G) {
        r13[e] = a;
        r2[e] = b;
      }
    }
    std::fclose(f);
  } else {
    std::printf("[WARN] rates file '%s' not readable: every rate K2 = 3\n", opt.rates.c_str());
  }
  std::mt19937_64 rng(0xE4);
  std::vector<std::unique_ptr<Layer>> layers;
  std::vector<std::unique_ptr<Dev<int32_t>>> maps;
  for (int o = 0; o < owners; ++o) {
    std::vector<int32_t> a, b, map(G, -1);
    for (int e = o; e < G; e += owners) {
      map[e] = static_cast<int32_t>(a.size());
      a.push_back(r13[e]);
      b.push_back(r2[e]);
    }
    layers.push_back(std::make_unique<Layer>(random_layer(rng, 5120, 2304, a, b)));
    maps.push_back(std::make_unique<Dev<int32_t>>(map));
  }
  std::printf("[BENCH-EP] 4 owners x 96 experts, uniform 6-of-384, ksplit 1, %d draws, %d rounds, arm order rotates from %d; us per layer (pre + gemv + mid + gemv + post), slowest owner, median [min, max]\n",
              draws, opt.rounds, opt.first);
  for (const int T : opt.rows) {
    std::vector<double> times[kArms];
    const Dev<uint16_t> x(hidden(rng, T, 5120));
    const Dev<float> w(weights(rng, T));
    Dev<float> out(static_cast<size_t>(T) * 5120);
    std::vector<std::unique_ptr<Dev<int32_t>>> ids;
    for (int k = 0; k < draws; ++k) {
      std::vector<int32_t> v;
      for (int t = 0; t < T; ++t) {
        std::vector<int32_t> perm(G);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        v.insert(v.end(), perm.begin(), perm.begin() + kTopK);
      }
      ids.push_back(std::make_unique<Dev<int32_t>>(v));
    }
    OnecatMoeExl3Desc d = layers[0]->desc(T, 1, x.p, ids[0]->p, w.p, out.p);
    size_t bytes = 0;
    CHECK_OK(onecat_moe_exl3_workspace_size(&d, &bytes));
    Dev<uint8_t> ws(bytes);
    OnecatStatus bad = ONECAT_OK;
    for (int r = 0; r < opt.rounds; ++r) {
      double sum[kArms] = {};
      for (int k = 0; k < draws; ++k) {
        double worst[kArms] = {};
        for (int o = 0; o < owners; ++o) {
          d = layers[o]->desc(T, 1, x.p, ids[k]->p, w.p, out.p);
          d.workspace = ws.p;
          d.workspace_bytes = ws.n;
          for (int i = 0; i < na; ++i) {
            const int which = (i + r + k + opt.first) % na;
            const double us = time_us([&] {
              const OnecatStatus s = arm_forward(static_cast<Arm>(opt.arms[which]), sess, &d, maps[o]->p, nullptr);
              if (s != ONECAT_OK) bad = s;
            }, 20);
            worst[which] = std::max(worst[which], us);
          }
        }
        for (int i = 0; i < na; ++i) sum[i] += worst[i];
      }
      for (int i = 0; i < na; ++i) times[i].push_back(sum[i] / draws);
    }
    CHECK_OK(bad);
    CHECK_CUDA(cudaDeviceSynchronize());
    double ref = 0.0;
    for (int i = 0; i < na; ++i) {
      std::vector<double>& t = times[i];
      std::sort(t.begin(), t.end());
      const double med = t[t.size() / 2];
      if (i == 0) ref = med;
      std::printf("[BENCH-EP] T=%d | %-13s %7.2f [%.2f, %.2f] | %+.2f %% vs %s\n", T, kArmName[opt.arms[i]], med,
                  t.front(), t.back(), 100.0 * (med / ref - 1.0), kArmName[opt.arms[0]]);
    }
  }
  return true;
}

bool parse_list(const std::string& s, int lo, int hi, std::vector<int>& out) {
  out.clear();
  for (size_t at = 0; at <= s.size();) {
    const size_t end = std::min(s.find(',', at), s.size());
    out.push_back(std::atoi(s.substr(at, end - at).c_str()));
    if (out.back() < lo || out.back() > hi) return false;
    at = end + 1;
  }
  return true;
}

int usage(int rc) {
  std::printf(
      "test_exl3_affine_hoist [options]   one V100; without options: correctness and error checks\n"
      "  --real DIR     also the error check on real layer-0 experts (<name>.{trellis,suh,svh}.bin)\n"
      "  --bench-ep     also time an EP4 layer, decode2 against hoist (4 arms)\n"
      "  --bench-only   only the timing\n"
      "  --rows LIST    rows (tokens) to time, comma separated (default 1,2,3,4,8)\n"
      "  --arms LIST    0 decode2, 1 hoist, 2 decode2-occ8, 3 hoist-occ8 (default 0,1,2,3)\n"
      "  --rounds N     rounds (default 5)\n"
      "  --first N      arm that starts the first round (default 0)\n"
      "  --rates FILE   'expert w13_K2 w2_K2' per line, 384 experts (default l0_rates.txt)\n");
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  BenchOpts opt;
  std::string real;
  bool bench = false, only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") return usage(0);
    if (arg == "--bench-ep" || arg == "--bench-only") {
      bench = true;
      only = only || arg == "--bench-only";
      continue;
    }
    if (i + 1 >= argc) return usage(2);
    const std::string val = argv[++i];
    if (arg == "--real") real = val;
    else if (arg == "--rates") opt.rates = val;
    else if (arg == "--rounds") opt.rounds = std::max(1, std::atoi(val.c_str()));
    else if (arg == "--first") opt.first = std::max(0, std::atoi(val.c_str()));
    else if (arg == "--rows" && parse_list(val, 1, 256 / kTopK, opt.rows)) continue;
    else if (arg == "--arms" && parse_list(val, 0, kArms - 1, opt.arms) && opt.arms.size() <= kArms) continue;
    else return usage(2);
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session: %s\n", onecat_last_error());
    return 1;
  }
  const OnecatStream stream = onecat_session_compute_stream(sess);
  bool ok = true;
  if (!only) {
    std::mt19937_64 rng(0xD3);
    const std::vector<int32_t> r13 = {2, 3, 4, 5, 3, 2, 5, 4}, r2 = {5, 3, 4, 2, 3, 5, 2, 3};
    const int shapes[][2] = {{1024, 512}, {2048, 4096}, {5120, 2304}, {8192, 3072}};
    for (const auto& s : shapes) {
      const Host h = random_layer(rng, s[0], s[1], r13, r2);
      ok = test_paths(h, sess, stream) && ok;
      ok = test_error(h, "random trellis", 2, 1, sess, stream) && ok;
      if (s[0] == 5120) {
        ok = test_error(h, "random trellis", 2, 4, sess, stream) && ok;
        ok = test_graph(h, sess, stream) && ok;
      }
    }
    if (!real.empty()) ok = test_real(real, sess, stream) && ok;
  }
  if (bench) ok = bench_ep(opt, sess) && ok;
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_exl3_affine_hoist\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_affine_hoist: %d failure(s)\n", g_failures);
  return 1;
}
