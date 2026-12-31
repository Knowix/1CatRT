// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — EXL3 decode2 path (onecat_moe_exl3_gemv2 / _forward2): correctness
// against the existing kernels and a microbenchmark, one V100.
//   1. dequant exactness: one-hot inputs through gemv2 reproduce What (host
//      transcription of ExLlamaV3, as in test_exl3_moe.cu) bit for bit, K2 = 2..5,
//      both shapes, ksplit 1/2/4, mixed per-expert rates.
//   2. gemv2 vs onecat_moe_exl3_gemv: every split-K partial BIT-IDENTICAL (memcmp)
//      on random x, both shapes, mixed rates, -1 slots, ksplit 1/2/4/8.
//   3. GROUP (shared experts, up to 8 rows) == per-slot, bit-identical; expert_map
//      (global ids) == local ids, bit-identical.
//   4. forward2 vs onecat_moe_exl3_forward (mixed rates, -1 slots, clamp): output
//      bit-identical for T = 1..9, ksplit 1/2/4, flags 0 / GROUP, map / no map;
//      run-to-run identical.
//   5. --real <dir>: 1 + 4 on real Mia layer-0 experts (m2-data format).
//   6. --bench [--rates <l0_rates.txt>]: base vs decode2, same session, interleaved
//      (base, new, base, new): gemv per K and rows T = 1/2/4/8 (distinct and shared
//      experts), full forward, and an EP4-shaped layer (4 owners x 96 experts,
//      uniform 6-of-384 routing, slowest owner per draw).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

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
constexpr int kCbMul1 = 2;

#define CHECK_OK(expr)                                                                   \
  do {                                                                                   \
    OnecatStatus _st = (expr);                                                           \
    if (_st != ONECAT_OK) {                                                              \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> status=%d err='%s'\n", __FILE__, __LINE__, \
                   #expr, static_cast<int>(_st), onecat_last_error());                   \
      ++g_failures;                                                                      \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

#define CHECK_CUDA(expr)                                                                 \
  do {                                                                                   \
    cudaError_t _e = (expr);                                                             \
    if (_e != cudaSuccess) {                                                             \
      std::fprintf(stderr, "[FAIL] %s:%d: %s -> cuda=%s\n", __FILE__, __LINE__, #expr,     \
                   cudaGetErrorString(_e));                                              \
      ++g_failures;                                                                      \
      return false;                                                                      \
    }                                                                                    \
  } while (0)

#define EXPECT(cond, ...)                                                                \
  do {                                                                                   \
    if (!(cond)) {                                                                       \
      std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__);                        \
      std::fprintf(stderr, __VA_ARGS__);                                                 \
      std::fprintf(stderr, "\n");                                                        \
      ++g_failures;                                                                      \
      ok = false;                                                                        \
    }                                                                                    \
  } while (0)

// ---- host reference (ExLlamaV3 transcription, same as test_exl3_moe.cu) ----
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

uint16_t ref_decode_mul1(uint32_t s) {
  const uint32_t x = s * 0x83DCD12Du;
  const uint32_t sum = 0x6400u + (x & 0xffu) + ((x >> 8) & 0xffu) + ((x >> 16) & 0xffu) + (x >> 24);
  const double h = h2f(static_cast<uint16_t>(sum));
  return h_bits(__double2half(h * h2f(0x1eee) + h2f(0xc931)));
}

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

int ref_s_end(int k2, int i) {
  const int ka = k2 >> 1;
  const uint32_t mask = (k2 & 1) ? 0xAAAAu : 0u;
  int s = (i >> 4) * (16 * ka + ((k2 & 1) ? 8 : 0));
  for (int j = 0; j <= (i & 15); ++j) s += ka + ((mask >> j) & 1);
  return s;
}

uint32_t ref_window(const uint32_t* words, int nw, int start) {
  const int R = nw * 32;
  start %= R;
  if (start < 0) start += R;
  const int wi = start >> 5, o = start & 31;
  const uint64_t v = (static_cast<uint64_t>(words[wi]) << 32) | words[(wi + 1) % nw];
  return static_cast<uint32_t>((v >> (48 - o)) & 0xFFFFu);
}

std::vector<uint16_t> ref_dequant(const std::vector<uint16_t>& tr, int k, int n, int k2) {
  static const std::vector<int> perm = ref_perm();
  static std::vector<uint16_t> lut;
  if (lut.empty()) {
    lut.resize(65536);
    for (uint32_t s = 0; s < 65536; ++s) lut[s] = ref_decode_mul1(s);
  }
  const int nw = 4 * k2, ntn = n / 16;
  std::vector<int> start(256);
  for (int i = 0; i < 256; ++i) start[i] = ref_s_end(k2, i) - 16;
  std::vector<uint16_t> w(static_cast<size_t>(k) * n);
  std::vector<uint32_t> words(nw);
  for (int tk = 0; tk < k / 16; ++tk) {
    for (int tn = 0; tn < ntn; ++tn) {
      const uint16_t* t16 = tr.data() + (static_cast<size_t>(tk) * ntn + tn) * 2 * nw;
      for (int m = 0; m < nw; ++m) {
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

// decode2 x' order: half2 pairs [0, 4, 1, 5, 2, 6, 3, 7] per 16-element k-tile.
std::vector<uint16_t> permute_x(const std::vector<uint16_t>& x, int k) {
  std::vector<uint16_t> y(x.size());
  for (size_t r = 0; r < x.size() / k; ++r) {
    for (int e = 0; e < k; ++e) {
      const int pair = (e & 15) >> 1;
      const int pos = pair < 4 ? 2 * pair : 2 * (pair - 4) + 1;
      y[r * k + (e & ~15) + 2 * pos + (e & 1)] = x[r * k + e];
    }
  }
  return y;
}

// ---- device helpers ----
template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  Dev() = default;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) p = nullptr;
    if (p) cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T));
    cudaDeviceSynchronize();
  }
  // Ops run on non-blocking streams: finish the pageable upload before any op.
  explicit Dev(const std::vector<T>& h) : Dev(h.size()) {
    if (p && !h.empty()) cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
  }
  ~Dev() {
    if (p) cudaFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  std::vector<T> get() const {
    std::vector<T> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
  }
};

std::vector<uint16_t> random_trellis(std::mt19937_64& rng, int k, int n, int k2) {
  std::vector<uint16_t> t(static_cast<size_t>(k / 16) * (n / 16) * 8 * k2);
  for (auto& v : t) v = static_cast<uint16_t>(rng() & 0xffffu);
  return t;
}

std::vector<uint16_t> random_scales(std::mt19937_64& rng, size_t n, float lo, float hi) {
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

struct ExpertSet {
  std::vector<uint16_t> words16;
  std::vector<int64_t> offs;
  std::vector<int32_t> k2;
  std::vector<std::vector<uint16_t>> tr;  // per expert (for host What)
};

void add_expert(ExpertSet& s, const std::vector<uint16_t>& tr, int k2, bool keep) {
  s.offs.push_back(static_cast<int64_t>(s.words16.size() / 2));
  s.k2.push_back(k2);
  s.words16.insert(s.words16.end(), tr.begin(), tr.end());
  if (keep) s.tr.push_back(tr);
}

ExpertSet make_experts(std::mt19937_64& rng, int k, int n, const std::vector<int>& rates, bool keep) {
  ExpertSet s;
  for (int r : rates) add_expert(s, random_trellis(rng, k, n, r), r, keep);
  return s;
}

bool equal_bits(const std::vector<float>& a, const std::vector<float>& b, size_t* first) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    uint32_t x, y;
    std::memcpy(&x, &a[i], 4);
    std::memcpy(&y, &b[i], 4);
    if (x != y) {
      if (first) *first = i;
      return false;
    }
  }
  return true;
}

uint64_t fnv1a(const std::vector<float>& v) {
  uint64_t h = 1469598103934665603ull;
  const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
  for (size_t i = 0; i < v.size() * 4; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

struct GemvCase {
  int k, n, ksplit, uniform_k2;
};

// Raw [ksplit, S, n] partials. v2 = gemv2 with permuted x (flags, optional map:
// then `slots` are global ids).
bool gemv_raw(const ExpertSet& es, const std::vector<int32_t>& slots, const std::vector<uint16_t>& x,
              const GemvCase& c, bool v2, int flags, const std::vector<int32_t>* map,
              std::vector<float>& y_out, OnecatStream stream) {
  const int S = static_cast<int>(slots.size());
  Dev<uint16_t> dtr(es.words16), dx(v2 ? permute_x(x, c.k) : x);
  Dev<int64_t> doffs(es.offs);
  Dev<int32_t> dk2(es.k2), dslot(slots), dmap(map ? *map : std::vector<int32_t>{});
  Dev<float> dy(static_cast<size_t>(c.ksplit) * S * c.n);
  OnecatMoeExl3GemvDesc d{};
  d.trellis = dtr.p;
  d.expert_offsets = doffs.p;
  d.expert_k2 = c.uniform_k2 ? nullptr : dk2.p;
  d.slot_expert = dslot.p;
  d.x = dx.p;
  d.y = dy.p;
  d.num_slots = S;
  d.k = c.k;
  d.n = c.n;
  d.ksplit = c.ksplit;
  d.uniform_k2 = c.uniform_k2;
  d.codebook = kCbMul1;
  if (v2) {
    CHECK_OK(onecat_moe_exl3_gemv2(nullptr, &d, map ? dmap.p : nullptr, flags, stream));
  } else {
    CHECK_OK(onecat_moe_exl3_gemv(nullptr, &d, stream));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  y_out = dy.get();
  return true;
}

// 1: one-hot rows of x reproduce What rows exactly (after summing the partials).
bool test_onehot(const ExpertSet& es, int k, int n, const char* label, OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0xD2);
  const int E = static_cast<int>(es.offs.size());
  std::vector<std::vector<uint16_t>> what(E);
  for (int e = 0; e < E; ++e) what[e] = ref_dequant(es.tr[e], k, n, es.k2[e]);
  // 16 tile positions x 4 random k-tiles per expert, row r -> slot.
  std::vector<int32_t> slots;
  std::vector<int> rows;
  for (int e = 0; e < E; ++e) {
    for (int rep = 0; rep < 4; ++rep) {
      const int tk = static_cast<int>(rng() % (k / 16));
      for (int i = 0; i < 16; ++i) {
        slots.push_back(e);
        rows.push_back(tk * 16 + i);
      }
    }
  }
  const int S = static_cast<int>(slots.size());
  std::vector<uint16_t> x(static_cast<size_t>(S) * k, 0);
  for (int s = 0; s < S; ++s) x[static_cast<size_t>(s) * k + rows[s]] = h_bits(__float2half_rn(1.f));
  for (const int ks : {1, 2, 4}) {
    std::vector<float> y;
    if (!gemv_raw(es, slots, x, GemvCase{k, n, ks, 0}, true, 0, nullptr, y, stream)) return false;
    size_t bad = 0;
    for (int s = 0; s < S; ++s) {
      for (int c = 0; c < n; ++c) {
        float acc = y[static_cast<size_t>(s) * n + c];
        for (int z = 1; z < ks; ++z) acc += y[(static_cast<size_t>(z) * S + s) * n + c];
        const float ref = h2f(what[slots[s]][static_cast<size_t>(rows[s]) * n + c]);
        if (!(acc == ref)) ++bad;  // exact value (+0 / -0 equal)
      }
    }
    EXPECT(bad == 0, "%s one-hot ksplit %d: %zu values differ from What", label, ks, bad);
    std::string rates;
    for (int e = 0; e < E; ++e) rates += (e ? "," : "") + std::to_string(es.k2[e]);
    std::printf("[%s] dequant one-hot %-22s ksplit=%d: %d slots x %d cols, %zu of %zu differ (K2 %s)\n",
                bad == 0 ? "PASS" : "FAIL", label, ks, S, n, bad, static_cast<size_t>(S) * n,
                rates.c_str());
  }
  return ok;
}

// 2 + 3: gemv2 partials == gemv partials; GROUP == per-slot; map == local ids.
bool test_gemv_identity(OnecatStream stream) {
  bool ok = true;
  std::mt19937_64 rng(0xD3);
  for (const int shape : {0, 1}) {
    const int k = shape ? 2304 : 5120, n = shape ? 5120 : 2304;
    const ExpertSet es = make_experts(rng, k, n, {2, 3, 4, 5, 3, 2}, false);
    for (const int ks : {1, 2, 4, 8}) {
      for (const int uni : {0, 4}) {
        // 13 slots: repeats (for GROUP), -1 slots (EP), all rates.
        std::vector<int32_t> slots = {0, 1, -1, 2, 3, 1, 4, 5, -1, 1, 0, 3, 1};
        if (uni) slots = {2, 2, -1, 2, 2, 2, 2, 2, 2, 2, -1, 2, 2};  // 9 shares of one expert (> 8 rows)
        const auto x = random_x(rng, slots.size() * static_cast<size_t>(k), 1.f);
        std::vector<float> yb, y2, yg;
        const GemvCase c{k, n, ks, uni};
        if (!gemv_raw(es, slots, x, c, false, 0, nullptr, yb, stream)) return false;
        if (!gemv_raw(es, slots, x, c, true, 0, nullptr, y2, stream)) return false;
        if (!gemv_raw(es, slots, x, c, true, 1, nullptr, yg, stream)) return false;
        size_t f1 = 0, f2 = 0;
        const bool e1 = equal_bits(yb, y2, &f1), e2 = equal_bits(yb, yg, &f2);
        EXPECT(e1, "gemv2 != gemv (k %d ks %d uni %d) first diff %zu", k, ks, uni, f1);
        EXPECT(e2, "gemv2 GROUP != gemv (k %d ks %d uni %d) first diff %zu", k, ks, uni, f2);
        std::printf("[%s] gemv2 == gemv bit-identical k=%d n=%d ksplit=%d uniform_k2=%d: per-slot %s, GROUP %s (%zu partial values)\n",
                    e1 && e2 ? "PASS" : "FAIL", k, n, ks, uni, e1 ? "same" : "DIFF", e2 ? "same" : "DIFF",
                    yb.size());
      }
    }
    // expert_map: 24 global ids, 6 local, the rest -1.
    std::vector<int32_t> map(24, -1);
    for (int e = 0; e < 6; ++e) map[4 * e + 1] = e;
    std::vector<int32_t> glob = {1, 5, 0, 9, 13, 5, 17, 21, 2, 5, 1, 13, 5};
    std::vector<int32_t> loc(glob.size());
    for (size_t i = 0; i < glob.size(); ++i) loc[i] = map[glob[i]];
    const auto x = random_x(rng, glob.size() * static_cast<size_t>(k), 1.f);
    std::vector<float> yl, ym, ymg;
    const GemvCase c{k, n, 2, 0};
    if (!gemv_raw(es, loc, x, c, false, 0, nullptr, yl, stream)) return false;
    if (!gemv_raw(es, glob, x, c, true, 0, &map, ym, stream)) return false;
    if (!gemv_raw(es, glob, x, c, true, 1, &map, ymg, stream)) return false;
    const bool e1 = equal_bits(yl, ym, nullptr), e2 = equal_bits(yl, ymg, nullptr);
    EXPECT(e1 && e2, "gemv2 expert_map != local ids (k %d)", k);
    std::printf("[%s] gemv2 expert_map (global ids) == gemv local ids, k=%d: per-slot %s, GROUP %s\n",
                e1 && e2 ? "PASS" : "FAIL", k, e1 ? "same" : "DIFF", e2 ? "same" : "DIFF");
  }
  return ok;
}

// ---- forward ----
struct MoeSet {
  int H, I, E;
  ExpertSet w1, w3, w2;
  std::vector<uint16_t> s1u, s1v, s3u, s3v, s2u, s2v;
};

struct MoeDev {
  Dev<uint16_t> d1, d3, d2, s1u, s1v, s3u, s3v, s2u, s2v;
  Dev<int64_t> o13, o2;
  Dev<int32_t> k13, k2;
  explicit MoeDev(const MoeSet& m)
      : d1(m.w1.words16), d3(m.w3.words16), d2(m.w2.words16), s1u(m.s1u), s1v(m.s1v),
        s3u(m.s3u), s3v(m.s3v), s2u(m.s2u), s2v(m.s2v), o13(m.w1.offs), o2(m.w2.offs),
        k13(m.w1.k2), k2(m.w2.k2) {}
  OnecatMoeExl3Desc desc(const MoeSet& m, int T, int top_k, int ksplit, const void* x,
                         const int32_t* ids, const float* w, float* out) const {
    OnecatMoeExl3Desc d{};
    d.hidden_states = x;
    d.expert_ids = ids;
    d.expert_weights = w;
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
    d.output = out;
    d.num_tokens = T;
    d.num_experts = m.E;
    d.top_k = top_k;
    d.hidden_size = m.H;
    d.intermediate_size = m.I;
    d.ksplit = ksplit;
    d.uniform_k2 = 0;
    d.codebook = kCbMul1;
    d.swiglu_limit = 10.f;
    return d;
  }
};

MoeSet make_moe(std::mt19937_64& rng, int E, const std::vector<int>& r13, const std::vector<int>& r2) {
  MoeSet m;
  m.H = 5120;
  m.I = 2304;
  m.E = E;
  for (int e = 0; e < E; ++e) {
    add_expert(m.w1, random_trellis(rng, m.H, m.I, r13[e % r13.size()]), r13[e % r13.size()], false);
    add_expert(m.w3, random_trellis(rng, m.H, m.I, r13[e % r13.size()]), r13[e % r13.size()], false);
    add_expert(m.w2, random_trellis(rng, m.I, m.H, r2[e % r2.size()]), r2[e % r2.size()], false);
  }
  m.s1u = random_scales(rng, static_cast<size_t>(E) * m.H, 0.005f, 0.03f);
  m.s3u = random_scales(rng, static_cast<size_t>(E) * m.H, 0.005f, 0.03f);
  m.s1v = random_scales(rng, static_cast<size_t>(E) * m.I, 0.2f, 1.f);
  m.s3v = random_scales(rng, static_cast<size_t>(E) * m.I, 0.2f, 1.f);
  m.s2u = random_scales(rng, static_cast<size_t>(E) * m.I, 0.005f, 0.03f);
  m.s2v = random_scales(rng, static_cast<size_t>(E) * m.H, 0.2f, 1.f);
  return m;
}

// mode 0 = base forward, 1 = forward2, 2 = forward2 + GROUP; map: ids are global.
bool run_fwd(const MoeSet& m, const MoeDev& md, const std::vector<uint16_t>& x,
             const std::vector<int32_t>& ids, const std::vector<float>& wts, int T, int top_k,
             int ksplit, int mode, const std::vector<int32_t>* map, std::vector<float>& out,
             OnecatSession sess, OnecatStream stream) {
  Dev<uint16_t> dx(x);
  Dev<int32_t> dids(ids), dmap(map ? *map : std::vector<int32_t>{});
  Dev<float> dw(wts), dout(static_cast<size_t>(T) * m.H);
  OnecatMoeExl3Desc d = md.desc(m, T, top_k, ksplit, dx.p, dids.p, dw.p, dout.p);
  size_t wsb = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
  Dev<uint8_t> ws(wsb);
  d.workspace = ws.p;
  d.workspace_bytes = wsb;
  if (mode == 0) {
    CHECK_OK(onecat_moe_exl3_forward(sess, &d, stream));
  } else {
    CHECK_OK(onecat_moe_exl3_forward2(sess, &d, map ? dmap.p : nullptr, mode == 2 ? 1 : 0, stream));
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  return true;
}

bool forward_identity(const MoeSet& m, const char* label, unsigned seed, OnecatSession sess,
                      OnecatStream stream) {
  bool ok = true;
  const MoeDev md(m);
  std::mt19937_64 rng(seed);
  const int top_k = std::min(6, m.E);
  for (const int T : {1, 2, 4, 8, 9}) {
    const int S = T * top_k;
    std::vector<int32_t> ids(S);
    std::vector<float> wts(S);
    for (int t = 0; t < T; ++t) {
      std::vector<int> perm(m.E);
      for (int e = 0; e < m.E; ++e) perm[e] = e;
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int j = 0; j < top_k; ++j) {
        ids[t * top_k + j] = (rng() % 5 == 0) ? -1 : perm[j];  // ~20 % other-rank slots
        wts[t * top_k + j] = 0.05f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
      }
    }
    const auto x = random_x(rng, static_cast<size_t>(T) * m.H, 1.f);
    // EP map: local e <-> global 3 e + 2 of 3 E globals.
    std::vector<int32_t> map(3 * m.E, -1), glob(S);
    for (int e = 0; e < m.E; ++e) map[3 * e + 2] = e;
    for (int s = 0; s < S; ++s) glob[s] = ids[s] < 0 ? static_cast<int32_t>(3 * (s % m.E)) : 3 * ids[s] + 2;
    for (const int ks : {1, 2, 4}) {
      std::vector<float> ob, o1, o1b, og, om;
      if (!run_fwd(m, md, x, ids, wts, T, top_k, ks, 0, nullptr, ob, sess, stream)) return false;
      if (!run_fwd(m, md, x, ids, wts, T, top_k, ks, 1, nullptr, o1, sess, stream)) return false;
      if (!run_fwd(m, md, x, ids, wts, T, top_k, ks, 1, nullptr, o1b, sess, stream)) return false;
      if (!run_fwd(m, md, x, ids, wts, T, top_k, ks, 2, nullptr, og, sess, stream)) return false;
      if (!run_fwd(m, md, x, glob, wts, T, top_k, ks, 2, &map, om, sess, stream)) return false;
      size_t f = 0;
      const bool a = equal_bits(ob, o1, &f), b = equal_bits(o1, o1b, nullptr),
                 c = equal_bits(ob, og, nullptr), dd = equal_bits(ob, om, nullptr);
      EXPECT(a && b && c && dd, "%s forward2 T=%d ks=%d: f2 %d rerun %d group %d map %d (first %zu)",
             label, T, ks, a, b, c, dd, f);
      std::printf("[%s] forward2 == forward bit-identical %-12s T=%d ksplit=%d: forward2 %s, rerun %s, +GROUP %s, +GROUP+map %s (hash %016llx)\n",
                  a && b && c && dd ? "PASS" : "FAIL", label, T, ks, a ? "same" : "DIFF",
                  b ? "same" : "DIFF", c ? "same" : "DIFF", dd ? "same" : "DIFF",
                  static_cast<unsigned long long>(fnv1a(ob)));
    }
  }
  return ok;
}

bool read_file(const std::string& path, std::vector<uint16_t>& out) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  out.resize(static_cast<size_t>(sz) / 2);
  const size_t got = std::fread(out.data(), 2, out.size(), f);
  std::fclose(f);
  return got == out.size();
}

// 5: real layer-0 experts 0..3 (m2-data: <name>.{trellis,suh,svh}.bin).
bool test_real(const std::string& dir, OnecatSession sess, OnecatStream stream) {
  bool ok = true;
  MoeSet m;
  m.H = 5120;
  m.I = 2304;
  m.E = 4;
  ExpertSet one13, one2;
  for (int e = 0; e < m.E; ++e) {
    const char* proj[3] = {"w1", "w3", "w2"};
    for (int p = 0; p < 3; ++p) {
      const std::string base = dir + "/layers.0.ffn.experts." + std::to_string(e) + "." + proj[p];
      std::vector<uint16_t> tr, su, sv;
      if (!read_file(base + ".trellis.bin", tr) || !read_file(base + ".suh.bin", su) ||
          !read_file(base + ".svh.bin", sv)) {
        EXPECT(false, "missing real tensor %s", base.c_str());
        return false;
      }
      const int k = p < 2 ? m.H : m.I, n = p < 2 ? m.I : m.H;
      const int r = static_cast<int>(tr.size() / (static_cast<size_t>(k / 16) * (n / 16) * 8));
      ExpertSet& es = p == 0 ? m.w1 : p == 1 ? m.w3 : m.w2;
      add_expert(es, tr, r, false);
      if (p == 0) add_expert(one13, tr, r, true);
      if (p == 2) add_expert(one2, tr, r, true);
      su.resize(k);
      sv.resize(n);
      auto& vu = p == 0 ? m.s1u : p == 1 ? m.s3u : m.s2u;
      auto& vv = p == 0 ? m.s1v : p == 1 ? m.s3v : m.s2v;
      vu.insert(vu.end(), su.begin(), su.end());
      vv.insert(vv.end(), sv.begin(), sv.end());
    }
  }
  std::printf("[INFO] real layer-0 experts 0..3: w13 K2 = %d %d %d %d, w2 K2 = %d %d %d %d\n",
              m.w1.k2[0], m.w1.k2[1], m.w1.k2[2], m.w1.k2[3], m.w2.k2[0], m.w2.k2[1], m.w2.k2[2],
              m.w2.k2[3]);
  ok = test_onehot(one13, m.H, m.I, "real L0 w1 e0-3", stream) && ok;
  ok = test_onehot(one2, m.I, m.H, "real L0 w2 e0-3", stream) && ok;
  ok = forward_identity(m, "real L0 e0-3", 0x5EA1, sess, stream) && ok;
  return ok;
}

// ---- 6: bench ----
struct Timer {
  cudaEvent_t a, b;
  Timer() {
    cudaEventCreate(&a);
    cudaEventCreate(&b);
  }
  ~Timer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
};

template <typename F>
double time_us(F&& launch, int iters, cudaStream_t cs) {
  Timer t;
  for (int w = 0; w < 5; ++w) launch();
  cudaStreamSynchronize(cs);
  cudaEventRecord(t.a, cs);
  for (int i = 0; i < iters; ++i) launch();
  cudaEventRecord(t.b, cs);
  cudaEventSynchronize(t.b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, t.a, t.b);
  return 1e3 * ms / iters;
}

bool bench_gemv(OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0xBE2);
  cudaStream_t cs = nullptr;  // legacy stream, as in the test_exl3_moe bench
  (void)stream;
  const int H = 5120, I = 2304, E = 64, top_k = 6;
  std::printf("\n[BENCH-GEMV] gate projection k=%d n=%d, E=%d per rate, top_k=%d, ksplit=1; us per launch, mean of 2 interleaved rounds x 100 launches\n",
              H, I, E, top_k);
  for (const int k2 : {2, 3, 4, 5}) {
    const ExpertSet es = make_experts(rng, H, I, std::vector<int>(E, k2), false);
    Dev<uint16_t> dtr(es.words16);
    Dev<int64_t> doffs(es.offs);
    Dev<int32_t> dk2(es.k2);
    for (const int shared : {0, 1}) {
      for (const int T : {1, 2, 4, 8}) {
        const int S = T * top_k;
        std::vector<int32_t> ids(S);
        std::vector<int> first(E);
        for (int e = 0; e < E; ++e) first[e] = e;
        std::shuffle(first.begin(), first.end(), rng);
        for (int t = 0; t < T; ++t) {
          std::vector<int> perm(E);
          for (int e = 0; e < E; ++e) perm[e] = e;
          std::shuffle(perm.begin(), perm.end(), rng);
          for (int j = 0; j < top_k; ++j) ids[t * top_k + j] = shared ? first[j] : perm[j];
        }
        std::vector<int> u(ids.begin(), ids.end());
        std::sort(u.begin(), u.end());
        const int uniq = static_cast<int>(std::unique(u.begin(), u.end()) - u.begin());
        Dev<int32_t> dids(ids);
        const auto x = random_x(rng, static_cast<size_t>(S) * H, 1.f);
        Dev<uint16_t> dx(x), dxp(permute_x(x, H));
        Dev<float> dy(static_cast<size_t>(S) * I);
        OnecatMoeExl3GemvDesc d{};
        d.trellis = dtr.p;
        d.expert_offsets = doffs.p;
        d.expert_k2 = dk2.p;
        d.slot_expert = dids.p;
        d.y = dy.p;
        d.num_slots = S;
        d.k = H;
        d.n = I;
        d.ksplit = 1;
        d.codebook = kCbMul1;
        OnecatMoeExl3GemvDesc d2 = d;
        d.x = dx.p;
        d2.x = dxp.p;
        auto base = [&] { onecat_moe_exl3_gemv(sess, &d, nullptr); };
        auto v2 = [&] { onecat_moe_exl3_gemv2(sess, &d2, nullptr, 0, nullptr); };
        auto v2g = [&] { onecat_moe_exl3_gemv2(sess, &d2, nullptr, 1, nullptr); };
        double tb = 0, t2 = 0, tg = 0;
        for (int r = 0; r < 2; ++r) {
          tb += time_us(base, 100, cs);
          t2 += time_us(v2, 100, cs);
          tg += time_us(v2g, 100, cs);
        }
        tb /= 2;
        t2 /= 2;
        tg /= 2;
        CHECK_CUDA(cudaDeviceSynchronize());
        const double bytes = static_cast<double>(H) * I * k2 / 16.0;
        std::printf("[BENCH-GEMV] K=%.1f T=%d %s S=%2d uniq=%2d | base %7.1f us (%5.1f GB/s) | decode2 %7.1f us (%5.1f GB/s, x%.2f) | decode2+GROUP %7.1f us (x%.2f; unique-expert %5.1f GB/s)\n",
                    k2 / 2.0, T, shared ? "shared  " : "distinct", S, uniq, tb, S * bytes / tb / 1e3, t2,
                    S * bytes / t2 / 1e3, tb / t2, tg, tb / tg, uniq * bytes / tg / 1e3);
      }
    }
  }
  return true;
}

bool bench_forward(OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0xBE3);
  cudaStream_t cs = nullptr;  // legacy stream, as in the test_exl3_moe bench
  (void)stream;
  const int top_k = 6, E = 64;
  std::printf("\n[BENCH-FWD] full routed forward H=5120 I=2304, E=%d per rate, top_k=%d; us, mean of 2 interleaved rounds x 50 launches\n",
              E, top_k);
  for (const int k2 : {2, 3, 4, 5}) {
    const MoeSet m = make_moe(rng, E, {k2}, {k2});
    const MoeDev md(m);
    for (const int T : {1, 2, 4, 8}) {
      const int S = T * top_k;
      std::vector<int32_t> ids(S);
      std::vector<float> wts(S, 0.2f);
      for (int t = 0; t < T; ++t) {
        std::vector<int> perm(E);
        for (int e = 0; e < E; ++e) perm[e] = e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int j = 0; j < top_k; ++j) ids[t * top_k + j] = perm[j];
      }
      Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * m.H, 1.f));
      Dev<int32_t> dids(ids);
      Dev<float> dw(wts), dout(static_cast<size_t>(T) * m.H);
      for (const int ks : {1, 4}) {
        OnecatMoeExl3Desc d = md.desc(m, T, top_k, ks, dx.p, dids.p, dw.p, dout.p);
        size_t wsb = 0;
        CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
        Dev<uint8_t> ws(wsb);
        d.workspace = ws.p;
        d.workspace_bytes = wsb;
        auto base = [&] { onecat_moe_exl3_forward(sess, &d, nullptr); };
        auto v2 = [&] { onecat_moe_exl3_forward2(sess, &d, nullptr, 0, nullptr); };
        auto v2g = [&] { onecat_moe_exl3_forward2(sess, &d, nullptr, 1, nullptr); };
        double tb = 0, t2 = 0, tg = 0;
        for (int r = 0; r < 2; ++r) {
          tb += time_us(base, 50, cs);
          t2 += time_us(v2, 50, cs);
          tg += time_us(v2g, 50, cs);
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        std::printf("[BENCH-FWD] K=%.1f T=%d ksplit=%d | base %7.1f us | forward2 %7.1f us (x%.2f) | forward2+GROUP %7.1f us (x%.2f)\n",
                    k2 / 2.0, T, ks, tb / 2, t2 / 2, tb / t2, tg / 2, tb / tg);
      }
    }
  }
  return true;
}

// EP4 on one V100: 4 owners x 96 experts (owner = id % 4) at the real layer-0
// rates; uniform 6-of-384 routing, 32 draws per T; layer time = slowest owner.
bool bench_ep(const std::string& rates_path, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0xE4);
  cudaStream_t cs = nullptr;  // legacy stream, as in the test_exl3_moe bench
  (void)stream;
  const int G = 384, owners = 4, top_k = 6;
  std::vector<int> r13(G, 3), r2(G, 3);
  if (FILE* f = std::fopen(rates_path.c_str(), "r")) {
    int e, a, b;
    while (std::fscanf(f, "%d %d %d", &e, &a, &b) == 3) {
      if (e >= 0 && e < G) {
        r13[e] = a;
        r2[e] = b;
      }
    }
    std::fclose(f);
  } else {
    std::printf("[WARN] %s not readable: all rates K2 = 3\n", rates_path.c_str());
  }
  std::vector<MoeSet> sets;
  for (int o = 0; o < owners; ++o) {
    std::vector<int> a, b;
    for (int e = o; e < G; e += owners) {
      a.push_back(r13[e]);
      b.push_back(r2[e]);
    }
    sets.push_back(make_moe(rng, G / owners, a, b));
  }
  std::vector<MoeDev*> devs;
  for (auto& s : sets) devs.push_back(new MoeDev(s));
  std::printf("\n[BENCH-EP] EP4 on one V100: 4 owners x 96 experts, rates %s, uniform 6-of-384, 32 draws per T; per draw the slowest owner; arms interleaved per draw\n",
              rates_path.c_str());
  for (const int T : {1, 2, 4, 8}) {
    for (const int ks : {1, 4}) {
      const int S = T * top_k;
      double sum[4] = {0, 0, 0, 0};  // base, f2, f2+group, f2+group+map
      for (int draw = 0; draw < 32; ++draw) {
        std::vector<int32_t> gids(S);
        for (int t = 0; t < T; ++t) {
          std::vector<int> perm(G);
          for (int e = 0; e < G; ++e) perm[e] = e;
          std::shuffle(perm.begin(), perm.end(), rng);
          for (int j = 0; j < top_k; ++j) gids[t * top_k + j] = perm[j];
        }
        std::vector<float> wts(S, 0.15f);
        const auto x = random_x(rng, static_cast<size_t>(T) * 5120, 1.f);
        Dev<uint16_t> dx(x);
        Dev<float> dw(wts), dout(static_cast<size_t>(T) * 5120);
        Dev<int32_t> dg(gids);
        double worst[4] = {0, 0, 0, 0};
        for (int o = 0; o < owners; ++o) {
          std::vector<int32_t> loc(S), map(G, -1);
          for (int e = o; e < G; e += owners) map[e] = e / owners;
          for (int s = 0; s < S; ++s) loc[s] = map[gids[s]];
          Dev<int32_t> dl(loc), dm(map);
          OnecatMoeExl3Desc d = devs[o]->desc(sets[o], T, top_k, ks, dx.p, dl.p, dw.p, dout.p);
          size_t wsb = 0;
          CHECK_OK(onecat_moe_exl3_workspace_size(&d, &wsb));
          Dev<uint8_t> ws(wsb);
          d.workspace = ws.p;
          d.workspace_bytes = wsb;
          OnecatMoeExl3Desc dgm = d;
          dgm.expert_ids = dg.p;
          auto base = [&] { onecat_moe_exl3_forward(sess, &d, nullptr); };
          auto v2 = [&] { onecat_moe_exl3_forward2(sess, &d, nullptr, 0, nullptr); };
          auto v2g = [&] { onecat_moe_exl3_forward2(sess, &d, nullptr, 1, nullptr); };
          auto v2m = [&] { onecat_moe_exl3_forward2(sess, &dgm, dm.p, 1, nullptr); };
          const double t0 = time_us(base, 20, cs), t1 = time_us(v2, 20, cs);
          const double t2 = time_us(v2g, 20, cs), t3 = time_us(v2m, 20, cs);
          worst[0] = std::max(worst[0], t0);
          worst[1] = std::max(worst[1], t1);
          worst[2] = std::max(worst[2], t2);
          worst[3] = std::max(worst[3], t3);
        }
        for (int a = 0; a < 4; ++a) sum[a] += worst[a];
      }
      CHECK_CUDA(cudaDeviceSynchronize());
      for (double& v : sum) v /= 32;
      std::printf("[BENCH-EP] T=%d ksplit=%d | slowest owner mean: base %6.1f us | forward2 %6.1f (x%.2f) | +GROUP %6.1f (x%.2f) | +GROUP+map %6.1f (x%.2f) | 40 layers: base %.2f ms, best %.2f ms per step (routed MoE only, THEORETICAL projection)\n",
                  T, ks, sum[0], sum[1], sum[0] / sum[1], sum[2], sum[0] / sum[2], sum[3],
                  sum[0] / sum[3], 40 * sum[0] / 1e3, 40 * std::min({sum[1], sum[2], sum[3]}) / 1e3);
    }
  }
  for (auto* p : devs) delete p;
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string real_dir, rates = "l0_rates.txt";
  bool do_bench = false, bench_only = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--real") && i + 1 < argc) real_dir = argv[++i];
    else if (!std::strcmp(argv[i], "--rates") && i + 1 < argc) rates = argv[++i];
    else if (!std::strcmp(argv[i], "--bench")) do_bench = true;
    else if (!std::strcmp(argv[i], "--bench-only")) do_bench = bench_only = true;
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session: %s\n", onecat_last_error());
    return 1;
  }
  OnecatStream stream = onecat_session_compute_stream(sess);
  bool ok = true;
  if (!bench_only) {
    std::mt19937_64 rng(0xD1);
    for (const int shape : {0, 1}) {
      const int k = shape ? 2304 : 5120, n = shape ? 5120 : 2304;
      const ExpertSet es = make_experts(rng, k, n, {2, 3, 4, 5}, true);
      ok = test_onehot(es, k, n, shape ? "random w2-shape" : "random w13-shape", stream) && ok;
    }
    ok = test_gemv_identity(stream) && ok;
    std::mt19937_64 r2(0xD4);
    const MoeSet m = make_moe(r2, 8, {2, 3, 4, 5, 3}, {5, 3, 4, 2, 3, 5});
    ok = forward_identity(m, "random E=8", 0xF0, sess, stream) && ok;
  }
  if (!real_dir.empty()) ok = test_real(real_dir, sess, stream) && ok;
  if (do_bench) {
    ok = bench_gemv(sess, stream) && ok;
    ok = bench_forward(sess, stream) && ok;
    ok = bench_ep(rates, sess, stream) && ok;
  }
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_exl3_decode2\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_decode2: %d failure(s)\n", g_failures);
  return 1;
}
