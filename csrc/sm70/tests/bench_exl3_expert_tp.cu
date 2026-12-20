// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — W19 "expert TP" checks + microbench, one V100 (bench_exl3_expert_tp).
// Routed EXL3 experts cut along the FFN width in had128 blocks (DeepSeek-V4.1 TP4:
// 640/640/512/512 of 2304, onecat_exl3::inter_blocks, layer-0 pattern) vs whole experts
// per rank (EP4, owner = id % 4), with the decode2 kernels the engine runs (DECODE2=7:
// onecat_moe_exl3_forward2 + GROUP, EP ids mapped in-kernel).
//   default (CTest, E = 12 random experts at mixed rates, ~0.2 GB):
//     1. w1/w3: gemv2 on a rank's sliced trellis == the whole expert's gemv2 columns
//        [c0, c0 + len), BIT-IDENTICAL, ksplit 1/2/4 (the slice is the checkpoint's own tiles);
//     2. w2: one-hot rows of a rank's k-range == the same rows of the whole w2, BIT-IDENTICAL;
//     3. forward2: sum of the 4 rank outputs vs the whole-expert forward2 (and the EP owner sum
//        vs the same): the w2 k-sum is split over ranks, so ROUNDING ONLY; bar: max |err| <=
//        1e-4 x max |ref| (printed with the count of bit-equal outputs).
//   --bench [--rates l0_rates.txt] [--draws 64] [--prefill-tokens 512]: 384 experts at the
//     real layer-0 rates (m2-data l0_rates.txt, as test_exl3_decode2 --bench), ~5.2 GB VRAM;
//     uniform 6-of-384 routing (EP's best case: real routing is skewed); arms interleaved
//     per draw; layer time = slowest rank / owner of the draw:
//       [W19-GEMV]    gate/up and down gemv2 shapes: EP slots (n or k = 2304) vs TP slices;
//       [W19-DECODE]  T = 1, 2, 3, 4, 8: EP ksplit 1 (engine default) and 4 vs TP ksplit 1/2/4;
//       [W19-PREFILL] grouped prefill (W6 path), workspace capped at the engine's 160 MiB.
//     Every ms/token figure printed is a THEORETICAL projection (40 layers, routed MoE only).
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
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;
constexpr int kCbMul1 = 2;
constexpr int kFlagGroup = 1;  // ONECAT_MOE_EXL3_F2_GROUP
constexpr int kH = 5120, kI = 2304, kTopK = 6, kTp = 4;
constexpr size_t kEngineWsBytes = static_cast<size_t>(160) << 20;  // init.rs d_workspace floor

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

uint16_t h_bits(__half h) {
  uint16_t b;
  std::memcpy(&b, &h, 2);
  return b;
}

template <typename T>
struct Dev {
  T* p = nullptr;
  size_t n = 0;
  explicit Dev(size_t count) : n(count) {
    if (cudaMalloc(&p, std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) p = nullptr;
    if (p) cudaMemset(p, 0, std::max<size_t>(count, 1) * sizeof(T));
    cudaDeviceSynchronize();
  }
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
  for (size_t i = 0; i < t.size(); i += 4) {  // 4 words per draw (fast for 384 experts)
    const uint64_t r = rng();
    for (size_t j = 0; j < 4 && i + j < t.size(); ++j) t[i + j] = static_cast<uint16_t>(r >> (16 * j));
  }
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

// One routed expert on the host: trellis [k/16, n/16, 8*k2] int16 words (exllamav3 order),
// FP16 scales as bits. w1/w3 share K (as in every Mia expert).
struct Expert {
  int k2_13 = 3, k2_2 = 3;
  std::vector<uint16_t> w1, w3, w2, s1u, s1v, s3u, s3v, s2u, s2v;
};

Expert make_expert(std::mt19937_64& rng, int k2_13, int k2_2) {
  Expert e;
  e.k2_13 = k2_13;
  e.k2_2 = k2_2;
  e.w1 = random_trellis(rng, kH, kI, k2_13);
  e.w3 = random_trellis(rng, kH, kI, k2_13);
  e.w2 = random_trellis(rng, kI, kH, k2_2);
  e.s1u = random_scales(rng, kH, 0.005f, 0.03f);
  e.s3u = random_scales(rng, kH, 0.005f, 0.03f);
  e.s1v = random_scales(rng, kI, 0.2f, 1.f);
  e.s3v = random_scales(rng, kI, 0.2f, 1.f);
  e.s2u = random_scales(rng, kI, 0.005f, 0.03f);
  e.s2v = random_scales(rng, kH, 0.2f, 1.f);
  return e;
}

// Tiles [k0, k0 + kn) x [n0, n0 + nn) of a [kt, nt, tw] trellis, row-major (= rowmajor_window).
std::vector<uint16_t> window(const std::vector<uint16_t>& t, int nt, int tw, int k0, int kn, int n0,
                             int nn) {
  std::vector<uint16_t> o;
  o.reserve(static_cast<size_t>(kn) * nn * tw);
  for (int a = k0; a < k0 + kn; ++a) {
    const uint16_t* row = t.data() + (static_cast<size_t>(a) * nt + n0) * tw;
    o.insert(o.end(), row, row + static_cast<size_t>(nn) * tw);
  }
  return o;
}

// The intermediate slice [c0, c0 + len) of an expert, as onecat_exl3::expert_pack packs it:
// w1/w3 n-tiles + svh slice + whole suh; w2 k-tiles + suh slice + whole svh.
Expert slice(const Expert& e, int c0, int len) {
  Expert s;
  s.k2_13 = e.k2_13;
  s.k2_2 = e.k2_2;
  s.w1 = window(e.w1, kI / 16, 8 * e.k2_13, 0, kH / 16, c0 / 16, len / 16);
  s.w3 = window(e.w3, kI / 16, 8 * e.k2_13, 0, kH / 16, c0 / 16, len / 16);
  s.w2 = window(e.w2, kH / 16, 8 * e.k2_2, c0 / 16, len / 16, 0, kH / 16);
  s.s1u = e.s1u;
  s.s3u = e.s3u;
  s.s2v = e.s2v;
  s.s1v.assign(e.s1v.begin() + c0, e.s1v.begin() + c0 + len);
  s.s3v.assign(e.s3v.begin() + c0, e.s3v.begin() + c0 + len);
  s.s2u.assign(e.s2u.begin() + c0, e.s2u.begin() + c0 + len);
  return s;
}

// A rank's flat expert set (the kernel's [E_local] layout) at intermediate width I.
struct RankSet {
  int I = kI, E = 0;
  std::vector<uint16_t> w1, w3, w2, s1u, s1v, s3u, s3v, s2u, s2v;
  std::vector<int64_t> o13, o2;
  std::vector<int32_t> k13, k2;
  void add(const Expert& e) {
    o13.push_back(static_cast<int64_t>(w1.size() / 2));  // uint32 words
    o2.push_back(static_cast<int64_t>(w2.size() / 2));
    k13.push_back(e.k2_13);
    k2.push_back(e.k2_2);
    auto app = [](std::vector<uint16_t>& d, const std::vector<uint16_t>& s) {
      d.insert(d.end(), s.begin(), s.end());
    };
    app(w1, e.w1);
    app(w3, e.w3);
    app(w2, e.w2);
    app(s1u, e.s1u);
    app(s1v, e.s1v);
    app(s3u, e.s3u);
    app(s3v, e.s3v);
    app(s2u, e.s2u);
    app(s2v, e.s2v);
    ++E;
  }
};

struct RankDev {
  int I, E;
  Dev<uint16_t> d1, d3, d2, s1u, s1v, s3u, s3v, s2u, s2v;
  Dev<int64_t> o13, o2;
  Dev<int32_t> k13, k2;
  explicit RankDev(const RankSet& r)
      : I(r.I), E(r.E), d1(r.w1), d3(r.w3), d2(r.w2), s1u(r.s1u), s1v(r.s1v), s3u(r.s3u),
        s3v(r.s3v), s2u(r.s2u), s2v(r.s2v), o13(r.o13), o2(r.o2), k13(r.k13), k2(r.k2) {}
  size_t bytes() const {
    return 2 * (d1.n + d3.n + d2.n + s1u.n + s1v.n + s3u.n + s3v.n + s2u.n + s2v.n);
  }
  OnecatMoeExl3Desc desc(int T, int ksplit, const void* x, const int32_t* ids, const float* w,
                         float* out, void* ws, size_t ws_bytes) const {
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
    d.workspace = ws;
    d.workspace_bytes = ws_bytes;
    d.num_tokens = T;
    d.num_experts = E;
    d.top_k = kTopK;
    d.hidden_size = kH;
    d.intermediate_size = I;
    d.ksplit = ksplit;
    d.uniform_k2 = 0;
    d.codebook = kCbMul1;
    d.swiglu_limit = 10.f;
    return d;
  }
};

// Layer-0 TP4 slices (inter_blocks::inter_block_range(2304, 4, r, 0)).
void tp_layout(int c0[kTp], int len[kTp]) {
  const int w[kTp] = {640, 640, 512, 512};
  int c = 0;
  for (int r = 0; r < kTp; ++r) {
    c0[r] = c;
    len[r] = w[r];
    c += w[r];
  }
}

// gemv2, one projection: slot s -> expert ids[s], x [S, k] (unpermuted), y = sum of partials.
bool gemv2_sum(const std::vector<uint16_t>& tr, const std::vector<int64_t>& offs,
               const std::vector<int32_t>& k2, const std::vector<int32_t>& ids,
               const std::vector<uint16_t>& x, int k, int n, int ks, std::vector<float>& y) {
  const int S = static_cast<int>(ids.size());
  Dev<uint16_t> dtr(tr), dx(permute_x(x, k));
  Dev<int64_t> doffs(offs);
  Dev<int32_t> dk2(k2), dids(ids);
  Dev<float> dy(static_cast<size_t>(ks) * S * n);
  OnecatMoeExl3GemvDesc d{};
  d.trellis = dtr.p;
  d.expert_offsets = doffs.p;
  d.expert_k2 = dk2.p;
  d.slot_expert = dids.p;
  d.x = dx.p;
  d.y = dy.p;
  d.num_slots = S;
  d.k = k;
  d.n = n;
  d.ksplit = ks;
  d.codebook = kCbMul1;
  CHECK_OK(onecat_moe_exl3_gemv2(nullptr, &d, nullptr, 0, nullptr));
  CHECK_CUDA(cudaDeviceSynchronize());
  const std::vector<float> p = dy.get();
  y.assign(static_cast<size_t>(S) * n, 0.f);
  for (int z = 0; z < ks; ++z) {  // same fixed order as the mid / post kernels
    for (size_t i = 0; i < y.size(); ++i) y[i] += p[static_cast<size_t>(z) * S * n + i];
  }
  return true;
}

bool same_bits(float a, float b) {
  uint32_t x, y;
  std::memcpy(&x, &a, 4);
  std::memcpy(&y, &b, 4);
  return x == y;
}

// ---- default checks ----
bool run_checks(OnecatSession sess) {
  bool ok = true;
  std::mt19937_64 rng(0x519);
  const int E = 12;
  const int r13[E] = {3, 2, 3, 4, 3, 2, 3, 3, 4, 2, 3, 5};
  const int r2[E] = {3, 5, 4, 2, 5, 3, 3, 4, 5, 2, 3, 4};
  std::vector<Expert> ex;
  for (int e = 0; e < E; ++e) ex.push_back(make_expert(rng, r13[e], r2[e]));
  int c0[kTp], len[kTp];
  tp_layout(c0, len);
  RankSet full;
  for (const auto& e : ex) full.add(e);
  std::vector<RankSet> ranks(kTp);
  for (int r = 0; r < kTp; ++r) {
    ranks[r].I = len[r];
    for (const auto& e : ex) ranks[r].add(slice(e, c0[r], len[r]));
  }
  // 1. w1 / w3 slices: columns bit-identical to the whole expert's.
  std::vector<int32_t> ids(E);
  for (int e = 0; e < E; ++e) ids[e] = e;
  const auto x = random_x(rng, static_cast<size_t>(E) * kH, 1.f);
  for (const int ks : {1, 2, 4}) {
    for (int w = 0; w < 2; ++w) {
      std::vector<float> yf;
      if (!gemv2_sum(w ? full.w3 : full.w1, full.o13, full.k13, ids, x, kH, kI, ks, yf)) return false;
      for (int r = 0; r < kTp; ++r) {
        std::vector<float> yr;
        const RankSet& R = ranks[r];
        if (!gemv2_sum(w ? R.w3 : R.w1, R.o13, R.k13, ids, x, kH, len[r], ks, yr)) return false;
        size_t bad = 0;
        for (int s = 0; s < E; ++s) {
          for (int j = 0; j < len[r]; ++j) {
            bad += !same_bits(yr[static_cast<size_t>(s) * len[r] + j],
                              yf[static_cast<size_t>(s) * kI + c0[r] + j]);
          }
        }
        EXPECT(bad == 0, "w%d slice rank %d ksplit %d: %zu columns differ", w ? 3 : 1, r, ks, bad);
      }
    }
  }
  std::printf("[W19-CHECK] 1. w1/w3 rank slices == whole-expert columns, bit for bit (ksplit 1/2/4, 4 ranks, %d experts)%s\n",
              E, ok ? " PASS" : " FAIL");
  // 2. w2 k-slices: one-hot rows inside each rank's range are exact rows of the whole w2.
  bool ok2 = true;
  for (int r = 0; r < kTp; ++r) {
    std::vector<int32_t> sl;
    std::vector<int> rows;
    for (int e = 0; e < E; ++e) {
      for (int i : {0, 1, len[r] / 2, len[r] - 1}) {
        sl.push_back(e);
        rows.push_back(i);
      }
    }
    const int S = static_cast<int>(sl.size());
    std::vector<uint16_t> xs(static_cast<size_t>(S) * len[r], 0), xf(static_cast<size_t>(S) * kI, 0);
    const uint16_t one = h_bits(__float2half_rn(1.f));
    for (int s = 0; s < S; ++s) {
      xs[static_cast<size_t>(s) * len[r] + rows[s]] = one;
      xf[static_cast<size_t>(s) * kI + c0[r] + rows[s]] = one;
    }
    std::vector<float> ys, yf;
    if (!gemv2_sum(ranks[r].w2, ranks[r].o2, ranks[r].k2, sl, xs, len[r], kH, 1, ys)) return false;
    if (!gemv2_sum(full.w2, full.o2, full.k2, sl, xf, kI, kH, 1, yf)) return false;
    size_t bad = 0;
    for (size_t i = 0; i < ys.size(); ++i) bad += !same_bits(ys[i], yf[i]);
    EXPECT(bad == 0, "w2 k-slice rank %d: %zu of %zu one-hot outputs differ", r, bad, ys.size());
    ok2 = ok2 && bad == 0;
  }
  std::printf("[W19-CHECK] 2. w2 rank k-slices: one-hot rows == whole-expert rows, bit for bit%s\n",
              ok2 ? " PASS" : " FAIL");
  // 3. forward2: rank sum and EP owner sum vs the whole-expert forward (rounding only).
  const int T = 3;
  std::vector<int32_t> gid(static_cast<size_t>(T) * kTopK);
  std::vector<float> wts(gid.size());
  std::uniform_real_distribution<float> uw(0.05f, 0.3f);
  for (int t = 0; t < T; ++t) {
    std::vector<int> perm(E);
    for (int e = 0; e < E; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < kTopK; ++j) {
      gid[t * kTopK + j] = perm[j];
      wts[t * kTopK + j] = uw(rng);
    }
  }
  Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * kH, 1.f));
  Dev<int32_t> dg(gid);
  Dev<float> dw(wts), dout(static_cast<size_t>(T) * kH);
  Dev<uint8_t> ws(kEngineWsBytes);
  auto fwd = [&](const RankDev& rd, const int32_t* idp, const int32_t* map, int ks,
                 std::vector<float>& out) -> bool {
    const OnecatMoeExl3Desc d = rd.desc(T, ks, dx.p, idp, dw.p, dout.p, ws.p, kEngineWsBytes);
    CHECK_OK(onecat_moe_exl3_forward2(sess, &d, map, kFlagGroup, nullptr));
    CHECK_CUDA(cudaDeviceSynchronize());
    out = dout.get();
    return true;
  };
  std::vector<float> ref;
  {
    const RankDev fd(full);
    if (!fwd(fd, dg.p, nullptr, 1, ref)) return false;
  }
  double rmax = 0;
  for (float v : ref) rmax = std::max(rmax, static_cast<double>(std::fabs(v)));
  for (const int ks : {1, 2}) {
    std::vector<float> tpf(ref.size(), 0.f);
    for (int r = 0; r < kTp; ++r) {
      const RankDev rd(ranks[r]);
      std::vector<float> o;
      if (!fwd(rd, dg.p, nullptr, ks, o)) return false;
      for (size_t i = 0; i < o.size(); ++i) tpf[i] += o[i];  // fp32, rank order
    }
    std::vector<float> epf(ref.size(), 0.f);
    for (int o = 0; o < kTp && ks == 1; ++o) {
      RankSet own;
      std::vector<int32_t> map(E, -1);
      for (int e = o; e < E; e += kTp) {
        map[e] = own.E;
        own.add(ex[e]);
      }
      const RankDev od(own);
      Dev<int32_t> dm(map);
      std::vector<float> out;
      if (!fwd(od, dg.p, dm.p, 1, out)) return false;
      for (size_t i = 0; i < out.size(); ++i) epf[i] += out[i];
    }
    double etp = 0, eep = 0;
    size_t eq_tp = 0, eq_ep = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
      etp = std::max(etp, std::fabs(static_cast<double>(tpf[i]) - ref[i]));
      eq_tp += same_bits(tpf[i], ref[i]);
      if (ks == 1) {
        eep = std::max(eep, std::fabs(static_cast<double>(epf[i]) - ref[i]));
        eq_ep += same_bits(epf[i], ref[i]);
      }
    }
    EXPECT(etp <= 1e-4 * rmax, "TP4 forward2 ksplit %d: max err %.3g > 1e-4 x %.3g", ks, etp, rmax);
    std::printf("[W19-CHECK] 3. forward2 T=%d ksplit=%d: TP4 rank sum vs whole experts: max |err| %.3g (%.3g of max |ref| %.3g), %zu/%zu bit-equal",
                T, ks, etp, etp / rmax, rmax, eq_tp, ref.size());
    if (ks == 1) {
      std::printf(" | EP4 owner sum: max |err| %.3g (%.3g), %zu/%zu bit-equal", eep, eep / rmax,
                  eq_ep, ref.size());
    }
    std::printf("\n");
  }
  return ok && ok2;
}

// ---- bench ----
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
  for (int w = 0; w < 3; ++w) launch();
  cudaStreamSynchronize(cs);
  cudaEventRecord(t.a, cs);
  for (int i = 0; i < iters; ++i) launch();
  cudaEventRecord(t.b, cs);
  cudaEventSynchronize(t.b);
  float ms = 0.f;
  cudaEventElapsedTime(&ms, t.a, t.b);
  return 1e3 * ms / iters;
}

struct Stat {
  std::vector<double> v;
  double mean() const {
    double s = 0;
    for (double x : v) s += x;
    return v.empty() ? 0 : s / v.size();
  }
  double pct(double p) const {
    if (v.empty()) return 0;
    std::vector<double> s = v;
    std::sort(s.begin(), s.end());
    return s[std::min(s.size() - 1, static_cast<size_t>(p * s.size()))];
  }
};

struct BenchData {
  std::vector<std::unique_ptr<RankDev>> ep, tp;  // EP owners (96 whole experts), TP ranks (384 slices)
  std::vector<std::unique_ptr<Dev<int32_t>>> ep_map;  // [384] global -> owner-local
  std::vector<std::vector<int32_t>> ep_map_h;
  int c0[kTp], len[kTp];
};

bool build_bench(const std::string& rates_path, BenchData& b) {
  const int G = 384;
  std::vector<int> r13(G, 3), r2(G, 3);
  if (FILE* f = std::fopen(rates_path.c_str(), "r")) {
    int e, a, c;
    while (std::fscanf(f, "%d %d %d", &e, &a, &c) == 3) {
      if (e >= 0 && e < G) {
        r13[e] = a;
        r2[e] = c;
      }
    }
    std::fclose(f);
  } else {
    std::printf("[WARN] %s not readable: all rates K2 = 3\n", rates_path.c_str());
  }
  tp_layout(b.c0, b.len);
  std::mt19937_64 rng(0x519B);
  std::vector<RankSet> own(kTp), rk(kTp);
  b.ep_map_h.assign(kTp, std::vector<int32_t>(G, -1));
  for (int r = 0; r < kTp; ++r) rk[r].I = b.len[r];
  for (int e = 0; e < G; ++e) {
    const Expert x = make_expert(rng, r13[e], r2[e]);
    b.ep_map_h[e % kTp][e] = own[e % kTp].E;
    own[e % kTp].add(x);
    for (int r = 0; r < kTp; ++r) rk[r].add(slice(x, b.c0[r], b.len[r]));
  }
  for (int r = 0; r < kTp; ++r) {
    b.ep.push_back(std::make_unique<RankDev>(own[r]));
    own[r] = RankSet{};
    b.tp.push_back(std::make_unique<RankDev>(rk[r]));
    rk[r] = RankSet{};
    b.ep_map.push_back(std::make_unique<Dev<int32_t>>(b.ep_map_h[r]));
    if (!b.ep[r]->d2.p || !b.tp[r]->d2.p) {
      std::fprintf(stderr, "[FAIL] bench: device allocation failed\n");
      ++g_failures;
      return false;
    }
  }
  for (int r = 0; r < kTp; ++r) {
    std::printf("[W19-BENCH] rank %d: EP owner %d experts %.1f MiB | TP slice [%d, %d) x 384 experts %.1f MiB (bytes incl. suh/svh)\n",
                r, b.ep[r]->E, b.ep[r]->bytes() / 1048576.0, b.c0[r], b.c0[r] + b.len[r],
                b.tp[r]->bytes() / 1048576.0);
  }
  return true;
}

std::vector<int32_t> uniform_ids(std::mt19937_64& rng, int T) {
  std::vector<int32_t> ids(static_cast<size_t>(T) * kTopK);
  std::vector<int> perm(384);
  for (int t = 0; t < T; ++t) {
    for (int e = 0; e < 384; ++e) perm[e] = e;
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < kTopK; ++j) ids[t * kTopK + j] = perm[j];
  }
  return ids;
}

// gemv2 shapes alone: EP slots (s whole experts) vs TP (6 slices), one projection each.
bool bench_gemv(BenchData& b) {
  std::mt19937_64 rng(0x6E3);
  const cudaStream_t cs = nullptr;
  std::printf("\n[W19-GEMV] gemv2 alone, us per launch (mean of 50, 2 rounds interleaved); EP = whole experts of owner 0, TP = rank 0 (640) / rank 2 (512) slices of 6 experts\n");
  for (const int proj : {0, 1}) {  // 0 = w1 (k 5120, n inter), 1 = w2 (k inter, n 5120)
    for (const int ks : {1, 2, 4}) {
      auto run = [&](const RankDev& rd, int slots, int I) -> double {
        std::vector<int32_t> ids(slots);
        for (int s = 0; s < slots; ++s) ids[s] = (s * 7) % rd.E;
        const int k = proj ? I : kH, n = proj ? kH : I;
        Dev<int32_t> did(ids);
        Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(slots) * k, 1.f));
        Dev<float> dy(static_cast<size_t>(ks) * slots * n);
        OnecatMoeExl3GemvDesc d{};
        d.trellis = proj ? rd.d2.p : rd.d1.p;
        d.expert_offsets = proj ? rd.o2.p : rd.o13.p;
        d.expert_k2 = proj ? rd.k2.p : rd.k13.p;
        d.slot_expert = did.p;
        d.x = dx.p;
        d.y = dy.p;
        d.num_slots = slots;
        d.k = k;
        d.n = n;
        d.ksplit = ks;
        d.codebook = kCbMul1;
        double t = 0;
        for (int r = 0; r < 2; ++r) t += time_us([&] { onecat_moe_exl3_gemv2(nullptr, &d, nullptr, 0, nullptr); }, 50, cs);
        return t / 2;
      };
      const double e1 = run(*b.ep[0], 1, kI), e2 = run(*b.ep[0], 2, kI), e3 = run(*b.ep[0], 3, kI);
      const double t6 = run(*b.tp[0], 6, b.len[0]), t6s = run(*b.tp[2], 6, b.len[2]);
      std::printf("[W19-GEMV] %s ksplit=%d | EP 1/2/3 slots %6.1f %6.1f %6.1f us | TP 6 slices x %d %6.1f us, x %d %6.1f us\n",
                  proj ? "w2 (down)   " : "w1 (gate/up)", ks, e1, e2, e3, b.len[0], t6, b.len[2], t6s);
    }
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  return true;
}

bool bench_decode(OnecatSession sess, BenchData& b, int draws) {
  std::mt19937_64 rng(0xDEC2);
  const cudaStream_t cs = nullptr;  // legacy stream, as in test_exl3_decode2 --bench
  Dev<uint8_t> ws(kEngineWsBytes);
  std::printf("\n[W19-DECODE] forward2 + GROUP (DECODE2=7), uniform 6-of-384, %d draws per T, 20 launches per arm per rank, arms interleaved per draw; per draw the slowest rank/owner\n",
              draws);
  const int arms = 5;  // EP ks1, EP ks4, TP ks1, TP ks2, TP ks4
  const int arm_ks[arms] = {1, 4, 1, 2, 4};
  const char* arm_name[arms] = {"EP ks1", "EP ks4", "TP ks1", "TP ks2", "TP ks4"};
  for (const int T : {1, 2, 3, 4, 8}) {
    Stat st[arms];
    int tp_slow_wide = 0;
    for (int dr = 0; dr < draws; ++dr) {
      const auto gid = uniform_ids(rng, T);
      std::vector<float> wts(gid.size(), 0.15f);
      Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * kH, 1.f));
      Dev<int32_t> dg(gid);
      Dev<float> dw(wts), dout(static_cast<size_t>(T) * kH);
      for (int a = 0; a < arms; ++a) {
        const bool tp = a >= 2;
        double worst = 0;
        int worst_r = 0;
        for (int r = 0; r < kTp; ++r) {
          const RankDev& rd = tp ? *b.tp[r] : *b.ep[r];
          const int32_t* map = tp ? nullptr : b.ep_map[r]->p;
          const OnecatMoeExl3Desc d =
              rd.desc(T, arm_ks[a], dx.p, dg.p, dw.p, dout.p, ws.p, kEngineWsBytes);
          size_t need = 0;
          CHECK_OK(onecat_moe_exl3_workspace_size(&d, &need));
          if (need > kEngineWsBytes) {
            std::fprintf(stderr, "[FAIL] workspace %zu > %zu\n", need, kEngineWsBytes);
            ++g_failures;
            return false;
          }
          CHECK_OK(onecat_moe_exl3_forward2(sess, &d, map, kFlagGroup, nullptr));
          const double t = time_us([&] { onecat_moe_exl3_forward2(sess, &d, map, kFlagGroup, nullptr); }, 20, cs);
          if (t > worst) {
            worst = t;
            worst_r = r;
          }
        }
        st[a].v.push_back(worst);
        if (a == 2 && b.len[worst_r] == 640) ++tp_slow_wide;
      }
    }
    CHECK_CUDA(cudaDeviceSynchronize());
    std::printf("[W19-DECODE] T=%d |", T);
    for (int a = 0; a < arms; ++a) {
      std::printf(" %s mean %6.1f p50 %6.1f p90 %6.1f |", arm_name[a], st[a].mean(), st[a].pct(0.5),
                  st[a].pct(0.9));
    }
    const double best_tp = std::min({st[2].mean(), st[3].mean(), st[4].mean()});
    std::printf(" TP best / EP ks1 = x%.3f; slowest TP ks1 rank was a 640 one in %d/%d draws; 40 layers: EP ks1 %.3f ms, TP best %.3f ms per step, delta %.3f ms (THEORETICAL projection, routed MoE only)\n",
                best_tp / st[0].mean(), tp_slow_wide, draws, 40 * st[0].mean() / 1e3,
                40 * best_tp / 1e3, 40 * (best_tp - st[0].mean()) / 1e3);
  }
  return true;
}

bool bench_prefill(OnecatSession sess, BenchData& b, int T) {
  std::mt19937_64 rng(0x9F11);
  const cudaStream_t cs = nullptr;
  Dev<uint8_t> ws(kEngineWsBytes);
  std::printf("\n[W19-PREFILL] grouped prefill (onecat_moe_exl3_forward_grouped, ksplit 1), T=%d, uniform routing, workspace capped at %zu MiB (engine floor), 4 draws x 3 launches; per draw the slowest rank/owner\n",
              T, kEngineWsBytes >> 20);
  Stat ep, tp;
  for (int dr = 0; dr < 4; ++dr) {
    const auto gid = uniform_ids(rng, T);
    std::vector<float> wts(gid.size(), 0.15f);
    Dev<uint16_t> dx(random_x(rng, static_cast<size_t>(T) * kH, 1.f));
    Dev<int32_t> dg(gid);
    Dev<float> dw(wts), dout(static_cast<size_t>(T) * kH);
    double we = 0, wt = 0;
    for (int r = 0; r < kTp; ++r) {
      std::vector<int32_t> loc(gid.size());
      for (size_t s = 0; s < gid.size(); ++s) loc[s] = b.ep_map_h[r][gid[s]];
      Dev<int32_t> dl(loc);
      const OnecatMoeExl3Desc de = b.ep[r]->desc(T, 1, dx.p, dl.p, dw.p, dout.p, ws.p, kEngineWsBytes);
      const OnecatMoeExl3Desc dt = b.tp[r]->desc(T, 1, dx.p, dg.p, dw.p, dout.p, ws.p, kEngineWsBytes);
      CHECK_OK(onecat_moe_exl3_forward_grouped(sess, &de, nullptr));
      CHECK_OK(onecat_moe_exl3_forward_grouped(sess, &dt, nullptr));
      we = std::max(we, time_us([&] { onecat_moe_exl3_forward_grouped(sess, &de, nullptr); }, 3, cs));
      wt = std::max(wt, time_us([&] { onecat_moe_exl3_forward_grouped(sess, &dt, nullptr); }, 3, cs));
    }
    ep.v.push_back(we);
    tp.v.push_back(wt);
  }
  CHECK_CUDA(cudaDeviceSynchronize());
  std::printf("[W19-PREFILL] T=%d | EP slowest owner mean %.1f us | TP slowest rank mean %.1f us | TP / EP x%.3f | 40 layers: EP %.1f ms, TP %.1f ms per %d-token chunk (THEORETICAL projection, routed MoE only)\n",
              T, ep.mean(), tp.mean(), tp.mean() / ep.mean(), 40 * ep.mean() / 1e3,
              40 * tp.mean() / 1e3, T);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string rates = "l0_rates.txt";
  bool bench = false;
  int draws = 64, prefill_tokens = 512;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--rates") && i + 1 < argc) rates = argv[++i];
    else if (!std::strcmp(argv[i], "--draws") && i + 1 < argc) draws = std::max(1, std::atoi(argv[++i]));
    else if (!std::strcmp(argv[i], "--prefill-tokens") && i + 1 < argc) prefill_tokens = std::atoi(argv[++i]);
  }
  OnecatSession sess = nullptr;
  if (onecat_session_create(0, &sess) != ONECAT_OK) {
    std::fprintf(stderr, "Failed to create session: %s\n", onecat_last_error());
    return 1;
  }
  bool ok = run_checks(sess);
  if (bench && ok) {
    BenchData b;
    ok = build_bench(rates, b) && ok;
    if (ok) ok = bench_gemv(b) && ok;
    if (ok) ok = bench_decode(sess, b, draws) && ok;
    if (ok && prefill_tokens > 0) ok = bench_prefill(sess, b, prefill_tokens) && ok;
  }
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] bench_exl3_expert_tp\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] bench_exl3_expert_tp: %d failure(s)\n", g_failures);
  return 1;
}
