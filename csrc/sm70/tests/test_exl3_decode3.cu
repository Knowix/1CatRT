// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright (c) 2025 Turboderp (ExLlamaV3, MIT; see NOTICE)
// 1CatRT V2 — EXL3 decode3 path (onecat_moe_exl3_forward3) against forward2 + GROUP
// (the live ONECAT_EXL3_DECODE2=7 path), one V100. Needs a GPU. See --help.
//   1. output BIT-IDENTICAL (memcmp) for T = 1, 2, 3, 4, 5, 8 on random trellises
//      with mixed rates K2 = 2..5: ksplit 1 / 2 / 4, local ids and an EP
//      expert_map, routings: distinct, shared experts, all on one expert (more
//      than 8 slots), no local expert; a rerun gives the same bits; nothing is
//      written past the workspace size. ksplit 1 also runs the two benchmark-only
//      gemv variants (exl3_gemv3_variants.cuh).
//   2. CUDA graph: one captured forward3 replayed after the ids change in place
//      still equals forward2 (the launch grids do not depend on the routing).
//   3. --bench-ep: an EP4 layer on one V100 (4 owners x 96 experts, uniform 6-of-384
//      routing), forward2 against forward3 and / or the variants in alternating
//      rounds: median [min, max] over rounds of the mean slowest-owner time.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python headers. Zero getenv().

#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include "exl3_gemv3_variants.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kH = 5120, kI = 2304, kTopK = 6;
constexpr int kGroupFlag = ONECAT_MOE_EXL3_F2_GROUP;
constexpr size_t kGuard = 4096;

// What computes a layer. kDirect / kStaged exist in this program only.
enum Arm { kDecode2, kProd, kDirect, kStaged, kArms };
const char* const kArmName[] = {"decode2", "prod", "no-staging", "staging-nobranch"};

OnecatStatus arm_workspace(Arm a, const OnecatMoeExl3Desc* d, size_t* bytes) {
  if (a == kDecode2) return onecat_moe_exl3_workspace_size(d, bytes);
  return a == kProd ? onecat_moe_exl3_workspace_size3(d, bytes) : variant_workspace_size(d, bytes);
}
OnecatStatus arm_forward(Arm a, OnecatSession sess, const OnecatMoeExl3Desc* d, const int32_t* map,
                         OnecatStream stream) {
  if (a == kDecode2) return onecat_moe_exl3_forward2(sess, d, map, kGroupFlag, stream);
  if (a == kProd) return onecat_moe_exl3_forward3(sess, d, map, 0, stream);
  return variant_forward(a == kStaged, sess, d, map, stream);
}
int g_failures = 0;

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

std::vector<uint16_t> scales(std::mt19937_64& rng, size_t n, float lo, float hi) {
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<uint16_t> s(n);
  for (auto& v : s) v = f16((rng() & 1) ? u(rng) : -u(rng));
  return s;
}

std::vector<uint16_t> hidden(std::mt19937_64& rng, int T) {
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<uint16_t> x(static_cast<size_t>(T) * kH);
  for (auto& v : x) v = f16(nd(rng));
  return x;
}

// All experts of one projection: random trellis words, any bit pattern decodes.
struct Proj {
  std::vector<uint32_t> words;
  std::vector<int64_t> offs;
  Proj(std::mt19937_64& rng, const std::vector<int32_t>& k2) {
    for (const int r : k2) {
      offs.push_back(static_cast<int64_t>(words.size()));
      const size_t n = static_cast<size_t>(kH / 16) * (kI / 16) * 4 * r;
      for (size_t i = 0; i < n; ++i) words.push_back(static_cast<uint32_t>(rng()));
    }
  }
};

struct Layer {
  int E;
  std::unique_ptr<Dev<uint32_t>> w1, w3, w2;
  std::unique_ptr<Dev<int64_t>> o13, o2;
  Dev<int32_t> k13, k2;
  Dev<uint16_t> s1u, s1v, s3u, s3v, s2u, s2v;
  Layer(std::mt19937_64& rng, const std::vector<int32_t>& r13, const std::vector<int32_t>& r2)
      : E(static_cast<int>(r13.size())), k13(r13), k2(r2),
        s1u(scales(rng, r13.size() * kH, 0.005f, 0.03f)), s1v(scales(rng, r13.size() * kI, 0.2f, 1.f)),
        s3u(scales(rng, r13.size() * kH, 0.005f, 0.03f)), s3v(scales(rng, r13.size() * kI, 0.2f, 1.f)),
        s2u(scales(rng, r13.size() * kI, 0.005f, 0.03f)), s2v(scales(rng, r13.size() * kH, 0.2f, 1.f)) {
    const Proj a(rng, r13), b(rng, r13), c(rng, r2);
    w1 = std::make_unique<Dev<uint32_t>>(a.words);
    w3 = std::make_unique<Dev<uint32_t>>(b.words);
    w2 = std::make_unique<Dev<uint32_t>>(c.words);
    o13 = std::make_unique<Dev<int64_t>>(a.offs);
    o2 = std::make_unique<Dev<int64_t>>(c.offs);
  }
  OnecatMoeExl3Desc desc(int T, int ksplit, const uint16_t* x, const int32_t* ids, const float* w,
                         float* out) const {
    OnecatMoeExl3Desc d{};
    d.hidden_states = x;
    d.expert_ids = ids;
    d.expert_weights = w;
    d.w1_trellis = w1->p;
    d.w3_trellis = w3->p;
    d.w2_trellis = w2->p;
    d.w13_offsets = o13->p;
    d.w13_k2 = k13.p;
    d.w2_offsets = o2->p;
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
    d.hidden_size = kH;
    d.intermediate_size = kI;
    d.ksplit = ksplit;
    d.codebook = 2;  // mul1
    d.swiglu_limit = 10.f;
    return d;
  }
};

bool same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

bool run(const Layer& m, int T, int ksplit, Arm arm, const Dev<uint16_t>& x, const Dev<int32_t>& ids,
         const Dev<int32_t>* map, const Dev<float>& w, OnecatSession sess, OnecatStream stream,
         std::vector<float>& out) {
  Dev<float> dout(static_cast<size_t>(T) * kH);
  cudaMemset(dout.p, 0x7f, dout.n * sizeof(float));
  OnecatMoeExl3Desc d = m.desc(T, ksplit, x.p, ids.p, w.p, dout.p);
  size_t bytes = 0;
  CHECK_OK(arm_workspace(arm, &d, &bytes));
  Dev<uint8_t> ws(bytes + kGuard);
  cudaMemset(ws.p, 0xA5, ws.n);  // stale workspace content must not matter
  d.workspace = ws.p;
  d.workspace_bytes = bytes;
  CHECK_OK(arm_forward(arm, sess, &d, map ? map->p : nullptr, stream));
  CHECK_CUDA(cudaDeviceSynchronize());
  out = dout.get();
  std::vector<uint8_t> guard(kGuard);
  CHECK_CUDA(cudaMemcpy(guard.data(), ws.p + bytes, kGuard, cudaMemcpyDeviceToHost));
  if (std::any_of(guard.begin(), guard.end(), [](uint8_t b) { return b != 0xA5; })) {
    std::fprintf(stderr, "[FAIL] write past the workspace (T=%d ksplit=%d %s)\n", T, ksplit, kArmName[arm]);
    ++g_failures;
    return false;
  }
  return true;
}

enum Routing { kDistinct, kShared, kOneExpert, kRemote, kRoutings };
const char* const kRoutingName[] = {"distinct", "shared", "one-expert", "all-remote"};

// Local ids (-1 = other rank); about 1 in 4 slots is remote where it applies.
std::vector<int32_t> route(std::mt19937_64& rng, int E, int T, Routing r) {
  std::vector<int32_t> ids;
  for (int t = 0; t < T; ++t) {
    std::vector<int32_t> perm(r == kShared ? std::min(E, 7) : E);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int j = 0; j < kTopK; ++j) {
      if (r == kRemote) ids.push_back(-1);
      else if (r == kOneExpert) ids.push_back(E / 2);
      else ids.push_back(rng() % 4 == 0 ? -1 : perm[j]);
    }
  }
  return ids;
}

std::vector<float> weights(std::mt19937_64& rng, int T) {
  std::vector<float> w(static_cast<size_t>(T) * kTopK);
  for (auto& v : w) v = 0.05f + 0.3f * static_cast<float>(rng() % 1000) / 1000.f;
  return w;
}

bool test_identity(const Layer& m, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x33);
  bool ok = true;
  std::vector<int32_t> map(3 * m.E, -1);  // global 3 e + 2 -> local e
  for (int e = 0; e < m.E; ++e) map[3 * e + 2] = e;
  const Dev<int32_t> dmap(map);
  for (const int T : {1, 2, 3, 4, 5, 8}) {
    const Dev<uint16_t> x(hidden(rng, T));
    const Dev<float> w(weights(rng, T));
    for (int r = 0; r < kRoutings; ++r) {
      const std::vector<int32_t> ids = route(rng, m.E, T, static_cast<Routing>(r));
      std::vector<int32_t> glob(ids.size());
      for (size_t s = 0; s < ids.size(); ++s) glob[s] = ids[s] < 0 ? static_cast<int32_t>(3 * (s % m.E)) : 3 * ids[s] + 2;
      const Dev<int32_t> dids(ids), dglob(glob);
      for (const int ks : {1, 2, 4}) {
        std::vector<float> ref, o;
        if (!run(m, T, ks, kDecode2, x, dids, nullptr, w, sess, stream, ref)) return false;
        for (const Arm arm : {kProd, kDirect, kStaged}) {
          if (arm != kProd && ks != 1) continue;  // the variants take whole 4-k-tile passes only
          bool a = true, b = true;
          for (int rerun = 0; rerun < 2; ++rerun) {
            if (!run(m, T, ks, arm, x, dids, nullptr, w, sess, stream, o)) return false;
            a = a && same(ref, o);
            if (!run(m, T, ks, arm, x, dglob, &dmap, w, sess, stream, o)) return false;
            b = b && same(ref, o);
          }
          ok = ok && a && b;
          g_failures += !(a && b);
          std::printf("[%s] %-16s == forward2+GROUP T=%d ksplit=%d %-10s: local ids %s, expert_map %s\n",
                      a && b ? "PASS" : "FAIL", kArmName[arm], T, ks, kRoutingName[r], a ? "same" : "DIFF",
                      b ? "same" : "DIFF");
        }
      }
    }
  }
  return ok;
}

bool test_graph(const Layer& m, OnecatSession sess, OnecatStream stream) {
  std::mt19937_64 rng(0x44);
  const int T = 4;
  const Dev<uint16_t> x(hidden(rng, T));
  const Dev<float> w(weights(rng, T));
  Dev<int32_t> ids(route(rng, m.E, T, kDistinct));
  Dev<float> out(static_cast<size_t>(T) * kH);
  OnecatMoeExl3Desc d = m.desc(T, 1, x.p, ids.p, w.p, out.p);
  size_t bytes = 0;
  CHECK_OK(onecat_moe_exl3_workspace_size3(&d, &bytes));
  Dev<uint8_t> ws(bytes);
  d.workspace = ws.p;
  d.workspace_bytes = bytes;
  OnecatGraphCache cache = nullptr;
  CHECK_OK(onecat_graph_cache_create(sess, &cache));
  CHECK_OK(onecat_graph_begin_capture(cache, stream));
  const OnecatStatus st = onecat_moe_exl3_forward3(sess, &d, nullptr, 0, stream);
  CHECK_OK(onecat_graph_end_capture(cache, 1, stream));
  CHECK_OK(st);
  bool ok = true;
  for (const Routing r : {kDistinct, kOneExpert, kRemote, kShared, kDistinct}) {
    ids.put(route(rng, m.E, T, r));
    CHECK_OK(onecat_graph_launch(cache, 1, stream));
    CHECK_OK(onecat_stream_sync(stream));
    const std::vector<float> got = out.get();
    std::vector<float> ref;
    if (!run(m, T, 1, kDecode2, x, ids, nullptr, w, sess, stream, ref)) return false;
    const bool s = same(ref, got);
    ok = ok && s;
    g_failures += !s;
    std::printf("[%s] replayed graph, new ids (%s) == forward2\n", s ? "PASS" : "FAIL", kRoutingName[r]);
  }
  onecat_graph_cache_destroy(cache);
  return ok;
}

// ---- benchmark ----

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
  int rounds = 5;
  std::vector<Arm> arms = {kDecode2, kProd};  // [0] = decode2, the reference
  std::vector<int> rows = {1, 2, 3, 4, 5, 8};
};

bool bench_ep(const BenchOpts& opt, OnecatSession sess) {
  const std::string& rates = opt.rates;
  const int rounds = opt.rounds, na = static_cast<int>(opt.arms.size());
  const int G = 384, owners = 4, draws = 16;
  std::vector<int32_t> r13(G, 3), r2(G, 3);
  if (FILE* f = std::fopen(rates.c_str(), "r")) {
    int e, a, b;
    while (std::fscanf(f, "%d %d %d", &e, &a, &b) == 3) {
      if (e >= 0 && e < G) {
        r13[e] = a;
        r2[e] = b;
      }
    }
    std::fclose(f);
  } else {
    std::printf("[WARN] rates file '%s' not readable: every rate K2 = 3\n", rates.c_str());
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
    layers.push_back(std::make_unique<Layer>(rng, a, b));
    maps.push_back(std::make_unique<Dev<int32_t>>(map));
  }
  std::printf("[BENCH-EP] 4 owners x 96 experts, uniform 6-of-384, ksplit 1, %d draws, %d alternating rounds; us per layer, slowest owner, median [min, max]\n",
              draws, rounds);
  for (const int T : opt.rows) {
    std::vector<std::vector<double>> times(na);
    const Dev<uint16_t> x(hidden(rng, T));
    const Dev<float> w(weights(rng, T));
    Dev<float> out(static_cast<size_t>(T) * kH);
    std::vector<std::unique_ptr<Dev<int32_t>>> ids;
    for (int k = 0; k < draws; ++k) ids.push_back(std::make_unique<Dev<int32_t>>([&] {
      std::vector<int32_t> v;
      for (int t = 0; t < T; ++t) {
        std::vector<int32_t> perm(G);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng);
        v.insert(v.end(), perm.begin(), perm.begin() + kTopK);
      }
      return v;
    }()));
    OnecatMoeExl3Desc d = layers[0]->desc(T, 1, x.p, ids[0]->p, w.p, out.p);
    size_t most = 0;
    for (const Arm arm : opt.arms) {
      size_t bytes = 0;
      CHECK_OK(arm_workspace(arm, &d, &bytes));
      most = std::max(most, bytes);
    }
    Dev<uint8_t> ws(most);
    OnecatStatus bad = ONECAT_OK;
    for (int r = 0; r < rounds; ++r) {
      std::vector<double> sum(na, 0.0);
      for (int k = 0; k < draws; ++k) {
        std::vector<double> worst(na, 0.0);
        for (int o = 0; o < owners; ++o) {
          d = layers[o]->desc(T, 1, x.p, ids[k]->p, w.p, out.p);
          d.workspace = ws.p;
          d.workspace_bytes = ws.n;
          for (int i = 0; i < na; ++i) {  // the order rotates per round
            const int which = (i + r) % na;
            const double us = time_us([&] {
              const OnecatStatus s = arm_forward(opt.arms[which], sess, &d, maps[o]->p, nullptr);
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
      std::printf("[BENCH-EP] T=%d | %-16s %7.1f [%.1f, %.1f] | %+.1f %% vs decode2\n", T, kArmName[opt.arms[i]],
                  med, t.front(), t.back(), 100.0 * (med / ref - 1.0));
    }
  }
  return true;
}

void usage() {
  std::printf(
      "test_exl3_decode3 [options]   one V100; without options: bit-identity and graph-replay checks\n"
      "  --bench-ep          also time an EP4 layer, decode2 against the --variant arms\n"
      "  --bench-only        only the timing\n"
      "  --variant LIST      arms to time, comma separated, or all (default prod):\n"
      "      prod              production gemv3, what ONECAT_EXL3_DECODE3=1 runs\n"
      "      no-staging        A: first decode3 block shape (8 n-tiles, one k-quarter), tile words\n"
      "                        loaded straight into registers\n"
      "      staging-nobranch  B: same block, tile words through shared memory, 4 k-tiles per\n"
      "                        barrier as a compile-time count (no per-k-tile branch)\n"
      "      A - B = the staging; prod - A = the block shape. A and B are not in the library.\n"
      "  --rows LIST         rows (tokens) to time, comma separated (default 1,2,3,4,5,8)\n"
      "  --rounds N          alternating rounds (default 5)\n"
      "  --rates FILE        'expert w13_K2 w2_K2' per line, 384 experts (default l0_rates.txt)\n"
      "  --slices 4          accepted for old command lines: every arm always uses 4 k-slices\n");
}

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  for (size_t at = 0; at <= s.size();) {
    const size_t end = std::min(s.find(',', at), s.size());
    out.push_back(s.substr(at, end - at));
    at = end + 1;
  }
  return out;
}

bool parse_arms(const std::string& list, std::vector<Arm>& arms) {
  arms = {kDecode2};
  for (const std::string& name : split(list)) {
    bool known = false;
    for (int a = kProd; a < kArms; ++a) {
      if (name != "all" && name != kArmName[a]) continue;
      known = true;
      if (std::find(arms.begin(), arms.end(), static_cast<Arm>(a)) == arms.end()) arms.push_back(static_cast<Arm>(a));
    }
    if (!known) return false;
  }
  return true;
}

bool parse_rows(const std::string& list, std::vector<int>& rows) {
  rows.clear();
  for (const std::string& v : split(list)) {
    rows.push_back(std::atoi(v.c_str()));
    if (rows.back() < 1 || rows.back() * kTopK > 256) return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  BenchOpts opt;
  bool bench = false, only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i], val = i + 1 < argc ? argv[i + 1] : "";
    bool ok = true, takes = true;
    if (arg == "--help" || arg == "-h") {
      usage();
      return 0;
    } else if (arg == "--bench-ep" || arg == "--bench-only") {
      bench = true;
      only = only || arg == "--bench-only";
      takes = false;
    } else if (arg == "--variant") {
      ok = parse_arms(val, opt.arms);
    } else if (arg == "--rows") {
      ok = parse_rows(val, opt.rows);
    } else if (arg == "--rates") {
      opt.rates = val;
    } else if (arg == "--rounds") {
      opt.rounds = std::max(1, std::atoi(val.c_str()));
    } else if (arg == "--slices") {
      ok = val == "4";
    } else {
      ok = false;
    }
    if (!ok || (takes && i + 1 >= argc)) {
      std::fprintf(stderr, "bad argument %s %s (see --help)\n", arg.c_str(), takes ? val.c_str() : "");
      return 2;
    }
    i += takes;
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
    const Layer m(rng, {2, 3, 4, 5, 3, 2, 5, 4}, {5, 3, 4, 2, 3, 5, 2, 3});
    ok = test_identity(m, sess, stream) && ok;
    ok = test_graph(m, sess, stream) && ok;
  }
  if (bench) ok = bench_ep(opt, sess) && ok;
  onecat_session_destroy(sess);
  if (ok && g_failures == 0) {
    std::printf("\n[PASS] test_exl3_decode3\n");
    return 0;
  }
  std::fprintf(stderr, "\n[FAIL] test_exl3_decode3: %d failure(s)\n", g_failures);
  return 1;
}
