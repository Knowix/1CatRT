// SPDX-License-Identifier: Apache-2.0
// bench_kv_fp4_layouts: offline CPU comparison of 4-bit layouts for the DeepSeek-V4.1 compressed KV.
// The reference is the FP16 row; official FP4 comes from the shared rounding header (the source of
// ONECAT_DSV41_KV_FP4_EMUL). Prints one Markdown table per distribution. Not a pass/fail test.
//   int8      512 INT8 + FP32 per 64 (today)                                            544 B/row
//   fp4       512 E2M1 + E4M3 per 16 (official)                                         288 B/row
//   mixed     0..447 E2M1 + E4M3 per 16, 448..511 (RoPE) INT8 + FP32 per 64             320 B/row
//   tq4-row   H8 rotation, 16-level Lloyd-Max, one norm-corrected FP32 scale per row     260 B/row
//   tq4-g64   the same with one FP32 scale per 64 values                                288 B/row
// Attention: K == V == the stored row, 16 heads x 640 keys, softmax(q.k / sqrt(512)), queries built
// from a few target keys plus noise. Synthetic rows unless --rows-f32 FILE (fp32 [n, 512]) is given.
// Build: g++ -std=c++20 -O2 -I csrc/sm70 -I csrc/sm70/tests csrc/sm70/tests/bench_kv_fp4_layouts.cpp
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "host_half.hpp"
#include "kernels/attention/mla_kv_fp4_codec.cuh"

namespace {

using onecat::test::f2h;
using onecat::test::h2f;
using onecat::test::Rng;
constexpr int D = 512, kKeys = 640, kHeads = 16, kIdx = 128, kIdxKeys = 8192, kIdxTop = 512;

float to_half(float x) { return h2f(f2h(x)); }

void fake_int8(const float* x, float* y, int n) {  // mla_paged_latent_write_int8_kernel, group 64
  for (int g = 0; g < n; g += 64) {
    float amax = 0.0f;
    for (int i = 0; i < 64; ++i) amax = std::fmax(amax, std::fabs(x[g + i]));
    const float s = amax > 1e-8f ? amax * (1.0f / 127.0f) : 1.0f, inv = amax > 1e-8f ? 127.0f / amax : 0.0f;
    for (int i = 0; i < 64; ++i)
      y[g + i] = to_half(std::fmax(-127.0f, std::fmin(127.0f, std::nearbyint(x[g + i] * inv))) * s);
  }
}

void fake_fp4(int kind, const float* x, float* y, int n) {
  const int grp = kind == onecat::kvq::kFp4E4m3 ? 16 : 32;
  for (int g = 0; g < n; g += grp) {
    float amax = 0.0f;
    for (int i = 0; i < grp; ++i) amax = std::fmax(amax, std::fabs(x[g + i]));
    const float s = onecat::kvq::block_scale(kind, amax);
    for (int i = 0; i < grp; ++i) y[g + i] = to_half(onecat::kvq::quant_value(kind, x[g + i], s));
  }
}

void h8(float* v) {
  for (int st = 1; st < 8; st <<= 1)
    for (int i = 0; i < 8; ++i)
      if (!(i & st)) { const float a = v[i], b = v[i | st]; v[i] = a + b; v[i | st] = a - b; }
  for (int i = 0; i < 8; ++i) v[i] *= 0.3535533905932737622f;
}

void fake_tq4(const float* x, float* y, int n, int grp) {  // tq4_nc_common.cuh, scale group `grp`
  static const float kC[8] = {0.128428f, 0.388097f, 0.656817f, 0.942388f, 1.256262f, 1.618026f, 2.069017f, 2.732578f};
  for (int g = 0; g < n; g += grp) {
    std::vector<float> r(x + g, x + g + grp), c(grp);
    for (int i = 0; i < grp; i += 8) h8(r.data() + i);
    double nx = 0.0, nc = 0.0;
    for (float v : r) nx += static_cast<double>(v) * v;
    const float rms = static_cast<float>(std::sqrt(nx / grp));
    for (int i = 0; i < grp; ++i) {
      const float z = rms > 0.0f ? r[i] / rms : 0.0f, a = std::fabs(z);
      int m = 0;
      while (m < 7 && a >= 0.5f * (kC[m] + kC[m + 1])) ++m;
      c[i] = z >= 0.0f ? kC[m] : -kC[m];
      nc += static_cast<double>(c[i]) * c[i];
    }
    const float s = nc > 0.0 ? static_cast<float>(std::sqrt(nx / nc)) : 0.0f;
    for (int i = 0; i < grp; i += 8) h8(c.data() + i);
    for (int i = 0; i < grp; ++i) y[g + i] = to_half(c[i] * s);
  }
}

struct Layout { const char* name; int bytes; };
constexpr Layout kLatent[5] = {{"int8 (today)", 544}, {"fp4 official", 288}, {"mixed fp4+int8 RoPE", 320}, {"tq4 1 scale/row", 260}, {"tq4 1 scale/64", 288}};

void quant_latent(int layout, const float* x, float* y) {
  switch (layout) {
    case 0: fake_int8(x, y, D); break;
    case 1: fake_fp4(onecat::kvq::kFp4E4m3, x, y, D); break;
    case 2: fake_fp4(onecat::kvq::kFp4E4m3, x, y, 448); fake_int8(x + 448, y + 448, 64); break;
    case 3: fake_tq4(x, y, D, D); break;
    default: fake_tq4(x, y, D, 64); break;
  }
}

struct Err {
  double se = 0.0, sx = 0.0, se_rope = 0.0, sx_rope = 0.0, cos = 0.0, max = 0.0;
  size_t rows = 0;
  void add(const float* x, const float* y, int n, int rope) {
    double xy = 0.0, xx = 0.0, yy = 0.0;
    for (int i = 0; i < n; ++i) {
      const double e = static_cast<double>(y[i]) - x[i];
      se += e * e; sx += static_cast<double>(x[i]) * x[i];
      if (i >= n - rope) { se_rope += e * e; sx_rope += static_cast<double>(x[i]) * x[i]; }
      max = std::fmax(max, std::fabs(e));
      xy += static_cast<double>(x[i]) * y[i]; xx += static_cast<double>(x[i]) * x[i]; yy += static_cast<double>(y[i]) * y[i];
    }
    cos += (xx > 0.0 && yy > 0.0) ? xy / std::sqrt(xx * yy) : 1.0;
    ++rows;
  }
};

double dot(const float* a, const float* b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += static_cast<double>(a[i]) * b[i];
  return s;
}

/// softmax over `n` logits; returns log-probabilities.
std::vector<double> log_softmax(const std::vector<double>& l) {
  const double m = *std::max_element(l.begin(), l.end());
  double z = 0.0;
  for (double v : l) z += std::exp(v - m);
  std::vector<double> p(l.size());
  for (size_t i = 0; i < l.size(); ++i) p[i] = l[i] - m - std::log(z);
  return p;
}

void rms_norm(float* x, int n) {
  const double r = std::sqrt(dot(x, x, n) / n);
  for (int i = 0; i < n; ++i) x[i] = static_cast<float>(x[i] / (r > 0.0 ? r : 1.0));
}

void rope(float* tail64, int pos) {  // 32 pairs, theta 1e4, like the last 64 dims of the latent
  for (int p = 0; p < 32; ++p) {
    const double a = pos * std::pow(10000.0, -p / 32.0);
    const float c = static_cast<float>(std::cos(a)), s = static_cast<float>(std::sin(a)), u = tail64[2 * p], v = tail64[2 * p + 1];
    tail64[2 * p] = u * c - v * s;
    tail64[2 * p + 1] = u * s + v * c;
  }
}

/// Synthetic latents: a low-rank part (rows of a document share directions) plus noise, RMSNorm, per-dim
/// norm weights exp(N(0, sigma)), optional outlier dims, RoPE on the last 64 with gain `rope_gain`.
struct Dist { const char* name; double sigma; int outliers; double tail; double rope_gain; };
constexpr Dist kDists[] = {
    {"flat Gaussian", 0.0, 0, 0.0, 1.0},
    {"norm-weight spread 0.5", 0.5, 0, 0.0, 1.0},
    {"spread 0.5, 4 outlier dims x12, RoPE tail x2", 0.5, 4, 0.0, 2.0},
    {"heavy tail (Student-t like), spread 0.3", 0.3, 0, 1.0, 1.0},
};

std::vector<float> make_latents(const Dist& d, Rng& r, int rows) {
  constexpr int R = 64;
  std::vector<float> basis(static_cast<size_t>(R) * D), w(D), x(static_cast<size_t>(rows) * D);
  for (auto& b : basis) b = static_cast<float>(r.gauss());
  for (int j = 0; j < D; ++j) w[j] = static_cast<float>(std::exp(d.sigma * r.gauss()) * (j >= 448 ? d.rope_gain : 1.0));
  for (int o = 0; o < d.outliers; ++o) w[r.next() % 448] *= 12.0f;
  for (int i = 0; i < rows; ++i) {
    float* p = x.data() + static_cast<size_t>(i) * D;
    for (int k = 0; k < R; ++k) {
      const float a = static_cast<float>(r.gauss() / std::sqrt(static_cast<double>(R)));
      for (int j = 0; j < D; ++j) p[j] += a * basis[static_cast<size_t>(k) * D + j];
    }
    for (int j = 0; j < D; ++j) {
      double n = r.gauss();
      if (d.tail > 0.0) n /= std::sqrt((std::pow(r.gauss(), 2) + std::pow(r.gauss(), 2) + std::pow(r.gauss(), 2)) / 3.0 + 1e-3);
      p[j] += static_cast<float>(n);
    }
    rms_norm(p, D);
    for (int j = 0; j < D; ++j) p[j] *= w[j];
    rope(p + 448, 1000 + i);
    for (int j = 0; j < D; ++j) p[j] = to_half(p[j]);
  }
  return x;
}

void compare_latents(const char* name, const std::vector<float>& x, Rng& r) {
  const int rows = static_cast<int>(x.size() / D), sets = std::max(1, rows / kKeys), nk = std::min(rows, kKeys);
  std::printf("\n**%s** (%d rows, %d queries)\n\n", name, rows, sets * kHeads);
  std::printf("| Layout | B/row | rel. MSE | rel. MSE, RoPE dims | cosine | max error | logit RMSE | KL | output rel. error |\n");
  std::printf("|---|---|---|---|---|---|---|---|---|\n");
  // Queries once, so every layout sees the same ones: 4 target keys + noise, scaled so the best key's
  // logit lies about 8 above the mean (a peaked but not one-hot attention).
  std::vector<float> q(static_cast<size_t>(sets) * kHeads * D);
  for (int s = 0; s < sets; ++s)
    for (int h = 0; h < kHeads; ++h) {
      float* p = q.data() + (static_cast<size_t>(s) * kHeads + h) * D;
      for (int t = 0; t < 4; ++t) {
        const float* k = x.data() + (static_cast<size_t>(s) * kKeys + r.next() % nk) * D;
        for (int j = 0; j < D; ++j) p[j] += k[j];
      }
      const double rm = std::sqrt(dot(p, p, D) / D);
      for (int j = 0; j < D; ++j) p[j] += static_cast<float>(0.5 * rm * r.gauss());
      double mx = -1e300, mean = 0.0;
      for (int k = 0; k < nk; ++k) {
        const double l = dot(p, x.data() + (static_cast<size_t>(s) * kKeys + k) * D, D);
        mx = std::fmax(mx, l); mean += l / nk;
      }
      const float g = static_cast<float>(8.0 * std::sqrt(512.0) / std::fmax(mx - mean, 1e-6));
      for (int j = 0; j < D; ++j) p[j] = to_half(p[j] * g);
    }
  for (int lay = 0; lay < 5; ++lay) {
    std::vector<float> y(x.size());
    Err e;
    for (int i = 0; i < rows; ++i) {
      quant_latent(lay, x.data() + static_cast<size_t>(i) * D, y.data() + static_cast<size_t>(i) * D);
      e.add(x.data() + static_cast<size_t>(i) * D, y.data() + static_cast<size_t>(i) * D, D, 64);
    }
    double lse = 0.0, kl = 0.0, oe = 0.0, on = 0.0;
    size_t ln = 0;
    for (int s = 0; s < sets; ++s)
      for (int h = 0; h < kHeads; ++h) {
        const float* p = q.data() + (static_cast<size_t>(s) * kHeads + h) * D;
        std::vector<double> l0(nk), l1(nk), o0(D), o1(D);
        for (int k = 0; k < nk; ++k) {
          const size_t off = (static_cast<size_t>(s) * kKeys + k) * D;
          l0[k] = dot(p, x.data() + off, D) / std::sqrt(512.0);
          l1[k] = dot(p, y.data() + off, D) / std::sqrt(512.0);
          lse += (l1[k] - l0[k]) * (l1[k] - l0[k]); ++ln;
        }
        const auto p0 = log_softmax(l0), p1 = log_softmax(l1);
        for (int k = 0; k < nk; ++k) {
          const size_t off = (static_cast<size_t>(s) * kKeys + k) * D;
          const double a = std::exp(p0[k]), b = std::exp(p1[k]);
          kl += a * (p0[k] - p1[k]);
          for (int j = 0; j < D; ++j) { o0[j] += a * x[off + j]; o1[j] += b * y[off + j]; }
        }
        for (int j = 0; j < D; ++j) { oe += (o1[j] - o0[j]) * (o1[j] - o0[j]); on += o0[j] * o0[j]; }
      }
    std::printf("| %s | %d | %.3e | %.3e | %.6f | %.4f | %.4f | %.3e | %.4f |\n", kLatent[lay].name, kLatent[lay].bytes,
                e.se / e.sx, e.se_rope / e.sx_rope, e.cos / e.rows, e.max, std::sqrt(lse / ln), kl / (sets * kHeads), std::sqrt(oe / on));
  }
}

/// Index key: score = sum over 32 heads of relu(q.k) * w, top 512 of 8,192 rows.
void compare_keys(Rng& r) {
  std::printf("\n**Index key** (128 values, %d keys, 32 heads, top %d)\n\n", kIdxKeys, kIdxTop);
  std::printf("| Spread | Layout | B/row | rel. MSE | cosine | score rel. RMSE | top-%d overlap |\n|---|---|---|---|---|---|---|\n", kIdxTop);
  for (double sigma : {0.0, 0.5, 1.0}) {
    std::vector<float> w(kIdx), basis(static_cast<size_t>(32) * kIdx), k(static_cast<size_t>(kIdxKeys) * kIdx);
    for (auto& v : w) v = static_cast<float>(std::exp(sigma * r.gauss()));
    for (auto& v : basis) v = static_cast<float>(r.gauss());
    for (int i = 0; i < kIdxKeys; ++i) {
      float* p = k.data() + static_cast<size_t>(i) * kIdx;
      for (int b = 0; b < 32; ++b) {
        const float a = static_cast<float>(r.gauss() / std::sqrt(32.0));
        for (int j = 0; j < kIdx; ++j) p[j] += a * basis[static_cast<size_t>(b) * kIdx + j];
      }
      for (int j = 0; j < kIdx; ++j) p[j] += static_cast<float>(r.gauss());
      rms_norm(p, kIdx);
      for (int j = 0; j < kIdx; ++j) p[j] *= w[j];
      rope(p + 64, 1000 + i);
      for (int j = 0; j < kIdx; ++j) p[j] = to_half(p[j]);
    }
    constexpr int kQ = 8;
    std::vector<float> q(static_cast<size_t>(kQ) * 32 * kIdx), hw(static_cast<size_t>(kQ) * 32);
    for (int i = 0; i < kQ * 32; ++i) {
      const float* t = k.data() + (r.next() % kIdxKeys) * kIdx;
      for (int j = 0; j < kIdx; ++j) q[static_cast<size_t>(i) * kIdx + j] = to_half(static_cast<float>(t[j] + r.gauss()));
      hw[i] = static_cast<float>(r.uni());
    }
    auto scores = [&](const std::vector<float>& keys, int qi) {
      std::vector<double> s(kIdxKeys);
      for (int i = 0; i < kIdxKeys; ++i)
        for (int h = 0; h < 32; ++h)
          s[i] += std::fmax(0.0, dot(q.data() + (static_cast<size_t>(qi) * 32 + h) * kIdx, keys.data() + static_cast<size_t>(i) * kIdx, kIdx)) * hw[static_cast<size_t>(qi) * 32 + h];
      return s;
    };
    auto top = [](const std::vector<double>& s) {
      std::vector<int> id(s.size());
      for (size_t i = 0; i < id.size(); ++i) id[i] = static_cast<int>(i);
      std::partial_sort(id.begin(), id.begin() + kIdxTop, id.end(), [&](int a, int b) { return s[a] != s[b] ? s[a] > s[b] : a < b; });
      id.resize(kIdxTop);
      std::sort(id.begin(), id.end());
      return id;
    };
    for (int lay = 0; lay < 2; ++lay) {
      std::vector<float> y(k.size());
      Err e;
      for (int i = 0; i < kIdxKeys; ++i) {
        const float* a = k.data() + static_cast<size_t>(i) * kIdx;
        float* b = y.data() + static_cast<size_t>(i) * kIdx;
        if (lay == 0) fake_int8(a, b, kIdx);
        else fake_fp4(onecat::kvq::kFp4E8m0, a, b, kIdx);
        e.add(a, b, kIdx, 64);
      }
      double se = 0.0, sn = 0.0, ov = 0.0;
      for (int qi = 0; qi < kQ; ++qi) {
        const auto s0 = scores(k, qi), s1 = scores(y, qi);
        for (int i = 0; i < kIdxKeys; ++i) { se += (s1[i] - s0[i]) * (s1[i] - s0[i]); sn += s0[i] * s0[i]; }
        const auto a = top(s0), b = top(s1);
        std::vector<int> c;
        std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(c));
        ov += static_cast<double>(c.size()) / kIdxTop / kQ;
      }
      std::printf("| %.1f | %s | %d | %.3e | %.6f | %.4f | %.2f %% |\n", sigma, lay == 0 ? "int8 (today)" : "fp4 official", lay == 0 ? 136 : 68,
                  e.se / e.sx, e.cos / e.rows, std::sqrt(se / sn), 100.0 * ov);
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  Rng r{89};
  for (int i = 1; i + 1 < argc; i += 2) {
    if (std::string(argv[i]) != "--rows-f32") { std::fprintf(stderr, "usage: %s [--rows-f32 FILE]...\n", argv[0]); return 2; }
    FILE* f = std::fopen(argv[i + 1], "rb");
    if (!f) { std::fprintf(stderr, "cannot read %s\n", argv[i + 1]); return 2; }
    std::vector<float> x, buf(D);
    while (std::fread(buf.data(), sizeof(float), D, f) == static_cast<size_t>(D)) {
      rms_norm(buf.data(), D);
      for (float& v : buf) v = to_half(v);
      x.insert(x.end(), buf.begin(), buf.end());
    }
    std::fclose(f);
    if (x.empty()) { std::fprintf(stderr, "%s holds no 512-value row\n", argv[i + 1]); return 2; }
    compare_latents(argv[i + 1], x, r);
  }
  if (argc > 1) return 0;
  for (const Dist& d : kDists) compare_latents(d.name, make_latents(d, r, 4 * kKeys), r);
  compare_keys(r);
  return 0;
}
