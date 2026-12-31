// SPDX-License-Identifier: Apache-2.0
// test_kv_fp4_codec: CPU check of the packed 4-bit KV codec (kernels/attention/mla_kv_fp4_codec.cuh)
// against the emulation of the official rounding (dsv41_kv_quant_emul.cuh). Needs no GPU.
//   1. all 16 codes and every scale byte the encoder can emit: byte -> value -> byte, value table;
//   2. the kernels' two-product FP16 decode equals FP16(code value * scale) for every code and scale;
//   3. edge blocks: zeros, -0, FP16 subnormals, scale floors, ties, overflow, inf, NaN;
//   4. random rows, bit for bit: decode(encode(x)) == FP16(quant_value(x)), latent and index key;
//   5. row layout: byte counts, nibble order, RoPE boundary (448), partly filled KV blocks;
//   6. mixed rows (RoPE values in INT8): FP4 part against the emulation, INT8 part against today's INT8
//      rule written out here, zeros, edge values, partly filled KV blocks.
// Standalone: g++ -std=c++20 -O2 -I csrc/sm70 csrc/sm70/tests/test_kv_fp4_codec.cpp
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

#include "host_half.hpp"
#include "kv_fp4_rows.hpp"

namespace {

using namespace onecat::kvfp4;
using onecat::kvq::kFp4E4m3;
using onecat::kvq::kFp4E8m0;
using onecat::test::f2h;
using onecat::test::h2f;
using onecat::test::Rng;

int g_fail = 0;
#define CHECK(cond, ...)                                        \
  do {                                                          \
    if (!(cond)) {                                              \
      if (++g_fail <= 20) {                                     \
        std::printf("FAIL %s:%d %s | ", __FILE__, __LINE__, #cond); \
        std::printf(__VA_ARGS__);                               \
        std::printf("\n");                                      \
      }                                                         \
    }                                                           \
  } while (0)

constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float code_value(uint32_t c) { return (c & 8u) ? -kGrid[c & 7u] : kGrid[c & 7u]; }

/// The kernels' decode of nibble `i` of `w`: two FP16 products, each rounded to nearest even.
uint16_t decode_like_kernel(int32_t kind, uint32_t w, int i, uint32_t scale_b) {
  const uint32_t pair = spread_pair(w, i >> 1);
  const uint16_t raw = static_cast<uint16_t>((i & 1) ? (pair >> 16) : (pair & 0xFFFFu));
  uint32_t ha = kH16Two14, hb = 0u;
  if (kind == kFp4E4m3) hb = f2h(e4m3_value(scale_b));
  else e8m0_split(scale_b, ha, hb);
  const uint16_t first = f2h(h2f(raw) * h2f(static_cast<uint16_t>(ha)));
  return f2h(h2f(first) * h2f(static_cast<uint16_t>(hb)));
}

void test_codes_and_scales() {
  for (uint32_t c = 0; c < 16; ++c) {
    CHECK(e2m1_code(code_value(c)) == c, "code %u", c);
    CHECK(encode_value(code_value(c), 1.0f) == c, "encode code %u", c);
  }
  // E4M3: every positive finite byte 1..126 (0x7F is NaN, 0 cannot be a scale).
  for (uint32_t b = 1; b <= 126; ++b) {
    const float v = e4m3_value(b);
    const float want = b < 8 ? std::ldexp(static_cast<float>(b), -9)
                             : std::ldexp(1.0f + static_cast<float>(b & 7) / 8.0f, static_cast<int>(b >> 3) - 7);
    CHECK(v == want, "e4m3 byte %u: %g != %g", b, v, want);
    CHECK(e4m3_byte(v) == b, "e4m3 byte %u -> %u", b, e4m3_byte(v));
    CHECK(onecat::kvq::round_e4m3(v) == v, "e4m3 byte %u is not a grid point", b);
  }
  for (int e = -126; e <= 127; ++e) {
    const float s = std::ldexp(1.0f, e);
    CHECK(e8m0_byte(s) == static_cast<uint32_t>(e + 127) && e8m0_value(e8m0_byte(s)) == s, "e8m0 2^%d", e);
  }
  // Two-product decode, all codes and scales the encoder emits. -0 must keep its sign.
  for (uint32_t c = 0; c < 16; ++c) {
    for (int i = 0; i < 8; ++i) {
      const uint32_t w = c << (4 * i);
      for (uint32_t b = 1; b <= 126; ++b)
        CHECK(decode_like_kernel(kFp4E4m3, w, i, b) == f2h(code_value(c) * e4m3_value(b)), "latent code %u pos %d scale %u", c, i, b);
      for (int e = -26; e <= 14; ++e)
        CHECK(decode_like_kernel(kFp4E8m0, w, i, static_cast<uint32_t>(e + 127)) == f2h(code_value(c) * std::ldexp(1.0f, e)),
              "key code %u pos %d scale 2^%d", c, i, e);
    }
    CHECK(decode_like_kernel(kFp4E8m0, c & 8u, 0, 1u) == ((c & 8u) ? 0x8000u : 0u), "zero block code %u", c);
  }
}

int group_of(int32_t kind) { return kind == kFp4E4m3 ? kLatentGroup : kKeyGroup; }
int dim_of(int32_t kind) { return kind == kFp4E4m3 ? kLatentDim : kKeyDim; }

/// Encodes a block and compares each decoded value with the emulation. Returns the scale byte.
uint32_t check_block(int32_t kind, const uint16_t* h, const char* what) {
  const int n = group_of(kind);
  float x[32];
  float amax = 0.0f;
  for (int i = 0; i < n; ++i) {
    x[i] = h2f(h[i]);
    amax = std::fmax(amax, std::fabs(x[i]));
  }
  uint32_t words[4] = {};
  const uint32_t sb = encode_block(kind, x, n, words);
  const float s = onecat::kvq::block_scale(kind, amax);
  CHECK(scale_value(kind, sb) == s, "%s: scale %g != %g", what, scale_value(kind, sb), s);
  for (int i = 0; i < n; ++i) {
    const uint16_t want = f2h(onecat::kvq::quant_value(kind, x[i], s));
    const uint16_t got = decode_like_kernel(kind, words[i >> 3], i & 7, sb);
    CHECK(got == want, "%s kind %d value %d: %04x != %04x (x %g, scale %g)", what, kind, i, got, want, x[i], s);
  }
  return sb;
}

void test_edges() {
  uint16_t h[32];
  auto fill = [&](auto f) { for (int i = 0; i < 32; ++i) h[i] = f(i); };
  for (int32_t kind : {static_cast<int32_t>(kFp4E4m3), static_cast<int32_t>(kFp4E8m0)}) {
    fill([](int) { return uint16_t{0}; });
    check_block(kind, h, "zeros");
    fill([](int) { return uint16_t{0x8000}; });
    check_block(kind, h, "negative zeros");
    fill([](int i) { return static_cast<uint16_t>((i & 1) << 15 | (i == 0 ? 1 : 0)); });
    check_block(kind, h, "smallest subnormal");
    fill([](int i) { return static_cast<uint16_t>((i & 1) << 15 | (1 + 33 * i)); });
    check_block(kind, h, "subnormals");
    fill([](int i) { return static_cast<uint16_t>(0x7BFFu | (i & 1) << 15); });
    check_block(kind, h, "largest finite");
    fill([](int i) { return f2h((i == 0 ? 6.0f : kGrid[i & 7] + (i & 8 ? 0.25f : 0.5f)) * (i & 1 ? -1.0f : 1.0f)); });
    check_block(kind, h, "ties");
  }
  fill([](int i) { return f2h(i == 3 ? 0.01171875f : 0.001f); });  // exactly at the E4M3 floor, 6 * 2^-9
  CHECK(check_block(kFp4E4m3, h, "scale floor") == 1u, "floor scale byte");
  fill([](int i) { return f2h(i == 3 ? 2688.0f : 1.0f); });  // 6 * 448, the largest latent
  CHECK(check_block(kFp4E4m3, h, "scale cap") == 0x7Eu, "cap scale byte");

  // Non-finite inputs: the packed store defines them (finite results).
  for (int32_t kind : {static_cast<int32_t>(kFp4E4m3), static_cast<int32_t>(kFp4E8m0)}) {
    const int n = group_of(kind);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    const float cap = kind == kFp4E4m3 ? 2688.0f : 49152.0f;
    float x[32];
    uint32_t w[4];
    for (int i = 0; i < n; ++i) x[i] = i == 0 ? inf : (i == 1 ? -inf : (i == 2 ? nan : 1.0f));
    uint32_t sb = encode_block(kind, x, n, w);
    CHECK(h2f(decode_like_kernel(kind, w[0], 0, sb)) == cap, "kind %d +inf", kind);
    CHECK(h2f(decode_like_kernel(kind, w[0], 1, sb)) == -cap, "kind %d -inf", kind);
    CHECK(h2f(decode_like_kernel(kind, w[0], 2, sb)) == -cap, "kind %d nan", kind);
    for (int i = 0; i < n; ++i) x[i] = i == 2 ? nan : (i == 0 ? 6.0f : 1.0f);
    sb = encode_block(kind, x, n, w);  // a NaN does not change the scale of its block
    CHECK(scale_value(kind, sb) == 1.0f && (w[0] & 0xFu) == 7u && ((w[0] >> 8) & 0xFu) == 15u && ((w[0] >> 4) & 0xFu) == 2u,
          "kind %d nan in a finite block: %08x scale %g", kind, w[0], scale_value(kind, sb));
  }
}

void gen_row(Rng& r, int dim, int grp, uint16_t* row) {
  const int shape = static_cast<int>(r.next() % 8);
  for (int j = 0; j < dim; ++j) {
    static double bs = 1.0;
    if (j % grp == 0) bs = std::ldexp(1.0 + r.uni(), static_cast<int>(r.next() % 13) - 6);
    switch (shape) {
      case 0: case 1: row[j] = f2h(static_cast<float>(r.gauss() * bs)); break;
      case 2: row[j] = f2h(static_cast<float>(r.gauss() / (std::fabs(r.gauss()) + 0.05) * bs)); break;
      case 3: do { row[j] = static_cast<uint16_t>(r.next()); } while (((row[j] >> 10) & 0x1F) == 31); break;
      case 4: row[j] = static_cast<uint16_t>((r.next() & 0x8000u) | (r.next() % 0x400)); break;
      case 5: row[j] = f2h(static_cast<float>((r.next() & 1 ? -1 : 1) * 65000.0 * r.uni())); break;
      case 6: row[j] = f2h(static_cast<float>(r.gauss() * (j >= dim - 64 ? 3.0 : 1.0))); break;
      default: row[j] = (r.next() % grp == 0) ? f2h(static_cast<float>(r.gauss() * bs)) : uint16_t{0}; break;
    }
  }
}

void test_random_rows(int rows) {
  for (int32_t kind : {static_cast<int32_t>(kFp4E4m3), static_cast<int32_t>(kFp4E8m0)}) {
    Rng r{0x89ull + static_cast<uint64_t>(kind)};
    const int dim = dim_of(kind), grp = group_of(kind);
    std::vector<uint16_t> row(dim);
    for (int i = 0; i < rows; ++i) {
      gen_row(r, dim, grp, row.data());
      for (int b = 0; b < dim / grp; ++b) check_block(kind, row.data() + b * grp, "random");
    }
    std::printf("random rows: kind %d, %d rows x %d values\n", kind, rows, dim);
  }
}

void test_row_layout() {
  CHECK(kLatentCodeBytes + kLatentScaleBytes == 288, "latent row bytes");
  CHECK(kKeyCodeBytes + kKeyScaleBytes == 68, "key row bytes");
  CHECK(448 % kLatentGroup == 0, "the RoPE tail starts on a scale group");
  // Nibble order: low nibble = even element.
  float x[16] = {};
  x[0] = 6.0f; x[1] = -0.5f; x[9] = 3.0f;
  uint32_t w[2];
  CHECK(encode_block(kFp4E4m3, x, 16, w) == (7u << 3), "scale 1.0 is byte 0x38");
  CHECK(w[0] == 0x97u && w[1] == 0x50u, "nibble order: %08x %08x", w[0], w[1]);
  // A change in the RoPE tail (448..511) leaves every other group's bytes alone, and the reverse.
  Rng r{7};
  std::vector<float> a(kLatentDim);
  for (auto& v : a) v = h2f(f2h(static_cast<float>(r.gauss())));
  auto pack = [](const std::vector<float>& v, std::vector<uint32_t>& code, std::vector<uint8_t>& sc) {
    code.assign(kLatentCodeBytes / 4, 0u);
    sc.assign(kLatentScaleBytes, 0u);
    for (int b = 0; b < kLatentScaleBytes; ++b)
      sc[b] = static_cast<uint8_t>(encode_block(kFp4E4m3, v.data() + b * 16, 16, code.data() + b * 2));
  };
  std::vector<uint32_t> c0, c1;
  std::vector<uint8_t> s0, s1;
  pack(a, c0, s0);
  for (int j = 448; j < 512; ++j) a[j] *= 5.0f;
  pack(a, c1, s1);
  bool head_same = true, tail_diff = false;
  for (int b = 0; b < 32; ++b) {
    const bool same = s0[b] == s1[b];
    if (b < 28) head_same = head_same && same && c0[b * 2] == c1[b * 2] && c0[b * 2 + 1] == c1[b * 2 + 1];
    else tail_diff = tail_diff || !same;
  }
  CHECK(head_same && tail_diff, "RoPE boundary: head same %d, tail changed %d", head_same, tail_diff);
}

/// A partly filled KV block: writing some rows (as decode does, one token at a time) leaves the bytes of
/// every other row alone, and the last group of a row ends exactly where the next row starts.
void test_partial_kv_block() {
  Rng r{11};
  for (int32_t kind : {static_cast<int32_t>(kFp4E4m3), static_cast<int32_t>(kFp4E8m0)}) {
    const int dim = dim_of(kind), grp = group_of(kind), rows = 16, groups = dim / grp;
    std::vector<uint8_t> code(static_cast<size_t>(rows) * dim / 2, 0xA5u), scale(static_cast<size_t>(rows) * groups, 0xA5u);
    std::vector<uint16_t> src(static_cast<size_t>(rows) * dim);
    const bool written[16] = {true, true, true, false, false, true};
    for (int row = 0; row < rows; ++row) {
      gen_row(r, dim, grp, src.data() + row * dim);
      if (!written[row]) continue;
      for (int g = 0; g < groups; ++g) {
        float x[32];
        uint32_t w[4];
        for (int i = 0; i < grp; ++i) x[i] = h2f(src[static_cast<size_t>(row) * dim + g * grp + i]);
        scale[scale_offset(dim, grp, row, g)] = static_cast<uint8_t>(encode_block(kind, x, grp, w));
        std::memcpy(code.data() + code_offset(dim, grp, row, g), w, static_cast<size_t>(grp) / 2);
      }
    }
    CHECK(code_offset(dim, grp, 2, groups) == code_offset(dim, grp, 3, 0), "code rows are contiguous");
    CHECK(scale_offset(dim, grp, 2, groups) == scale_offset(dim, grp, 3, 0), "scale rows are contiguous");
    for (int row = 0; row < rows; ++row) {
      bool untouched = true;
      for (int b = 0; b < dim / 2; ++b) untouched = untouched && code[static_cast<size_t>(row) * dim / 2 + b] == 0xA5u;
      for (int g = 0; g < groups; ++g) untouched = untouched && scale[static_cast<size_t>(row) * groups + g] == 0xA5u;
      CHECK(untouched == !written[row], "kind %d row %d", kind, row);
      for (int g = 0; written[row] && g < groups; ++g) {
        const uint16_t* h = src.data() + static_cast<size_t>(row) * dim + g * grp;
        float amax = 0.0f;
        for (int i = 0; i < grp; ++i) amax = std::fmax(amax, std::fabs(h2f(h[i])));
        const float s = onecat::kvq::block_scale(kind, amax);
        uint32_t w[4];
        std::memcpy(w, code.data() + code_offset(dim, grp, row, g), static_cast<size_t>(grp) / 2);
        for (int i = 0; i < grp; ++i)
          CHECK(decode_like_kernel(kind, w[i >> 3], i & 7, scale[scale_offset(dim, grp, row, g)]) ==
                    f2h(onecat::kvq::quant_value(kind, h2f(h[i]), s)),
                "kind %d row %d group %d value %d", kind, row, g, i);
      }
    }
  }
}

// ---- mixed latent rows ----

/// Checks one encoded mixed row against the emulation (values 0..447) and the INT8 rule (448..511).
void check_mixed_row(const uint16_t* h, const uint8_t* code, const uint8_t* scale, const char* what) {
  for (int g = 0; g < kMixedFp4ScaleBytes; ++g) {
    float amax = 0.0f;
    for (int i = 0; i < kLatentGroup; ++i) amax = std::fmax(amax, std::fabs(h2f(h[g * kLatentGroup + i])));
    const float s = onecat::kvq::block_scale(kFp4E4m3, amax);
    CHECK(e4m3_value(scale[g]) == s, "%s: group %d scale", what, g);
    uint32_t w[2];
    std::memcpy(w, code + g * (kLatentGroup / 2), 8);
    for (int i = 0; i < kLatentGroup; ++i)
      CHECK(decode_like_kernel(kFp4E4m3, w[i >> 3], i & 7, scale[g]) ==
                f2h(onecat::kvq::quant_value(kFp4E4m3, h2f(h[g * kLatentGroup + i]), s)),
            "%s: group %d value %d", what, g, i);
  }
  float amax = 0.0f, s;
  for (int i = kRopeFirst; i < kLatentDim; ++i) amax = std::fmax(amax, std::fabs(h2f(h[i])));
  std::memcpy(&s, scale + kMixedFp4ScaleBytes, 4);
  CHECK(s == (amax > 1e-8f ? amax * (1.0f / 127.0f) : 1.0f), "%s: INT8 scale %g for amax %g", what, s, amax);
  for (int i = 0; i < kRopeDim; ++i) {
    const float x = h2f(h[kRopeFirst + i]), p = amax > 1e-8f ? x * (127.0f / amax) : 0.0f;
    const int want = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(p))));
    const int got = static_cast<int8_t>(code[kMixedFp4CodeBytes + i]);
    CHECK(got == want, "%s: RoPE value %d: %d != %d", what, i, got, want);
    CHECK(std::fabs(static_cast<float>(got) * s - x) <= 0.5001f * s, "%s: RoPE value %d error", what, i);
  }
}

void test_mixed_rows(int rows) {
  CHECK(kMixedCodeBytes == 288 && kMixedScaleBytes == 32, "mixed row is %d + %d bytes", kMixedCodeBytes, kMixedScaleBytes);
  std::vector<uint16_t> h(kLatentDim);
  std::vector<float> x(kLatentDim);
  uint8_t code[kMixedCodeBytes], scale[kMixedScaleBytes];
  const auto run = [&](const char* what) {
    for (int i = 0; i < kLatentDim; ++i) x[i] = h2f(h[i]);
    onecat::test::encode_mixed_row(x.data(), code, scale);
    check_mixed_row(h.data(), code, scale, what);
  };
  for (auto& v : h) v = 0;
  run("mixed zeros");
  for (int i = 0; i < kRopeDim; ++i) CHECK(code[kMixedFp4CodeBytes + i] == 0, "zero RoPE code %d", i);
  for (auto& v : h) v = 0x8000;
  run("mixed negative zeros");
  for (int i = 0; i < kLatentDim; ++i) h[i] = static_cast<uint16_t>((i & 1) << 15 | (1 + i));
  run("mixed subnormals");
  for (int i = 0; i < kLatentDim; ++i) h[i] = static_cast<uint16_t>(0x7BFFu | (i & 1) << 15);
  run("mixed largest finite");
  for (int i = 0; i < kLatentDim; ++i) h[i] = i < kRopeFirst ? uint16_t{0} : f2h(static_cast<float>(i - 480));
  run("mixed zero FP4 part");
  for (int i = 0; i < kLatentDim; ++i) h[i] = i < kRopeFirst ? f2h(static_cast<float>(i % 16)) : uint16_t{0};
  run("mixed zero RoPE part");
  Rng r{0x89AB};
  for (int i = 0; i < rows; ++i) {
    gen_row(r, kLatentDim, kLatentGroup, h.data());
    run("mixed random");
  }
  std::printf("mixed rows: %d rows x %d values\n", rows, kLatentDim);

  // A partly filled KV block: rows are contiguous, and a write leaves every other row's bytes alone.
  constexpr int kRows = 16;
  std::vector<uint8_t> cb(kRows * kMixedCodeBytes, 0xA5u), sb(kRows * kMixedScaleBytes, 0xA5u);
  std::vector<uint16_t> src(kRows * kLatentDim);
  for (int row = 0; row < kRows; ++row) {
    gen_row(r, kLatentDim, kLatentGroup, src.data() + row * kLatentDim);
    if (row % 3 == 1) continue;
    for (int i = 0; i < kLatentDim; ++i) x[i] = h2f(src[row * kLatentDim + i]);
    onecat::test::encode_mixed_row(x.data(), cb.data() + row * kMixedCodeBytes, sb.data() + row * kMixedScaleBytes);
  }
  for (int row = 0; row < kRows; ++row) {
    const uint8_t *c = cb.data() + row * kMixedCodeBytes, *s = sb.data() + row * kMixedScaleBytes;
    if (row % 3 != 1) {
      check_mixed_row(src.data() + row * kLatentDim, c, s, "mixed partial block");
      continue;
    }
    bool untouched = true;
    for (int i = 0; i < kMixedCodeBytes; ++i) untouched = untouched && c[i] == 0xA5u;
    for (int i = 0; i < kMixedScaleBytes; ++i) untouched = untouched && s[i] == 0xA5u;
    CHECK(untouched, "mixed partial block: row %d was not written", row);
  }
}

}  // namespace

int main() {
  test_codes_and_scales();
  test_edges();
  test_random_rows(20000);
  test_row_layout();
  test_partial_kv_block();
  test_mixed_rows(20000);
  if (g_fail) {
    std::printf("FAIL test_kv_fp4_codec: %d checks failed\n", g_fail);
    return 1;
  }
  std::printf("PASS test_kv_fp4_codec\n");
  return 0;
}
