// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — A chunk of rows run in slices (onecat_gemm_select_rows) gives every row the bits of one call over the
// whole chunk. The dense projections of a DeepSeek-V4.1 TP4 rank, FP8 QPN8 and FP16, slices of 240 rows + the rest.
// Needs one GPU, skipped without.
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                                             \
  do {                                                                                             \
    const OnecatStatus st_ = (expr);                                                               \
    if (st_ != ONECAT_OK) {                                                                        \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (%s)\n", __FILE__, __LINE__, #expr,       \
                   static_cast<int>(st_), onecat_last_error());                                    \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

constexpr int kFirst = 240;
constexpr size_t kWorkspace = 160u << 20;

struct Case {
  const char* name;
  int k, n0, n1;   // n1 > 0: two weights and two outputs in one launch
  int block;       // FP8 scale block; 0 = FP16 weight
  bool out_fp32;
};

struct Bench {
  OnecatSession sess = nullptr;
  OnecatStream stream = nullptr;
  uint8_t *in = nullptr, *codes = nullptr, *scales = nullptr, *out = nullptr, *ws = nullptr;
};

bool upload(Bench& b, void* to, const std::vector<uint8_t>& from) {
  CHECK_OK(onecat_memcpy_h2d_async(to, from.data(), from.size(), b.stream));
  CHECK_OK(onecat_stream_sync(b.stream));
  return true;
}

std::vector<uint8_t> random_fp16(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n * 2);
  for (size_t i = 0; i < n; ++i) {
    const uint32_t a = rng();
    const uint16_t h = static_cast<uint16_t>((a & 0x83FFu) | ((10u + (a >> 16) % 7u) << 10));
    std::memcpy(&v[i * 2], &h, 2);
  }
  return v;
}

// Rows [first, first + rows) of a chunk whose outputs hold `total` rows each.
bool run(Bench& b, const Case& c, int first, int rows, int total) {
  const size_t elem = c.out_fp32 ? 4 : 2;
  const uint8_t* in = b.in + static_cast<size_t>(first) * c.k * 2;
  uint8_t* out0 = b.out + static_cast<size_t>(first) * c.n0 * elem;
  uint8_t* out1 = b.out + (static_cast<size_t>(total) * c.n0 + static_cast<size_t>(first) * c.n1) * elem;
  if (c.block == 0) {
    OnecatGemmFp16Desc d{};
    d.a = in;
    d.b = b.codes;
    d.c = out0;
    d.m = rows;
    d.n = c.n0;
    d.k = c.k;
    d.alpha = 1.0f;
    d.out_fp32 = c.out_fp32;
    d.accumulate_fp32 = true;
    CHECK_OK(onecat_gemm_fp16(b.sess, &d, b.stream));
    return true;
  }
  if (c.n1 == 0) {
    OnecatGemmFp8Desc d{};
    d.input = in;
    d.weight_codes = b.codes;
    d.weight_scales = b.scales;
    d.output = out0;
    d.workspace = b.ws;
    d.workspace_bytes = kWorkspace;
    d.m = rows;
    d.n = c.n0;
    d.k = c.k;
    d.block_n = d.block_k = c.block;
    d.layout = ONECAT_LAYOUT_FP8_QPN8;
    CHECK_OK(onecat_gemm_fp8(b.sess, &d, b.stream));
    return true;
  }
  const size_t scales0 = static_cast<size_t>(c.n0 / c.block) * (c.k / c.block) * 4;
  const void* codes[2] = {b.codes, b.codes + static_cast<size_t>(c.n0) * c.k};
  const void* scales[2] = {b.scales, b.scales + scales0};
  void* outs[2] = {out0, out1};
  const int32_t n[2] = {c.n0, c.n1};
  OnecatDenseLinearExDesc d{};
  d.a_fp16 = in;
  d.w_codes = codes;
  d.w_scales = scales;
  d.outputs = outs;
  d.w_n_list = d.out_n_list = n;
  d.workspace = b.ws;
  d.workspace_bytes = kWorkspace;
  d.num_weights = d.num_outs = 2;
  d.m = rows;
  d.k = c.k;
  d.block_n = d.block_k = c.block;
  d.weight_dtype = ONECAT_DTYPE_FP8_E4M3;
  d.layout = ONECAT_LAYOUT_FP8_QPN8;
  CHECK_OK(onecat_dense_linear_ex(b.sess, &d, b.stream));
  return true;
}

bool check(Bench& b, const Case& c, int rows) {
  const size_t n = static_cast<size_t>(c.n0 + c.n1), bytes = n * rows * (c.out_fp32 ? 4 : 2);
  std::vector<uint8_t> out[3];  // whole, slices that choose as the whole, slices that choose by themselves
  for (int way = 0; way < 3; ++way) {
    CHECK_OK(onecat_memset_async(b.out, 0xEE, bytes, b.stream));
    int32_t before = -1;
    CHECK_OK(onecat_gemm_select_rows(way == 1 ? rows : 0, &before));
    const bool ok = way == 0 ? run(b, c, 0, rows, rows)
                             : run(b, c, 0, kFirst, rows) && run(b, c, kFirst, rows - kFirst, rows);
    CHECK_OK(onecat_gemm_select_rows(0, nullptr));
    if (!ok) return false;
    out[way].resize(bytes);
    CHECK_OK(onecat_memcpy_d2h_async(out[way].data(), b.out, bytes, b.stream));
    CHECK_OK(onecat_stream_sync(b.stream));
  }
  size_t bad = 0, alone = 0;
  for (size_t i = 0; i < bytes; ++i) {
    bad += out[0][i] != out[1][i];
    alone += out[0][i] != out[2][i];
  }
  std::printf("[slices] %-22s K %5d N %5d+%4d block %3d rows %d: %zu of %zu bytes differ (without the chunk's row count: %zu)\n",
              c.name, c.k, c.n0, c.n1, c.block, rows, bad, bytes, alone);
  return bad == 0;
}

bool test_slices() {
  Bench b;
  CHECK_OK(onecat_session_create(0, &b.sess));
  b.stream = onecat_session_compute_stream(b.sess);
  auto alloc = [&](uint8_t** p, size_t bytes) {
    void* v = nullptr;
    const OnecatStatus st = onecat_vram_alloc(b.sess, bytes, &v);
    *p = static_cast<uint8_t*>(v);
    return st;
  };
  const size_t weight = 9216u * 5120u * 2u;
  CHECK_OK(alloc(&b.in, 512u * 5120u * 2u));
  CHECK_OK(alloc(&b.codes, weight));
  CHECK_OK(alloc(&b.scales, 9216u / 32u * (5120u / 32u) * 4u));
  CHECK_OK(alloc(&b.out, 512u * 9216u * 4u));
  CHECK_OK(alloc(&b.ws, kWorkspace));
  const Case cases[] = {
      {"wq_a + wkv", 5120, 1280, 512, 128, false},  {"wq_b + index wq_b", 1280, 8192, 1024, 128, false},
      {"wo_a group", 4096, 1024, 0, 128, false},    {"wo_b", 2048, 5120, 0, 128, false},
      {"shared gate + up", 5120, 1536, 0, 128, false}, {"shared down", 768, 5120, 0, 128, false},
      {"wq_a + wkv", 5120, 1280, 512, 32, false},   {"wo_b", 2048, 5120, 0, 32, false},
      {"router", 5120, 384, 0, 0, true},            {"compressor", 5120, 512, 0, 0, true},
      {"compressor", 5120, 512, 0, 0, false},       {"index weights", 5120, 8, 0, 0, true},
      {"index wk", 512, 128, 0, 0, false},
  };
  bool ok = upload(b, b.in, random_fp16(512u * 5120u, 3u));
  for (const Case& c : cases) {
    const size_t elems = static_cast<size_t>(c.n0 + c.n1) * c.k;
    if (c.block == 0) {
      ok = ok && upload(b, b.codes, random_fp16(elems, 5u));
    } else {
      std::mt19937 rng(7u);
      std::vector<uint8_t> codes(elems), scales(static_cast<size_t>((c.n0 + c.n1) / c.block) * (c.k / c.block) * 4);
      for (uint8_t& x : codes) {
        do {
          x = static_cast<uint8_t>(rng());
        } while ((x & 0x7Fu) == 0x7Fu);  // NaN
      }
      for (size_t i = 0; i < scales.size(); i += 4) {
        const float s = 1e-4f * (1.0f + static_cast<float>(rng() % 1000u) / 500.0f);
        std::memcpy(&scales[i], &s, 4);
      }
      ok = ok && upload(b, b.codes, codes) && upload(b, b.scales, scales);
    }
    for (const int rows : {512, 508, 416, 384}) ok = ok && check(b, c, rows);
    if (!ok) break;
  }
  for (uint8_t* p : {b.in, b.codes, b.scales, b.out, b.ws}) onecat_vram_free(b.sess, p);
  onecat_session_destroy(b.sess);
  return ok;
}

}  // namespace

int main() {
  int32_t previous = -1;
  bool ok = onecat_gemm_select_rows(512, &previous) == ONECAT_OK && previous == 0;
  ok = onecat_gemm_select_rows(0, &previous) == ONECAT_OK && previous == 512 && ok;
  ok = onecat_gemm_select_rows(-1, nullptr) == ONECAT_ERR_INVALID_ARG && ok;
  if (!ok) std::fprintf(stderr, "[FAIL] onecat_gemm_select_rows\n");
  int gpus = 0;
  (void)cudaGetDeviceCount(&gpus);
  if (gpus > 0) {
    ok = test_slices() && ok;
  } else {
    std::printf("[SKIP] GPU part: no GPU\n");
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
