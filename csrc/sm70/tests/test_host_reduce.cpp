// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — CPU-assisted prefill AllReduce vs the GPU kernels, bit for bit,
// and the row-split invariance the overlapped prefill relies on.
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

#define CHECK_OK(expr)                                                      \
  do {                                                                      \
    const OnecatStatus st_ = (expr);                                        \
    if (st_ != ONECAT_OK) {                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s returned %d (%s)\n", __FILE__, \
                   __LINE__, #expr, static_cast<int>(st_),                  \
                   onecat_last_error());                                    \
      return false;                                                         \
    }                                                                       \
  } while (0)

#define CHECK_TRUE(cond, msg)                                                \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "[FAIL] %s:%d: %s (%s)\n", __FILE__, __LINE__,    \
                   (msg), onecat_last_error());                              \
      return false;                                                          \
    }                                                                        \
  } while (0)

constexpr int kMaxW = 4;
using Bits = std::vector<uint16_t>;

// Finite FP16 values, 2^-15 (subnormal) up to 2^`max_exp`.
Bits random_fp16(size_t n, uint32_t seed, int max_exp) {
  std::mt19937 rng(seed);
  Bits v(n);
  for (auto& x : v) {
    const uint32_t r = rng();
    const uint32_t e = (r >> 16) % static_cast<uint32_t>(max_exp + 16);
    x = static_cast<uint16_t>((r & 0x83FFu) | (e << 10));
  }
  return v;
}

struct Group {
  OnecatSession sess[kMaxW] = {};
  OnecatComm gpu[kMaxW] = {};
  OnecatComm cpu[kMaxW] = {};
  int w = 0;
  ~Group() {
    for (int r = 0; r < w; ++r) onecat_comm_destroy(gpu[r]);
    for (int r = 0; r < w; ++r) onecat_comm_destroy(cpu[r]);
    for (int r = 0; r < w; ++r) onecat_session_destroy(sess[r]);
  }
};

enum class How { WHOLE, SPLIT };

struct Case {
  int t, h;
  bool residual;
  How how;
};

struct Bufs {
  Group& g;
  void* p[kMaxW] = {};
  explicit Bufs(Group& grp) : g(grp) {}
  ~Bufs() {
    for (int r = 0; r < g.w; ++r) onecat_vram_free(g.sess[r], p[r]);
  }
};

// Two chained AllReduces: the first starts from a fresh residual, the second
// reuses it. Returns every rank's hidden, plus the residual rows it owns.
bool run_chain(Group& g, OnecatComm* comms, const Case& c, bool chained,
               std::vector<Bits>* out, double* ms) {
  const size_t n = static_cast<size_t>(c.t) * c.h;
  const size_t bytes = n * 2;
  Bufs dev(g);
  std::vector<Bits> hid[2], res(1, random_fp16(n, 7, 6));
  const Bits weight = random_fp16(c.h, 11, 1);
  for (int step = 0; step < 2; ++step) {
    for (int r = 0; r < g.w; ++r) {
      hid[step].push_back(random_fp16(n, 100u + 10u * step + r, 5));
    }
  }
  for (int r = 0; r < g.w; ++r) {
    CHECK_OK(onecat_vram_alloc(g.sess[r], 3 * bytes + c.h * 2, &dev.p[r]));
    auto* p = static_cast<uint8_t*>(dev.p[r]);
    OnecatStream s = onecat_session_compute_stream(g.sess[r]);
    CHECK_OK(onecat_memcpy_h2d_async(p, hid[0][r].data(), bytes, s));
    CHECK_OK(onecat_memcpy_h2d_async(p + bytes, hid[1][r].data(), bytes, s));
    CHECK_OK(onecat_memcpy_h2d_async(p + 2 * bytes, res[0].data(), bytes, s));
    CHECK_OK(onecat_memcpy_h2d_async(p + 3 * bytes, weight.data(), c.h * 2, s));
    CHECK_OK(onecat_stream_sync(s));
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int step = 0; step < 2; ++step) {
    for (int r = 0; r < g.w; ++r) {
      auto* p = static_cast<uint8_t*>(dev.p[r]);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      OnecatCommRmsNormDesc d{};
      d.hidden_inout = p + step * bytes;
      d.residual_inout = c.residual ? p + 2 * bytes : nullptr;
      d.norm_weight = p + 3 * bytes;
      d.num_tokens = c.t;
      d.hidden_size = c.h;
      d.eps = 1e-6f;
      const bool again = chained && step == 1;
      if (c.how == How::WHOLE && comms == g.gpu && c.t % g.w != 0) {
        CHECK_OK(onecat_comm_all_reduce_rms_norm_fp16(comms[r], &d, s));
        continue;
      }
      if (c.how == How::WHOLE) {
        CHECK_OK(onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comms[r], &d, s));
        continue;
      }
      CHECK_TRUE(onecat_comm_prefill_ar_can_split(comms[r], &d, s),
                 "expected a splittable AllReduce");
      const int mid = c.t / 2 + 8;
      CHECK_OK(onecat_comm_prefill_ar_begin_fp16(comms[r], &d, 0, mid, again, s));
      CHECK_OK(onecat_comm_prefill_ar_begin_fp16(comms[r], &d, mid, c.t - mid,
                                                 again, s));
      CHECK_OK(onecat_comm_prefill_ar_finish_fp16(comms[r], &d, 0, mid, s));
      CHECK_OK(
          onecat_comm_prefill_ar_finish_fp16(comms[r], &d, mid, c.t - mid, s));
    }
  }
  for (int r = 0; r < g.w; ++r) {
    CHECK_OK(onecat_stream_sync(onecat_session_compute_stream(g.sess[r])));
  }
  *ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0)
            .count() /
        2;
  out->clear();
  for (int r = 0; r < g.w; ++r) {
    auto* p = static_cast<uint8_t*>(dev.p[r]);
    OnecatStream s = onecat_session_compute_stream(g.sess[r]);
    const size_t own_rows = c.t / g.w;
    Bits h(2 * n), own(own_rows * c.h);
    CHECK_OK(onecat_memcpy_d2h_async(h.data(), p, 2 * bytes, s));
    CHECK_OK(onecat_memcpy_d2h_async(
        own.data(), p + 2 * bytes + r * own.size() * 2, own.size() * 2, s));
    CHECK_OK(onecat_stream_sync(s));
    out->push_back(std::move(h));
    if (c.residual) out->push_back(std::move(own));
  }
  return true;
}

bool make_group(int w, Group* g) {
  g->w = w;
  for (int r = 0; r < w; ++r) CHECK_OK(onecat_session_create(r, &g->sess[r]));
  setenv("ONECAT_HOST_REDUCE", "0", 1);
  CHECK_OK(onecat_comm_create_local_p2p(g->sess, w, g->gpu));
  setenv("ONECAT_HOST_REDUCE", "1", 1);
  CHECK_OK(onecat_comm_create_local_p2p(g->sess, w, g->cpu));
  return true;
}

bool test_bits(int w) {
  Group g;
  if (!make_group(w, &g)) return false;
  const Case cases[] = {
      {512, 3584, true, How::WHOLE},  {512, 3584, true, How::SPLIT},
      {4096, 3584, true, How::WHOLE}, {4096, 3584, true, How::SPLIT},
      {512, 4096, true, How::SPLIT},  {640, 5120, true, How::SPLIT},
      {515, 3584, true, How::WHOLE},  {1021, 3584, true, How::SPLIT},
      {128, 1024, true, How::WHOLE},  {516, 2048, false, How::WHOLE},
      {512, 6144, false, How::SPLIT},
  };
  for (const Case& c : cases) {
    std::vector<Bits> want, got;
    double gpu_ms = 0, cpu_ms = 0;
    Case ref = c;
    ref.how = How::WHOLE;
    if (!run_chain(g, g.gpu, ref, false, &want, &gpu_ms)) return false;
    for (const bool chained : {false, true}) {
      if (!run_chain(g, g.cpu, c, chained, &got, &cpu_ms)) return false;
      size_t bad = 0;
      for (size_t i = 0; i < want.size(); ++i) {
        for (size_t j = 0; j < want[i].size(); ++j) {
          bad += want[i][j] != got[i][j];
        }
      }
      std::printf("  W=%d T=%d H=%d res=%d split=%d chained=%d: gpu %.2f ms, "
                  "cpu %.2f ms, %zu values differ\n",
                  w, c.t, c.h, c.residual, c.how == How::SPLIT, chained, gpu_ms,
                  cpu_ms, bad);
      CHECK_TRUE(bad == 0, "CPU-assisted AllReduce differs from GPU kernels");
    }
  }
  return true;
}

// Rows [0, M) of a prefill projection in one GEMM vs in parts of `rows`, with
// the shapes of a Q4_K Qwen2.5-7B at TP4 and the part sizes prefill cuts.
// `all_rows`: shapes that cuBLAS rounds by row count. Prefill runs those on every
// row of the step for each part; rows outside the part may hold anything.
bool test_gemm_row_split() {
  // `k_offset`: o_proj and down_proj slices of odd ranks start halfway through
  // a Q4_K block; those of even ranks end there.
  struct Shape { int n, k, k_offset; bool silu, gguf, all_rows = false; };
  const Shape shapes[] = {
      {9472, 3584, 0, true, true},    {3584, 4736, 0, false, true, true},
      {3584, 4736, 128, false, true, true}, {3584, 4736, 0, false, false},
      {896, 3584, 0, false, true},    {256, 3584, 0, false, true},
      {3584, 896, 0, false, true},    {3584, 896, 128, false, true}};
  struct Cut { int m, rows; };
  const Cut cuts[] = {{512, 256}, {640, 320}, {768, 256}, {4096, 1024}};
  OnecatSession sess = nullptr;
  CHECK_OK(onecat_session_create(0, &sess));
  OnecatStream s = onecat_session_compute_stream(sess);
  bool same = true;
  for (const Shape& x : shapes) {
    std::vector<uint8_t> w;
    if (x.gguf) {
      const size_t blocks = static_cast<size_t>(x.n) * ((x.k_offset + x.k + 255) / 256);
      w.resize(blocks * 144);
      std::mt19937 rng(3);
      for (size_t b = 0; b < blocks; ++b) {
        for (int i = 4; i < 144; ++i) {
          w[b * 144 + i] = static_cast<uint8_t>(rng());
        }
        const uint16_t d[2] = {  // the block starts with its two FP16 scales
            static_cast<uint16_t>(0x0800u + (rng() & 0x3FFu)),
            static_cast<uint16_t>(0x0C00u + (rng() & 0x3FFu))};
        std::memcpy(&w[b * 144], d, 4);
      }
    } else {
      const Bits v = random_fp16(static_cast<size_t>(x.n) * x.k, 3, -4);
      w.resize(v.size() * 2);
      std::memcpy(w.data(), v.data(), w.size());
    }
    constexpr int kMaxRows = 4096;
    const Bits in = random_fp16(static_cast<size_t>(kMaxRows) * x.k, 5, 1);
    const int nout = x.silu ? x.n / 2 : x.n;
    const size_t max_out = static_cast<size_t>(kMaxRows) * nout;
    const size_t ws = size_t{256} << 20;
    void *dw = nullptr, *di = nullptr, *dout = nullptr, *dws = nullptr;
    CHECK_OK(onecat_vram_alloc(sess, w.size(), &dw));
    CHECK_OK(onecat_vram_alloc(sess, in.size() * 2, &di));
    CHECK_OK(onecat_vram_alloc(sess, max_out * 2, &dout));
    CHECK_OK(onecat_vram_alloc(sess, ws, &dws));
    CHECK_OK(onecat_memcpy_h2d_async(dw, w.data(), w.size(), s));
    CHECK_OK(onecat_memcpy_h2d_async(di, in.data(), in.size() * 2, s));
    auto gemm = [&](int m0, int m) {
      void* input =
          static_cast<uint8_t*>(di) + static_cast<size_t>(m0) * x.k * 2;
      void* output =
          static_cast<uint8_t*>(dout) + static_cast<size_t>(m0) * nout * 2;
      if (!x.gguf) {
        const OnecatGemmFp16Desc d{input, dw,   nullptr, output, m,    x.n,
                                   x.k,   1.0f, 0.0f,    false,  true};
        return onecat_gemm_fp16(sess, &d, s);
      }
      OnecatGemmGgufDesc d{};
      d.input = input;
      d.output = output;
      d.weight = dw;
      d.workspace = dws;
      d.workspace_bytes = ws;
      d.m = m;
      d.n = x.n;
      d.k = x.k;
      d.ggml_type = ONECAT_GGML_Q4_K;
      d.fuse_silu_mul = x.silu;
      d.k_offset = x.k_offset;
      return onecat_gemm_gguf(sess, &d, s);
    };
    for (const Cut& c : cuts) {
      const size_t out_n = static_cast<size_t>(c.m) * nout;
      Bits whole(out_n), split(out_n);
      CHECK_OK(gemm(0, c.m));
      CHECK_OK(onecat_memcpy_d2h_async(whole.data(), dout, out_n * 2, s));
      CHECK_OK(onecat_stream_sync(s));
      const size_t part_in = static_cast<size_t>(c.rows) * x.k;
      const size_t part_out = static_cast<size_t>(c.rows) * nout;
      for (int m0 = 0; m0 < c.m; m0 += c.rows) {
        const size_t first = static_cast<size_t>(m0) * nout;
        if (x.all_rows) {
          Bits only(static_cast<size_t>(c.m) * x.k, 0x7E00u);  // NaN elsewhere
          const size_t at = static_cast<size_t>(m0) * x.k;
          std::copy_n(&in[at], part_in, &only[at]);
          CHECK_OK(onecat_memcpy_h2d_async(di, only.data(), only.size() * 2, s));
          CHECK_OK(onecat_stream_sync(s));
        }
        CHECK_OK(x.all_rows ? gemm(0, c.m) : gemm(m0, c.rows));
        CHECK_OK(onecat_memcpy_d2h_async(&split[first],
                                         static_cast<uint16_t*>(dout) + first,
                                         part_out * 2, s));
        CHECK_OK(onecat_stream_sync(s));
      }
      CHECK_OK(onecat_memcpy_h2d_async(di, in.data(), in.size() * 2, s));
      size_t bad = 0;
      for (size_t i = 0; i < out_n; ++i) {
        bad += whole[i] != split[i] || (whole[i] & 0x7C00u) == 0x7C00u;
      }
      std::printf("  %s N=%d K=%d+%d, %d rows in parts of %d: %zu of %zu differ\n",
                  x.gguf ? "Q4_K" : "FP16", x.n, x.k_offset, x.k, c.m, c.rows,
                  bad, out_n);
      same &= bad == 0;
    }
    for (void* p : {dw, di, dout, dws}) onecat_vram_free(sess, p);
  }
  onecat_session_destroy(sess);
  CHECK_TRUE(same, "GEMM output depends on how its rows are batched");
  return true;
}

}  // namespace

int main() {
  // Exercises the host-memory path on every box, also those with NVLink.
  setenv("ONECAT_DISABLE_NVLINK", "1", 1);
  int32_t n = 0;
  if (onecat_device_count(&n) != ONECAT_OK || n == 0) {
    std::printf("[SKIP] no CUDA GPU\n");
    return 0;
  }
  bool ok = test_gemm_row_split();
  for (int w : {2, 4}) {
    if (w <= n) ok &= test_bits(w);
  }
  std::printf(ok ? "=== HOST REDUCE TESTS PASSED ===\n" : "=== FAILED ===\n");
  return ok ? 0 : 1;
}
