// SPDX-License-Identifier: Apache-2.0
// 1CatRT — one GPU, no communicator: does ONECAT_DSV41_ROW_OWNED leave every bit of the residual (mHC) update as it is?
//
// Two copies of the DeepSeek-V4.1 residual state go through the same call sequence (the calls of layers 0, 1, 2 and of
// the final norm) with the same random weights and block outputs. Copy A runs each call once on all rows, as today.
// Copy B runs it as the four ranks do together: four calls of 128 rows with moved pointers. After every call the bytes of
// all rows of the step are compared, in the four-stream state and in every output.
// The rows past the step's end (496 rows: 16, 400 rows: 112) hold NaN in copy B: none may reach a real row.
//
// Negative control (always run last): one input bit of one row is flipped in copy B. Exactly that row must differ.
//
// Manual target: run only under the lab GPU lock with the pre-flight. About 220 MB of GPU memory.
// Usage: test_row_owned_bits [--device 2] [--reps 20] [--seed N]
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <random>
#include <string>
#include <vector>

namespace {
#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)
#define OK(x)                                                                                 \
  do {                                                                                        \
    OnecatStatus s_ = (x);                                                                    \
    if (s_ != ONECAT_OK) {                                                                    \
      std::fprintf(stderr, "onecat status %d at %s:%d: %s\n", static_cast<int>(s_), __FILE__, \
                   __LINE__, onecat_last_error());                                            \
      std::exit(2);                                                                           \
    }                                                                                         \
  } while (0)

constexpr int H = 5120, kMaxRows = 512, kSlice = 128, kTp = 4, kCols = 6400;
constexpr float kRmsEps = 1e-20f, kHcEps = 1e-6f;
constexpr int kSinkhorn = 20;

struct Buf {
  char* p = nullptr;
  size_t row = 0;  // bytes per row
  const char* name = "";
  void alloc(const char* n, size_t row_bytes, size_t rows = kMaxRows) {
    name = n;
    row = row_bytes;
    CK(cudaMalloc(&p, row_bytes * rows));
  }
  template <class T>
  T* at(int first) const {
    return reinterpret_cast<T*>(p + static_cast<size_t>(first) * row);
  }
};

struct Weights {
  char *fn, *norm;
  float *scale, *base, *qw, *kw;
};

struct State {
  Buf hid, pre_a, pre_b, post, comb, in, out16, out32;
  void alloc() {
    hid.alloc("hidden", 4u * H * 4u);
    pre_a.alloc("pre_a", 16);
    pre_b.alloc("pre_b", 16);
    post.alloc("post", 16);
    comb.alloc("comb", 64);
    in.alloc("block_in", 2u * H);
    out16.alloc("block_out_fp16", 2u * H);
    out32.alloc("block_out_fp32", 4u * H);
  }
  std::vector<const Buf*> all() const { return {&hid, &pre_a, &pre_b, &post, &comb, &in}; }
};

// Random values from a counter, so both copies get the same block output without a host copy.
__device__ float rnd(uint32_t i, uint32_t s) {
  uint32_t h = i * 0x9E3779B1u ^ s * 0x85EBCA77u;
  h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
  const float m = static_cast<float>(h & 0xFFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
  return ldexpf(m, static_cast<int>(h >> 29) - 5);
}
__global__ void fill16_k(__half* p, size_t n, uint32_t s) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256)
    p[i] = __float2half_rn(rnd(static_cast<uint32_t>(i), s));
}
__global__ void fill32_k(float* p, size_t n, uint32_t s) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256)
    p[i] = rnd(static_cast<uint32_t>(i), s);
}
// Rows [0, rows) whose bytes differ (`bad_row[r]` = differing words) and, in *nan, words of A that are NaN.
__global__ void diff_k(const uint32_t* a, const uint32_t* b, size_t row_words, int rows, bool half, uint32_t* bad_row,
                       uint32_t* nan) {
  const size_t n = row_words * static_cast<size_t>(rows);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const uint32_t v = a[i];
    if (v != b[i]) atomicAdd(bad_row + i / row_words, 1u);
    const bool bad = half ? ((v & 0x7c00u) == 0x7c00u || ((v >> 16) & 0x7c00u) == 0x7c00u)
                          : (v & 0x7f800000u) == 0x7f800000u;
    if (bad) atomicAdd(nan, 1u);
  }
}

struct Test {
  OnecatStream st;
  Weights w;
  State a, b;
  Buf ws, cbuf, kv_a, kv_b;  // scratch; gathered Engram rows [tp][rows][cols]
  uint32_t* d_bad;
  int rows = 0;
  uint32_t seed = 0;
  long calls = 0, bad_calls = 0, nan_words = 0;
  std::vector<int> bad_rows;  // of the last compare
  bool quiet = false;

  void scratch_nan() {
    CK(cudaMemset(ws.p, 0xFF, ws.row * kMaxRows));
    CK(cudaMemset(cbuf.p, 0xFF, cbuf.row * kMaxRows));
  }
  template <class F>
  void both(const char* what, F&& f) {
    scratch_nan();
    f(a, 0, rows, false);
    for (int p = 0; p < 4; ++p) {
      scratch_nan();  // every rank has its own scratch
      f(b, p * kSlice, kSlice, true);
    }
    compare(what);
  }
  void compare(const char* what) {
    CK(cudaDeviceSynchronize());
    bad_rows.clear();
    std::string msg;
    for (size_t k = 0; k < a.all().size(); ++k) {
      const Buf &x = *a.all()[k], &y = *b.all()[k];
      CK(cudaMemset(d_bad, 0, (kMaxRows + 1) * 4));
      diff_k<<<512, 256>>>(x.at<uint32_t>(0), y.at<uint32_t>(0), x.row / 4, rows, &x == &a.in, d_bad, d_bad + kMaxRows);
      uint32_t h[kMaxRows + 1];
      CK(cudaMemcpy(h, d_bad, sizeof h, cudaMemcpyDeviceToHost));
      int n = 0;
      for (int r = 0; r < rows; ++r) {
        if (h[r] == 0) continue;
        ++n;
        bad_rows.push_back(r);
      }
      nan_words += h[kMaxRows];
      if (n) msg += std::string(" ") + x.name + ":" + std::to_string(n) + " rows";
    }
    ++calls;
    bad_calls += !msg.empty();
    if (!msg.empty() && !quiet) std::printf("DIFF rows=%d after %s:%s\n", rows, what, msg.c_str());
  }
  // Same bytes in the step's rows of both copies; the rest of copy B is NaN.
  void nan_tail(const Buf& x) {
    if (rows < kMaxRows) CK(cudaMemset(x.at<char>(rows), 0xFF, x.row * static_cast<size_t>(kMaxRows - rows)));
  }
  void new_block_out(bool fp32) {
    ++seed;
    const size_t n = static_cast<size_t>(kMaxRows) * H;
    for (State* s : {&a, &b}) {
      if (fp32) fill32_k<<<512, 256>>>(s->out32.at<float>(0), n, seed);
      else fill16_k<<<512, 256>>>(s->out16.at<__half>(0), n, seed);
    }
    nan_tail(fp32 ? b.out32 : b.out16);
  }
  void embed() {
    new_block_out(false);
    for (State* s : {&a, &b})
      OK(onecat_hc_init_fp32(s->out16.p, s->hid.at<float>(0), s->pre_a.at<float>(0), rows, H, st));
    // What the ranks never write must not matter: poison everything the first call does not set.
    for (const Buf* x : b.all()) nan_tail(*x);
    for (State* s : {&a, &b}) {
      for (Buf* x : {&s->pre_b, &s->post, &s->comb, &s->in}) CK(cudaMemset(x->p, 0, x->row * rows));
    }
    compare("init");
  }
  void mixes_collapse() {
    both("mixes + collapse", [&](State& s, int f, int n, bool) {
      OnecatHcMixesDesc d{};
      d.hidden_fp32 = s.hid.at<float>(f);
      d.fn_weight_fp16 = w.fn;
      d.scale_fp32 = w.scale;
      d.base_fp32 = w.base;
      d.out_pre_fp32 = s.pre_b.at<float>(f);
      d.out_post_fp32 = s.post.at<float>(f);
      d.out_comb_fp32 = s.comb.at<float>(f);
      d.ws_mixes_fp32 = ws.at<float>(0);
      d.num_tokens = n;
      d.hidden_size = H;
      d.norm_eps = kRmsEps;
      d.hc_eps = kHcEps;
      d.sinkhorn_iters = kSinkhorn;
      OK(onecat_hc_mixes_split80_fp32(&d, st));
      collapse(s, s.in, f, n);
    });
  }
  void collapse(State& s, const Buf& out, int f, int n) {
    OnecatHcCollapseExpandDesc d{};
    d.hidden_fp32 = s.hid.at<float>(f);
    d.pre_fp32 = s.pre_a.at<float>(f);
    d.norm_w_fp16 = w.norm;
    d.out_fp16 = out.at<void>(f);
    d.num_tokens = n;
    d.hidden_size = H;
    d.eps = kRmsEps;
    OK(onecat_hc_collapse_norm_fp16(&d, st));
  }
  // moe = false: after attention (FP16 sum, collapse with pre_b, writes pre_a); true: after the MoE block.
  void transition(bool moe) {
    new_block_out(moe);
    if (flip_row >= 0) CK(cudaMemset(b.out16.at<char>(flip_row) + 2 * 77, 0x31, 1));
    both(moe ? "transition fp32" : "transition fp16", [&](State& s, int f, int n, bool) {
      OnecatHcTransitionDesc d{};
      d.prev_block_out = moe ? s.out32.at<void>(f) : s.out16.at<void>(f);
      d.hidden_inout_fp32 = s.hid.at<float>(f);
      d.prev_post_fp32 = s.post.at<float>(f);
      d.prev_comb_fp32 = s.comb.at<float>(f);
      d.collapse_pre_fp32 = (moe ? s.pre_a : s.pre_b).at<float>(f);
      d.collapse_norm_w_fp16 = w.norm;
      d.collapse_out_fp16 = s.in.at<void>(f);
      d.collapse_cbuf_fp32 = cbuf.at<float>(0);
      d.collapse_inv_rms_fp32 = ws.at<float>(0);
      d.next_fn_weight_fp16 = w.fn;
      d.next_scale_fp32 = w.scale;
      d.next_base_fp32 = w.base;
      d.out_pre_fp32 = (moe ? s.pre_b : s.pre_a).at<float>(f);
      d.out_post_fp32 = s.post.at<float>(f);
      d.out_comb_fp32 = s.comb.at<float>(f);
      d.ws_mixes_fp32 = ws.at<float>(0) + kMaxRows;  // as the engine: behind the inverse RMS values
      d.num_tokens = n;
      d.hidden_size = H;
      d.prev_block_out_fp32 = moe;
      d.norm_eps = kRmsEps;
      d.hc_eps = kHcEps;
      d.sinkhorn_iters = kSinkhorn;
      OK(onecat_hc_transition_fp32(&d, st));
    });
  }
  void expand() {
    new_block_out(true);
    both("expand", [&](State& s, int f, int n, bool) {
      OnecatHcCollapseExpandDesc d{};
      d.block_out = s.out32.at<void>(f);
      d.hidden_inout_fp32 = s.hid.at<float>(f);
      d.post_fp32 = s.post.at<float>(f);
      d.comb_fp32 = s.comb.at<float>(f);
      d.num_tokens = n;
      d.hidden_size = H;
      d.block_out_fp32 = true;
      OK(onecat_hc_expand_fp32(&d, st));
    });
  }
  // Copy A reads the gathered rows as the all-gather writes them, [tp][rows][cols]; copy B as the all-to-all does,
  // [tp][128][cols] of its own rows.
  void engram() {
    ++seed;
    fill16_k<<<512, 256>>>(kv_a.at<__half>(0), static_cast<size_t>(kTp) * rows * kCols, seed);
    both("engram gate", [&](State& s, int f, int n, bool split) {
      if (split) {
        CK(cudaMemset(kv_b.p, 0xFF, kv_b.row * kTp * kSlice));
        const int real = std::min(kSlice, rows - f);
        for (int t = 0; t < kTp; ++t)
          CK(cudaMemcpyAsync(kv_b.at<char>(t * kSlice), kv_a.at<char>(t * rows + f), kv_a.row * real,
                             cudaMemcpyDeviceToDevice, 0));
      }
      OnecatNgramGateDesc d{};
      d.key = split ? kv_b.p : kv_a.p;
      d.q_weight_fp32 = w.qw;
      d.k_weight_fp32 = w.kw;
      d.hidden_inout_fp32 = s.hid.at<float>(f);
      d.num_tokens = n;
      d.hidden_size = H;
      d.tp_size = kTp;
      d.local_cols = kCols;
      d.eps = kRmsEps;
      OK(onecat_ngram_embed_gate_fp32(&d, st));
    });
  }
  void final_norm() {
    both("final collapse", [&](State& s, int f, int n, bool) { collapse(s, s.in, f, n); });
  }
  int flip_row = -1;

  void sequence() {
    embed();
    mixes_collapse();     // layer 0
    transition(false);
    expand();             // layer 0's MoE: layer 1 has an Engram gate
    engram();
    mixes_collapse();     // layer 1
    transition(false);
    transition(true);     // into layer 2
    transition(false);
    expand();
    final_norm();
  }
};

template <class T>
T* upload(const std::vector<T>& v) {
  T* p = nullptr;
  CK(cudaMalloc(&p, v.size() * sizeof(T)));
  CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}
}  // namespace

int main(int argc, char** argv) {
  int device = 2, reps = 20;
  uint64_t seed = 20261221;
  for (int i = 1; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--device")) device = std::atoi(argv[i + 1]);
    else if (!std::strcmp(argv[i], "--reps")) reps = std::max(1, std::atoi(argv[i + 1]));
    else if (!std::strcmp(argv[i], "--seed")) seed = std::strtoull(argv[i + 1], nullptr, 10);
    else { std::fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
  }
  CK(cudaSetDevice(device));
  OnecatSession sess = nullptr;
  OK(onecat_session_create(device, &sess));
  Test t;
  // The default stream orders this file's kernels, the memsets and the library calls.
  t.st = nullptr;
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> g(0.0f, 1.0f);
  auto floats = [&](size_t n, float mean, float sigma) {
    std::vector<float> v(n);
    for (float& x : v) x = mean + sigma * g(rng);
    return v;
  };
  auto halves = [&](size_t n, float mean, float sigma) {
    std::vector<__half> v(n);
    for (__half& x : v) x = __float2half(mean + sigma * g(rng));
    return v;
  };
  t.w.fn = reinterpret_cast<char*>(upload(halves(24u * 4u * H, 0.0f, 0.01f)));
  t.w.norm = reinterpret_cast<char*>(upload(halves(H, 1.0f, 0.2f)));
  t.w.scale = upload(floats(3, 0.5f, 0.1f));
  t.w.base = upload(floats(24, 0.0f, 0.5f));
  t.w.qw = upload(floats(4u * H, 1.0f, 0.2f));
  t.w.kw = upload(floats(4u * H, 1.0f, 0.2f));
  t.a.alloc();
  t.b.alloc();
  // Engine size: max(rows * 160, rows + 64 * 80 * 26) floats.
  t.ws.alloc("ws", std::max<size_t>(kMaxRows * 160, kMaxRows + 64 * 80 * 26) * 4 / kMaxRows + 4);
  t.cbuf.alloc("cbuf", 4u * H);
  t.kv_a.alloc("kv_a", 2u * kCols, kTp * kMaxRows);
  t.kv_b.alloc("kv_b", 2u * kCols, kTp * kSlice);
  CK(cudaMalloc(&t.d_bad, (kMaxRows + 1) * 4));

  bool pass = true;
  for (const int rows : {512, 496, 416, 400}) {
    t.rows = rows;
    t.calls = t.bad_calls = t.nan_words = 0;
    for (int r = 0; r < reps; ++r) t.sequence();
    const bool ok = t.bad_calls == 0 && t.nan_words == 0;
    std::printf("rows=%d compares=%ld differing=%ld non_finite_words=%ld %s\n", rows, t.calls, t.bad_calls, t.nan_words,
                ok ? "ok" : "WRONG");
    pass = pass && ok;
  }
  // Control: the compare sees a single changed byte, and the change stays in its row.
  t.rows = 496;
  t.quiet = true;
  t.embed();
  t.mixes_collapse();
  t.flip_row = 300;
  t.transition(false);
  bool control = !t.bad_rows.empty();
  for (int r : t.bad_rows) control = control && r == 300;
  std::printf("control: one changed byte in row 300 -> %zu differing (buffer, row) pairs, all in row 300: %s\n",
              t.bad_rows.size(), control ? "yes" : "NO");
  pass = pass && control;
  std::printf("test_row_owned_bits: %s\n", pass ? "PASS" : "FAIL");
  onecat_session_destroy(sess);
  return pass ? 0 : 1;
}
