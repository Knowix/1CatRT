// SPDX-License-Identifier: Apache-2.0
// 1CatRT — one GPU, no communicator: do the residual (mHC) update, the Engram gate and the drafter capture give the same
// bits when four cards each run them on their own 128 rows?
//
// Copies of the DeepSeek-V4.1 residual state go through the same call sequence (the calls of layers 0, 1, 2, three
// captures, the final norm) with the same random weights and block outputs. Copy A runs each call once on all rows of the
// step, as today. Every other copy runs it as the four cards do together: four calls of 128 rows. After every call all
// bytes of the rows that count are compared, in the four-stream state and in every output.
//   copy "ranges": card p owns rows [128p, 128p + 128), as ONECAT_DSV41_ROW_OWNED does. All rows count.
//   copy "dealt":  blocks of 16 rows are dealt out to the cards in turn and packed together (row_owned_layout.h; the
//                  engine does not use this). From block output to block output more rows are left out, in the middle of
//                  the step too: their block output is NaN from then on, and only the other rows count.
// Rows past the step's end (496 rows: 16, 400 rows: 112) hold NaN in both. No NaN may reach a row that counts.
//
// Four verdict lines: contiguous_rows (update and gate, copy "ranges"), dealt_rows (the same, copy "dealt"), capture (both
// copies, each named), control. "ranges" is what the engine does, so only its two parts and the control decide exit 0 / 1.
// Negative controls, run last, for each copy: one changed byte in one row of a block output, and one in the state before
// a capture. Exactly that row, and exactly its capture entry, must differ.
//
// Manual target: run only under the lab GPU lock with the pre-flight. About 400 MB of GPU memory.
// Usage: test_row_owned_bits [--device 2] [--reps 20] [--seed N]
// exit: 0 all pass; 1 contiguous rows, their capture or the control failed; 4 only something of "dealt" failed; 2 bad argument
//       or API error
#include "onecat/ops.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "row_owned_layout.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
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
// Copies row r of src to row pos[r] of dst; rows with pos -1 are left out.
__global__ void scatter_k(const uint32_t* src, uint32_t* dst, size_t row_words, int rows, const int* pos) {
  const size_t n = row_words * static_cast<size_t>(rows);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const size_t r = i / row_words;
    if (pos[r] >= 0) dst[static_cast<size_t>(pos[r]) * row_words + i % row_words] = src[i];
  }
}
// Row r of A against row pos[r] of B: bad_row[r] = differing words, *nan = words of A that are not finite.
__global__ void diff_k(const uint32_t* a, const uint32_t* b, size_t row_words, int rows, const int* pos, bool half,
                       uint32_t* bad_row, uint32_t* nan) {
  const size_t n = row_words * static_cast<size_t>(rows);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const uint32_t v = a[i];
    const size_t r = i / row_words;
    if (pos[r] >= 0 && v != b[static_cast<size_t>(pos[r]) * row_words + i % row_words]) atomicAdd(bad_row + r, 1u);
    const bool bad = half ? ((v & 0x7c00u) == 0x7c00u || ((v >> 16) & 0x7c00u) == 0x7c00u)
                          : (v & 0x7f800000u) == 0x7f800000u;
    if (bad) atomicAdd(nan, 1u);
  }
}

// Words of each row that are not finite.
__global__ void nan_rows_k(const uint32_t* a, size_t row_words, int rows, uint32_t* count) {
  const size_t n = row_words * static_cast<size_t>(rows);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256)
    if ((a[i] & 0x7f800000u) == 0x7f800000u) atomicAdd(count + i / row_words, 1u);
}

constexpr int kLists = 2, kListRows = 128, kSlots = 3;
using Table = std::array<int, kMaxRows>;

struct Copy {
  const char* name = "";
  State s;
  Table home{};   // packed row of a step row; its card is home / 128
  Table pos{};    // the same, -1 once the row no longer counts
  Buf aux[kLists], aux_card[kLists];  // capture in list order; per card [4][128 entries], as it writes them
  long bad_calls = 0, bad_captures = 0, left_out = 0, left_out_finite = 0;
  std::vector<int> bad_rows;  // of the last compare
  bool drops = false;         // rows are left out from block output to block output
};

struct Test {
  OnecatStream st;
  Weights w;
  State a;
  Copy c[2];
  Buf ws, cbuf, kv_a, kv_c, aux_a[kLists];  // scratch; gathered Engram rows [tp][rows][cols], one card's [tp][128][cols]
  uint32_t* d_bad;
  int *d_pos, *d_list;
  std::vector<int> list[kLists];  // rising step rows, as the drafter lists them
  int rows = 0, pattern = -1;
  uint32_t seed = 0;
  long calls = 0, captures = 0, nan_words = 0;
  bool quiet = false;
  int flip_copy = -1, flip_row = -1;
  std::mt19937 drop_rng{7};

  const int* table(const Table& t) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(d_pos, t.data(), sizeof t, cudaMemcpyHostToDevice));
    return d_pos;
  }
  void scatter(const char* src, char* dst, size_t row_bytes, int n, const Table& t) {
    const int* p = table(t);
    scatter_k<<<512, 256>>>(reinterpret_cast<const uint32_t*>(src), reinterpret_cast<uint32_t*>(dst), row_bytes / 4, n, p);
    CK(cudaDeviceSynchronize());
  }
  void scratch_nan() {
    CK(cudaMemset(ws.p, 0xFF, ws.row * kMaxRows));
    CK(cudaMemset(cbuf.p, 0xFF, cbuf.row * kMaxRows));
  }
  // f(state, first row, rows, copy or null, card)
  template <class F>
  void all_ways(const char* what, F&& f) {
    scratch_nan();
    f(a, 0, rows, nullptr, 0);
    for (Copy& x : c) {
      for (int p = 0; p < kTp; ++p) {
        scratch_nan();  // every card has its own scratch
        f(x.s, p * kSlice, kSlice, &x, p);
      }
    }
    compare(what);
  }
  // One buffer of A against the same buffer of a copy.
  void diff(Copy& x, const Buf& u, const Buf& v, int n, const Table& t, bool half, std::string& msg) {
    const int* p = table(t);
    CK(cudaMemset(d_bad, 0, (kMaxRows + 1) * 4));
    diff_k<<<512, 256>>>(u.at<uint32_t>(0), v.at<uint32_t>(0), u.row / 4, n, p, half, d_bad, d_bad + kMaxRows);
    uint32_t h[kMaxRows + 1];
    CK(cudaMemcpy(h, d_bad, sizeof h, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < n; ++r) {
      if (h[r] == 0) continue;
      ++bad;
      x.bad_rows.push_back(r);
    }
    nan_words += h[kMaxRows];
    if (bad) msg += std::string(" ") + u.name + ":" + std::to_string(bad) + " rows";
  }
  void finish(Copy& x, const char* what, const std::string& msg, bool is_capture) {
    (is_capture ? x.bad_captures : x.bad_calls) += !msg.empty();
    if (!msg.empty() && !quiet) std::printf("DIFF layout=%s rows=%d after %s:%s\n", x.name, rows, what, msg.c_str());
  }
  void compare(const char* what) {
    ++calls;
    for (Copy& x : c) {
      x.bad_rows.clear();
      std::string msg;
      for (size_t k = 0; k < a.all().size(); ++k) diff(x, *a.all()[k], *x.s.all()[k], rows, x.pos, a.all()[k] == &a.in, msg);
      finish(x, what, msg, false);
    }
  }
  // Which rows count from now on. pattern 0 / 1: only the last rows of the step do, 128 fewer per block output, down to
  // 128 / 16 (what a prompt's end needs); 2: any block of 16 may drop out; -1: all rows count.
  void drop_rows(int step) {
    for (Copy& x : c) {
      if (!x.drops || pattern < 0) continue;
      const int keep = std::max(pattern == 0 ? 128 : 16, rows - 128 * step);
      for (int b = 0; b < rows / 16; ++b) {
        if (pattern == 2 ? (b != rows / 32 && drop_rng() % 6 == 0) : b * 16 < rows - keep)
          for (int r = b * 16; r < b * 16 + 16; ++r) x.pos[r] = -1;
      }
    }
  }
  int step = 0;
  void new_block_out(bool fp32) {
    ++seed;
    const size_t n = static_cast<size_t>(kMaxRows) * H;
    const Buf& out = fp32 ? a.out32 : a.out16;
    if (fp32) fill32_k<<<512, 256>>>(out.at<float>(0), n, seed);
    else fill16_k<<<512, 256>>>(out.at<__half>(0), n, seed);
    drop_rows(++step);
    for (Copy& x : c) {
      const Buf& o = fp32 ? x.s.out32 : x.s.out16;
      CK(cudaMemset(o.p, 0xFF, o.row * kMaxRows));
      scatter(out.p, o.p, out.row, rows, x.pos);
    }
  }
  // The embedding and the state it starts are whole on every card, so a copy takes its rows from A.
  void embed() {
    step = 0;
    for (Copy& x : c) {
      x.pos.fill(-1);
      std::copy(x.home.begin(), x.home.begin() + rows, x.pos.begin());
    }
    ++seed;
    fill16_k<<<512, 256>>>(a.out16.at<__half>(0), static_cast<size_t>(kMaxRows) * H, seed);
    OK(onecat_hc_init_fp32(a.out16.p, a.hid.at<float>(0), a.pre_a.at<float>(0), rows, H, st));
    for (Buf* x : {&a.pre_b, &a.post, &a.comb, &a.in}) CK(cudaMemset(x->p, 0, x->row * rows));
    for (Copy& x : c) {
      for (size_t k = 0; k < a.all().size(); ++k) {
        const Buf &u = *a.all()[k], &v = *x.s.all()[k];
        CK(cudaMemset(v.p, 0xFF, v.row * kMaxRows));
        scatter(u.p, v.p, u.row, rows, x.pos);
      }
    }
    // The last 128 rows, as for one prompt (512 rows: 384 to 511), and 128 rows spread over the whole step.
    for (std::vector<int>& l : list) l.clear();
    for (int i = 0; i < kListRows; ++i) {
      list[0].push_back(rows - kListRows + i);
      list[1].push_back(i * rows / kListRows);
    }
    for (int l = 0; l < kLists; ++l) {
      CK(cudaMemset(aux_a[l].p, 0, aux_a[l].row * kListRows));
      for (Copy& x : c) {
        CK(cudaMemset(x.aux[l].p, 0, x.aux[l].row * kListRows));
        CK(cudaMemset(x.aux_card[l].p, 0, x.aux_card[l].row * kTp * kListRows));
      }
    }
  }
  void mixes_collapse() {
    all_ways("mixes + collapse", [&](State& s, int f, int n, Copy*, int) {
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
    // 0x45 as the upper byte is 5 or more; the random values stay below 4.
    if (flip_row >= 0 && !moe) CK(cudaMemset(c[flip_copy].s.out16.at<char>(c[flip_copy].home[flip_row]) + 2 * 77 + 1, 0x45, 1));
    all_ways(moe ? "transition fp32" : "transition fp16", [&](State& s, int f, int n, Copy*, int) {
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
    all_ways("expand", [&](State& s, int f, int n, Copy*, int) {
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
  // Copy A reads the gathered rows as the all-gather writes them, [tp][rows][cols]; a card reads its own rows as the
  // all-to-all writes them, [tp][128][cols].
  void engram() {
    ++seed;
    fill16_k<<<512, 256>>>(kv_a.at<__half>(0), static_cast<size_t>(kTp) * rows * kCols, seed);
    all_ways("engram gate", [&](State& s, int f, int n, Copy* x, int card) {
      if (x) {
        CK(cudaMemset(kv_c.p, 0xFF, kv_c.row * kTp * kSlice));
        Table t;
        t.fill(-1);
        for (int r = 0; r < rows; ++r)
          if (x->pos[r] >= 0 && ro_layout::owner(x->pos[r]) == card) t[r] = x->pos[r] % kSlice;
        for (int k = 0; k < kTp; ++k) scatter(kv_a.at<char>(k * rows), kv_c.at<char>(k * kSlice), kv_a.row, rows, t);
      }
      OnecatNgramGateDesc d{};
      d.key = x ? kv_c.p : kv_a.p;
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
  // Drafter capture of the state into slot 0, 1 or 2 (the engine: before layers 37, 38, 39). A: one call over the list.
  // "ranges" makes the engine's calls: the card's part of the rising list, rows counted from the start of the state,
  // output at its first entry. "dealt": the listed rows a card owns by their packed row, into entries of its own, which
  // are then put in list order.
  void capture(int slot) {
    ++captures;
    for (int l = 0; l < kLists; ++l) {
      CK(cudaMemcpy(d_list, list[l].data(), kListRows * 4, cudaMemcpyHostToDevice));
      OK(onecat_tensor_aux_capture_fp16(a.hid.at<float>(0), d_list, aux_a[l].p, kListRows, slot, H, st));
      CK(cudaDeviceSynchronize());
    }
    for (Copy& x : c) {
      x.bad_rows.clear();
      std::string msg;
      for (int l = 0; l < kLists; ++l) {
        for (int p = 0; p < kTp; ++p) {
          std::vector<int> src, entry;
          for (int e = 0; e < kListRows; ++e) {
            const int q = x.home[list[l][e]];
            if (ro_layout::owner(q) != p) continue;
            src.push_back(x.drops ? q % kSlice : list[l][e]);
            entry.push_back(e);
          }
          if (src.empty()) continue;
          CK(cudaMemcpy(d_list, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
          const int n = static_cast<int>(src.size());
          if (!x.drops) {
            OK(onecat_tensor_aux_capture_fp16(x.s.hid.at<float>(0), d_list, x.aux[l].at<void>(entry[0]), n, slot, H, st));
            CK(cudaDeviceSynchronize());  // d_list is written again
            continue;
          }
          OK(onecat_tensor_aux_capture_fp16(x.s.hid.at<float>(p * kSlice), d_list, x.aux_card[l].at<void>(p * kListRows), n,
                                            slot, H, st));
          Table t;
          t.fill(-1);
          std::copy(entry.begin(), entry.end(), t.begin());
          scatter(x.aux_card[l].at<char>(p * kListRows), x.aux[l].p, x.aux[l].row, n, t);
        }
        Table t;
        t.fill(-1);
        for (int e = 0; e < kListRows; ++e)
          if (x.pos[list[l][e]] >= 0) t[e] = e;
        diff(x, aux_a[l], x.aux[l], kListRows, t, true, msg);
      }
      finish(x, "capture", msg, true);
    }
  }
  void final_norm() {
    all_ways("final collapse", [&](State& s, int f, int n, Copy*, int) { collapse(s, s.in, f, n); });
  }
  // The rows left out must hold NaN in every word of the state by now: proof that it was there, in the middle of the
  // step, while the other rows were compared.
  void check_left_out() {
    for (Copy& x : c) {
      CK(cudaMemset(d_bad, 0, (kMaxRows + 1) * 4));
      nan_rows_k<<<512, 256>>>(x.s.hid.at<uint32_t>(0), x.s.hid.row / 4, kMaxRows, d_bad);
      uint32_t h[kMaxRows + 1];
      CK(cudaMemcpy(h, d_bad, sizeof h, cudaMemcpyDeviceToHost));
      for (int r = 0; r < rows; ++r) {
        if (x.pos[r] >= 0) continue;
        ++x.left_out;
        x.left_out_finite += h[x.home[r]] != x.s.hid.row / 4;
      }
    }
  }

  void sequence() {
    embed();
    mixes_collapse();     // layer 0
    transition(false);
    expand();             // layer 0's MoE: layer 1 has an Engram gate
    capture(0);
    engram();
    capture(1);
    mixes_collapse();     // layer 1
    transition(false);
    transition(true);     // into layer 2
    transition(false);
    expand();
    capture(2);
    final_norm();
    check_left_out();
  }

  // One changed byte must show in its own row only, in copy k and not in the other.
  bool control(int k) {
    rows = 496;
    pattern = -1;
    quiet = true;
    constexpr int row = 400, entry = row - (496 - kListRows);
    embed();
    mixes_collapse();
    flip_copy = k;
    flip_row = row;
    transition(false);
    flip_row = -1;
    auto only = [&](const std::vector<int>& v, int r) {
      return !v.empty() && std::all_of(v.begin(), v.end(), [&](int x) { return x == r; });
    };
    const bool in_state = only(c[k].bad_rows, row) && c[1 - k].bad_rows.empty();
    const size_t n_state = c[k].bad_rows.size();
    embed();
    capture(0);
    const bool clean = c[0].bad_rows.empty() && c[1].bad_rows.empty();
    CK(cudaMemset(c[k].s.hid.at<char>(c[k].home[row]) + 4 * 77 + 3, 0x45, 1));  // 2,048 or more
    capture(1);
    // Row 400 is not in the spread list (it holds i * 496 / 128), so only the first list may differ.
    const bool in_capture = only(c[k].bad_rows, entry) && c[1 - k].bad_rows.empty();
    const bool ok = in_state && clean && in_capture;
    std::printf("control layout=%s: changed byte in row %d -> %zu differing (buffer, row) pairs, all in row %d: %s; before "
                "the capture -> %zu differing entries, all entry %d: %s\n",
                c[k].name, row, n_state, row, in_state ? "yes" : "NO", c[k].bad_rows.size(), entry,
                clean && in_capture ? "yes" : "NO");
    return ok;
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
  // Engine size: max(rows * 160, rows + 64 * 80 * 26) floats.
  t.ws.alloc("ws", std::max<size_t>(kMaxRows * 160, kMaxRows + 64 * 80 * 26) * 4 / kMaxRows + 4);
  t.cbuf.alloc("cbuf", 4u * H);
  t.kv_a.alloc("kv_a", 2u * kCols, kTp * kMaxRows);
  t.kv_c.alloc("kv_c", 2u * kCols, kTp * kSlice);
  CK(cudaMalloc(&t.d_bad, (kMaxRows + 1) * 4));
  CK(cudaMalloc(&t.d_pos, sizeof(Table)));
  CK(cudaMalloc(&t.d_list, kListRows * 4));
  const char* const aux_name[kLists] = {"capture_last", "capture_spread"};
  constexpr size_t aux_row = static_cast<size_t>(kSlots) * H * 2;
  for (int l = 0; l < kLists; ++l) t.aux_a[l].alloc(aux_name[l], aux_row, kListRows);
  t.c[0].name = "ranges";
  t.c[1].name = "dealt";
  t.c[1].drops = true;
  for (int k = 0; k < 2; ++k) {
    Copy& x = t.c[k];
    x.s.alloc();
    for (int r = 0; r < kMaxRows; ++r) x.home[r] = k == 0 ? ro_layout::pos_ranges(r) : ro_layout::pos_dealt(r);
    for (int l = 0; l < kLists; ++l) {
      x.aux[l].alloc(aux_name[l], aux_row, kListRows);
      x.aux_card[l].alloc(aux_name[l], aux_row, kTp * kListRows);
    }
  }

  bool rows_ok[2] = {true, true}, capture_ok[2] = {true, true}, control_ok[2];
  for (int rows = 400; rows <= 512; rows += 16) {
    t.rows = rows;
    t.calls = t.captures = t.nan_words = 0;
    for (Copy& x : t.c) x.bad_calls = x.bad_captures = x.left_out = x.left_out_finite = 0;
    for (int r = 0; r < reps; ++r) {
      t.pattern = r % 3;
      t.sequence();
    }
    for (int k = 0; k < 2; ++k) {
      const Copy& x = t.c[k];
      // "dealt" must really have left rows out; else the case did not test what it says.
      const bool valid = t.nan_words == 0 && x.left_out_finite == 0 && (k == 0 || x.left_out > 0);
      const bool ok = valid && x.bad_calls == 0, cap = valid && x.bad_captures == 0;
      std::printf("rows=%d layout=%s compares=%ld differing=%ld captures=%ld differing=%ld rows_left_out=%ld of_them_not_nan=%ld "
                  "non_finite_reference=%ld %s\n", rows, x.name, t.calls, x.bad_calls, t.captures, x.bad_captures, x.left_out,
                  x.left_out_finite, t.nan_words, ok && cap ? "ok" : "WRONG");
      rows_ok[k] = rows_ok[k] && ok;
      capture_ok[k] = capture_ok[k] && cap;
    }
  }
  for (int k = 0; k < 2; ++k) control_ok[k] = t.control(k);
  auto word = [](bool b) { return b ? "PASS" : "FAIL"; };
  std::printf("verdict contiguous_rows: %s\nverdict dealt_rows: %s\n", word(rows_ok[0]), word(rows_ok[1]));
  std::printf("verdict capture: %s (contiguous %s, dealt %s)\n", word(capture_ok[0] && capture_ok[1]), word(capture_ok[0]),
              word(capture_ok[1]));
  std::printf("verdict control: %s (contiguous %s, dealt %s)\n", word(control_ok[0] && control_ok[1]), word(control_ok[0]),
              word(control_ok[1]));
  const bool engine_ok = rows_ok[0] && capture_ok[0] && control_ok[0];
  onecat_session_destroy(sess);
  return !engine_ok ? 1 : rows_ok[1] && capture_ok[1] && control_ok[1] ? 0 : 4;
}
