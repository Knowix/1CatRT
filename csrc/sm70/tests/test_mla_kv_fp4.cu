// SPDX-License-Identifier: Apache-2.0
// test_mla_kv_fp4: single-GPU bit test of the packed compressed KV (ONECAT_DSV41_KV_FP4, .._MIXED,
// .._INDEXER) for DeepSeek-V4.1. Manual target, not a CTest: it needs a V100.
//   write   the packed write kernels against the host codec: code and scale bytes, latent, mixed latent and
//           index key, ratio 1 and 2, DCP 1 / 2 / 4, zero rows, skipped rows and other rows' bytes untouched;
//           the INT8 part of a mixed row also against the bytes the INT8 kernel writes for that group;
//   attn    each attention kernel on packed rows (4-bit and mixed) against the same kernel on INT8 rows that hold exactly the
//           same FP16 values (code 2v, FP32 scale s/2), so O and LSE must match bit for bit: split-K and
//           direct (DCP 1, 2, 4), 64-head and one-group (DCP 4). The 4-GPU P2P entry is not covered here;
//   index   the three 32-head scorers (Mode A with and without block maxima, Mode B), same construction.
// Usage: test_mla_kv_fp4 [--device 0] [--seed 89]   exit 0 = all bits equal.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "host_half.hpp"
#include "kv_fp4_rows.hpp"
#include "onecat/ops.h"
#include "onecat/runtime.h"

namespace {

using namespace onecat::kvfp4;
using onecat::test::f2h;
using onecat::test::h2f;
using onecat::test::Rng;

constexpr int kBs = 16, kTopk = 512, kRing = 144, kWin = 128, kIdxHeads = 32;
int g_fail = 0;

#define CK(x)                                                                                    \
  do {                                                                                           \
    const cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);    \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)
#define OK(x)                                                                                    \
  do {                                                                                           \
    const OnecatStatus s_ = (x);                                                                 \
    if (s_ != ONECAT_OK) {                                                                       \
      std::fprintf(stderr, "onecat status %d at %s:%d: %s\n", static_cast<int>(s_), __FILE__,    \
                   __LINE__, onecat_last_error());                                               \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

template <typename T>
struct Buf {  // device buffer, 0xA5 filled or a copy of a host vector
  T* p = nullptr;
  size_t n = 0;
  explicit Buf(size_t count) : n(std::max<size_t>(count, 1)) {
    void* v = nullptr;
    CK(cudaMalloc(&v, n * sizeof(T)));
    CK(cudaMemset(v, 0xA5, n * sizeof(T)));
    CK(cudaDeviceSynchronize());
    p = static_cast<T*>(v);
  }
  explicit Buf(const std::vector<T>& h) : Buf(h.size()) {
    CK(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
  }
  ~Buf() { cudaFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  std::vector<T> host() const {
    std::vector<T> h(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
  }
};

void verdict(const char* what, bool ok) {
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  g_fail += !ok;
}

std::vector<int32_t> permutation(Rng& r, int n) {
  std::vector<int32_t> p(n);
  for (int i = 0; i < n; ++i) p[i] = i;
  for (int i = n - 1; i > 0; --i) std::swap(p[i], p[r.next() % static_cast<uint64_t>(i + 1)]);
  return p;
}

/// Virtual block id -> physical block of `rank`, or -1 (the kernels' DCP rule).
int phys_block(int vb, int dcp, int rank) { return vb % dcp == rank ? vb / dcp : -1; }

// ---- write ----

const char* format_name(int32_t f) {
  return f == ONECAT_MLA_KV_FP4_E8M0_G32 ? "key" : (f == ONECAT_MLA_KV_FP4_ROPE_INT8 ? "mixed latent" : "latent");
}

void test_write(OnecatStream st, Rng& r, int32_t format, int ratio, int dcp, int rank) {
  const bool key = format == ONECAT_MLA_KV_FP4_E8M0_G32, mixed = format == ONECAT_MLA_KV_FP4_ROPE_INT8;
  const int dim = key ? kKeyDim : kLatentDim, grp = key ? kKeyGroup : kLatentGroup;
  const int code_row = mixed ? kMixedCodeBytes : dim / 2, scale_row = mixed ? kMixedScaleBytes : dim / grp;
  constexpr int kSeqs = 3, kToks = 200, kMaxBlk = 16;
  const int rows = kBs / ratio, phys = kSeqs * kMaxBlk;
  const auto table = permutation(r, kSeqs * kMaxBlk);
  std::vector<int32_t> t2s(kToks), pos(kToks);
  std::vector<int> next(kSeqs, 5);
  for (int t = 0; t < kToks; ++t) {
    t2s[t] = t % 17 == 16 ? -1 : t % kSeqs;
    pos[t] = t2s[t] < 0 ? 7 : next[t2s[t]]++;
    if (t % 23 == 22) pos[t] = -1;
  }
  std::vector<__half> src(static_cast<size_t>(kToks) * dim);
  std::vector<uint16_t> sh(src.size());
  for (size_t i = 0; i < sh.size(); ++i)
    sh[i] = i % 7 == 0 ? static_cast<uint16_t>(r.next() & 0xFBFFu & 0xBBFFu)
                       : f2h(static_cast<float>(r.gauss() * std::ldexp(1.0, static_cast<int>(i / 64 % 9) - 4)));
  for (int t = 0; t < kToks; t += 11) std::fill_n(sh.begin() + static_cast<size_t>(t) * dim, dim, uint16_t{0});  // zero rows
  std::memcpy(src.data(), sh.data(), sh.size() * 2);
  std::vector<uint8_t> code(static_cast<size_t>(phys) * rows * code_row, 0xA5u);
  std::vector<uint8_t> scale(static_cast<size_t>(phys) * rows * scale_row, 0xA5u);
  std::vector<int64_t> written;
  std::vector<float> x(dim);
  for (int t = 0; t < kToks; ++t) {
    if (t2s[t] < 0 || pos[t] < 0 || (pos[t] + 1) % ratio != 0 || pos[t] / kBs >= kMaxBlk) continue;
    const int pb = phys_block(table[t2s[t] * kMaxBlk + pos[t] / kBs], dcp, rank);
    if (pb < 0) continue;
    const int64_t row = static_cast<int64_t>(pb) * rows + pos[t] % kBs / ratio;
    for (int i = 0; i < dim; ++i) x[i] = h2f(sh[static_cast<size_t>(t) * dim + i]);
    uint8_t *c = code.data() + row * code_row, *s = scale.data() + row * scale_row;
    if (mixed) onecat::test::encode_mixed_row(x.data(), c, s);
    else onecat::test::encode_fp4_groups(key ? onecat::kvq::kFp4E8m0 : onecat::kvq::kFp4E4m3, x.data(), dim, grp, c, s);
    written.push_back(row);
  }
  Buf<__half> dsrc(src);
  Buf<uint8_t> dcode(code.size()), dscale(scale.size());
  Buf<int32_t> dt(table), ds(t2s), dp(pos);
  OnecatPagedLatentInt8WriteDesc d{};
  d.src_fp16 = dsrc.p; d.kv_cache_i8 = dcode.p; d.kv_scales_fp32 = reinterpret_cast<float*>(dscale.p);
  d.block_table = dt.p; d.token_to_seq = ds.p; d.positions = dp.p;
  d.num_tokens = kToks; d.max_blocks_per_seq = kMaxBlk; d.block_size = kBs; d.ratio = ratio; d.dim = dim;
  d.dcp_size = dcp; d.dcp_rank = rank; d.virtual_dummy_block = -2; d.phys_dummy_block = -2;
  d.kv_format = format;
  OK(onecat_attn_paged_latent_write_int8(&d, st));
  char what[96];
  std::snprintf(what, sizeof what, "write %s ratio %d dcp %d rank %d", format_name(format), ratio, dcp, rank);
  const auto hc = dcode.host(), hs = dscale.host();
  verdict(what, !written.empty() && hc == code && hs == scale);
  if (!mixed) return;
  Buf<int8_t> i8(static_cast<size_t>(phys) * rows * dim);
  Buf<float> i8s(static_cast<size_t>(phys) * rows * 8);
  d.kv_cache_i8 = i8.p; d.kv_scales_fp32 = i8s.p; d.kv_format = ONECAT_MLA_KV_INT8_G64;
  OK(onecat_attn_paged_latent_write_int8(&d, st));
  const auto ic = i8.host();
  const auto is = i8s.host();
  bool same = true;
  for (const int64_t row : written)
    same = same && std::memcmp(hc.data() + row * code_row + kMixedFp4CodeBytes, ic.data() + row * dim + kRopeFirst, kRopeDim) == 0 &&
           std::memcmp(hs.data() + row * scale_row + kMixedFp4ScaleBytes, is.data() + row * 8 + 7, 4) == 0;
  std::snprintf(what, sizeof what, "RoPE bytes equal the INT8 kernel's, ratio %d dcp %d rank %d", ratio, dcp, rank);
  verdict(what, same);
}

// ---- stores that hold the same FP16 values in both formats ----

struct Twin {  // one row range, INT8 per 64 and 4-bit
  std::vector<int8_t> i8;
  std::vector<float> i8_scale;
  std::vector<uint8_t> fp4, fp4_scale;
};

/// Per 64 values one base scale b; each 4-bit group uses b * 2^k, k in 0..3. The INT8 code of grid value v
/// is 2v * 2^k (at most 96) with FP32 scale b / 2, so both rows decode to v * b * 2^k exactly.
Twin make_twin(Rng& r, int64_t rows, int dim, int grp) {
  const bool key = dim == kKeyDim;
  static const int kTwice[8] = {0, 1, 2, 3, 4, 6, 8, 12};
  Twin t;
  t.i8.resize(static_cast<size_t>(rows) * dim);
  t.i8_scale.resize(static_cast<size_t>(rows) * (dim / 64));
  t.fp4.resize(static_cast<size_t>(rows) * dim / 2);
  t.fp4_scale.resize(static_cast<size_t>(rows) * (dim / grp));
  for (int64_t row = 0; row < rows; ++row)
    for (int g64 = 0; g64 < dim / 64; ++g64) {
      const float mant = key ? 1.0f : 1.0f + static_cast<float>(r.next() % 8) / 8.0f;
      const float base = std::ldexp(mant, static_cast<int>(r.next() % 3) - 5);
      t.i8_scale[static_cast<size_t>(row) * (dim / 64) + g64] = 0.5f * base;
      for (int g = g64 * (64 / grp); g < (g64 + 1) * (64 / grp); ++g) {
        const int k = static_cast<int>(r.next() % 4);
        const float s = std::ldexp(base, k);
        t.fp4_scale[scale_offset(dim, grp, row, g)] =
            static_cast<uint8_t>(scale_byte(key ? onecat::kvq::kFp4E8m0 : onecat::kvq::kFp4E4m3, s));
        for (int i = 0; i < grp; ++i) {
          const uint32_t c = static_cast<uint32_t>(r.next() & 15u);
          const int j = g * grp + i, q = kTwice[c & 7u] << k;
          t.i8[static_cast<size_t>(row) * dim + j] = static_cast<int8_t>((c & 8u) ? -q : q);
          t.fp4[code_offset(dim, grp, row, g) + i / 2] |= static_cast<uint8_t>(c << (4 * (i & 1)));
        }
      }
    }
  return t;
}

/// The twin's rows in the mixed layout: 4-bit groups 0..27, then INT8 group 7 with its FP32 scale.
void mixed_rows(const Twin& t, std::vector<uint8_t>& code, std::vector<uint8_t>& scale) {
  const size_t rows = t.i8.size() / kLatentDim;
  code.resize(rows * kMixedCodeBytes);
  scale.resize(rows * kMixedScaleBytes);
  for (size_t row = 0; row < rows; ++row) {
    uint8_t *c = code.data() + row * kMixedCodeBytes, *s = scale.data() + row * kMixedScaleBytes;
    std::memcpy(c, t.fp4.data() + row * kLatentCodeBytes, kMixedFp4CodeBytes);
    std::memcpy(c + kMixedFp4CodeBytes, t.i8.data() + row * kLatentDim + kRopeFirst, kRopeDim);
    std::memcpy(s, t.fp4_scale.data() + row * kLatentScaleBytes, kMixedFp4ScaleBytes);
    std::memcpy(s + kMixedFp4ScaleBytes, t.i8_scale.data() + row * 8 + 7, 4);
  }
}

std::vector<__half> random_half(Rng& r, size_t n, double gain) {
  std::vector<uint16_t> h(n);
  for (auto& v : h) v = f2h(static_cast<float>(r.gauss() * gain));
  std::vector<__half> out(n);
  std::memcpy(out.data(), h.data(), n * 2);
  return out;
}

template <typename T>
bool same_bits(const std::vector<T>& a, const std::vector<T>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

// ---- attention ----

void test_attention(OnecatSession sess, OnecatStream st, Rng& r, int toks, int ratio, int dcp, int rank,
                    bool split, bool one_group) {
  constexpr int kSeqs = 2, kMaxBlk = 128;
  const int per = kBs / ratio, blocks = kSeqs * kMaxBlk, last = kMaxBlk * kBs - 1;
  const int groups = one_group ? 1 : dcp;
  const Twin tw = make_twin(r, static_cast<int64_t>(blocks) * per, kLatentDim, kLatentGroup);
  const auto table = permutation(r, blocks);
  std::vector<int32_t> t2s(toks), pos(toks), qstart = {0, toks / 2, toks}, slots = {1, 0}, topk(static_cast<size_t>(toks) * kTopk);
  for (int t = 0; t < toks; ++t) {
    t2s[t] = t < toks / 2 ? 0 : 1;
    pos[t] = last - (toks - 1 - t) % 100;
    for (int k = 0; k < kTopk; ++k)
      topk[static_cast<size_t>(t) * kTopk + k] = k % 31 == 30 ? -1 : static_cast<int32_t>(r.next() % static_cast<uint64_t>((pos[t] + 1) / ratio));
  }
  Buf<__half> q(random_half(r, static_cast<size_t>(groups) * toks * 16 * kLatentDim, 1.0));
  Buf<__half> ring(random_half(r, static_cast<size_t>(2) * kRing * kLatentDim, 0.5));
  Buf<int32_t> dt(table), ds(t2s), dq(qstart), dl(slots), dp(pos), dk(topk);
  Buf<int8_t> i8(tw.i8);
  Buf<float> i8s(tw.i8_scale);
  std::vector<uint8_t> mc, ms;
  mixed_rows(tw, mc, ms);
  Buf<uint8_t> f4(tw.fp4), f4s(tw.fp4_scale), mx(mc), mxs(ms);
  const size_t ws_bytes = 64ull << 20, o_n = static_cast<size_t>(groups) * toks * 16 * kLatentDim, l_n = static_cast<size_t>(groups) * toks * 16;
  Buf<uint8_t> ws(ws_bytes);
  static const int32_t kFormat[3] = {ONECAT_MLA_KV_INT8_G64, ONECAT_MLA_KV_FP4_E4M3_G16, ONECAT_MLA_KV_FP4_ROPE_INT8};
  const void* const codes[3] = {i8.p, f4.p, mx.p};
  const float* const scales[3] = {i8s.p, reinterpret_cast<const float*>(f4s.p), reinterpret_cast<const float*>(mxs.p)};
  std::vector<__half> o[3];
  std::vector<float> l[3];
  for (int fmt = 0; fmt < 3; ++fmt) {
    // The kernels address group g at g * peer_stride_bytes from both output pointers.
    const size_t o_bytes = static_cast<size_t>(toks) * 16 * kLatentDim * 2, l_bytes = static_cast<size_t>(toks) * 16 * 4;
    Buf<uint8_t> out((o_bytes + l_bytes) * groups);
    OnecatMlaDcpInt8AttnDesc d{};
    d.q_fp16 = q.p; d.win_ring_fp16 = ring.p;
    d.comp_cache_i8 = codes[fmt];
    d.comp_scales_fp32 = scales[fmt];
    d.block_table = dt.p; d.token_to_seq = ds.p; d.query_start_loc = dq.p; d.state_slots = dl.p;
    d.positions = dp.p; d.topk_indices = dk.p;
    d.out_local_fp16 = out.p; d.lse_local_fp32 = reinterpret_cast<float*>(out.p + o_bytes);
    d.workspace = split ? ws.p : nullptr; d.workspace_bytes = split ? ws_bytes : 0;
    d.peer_stride_bytes = static_cast<int64_t>(o_bytes + l_bytes);
    d.num_tokens = toks; d.local_q_heads = 16; d.head_dim = kLatentDim; d.max_blocks_per_seq = kMaxBlk;
    d.block_size = kBs; d.ratio = ratio; d.window_size = kWin; d.win_ring_len = kRing; d.topk = kTopk;
    d.dcp_size = dcp; d.dcp_rank = rank; d.virtual_dummy_block = -2; d.phys_dummy_block = -2;
    d.softmax_scale = 1.0f / std::sqrt(512.0f);
    d.kv_format = kFormat[fmt];
    OK(one_group ? onecat_attn_mla_dcp_int8_one_group(sess, &d, st) : onecat_attn_mla_dcp_int8(sess, &d, st));
    const auto h = out.host();
    o[fmt].resize(o_n);
    l[fmt].resize(l_n);
    for (int g = 0; g < groups; ++g) {
      const uint8_t* slot = h.data() + (o_bytes + l_bytes) * g;
      std::memcpy(o[fmt].data() + o_n / groups * g, slot, o_bytes);
      std::memcpy(l[fmt].data() + l_n / groups * g, slot + o_bytes, l_bytes);
    }
  }
  bool finite = true;
  for (float v : l[0]) finite = finite && std::isfinite(v) && v > -1e20f;  // the reference saw keys
  for (int fmt = 1; fmt < 3; ++fmt) {
    char what[128];
    std::snprintf(what, sizeof what, "attn %s %s toks %d ratio %d dcp %d rank %d split %d", format_name(kFormat[fmt]),
                  one_group ? "one-group" : "groups", toks, ratio, dcp, rank, split);
    verdict(what, finite && same_bits(o[0], o[fmt]) && same_bits(l[0], l[fmt]));
  }
}

// ---- index scorers ----

void test_index(OnecatSession sess, OnecatStream st, Rng& r, int rows, int ratio, int dcp, int rank, bool blk_max, bool mode_b) {
  constexpr int kSeqs = 2, kMaxBlk = 256, kCand = 512;
  const int page = kBs / ratio, blocks = kSeqs * kMaxBlk, max_comp = kMaxBlk * page;
  const int stride = mode_b ? kCand * 8 : (max_comp + 127) / 128 * 128;
  const Twin tw = make_twin(r, static_cast<int64_t>(blocks) * page, kKeyDim, kKeyGroup);
  const auto table = permutation(r, blocks);
  std::vector<int32_t> t2s(rows), pos(rows), cand(static_cast<size_t>(rows) * kCand);
  for (int t = 0; t < rows; ++t) {
    t2s[t] = t < rows / 2 ? 0 : 1;
    pos[t] = kMaxBlk * kBs - 1 - (rows - 1 - t);
    for (int k = 0; k < kCand; ++k) cand[static_cast<size_t>(t) * kCand + k] = k % 19 == 18 ? -1 : static_cast<int32_t>(r.next() % static_cast<uint64_t>(max_comp / 8));
  }
  std::vector<float> qw(static_cast<size_t>(rows) * kIdxHeads);
  for (auto& w : qw) w = static_cast<float>(r.uni());
  Buf<__half> q(random_half(r, static_cast<size_t>(rows) * kIdxHeads * kKeyDim, 1.0));
  Buf<float> dqw(qw), i8s(tw.i8_scale);
  Buf<int32_t> dt(table), ds(t2s), dp(pos), dc(cand);
  Buf<int8_t> i8(tw.i8);
  Buf<uint8_t> f4(tw.fp4), f4s(tw.fp4_scale);
  std::vector<__half> sc[2], bm[2];
  for (int fmt = 0; fmt < 2; ++fmt) {
    Buf<__half> out(static_cast<size_t>(rows) * stride), blk(static_cast<size_t>(rows) * (stride / 8));
    Buf<int32_t> olb(static_cast<size_t>(kSeqs) * kMaxBlk), ocnt(kSeqs);
    OnecatMlaIndexInt8Desc d{};
    d.q_idx_fp16 = q.p; d.k_idx_cache_i8 = fmt ? static_cast<const void*>(f4.p) : i8.p;
    d.k_idx_scales_fp32 = fmt ? reinterpret_cast<const float*>(f4s.p) : i8s.p;
    d.q_weights_fp32 = dqw.p; d.block_table = dt.p; d.token_to_seq = ds.p; d.positions = dp.p;
    d.cand_blocks = mode_b ? dc.p : nullptr; d.out_scores_fp16 = out.p; d.out_blk_max_fp16 = blk_max ? blk.p : nullptr;
    d.out_owned_lb = olb.p; d.out_owned_counts = ocnt.p; d.num_seqs = kSeqs; d.num_rows = rows; d.idx_heads = kIdxHeads;
    d.page_size_comp = page; d.max_blocks_per_seq = kMaxBlk; d.max_owned_blocks = kMaxBlk; d.ratio = ratio; d.max_comp_len = max_comp;
    d.score_stride = stride; d.num_cand_blocks = mode_b ? kCand : 0; d.dcp_size = dcp; d.dcp_rank = rank;
    d.virtual_dummy_block = blocks * dcp; d.phys_dummy_block = blocks;
    d.kv_format = fmt ? ONECAT_MLA_KV_FP4_E8M0_G32 : ONECAT_MLA_KV_INT8_G64;
    OK(onecat_attn_mla_index_score_int8_dcp(sess, &d, st));
    sc[fmt] = out.host();
    bm[fmt] = blk.host();
  }
  size_t live = 0;
  for (const __half& h : sc[0]) live += __half2float(h) > 0.0f;
  char what[128];
  std::snprintf(what, sizeof what, "index mode %c rows %d ratio %d dcp %d rank %d blk_max %d (%zu positive scores)", mode_b ? 'B' : 'A', rows, ratio, dcp, rank, blk_max, live);
  verdict(what, live > 0 && same_bits(sc[0], sc[1]) && same_bits(bm[0], bm[1]));
}

}  // namespace

int main(int argc, char** argv) {
  int device = 0;
  uint64_t seed = 89;
  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string k = argv[i];
    if (k == "--device") device = std::atoi(argv[i + 1]);
    else if (k == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
    else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
  }
  OnecatSession sess = nullptr;
  OK(onecat_session_create(device, &sess));
  const OnecatStream st = onecat_session_compute_stream(sess);
  Rng r{seed};
  for (int ratio : {1, 2})
    for (int dcp : {1, 2, 4})
      for (int rank = 0; rank < dcp; ++rank) {
        for (int32_t f : {ONECAT_MLA_KV_FP4_E4M3_G16, ONECAT_MLA_KV_FP4_ROPE_INT8, ONECAT_MLA_KV_FP4_E8M0_G32})
          test_write(st, r, f, ratio, dcp, rank);
        for (int toks : {2, 8, 24, 70}) test_attention(sess, st, r, toks, ratio, dcp, rank, true, false);
        for (int toks : {8, 32}) test_attention(sess, st, r, toks, ratio, dcp, rank, false, false);
        if (dcp == 4) test_attention(sess, st, r, 32, ratio, dcp, rank, false, true);
        for (int rows : {2, 8, 70}) {
          test_index(sess, st, r, rows, ratio, dcp, rank, false, false);
          test_index(sess, st, r, rows, ratio, dcp, rank, true, false);
          test_index(sess, st, r, rows, ratio, dcp, rank, false, true);
        }
      }
  onecat_session_destroy(sess);
  std::printf("%s test_mla_kv_fp4: %d failed\n", g_fail ? "FAIL" : "PASS", g_fail);
  return g_fail ? 1 : 0;
}
