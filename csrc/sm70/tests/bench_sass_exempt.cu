// SPDX-License-Identifier: Apache-2.0
// Times the kernels that `onecat-sass exempt` patches by the paper's rule: the D=256 paged prefill
// (96 x 32 tiles, 384 threads, one CTA per SM, two barriers per KV tile), for all three KV codecs.
// Not a CTest: needs one GPU and the lab lock. Run it once against each library with LD_LIBRARY_PATH;
// the printed output hash must match bit for bit (see docs/design/sm70-sass-exempt.md).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "onecat/ops_attention.h"
#include "onecat/runtime.h"

#define CHECK(expr)                                                     \
  do {                                                                  \
    if (static_cast<int>(expr) != 0) {                                  \
      std::fprintf(stderr, "%s:%d %s failed: %s\n", __FILE__, __LINE__, \
                   #expr, onecat_last_error());                         \
      std::exit(2);                                                     \
    }                                                                   \
  } while (0)

template <typename T>
static T* upload(const std::vector<T>& h) {
  T* d;
  CHECK(cudaMalloc(&d, h.size() * sizeof(T)));
  CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char** argv) {
  const int samples = argc > 1 ? std::atoi(argv[1]) : 7, iters = argc > 2 ? std::atoi(argv[2]) : 20;
  constexpr int kHeads = 8, kDim = 256, kPage = 16;
  OnecatSession sess = nullptr;
  CHECK(onecat_session_create(0, &sess));
  OnecatStream st = onecat_session_compute_stream(sess);
  OnecatEvent a = nullptr, b = nullptr;
  CHECK(onecat_event_create(sess, true, &a));
  CHECK(onecat_event_create(sess, true, &b));
  const char* names[] = {"fp16", "int8", "fp8"};
  const OnecatKvCodec codecs[] = {ONECAT_KV_FP16, ONECAT_KV_INT8_PER_TOKEN_HEAD, ONECAT_KV_FP8_E4M3};
  struct Shape { int q, kv, kv_heads; };
  for (const Shape s : {Shape{512, 4096, 1}, Shape{2048, 8192, 1}, Shape{960, 960, 4}}) {
    for (int c = 0; c < 3; ++c) {
      std::mt19937 rng(7 + c);
      std::uniform_real_distribution<float> unit(-0.6f, 0.6f);
      const int pages = (s.kv + kPage - 1) / kPage;
      const size_t tokheads = static_cast<size_t>(pages) * kPage * s.kv_heads, elems = tokheads * kDim;
      const size_t outs = static_cast<size_t>(s.q) * kHeads * kDim;
      std::vector<__half> q(outs), k(elems), v(elems);
      std::vector<uint8_t> k8(elems), v8(elems);
      for (auto& x : q) x = __float2half(unit(rng));
      for (size_t i = 0; i < elems; ++i) {
        k[i] = __float2half(unit(rng));
        v[i] = __float2half(unit(rng));
        // Any INT8 is valid. FP8 E4M3 keeps the exponent below the NaN code.
        const uint32_t r = rng();
        k8[i] = static_cast<uint8_t>(c == 2 ? r & 0xbf : r);
        v8[i] = static_cast<uint8_t>((c == 2 ? r & 0xbf00 : r) >> 8);
      }
      std::vector<int32_t> table(pages);
      for (int i = 0; i < pages; ++i) table[i] = i;
      std::shuffle(table.begin(), table.end(), rng);
      OnecatPagedAttnDesc d{};
      d.q = upload(q);
      d.k_cache = c == 0 ? static_cast<void*>(upload(k)) : upload(k8);
      d.v_cache = c == 0 ? static_cast<void*>(upload(v)) : upload(v8);
      d.k_scales = upload(std::vector<float>(tokheads, 0.004f));
      d.v_scales = upload(std::vector<float>(tokheads, 0.004f));
      d.block_table = upload(table);
      d.seq_lens = upload(std::vector<int32_t>{s.kv});
      d.query_start_loc = upload(std::vector<int32_t>{0, s.q});
      __half* out = upload(std::vector<__half>(outs));
      d.output = out;
      d.num_seqs = 1;  // No workspace: keeps the call off the two workspace-based prefill routes.
      d.num_tokens = d.max_q_len = s.q;
      d.max_kv_len = s.kv;
      d.max_blocks_per_seq = pages;
      d.num_q_heads = kHeads;
      d.num_kv_heads = s.kv_heads;
      d.head_dim = kDim;
      d.block_size = kPage;
      d.softmax_scale = 1.f / 16.f;
      d.kv_codec = codecs[c];
      d.is_causal = true;
      std::vector<float> us;
      for (int r = -1; r < samples; ++r) {
        CHECK(onecat_event_record(a, st));
        for (int i = 0; i < iters; ++i) CHECK(onecat_paged_attention(sess, &d, st));
        CHECK(onecat_event_record(b, st));
        CHECK(onecat_event_sync(b));
        float t = 0;
        CHECK(onecat_event_elapsed_us(a, b, &t));
        if (r >= 0) us.push_back(t / iters);  // round -1 is warmup
      }
      std::sort(us.begin(), us.end());
      std::vector<__half> host(outs);
      CHECK(cudaMemcpy(host.data(), out, outs * sizeof(__half), cudaMemcpyDeviceToHost));
      uint64_t hash = 1469598103934665603ull;
      size_t bad = 0;
      for (const __half h : host) {
        uint16_t u;
        __builtin_memcpy(&u, &h, sizeof u);
        hash = (hash ^ u) * 1099511628211ull;
        bad += (u & 0x7c00) == 0x7c00;
      }
      std::printf("[BENCH] prefill_d256_bm96 %-4s q=%d kv=%d kvh=%d median %.2f us min %.2f max %.2f n=%d hash %016llx nonfinite %zu\n",
                  names[c], s.q, s.kv, s.kv_heads, us[us.size() / 2], us.front(), us.back(), samples,
                  static_cast<unsigned long long>(hash), bad);
      for (const void* p : {d.q, d.k_cache, d.v_cache, d.k_scales, d.v_scales, static_cast<const void*>(d.block_table),
                            static_cast<const void*>(d.seq_lens), static_cast<const void*>(d.query_start_loc),
                            static_cast<const void*>(out)})
        CHECK(cudaFree(const_cast<void*>(p)));
    }
  }
  onecat_event_destroy(a);
  onecat_event_destroy(b);
  onecat_session_destroy(sess);
  return 0;
}
