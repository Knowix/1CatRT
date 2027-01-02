// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Host-staged prefill collectives (ONECAT_HOST_REDUCE, comm/host_reduce.cpp, comm/host_gather.cpp).
//   1. The AVX2 sums against plain scalar code, bit for bit, subnormals, -0 and infinities included (no GPU).
//   2. On a host-mapped group of 4 or 2 GPUs: every byte of the CPU-assisted path against the flat kernels,
//      FP16 and FP32, in place and not, back to back calls, and the time of both. Then the AllGather beside
//      AllReduce calls against the flat AllGather. Skipped without such GPUs.
#include "comm/host_reduce.hpp"
#include "onecat/comm.h"
#include "onecat/runtime.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace onecat::comm {
long long host_reduce_calls(OnecatComm comm);
}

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
#define CHECK_TRUE(cond, msg)                                                                      \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                       \
      return false;                                                                                \
    }                                                                                              \
  } while (0)

using Bytes = std::vector<uint8_t>;

// Random values that are never NaN. FP16: every exponent below `max_exp`, subnormals and zeros of both signs.
Bytes random_values(OnecatDtype dtype, size_t n, uint32_t seed, uint32_t max_exp) {
  std::mt19937 rng(seed);
  Bytes out(n * (dtype == ONECAT_DTYPE_FP16 ? 2 : 4));
  for (size_t i = 0; i < n; ++i) {
    const uint32_t a = rng();
    if (dtype == ONECAT_DTYPE_FP16) {
      uint16_t v = static_cast<uint16_t>((a & 0x83FFu) | (((a >> 16) % max_exp) << 10));
      if ((a >> 27) == 0u) v &= 0x8000u;
      std::memcpy(&out[i * 2], &v, 2);
    } else {
      uint32_t v = (a & 0x807FFFFFu) | ((100u + rng() % 50u) << 23);
      if ((rng() & 31u) == 0u) v &= 0x80000000u;
      std::memcpy(&out[i * 4], &v, 4);
    }
  }
  return out;
}

bool test_sums(int w, OnecatDtype dtype) {
  const auto sum = onecat::comm::host_sum(w, dtype);
  if (sum == nullptr) {
    std::printf("[SKIP] no AVX2 + F16C\n");
    return true;
  }
  const size_t n = 1u << 18;
  std::vector<Bytes> in;
  const void* ptr[4] = {};
  for (int r = 0; r < w; ++r) in.push_back(random_values(dtype, n, 17u + r, 31u));  // sums reach infinity
  for (int r = 0; r < w; ++r) ptr[r] = in[r].data();
  Bytes got(in[0].size());
  sum(ptr, got.data(), n);
  size_t bad = 0, subnormal = 0, infinite = 0;
  for (size_t i = 0; i < n; ++i) {
    if (dtype == ONECAT_DTYPE_FP16) {
      _Float16 x;
      std::memcpy(&x, &in[0][i * 2], 2);
      volatile float s = static_cast<float>(x);
      for (int r = 1; r < w; ++r) {
        std::memcpy(&x, &in[r][i * 2], 2);
        s = s + static_cast<float>(x);
      }
      x = static_cast<_Float16>(static_cast<float>(s));
      uint16_t bits = 0;
      std::memcpy(&bits, &x, 2);
      subnormal += (bits & 0x7C00u) == 0u && (bits & 0x3FFu) != 0u;
      infinite += (bits & 0x7FFFu) == 0x7C00u;
      bad += std::memcmp(&bits, &got[i * 2], 2) != 0;
    } else {
      volatile float s = 0.0f;
      for (int r = 0; r < w; ++r) {
        float x = 0.0f;
        std::memcpy(&x, &in[r][i * 4], 4);
        s = s + x;
      }
      const float f = s;
      bad += std::memcmp(&f, &got[i * 4], 4) != 0;
    }
  }
  std::printf("[sum] W=%d %s: %zu of %zu values differ (%zu subnormal, %zu infinite sums)\n", w,
              dtype == ONECAT_DTYPE_FP16 ? "FP16" : "FP32", bad, n, subnormal, infinite);
  CHECK_TRUE(bad == 0, "CPU sum differs from the scalar sum");
  CHECK_TRUE(dtype != ONECAT_DTYPE_FP16 || (subnormal > 0 && infinite > 0), "inputs missed a class of values");
  return true;
}

struct Group {
  int w = 0;
  OnecatSession sess[4] = {};
  OnecatComm flat[4] = {}, host[4] = {};
  void* buf[4] = {};
  ~Group() {
    for (int r = 0; r < w; ++r) {
      if (buf[r]) onecat_vram_free(sess[r], buf[r]);
      if (flat[r]) onecat_comm_destroy(flat[r]);
      if (host[r]) onecat_comm_destroy(host[r]);
    }
    for (int r = 0; r < w; ++r) {
      if (sess[r]) onecat_session_destroy(sess[r]);
    }
  }
};

// `rounds` calls back to back on both paths from the same inputs, each call on the output of the one before
// (in place) or always from the input. Compares the last output of every rank.
bool compare(Group& g, OnecatDtype dtype, size_t count, bool in_place, int rounds) {
  const size_t bytes = count * (dtype == ONECAT_DTYPE_FP16 ? 2 : 4);
  std::vector<Bytes> want(g.w), got(g.w);
  double ms[2] = {};
  for (int path = 0; path < 2; ++path) {
    OnecatComm* comms = path == 0 ? g.flat : g.host;
    const long long before = onecat::comm::host_reduce_calls(g.host[0]);
    for (int r = 0; r < g.w; ++r) {
      const Bytes in = random_values(dtype, count, 1000u + r, 20u);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_h2d_async(g.buf[r], in.data(), bytes, s));
      CHECK_OK(onecat_stream_sync(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) {
      for (int r = 0; r < g.w; ++r) {
        auto* p = static_cast<uint8_t*>(g.buf[r]);
        CHECK_OK(onecat_comm_all_reduce(comms[r], p, in_place ? p : p + bytes, count, dtype,
                                        onecat_session_compute_stream(g.sess[r])));
      }
    }
    for (int r = 0; r < g.w; ++r) CHECK_OK(onecat_stream_sync(onecat_session_compute_stream(g.sess[r])));
    ms[path] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    for (int r = 0; r < g.w; ++r) {
      Bytes& out = path == 0 ? want[r] : got[r];
      out.resize(bytes);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), static_cast<uint8_t*>(g.buf[r]) + (in_place ? 0 : bytes), bytes, s));
      CHECK_OK(onecat_stream_sync(s));
    }
    const long long took = onecat::comm::host_reduce_calls(g.host[0]) - before;
    CHECK_TRUE(took == (path == 0 ? 0 : rounds), "a call took the wrong path");
  }
  size_t bad = 0;
  for (int r = 0; r < g.w; ++r) {
    for (size_t i = 0; i < bytes; ++i) bad += want[r][i] != got[r][i] || want[r][i] != want[0][i];
  }
  std::printf("[gpu] W=%d %s %9zu values%s: %zu bytes differ | flat %.3f ms, CPU sums %.3f ms per call\n", g.w,
              dtype == ONECAT_DTYPE_FP16 ? "FP16" : "FP32", count, in_place ? " in place" : "", bad, ms[0], ms[1]);
  CHECK_TRUE(bad == 0, "CPU-assisted path differs from the flat path");
  return true;
}

// Two halves of a chunk in turn, always one sum beside the other half's next one (begin / finish), against plain calls on
// each half. Prints the time per pair of sums.
bool compare_open(Group& g, OnecatDtype dtype, const size_t (&rows)[2], int rounds) {
  const size_t elem = dtype == ONECAT_DTYPE_FP16 ? 2 : 4, h = 5120u, total = rows[0] + rows[1];
  std::vector<Bytes> out[2] = {std::vector<Bytes>(g.w), std::vector<Bytes>(g.w)};
  double ms = 0;
  for (int path = 0; path < 2; ++path) {
    for (int r = 0; r < g.w; ++r) {
      const Bytes in = random_values(dtype, total * h, 500u + r, 20u);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_h2d_async(g.buf[r], in.data(), in.size(), s));
      CHECK_OK(onecat_stream_sync(s));
    }
    int32_t slot[4][2] = {};
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 2 * rounds + 2; ++i) {
      const int k = i & 1;
      for (int r = 0; r < g.w; ++r) {
        uint8_t* p = static_cast<uint8_t*>(g.buf[r]) + (k == 0 ? 0 : rows[0] * h * elem);
        OnecatStream s = onecat_session_compute_stream(g.sess[r]);
        if (path == 1 && i >= 2) CHECK_OK(onecat_comm_host_reduce_finish(g.host[r], slot[r][k], s));
        if (i >= 2 * rounds) continue;
        if (path == 1) {
          CHECK_OK(onecat_comm_host_reduce_begin(g.host[r], p, p, rows[k] * h, dtype, s, &slot[r][k]));
        } else {
          CHECK_OK(onecat_comm_all_reduce(g.flat[r], p, p, rows[k] * h, dtype, s));
        }
      }
    }
    for (int r = 0; r < g.w; ++r) CHECK_OK(onecat_stream_sync(onecat_session_compute_stream(g.sess[r])));
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    for (int r = 0; r < g.w; ++r) {
      out[path][r].resize(total * h * elem);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_d2h_async(out[path][r].data(), g.buf[r], out[path][r].size(), s));
      CHECK_OK(onecat_stream_sync(s));
    }
  }
  size_t bad = 0;
  for (int r = 0; r < g.w; ++r) {
    for (size_t i = 0; i < out[0][r].size(); ++i) bad += out[0][r][i] != out[1][r][i];
  }
  std::printf("[gpu] two open sums of %zu + %zu rows %s: %zu bytes differ, %.3f ms per pair\n", rows[0], rows[1],
              elem == 2 ? "FP16" : "FP32", bad, ms);
  CHECK_TRUE(bad == 0, "overlapping sums differ from plain calls");
  return true;
}

// Gathers of `slice` bytes, each with `between` all-reduces on the compute stream before its result is read, against
// the flat AllGather of the same input. Buffer: send | recv | recv flat | reduce.
bool compare_gather(Group& g, size_t slice, int between, int rounds) {
  const size_t w = static_cast<size_t>(g.w), reduce = 512u * 5120u;
  auto at = [&](int r, size_t slices) { return static_cast<uint8_t*>(g.buf[r]) + slices * slice; };
  size_t bad = 0;
  double ms = 0;
  for (int i = 0; i < rounds; ++i) {
    for (int r = 0; r < g.w; ++r) {
      const Bytes in = random_values(ONECAT_DTYPE_FP16, slice / 2, 77u * i + r, 31u);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_h2d_async(at(r, 0), in.data(), slice, s));
      CHECK_OK(onecat_stream_sync(s));
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < g.w; ++r) {
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_comm_host_gather_begin(g.host[r], at(r, 0), at(r, 1), slice, s));
    }
    for (int k = 0; k < between; ++k) {
      for (int r = 0; r < g.w; ++r) {
        void* p = at(r, 1 + 2 * w);
        CHECK_OK(onecat_comm_all_reduce(g.host[r], p, p, reduce, ONECAT_DTYPE_FP16,
                                        onecat_session_compute_stream(g.sess[r])));
      }
    }
    for (int r = 0; r < g.w; ++r) {
      CHECK_OK(onecat_comm_host_gather_finish(g.host[r], onecat_session_compute_stream(g.sess[r])));
    }
    for (int r = 0; r < g.w; ++r) CHECK_OK(onecat_stream_sync(onecat_session_compute_stream(g.sess[r])));
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / rounds;
    for (int r = 0; r < g.w; ++r) {
      CHECK_OK(onecat_comm_all_gather(g.flat[r], at(r, 0), at(r, 1 + w), slice / 2, ONECAT_DTYPE_FP16,
                                      onecat_session_compute_stream(g.sess[r])));
    }
    for (int r = 0; r < g.w; ++r) {
      Bytes out(2 * w * slice);
      OnecatStream s = onecat_session_compute_stream(g.sess[r]);
      CHECK_OK(onecat_memcpy_d2h_async(out.data(), at(r, 1), out.size(), s));
      CHECK_OK(onecat_stream_sync(s));
      for (size_t b = 0; b < w * slice; ++b) bad += out[b] != out[b + w * slice];
    }
  }
  std::printf("[gpu] gather of %zu bytes per rank with %d all-reduces beside it: %zu bytes differ, %.3f ms\n", slice,
              between, bad, ms);
  CHECK_TRUE(bad == 0, "the gather beside compute differs from the flat gather");
  return true;
}

bool test_gpus(int w) {
  Group g;
  for (int r = 0; r < w; ++r) {
    CHECK_OK(onecat_session_create(r, &g.sess[r]));
    g.w = r + 1;
  }
  (void)setenv("ONECAT_HOST_REDUCE", "0", 1);
  CHECK_OK(onecat_comm_create_local_p2p(g.sess, w, g.flat));
  const char* chunk = std::getenv("TEST_CHUNK_KIB");
  (void)setenv("ONECAT_HOST_REDUCE", chunk != nullptr ? chunk : "1", 1);
  CHECK_OK(onecat_comm_create_local_p2p(g.sess, w, g.host));
  if (onecat::comm::host_reduce_calls(g.host[0]) < 0) {
    std::printf("[SKIP] the GPUs reach each other directly, CPU sums are off\n");
    return true;
  }
  size_t max_slice = 0;
  CHECK_OK(onecat_comm_host_gather_max_bytes(g.flat[0], &max_slice));
  CHECK_TRUE(max_slice == 0, "the gather is on without the switch");
  const size_t max_count = 4096u * 5120u;  // FP16: five passes through the 8 MiB slots
  for (int r = 0; r < w; ++r) CHECK_OK(onecat_vram_alloc(g.sess[r], 2 * max_count * 2, &g.buf[r]));
  for (const bool in_place : {true, false}) {
    for (const size_t rows : {26u, 64u, 512u, 1000u, 2048u, 4096u}) {
      if (!compare(g, ONECAT_DTYPE_FP16, rows * 5120u, in_place, 20)) return false;
    }
    for (const size_t rows : {26u, 512u, 2048u}) {
      if (!compare(g, ONECAT_DTYPE_FP32, rows * 5120u, in_place, 20)) return false;
    }
    if (!compare(g, ONECAT_DTYPE_FP16, 131080u, in_place, 200)) return false;
  }
  const size_t halves[4][2] = {{240u, 272u}, {240u, 268u}, {272u, 240u}, {1000u, 1000u}};
  for (const auto& rows : halves) {
    if (!compare_open(g, ONECAT_DTYPE_FP16, rows, 20)) return false;
    if (!compare_open(g, ONECAT_DTYPE_FP32, rows, 20)) return false;
  }
  for (const int between : {0, 4}) {
    for (const size_t rows : {64u, 508u, 512u}) {
      if (!compare_gather(g, rows * 12800u, between, 6)) return false;
    }
  }
  return compare(g, ONECAT_DTYPE_FP16, 512u * 5120u, true, 1000);  // wraps the ring of chunks
}

}  // namespace

int main() {
  bool ok = true;
  for (const int w : {2, 4}) {
    for (const OnecatDtype d : {ONECAT_DTYPE_FP16, ONECAT_DTYPE_FP32}) ok = test_sums(w, d) && ok;
  }
  int gpus = 0;
  (void)cudaGetDeviceCount(&gpus);
  if (gpus >= 2) {
    ok = test_gpus(gpus >= 4 ? 4 : 2) && ok;
  } else {
    std::printf("[SKIP] GPU part: %d GPUs\n", gpus);
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
