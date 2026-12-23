// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU check and timing of the row-owned residual transports (comm/nvlink_row_owned.cu) against the flat
// all_reduce. Host-mapped memory only, no card-to-card copies. NOT a CTest: run it only under the lab GPU lock, with the
// pre-flight and the AER watch.
//
// usage: bench_row_owned ROWS ITERS CHECK [ONCE] [NEG] [MAXSEC] [FIRST]
//   ROWS  400..512, a multiple of 16       ITERS rounds; one round = the six calls below on every rank
//   CHECK 1 = fresh inputs every round, every result compared byte for byte; 0 = timing only
//   ONCE  1 = ONECAT_FLAT_ONCE for the flat all_reduce and the gather
//   NEG   1 = control: rank 1 changes one input byte before the row-owned sum (the compare must see it)
//   MAXSEC stop after this many seconds (default 60)
//   FIRST  the row-owned calls take rows [FIRST, ROWS) only, a multiple of 16 (default 0; ONECAT_DSV41_ROW_TAIL)
// Calls, rows x 5,120: flat all_reduce FP16 / FP32 (reference), reduce_scatter_rows FP16 / FP32, all_gather_rows of
// the FP16 rows, all_gather_rows of a drafter capture (the last 128 rows, 30,720 bytes each).
// exit: 0 ok, 2 bad args, 3 CUDA / API error, 4 path not available, 5 wrong data, 7 control not detected, 9 new
//       uncorrectable AER
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "row_owned_layout.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace onecat::comm {  // internal lib1cat_sm70 symbol
bool flat_once_set(OnecatComm comm, bool on);
}

namespace {
#define CK(x)                                                                                 \
  do {                                                                                        \
    cudaError_t e_ = (x);                                                                     \
    if (e_ != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      _exit(3);                                                                               \
    }                                                                                         \
  } while (0)
#define OK(x)                                                                                 \
  do {                                                                                        \
    OnecatStatus s_ = (x);                                                                    \
    if (s_ != ONECAT_OK) {                                                                    \
      std::fprintf(stderr, "onecat status %d at %s:%d: %s\n", static_cast<int>(s_), __FILE__, \
                   __LINE__, onecat_last_error());                                            \
      _exit(3);                                                                               \
    }                                                                                         \
  } while (0)

constexpr int W = 4, H = 5120, kSlice = 128, kMaxRows = 512, kCalls = 6;
constexpr size_t kCapRow = 3u * H * 2u;  // one drafter capture row
const char* const kName[kCalls] = {"flat all_reduce fp16", "flat all_reduce fp32", "sum own rows fp16",
                                   "sum own rows fp32",    "gather rows fp16",     "gather capture"};

__host__ __device__ uint32_t mix(uint32_t h) {
  h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
  return h;
}
__global__ void gen_k(uint32_t* p, size_t words, bool half, uint32_t s) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < words; i += static_cast<size_t>(gridDim.x) * 256) {
    const uint32_t h = mix(static_cast<uint32_t>(i) * 0x9E3779B1u ^ mix(s));
    if (half) {
      // Two finite FP16 values, |x| below 4,096: no overflow in a sum of four.
      uint32_t v = h;
      if (((v >> 10) & 31u) > 25u) v &= 0xFFFFE3FFu;
      if (((v >> 26) & 31u) > 25u) v &= 0xE3FFFFFFu;
      p[i] = v;
    } else {
      const float m = static_cast<float>(h & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f;
      p[i] = __float_as_uint(ldexpf(m, static_cast<int>(h >> 28) - 11));
    }
  }
}
// Rows [first, first + rows) of a step, row `first` at src: copies those of card `self` to their packed place in dst.
__global__ void pack_k(const uint32_t* src, uint32_t* dst, size_t row_words, int first, int rows, int self) {
  const size_t n = row_words * static_cast<size_t>(rows);
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const int q = ro_layout::pos_dealt(first + static_cast<int>(i / row_words));
    if (ro_layout::owner(q) == self) dst[static_cast<size_t>(q % kSlice) * row_words + i % row_words] = src[i];
  }
}
__global__ void diff_k(const uint32_t* a, const uint32_t* b, size_t words, unsigned long long* bad) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < words; i += static_cast<size_t>(gridDim.x) * 256)
    if (a[i] != b[i]) atomicAdd(bad, 1ull);
}

long uncorrectable() {
  long s = 0;
  for (const char* d : {"00:01.3", "02:00.0", "03:00.0", "03:08.0", "04:00.0", "05:00.0", "00:03.1", "08:00.0",
                        "09:00.0", "09:08.0", "0a:00.0", "0b:00.0", "00:03.2", "0c:00.0"}) {
    for (const char* f : {"aer_dev_nonfatal", "aer_dev_fatal"}) {
      std::ifstream in(std::string("/sys/bus/pci/devices/0000:") + d + "/" + f);
      std::string key;
      long v = 0;
      while (in >> key >> v)
        if (key.rfind("TOTAL", 0) == 0) s += v;
    }
  }
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  auto arg = [&](int i, int d) { return argc > i ? std::atoi(argv[i]) : d; };
  const int rows = arg(1, 0), iters = arg(2, 0), check = arg(3, 1), once = arg(4, 0), neg = arg(5, 0),
            first = arg(7, 0);
  const double maxsec = arg(6, 60);
  if (rows <= 3 * kSlice || rows > kMaxRows || rows % 16 || first < 0 || first >= rows || first % 16 || iters <= 0 ||
      (neg && !check)) {
    std::fprintf(stderr, "usage: bench_row_owned ROWS(400..512) ITERS CHECK [ONCE] [NEG] [MAXSEC] [FIRST]\n");
    return 2;
  }
  setenv("ONECAT_PREFILL_COMM", "off", 1);
  setenv("ONECAT_FLAT_ONCE", once ? "1" : "0", 1);
  const long unc0 = uncorrectable();
  OnecatSession sess[W];
  OnecatComm comm[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &sess[r]));
  OK(onecat_comm_create_local_p2p(sess, W, comm));
  for (int r = 0; r < W; ++r) {
    int32_t ready = 0;
    OK(onecat_comm_row_owned_ready(comm[r], &ready));
    if (!ready || onecat::comm::flat_once_set(comm[r], once != 0) != (once != 0)) {
      std::printf("row-owned path not available on rank %d\n", r);
      return 4;
    }
  }
  const size_t n = static_cast<size_t>(rows) * H;
  std::atomic<int> arrived{0};
  std::atomic<bool> stop{false};
  std::atomic<unsigned long long> bad[kCalls] = {};
  std::vector<float> us[W][kCalls];
  int done = 0;
  auto worker = [&](int r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    OnecatStream ost = nullptr;
    OK(onecat_stream_create(sess[r], 0, &ost));
    cudaStream_t st = reinterpret_cast<OnecatStreamImpl*>(ost)->stream;
    // [0] input, [1] flat result or generated rows, [2] row-owned result, [3] expected packed rows
    char* b[4];
    for (char*& p : b) CK(cudaMalloc(&p, static_cast<size_t>(kMaxRows) * H * 4));
    unsigned long long* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 8));
    cudaEvent_t ev[kCalls][2];
    for (auto& e : ev)
      for (cudaEvent_t& x : e) CK(cudaEventCreate(&x));
    auto words = [](char* p) { return reinterpret_cast<uint32_t*>(p); };
    int gen = 0;
    auto barrier = [&] {
      const int g = ++gen;
      arrived++;
      while (arrived.load() < g * W) std::this_thread::yield();
    };
    auto diff = [&](int call, const char* x, const char* y, size_t bytes) {
      if (bytes == 0) return;
      CK(cudaMemsetAsync(d_bad, 0, 8, st));
      diff_k<<<256, 256, 0, st>>>(reinterpret_cast<const uint32_t*>(x), reinterpret_cast<const uint32_t*>(y), bytes / 4,
                                  d_bad);
      unsigned long long h = 0;
      CK(cudaMemcpyAsync(&h, d_bad, 8, cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      bad[call] += h;
    };
    auto timed = [&](int call, auto&& f) {
      CK(cudaStreamSynchronize(st));
      barrier();  // no rank measures the time another rank needs for its checks
      CK(cudaEventRecord(ev[call][0], st));
      f();
      CK(cudaEventRecord(ev[call][1], st));
    };
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it) {
      for (const bool half : {true, false}) {
        const size_t eb = half ? 2 : 4, bytes = n * eb, row = H * eb;
        const OnecatDtype dt = half ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32;
        const int c_flat = half ? 0 : 1, c_sum = half ? 2 : 3;
        const uint32_t seed = static_cast<uint32_t>((check ? it : 0) * 16 + r * 2 + half);
        gen_k<<<256, 256, 0, st>>>(reinterpret_cast<uint32_t*>(b[0]), bytes / 4, half, seed);
        CK(cudaMemcpyAsync(b[1], b[0], bytes, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemsetAsync(b[2], 0xA5, kSlice * row, st));  // packed rows before FIRST must keep it
        if (neg && r == 1) CK(cudaMemsetAsync(b[0] + (first + it % (rows - first)) * row + 41, 0x35, 1, st));
        timed(c_flat, [&] { OK(onecat_comm_all_reduce(comm[r], b[1], b[1], n, dt, ost)); });
        timed(c_sum, [&] { OK(onecat_comm_reduce_scatter_rows(comm[r], b[0] + first * row, b[2], first, rows, H, dt, ost)); });
        if (check) {
          CK(cudaMemsetAsync(b[3], 0xA5, kSlice * row, st));
          pack_k<<<256, 256, 0, st>>>(words(b[1] + first * row), words(b[3]), row / 4, first, rows - first, r);
          diff(c_sum, b[2], b[3], kSlice * row);
        }
      }
      // Gathers: every rank knows all rows (seed without the rank) and packs its own.
      for (const int call : {4, 5}) {
        const int from = call == 4 ? first : rows - kSlice;
        const size_t row = call == 4 ? static_cast<size_t>(H) * 2 : kCapRow, bytes = static_cast<size_t>(rows - from) * row;
        gen_k<<<256, 256, 0, st>>>(words(b[1]), bytes / 4, true, 0x40000000u + (check ? it : 0) * 2 + (call & 1));
        CK(cudaMemsetAsync(b[3], 0x5A, kSlice * row, st));
        pack_k<<<256, 256, 0, st>>>(words(b[1]), words(b[3]), row / 4, from, rows - from, r);
        CK(cudaMemsetAsync(b[2], 0xA5, bytes, st));
        timed(call, [&] { OK(onecat_comm_all_gather_rows(comm[r], b[3], b[2], from, rows, static_cast<int64_t>(row), ost)); });
        if (check) diff(call, b[2], b[1], bytes);
      }
      CK(cudaStreamSynchronize(st));
      for (int c = 0; c < kCalls; ++c) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev[c][0], ev[c][1]));
        us[r][c].push_back(ms * 1000.0f);
      }
      barrier();
      if (r == 0) {
        done = it + 1;
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (el > maxsec || uncorrectable() != unc0) stop = true;
      }
      barrier();
      if (stop) break;
    }
  };
  std::vector<std::thread> th;
  for (int r = 0; r < W; ++r) th.emplace_back(worker, r);
  for (std::thread& t : th) t.join();

  const long unc = uncorrectable() - unc0;
  std::printf("# rows=%d first=%d rounds=%d check=%d once=%d neg=%d uncorrectable=+%ld\n#call\twrong_words\tmedian_us_r0..r3\n", rows,
              first, done, check, once, neg, unc);
  unsigned long long wrong_sum = 0, wrong_gather = 0;
  for (int c = 0; c < kCalls; ++c) {
    (c < 4 ? wrong_sum : wrong_gather) += bad[c].load();
    std::printf("%s\t%llu", kName[c], bad[c].load());
    for (int r = 0; r < W; ++r) {
      auto& v = us[r][c];
      std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
      std::printf("\t%.1f", v[v.size() / 2]);
    }
    std::printf("\n");
  }
  int rc = 0;
  if (unc) rc = 9;
  else if (neg) rc = (wrong_sum && !wrong_gather) ? 0 : 7;
  else if (wrong_sum || wrong_gather) rc = 5;
  std::printf("bench_row_owned: %s\n", rc == 0 ? "PASS" : "FAIL");
  std::fflush(stdout);
  _exit(rc);
}
