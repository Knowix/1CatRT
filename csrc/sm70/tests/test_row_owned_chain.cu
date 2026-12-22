// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU byte check of the row-owned transports (comm/nvlink_row_owned.cu) BETWEEN the flat collectives of the same
// group. All of them share stage buffers, ready flags and the generation counter, so a wrong rule for when a stage slot may
// be written again shows only in a chain. Host-mapped memory only, no card-to-card copies. NOT a CTest: run it only under
// the lab GPU lock, with the pre-flight and the AER watch.
//
// usage: test_row_owned_chain ROUNDS ONCE [NEG] [MAXSEC]
//   ROUNDS one round = 122 calls launched back to back, no host wait between them: every ordered pair of the eleven kinds
//          below once, plus one call, so the next round starts on the other stage slot (133 generations: the large
//          all_gather takes two). The row count goes through 512, 496, ..., 400. Half of the row-owned calls leave out rows at
//          the start of the step. In odd rounds a random card is held up before some of the calls.
//   ONCE   1 = ONECAT_FLAT_ONCE for the flat sums and all gathers
//   NEG    1 = control, one round: rank 1 changes one input byte of one reduce_scatter_rows and of one
//          all_gather_rows (no rows left out). Exactly those two calls must be reported.
//   MAXSEC stop after the round that passes this time (default 60)
// Checks, after the round, all bytes: every call against values computed on the card from the four generated inputs
// (sums: 0 + r0 + r1 + r2 + r3 in FP32; FP16: r0 unpacked, the others added, one rounding); and each reduce_scatter_rows
// also directly against the all_reduce with the same inputs. Bytes outside a call's rows must keep their fill value.
// The generation counter is copied after every call: the run fails if a kind, or a pair, did not meet both stage slots.
// exit: 0 ok, 2 bad args, 3 CUDA / API error, 4 path not available, 5 wrong data, 6 pairs not covered, 7 control not as
//       expected, 9 new uncorrectable AER
#include "comm/nvlink_comm_common.cuh"
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "row_owned_layout.h"
#include "runtime/internal.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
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

constexpr int W = 4, H = 5120, kSlice = 128, kMaxRows = 512;
constexpr size_t kCapRow = 3u * H * 2u;  // one drafter capture row
enum Kind { kSum16, kSum32, kSmallSum, kGather, kSmallGather, kBigGather, kA2a, kOwn16, kOwn32, kRows, kCapture, kKinds };
const char* const kName[kKinds] = {"all_reduce fp16", "all_reduce fp32", "all_reduce small", "all_gather 1 MB",
                                   "all_gather 25,600 B", "all_gather 6,553,600 B", "all_to_all 1,638,400 B", "reduce_scatter_rows fp16",
                                   "reduce_scatter_rows fp32", "all_gather_rows block_in", "all_gather_rows capture"};
constexpr size_t kGatherBytes = 1u << 20, kSmallBytes = 25600, kBigBytes = 6553600, kA2aBytes = 1638400;
constexpr int kCalls = kKinds * kKinds + 1;

// An order in which every ordered pair of kinds (a kind after itself included) comes exactly once: an Euler circuit over
// the kinds. The first call is repeated at the end, so one more call shifts the stage slots of the next round.
std::vector<int> pair_order(uint32_t seed) {
  std::mt19937 g(seed);
  std::array<std::vector<int>, kKinds> next;
  for (auto& v : next) {
    for (int k = 0; k < kKinds; ++k) v.push_back(k);
    std::shuffle(v.begin(), v.end(), g);
  }
  std::vector<int> stack{0}, out;
  while (!stack.empty()) {
    auto& v = next[static_cast<size_t>(stack.back())];
    if (v.empty()) {
      out.push_back(stack.back());
      stack.pop_back();
    } else {
      stack.push_back(v.back());
      v.pop_back();
    }
  }
  std::reverse(out.begin(), out.end());
  return out;
}

__host__ __device__ uint32_t mix(uint32_t h) {
  h ^= h >> 16; h *= 0x7feb352du; h ^= h >> 15; h *= 0x846ca68bu; h ^= h >> 16;
  return h;
}
__host__ __device__ uint32_t seed_of(uint32_t base, int from, int to) { return mix(base * 64u + static_cast<uint32_t>(from * 4 + to) + 0x51u); }
// Word i of an input. type 0: any bytes, 1: two FP16 below 4,096, 2: one FP32, 3: a small whole number as FP32 (its sums are
// exact in any order: the small all_reduce adds in another order), 4: the fill value.
constexpr uint32_t kFill = 0xA5A5A5A5u;
__device__ uint32_t word(size_t i, uint32_t s, int type) {
  if (type == 4) return kFill;
  uint32_t h = mix(static_cast<uint32_t>(i) * 0x9E3779B1u ^ s);
  if (type == 1) {
    if (((h >> 10) & 31u) > 25u) h &= 0xFFFFE3FFu;
    if (((h >> 26) & 31u) > 25u) h &= 0xE3FFFFFFu;
  } else if (type == 2) {
    h = __float_as_uint(ldexpf(static_cast<float>(h & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f, static_cast<int>(h >> 28) - 11));
  } else if (type == 3) {
    h = __float_as_uint(static_cast<float>(static_cast<int>(h & 0xFFFFu) - 32768));
  }
  return h;
}
__global__ void gen_k(uint32_t* p, size_t first, size_t words, uint32_t s, int type) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < words; i += static_cast<size_t>(gridDim.x) * 256)
    p[i] = word(first + i, s, type);
}
__device__ uint32_t sum_word(size_t i, uint32_t base, int type) {
  uint32_t v[W];
  for (int r = 0; r < W; ++r) v[r] = word(i, seed_of(base, r, 0), type);
  if (type != 1) {
    float a = 0.0f;
    for (uint32_t x : v) a += __uint_as_float(x);
    return __float_as_uint(a);
  }
  uint32_t out = 0;
  for (int half = 0; half < 2; ++half) {
    float a = 0.0f;
    for (int r = 0; r < W; ++r) {
      __half h;
      *reinterpret_cast<uint16_t*>(&h) = static_cast<uint16_t>(v[r] >> (16 * half));
      a = r == 0 ? __half2float(h) : a + __half2float(h);
    }
    const __half h = __float2half_rn(a);
    out |= static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&h)) << (16 * half);
  }
  return out;
}
// p[0, words) against the sum (sum = true) or the generated input; `first` = index of p[0] in the whole input.
__global__ void check_k(const uint32_t* p, size_t first, size_t words, uint32_t s, int type, bool sum, unsigned long long* bad) {
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < words; i += static_cast<size_t>(gridDim.x) * 256)
    if (p[i] != (sum ? sum_word(first + i, s, type) : word(first + i, s, type))) atomicAdd(bad, 1ull);
}
// Packed rows of card `self` (row_owned_layout.h). Word i belongs to the step's word own_word(i), or to none (-1) when its
// row is not in [first, rows).
struct Own {
  size_t row_words;
  int first, rows, self;
};
__device__ long long own_word(size_t i, const Own& o) {
  const int q = static_cast<int>(i / o.row_words), row = (q / 16 * W + o.self) * 16 + q % 16;
  if (row < o.first || row >= o.rows || ro_layout::pos_dealt(row) != o.self * kSlice + q) return -1;
  return static_cast<long long>(static_cast<size_t>(row) * o.row_words + i % o.row_words);
}
__global__ void gen_own_k(uint32_t* p, Own o, uint32_t s) {
  const size_t n = kSlice * o.row_words;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const long long w = own_word(i, o);
    p[i] = w < 0 ? 0x5A5A5A5Au : word(static_cast<size_t>(w), s, 0);
  }
}
// Packed sums against the computed value and against `whole`, the all_reduce of the same inputs.
__global__ void check_own_k(const uint32_t* p, const uint32_t* whole, Own o, uint32_t s, int type, unsigned long long* bad,
                            unsigned long long* bad_pair) {
  const size_t n = kSlice * o.row_words;
  for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * 256) {
    const long long w = own_word(i, o);
    if (p[i] != (w < 0 ? kFill : sum_word(static_cast<size_t>(w), s, type))) atomicAdd(bad, 1ull);
    if (w >= 0 && p[i] != whole[w]) atomicAdd(bad_pair, 1ull);
  }
}
__global__ void flip_k(uint8_t* p) { *p ^= 0x40u; }
__global__ void hold_k(int us) {
  const long long end = clock64() + 1400ll * us;
  while (clock64() < end) {
  }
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

struct Call {
  int kind;
  uint32_t base;       // seed of its inputs
  size_t in, out;      // byte offsets in the rank's pool; the flat sums work in place in `out`
};
// First row of a row-owned call: 0 in half of the cases, else any multiple of 16 below `rows`. The same on every rank.
int first_row(int round, int call, int rows) {
  const uint32_t x = mix(static_cast<uint32_t>(round) * 1024u + static_cast<uint32_t>(call) + 7u);
  return (x & 1u) ? 0 : static_cast<int>((x >> 8) % static_cast<uint32_t>(rows / 16)) * 16;
}
size_t align(size_t n) { return (n + 4095) / 4096 * 4096; }
}  // namespace

int main(int argc, char** argv) {
  auto arg = [&](int i, int d) { return argc > i ? std::atoi(argv[i]) : d; };
  const int neg = arg(3, 0), rounds = neg ? 1 : arg(1, 0), once = arg(2, -1);
  const double maxsec = arg(4, 60);
  if (rounds <= 0 || once < 0 || once > 1 || neg < 0 || neg > 1) {
    std::fprintf(stderr, "usage: test_row_owned_chain ROUNDS ONCE [NEG] [MAXSEC]\n");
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
  const std::vector<int> order = pair_order(20261221);
  if (order.size() != static_cast<size_t>(kCalls)) return 3;

  // Pool layout at full rows; the j-th own-rows sum takes the inputs of the j-th flat sum of its type.
  std::vector<Call> calls;
  std::vector<int> partner(kCalls, -1), flat[2], own[2];
  size_t pool = 0;
  const size_t n16 = static_cast<size_t>(kMaxRows) * H * 2, n32 = n16 * 2;
  for (int i = 0; i < kCalls; ++i) {
    const int k = order[static_cast<size_t>(i)];
    size_t in = 0, out = 0;
    switch (k) {
      case kSum16: out = n16; break;
      case kSum32: out = n32; break;
      case kOwn16: in = n16; out = n16 / W; break;
      case kOwn32: in = n32; out = n32 / W; break;
      case kRows: in = n16 / W; out = n16; break;
      case kBigGather: in = kBigBytes; out = W * kBigBytes; break;
      case kSmallSum: out = H * 4; break;
      case kGather: in = kGatherBytes; out = W * kGatherBytes; break;
      case kSmallGather: in = kSmallBytes; out = W * kSmallBytes; break;
      case kA2a: in = out = W * kA2aBytes; break;
      default: in = out = kSlice * kCapRow; break;
    }
    Call c{k, static_cast<uint32_t>(i), pool, pool + align(in)};
    pool = c.out + align(out);
    calls.push_back(c);
    if (k == kSum16 || k == kSum32) flat[k == kSum32].push_back(i);
    if (k == kOwn16 || k == kOwn32) own[k == kOwn32].push_back(i);
  }
  for (int t = 0; t < 2; ++t) {
    for (size_t j = 0; j < own[t].size(); ++j) {
      partner[static_cast<size_t>(own[t][j])] = flat[t][j % flat[t].size()];
      calls[static_cast<size_t>(own[t][j])].base = calls[static_cast<size_t>(partner[static_cast<size_t>(own[t][j])])].base;
    }
  }
  const int neg_sum = own[1][own[1].size() / 2];
  const int neg_rows = static_cast<int>(std::find(order.begin() + kCalls / 2, order.end(), static_cast<int>(kRows)) - order.begin());

  std::atomic<int> arrived{0};
  std::atomic<bool> stop{false};
  std::vector<std::atomic<unsigned long long>> bad(kCalls), bad_pair(kCalls);
  std::vector<std::array<long, 2>> kind_slot(kKinds, {0, 0}), pair_slot(kKinds * kKinds, {0, 0});
  std::vector<uint32_t> gens_per_kind(kKinds, 0);
  bool counter_ok = true;
  int done = 0;
  auto worker = [&](int r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    OnecatStream ost = nullptr;
    OK(onecat_stream_create(sess[r], 0, &ost));
    cudaStream_t st = reinterpret_cast<OnecatStreamImpl*>(ost)->stream;
    char* m = nullptr;
    CK(cudaMalloc(&m, pool));
    uint32_t* d_gen = nullptr;
    CK(cudaMalloc(&d_gen, (kCalls + 1) * 4));
    unsigned long long* d_bad = nullptr;
    CK(cudaMalloc(&d_bad, 2 * kCalls * 8));
    const uint32_t* counter = comm[r]->p2p_group->local_gen[r];
    // Load this file's kernels before any peer can spin in a chain.
    cudaFuncAttributes attr{};
    CK(cudaFuncGetAttributes(&attr, gen_k));
    CK(cudaFuncGetAttributes(&attr, check_k));
    CK(cudaFuncGetAttributes(&attr, gen_own_k));
    CK(cudaFuncGetAttributes(&attr, check_own_k));
    CK(cudaFuncGetAttributes(&attr, hold_k));
    CK(cudaFuncGetAttributes(&attr, flip_k));
    int gen = 0;
    auto barrier = [&] {
      const int g = ++gen;
      arrived++;
      while (arrived.load() < g * W) std::this_thread::yield();
    };
    auto words = [](char* p) { return reinterpret_cast<uint32_t*>(p); };
    std::mt19937 skew(99);  // the same on every rank: all agree on who is held up
    const auto t0 = std::chrono::steady_clock::now();
    for (int round = 0; round < rounds; ++round) {
      const int rows = kMaxRows - 16 * (round % 8);
      const size_t b16 = static_cast<size_t>(rows) * H * 2, b32 = b16 * 2;
      // The rows of a row-owned call; a capture is the last 128 rows.
      auto own_of = [&](const Call& c) -> Own {
        const int first = c.kind == kCapture ? rows - kSlice : neg ? 0 : first_row(round, static_cast<int>(&c - calls.data()), rows);
        return {(c.kind == kCapture ? kCapRow : static_cast<size_t>(H) * (c.kind == kOwn32 ? 4 : 2)) / 4, first, rows, r};
      };
      auto gather_bytes = [](int kind) { return kind == kGather ? kGatherBytes : kind == kBigGather ? kBigBytes : kSmallBytes; };
      auto seed = [&](const Call& c, int from, int to) { return seed_of(c.base + static_cast<uint32_t>(round) * 128u, from, to); };
      for (int i = 0; i < kCalls; ++i) {
        const Call& c = calls[static_cast<size_t>(i)];
        char *in = m + c.in, *out = m + c.out;
        auto gen_words = [&](char* p, size_t first, size_t bytes, uint32_t s, int type) {
          if (bytes) gen_k<<<256, 256, 0, st>>>(words(p), first, bytes / 4, s, type);
        };
        switch (c.kind) {
          case kSum16: gen_words(out, 0, b16, seed(c, r, 0), 1); break;
          case kSum32: gen_words(out, 0, b32, seed(c, r, 0), 2); break;
          case kOwn16: case kOwn32:
            CK(cudaMemsetAsync(out, 0xA5, (c.kind == kOwn16 ? n16 : n32) / W, st));
            gen_words(in, 0, c.kind == kOwn16 ? b16 : b32, seed(c, r, 0), c.kind == kOwn16 ? 1 : 2);
            break;
          case kSmallSum: gen_words(out, 0, H * 4, seed(c, r, 0), 3); break;
          case kGather: case kSmallGather: case kBigGather: {
            const size_t n = gather_bytes(c.kind);
            CK(cudaMemsetAsync(out, 0xA5, W * n, st));
            gen_words(in, 0, n, seed(c, r, 0), 0);
            break;
          }
          case kA2a:
            CK(cudaMemsetAsync(out, 0xA5, W * kA2aBytes, st));
            for (int p = 0; p < W; ++p) gen_words(in + static_cast<size_t>(p) * kA2aBytes, 0, kA2aBytes, seed(c, r, p), 0);
            break;
          default: {  // every rank packs its rows of one common buffer
            const Own o = own_of(c);
            CK(cudaMemsetAsync(out, 0xA5, c.kind == kRows ? n16 : kSlice * kCapRow, st));
            gen_own_k<<<256, 256, 0, st>>>(words(in), o, seed(c, 0, 0));
          }
        }
        // Row 300 of the sum (card 2 owns it), packed row 1 = step row 17 of the gather.
        if (neg && r == 1 && (i == neg_sum || i == neg_rows))
          flip_k<<<1, 1, 0, st>>>(reinterpret_cast<uint8_t*>(in) + (i == neg_sum ? static_cast<size_t>(300) * H * 4 + 43
                                                                                  : static_cast<size_t>(1) * H * 2 + 41));
      }
      CK(cudaMemcpyAsync(d_gen, counter, 4, cudaMemcpyDeviceToDevice, st));
      CK(cudaStreamSynchronize(st));
      barrier();
      // The chain: nothing below waits for the GPU.
      for (int i = 0; i < kCalls; ++i) {
        const Call& c = calls[static_cast<size_t>(i)];
        char *in = m + c.in, *out = m + c.out;
        if ((round & 1) != 0) {
          const uint32_t x = skew();
          if (x % 4 == 0 && static_cast<int>((x >> 8) % W) == r) hold_k<<<1, 1, 0, st>>>(static_cast<int>((x >> 16) % 400) + 20);
        }
        switch (c.kind) {
          case kSum16: OK(onecat_comm_all_reduce(comm[r], out, out, b16 / 2, ONECAT_DTYPE_FP16, ost)); break;
          case kSum32: OK(onecat_comm_all_reduce(comm[r], out, out, b32 / 4, ONECAT_DTYPE_FP32, ost)); break;
          case kSmallSum: OK(onecat_comm_all_reduce(comm[r], out, out, H, ONECAT_DTYPE_FP32, ost)); break;
          case kGather: OK(onecat_comm_all_gather(comm[r], in, out, kGatherBytes, ONECAT_DTYPE_UINT8, ost)); break;
          case kSmallGather: OK(onecat_comm_all_gather(comm[r], in, out, kSmallBytes, ONECAT_DTYPE_UINT8, ost)); break;
          case kA2a: OK(onecat_comm_all_to_all(comm[r], in, out, kA2aBytes / 2, ONECAT_DTYPE_FP16, ost)); break;
          case kBigGather: OK(onecat_comm_all_gather(comm[r], in, out, kBigBytes, ONECAT_DTYPE_UINT8, ost)); break;
          case kOwn16: case kOwn32: {
            const Own o = own_of(c);
            const char* from = in + static_cast<size_t>(o.first) * o.row_words * 4;
            const OnecatDtype dt = c.kind == kOwn16 ? ONECAT_DTYPE_FP16 : ONECAT_DTYPE_FP32;
            OK(onecat_comm_reduce_scatter_rows(comm[r], from, out, o.first, rows, H, dt, ost));
            break;
          }
          default: {  // block_in rows go to their place in the step, captured rows to the start of the buffer
            const Own o = own_of(c);
            char* to = out + (c.kind == kRows ? static_cast<size_t>(o.first) * o.row_words * 4 : 0);
            OK(onecat_comm_all_gather_rows(comm[r], in, to, o.first, rows, static_cast<int64_t>(o.row_words) * 4, ost));
          }
        }
        CK(cudaMemcpyAsync(d_gen + i + 1, counter, 4, cudaMemcpyDeviceToDevice, st));
      }
      CK(cudaStreamSynchronize(st));
      barrier();
      CK(cudaMemsetAsync(d_bad, 0, 2 * kCalls * 8, st));
      for (int i = 0; i < kCalls; ++i) {
        const Call& c = calls[static_cast<size_t>(i)];
        char* out = m + c.out;
        auto check = [&](char* p, size_t first, size_t bytes, uint32_t s, int type, bool sum) {
          if (bytes) check_k<<<256, 256, 0, st>>>(words(p), first, bytes / 4, s, type, sum, d_bad + i);
        };
        const uint32_t sums = c.base + static_cast<uint32_t>(round) * 128u;
        switch (c.kind) {
          case kSum16: check(out, 0, b16, sums, 1, true); break;
          case kSum32: check(out, 0, b32, sums, 2, true); break;
          case kSmallSum: check(out, 0, H * 4, sums, 3, true); break;
          case kGather: case kSmallGather: case kBigGather: {
            const size_t n = gather_bytes(c.kind);
            for (int p = 0; p < W; ++p) check(out + static_cast<size_t>(p) * n, 0, n, seed(c, p, 0), 0, false);
            break;
          }
          case kA2a:
            for (int p = 0; p < W; ++p) check(out + static_cast<size_t>(p) * kA2aBytes, 0, kA2aBytes, seed(c, p, r), 0, false);
            break;
          case kOwn16: case kOwn32: {
            const char* whole = m + calls[static_cast<size_t>(partner[static_cast<size_t>(i)])].out;
            check_own_k<<<256, 256, 0, st>>>(words(out), reinterpret_cast<const uint32_t*>(whole), own_of(c), sums,
                                             c.kind == kOwn16 ? 1 : 2, d_bad + i, d_bad + kCalls + i);
            break;
          }
          case kRows: {
            const Own o = own_of(c);
            const size_t row = o.row_words * 4, lo = static_cast<size_t>(o.first) * row, hi = static_cast<size_t>(rows) * row;
            check(out + lo, lo / 4, hi - lo, seed(c, 0, 0), 0, false);
            check(out, 0, lo, 0, 4, false);
            check(out + hi, 0, n16 - hi, 0, 4, false);
            break;
          }
          default: check(out, static_cast<size_t>(rows - kSlice) * kCapRow / 4, kSlice * kCapRow, seed(c, 0, 0), 0, false);
        }
      }
      std::vector<unsigned long long> h(2 * kCalls);
      std::vector<uint32_t> g(kCalls + 1);
      CK(cudaMemcpyAsync(h.data(), d_bad, 2 * kCalls * 8, cudaMemcpyDeviceToHost, st));
      CK(cudaMemcpyAsync(g.data(), d_gen, (kCalls + 1) * 4, cudaMemcpyDeviceToHost, st));
      CK(cudaStreamSynchronize(st));
      for (int i = 0; i < kCalls; ++i) {
        bad[static_cast<size_t>(i)] += h[static_cast<size_t>(i)];
        bad_pair[static_cast<size_t>(i)] += h[static_cast<size_t>(kCalls + i)];
      }
      barrier();
      if (r == 0) {
        // The slot of a call's first generation is (counter before + 1) & 1.
        for (int i = 0; i < kCalls; ++i) {
          const auto k = static_cast<size_t>(order[static_cast<size_t>(i)]);
          const uint32_t before = g[static_cast<size_t>(i)], n = g[static_cast<size_t>(i) + 1] - before;
          const size_t slot = (before + 1u) & 1u;
          counter_ok = counter_ok && n >= 1 && (gens_per_kind[k] == 0 || gens_per_kind[k] == n);
          gens_per_kind[k] = n;
          ++kind_slot[k][slot];
          if (i > 0) ++pair_slot[static_cast<size_t>(order[static_cast<size_t>(i) - 1]) * kKinds + k][slot];
        }
        done = round + 1;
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
  std::printf("# rounds=%d of %d calls_per_round=%d once=%d neg=%d pool_mib=%zu uncorrectable=+%ld\n", done, rounds, kCalls, once,
              neg, pool >> 20, unc);
  std::array<unsigned long long, kKinds> wrong{}, wrong_pair{};
  std::array<int, kKinds> n{};
  bool only_controls = true;
  for (int i = 0; i < kCalls; ++i) {
    const auto k = static_cast<size_t>(order[static_cast<size_t>(i)]);
    const unsigned long long a = bad[static_cast<size_t>(i)], b = bad_pair[static_cast<size_t>(i)];
    wrong[k] += a;
    wrong_pair[k] += b;
    ++n[k];
    only_controls = only_controls && ((i == neg_sum || i == neg_rows) ? a > 0 : a == 0) && ((i == neg_sum) == (b > 0));
    if ((a || b) && !neg)
      std::printf("WRONG call %d %s after %s: %llu words, %llu against the all_reduce\n", i, kName[k],
                  i ? kName[order[static_cast<size_t>(i) - 1]] : "the start", a, b);
  }
  std::printf("#call\tcalls\twrong_words\twrong_against_all_reduce\tgenerations_per_call\tslot0\tslot1\n");
  bool covered = counter_ok, right = true;
  for (size_t k = 0; k < kKinds; ++k) {
    std::printf("%s\t%d\t%llu\t%llu\t%u\t%ld\t%ld\n", kName[k], n[k] * done, wrong[k], wrong_pair[k], gens_per_kind[k],
                kind_slot[k][0], kind_slot[k][1]);
    right = right && wrong[k] == 0 && wrong_pair[k] == 0;
  }
  int both = 0;
  for (const auto& p : pair_slot) both += p[0] > 0 && p[1] > 0;
  covered = covered && both == kKinds * kKinds;
  std::printf("pairs that met both stage slots: %d of %d; counter readable and steady: %s\n", both, kKinds * kKinds,
              counter_ok ? "yes" : "NO");
  int rc = 0;
  if (unc) rc = 9;
  else if (neg) rc = only_controls ? 0 : 7;
  else if (!right) rc = 5;
  else if (!covered || done != rounds) rc = 6;
  std::printf("test_row_owned_chain once=%d%s: %s\n", once, neg ? " control" : "", rc == 0 ? "PASS" : "FAIL");
  std::fflush(stdout);
  _exit(rc);
}
