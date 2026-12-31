// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU correctness + latency harness for TP4 all_gather / all_to_all on
// PCIe two-switch V100 boxes: flat host-mapped path vs the switch-aware
// pair-first path (cross hop via pinned host RAM or direct cross-switch P2P).
// NOT a CTest. Run it only under the lab GPU lock with the GATE 3 watcher and
// AER snapshots (the m4 run script). Uses the public C ABI plus two internal
// lib1cat_sm70 symbols (the flat bodies, for the byte-exact A/B).
//
// usage: bench_hier_gather MODE KIND BYTES ITERS CHECK NEG [K] [INPLACE] [MAXSEC]
//   MODE    flat | auto | host | p2p | null   (null = timer kernel only)
//   KIND    ag     : every call all_gather, BYTES per rank slice
//           a2a    : every call all_to_all, BYTES per destination slice
//           engine : one DeepSeek V4.1 TP4 decode token per graph (94 calls, K forced
//                    to 94): 38 x (Q all_gather 16,384 + O/LSE all_to_all 16,448),
//                    8 x (indexer Q+W all_gather 2,080 + top-k pairs 4,096) on the index
//                    layers 2/8/14/20/24/28/32/36, 2 x Engram all_gather 12,800 on layers
//                    1 and 14, in layer order (BYTES ignored)
//           mix    : irregular: random collective, random even slice in [2, BYTES]
//                    or one of the engine sizes; use an odd K so the call-counter
//                    parity shifts every replay
//           rows   : the engine plan of one decode / verify step with BYTES = T rows
//                    (1..8): every slice T times the T = 1 size (Q 16,384 T, O/LSE
//                    16,448 T, indexer 2,080 T, top-k 4,096 T, Engram 12,800 T); with
//                    ONECAT_HIER_MULTIROW=on the slices above 20,480 B run chunked
//           cap    : cycles ag 20,480 / ag 20,482 / a2a 20,480 / a2a 20,482 / ag 2,082
//                    with the 2,082 call on a 1-byte offset buffer (BYTES ignored).
//                    Checks hier_gather_call_fits, that the oversized / misaligned
//                    calls return UNSUPPORTED from the pair-first entry point before
//                    any GPU work, and (block-0 counters) that exactly the in-cap
//                    calls took the pair-first path. With ONECAT_HIER_MULTIROW=on the
//                    20,482 calls are multi-row (chunked) calls; the direct refusal
//                    test then uses 131,586 B (above the multi-row ceiling)
//   ITERS   total calls (rounded up to a multiple of K)
//   CHECK   1 = fresh inputs every call; every output byte of every call checked on
//               the device against the generator, and (MODE != flat) the same call
//               run again on the flat path into a second buffer and compared byte by
//               byte (A/B against the host-mapped path); CPU check of the last call
//               of every chunk on all ranks
//           0 = latency only (static inputs, timer kernel after every call)
//   NEG     1 = negative control: rank 1 corrupts one input byte every 64th call (the
//               generator check must report wrong > 0; the flat A/B stays 0)
//           2 = timeout test: rank 3 skips one pair-first call; ranks 0-2 must return
//               within 5 s with the abort word set and only 0xFF outputs, and every
//               later call on every rank must return ONECAT_ERR_ABORTED
//   K       calls per CUDA graph (default 100; engine: 94)
//   INPLACE 1 = all_gather in place (send = recv + rank * S); ignored for a2a
//   MAXSEC  stop after this many seconds of replay (0 = run all ITERS)
// env ONECAT_HIER_MULTIROW=on: passed through to the library (slices of 20,482 ..
//   131,584 B run as <= 7 back-to-back in-cap calls); the route check then expects
//   that many block-0 counter steps per call.
// env M4_BUSY_US=N: co-residency test (160 x 1024-thread spin kernel next to every
//   replay on a second stream of the same card).
// env M4_BUSY_POS=list: busy kernel only on the cards at these pair positions (e.g. "0,2"
//   = one card of each pair, "0,1" = one pair only); default all four.
// env ONECAT_HIER_BIGCHUNK=x2|x4 (with ONECAT_HIER_MULTIROW=on): passed through; the route
//   check then expects the BIGCHUNK launch plan, and the timeout test accepts any slice
//   that runs as one pair-first launch. The route line also prints the re-stamp launches
//   (block-0 counter values 0, 1 mod 16,384) that ran in the timed window + warm-up.
// exit: 0 ok, 4 mode not active, 5 wrong data, 6 timeout/abort, 7 negative control
//       not detected, 9 new uncorrectable AER, 2 bad args, 3 CUDA/API error
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "comm/nvlink_hier_chunk.cuh"

namespace onecat::comm {  // internal lib1cat_sm70 symbols
bool hier_gather_call_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                           int32_t rank, bool all_to_all) noexcept;
OnecatStatus hier_tp4_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
OnecatStatus hier_tp4_all_to_all(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
OnecatStatus p2p_all_gather_flat(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t send_count, OnecatDtype dtype, OnecatStream stream);
OnecatStatus p2p_all_to_all_flat(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_count, OnecatDtype dtype, OnecatStream stream);
long long hier_gather_block0_calls(OnecatComm comm, int cls);
}  // namespace onecat::comm
static const long kCapSlice = 20480;

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

typedef unsigned long long u64;
#define CK(x)                                                                             \
  do {                                                                                    \
    cudaError_t e_ = (x);                                                                 \
    if (e_ != cudaSuccess) {                                                              \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
                   __LINE__);                                                             \
      _exit(3);                                                                           \
    }                                                                                     \
  } while (0)
#define OK(x)                                                                               \
  do {                                                                                      \
    OnecatStatus s_ = (x);                                                                  \
    if (s_ != ONECAT_OK) {                                                                  \
      std::fprintf(stderr, "onecat error %d (%s) at %s:%d\n", (int)s_, onecat_last_error(), \
                   __FILE__, __LINE__);                                                     \
      _exit(3);                                                                             \
    }                                                                                       \
  } while (0)

static const int kTsn = 1 << 20;

__host__ __device__ inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
// Byte b of the slice that rank `src` sends to rank `dst` (all_gather: dst = 0) in call s.
__host__ __device__ inline uint8_t gen_byte(int src, int dst, uint32_t b, uint32_t s) {
  return (uint8_t)mix32(b * 0x9E3779B1u ^ mix32(s * 16u + (uint32_t)(src * 4 + dst) + 0x5151u));
}

struct Call {
  int a2a;    // 0 = all_gather, 1 = all_to_all
  int bytes;  // slice bytes
  int off;    // byte offset of send and recv (1 = misaligned, cap test only)
};

__global__ void gen_k(uint8_t* in, Call c, int r, const unsigned* ctr, int k, int neg) {
  const uint32_t s = *ctr + (unsigned)k;
  const int n = c.a2a ? 4 * c.bytes : c.bytes;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int dst = c.a2a ? i / c.bytes : 0;
    const uint32_t b = (uint32_t)(c.a2a ? i % c.bytes : i);
    uint8_t v = gen_byte(r, dst, b, s);
    if (neg && r == 1 && b == 5u && (s & 63u) == 7u) v ^= 0x40u;
    in[i] = v;
  }
}
// out[i*S + b] must be byte b of what rank i sent to rank r; out2 (if any) must match out.
__global__ void check_k(const uint8_t* out, const uint8_t* out2, Call c, int r,
                        const unsigned* ctr, int k, u64* bad, u64* bad_ab) {
  const uint32_t s = *ctr + (unsigned)k;
  const int n = 4 * c.bytes;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int src = i / c.bytes;
    const uint32_t b = (uint32_t)(i % c.bytes);
    const uint8_t want = gen_byte(src, c.a2a ? r : 0, b, s);
    if (out[i] != want) atomicAdd(bad, 1ull);
    if (out2 && out2[i] != out[i]) atomicAdd(bad_ab, 1ull);
  }
}
__global__ void ts_k(u64* ts, const unsigned* ctr, int k) {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  ts[(*ctr + (unsigned)k) % kTsn] = t;
}
__global__ void inc_k(unsigned* c, int k) { *c += (unsigned)k; }
__global__ void busy_k(long long cycles, unsigned* sink) {
  const long long t0 = clock64();
  unsigned x = threadIdx.x;
  while (clock64() - t0 < cycles) x = x * 1664525u + 1013904223u;
  if (x == 0x12345678u) *sink = x;
}

// ---- AER watch (the 12 GPU-path devices of the M1 gate plus 00:03.2 / 0c:00.0) ----
static std::vector<std::string> g_bdf = {
    "0000:00:01.3", "0000:02:00.0", "0000:03:00.0", "0000:03:08.0", "0000:04:00.0",
    "0000:05:00.0", "0000:00:03.1", "0000:08:00.0", "0000:09:00.0", "0000:09:08.0",
    "0000:0a:00.0", "0000:0b:00.0", "0000:00:03.2", "0000:0c:00.0"};
static long aer1(const std::string& d, const char* f) {
  FILE* h = std::fopen(("/sys/bus/pci/devices/" + d + "/" + f).c_str(), "r");
  if (!h) return 0;
  char key[64];
  long v, r = 0;
  while (std::fscanf(h, "%63s %ld", key, &v) == 2) if (!std::strncmp(key, "TOTAL", 5)) r = v;
  std::fclose(h);
  return r;
}
static long aer_unc() {
  long s = 0;
  for (auto& d : g_bdf) s += aer1(d, "aer_dev_nonfatal") + aer1(d, "aer_dev_fatal");
  return s;
}
static std::vector<long> aer_cor() {
  std::vector<long> v;
  for (auto& d : g_bdf) v.push_back(aer1(d, "aer_dev_correctable"));
  return v;
}

static OnecatStatus run_call(OnecatComm c, const Call& k, const void* in, void* out,
                             OnecatStream st, bool flat_only) {
  if (flat_only) {
    return k.a2a ? onecat::comm::p2p_all_to_all_flat(c, in, out, (size_t)k.bytes,
                                                     ONECAT_DTYPE_UINT8, st)
                 : onecat::comm::p2p_all_gather_flat(c, in, out, (size_t)k.bytes,
                                                     ONECAT_DTYPE_UINT8, st);
  }
  return k.a2a ? onecat_comm_all_to_all(c, in, out, (size_t)k.bytes, ONECAT_DTYPE_UINT8, st)
               : onecat_comm_all_gather(c, in, out, (size_t)k.bytes, ONECAT_DTYPE_UINT8, st);
}

// M4_BUSY_POS: comma list of pair positions (0..3) that run the busy kernel; unset or
// empty = all. Returns the list as printed.
static std::string busy_positions(const char* v, const int32_t* hpos, int W, bool* on) {
  bool pos_on[4] = {v == nullptr || v[0] == '\0', v == nullptr || v[0] == '\0',
                    v == nullptr || v[0] == '\0', v == nullptr || v[0] == '\0'};
  for (const char* c = v; c && *c; ++c)
    if (*c >= '0' && *c <= '3') pos_on[*c - '0'] = true;
  std::string s;
  for (int p = 0; p < 4; ++p)
    if (pos_on[p]) s += (s.empty() ? "" : ",") + std::to_string(p);
  for (int r = 0; r < W; ++r) on[r] = pos_on[hpos[r] & 3];
  return s.empty() ? "none" : s;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s MODE KIND BYTES ITERS CHECK NEG [K] [INPLACE] [MAXSEC]\n",
                 argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  const std::string kind = argv[2];
  const long bytes = std::atol(argv[3]);
  const long iters = std::atol(argv[4]);
  const int check = std::atoi(argv[5]);
  const int neg = std::atoi(argv[6]);
  int K = argc > 7 ? std::atoi(argv[7]) : 100;
  const int inplace = argc > 8 ? std::atoi(argv[8]) : 0;
  const double maxsec = argc > 9 ? std::atof(argv[9]) : 0.0;
  const bool is_null = mode == "null";
  const bool want_hier = !(mode == "flat" || is_null);
  const bool multirow =
      onecat::comm::hier_multirow_parse(std::getenv("ONECAT_HIER_MULTIROW")) == 1;
  const int32_t bigv = onecat::comm::hier_bigchunk_parse(std::getenv("ONECAT_HIER_BIGCHUNK"));
  const int32_t big = (multirow && bigv > 1) ? bigv : 1;
  // Pair-first launches (block-0 counter steps) one call makes.
  auto launches = [&](const Call& c) -> long {
    if (c.off != 0) return 0;
    if (c.bytes <= kCapSlice) return 1;
    if (!multirow) return 0;
    return onecat::comm::hier_bigchunk_plan((size_t)c.bytes, (size_t)kCapSlice, big,
                                            onecat::comm::kHgMultiRowMaxSliceBytes,
                                            onecat::comm::kHgMultiRowMaxChunks, nullptr);
  };
  std::vector<Call> plan;
  bool plan_ok = true;
  if (kind == "engine" || kind == "rows") {
    const int T = kind == "rows" ? (int)bytes : 1;
    plan_ok = T >= 1 && T <= 8;
    // Layer schedule of crates/onecat-models/src/deepseek_v41/types.rs: Engram on layers 1
    // and 14, index sources 2/8/14/20/24/28/32/36, compressed attention (DCP) on 2..39.
    for (int l = 0; l < 40; ++l) {
      const bool idx = l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
      if (l == 1 || l == 14) plan.push_back({0, 12800 * T, 0});
      if (idx) { plan.push_back({0, 2080 * T, 0}); plan.push_back({0, 4096 * T, 0}); }
      if (l >= 2) { plan.push_back({0, 16384 * T, 0}); plan.push_back({1, 16448 * T, 0}); }
    }
    K = (int)plan.size();
  } else if (kind == "cap") {
    static const Call cc[5] = {{0, 20480, 0}, {0, 20482, 0}, {1, 20480, 0}, {1, 20482, 0},
                               {0, 2082, 1}};
    for (int k = 0; k < K; ++k) plan.push_back(cc[k % 5]);
    plan_ok = K % 5 == 0;
  } else if (kind == "ag" || kind == "a2a") {
    for (int k = 0; k < K; ++k) plan.push_back({kind == "a2a" ? 1 : 0, (int)bytes, 0});
    plan_ok = bytes >= 2 && bytes % 2 == 0 && bytes <= 262144;
  } else if (kind == "mix") {
    static const int es[5] = {2080, 4096, 12800, 16384, 16448};
    uint32_t lcg = 0x13579BDFu;
    auto rnd = [&](uint32_t m) { lcg = lcg * 1664525u + 1013904223u; return mix32(lcg) % m; };
    for (int k = 0; k < K; ++k) {
      const int a2a = (int)rnd(2u);
      const uint32_t sel = rnd(4u);
      int b = sel == 0u ? es[rnd(5u)] : 2 * (1 + (int)rnd((uint32_t)(bytes / 2)));
      b = std::min<int>(b, (int)bytes);
      plan.push_back({a2a, b, 0});
    }
    plan_ok = bytes >= 2 && bytes % 2 == 0 && bytes <= 262144;
  } else {
    plan_ok = false;
  }
  if (!plan_ok || K <= 0 || iters <= 0 || neg < 0 || neg > 2 ||
      (mode != "flat" && mode != "auto" && mode != "host" && mode != "p2p" && !is_null) ||
      (neg == 2 && !want_hier) || (inplace && kind != "ag")) {
    std::fprintf(stderr, "bad args\n");
    return 2;
  }
  int max_in = 0, max_out = 0;
  for (const Call& c : plan) {
    max_in = std::max(max_in, (c.a2a ? 4 : 1) * c.bytes + 256);
    max_out = std::max(max_out, 4 * c.bytes + 256);
  }
  setenv("ONECAT_HIER_GATHER", want_hier ? mode.c_str() : "off", 1);
  const long unc0 = aer_unc();
  const std::vector<long> cor0 = aer_cor();
  auto aer_report = [&]() -> long {
    const long u = aer_unc() - unc0;
    const std::vector<long> c = aer_cor();
    std::string s;
    for (size_t i = 0; i < g_bdf.size(); ++i)
      if (c[i] != cor0[i]) s += " " + g_bdf[i].substr(5) + "+" + std::to_string(c[i] - cor0[i]);
    std::printf("  aer: uncorrectable +%ld, corrected%s\n", u, s.empty() ? " +0" : s.c_str());
    return u;
  };

  const int W = 4;
  OnecatSession sess[W];
  OnecatComm comm[W];
  for (int r = 0; r < W; ++r) OK(onecat_session_create(r, &sess[r]));
  OK(onecat_comm_create_local_p2p(sess, W, comm));
  int32_t hmode[W], hpos[W];
  uint32_t habort[W];
  for (int r = 0; r < W; ++r) OK(onecat_comm_hier_gather_status(comm[r], &hmode[r], &hpos[r], &habort[r]));
  for (int r = 0; r < W; ++r) {
    if ((hmode[r] != 0) != want_hier || (want_hier && mode == "host" && hmode[r] != 1) ||
        (want_hier && mode == "p2p" && hmode[r] != 2)) {
      std::printf("mode %s not active on rank %d (status mode=%d)\n", mode.c_str(), r, hmode[r]);
      return 4;
    }
  }
  if (kind == "cap") {
    const long refuse = multirow ? (long)onecat::comm::kHgMultiRowMaxSliceBytes + 2 : 20482;
    alignas(256) static uint8_t hb[2][4 * ((long)onecat::comm::kHgMultiRowMaxSliceBytes + 2) + 512];
    bool fit_ok = true;
    for (int k = 0; k < 5; ++k) {
      const Call& c = plan[k];
      const uint8_t* s = hb[0] + c.off;
      const uint8_t* d = hb[1] + c.off;
      const bool fits = onecat::comm::hier_gather_call_fits((size_t)c.bytes, s, d, 0, c.a2a != 0);
      fit_ok = fit_ok && fits == (c.bytes <= kCapSlice && c.off == 0);
    }
    // Ineligible calls are refused before any GPU work, so lone direct calls are safe.
    const int s1 = (int)onecat::comm::hier_tp4_all_gather(comm[0], hb[0], hb[1], (size_t)refuse, nullptr);
    const int s2 = (int)onecat::comm::hier_tp4_all_to_all(comm[0], hb[0], hb[1], (size_t)refuse, nullptr);
    const int s3 = (int)onecat::comm::hier_tp4_all_gather(comm[0], hb[0] + 1, hb[1] + 1, 2082, nullptr);
    const int U = (int)ONECAT_ERR_UNSUPPORTED;
    const bool st_ok = !want_hier || (s1 == U && s2 == U && s3 == U);
    std::printf("cap: hier_gather_call_fits ag/a2a 20480 | 20482 | misaligned 2082 %s | direct "
                "pair-first calls %ld ag -> %d, %ld a2a -> %d, misaligned 2082 -> %d "
                "(UNSUPPORTED = %d) %s | multi-row %s\n",
                fit_ok ? "OK" : "WRONG", refuse, s1, refuse, s2, s3, U, st_ok ? "OK" : "WRONG",
                multirow ? "on (20482 calls chunked)" : "off");
    if (!fit_ok || !st_ok) return 5;
  }
  std::printf("# multirow=%d\n", multirow ? 1 : 0);
  std::printf("# bigchunk=%d\n", big);
  std::printf("# mode=%s hier_mode=%d positions r0..r3=%d,%d,%d,%d kind=%s K=%d inplace=%d calls/graph"
              " ag %ld a2a %ld, max slice %d B\n",
              mode.c_str(), hmode[0], hpos[0], hpos[1], hpos[2], hpos[3], kind.c_str(), K, inplace,
              (long)std::count_if(plan.begin(), plan.end(), [](const Call& c) { return !c.a2a; }),
              (long)std::count_if(plan.begin(), plan.end(), [](const Call& c) { return c.a2a; }),
              max_out / 4 - 64);

  if (neg == 2) {  // ---- timeout / sticky-abort test (no graphs) ----
    const Call c = plan[0];
    if (launches(c) != 1) { std::fprintf(stderr, "bad args\n"); return 2; }
    std::vector<double> el(W, 0.0);
    std::vector<long> nonff(W, 0);
    std::vector<int> st2(W, 0);
    std::vector<uint8_t*> in(W), out(W);
    std::vector<OnecatStream> ts(W);
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      CK(cudaMalloc(&in[r], (size_t)max_in));
      CK(cudaMalloc(&out[r], (size_t)max_out));
      CK(cudaMemset(in[r], 0x11, (size_t)max_in));
      CK(cudaMemset(out[r], 0x22, (size_t)max_out));
      OK(onecat_stream_create(sess[r], 0, &ts[r]));
    }
    std::vector<std::thread> tt;
    for (int r = 0; r < W; ++r) {
      tt.emplace_back([&, r] {
        CK(cudaSetDevice(onecat_session_device_id(sess[r])));
        cudaStream_t cs = reinterpret_cast<OnecatStreamImpl*>(ts[r])->stream;
        const auto a = std::chrono::steady_clock::now();
        if (r != 3) OK(run_call(comm[r], c, in[r], out[r], ts[r], false));
        CK(cudaStreamSynchronize(cs));
        el[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
      });
    }
    for (auto& t : tt) t.join();
    for (int r = 0; r < 3; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      std::vector<uint8_t> h(4 * (size_t)c.bytes);
      CK(cudaMemcpy(h.data(), out[r], h.size(), cudaMemcpyDeviceToHost));
      for (uint8_t b : h) nonff[r] += b != 0xFFu;
    }
    uint32_t ab = 0;
    {
      int32_t a1, b1;
      OK(onecat_comm_hier_gather_status(comm[0], &a1, &b1, &ab));
    }
    for (int r = 0; r < W; ++r) st2[r] = (int)run_call(comm[r], c, in[r], out[r], ts[r], false);
    bool pass = ab != 0;
    for (int r = 0; r < 3; ++r) pass = pass && el[r] < 5.0 && nonff[r] == 0;
    for (int r = 0; r < W; ++r) pass = pass && st2[r] == (int)ONECAT_ERR_ABORTED;
    std::printf("timeout-test %s %s %d B: return s r0 %.2f r1 %.2f r2 %.2f | abort=%u | non-0xFF output"
                " bytes r0 %ld r1 %ld r2 %ld | 2nd call status %d %d %d %d (ABORTED=%d) | %s\n",
                mode.c_str(), c.a2a ? "a2a" : "ag", c.bytes, el[0], el[1], el[2], ab, nonff[0],
                nonff[1], nonff[2], st2[0], st2[1], st2[2], st2[3], (int)ONECAT_ERR_ABORTED,
                pass ? "PASS" : "FAIL");
    const long unc = aer_report();
    if (unc) { std::printf("ABORT: new uncorrectable PCIe error\n"); _exit(9); }
    std::fflush(stdout);
    _exit(pass ? 0 : 5);  // the comm group is unusable after the abort; skip teardown
  }

  const long busy_us = std::getenv("M4_BUSY_US") ? std::atol(std::getenv("M4_BUSY_US")) : 0;
  bool busy_on[W];
  const std::string busy_pos = busy_positions(std::getenv("M4_BUSY_POS"), hpos, W, busy_on);
  if (busy_us > 0)
    std::printf("# co-residency: %ld us busy kernel (160 x 1024 threads) per replay on positions %s\n",
                busy_us, busy_pos.c_str());
  const bool ab_flat = check && want_hier;
  struct Rank {
    cudaStream_t st, st2;
    OnecatStream ost;
    uint8_t *in, *out, *out2;
    unsigned* ctr;
    u64 *bad, *bad_ab, *ts;
    cudaGraphExec_t g;
  } R[W];
  long long c0[W][2];
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    Rank& x = R[r];
    OK(onecat_stream_create(sess[r], 0, &x.ost));
    x.st = reinterpret_cast<OnecatStreamImpl*>(x.ost)->stream;
    CK(cudaMalloc(&x.out, (size_t)max_out + (size_t)max_in));
    x.in = x.out + max_out;  // separate region unless in place
    x.out2 = nullptr;
    if (ab_flat) CK(cudaMalloc(&x.out2, (size_t)max_out));
    CK(cudaMalloc(&x.ctr, 8)); CK(cudaMemset(x.ctr, 0, 8));
    CK(cudaStreamCreateWithFlags(&x.st2, cudaStreamNonBlocking));
    CK(cudaMalloc(&x.bad, 16)); CK(cudaMemset(x.bad, 0, 16));
    x.bad_ab = x.bad + 1;
    CK(cudaMalloc(&x.ts, (size_t)kTsn * 8)); CK(cudaMemset(x.ts, 0, (size_t)kTsn * 8));
    if (!check) {
      for (const Call& c : plan) {
        uint8_t* in = inplace ? x.out + (size_t)r * c.bytes : x.in;
        gen_k<<<64, 256, 0, x.st>>>(in + c.off, c, r, x.ctr, 0, 0);
      }
    }
    CK(cudaStreamSynchronize(x.st));
    CK(cudaStreamBeginCapture(x.st, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < K; ++k) {
      const Call& c = plan[k];
      uint8_t* out = x.out + c.off;
      uint8_t* in = (inplace ? x.out + (size_t)r * c.bytes : x.in) + c.off;
      const int gb = std::min(64, (4 * c.bytes + 255) / 256);
      if (check) gen_k<<<gb, 256, 0, x.st>>>(in, c, r, x.ctr, k, neg);
      if (!is_null) OK(run_call(comm[r], c, in, out, x.ost, false));
      if (ab_flat) {
        // Flat path from the same input into a second buffer (in-place inputs live in
        // out, which the pair-first call already filled with identical own bytes).
        OK(run_call(comm[r], c, in, x.out2 + c.off, x.ost, true));
      }
      if (check) check_k<<<gb, 256, 0, x.st>>>(out, ab_flat ? x.out2 + c.off : nullptr, c, r, x.ctr, k,
                                              x.bad, x.bad_ab);
      else ts_k<<<1, 1, 0, x.st>>>(x.ts, x.ctr, k);
    }
    inc_k<<<1, 1, 0, x.st>>>(x.ctr, K);
    cudaGraph_t gr;
    CK(cudaStreamEndCapture(x.st, &gr));
    CK(cudaGraphInstantiate(&x.g, gr, 0));
    CK(cudaGraphDestroy(gr));
  }
  for (int r = 0; r < W; ++r)
    for (int cls = 0; cls < 2; ++cls) c0[r][cls] = onecat::comm::hier_gather_block0_calls(comm[r], cls);

  const long replays = (iters + K - 1) / K;
  const int chunk = (int)std::max(1L, std::min(replays, 2000L / K));
  std::atomic<int> arrived(0), stop(0);
  std::atomic<long> done(0);
  long cpu_bad = 0, cpu_checked = 0;
  std::vector<std::vector<uint8_t>> last(W);
  std::chrono::steady_clock::time_point t0, t1;
  auto barrier = [&](int& gen) {
    const int g = ++gen;
    arrived++;
    while (arrived.load() < g * W) std::this_thread::yield();
  };
  std::vector<std::thread> th;
  for (int r = 0; r < W; ++r) {
    th.emplace_back([&, r] {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      Rank& x = R[r];
      int gen = 0;
      CK(cudaGraphLaunch(x.g, x.st));  // warm-up replay (calls 0..K-1)
      CK(cudaStreamSynchronize(x.st));
      barrier(gen);
      if (r == 0) t0 = std::chrono::steady_clock::now();
      for (long rp = 0; rp < replays; rp += chunk) {
        const long qn = std::min<long>(chunk, replays - rp);
        for (long j = 0; j < qn; ++j) {
          if (busy_us > 0 && busy_on[r]) busy_k<<<160, 1024, 0, x.st2>>>(busy_us * 1380LL, x.ctr + 1);
          CK(cudaGraphLaunch(x.g, x.st));
        }
        CK(cudaStreamSynchronize(x.st));
        if (busy_us > 0 && busy_on[r]) CK(cudaStreamSynchronize(x.st2));
        const Call& lc = plan[K - 1];
        if (check) {
          last[r].resize(4 * (size_t)lc.bytes);
          CK(cudaMemcpy(last[r].data(), x.out + lc.off, last[r].size(), cudaMemcpyDeviceToHost));
        }
        barrier(gen);
        if (r == 0) {
          for (int p = 0; p < W; ++p) {
            int32_t a, c;
            uint32_t ab = 0;
            OK(onecat_comm_hier_gather_status(comm[p], &a, &c, &ab));
            if (ab) stop = 6;
          }
          if (check) {
            const uint32_t s_last = (uint32_t)((rp + 1 + qn) * K - 1);
            for (int p = 0; p < W; ++p)
              for (int i = 0; i < 4 * lc.bytes; ++i) {
                const int src = i / lc.bytes;
                cpu_bad += last[p][i] != gen_byte(src, lc.a2a ? p : 0, (uint32_t)(i % lc.bytes), s_last);
              }
            cpu_checked++;
          }
          if (aer_unc() != unc0) stop = 9;
          done = rp + qn;
          if (maxsec > 0 &&
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= maxsec)
            stop = 1;
          if ((rp / chunk) % 500 == 499)
            std::printf("  progress %ld calls %.0f s | cpu-ref wrong %ld\n", (rp + qn) * K,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        cpu_bad);
        }
        barrier(gen);
        if (stop.load()) break;
      }
      if (r == 0) t1 = std::chrono::steady_clock::now();
    });
  }
  for (auto& t : th) t.join();
  const double el = std::chrono::duration<double>(t1 - t0).count();
  const long calls = done.load() * K;

  u64 bad = 0, bad_ab = 0;
  double mean = 0, p50 = 0, p99 = 0, mx = 0;
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    u64 b[2] = {0, 0};
    CK(cudaMemcpy(b, R[r].bad, 16, cudaMemcpyDeviceToHost));
    bad += b[0];
    bad_ab += b[1];
    if (!check && (done.load() + 1) * K <= kTsn) {
      const size_t tot = (size_t)(done.load() + 1) * K;
      std::vector<u64> t(tot);
      CK(cudaMemcpy(t.data(), R[r].ts, tot * 8, cudaMemcpyDeviceToHost));
      std::vector<double> d;
      double s = 0;
      for (size_t k = K; k < tot; ++k)
        if (k % K != 0) {
          const double v = (double)(long long)(t[k] - t[k - 1]) / 1e3;
          d.push_back(v);
          s += v;
        }
      if (!d.empty()) {
        std::sort(d.begin(), d.end());
        mean = std::max(mean, s / d.size());
        p50 = std::max(p50, d[d.size() / 2]);
        p99 = std::max(p99, d[d.size() * 99 / 100]);
        mx = std::max(mx, d.back());
      }
    }
  }
  // Route check: block-0 counters advance once per pair-first call of that class.
  long route_bad = 0;
  if (want_hier) {
    long exp_ag = 0, exp_a2a = 0;
    for (const Call& c : plan) (c.a2a ? exp_a2a : exp_ag) += launches(c);
    const long reps = done.load() + 1;  // + warm-up replay
    for (int r = 0; r < W; ++r) {
      const long long ag = onecat::comm::hier_gather_block0_calls(comm[r], 0) - c0[r][0];
      const long long a2 = onecat::comm::hier_gather_block0_calls(comm[r], 1) - c0[r][1];
      route_bad += (ag != exp_ag * reps) + (a2 != exp_a2a * reps);
      if (r == 0)
        std::printf("  route: pair-first calls rank0 ag %lld (want %ld) a2a %lld (want %ld) | "
                    "re-stamp launches ag %lld a2a %lld | bigchunk x%d\n",
                    ag, exp_ag * reps, a2, exp_a2a * reps,
                    onecat::comm::hier_restamp_count(c0[r][0], c0[r][0] + ag),
                    onecat::comm::hier_restamp_count(c0[r][1], c0[r][1] + a2), big);
    }
  }
  uint32_t aborted = 0;
  for (int r = 0; r < W; ++r) {
    int32_t a, c;
    uint32_t ab = 0;
    OK(onecat_comm_hier_gather_status(comm[r], &a, &c, &ab));
    aborted |= ab;
  }
  std::printf(
      "%-5s %-6s %6ld B: %s mean %.2f p50 %.2f p99 %.2f max %.1f us | wall/call %.2f us | calls %ld | "
      "wrong %llu | vs-flat mismatch %llu%s | cpu-ref %ld wrong in %ld checks | route %s%s%s%s\n",
      mode.c_str(), kind.c_str(), bytes, check ? "(check run, no timer)" : "in-graph", mean, p50, p99, mx,
      calls ? el * 1e6 / (double)calls : 0.0, calls, bad, bad_ab, ab_flat ? "" : " (n/a)", cpu_bad,
      cpu_checked, want_hier ? (route_bad ? "WRONG" : "ok") : "n/a",
      aborted ? " ABORTED(spin timeout)" : "", stop.load() == 9 ? " STOPPED(new uncorrectable AER)" : "",
      neg ? " (negative control: wrong must be > 0)" : "");
  const long unc = aer_report();
  for (int r = 0; r < W; ++r) onecat_comm_destroy(comm[r]);
  if (unc || stop.load() == 9) { std::printf("ABORT: new uncorrectable PCIe error\n"); return 9; }
  if (aborted) return 6;
  if (stop.load() != 0 && stop.load() != 1) return 6;
  if (neg) return (bad && !bad_ab && !route_bad) ? 0 : 7;
  return (bad || bad_ab || cpu_bad || route_bad) ? 5 : 0;
}
