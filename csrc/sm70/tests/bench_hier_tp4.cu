// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU correctness + latency harness for the TP4 AllReduce on PCIe
// two-switch V100 boxes: flat host-mapped path vs switch-aware hierarchical
// path (level 2 via pinned host RAM or direct cross-switch P2P).
// NOT a CTest. Run it only under the lab GPU lock with AER watching (see the
// run script next to the bench results). Uses only the public C ABI plus the
// stream handle layout from runtime/internal.hpp.
//
// usage: bench_hier_tp4 MODE DTYPE BYTES ITERS CHECK NEG [K] [INPLACE] [MAXSEC]
//   MODE    flat | auto | host | p2p | auto-fast | host-fast | p2p-fast | null
//           (-fast = FP16 pair partials; default FP32 partials; null = timer only)
//   DTYPE   f16 | f32 : every call that dtype, BYTES payload bytes per rank
//           layer     : FP16 of BYTES then FP32 of the same element count, alternating
//                       (decode layer pattern: attention output, then MoE combine)
//           rows      : decode / verify step with BYTES = T rows (1..8): FP16 of 5,120 T
//                       elements (MLA output) then FP32 of 5,120 T (MoE combine),
//                       alternating; with ONECAT_HIER_MULTIROW=on the calls above
//                       40,960 B run as back-to-back in-cap calls
//           mix       : irregular mixed-format sequence: runs of 1-3 calls of one
//                       dtype, element counts random in [1, BYTES/esz] or whole
//                       5120-element rows, payload <= BYTES; use an odd K so the
//                       call-counter parity shifts every replay
//           cap       : size-cap check (BYTES must be 40964): cycles FP16 20,480 elems
//                       (40,960 B, hierarchical), FP16 20,481 (40,962 B, must go flat),
//                       FP32 10,240 (40,960 B, hierarchical), FP32 10,241 (40,964 B,
//                       flat). Before the run, calls the hierarchical entry point
//                       directly with the oversized calls (must return UNSUPPORTED);
//                       the check run then compares every call with the order of the
//                       path it must take and counts the elements where the two
//                       orders differ (so a wrong route cannot pass silently)
//           mixf32    : the mix size rule with FP32 calls only
//           add       : FP32 calls of BYTES whose input is FP32 + an FP16 addend: the fused
//                       call when ONECAT_HIER_TP4_F32PACK is on, else (and on the A/B group)
//                       onecat_tensor_add_fp32_fp16 followed by the all-reduce
//           mixadd    : the mixf32 sizes through the add calls
//   ITERS   total all-reduces (rounded up to a multiple of K)
//   CHECK   1 = fresh inputs every call, exact device check of every element of
//               every call, per-call output hash compared across the 4 ranks,
//               CPU reference of the last call of every chunk
//           0 = latency only (static inputs, timer kernel after every call)
//   NEG     1 = negative control (rank 1 corrupts one input every 64th call;
//               the run must report wrong > 0)
//           2 = timeout test: rank 3 skips one call; ranks 0-2 must return within
//               5 s with the abort word set and only NaN outputs, and every later
//               call on every rank must return ONECAT_ERR_ABORTED
//           3 = control of the A/B compare (M4_AB_OFF=1): one bit of the other group's
//               output is flipped every 64th call; the run must report vs-off mismatch > 0
//   K       all-reduces per CUDA graph (default 100)   INPLACE  1 (default) / 0
//   MAXSEC  stop after this many seconds of replay (0 = run all ITERS)
// env ONECAT_HIER_MULTIROW=on: passed through to the library; calls of 40,962 ..
//   163,840 B then take the hierarchical order (chunked) instead of the flat one, and
//   the cap test's direct refusals use 163,842 / 163,844 B (above the multi-row ceiling).
// env ONECAT_HIER_TP4_F32PACK=1: passed through (packed FP32 wire). The route line shows the
//   state the library reports and counts the launches of each word class (block-0 counters)
//   against the launch plan, so a run with the switch silently off cannot pass.
// env ONECAT_HIER_TP4_BARE=1: passed through (tag-free wire, replaces both tagged wires).
// env M4_AB_OFF=1 (needs CHECK 1, INPLACE 0, F32PACK or BARE on): a second comm group is made with
//   both unset; every call runs again on it from the same input and the two outputs are
//   compared bit for bit ("vs-off mismatch").
// env M4_AR_CEILING=N (N <= 327,680): bench-only multi-row ceiling. FP32 calls above the
//   library's 163,840 B and up to N are cut here with the library's chunk rule and issued as
//   back-to-back in-cap calls. The per-launch size and the kernels stay the same.
// env M4_BUSY_US=N: co-residency test. Next to every graph replay a 160 x 1024-thread
//   kernel spins N us on a second stream of the same card (all SMs busy), so the
//   all-reduce blocks must wait for SM slots; there must be no abort and no wrong data.
// exit: 0 ok, 4 mode not active, 5 wrong data, 6 timeout/abort, 7 negative
//       control not detected, 9 new uncorrectable AER, 2 bad args, 3 CUDA/API error
#include "onecat/comm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "comm/nvlink_hier_bare.cuh"
#include "comm/nvlink_hier_f32pack.cuh"
#include "onecat/ops_norm_quant.h"

namespace onecat::comm {  // internal lib1cat_sm70 symbols (comm/nvlink_hier_tp4.cuh)
bool hier_tp4_call_fits(size_t count, OnecatDtype dtype) noexcept;
long long hier_tp4_block0_calls(OnecatComm comm, int cls);
int hier_tp4_f32pack_state(OnecatComm comm);
OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t count, OnecatDtype dtype, OnecatStream stream);
}  // namespace onecat::comm
static const long kCapBytes = 40960;  // hierarchical calls are capped at this payload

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
#include <string>
#include <thread>
#include <vector>

typedef unsigned long long u64;
#define CK(x)                                                                         \
  do {                                                                                \
    cudaError_t e_ = (x);                                                             \
    if (e_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
                   __LINE__);                                                         \
      _exit(3);                                                                       \
    }                                                                                 \
  } while (0)
#define OK(x)                                                                          \
  do {                                                                                 \
    OnecatStatus s_ = (x);                                                             \
    if (s_ != ONECAT_OK) {                                                             \
      std::fprintf(stderr, "onecat error %d (%s) at %s:%d\n", (int)s_, onecat_last_error(), \
                   __FILE__, __LINE__);                                                \
      _exit(3);                                                                        \
    }                                                                                  \
  } while (0)

static const int kRing = 1 << 20;  // per-call hash history (covers 1M calls)
static const int kTsn = 1 << 20;

struct Ref {  // reduction order: (x[a0] + x[a1]) + (x[b0] + x[b1]) in FP32
  int a0, a1, b0, b1;
  int fast;  // FP16-rounded pair partials
  int flat;  // 1CatRT flat one-shot: elements past the last full 16-byte vector are
             // summed ((x0 + x1) + x2) + x3 (scalar tail loop), the rest as above
  int add;   // each rank's input is FP32 + FP16 addend
};

__host__ __device__ inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__host__ __device__ inline uint32_t gen_bits(int f32, int r, uint32_t i, uint32_t s) {
  const uint32_t h = mix32(i * 0x9E3779B1u ^ mix32(s * 4u + (uint32_t)r + 0x1234567u));
  if ((h & 63u) == 0u) return 0u;
  const uint32_t sign = (h >> 6) & 1u;
  if (f32) return (sign << 31) | ((117u + (h >> 7) % 14u) << 23) | (mix32(h) & 0x7FFFFFu);
  return (sign << 15) | ((9u + (h >> 7) % 10u) << 10) | ((h >> 11) & 0x3FFu);
}
__host__ __device__ inline float bits_f(int f32, uint32_t b) {
  if (f32) { float f; memcpy(&f, &b, 4); return f; }
  return __half2float(__ushort_as_half((unsigned short)b));
}
__host__ __device__ inline uint32_t f_bits(int f32, float f) {
  if (f32) { uint32_t b; memcpy(&b, &f, 4); return b; }
  return (uint32_t)__half_as_ushort(__float2half_rn(f));
}
__host__ __device__ inline uint32_t input_bits(int f32, int r, uint32_t i, uint32_t s, int neg) {
  uint32_t b = gen_bits(f32, r, i, s);
  if (neg == 1 && r == 1 && i == 2u && (s & 63u) == 7u) b = f_bits(f32, bits_f(f32, b) + 1.0f);
  return b;
}
__host__ __device__ inline uint32_t addend_bits(int r, uint32_t i, uint32_t s) {
  return gen_bits(0, r, i ^ 0x5A5A5Au, s);
}
__host__ __device__ inline uint32_t ref_bits(int f32, uint32_t i, uint32_t s, Ref q, int n) {
  float x[4];
  for (int r = 0; r < 4; ++r) x[r] = bits_f(f32, gen_bits(f32, r, i, s));
  if (q.add && f32) for (int r = 0; r < 4; ++r) x[r] = x[r] + bits_f(0, addend_bits(r, i, s));
  const int vw = f32 ? 4 : 8;
  if (q.flat && (int)i >= (n / vw) * vw) return f_bits(f32, ((x[0] + x[1]) + x[2]) + x[3]);
  float a = x[q.a0] + x[q.a1];
  float b = x[q.b0] + x[q.b1];
  if (q.fast && !f32) {
    a = __half2float(__float2half_rn(a));
    b = __half2float(__float2half_rn(b));
  }
  return f_bits(f32, a + b);
}
__host__ __device__ inline uint32_t load_bits(int f32, const void* p, int i) {
  return f32 ? ((const uint32_t*)p)[i] : (uint32_t)((const uint16_t*)p)[i];
}

__global__ void gen_k(void* in, int n, int f32, int r, const unsigned* ctr, int k, int neg,
                      u64* hash) {
  const uint32_t s = *ctr + (unsigned)k;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0) hash[s % kRing] = 0ull;
  if (i >= n) return;
  const uint32_t b = input_bits(f32, r, (uint32_t)i, s, neg);
  if (f32) ((uint32_t*)in)[i] = b; else ((uint16_t*)in)[i] = (uint16_t)b;
}
__global__ void gen_add_k(void* add, int n, int r, const unsigned* ctr, int k) {
  const uint32_t s = *ctr + (unsigned)k;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) ((uint16_t*)add)[i] = (uint16_t)addend_bits(r, (uint32_t)i, s);
}
__global__ void cmp_k(const void* a, void* b, int n, int f32, const unsigned* ctr, int k, int neg,
                      u64* diff) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t flip = (neg == 3 && i == n - 1 && ((*ctr + (unsigned)k) & 63u) == 7u) ? 1u : 0u;
  if (load_bits(f32, a, i) != (load_bits(f32, b, i) ^ flip)) atomicAdd(diff, 1ull);
}
__global__ void check_k(const void* out, int n, int f32, const unsigned* ctr, int k, Ref q,
                        u64* bad, u64* hash) {
  const uint32_t s = *ctr + (unsigned)k;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const uint32_t got = load_bits(f32, out, i);
  if (got != ref_bits(f32, (uint32_t)i, s, q, n)) atomicAdd(bad, 1ull);
  atomicAdd(hash + (s % kRing), (u64)mix32(got ^ mix32((uint32_t)i + 77u)) << 1 | 1ull);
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

// Median and range of a sample, as text.
static std::string med_range(std::vector<double> v) {
  if (v.empty()) return "n/a";
  std::sort(v.begin(), v.end());
  char b[96];
  std::snprintf(b, sizeof b, "%.2f [%.2f-%.2f]", v[v.size() / 2], v.front(), v.back());
  return b;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s MODE DTYPE BYTES ITERS CHECK NEG [K] [INPLACE] [MAXSEC]\n",
                 argv[0]);
    return 2;
  }
  const std::string mode = argv[1];
  const std::string dt = argv[2];
  const long bytes = std::atol(argv[3]);
  const long iters = std::atol(argv[4]);
  const int check = std::atoi(argv[5]);
  const int neg = std::atoi(argv[6]);
  const int K = argc > 7 ? std::atoi(argv[7]) : 100;
  const int inplace = argc > 8 ? std::atoi(argv[8]) : 1;
  const double maxsec = argc > 9 ? std::atof(argv[9]) : 0.0;
  const bool is_null = mode == "null";
  const bool fast = mode.size() > 5 && mode.substr(mode.size() - 5) == "-fast";
  const std::string base = fast ? mode.substr(0, mode.size() - 5) : mode;
  // Per-call plan (index = call % K): dtype and element count.
  std::vector<int> pf32(K > 0 ? K : 1), pn(K > 0 ? K : 1);
  bool plan_ok = K > 0 && bytes > 0 && (bytes % 4 == 0 || dt == "rows");
  const bool multirow =
      onecat::comm::hier_multirow_parse(std::getenv("ONECAT_HIER_MULTIROW")) == 1;
  const bool adds = dt == "add" || dt == "mixadd";
  const bool bare = onecat::comm::hier_multirow_parse(std::getenv("ONECAT_HIER_TP4_BARE")) == 1;
  const bool pack =
      onecat::comm::hier_f32pack_parse(std::getenv("ONECAT_HIER_TP4_F32PACK"), nullptr).pack;
  const bool wire = pack || bare;  // a wire other than the plain tagged one
  const bool ab_off = std::getenv("M4_AB_OFF") && std::atoi(std::getenv("M4_AB_OFF")) == 1;
  const long ceiling = std::getenv("M4_AR_CEILING") ? std::atol(std::getenv("M4_AR_CEILING")) : 0;
  const long lib_max = (long)onecat::comm::kHierArMultiRowMaxBytes;
  // Bench-side cut of an FP32 call above the library ceiling (M4_AR_CEILING): 0 = not cut.
  auto bench_cut = [&](long b, bool pk, size_t* chunk) -> int32_t {
    if (b <= lib_max || b > ceiling || base == "flat" || is_null) return 0;
    const size_t cap = pk ? onecat::comm::kHierF32PackArBytes : onecat::comm::kHierPlainArBytes;
    return onecat::comm::hier_chunk_plan((size_t)b, cap, (size_t)ceiling, 8, chunk);
  };
  // Payloads that take the hierarchical path: in-cap, or multi-row when enabled.
  auto hier_bytes = [&](long b) {
    return b <= kCapBytes || (multirow && b <= lib_max) || bench_cut(b, pack, nullptr) > 0;
  };
  // Hierarchical launches one call of b bytes makes.
  auto launches = [&](long b, bool f32_call) -> long {
    if (!hier_bytes(b)) return 0;
    if (b > lib_max) return bench_cut(b, pack, nullptr);
    if (bare) return onecat::comm::hier_bare_plan((size_t)b, f32_call, nullptr);
    return onecat::comm::hier_ar_plan((size_t)b, f32_call && pack, nullptr);
  };
  if (plan_ok) {
    uint32_t lcg = 0x2468ACE1u;
    auto rnd = [&](uint32_t m) { lcg = lcg * 1664525u + 1013904223u; return (mix32(lcg) % m); };
    int cur = 0, left = 0;
    for (int k = 0; k < K; ++k) {
      if (dt == "f16" || dt == "f32" || dt == "add") {
        pf32[k] = dt != "f16";
        pn[k] = (int)(bytes / (pf32[k] ? 4 : 2));
      } else if (dt == "rows") {
        pf32[k] = k & 1;
        pn[k] = (int)(5120 * bytes);
        plan_ok = plan_ok && bytes >= 1 && bytes <= 8;
      } else if (dt == "layer") {
        pf32[k] = k & 1;
        pn[k] = (int)(bytes / 2);
      } else if (dt == "cap") {
        static const int cf[4] = {0, 0, 1, 1}, cn[4] = {20480, 20481, 10240, 10241};
        pf32[k] = cf[k % 4];
        pn[k] = cn[k % 4];
        plan_ok = plan_ok && bytes == 40964;
      } else if (dt == "mix" || dt == "mixf32" || dt == "mixadd") {
        if (left == 0) { cur = dt == "mix" ? (int)rnd(2u) : 1; left = 1 + (int)rnd(3u); }
        --left;
        pf32[k] = cur;
        const int cap = (int)(bytes / (cur ? 4 : 2));
        const uint32_t sel = rnd(8u);
        if (sel < 2u && cap >= 5120) pn[k] = 5120 * (1 + (int)rnd((uint32_t)(cap / 5120)));
        else if (sel == 2u) pn[k] = 1 + (int)rnd(96u < (uint32_t)cap ? 96u : (uint32_t)cap);
        else pn[k] = 1 + (int)rnd((uint32_t)cap);
      } else {
        plan_ok = false;
      }
    }
  }
  int nmax_bytes = 0;
  for (int k = 0; plan_ok && k < K; ++k) {
    nmax_bytes = std::max(nmax_bytes, pn[k] * (pf32[k] ? 4 : 2));
    if (pn[k] <= 0 || pn[k] > 81920) plan_ok = false;  // <= 163,840 B (multi-row ceiling)
  }
  if (!plan_ok || iters <= 0 || neg < 0 || neg > 3 ||
      (base != "flat" && base != "auto" && base != "host" && base != "p2p" && !is_null) ||
      (neg == 2 && (is_null || base == "flat" || adds)) || (neg == 3 && !ab_off) ||
      ceiling < 0 || ceiling > 327680 || (ceiling > 0 && (dt != "f32" || bare)) ||
      (ab_off && (!check || inplace || !wire || is_null || base == "flat" || neg == 2))) {
    std::fprintf(stderr, "bad args\n");
    return 2;
  }
  const bool mixed = dt == "layer" || dt == "cap" || dt.substr(0, 3) == "mix";
  const int f32 = pf32[0];   // single-dtype runs
  const int n = pn[0];
  setenv("ONECAT_HIER_TP4", (base == "flat" || is_null) ? "off" : base.c_str(), 1);
  setenv("ONECAT_HIER_TP4_EXACT", fast ? "0" : "1", 1);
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
  int32_t hmode[W], hexact[W], hpos[W];
  uint32_t habort[W];
  for (int r = 0; r < W; ++r)
    OK(onecat_comm_hier_status(comm[r], &hmode[r], &hexact[r], &hpos[r], &habort[r]));
  const bool want_hier = !(base == "flat" || is_null);
  OnecatComm comm_off[W] = {};
  if (ab_off) {  // same sessions, packed wire unset: the plain path
    unsetenv("ONECAT_HIER_TP4_F32PACK");
    unsetenv("ONECAT_HIER_TP4_BARE");
    OK(onecat_comm_create_local_p2p(sess, W, comm_off));
    if (pack) setenv("ONECAT_HIER_TP4_F32PACK", "1", 1);
    if (bare) setenv("ONECAT_HIER_TP4_BARE", "1", 1);
  }
  for (int r = 0; r < W; ++r) {
    const int ps = onecat::comm::hier_tp4_f32pack_state(comm[r]);
    int po = 0;
    if (ab_off) {
      int32_t m2, e2, p2;
      uint32_t a2;
      OK(onecat_comm_hier_status(comm_off[r], &m2, &e2, &p2, &a2));
      po = onecat::comm::hier_tp4_f32pack_state(comm_off[r]);
      if (m2 != hmode[r] || e2 != hexact[r] || p2 != hpos[r]) po = -1;
    }
    if ((ps & 1) != (want_hier && pack) || ((ps & 4) != 0) != (want_hier && bare) ||
        (adds && want_hier && pack && !(ps & 2)) || po != 0) {
      std::printf("packed-wire state %d on rank %d (want %d), A/B group %d\n", ps, r,
                  want_hier && pack, po);
      return 4;
    }
  }
  for (int r = 0; r < W; ++r) {
    if ((hmode[r] != 0) != want_hier || (want_hier && base == "host" && hmode[r] != 1) ||
        (want_hier && base == "p2p" && hmode[r] != 2) || (want_hier && hexact[r] != !fast)) {
      std::printf("mode %s not active on rank %d (status mode=%d exact=%d)\n", mode.c_str(), r,
                  hmode[r], hexact[r]);
      return 4;
    }
  }
  Ref q{0, 2, 1, 3, 0, 1, adds};  // flat host-mapped one-shot order: (r0 + r2) + (r1 + r3)
  if (want_hier) {
    int at[4];
    for (int r = 0; r < W; ++r) at[hpos[r]] = r;
    q = Ref{at[0], at[1], at[2], at[3], fast ? 1 : 0, 0, adds};
  }
  // Per-call reference order: hierarchical calls above the byte cap go flat.
  const Ref qflat{0, 2, 1, 3, 0, 1, adds};
  std::vector<Ref> pq(K, q);
  for (int k = 0; k < K; ++k)
    if (!hier_bytes((long)pn[k] * (pf32[k] ? 4 : 2))) pq[k] = qflat;
  if (dt == "cap") {
    int st16 = -1, st32 = -1;
    bool fit_ok = true;
    for (int k = 0; k < 4 && k < K; ++k) {
      const bool fits = onecat::comm::hier_tp4_call_fits(
          (size_t)pn[k], pf32[k] ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16);
      fit_ok = fit_ok && fits == ((long)pn[k] * (pf32[k] ? 4 : 2) <= kCapBytes);
    }
    // Oversized calls are refused before any GPU work, so a lone direct call is safe.
    const size_t r16 = multirow ? onecat::comm::kHierArMultiRowMaxBytes / 2 + 1 : 20481;
    const size_t r32 = multirow ? onecat::comm::kHierArMultiRowMaxBytes / 4 + 1 : 10241;
    st16 = (int)onecat::comm::hier_tp4_all_reduce(comm[0], nullptr, nullptr, r16,
                                                  ONECAT_DTYPE_FP16, nullptr);
    st32 = (int)onecat::comm::hier_tp4_all_reduce(comm[0], nullptr, nullptr, r32,
                                                  ONECAT_DTYPE_FP32, nullptr);
    long d_in = 0, d_over = 0, e_in = 0, e_over = 0;
    for (int k = 0; k < K; ++k) {
      const bool over = !hier_bytes((long)pn[k] * (pf32[k] ? 4 : 2));
      for (int i = 0; i < pn[k]; ++i) {
        const bool d = ref_bits(pf32[k], (uint32_t)i, (uint32_t)k, q, pn[k]) !=
                       ref_bits(pf32[k], (uint32_t)i, (uint32_t)k, qflat, pn[k]);
        (over ? d_over : d_in) += d;
        (over ? e_over : e_in) += 1;
      }
    }
    std::printf("cap: hier_tp4_call_fits FP16 20480/20481 FP32 10240/10241 %s | direct "
                "hier_tp4_all_reduce FP16 %zu elems -> status %d, FP32 %zu -> status %d "
                "(UNSUPPORTED = %d) %s | multi-row %s | elements where hier and flat "
                "order differ in the first replay: hierarchical calls %ld of %ld, flat calls "
                "%ld of %ld\n",
                fit_ok ? "OK" : "WRONG", r16, st16, r32, st32, (int)ONECAT_ERR_UNSUPPORTED,
                (st16 == (int)ONECAT_ERR_UNSUPPORTED && st32 == (int)ONECAT_ERR_UNSUPPORTED)
                    ? "OK" : "WRONG",
                multirow ? "on" : "off", d_in, e_in, d_over, e_over);
    if (!fit_ok || st16 != (int)ONECAT_ERR_UNSUPPORTED || st32 != (int)ONECAT_ERR_UNSUPPORTED)
      return 5;
  }
  {
    long f16c = 0, f32c = 0, e16 = 0, e32 = 0;
    for (int k = 0; k < K; ++k) (pf32[k] ? f32c : f16c)++, (pf32[k] ? e32 : e16) += pn[k];
    std::printf("# multirow=%d f32pack=%d bare=%d ab_off=%d ceiling=%ld\n", multirow, pack, bare,
                ab_off, ceiling);
    std::printf("# mode=%s hier_mode=%d exact=%d pairs=(%d,%d)+(%d,%d) dtype=%s n=%d K=%d inplace=%d"
                " | plan per graph: %ld FP16 calls (%ld elems), %ld FP32 calls (%ld elems), max %d B\n",
                mode.c_str(), hmode[0], hexact[0], q.a0, q.a1, q.b0, q.b1, dt.c_str(), n, K,
                inplace, f16c, e16, f32c, e32, nmax_bytes);
  }
  if (neg == 2) {  // ---- timeout / sticky-abort test (no graphs) ----
    const int tn = n;
    std::vector<double> el(W, 0.0);
    std::vector<long> nonnan(W, 0);
    std::vector<int> st2(W, 0);
    std::vector<void*> buf(W);
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      CK(cudaMalloc(&buf[r], (size_t)tn * 4));
      CK(cudaMemset(buf[r], 0x11, (size_t)tn * 4));
    }
    std::vector<OnecatStream> ts(W);
    for (int r = 0; r < W; ++r) OK(onecat_stream_create(sess[r], 0, &ts[r]));
    std::vector<std::thread> tt;
    for (int r = 0; r < W; ++r) {
      tt.emplace_back([&, r] {
        CK(cudaSetDevice(onecat_session_device_id(sess[r])));
        cudaStream_t cs = reinterpret_cast<OnecatStreamImpl*>(ts[r])->stream;
        const auto a = std::chrono::steady_clock::now();
        if (r != 3) {
          OK(onecat_comm_all_reduce(comm[r], buf[r], buf[r], (size_t)tn,
                                    f32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16, ts[r]));
        }
        CK(cudaStreamSynchronize(cs));
        el[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
      });
    }
    for (auto& t : tt) t.join();
    for (int r = 0; r < 3; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      std::vector<uint32_t> h(tn);
      std::vector<uint16_t> h16(tn);
      if (f32) CK(cudaMemcpy(h.data(), buf[r], (size_t)tn * 4, cudaMemcpyDeviceToHost));
      else CK(cudaMemcpy(h16.data(), buf[r], (size_t)tn * 2, cudaMemcpyDeviceToHost));
      for (int i = 0; i < tn; ++i) {
        const uint32_t b = f32 ? h[i] : h16[i];
        nonnan[r] += f32 ? (b != 0x7FC00000u) : (b != 0x7E00u);
      }
    }
    uint32_t ab = 0;
    {
      int32_t a1, b1, c1;
      OK(onecat_comm_hier_status(comm[0], &a1, &b1, &c1, &ab));
    }
    for (int r = 0; r < W; ++r) {
      const OnecatStatus s2 = onecat_comm_all_reduce(
          comm[r], buf[r], buf[r], (size_t)tn, f32 ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16, ts[r]);
      st2[r] = (int)s2;
    }
    bool pass = ab != 0;
    for (int r = 0; r < 3; ++r) pass = pass && el[r] < 5.0 && nonnan[r] == 0;
    for (int r = 0; r < W; ++r) pass = pass && st2[r] == (int)ONECAT_ERR_ABORTED;
    std::printf("timeout-test %s %s n=%d: return s r0 %.2f r1 %.2f r2 %.2f | abort=%u | non-NaN outputs"
                " r0 %ld r1 %ld r2 %ld | 2nd call status %d %d %d %d (ABORTED=%d) | %s\n",
                mode.c_str(), f32 ? "f32" : "f16", tn, el[0], el[1], el[2], ab, nonnan[0],
                nonnan[1], nonnan[2], st2[0], st2[1], st2[2], st2[3], (int)ONECAT_ERR_ABORTED,
                pass ? "PASS" : "FAIL");
    const long unc = aer_report();
    if (unc) { std::printf("ABORT: new uncorrectable PCIe error\n"); _exit(9); }
    std::fflush(stdout);
    _exit(pass ? 0 : 5);  // comm group is unusable after the abort; skip teardown
  }

  const long busy_us = std::getenv("M4_BUSY_US") ? std::atol(std::getenv("M4_BUSY_US")) : 0;
  if (busy_us > 0) std::printf("# co-residency: %ld us busy kernel (160 x 1024 threads) per replay\n", busy_us);
  struct Rank {
    cudaStream_t st, st2;
    OnecatStream ost;
    void *in, *out, *out2, *add, *sum;
    unsigned* ctr;
    u64 *bad, *hash, *ts;
    cudaGraphExec_t g;
  } R[W];
  const int nb16 = nmax_bytes / 2;  // static-input fill, in FP16 elements
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    Rank& x = R[r];
    OK(onecat_stream_create(sess[r], 0, &x.ost));
    x.st = reinterpret_cast<OnecatStreamImpl*>(x.ost)->stream;
    CK(cudaMalloc(&x.in, (size_t)nmax_bytes));
    x.out = x.in;
    if (!inplace || !check) CK(cudaMalloc(&x.out, (size_t)nmax_bytes));
    x.out2 = x.add = x.sum = nullptr;
    if (ab_off) CK(cudaMalloc(&x.out2, (size_t)nmax_bytes));
    if (adds) {
      CK(cudaMalloc(&x.add, (size_t)nmax_bytes / 2));
      CK(cudaMalloc(&x.sum, (size_t)nmax_bytes));
    }
    CK(cudaMalloc(&x.ctr, 8)); CK(cudaMemset(x.ctr, 0, 4));
    CK(cudaStreamCreateWithFlags(&x.st2, cudaStreamNonBlocking));
    CK(cudaMalloc(&x.bad, 16)); CK(cudaMemset(x.bad, 0, 16));  // [1] = A/B mismatches
    CK(cudaMalloc(&x.hash, (size_t)kRing * 8)); CK(cudaMemset(x.hash, 0, (size_t)kRing * 8));
    CK(cudaMalloc(&x.ts, (size_t)kTsn * 8)); CK(cudaMemset(x.ts, 0, (size_t)kTsn * 8));
    if (!check) gen_k<<<(nb16 + 255) / 256, 256, 0, x.st>>>(x.in, nb16, 0, r, x.ctr, 0, 0, x.hash);
    if (adds) gen_add_k<<<(nmax_bytes / 4 + 255) / 256, 256, 0, x.st>>>(x.add, nmax_bytes / 4, r, x.ctr, 0);
    CK(cudaStreamSynchronize(x.st));
    // One call on group c: plain, bench-cut above the library ceiling, or with the addend.
    auto reduce = [&](OnecatComm c, bool pk, void* out, int kn, int kf) {
      const OnecatDtype ty = kf ? ONECAT_DTYPE_FP32 : ONECAT_DTYPE_FP16;
      size_t ch = 0;
      const long total = (long)kn * (kf ? 4 : 2);
      const int32_t cut = kf ? bench_cut(total, pk, &ch) : 0;
      if (adds && pk) {
        OK(onecat_comm_hier_all_reduce_add_fp32(c, (const float*)x.in, x.add, (float*)out,
                                                (size_t)kn, x.ost));
      } else if (adds) {
        OK(onecat_tensor_add_fp32_fp16((const float*)x.in, x.add, (float*)x.sum, kn, x.ost));
        OK(onecat_comm_all_reduce(c, x.sum, out, (size_t)kn, ty, x.ost));
      } else if (cut > 0) {
        for (int32_t i = 0; i < cut; ++i)
          OK(onecat_comm_all_reduce(c, (const char*)x.in + (size_t)i * ch, (char*)out + (size_t)i * ch,
                                    onecat::comm::hier_chunk_len((size_t)total, ch, cut, i) / 4, ty,
                                    x.ost));
      } else {
        OK(onecat_comm_all_reduce(c, x.in, out, (size_t)kn, ty, x.ost));
      }
    };
    CK(cudaStreamBeginCapture(x.st, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < K; ++k) {
      const int kn = pn[k], kf = pf32[k], gb = (kn + 255) / 256;
      if (check) gen_k<<<gb, 256, 0, x.st>>>(x.in, kn, kf, r, x.ctr, k, neg, x.hash);
      if (check && adds) gen_add_k<<<gb, 256, 0, x.st>>>(x.add, kn, r, x.ctr, k);
      if (!is_null) reduce(comm[r], want_hier && wire, x.out, kn, kf);
      if (check) check_k<<<gb, 256, 0, x.st>>>(x.out, kn, kf, x.ctr, k, pq[k], x.bad, x.hash);
      else ts_k<<<1, 1, 0, x.st>>>(x.ts, x.ctr, k);
      if (ab_off) {
        reduce(comm_off[r], false, x.out2, kn, kf);
        cmp_k<<<gb, 256, 0, x.st>>>(x.out, x.out2, kn, kf, x.ctr, k, neg, x.bad + 1);
      }
    }
    inc_k<<<1, 1, 0, x.st>>>(x.ctr, K);
    cudaGraph_t gr;
    CK(cudaStreamEndCapture(x.st, &gr));
    CK(cudaGraphInstantiate(&x.g, gr, 0));
    CK(cudaGraphDestroy(gr));
  }

  long long c0[W][2];
  for (int r = 0; r < W; ++r)
    for (int c = 0; c < 2; ++c) c0[r][c] = onecat::comm::hier_tp4_block0_calls(comm[r], c);

  const long replays = (iters + K - 1) / K;
  const int chunk = (int)std::max(1L, std::min(replays, 2000L / K));
  std::atomic<int> arrived(0), stop(0);
  std::atomic<long> done(0);
  long cpu_bad = 0, hash_bad = 0, cpu_checked = 0;
  std::vector<std::vector<uint32_t>> last(W, std::vector<uint32_t>(nmax_bytes / 2));
  std::vector<std::vector<u64>> hcopy(W);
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
          if (busy_us > 0) busy_k<<<160, 1024, 0, x.st2>>>(busy_us * 1380LL, x.ctr + 1);
          CK(cudaGraphLaunch(x.g, x.st));
        }
        CK(cudaStreamSynchronize(x.st));
        if (busy_us > 0) CK(cudaStreamSynchronize(x.st2));
        const long s_lo = (rp + 1) * K, s_hi = (rp + 1 + qn) * K;  // calls in this chunk
        const int lk = (int)((s_hi - 1) % K), ln = pn[lk], lf = pf32[lk];
        if (check) {
          std::vector<uint16_t> h16;
          if (lf) {
            CK(cudaMemcpy(last[r].data(), x.out, (size_t)ln * 4, cudaMemcpyDeviceToHost));
          } else {
            h16.resize(ln);
            CK(cudaMemcpy(h16.data(), x.out, (size_t)ln * 2, cudaMemcpyDeviceToHost));
            for (int i = 0; i < ln; ++i) last[r][i] = h16[i];
          }
          hcopy[r].resize(s_hi - s_lo);
          const long lo = s_lo % kRing, cnt = s_hi - s_lo, first = std::min(cnt, kRing - lo);
          CK(cudaMemcpy(hcopy[r].data(), x.hash + lo, first * 8, cudaMemcpyDeviceToHost));
          if (cnt > first)
            CK(cudaMemcpy(hcopy[r].data() + first, x.hash, (cnt - first) * 8,
                          cudaMemcpyDeviceToHost));
        }
        barrier(gen);
        if (r == 0) {
          for (int p = 0; p < W; ++p) {
            int32_t a, b, c;
            uint32_t ab = 0;
            OK(onecat_comm_hier_status(comm[p], &a, &b, &c, &ab));
            if (ab_off && !ab) OK(onecat_comm_hier_status(comm_off[p], &a, &b, &c, &ab));
            if (ab) stop = 6;
          }
          if (check) {
            for (long s = s_lo; s < s_hi; ++s)
              for (int p = 1; p < W; ++p) hash_bad += hcopy[p][s - s_lo] != hcopy[0][s - s_lo];
            const uint32_t s_last = (uint32_t)(s_hi - 1);
            for (int i = 0; i < ln; ++i) {
              const uint32_t want = ref_bits(lf, (uint32_t)i, s_last, pq[lk], ln);
              for (int p = 0; p < W; ++p) cpu_bad += last[p][i] != want;
            }
            cpu_checked++;
          }
          if (aer_unc() != unc0) stop = 9;
          done = rp + qn;
          if (maxsec > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                                    .count() >= maxsec)
            stop = 1;
          if (mixed && (rp / chunk) % 500 == 499)
            std::printf("  progress %ld calls %.0f s | hash-mismatch %ld | cpu-ref wrong %ld\n",
                        (rp + qn) * K,
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                        hash_bad, cpu_bad);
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
  std::vector<double> rep[2], one[2];  // per dtype: mean of each replay, every call (all ranks)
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
      for (size_t rp = 1; rp * K < tot; ++rp) {
        double rs[2] = {0, 0};
        long rn[2] = {0, 0};
        for (int k = 1; k < K; ++k) {
          const double v = (double)(long long)(t[rp * K + k] - t[rp * K + k - 1]) / 1e3;
          const int c = pf32[k] ? 1 : 0;
          one[c].push_back(v);
          rs[c] += v;
          ++rn[c];
        }
        for (int c = 0; c < 2; ++c) if (rn[c]) rep[c].push_back(rs[c] / (double)rn[c]);
      }
      for (size_t k = K; k < tot; ++k)
        if (k % K != 0) {  // same replay, consecutive calls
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
  if (!check)
    for (int c = 0; c < 2; ++c)
      if (!rep[c].empty())
        std::printf("  dist %s f32pack=%d bare=%d %s %ld B: replay-mean median [min-max] %s us | per-call median "
                    "[min-max] %s us | %zu replays x ranks\n",
                    mode.c_str(), pack, bare, c ? "f32" : "f16",
                    (long)pn[c == 1 && !pf32[0] ? 1 : 0] * (c ? 4 : 2), med_range(rep[c]).c_str(),
                    med_range(one[c]).c_str(), rep[c].size());
  // Route check: block-0 counters advance once per hierarchical launch of that class.
  long route_bad = 0;
  if (want_hier) {
    long want[2] = {0, 0};
    for (int k = 0; k < K; ++k) want[pf32[k]] += launches((long)pn[k] * (pf32[k] ? 4 : 2), pf32[k]);
    const long reps = done.load() + 1;  // + warm-up replay
    long long g[2] = {0, 0};
    for (int r = W - 1; r >= 0; --r)
      for (int c = 0; c < 2; ++c) {
        g[c] = onecat::comm::hier_tp4_block0_calls(comm[r], c) - c0[r][c];
        route_bad += g[c] != want[c] * reps;
      }
    std::printf("  route: f32pack state %d | hier launches rank 0: f16 %lld (want %ld) f32 %lld (want %ld)\n",
                onecat::comm::hier_tp4_f32pack_state(comm[0]), g[0], want[0] * reps, g[1],
                want[1] * reps);
  }
  uint32_t aborted = 0;
  for (int r = 0; r < W; ++r) {
    int32_t a, b, c;
    uint32_t ab = 0;
    OK(onecat_comm_hier_status(comm[r], &a, &b, &c, &ab));
    aborted |= ab;
    if (ab_off) {
      OK(onecat_comm_hier_status(comm_off[r], &a, &b, &c, &ab));
      aborted |= ab;
    }
  }
  std::printf(
      "%-9s %s %6ld B: %s mean %.2f p50 %.2f p99 %.2f max %.1f us | wall/call %.2f us | calls %ld | "
      "wrong %llu | hash-mismatch %ld | cpu-ref %ld wrong in %ld checks | vs-off mismatch %llu%s | "
      "route %s%s%s%s\n",
      mode.c_str(), dt.c_str(), bytes, check ? "(check run, no timer)" : "in-graph",
      mean, p50, p99, mx, calls ? el * 1e6 / (double)calls : 0.0, calls, bad, hash_bad, cpu_bad,
      cpu_checked, bad_ab, ab_off ? "" : " (n/a)",
      want_hier ? (route_bad ? "WRONG" : "ok") : "n/a", aborted ? " ABORTED(spin timeout)" : "",
      stop.load() == 9 ? " STOPPED(new uncorrectable AER)" : "",
      neg == 1 ? " (negative control: wrong must be > 0)"
               : (neg == 3 ? " (compare control: vs-off mismatch must be > 0)" : ""));
  const long unc = aer_report();
  for (int r = 0; r < W; ++r) onecat_comm_destroy(comm[r]);
  for (int r = 0; ab_off && r < W; ++r) onecat_comm_destroy(comm_off[r]);
  if (unc || stop.load() == 9) { std::printf("ABORT: new uncorrectable PCIe error\n"); return 9; }
  if (aborted) return 6;
  if (stop.load() != 0 && stop.load() != 1) return 6;
  if (neg == 1) return (bad && !bad_ab && !route_bad) ? 0 : 7;
  if (neg == 3) return (bad_ab && !bad && !route_bad) ? 0 : 7;
  return (bad || hash_bad || cpu_bad || bad_ab || route_bad) ? 5 : 0;
}
