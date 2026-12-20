// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU correctness + timing harness for the pipelined pair-first TP4
// prefill collectives (comm/nvlink_prefill_bulk.cu) against the flat host-mapped
// path. NOT a CTest. Run it only under the lab GPU lock with the GATE 3 watcher and
// AER snapshots (lab-notes/optb/prefill-comm/SAFETY-RUN.md). MODE pair is a P2P run:
// it needs the auditor's go (checkpoint 8, section 2, condition 5) first.
//
// usage: bench_prefill_comm MODE KIND N ITERS CHECK NEG [INPLACE] [MAXSEC] [BUSY] [PRIO]
//   MODE  flat | host | pair  (flat: bulk path off, flat collectives only)
//   KIND  ag | a2a : every call all_gather / all_to_all, N bytes per slice
//         ar32 | ar16 : every call all_reduce FP32 / FP16, N elements
//         engine : the collectives of one 512-token DeepSeek V4.1 TP4 prefill chunk
//                  (N ignored), in layer order: Engram all_gather 512 x 12,800 B on
//                  layers 1 and 14; indexer Q all_gather 512 x 2,048 B, W 512 x 32 B
//                  (flat: below the size rule) and top-k pairs 512 x 4,096 B on the
//                  index layers 2/8/14/20/24/28/32/36; DCP on layers 2..39 in chunks of
//                  240/240/32 rows: Q all_gather rows x 16,384 B, O+LSE all_to_all
//                  rows x 16,448 B; MLA output all_reduce FP16 and MoE all_reduce FP32,
//                  512 x 5,120 elements, every layer; one embedding all_reduce FP16
//         mix    : random op and size, slices 64 KiB..N bytes, all_reduce up to N/4
//                  elements (odd sizes and offsets included)
//         cap    : size rule and routing: calls just below and above each limit
//         ovx    : W13 OV-2 option 3 (flat only, timing only): flat all_reduce FP16 / FP32
//                  at the 512-row chunk (512 x 5,120) and the 256-row micro-batch
//                  (256 x 5,120) sizes, two of each per graph after one lead call
//   ITERS total calls (rounded up to whole graphs)
//   CHECK 1 = fresh inputs every call; all_gather / all_to_all: every output byte
//             checked against the generator; every op: the same call run again on the
//             flat path (bypass) from the same inputs into a second buffer and compared
//             byte for byte (A/B). CPU check of the last all_gather / all_to_all call
//             of every chunk (from a copy taken right after that call in the graph:
//             later calls of the graph reuse the output buffer).
//         0 = timing only (static inputs, globaltimer stamp after every call)
//   NEG   1 = negative control: on rank 1, every 16th call, one input byte is flipped
//             between the bulk call and the flat call (A/B must report mismatches)
//         2 = timeout test: rank 3 skips one bulk call; ranks 0-2 must return within
//             5 s with the abort word set and only 0xFF outputs, and the next call on
//             every rank must return ONECAT_ERR_ABORTED
//   INPLACE 1 = all_gather in place (send = recv + rank * S), all_reduce in place
//   MAXSEC stop after this many seconds of replay (0 = run all ITERS)
//   BUSY  none | gemm | mem (given: the comm stream is created high-priority). gemm / mem:
//         every rank runs a busy load on a default-priority stream beside the comm graph
//         replays: gemm = onecat_gemm_fp16 m 256 n 6,144 k 5,120 FP32 accumulate (the dense
//         tensor-core work of a 256-row micro-batch), mem = a 1 GiB read stream (the weight
//         reads of a micro-batch's MoE). The load is first timed alone for ~1 s, then beside
//         the comm replays; both per-launch times are reported (busy slowdown).
//   PRIO  hi (default) | eq: with BUSY given, eq creates the comm stream at default priority,
//         the same as the busy stream (tests whether the priority causes the busy slowdown)
// exit: 0 ok, 4 mode not active, 5 wrong data or route, 6 timeout/abort, 7 negative
//       control not detected, 9 new uncorrectable AER, 2 bad args, 3 CUDA/API error
#define PC_PROTOCOL_ONLY 1
#include "comm/nvlink_prefill_bulk.cuh"
#include "onecat/comm.h"
#include "onecat/ops_gemm.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"

#include <string>

namespace onecat::comm {  // internal lib1cat_sm70 symbols
bool pc_parse_ops(const std::string& s, uint32_t* ops) noexcept;
bool prefill_comm_fits(int op, uint64_t n, size_t elem_bytes) noexcept;
OnecatStatus prefill_bulk_all_gather(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_bytes, OnecatStream stream);
OnecatStatus prefill_bulk_all_reduce(OnecatComm comm, const void* send, void* recv, size_t count,
                                     OnecatDtype dtype, OnecatStream stream);
void prefill_bulk_bypass(OnecatComm comm, bool on);
long long prefill_bulk_block0_rounds(OnecatComm comm);
}  // namespace onecat::comm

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
#include <map>
#include <string>
#include <thread>
#include <vector>

using onecat::comm::kPcAllGather;
using onecat::comm::kPcAllReduceF16;
using onecat::comm::kPcAllReduceF32;
using onecat::comm::kPcAllToAll;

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
// Byte b of what rank src sends to rank dst (all_gather: dst = 0) in call s.
__host__ __device__ inline uint8_t gen_byte(int src, int dst, uint32_t b, uint32_t s) {
  return (uint8_t)mix32(b * 0x9E3779B1u ^ mix32(s * 16u + (uint32_t)(src * 4 + dst) + 0x5151u));
}
// Finite all_reduce inputs: FP32 with exponents 2^-12..2^3, FP16 with |x| < 4096.
__device__ inline float gen_f32(int r, uint32_t i, uint32_t s) {
  const uint32_t h = mix32(i * 0x9E3779B1u ^ mix32(s * 16u + (uint32_t)r + 0x7171u));
  const float m = (float)(h & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f;
  return ldexpf(m, (int)((h >> 24) & 15u) - 11);
}
__device__ inline uint16_t gen_f16(int r, uint32_t i, uint32_t s) {
  uint32_t h = mix32(i * 0x85EBCA77u ^ mix32(s * 16u + (uint32_t)r + 0x9191u)) & 0xFFFFu;
  if (((h >> 10) & 31u) > 25u) h &= 0xE3FFu;  // keep exponent <= 24 (|x| < 4096)
  return (uint16_t)h;
}

struct Call {
  int op;     // PcOp
  long n;     // slice bytes (ag / a2a) or elements (ar)
  int off;    // byte offset of every buffer
  int tag;    // label index for the timing table
};
__host__ __device__ inline long call_in_bytes(const Call& c) {
  if (c.op == kPcAllToAll) return 4 * c.n;
  if (c.op == kPcAllGather) return c.n;
  return c.n * (c.op == kPcAllReduceF16 ? 2 : 4);
}
__host__ __device__ inline long call_out_bytes(const Call& c) {
  if (c.op == kPcAllGather || c.op == kPcAllToAll) return 4 * c.n;
  return call_in_bytes(c);
}

__global__ void gen_k(uint8_t* in, Call c, int r, const unsigned* ctr, int k) {
  const uint32_t s = *ctr + (unsigned)k;
  const long stride = (long)gridDim.x * blockDim.x;
  if (c.op == kPcAllReduceF32) {
    float* f = reinterpret_cast<float*>(in);
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < c.n; i += stride) {
      const float v = gen_f32(r, (uint32_t)i, s);
      memcpy(f + i, &v, 4);  // in may be only 2-byte aligned (offset tests)
    }
    return;
  }
  if (c.op == kPcAllReduceF16) {
    for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < c.n; i += stride) {
      const uint16_t v = gen_f16(r, (uint32_t)i, s);
      memcpy(in + 2 * i, &v, 2);
    }
    return;
  }
  const long n = c.op == kPcAllToAll ? 4 * c.n : c.n;
  for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const int dst = c.op == kPcAllToAll ? (int)(i / c.n) : 0;
    const uint32_t b = (uint32_t)(c.op == kPcAllToAll ? i % c.n : i);
    in[i] = gen_byte(r, dst, b, s);
  }
}
__global__ void flip_k(uint8_t* p, const unsigned* ctr, int k, long n) {
  const uint32_t s = *ctr + (unsigned)k;
  if ((s & 15u) == 5u && threadIdx.x == 0 && blockIdx.x == 0) p[(s * 7919u) % (uint32_t)n] ^= 0x10u;
}
// gather/a2a: out[i*S + b] == byte b of what rank i sent to r; every op: out == out2.
__global__ void check_k(const uint8_t* out, const uint8_t* out2, Call c, int r,
                        const unsigned* ctr, int k, u64* bad, u64* bad_ab) {
  const uint32_t s = *ctr + (unsigned)k;
  const long n = call_out_bytes(c);
  const bool gen = c.op == kPcAllGather || c.op == kPcAllToAll;
  for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
    if (gen) {
      const int src = (int)(i / c.n);
      const uint8_t want = gen_byte(src, c.op == kPcAllToAll ? r : 0, (uint32_t)(i % c.n), s);
      if (out[i] != want) atomicAdd(bad, 1ull);
    }
    if (out2 && out2[i] != out[i]) atomicAdd(bad_ab, 1ull);
  }
}
__global__ void ts_k(u64* ts, const unsigned* ctr, int k) {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  ts[(*ctr + (unsigned)k) % kTsn] = t;
}
__global__ void inc_k(unsigned* c, int k) { *c += (unsigned)k; }
// Busy loads (BUSY gemm / mem).
__global__ void busy_mem_k(const float4* p, long per_block, float* sink) {
  const float4* q = p + (long)blockIdx.x * per_block;
  float acc = 0.f;
  for (long i = threadIdx.x; i < per_block; i += blockDim.x) {
    const float4 v = __ldg(q + i);
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc == 1234.5f) sink[0] = acc;  // keeps the loads; never true for the fill below
}
__global__ void busy_fill_k(__half* p, long n) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x)
    p[i] = __float2half((float)(mix32((uint32_t)i) & 1023u) * (1.0f / 1024.0f) - 0.5f);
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
                             OnecatStream st) {
  switch (k.op) {
    case kPcAllGather:
      return onecat_comm_all_gather(c, in, out, (size_t)k.n, ONECAT_DTYPE_UINT8, st);
    case kPcAllToAll:
      return onecat_comm_all_to_all(c, in, out, (size_t)k.n, ONECAT_DTYPE_UINT8, st);
    case kPcAllReduceF32:
      return onecat_comm_all_reduce(c, in, out, (size_t)k.n, ONECAT_DTYPE_FP32, st);
    default:
      return onecat_comm_all_reduce(c, in, out, (size_t)k.n, ONECAT_DTYPE_FP16, st);
  }
}
// A call takes the bulk path when its op is in the ONECAT_PREFILL_COMM_OPS mask
// and it fits the size rule.
static bool bulk_route(const Call& c, size_t max_bytes, uint32_t ops) {
  if ((onecat::comm::pc_op_bit(c.op) & ops) == 0u) return false;
  const size_t eb = c.op == kPcAllReduceF16 ? 2 : c.op == kPcAllReduceF32 ? 4 : 1;
  const size_t bytes = c.op == kPcAllGather || c.op == kPcAllToAll ? (size_t)c.n : (size_t)c.n * eb;
  return onecat::comm::prefill_comm_fits(c.op, (uint64_t)c.n, eb) && bytes <= max_bytes;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s MODE KIND N ITERS CHECK NEG [INPLACE] [MAXSEC]\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1], kind = argv[2];
  const long N = std::atol(argv[3]);
  const long iters = std::atol(argv[4]);
  const int check = std::atoi(argv[5]);
  const int neg = std::atoi(argv[6]);
  const int inplace = argc > 7 ? std::atoi(argv[7]) : 0;
  const double maxsec = argc > 8 ? std::atof(argv[8]) : 0.0;
  const std::string busy = argc > 9 ? argv[9] : "";
  const std::string prio = argc > 10 ? argv[10] : "hi";
  const bool hi_prio = !busy.empty() && prio == "hi";
  const bool busy_on = busy == "gemm" || busy == "mem";
  const bool bulk = mode == "host" || mode == "pair";

  std::vector<std::string> labels;
  auto lab = [&](const std::string& s) {
    for (size_t i = 0; i < labels.size(); ++i) if (labels[i] == s) return (int)i;
    labels.push_back(s);
    return (int)labels.size() - 1;
  };
  std::vector<Call> plan;
  bool plan_ok = mode == "flat" || bulk;
  if (kind == "ag" || kind == "a2a" || kind == "ar32" || kind == "ar16") {
    const int op = kind == "ag" ? kPcAllGather : kind == "a2a" ? kPcAllToAll
                   : kind == "ar32" ? kPcAllReduceF32 : kPcAllReduceF16;
    for (int k = 0; k < 8; ++k) plan.push_back({op, N, 0, lab(kind)});
    plan_ok = plan_ok && N >= 1 && N <= (64L << 20);
  } else if (kind == "engine") {
    const int L_eng = lab("engram ag 512x12800"), L_iq = lab("idx Q ag 512x2048"),
              L_iw = lab("idx W ag 512x32 (flat)"), L_ip = lab("idx pairs ag 512x4096"),
              L_q240 = lab("dcp Q ag 240x16384"), L_q32 = lab("dcp Q ag 32x16384"),
              L_o240 = lab("dcp O a2a 240x16448"), L_o32 = lab("dcp O a2a 32x16448"),
              L_mla = lab("mla ar16 512x5120"), L_moe = lab("moe ar32 512x5120"),
              L_emb = lab("embed ar16 512x5120");
    plan.push_back({kPcAllReduceF16, 512L * 5120, 0, L_emb});
    for (int l = 0; l < 40; ++l) {
      const bool idx = l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36;
      if (l == 1 || l == 14) plan.push_back({kPcAllGather, 512L * 12800, 0, L_eng});
      if (idx) {
        plan.push_back({kPcAllGather, 512L * 2048, 0, L_iq});
        plan.push_back({kPcAllGather, 512L * 32, 0, L_iw});
        plan.push_back({kPcAllGather, 512L * 4096, 0, L_ip});
      }
      if (l >= 2) {
        for (int ch = 0; ch < 3; ++ch) {
          const long rows = ch < 2 ? 240 : 32;
          plan.push_back({kPcAllGather, rows * 16384, 0, ch < 2 ? L_q240 : L_q32});
          plan.push_back({kPcAllToAll, rows * 16448, 0, ch < 2 ? L_o240 : L_o32});
        }
      }
      plan.push_back({kPcAllReduceF16, 512L * 5120, 0, L_mla});
      plan.push_back({kPcAllReduceF32, 512L * 5120, 0, L_moe});
    }
  } else if (kind == "mix") {
    uint32_t lcg = 0x2468ACE1u;
    auto rnd = [&](uint32_t m) { lcg = lcg * 1664525u + 1013904223u; return mix32(lcg) % m; };
    for (int k = 0; k < 63; ++k) {  // odd count: counter parity shifts every replay
      const int op = (int)rnd(4u);
      long n;
      if (op <= kPcAllToAll) n = 65536 + (long)rnd((uint32_t)std::max(1L, N - 65536));
      else n = 131073 + (long)rnd((uint32_t)std::max(1L, N / 4 - 131073));
      // offsets: FP32 keeps 4-byte alignment (the flat FP32 path needs it), FP16 even
      const int off = rnd(2u) ? 0 : (op == kPcAllReduceF32 ? 4 : 2) * (int)rnd(8u);
      plan.push_back({op, n, off, lab("mix")});
    }
    plan_ok = plan_ok && N >= 4L * 131073 && N <= (16L << 20);
  } else if (kind == "cap") {
    // Below / at the lower limits (flat), at / above the upper limit (bulk / flat).
    plan.push_back({kPcAllGather, 65535, 0, lab("ag 65535 flat")});
    plan.push_back({kPcAllGather, 65536, 0, lab("ag 65536 bulk")});
    plan.push_back({kPcAllToAll, 65535, 0, lab("a2a 65535 flat")});
    plan.push_back({kPcAllToAll, 65536, 0, lab("a2a 65536 bulk")});
    plan.push_back({kPcAllReduceF32, 131072, 0, lab("ar32 131072 flat")});
    plan.push_back({kPcAllReduceF32, 131073, 0, lab("ar32 131073 bulk")});
    plan.push_back({kPcAllReduceF16, 131072, 0, lab("ar16 131072 flat")});
    plan.push_back({kPcAllReduceF16, 131073, 0, lab("ar16 131073 bulk")});
  } else if (kind == "ovx") {
    const int L_lead = lab("lead ar16 256x5120");
    const int L[4] = {lab("ar16 512x5120"), lab("ar32 512x5120"), lab("ar16 256x5120"),
                      lab("ar32 256x5120")};
    plan.push_back({kPcAllReduceF16, 256L * 5120, 0, L_lead});
    for (int rep = 0; rep < 2; ++rep)
      for (int j = 0; j < 4; ++j)
        plan.push_back({j % 2 ? kPcAllReduceF32 : kPcAllReduceF16, (j < 2 ? 512L : 256L) * 5120, 0,
                        L[j]});
    plan_ok = mode == "flat" && check == 0;
  } else {
    plan_ok = false;
  }
  if (!busy.empty() && !busy_on && busy != "none") plan_ok = false;
  if (prio != "hi" && prio != "eq") plan_ok = false;
  if (busy_on && (check || mode != "flat")) plan_ok = false;
  const int K = (int)plan.size();
  if (!plan_ok || iters <= 0 || neg < 0 || neg > 2 || (neg && !check && neg != 2) ||
      (neg == 2 && !bulk)) {
    std::fprintf(stderr, "bad args\n");
    return 2;
  }
  long max_in = 0, max_out = 0;
  for (const Call& c : plan) {
    max_in = std::max(max_in, call_in_bytes(c) + 256);
    max_out = std::max(max_out, call_out_bytes(c) + 256);
  }
  setenv("ONECAT_PREFILL_COMM", bulk ? mode.c_str() : "off", 1);
  const char* pe = std::getenv("ONECAT_PREFILL_COMM_PIECE");
  const char* se = std::getenv("ONECAT_PREFILL_COMM_SLOTS");
  const char* me = std::getenv("ONECAT_PREFILL_COMM_MAX_BYTES");
  const int piece = pe && *pe ? std::atoi(pe) : (int)onecat::comm::kPcPieceDefault;
  const int slots = se && *se ? std::atoi(se) : (int)(onecat::comm::kPcRoundBytes / (size_t)piece);
  const size_t max_bytes = me && *me ? (size_t)std::atoll(me) : onecat::comm::kPcMaxCallBytes;
  // Same parser as the library; a bad list turns the library off (rc 4 below),
  // so the mask does not matter then.
  const char* oe = std::getenv("ONECAT_PREFILL_COMM_OPS");
  uint32_t ops = onecat::comm::kPcOpAll;
  if (oe && *oe && !onecat::comm::pc_parse_ops(oe, &ops)) ops = 0u;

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
  int32_t pmode[W], ppiece[W];
  uint32_t pab[W];
  for (int r = 0; r < W; ++r) OK(onecat_comm_prefill_comm_status(comm[r], &pmode[r], &ppiece[r], &pab[r]));
  for (int r = 0; r < W; ++r) {
    const int want = mode == "pair" ? 2 : mode == "host" ? 1 : 0;
    if (pmode[r] != want || (bulk && ppiece[r] != piece)) {
      std::printf("mode %s not active on rank %d (status mode=%d piece=%d)\n", mode.c_str(), r,
                  pmode[r], ppiece[r]);
      return 4;
    }
  }
  if (kind == "cap") {
    bool fit_ok = true;
    for (const Call& c : plan) {
      const bool want = c.op == kPcAllGather || c.op == kPcAllToAll ? c.n >= 65536 : c.n > 131072;
      fit_ok = fit_ok &&
               bulk_route(c, onecat::comm::kPcMaxCallBytes, onecat::comm::kPcOpAll) == want;
    }
    fit_ok = fit_ok && !onecat::comm::prefill_comm_fits(kPcAllGather, (64ull << 20) + 1, 1) &&
             !onecat::comm::prefill_comm_fits(kPcAllReduceF32, (16ull << 20) + 1, 4) &&
             !onecat::comm::prefill_comm_fits(kPcAllReduceF16, 200000, 4);
    // Calls outside the rule are refused before any GPU work (lone calls are safe).
    alignas(256) static uint8_t hb[2][256];
    const int s1 = (int)onecat::comm::prefill_bulk_all_gather(comm[0], hb[0], hb[1], 65535, nullptr);
    const int s2 = (int)onecat::comm::prefill_bulk_all_reduce(comm[0], hb[0], hb[1], 131072,
                                                              ONECAT_DTYPE_FP32, nullptr);
    const int s3 = (int)onecat::comm::prefill_bulk_all_reduce(comm[0], hb[0], hb[1], 200000,
                                                              ONECAT_DTYPE_BF16, nullptr);
    const int U = (int)ONECAT_ERR_UNSUPPORTED;
    const bool st_ok = s1 == U && s2 == U && s3 == U;
    std::printf("cap: prefill_comm_fits %s | direct bulk calls ag 65535 -> %d, ar32 131072 -> %d, "
                "bf16 -> %d (UNSUPPORTED = %d) %s\n",
                fit_ok ? "OK" : "WRONG", s1, s2, s3, U, st_ok ? "OK" : "WRONG");
    if (!fit_ok || !st_ok) return 5;
  }
  long n_bulk = 0;
  for (const Call& c : plan) n_bulk += bulk && bulk_route(c, max_bytes, ops);
  std::printf("# mode=%s piece=%d slots=%d max_bytes=%zu kind=%s K=%d (bulk-routed %ld) inplace=%d "
              "check=%d neg=%d ops=0x%x busy=%s comm_prio=%s\n",
              mode.c_str(), piece, slots, max_bytes, kind.c_str(), K, n_bulk, inplace, check, neg,
              ops, busy.empty() ? "-" : busy.c_str(), hi_prio ? "high" : "default");

  if (neg == 2) {  // ---- timeout / sticky-abort test (no graphs) ----
    const Call c{kPcAllGather, 3 * 65536, 0, 0};
    std::vector<double> el(W, 0.0);
    std::vector<long> nonff(W, 0);
    std::vector<int> st2(W, 0);
    std::vector<uint8_t*> in(W), out(W);
    std::vector<OnecatStream> ts(W);
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      CK(cudaMalloc(&in[r], (size_t)c.n));
      CK(cudaMalloc(&out[r], 4 * (size_t)c.n));
      CK(cudaMemset(in[r], 0x11, (size_t)c.n));
      CK(cudaMemset(out[r], 0x22, 4 * (size_t)c.n));
      OK(onecat_stream_create(sess[r], 0, &ts[r]));
    }
    std::vector<std::thread> tt;
    for (int r = 0; r < W; ++r) {
      tt.emplace_back([&, r] {
        CK(cudaSetDevice(onecat_session_device_id(sess[r])));
        cudaStream_t cs = reinterpret_cast<OnecatStreamImpl*>(ts[r])->stream;
        const auto a = std::chrono::steady_clock::now();
        if (r != 3) OK(run_call(comm[r], c, in[r], out[r], ts[r]));
        CK(cudaStreamSynchronize(cs));
        el[r] = std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
      });
    }
    for (auto& t : tt) t.join();
    for (int r = 0; r < 3; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      std::vector<uint8_t> h(4 * (size_t)c.n);
      CK(cudaMemcpy(h.data(), out[r], h.size(), cudaMemcpyDeviceToHost));
      for (uint8_t b : h) nonff[r] += b != 0xFFu;
    }
    uint32_t ab = 0;
    {
      int32_t a1, b1;
      OK(onecat_comm_prefill_comm_status(comm[0], &a1, &b1, &ab));
    }
    for (int r = 0; r < W; ++r) st2[r] = (int)run_call(comm[r], c, in[r], out[r], ts[r]);
    bool pass = ab != 0;
    for (int r = 0; r < 3; ++r) pass = pass && el[r] < 5.0 && nonff[r] == 0;
    for (int r = 0; r < W; ++r) pass = pass && st2[r] == (int)ONECAT_ERR_ABORTED;
    std::printf("timeout-test %s ag %ld B: return s r0 %.2f r1 %.2f r2 %.2f | abort=%u | non-0xFF "
                "output bytes r0 %ld r1 %ld r2 %ld | 2nd call status %d %d %d %d (ABORTED=%d) | %s\n",
                mode.c_str(), c.n, el[0], el[1], el[2], ab, nonff[0], nonff[1], nonff[2], st2[0],
                st2[1], st2[2], st2[3], (int)ONECAT_ERR_ABORTED, pass ? "PASS" : "FAIL");
    const long unc = aer_report();
    if (unc) { std::printf("ABORT: new uncorrectable PCIe error\n"); _exit(9); }
    std::fflush(stdout);
    _exit(pass ? 0 : 5);  // the comm group is unusable after the abort; skip teardown
  }

  const bool ab_flat = check && bulk;
  // CPU check: the last gather / all_to_all call of the graph, all ranks. Later calls of the
  // graph (engine: the layer's all_reduces; cap / mix: all_reduces) write over the shared
  // output buffer, so the graph copies this call's output to `snap` right after the call.
  int lk = -1;
  for (int k = K - 1; k >= 0; --k)
    if (plan[k].op == kPcAllGather || plan[k].op == kPcAllToAll) { lk = k; break; }
  struct Rank {
    cudaStream_t st;
    OnecatStream ost;
    uint8_t *in, *out, *in2, *out2, *snap;
    unsigned* ctr;
    u64 *bad, *bad_ab, *ts;
    cudaGraphExec_t g;
  } R[W];
  long long rounds0[W];
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    Rank& x = R[r];
    OK(onecat_stream_create(sess[r], hi_prio ? 1 : 0, &x.ost));
    x.st = reinterpret_cast<OnecatStreamImpl*>(x.ost)->stream;
    CK(cudaMalloc(&x.out, (size_t)(max_out + max_in)));
    x.in = x.out + max_out;
    x.out2 = x.in2 = x.snap = nullptr;
    if (check && lk >= 0) CK(cudaMalloc(&x.snap, (size_t)call_out_bytes(plan[lk])));
    if (ab_flat) {
      CK(cudaMalloc(&x.out2, (size_t)(max_out + max_in)));
      x.in2 = x.out2 + max_out;
    }
    CK(cudaMalloc(&x.ctr, 8)); CK(cudaMemset(x.ctr, 0, 8));
    CK(cudaMalloc(&x.bad, 16)); CK(cudaMemset(x.bad, 0, 16));
    x.bad_ab = x.bad + 1;
    CK(cudaMalloc(&x.ts, (size_t)kTsn * 8)); CK(cudaMemset(x.ts, 0, (size_t)kTsn * 8));
    // Buffers of call c: ar in place -> in = out; ag in place -> in = out + r * S.
    auto bufs = [&](const Call& c, uint8_t* base_out, uint8_t* base_in, uint8_t** pin, uint8_t** pout) {
      const bool ar = c.op == kPcAllReduceF32 || c.op == kPcAllReduceF16;
      *pout = base_out + c.off;
      if (inplace && ar) *pin = *pout;
      else if (inplace && c.op == kPcAllGather) *pin = *pout + (size_t)r * (size_t)c.n;
      else *pin = base_in + c.off;
    };
    if (!check) {
      for (int k = 0; k < K; ++k) {
        uint8_t *in, *out;
        bufs(plan[k], x.out, x.in, &in, &out);
        gen_k<<<64, 256, 0, x.st>>>(in, plan[k], r, x.ctr, 0);
      }
    }
    CK(cudaStreamSynchronize(x.st));
    CK(cudaStreamBeginCapture(x.st, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < K; ++k) {
      const Call& c = plan[k];
      uint8_t *in, *out, *in2 = nullptr, *out2 = nullptr;
      bufs(c, x.out, x.in, &in, &out);
      const long ib = call_in_bytes(c), ob = call_out_bytes(c);
      const int gb = (int)std::min(160L, (ob + 255) / 256);
      if (check) gen_k<<<gb, 256, 0, x.st>>>(in, c, r, x.ctr, k);
      if (ab_flat) {  // flat copy of the same inputs (taken before an in-place call)
        bufs(c, x.out2, x.in2, &in2, &out2);
        CK(cudaMemcpyAsync(in2, in, (size_t)ib, cudaMemcpyDeviceToDevice, x.st));
        if (neg == 1 && r == 1) flip_k<<<1, 32, 0, x.st>>>(in2, x.ctr, k, ib);
      }
      OK(run_call(comm[r], c, in, out, x.ost));
      if (ab_flat) {
        onecat::comm::prefill_bulk_bypass(comm[r], true);
        OK(run_call(comm[r], c, in2, out2, x.ost));
        onecat::comm::prefill_bulk_bypass(comm[r], false);
      }
      if (check) {
        check_k<<<gb, 256, 0, x.st>>>(out, out2, c, r, x.ctr, k, x.bad, x.bad_ab);
        if (k == lk) CK(cudaMemcpyAsync(x.snap, out, (size_t)ob, cudaMemcpyDeviceToDevice, x.st));
      } else {
        ts_k<<<1, 1, 0, x.st>>>(x.ts, x.ctr, k);
      }
    }
    inc_k<<<1, 1, 0, x.st>>>(x.ctr, K);
    cudaGraph_t gr;
    CK(cudaStreamEndCapture(x.st, &gr));
    CK(cudaGraphInstantiate(&x.g, gr, 0));
    CK(cudaGraphDestroy(gr));
  }
  for (int r = 0; r < W; ++r) rounds0[r] = onecat::comm::prefill_bulk_block0_rounds(comm[r]);

  // ---- BUSY load: buffers, one default-priority stream per rank ----
  const int BM = 256, BN = 6144, BK = 5120;
  const long mem_blocks = 8192, mem_per_block = 8192;  // float4s: 8192 x 128 KiB = 1 GiB
  struct BusyRank {
    OnecatStream ost;
    cudaStream_t st;
    __half *a, *b, *c;
    float4* mem;
    float* sink;
    cudaEvent_t e0, e1;
    int per_batch;
    std::vector<double> alone, beside;  // ms per launch, one entry per batch
  } BR[W];
  std::atomic<int> comm_state(0);  // 0 not started, 1 replaying, 2 done
  std::atomic<int> busy_ready(0);
  auto busy_batch = [&](int r) -> double {
    BusyRank& b = BR[r];
    CK(cudaEventRecord(b.e0, b.st));
    for (int i = 0; i < b.per_batch; ++i) {
      if (busy == "gemm") {
        OnecatGemmFp16Desc d{};
        d.a = b.a; d.b = b.b; d.c = b.c; d.m = BM; d.n = BN; d.k = BK;
        d.alpha = 1.f; d.beta = 0.f; d.out_fp32 = false; d.accumulate_fp32 = true;
        OK(onecat_gemm_fp16(sess[r], &d, b.ost));
      } else {
        busy_mem_k<<<(unsigned)mem_blocks, 256, 0, b.st>>>(b.mem, mem_per_block, b.sink);
      }
    }
    CK(cudaEventRecord(b.e1, b.st));
    CK(cudaEventSynchronize(b.e1));
    float ms = 0.f;
    CK(cudaEventElapsedTime(&ms, b.e0, b.e1));
    return (double)ms / b.per_batch;
  };
  std::vector<std::thread> bth;
  if (busy_on) {
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      BusyRank& b = BR[r];
      OK(onecat_stream_create(sess[r], 0, &b.ost));
      b.st = reinterpret_cast<OnecatStreamImpl*>(b.ost)->stream;
      b.a = b.b = b.c = nullptr;
      b.mem = nullptr;
      CK(cudaMalloc(&b.sink, 16));
      CK(cudaEventCreate(&b.e0));
      CK(cudaEventCreate(&b.e1));
      if (busy == "gemm") {
        CK(cudaMalloc(&b.a, (size_t)BM * BK * 2));
        CK(cudaMalloc(&b.b, (size_t)BN * BK * 2));
        CK(cudaMalloc(&b.c, (size_t)BM * BN * 2));
        busy_fill_k<<<160, 256, 0, b.st>>>(b.a, (long)BM * BK);
        busy_fill_k<<<160, 256, 0, b.st>>>(b.b, (long)BN * BK);
      } else {
        CK(cudaMalloc(&b.mem, (size_t)mem_blocks * mem_per_block * 16));
        busy_fill_k<<<160, 256, 0, b.st>>>(reinterpret_cast<__half*>(b.mem),
                                           mem_blocks * mem_per_block * 8);
      }
      CK(cudaStreamSynchronize(b.st));
    }
    // Alone: all ranks at once, ~1 s, batches of ~25 ms after a 2-launch calibration.
    for (int r = 0; r < W; ++r) {
      bth.emplace_back([&, r] {
        CK(cudaSetDevice(onecat_session_device_id(sess[r])));
        BusyRank& b = BR[r];
        b.per_batch = 2;
        (void)busy_batch(r);  // warm-up (first GEMM call picks its algo)
        const double cal = busy_batch(r);
        b.per_batch = std::max(1, (int)(25.0 / std::max(cal, 1e-3)));
        const auto a = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() < 1.0)
          b.alone.push_back(busy_batch(r));
      });
    }
    for (auto& t : bth) t.join();
    bth.clear();
    // Beside: runs until the comm replays are done; only batches that start while the
    // replays run and end before they stop count.
    for (int r = 0; r < W; ++r) {
      bth.emplace_back([&, r] {
        CK(cudaSetDevice(onecat_session_device_id(sess[r])));
        BusyRank& b = BR[r];
        (void)busy_batch(r);
        busy_ready++;
        while (comm_state.load() != 2) {
          const int s0 = comm_state.load();
          const double v = busy_batch(r);
          if (s0 == 1 && comm_state.load() == 1) b.beside.push_back(v);
        }
      });
    }
    while (busy_ready.load() < W) std::this_thread::yield();
  }

  const long replays = (iters + K - 1) / K;
  const int chunk = (int)std::max(1L, std::min(replays, 400L / K));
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
      CK(cudaGraphLaunch(x.g, x.st));  // warm-up replay
      CK(cudaStreamSynchronize(x.st));
      barrier(gen);
      if (r == 0) {
        t0 = std::chrono::steady_clock::now();
        comm_state = 1;
      }
      for (long rp = 0; rp < replays; rp += chunk) {
        const long qn = std::min<long>(chunk, replays - rp);
        for (long j = 0; j < qn; ++j) CK(cudaGraphLaunch(x.g, x.st));
        CK(cudaStreamSynchronize(x.st));
        if (check && lk >= 0) {
          const Call& lc = plan[lk];
          last[r].resize((size_t)call_out_bytes(lc));
          CK(cudaMemcpy(last[r].data(), x.snap, last[r].size(), cudaMemcpyDeviceToHost));
        }
        barrier(gen);
        if (r == 0) {
          for (int p = 0; p < W; ++p) {
            int32_t a, c;
            uint32_t ab = 0;
            OK(onecat_comm_prefill_comm_status(comm[p], &a, &c, &ab));
            if (ab) stop = 6;
          }
          if (check && lk >= 0) {
            const Call& lc = plan[lk];
            const uint32_t s_last = (uint32_t)((rp + qn) * K + lk);
            for (int p = 0; p < W; ++p)
              for (long i = 0; i < 4 * lc.n; ++i)
                cpu_bad += last[p][i] != gen_byte((int)(i / lc.n), lc.op == kPcAllToAll ? p : 0,
                                                  (uint32_t)(i % lc.n), s_last);
            cpu_checked++;
          }
          if (aer_unc() != unc0) stop = 9;
          done = rp + qn;
          if (maxsec > 0 &&
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() >= maxsec)
            stop = 1;
          if ((rp / chunk) % 50 == 49)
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
  comm_state = 2;
  for (auto& t : bth) t.join();
  const double el = std::chrono::duration<double>(t1 - t0).count();
  const long calls = done.load() * K;

  u64 bad = 0, bad_ab = 0;
  // Timing: per call position, the max over ranks of the stamp delta, per replay.
  std::map<int, std::vector<double>> per_label;
  std::vector<double> per_graph;
  if (!check && (size_t)(done.load() + 1) * (size_t)K <= (size_t)kTsn) {
    const size_t tot = (size_t)(done.load() + 1) * (size_t)K;
    std::vector<std::vector<u64>> t(W, std::vector<u64>(tot));
    for (int r = 0; r < W; ++r) {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      CK(cudaMemcpy(t[r].data(), R[r].ts, tot * 8, cudaMemcpyDeviceToHost));
    }
    for (size_t g = 1; g <= (size_t)done.load(); ++g) {  // skip warm-up replay 0
      double gsum = 0;
      for (int k = 1; k < K; ++k) {
        const size_t i = g * (size_t)K + (size_t)k;
        double d = 0;
        for (int r = 0; r < W; ++r) d = std::max(d, (double)(long long)(t[r][i] - t[r][i - 1]) / 1e3);
        per_label[plan[k].tag].push_back(d);
        gsum += d;
      }
      per_graph.push_back(gsum);
    }
  }
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    u64 b[2] = {0, 0};
    CK(cudaMemcpy(b, R[r].bad, 16, cudaMemcpyDeviceToHost));
    bad += b[0];
    bad_ab += b[1];
  }
  // Route: block-0 round counters advance by pc_rounds for every bulk-routed call.
  long route_bad = 0;
  if (bulk) {
    long long want = 0;
    for (const Call& c : plan)
      if (bulk_route(c, max_bytes, ops))
        want += onecat::comm::pc_rounds(c.op, (uint64_t)c.n, piece, slots);
    want *= done.load() + 1;
    for (int r = 0; r < W; ++r) {
      const long long got = onecat::comm::prefill_bulk_block0_rounds(comm[r]) - rounds0[r];
      route_bad += (uint32_t)got != (uint32_t)want;  // 32-bit counter
      if (r == 0) std::printf("  route: block-0 rounds rank0 %lld (want %lld)\n", got, want);
    }
  }
  uint32_t aborted = 0;
  for (int r = 0; r < W; ++r) {
    int32_t a, c;
    uint32_t ab = 0;
    OK(onecat_comm_prefill_comm_status(comm[r], &a, &c, &ab));
    aborted |= ab;
  }
  if (!per_label.empty()) {
    for (auto& kv : per_label) {
      std::vector<double>& d = kv.second;
      std::sort(d.begin(), d.end());
      double s = 0;
      for (double v : d) s += v;
      // effective per-rank bandwidth: bytes each rank receives / time
      long rb = 0;
      for (const Call& c : plan)
        if (c.tag == kv.first) { rb = c.op <= kPcAllToAll ? 3 * c.n : call_in_bytes(c); break; }
      const double p50 = d[d.size() / 2];
      std::printf("  time %-24s n=%-6zu mean %9.1f p50 %9.1f p99 %9.1f max %9.1f us | %6.3f GB/s/rank (p50)\n",
                  labels[(size_t)kv.first].c_str(), d.size(), s / d.size(), p50, d[d.size() * 99 / 100],
                  d.back(), p50 > 0 ? (double)rb / (p50 * 1e3) : 0.0);
    }
    std::sort(per_graph.begin(), per_graph.end());
    double s = 0;
    for (double v : per_graph) s += v;
    std::printf("  time graph (K-1 calls) mean %.2f ms p50 %.2f ms min %.2f max %.2f ms over %zu replays\n",
                s / per_graph.size() / 1e3, per_graph[per_graph.size() / 2] / 1e3, per_graph.front() / 1e3,
                per_graph.back() / 1e3, per_graph.size());
    // Share of the replay wall time spent inside the stamped calls (comm duty).
    std::printf("  comm duty %.3f (stamped call time / replay wall time)\n",
                el > 0 ? s / 1e6 / el : 0.0);
  }
  if (busy_on) {
    auto med = [](std::vector<double> v) {
      if (v.empty()) return 0.0;
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    std::vector<double> all_a, all_b;
    double worst = 0;
    for (int r = 0; r < W; ++r) {
      const double a = med(BR[r].alone), b = med(BR[r].beside);
      std::printf("  busy %s rank %d: alone p50 %.4f ms/launch (%zu batches of %d) | beside comm "
                  "p50 %.4f ms/launch (%zu batches) | x%.3f\n",
                  busy.c_str(), r, a, BR[r].alone.size(), BR[r].per_batch, b, BR[r].beside.size(),
                  a > 0 ? b / a : 0.0);
      all_a.insert(all_a.end(), BR[r].alone.begin(), BR[r].alone.end());
      all_b.insert(all_b.end(), BR[r].beside.begin(), BR[r].beside.end());
      if (a > 0) worst = std::max(worst, b / a);
    }
    const double a = med(all_a), b = med(all_b);
    std::printf("busy %s all ranks: alone p50 %.4f ms | beside p50 %.4f ms | slowdown x%.3f (worst "
                "rank x%.3f)\n",
                busy.c_str(), a, b, a > 0 ? b / a : 0.0, worst);
  }
  std::printf("%-4s %-6s %9ld: %s wall/graph %.3f ms | calls %ld | wrong %llu | vs-flat mismatch %llu%s | "
              "cpu-ref %ld wrong in %ld checks | route %s%s%s%s\n",
              mode.c_str(), kind.c_str(), N, check ? "(check run)" : "(timing run)",
              done.load() ? el * 1e3 / (double)done.load() : 0.0, calls, bad, bad_ab,
              ab_flat ? "" : " (n/a)", cpu_bad, cpu_checked, bulk ? (route_bad ? "WRONG" : "ok") : "n/a",
              aborted ? " ABORTED(spin timeout)" : "", stop.load() == 9 ? " STOPPED(new uncorrectable AER)" : "",
              neg ? " (negative control: vs-flat mismatch must be > 0)" : "");
  const long unc = aer_report();
  for (int r = 0; r < W; ++r) onecat_comm_destroy(comm[r]);
  if (unc || stop.load() == 9) { std::printf("ABORT: new uncorrectable PCIe error\n"); return 9; }
  if (aborted) return 6;
  if (stop.load() != 0 && stop.load() != 1) return 6;
  if (neg == 1) return (bad_ab && !bad && !cpu_bad && !route_bad) ? 0 : 7;
  return (bad || bad_ab || cpu_bad || route_bad) ? 5 : 0;
}
