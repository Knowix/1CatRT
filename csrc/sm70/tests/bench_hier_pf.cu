// SPDX-License-Identifier: Apache-2.0
// Manual 4-GPU correctness + latency harness for the pair-first DCP O+LSE exchange
// (ONECAT_DSV41_DCP_PAIRFIRST, rungs P1-P3) on PCIe two-switch V100 boxes. NOT a CTest:
// run it only under the lab GPU lock with the GATE 3 watcher and AER snapshots (m4/run.sh).
//
// usage: bench_hier_pf MODE OP ROWS ITERS CHECK NEG [K] [MAXSEC]
//   MODE    p2p | host        (ONECAT_HIER_GATHER for the library; rows > 1 need
//                              ONECAT_HIER_MULTIROW=on, else the calls are refused -> exit 4)
//   OP      pf   : in-pair hop (class 2) + pair merge + cross hop (class 3), the engine sequence
//           a2a  : the switch-aware all_to_all of the same slot (today's exchange, class 1)
//           null : timer kernel only
//   ROWS    1..8 decode rows: slot = ROWS x 16,448 B (O: ROWS x 16 heads x 512 FP16, then
//           LSE: ROWS x 16 FP32), 4 slots per rank (one per destination)
//   ITERS   total calls (rounded up to a multiple of K)
//   CHECK   1 = fresh partials every call (FP16 O in [-4, 4), LSE in [2, 12), 1/16 empty), then
//               pf:  (a) after the in-pair hop, slots 0/1 must equal the partner's slots for me /
//                        for my cross partner byte for byte;
//                    (b) after the cross hop, slot 0 must equal the library merge of my and my
//                        partner's partials for me, slot 2 the merge of my cross partner's and the
//                        diagonal's partials for me, recomputed here from the generator (bit-exact);
//                    (c) the 2-shard combine of slots 0 / 2 vs a float64 4-shard combine of the
//                        generated partials (no sink): FP16 error in ulps of the contribution
//                        magnitude; > 2.0 counts as wrong (CPU bound 1.435, test_hier_pf_plan);
//               a2a: received slot i must equal what rank i generated for me, byte for byte.
//               CPU check of the last call of every chunk (a2a: bytes; pf: slot 2 LSE words).
//           0 = latency only (static inputs, timer kernel after every call)
//   NEG     1 = negative control: rank 1 sets the LSE of (row 0, head 0) of its partial for rank 0
//               to +50 every 64th call (wrong must be > 0)
//   K       calls per CUDA graph (default 100)
//   MAXSEC  stop after this many seconds of replay (0 = run all ITERS)
// exit: 0 ok, 4 path not active / call refused, 5 wrong data, 6 timeout/abort, 7 negative
//       control not detected, 9 new uncorrectable AER, 2 bad args, 3 CUDA/API error
#include "onecat/comm.h"
#include "onecat/ops_attention_mla.h"
#include "onecat/runtime.h"
#include "onecat/types.h"
#include "runtime/internal.hpp"
#include "comm/nvlink_hier_chunk.cuh"

namespace onecat::comm {  // internal lib1cat_sm70 symbol
long long hier_gather_block0_calls(OnecatComm comm, int cls);
}  // namespace onecat::comm

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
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
      _exit(s_ == ONECAT_ERR_UNSUPPORTED ? 4 : 3);                                          \
    }                                                                                       \
  } while (0)

static const int kTsn = 1 << 20;
static const int H = 16, D = 512;
static const long kRowSlot = (long)H * D * 2 + (long)H * 4;  // 16,448

__host__ __device__ inline uint32_t mix32(uint32_t x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__host__ __device__ inline uint32_t gkey(int src, int dst, uint32_t s) {
  return mix32(s * 16u + (uint32_t)(src * 4 + dst) + 0x7171u);
}
// O element e (row-major [rows, H, D]) of the partial shard `src` computed for rank `dst`.
__host__ __device__ inline float gen_o(int src, int dst, uint32_t e, uint32_t s) {
  const uint32_t v = mix32(e * 0x9E3779B1u ^ gkey(src, dst, s));
  return ((float)(v & 0xFFFFu) / 65536.0f - 0.5f) * 8.0f;  // exact in FP16 after rounding below
}
__host__ __device__ inline float gen_l(int src, int dst, uint32_t th, uint32_t s) {
  const uint32_t v = mix32(th * 0x85EBCA6Bu ^ gkey(src, dst, s) ^ 0xA5A5u);
  if ((v & 15u) == 0u) return -1e30f;
  return 2.0f + 10.0f * (float)(v >> 8) / 16777216.0f;
}

struct Geo {
  int rows;
  long slot;   // bytes
  long oofs;   // LSE offset inside a slot
};

// Writes the partial `src` -> `dst` of call s into `p` (one slot).
__device__ inline void put_slot(uint8_t* p, const Geo g, int src, int dst, uint32_t s, int neg) {
  __half* o = reinterpret_cast<__half*>(p);
  float* l = reinterpret_cast<float*>(p + g.oofs);
  const uint32_t n = (uint32_t)g.rows * H * D, nl = (uint32_t)g.rows * H;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    o[i] = __float2half_rn(gen_o(src, dst, i, s));
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < nl; i += gridDim.x * blockDim.x) {
    float v = gen_l(src, dst, i, s);
    if (neg && src == 1 && dst == 0 && i == 0u && (s & 63u) == 7u) v = 50.0f;
    l[i] = v;
  }
}
__global__ void gen_send_k(uint8_t* send, Geo g, int r, const unsigned* ctr, int k, int neg) {
  const uint32_t s = *ctr + (unsigned)k;
  for (int dst = 0; dst < 4; ++dst) put_slot(send + (size_t)dst * g.slot, g, r, dst, s, neg);
}
// Reference slot = what `src` generated for `dst` in this call.
__global__ void gen_ref_k(uint8_t* p, Geo g, int src, int dst, const unsigned* ctr, int k) {
  put_slot(p, g, src, dst, *ctr + (unsigned)k, 0);
}
__global__ void cmp_k(const uint32_t* a, const uint32_t* b, long words, u64* bad) {
  for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < words; i += (long)gridDim.x * blockDim.x)
    if (a[i] != b[i]) atomicAdd(bad, 1ull);
}
__device__ inline double ulp16(double a) {
  a = fabs(a);
  if (a < 6.103515625e-05) return 5.960464477539063e-08;
  int e;
  frexp(a, &e);
  return ldexp(1.0, e - 11);
}
// Grid (rows, H), 64 threads x 8 dims: final 2-shard combine of slots 0 / 2 (FP32, one FP16
// rounding, like the combine kernel without sink and RoPE) vs a float64 combine of the 4 generated
// partials for rank r. Counts outputs > 2 ulps of magnitude; max error x 1000 in *mx.
__global__ void acc_k(const uint8_t* s0, const uint8_t* s2, Geo g, int r, const unsigned* ctr, int k,
                      u64* bad, unsigned* mx) {
  const uint32_t s = *ctr + (unsigned)k;
  const int row = blockIdx.x, h = blockIdx.y;
  const uint32_t th = (uint32_t)row * H + h;
  const float* l0 = reinterpret_cast<const float*>(s0 + g.oofs);
  const float* l2 = reinterpret_cast<const float*>(s2 + g.oofs);
  const float la = l0[th], lb = l2[th];
  float gm = -1e30f;
  if (la > -1e20f) gm = fmaxf(gm, la);
  if (lb > -1e20f) gm = fmaxf(gm, lb);
  const float wa = la > -1e20f ? expf(la - gm) : 0.0f, wb = lb > -1e20f ? expf(lb - gm) : 0.0f;
  const float z = wa + wb, inv = z > 0.0f ? 1.0f / z : 0.0f;
  double L[4], W[4], G = -1e300, Z = 0.0;
  bool any = false;
  for (int q = 0; q < 4; ++q) {
    L[q] = gen_l(q, r, th, s);
    if (L[q] > -1e20) { G = fmax(G, L[q]); any = true; }
  }
  for (int q = 0; q < 4; ++q) { W[q] = L[q] > -1e20 ? exp(L[q] - G) : 0.0; Z += W[q]; }
  const __half* o0 = reinterpret_cast<const __half*>(s0);
  const __half* o2 = reinterpret_cast<const __half*>(s2);
  for (int j = 0; j < 8; ++j) {
    const uint32_t e = th * D + threadIdx.x * 8 + j;
    float acc = 0.0f;
    if (wa != 0.0f) acc = fmaf(wa, __half2float(o0[e]), acc);
    if (wb != 0.0f) acc = fmaf(wb, __half2float(o2[e]), acc);
    const double got = (double)__half2float(__float2half_rn(acc * inv));
    double ref = 0.0, mag = 0.0;
    if (any) {
      for (int q = 0; q < 4; ++q) {
        if (W[q] == 0.0) continue;
        const double ov = (double)__half2float(__float2half_rn(gen_o(q, r, e, s)));
        ref += W[q] * ov;
        mag += W[q] * fabs(ov);
      }
      ref /= Z;
      mag /= Z;
    }
    const double err = fabs(got - ref) / ulp16(fmax(mag, fabs(ref)));
    if (!(err <= 2.0)) atomicAdd(bad, 1ull);
    atomicMax(mx, (unsigned)fmin(err * 1000.0, 4.0e9));
  }
}
__global__ void ts_k(u64* ts, const unsigned* ctr, int k) {
  u64 t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  ts[(*ctr + (unsigned)k) % kTsn] = t;
}
__global__ void inc_k(unsigned* c, int k) { *c += (unsigned)k; }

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

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s MODE OP ROWS ITERS CHECK NEG [K] [MAXSEC]\n", argv[0]);
    return 2;
  }
  const std::string mode = argv[1], op = argv[2];
  const int rows = std::atoi(argv[3]);
  const long iters = std::atol(argv[4]);
  const int check = std::atoi(argv[5]);
  const int neg = std::atoi(argv[6]);
  const int K = argc > 7 ? std::atoi(argv[7]) : 100;
  const double maxsec = argc > 8 ? std::atof(argv[8]) : 0.0;
  const bool is_pf = op == "pf", is_a2a = op == "a2a", is_null = op == "null";
  if ((mode != "p2p" && mode != "host") || !(is_pf || is_a2a || is_null) || rows < 1 || rows > 8 ||
      iters <= 0 || K <= 0 || check < 0 || check > 1 || neg < 0 || neg > 1 || (neg && !check) ||
      (check && is_null)) {
    std::fprintf(stderr, "bad args\n");
    return 2;
  }
  const bool multirow = onecat::comm::hier_multirow_parse(std::getenv("ONECAT_HIER_MULTIROW")) == 1;
  const Geo g{rows, kRowSlot * rows, (long)rows * H * D * 2};
  // Launches per call on each hop class (block-0 counter steps).
  long per = 1;
  if (g.slot > 20480) {
    per = multirow ? onecat::comm::hier_chunk_plan((size_t)g.slot, 20480,
                                                   onecat::comm::kHgMultiRowMaxSliceBytes,
                                                   onecat::comm::kHgMultiRowMaxChunks, nullptr)
                   : 0;
  }
  if (per == 0 && !is_null) {
    std::printf("rows %d (%ld B/slot) needs ONECAT_HIER_MULTIROW=on: refused\n", rows, g.slot);
    return 4;
  }
  setenv("ONECAT_HIER_GATHER", mode.c_str(), 1);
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
  int32_t hmode[W], hpos[W], pq[W], px[W], py[W];
  uint32_t habort[W];
  for (int r = 0; r < W; ++r) {
    OK(onecat_comm_hier_gather_status(comm[r], &hmode[r], &hpos[r], &habort[r]));
    if (hmode[r] != (mode == "host" ? 1 : 2)) {
      std::printf("mode %s not active on rank %d (status mode=%d)\n", mode.c_str(), r, hmode[r]);
      return 4;
    }
    OK(onecat_comm_hier_pf_peers(comm[r], &pq[r], &px[r], &py[r]));
  }
  std::printf("# mode=%s op=%s rows=%d slot=%ld B multirow=%d launches/hop/call=%ld K=%d positions "
              "r0..r3=%d,%d,%d,%d peers(q,x,y) r0=%d,%d,%d r1=%d,%d,%d r2=%d,%d,%d r3=%d,%d,%d\n",
              mode.c_str(), op.c_str(), rows, g.slot, multirow ? 1 : 0, per, K, hpos[0], hpos[1],
              hpos[2], hpos[3], pq[0], px[0], py[0], pq[1], px[1], py[1], pq[2], px[2], py[2],
              pq[3], px[3], py[3]);

  struct Rank {
    cudaStream_t st;
    OnecatStream ost;
    uint8_t *send, *recv, *ref;
    unsigned *ctr, *mx;
    u64 *bad, *ts;
    cudaGraphExec_t gx;
  } R[W];
  long long c0[W][3];
  const long slot = g.slot;
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    Rank& x = R[r];
    OK(onecat_stream_create(sess[r], 0, &x.ost));
    x.st = reinterpret_cast<OnecatStreamImpl*>(x.ost)->stream;
    CK(cudaMalloc(&x.send, 4 * slot));
    CK(cudaMalloc(&x.recv, 4 * slot));
    CK(cudaMalloc(&x.ref, 3 * slot));
    CK(cudaMemset(x.recv, 0, 4 * slot));
    CK(cudaMalloc(&x.ctr, 8)); CK(cudaMemset(x.ctr, 0, 8));
    CK(cudaMalloc(&x.mx, 4)); CK(cudaMemset(x.mx, 0, 4));
    CK(cudaMalloc(&x.bad, 32)); CK(cudaMemset(x.bad, 0, 32));  // [0] route [1] exact [2] accuracy
    CK(cudaMalloc(&x.ts, (size_t)kTsn * 8)); CK(cudaMemset(x.ts, 0, (size_t)kTsn * 8));
    if (!check) gen_send_k<<<64, 256, 0, x.st>>>(x.send, g, r, x.ctr, 0, 0);
    CK(cudaStreamSynchronize(x.st));
    const int q = pq[r], xr = px[r], y = py[r];
    uint8_t* rs = x.recv;
    const long words = slot / 4;
    const int gb = (int)std::min(160L, (words + 255) / 256);
    CK(cudaStreamBeginCapture(x.st, cudaStreamCaptureModeThreadLocal));
    for (int k = 0; k < K; ++k) {
      if (check) gen_send_k<<<160, 256, 0, x.st>>>(x.send, g, r, x.ctr, k, neg);
      if (is_pf) {
        OK(onecat_comm_hier_pf_exchange(comm[r], x.send, rs, slot, slot, 0, x.ost));
        if (check) {  // (a) in-pair routing, before the in-place merge
          gen_ref_k<<<160, 256, 0, x.st>>>(x.ref, g, q, r, x.ctr, k);
          gen_ref_k<<<160, 256, 0, x.st>>>(x.ref + slot, g, q, xr, x.ctr, k);
          cmp_k<<<gb, 256, 0, x.st>>>((const uint32_t*)rs, (const uint32_t*)x.ref, 2 * words, x.bad);
        }
        OK(onecat_attn_mla_dcp_pair_merge(x.send + (size_t)r * slot, rs, rs,
                                          x.send + (size_t)xr * slot, rs + slot, rs + slot, g.oofs,
                                          rows, H, 2, x.ost));
        OK(onecat_comm_hier_pf_exchange(comm[r], rs + slot, rs + 2 * slot, slot, slot, 1, x.ost));
        if (check) {  // (b) bit-exact merged slots 0 / 2 vs library merges of regenerated inputs
          OK(onecat_attn_mla_dcp_pair_merge(x.send + (size_t)r * slot, x.ref, x.ref, nullptr,
                                            nullptr, nullptr, g.oofs, rows, H, 1, x.ost));
          gen_ref_k<<<160, 256, 0, x.st>>>(x.ref + slot, g, xr, r, x.ctr, k);
          gen_ref_k<<<160, 256, 0, x.st>>>(x.ref + 2 * slot, g, y, r, x.ctr, k);
          OK(onecat_attn_mla_dcp_pair_merge(x.ref + slot, x.ref + 2 * slot, x.ref + 2 * slot,
                                            nullptr, nullptr, nullptr, g.oofs, rows, H, 1, x.ost));
          cmp_k<<<gb, 256, 0, x.st>>>((const uint32_t*)rs, (const uint32_t*)x.ref, words, x.bad + 1);
          cmp_k<<<gb, 256, 0, x.st>>>((const uint32_t*)(rs + 2 * slot),
                                      (const uint32_t*)(x.ref + 2 * slot), words, x.bad + 1);
          acc_k<<<dim3(rows, H), 64, 0, x.st>>>(rs, rs + 2 * slot, g, r, x.ctr, k, x.bad + 2, x.mx);
        }
      } else if (is_a2a) {
        OK(onecat_comm_all_to_all(comm[r], x.send, rs, slot, ONECAT_DTYPE_UINT8, x.ost));
        if (check)
          for (int src = 0; src < 4; ++src) {
            gen_ref_k<<<160, 256, 0, x.st>>>(x.ref, g, src, r, x.ctr, k);
            cmp_k<<<gb, 256, 0, x.st>>>((const uint32_t*)(rs + (size_t)src * slot),
                                        (const uint32_t*)x.ref, words, x.bad);
          }
      }
      if (!check) ts_k<<<1, 1, 0, x.st>>>(x.ts, x.ctr, k);
    }
    inc_k<<<1, 1, 0, x.st>>>(x.ctr, K);
    cudaGraph_t gr;
    CK(cudaStreamEndCapture(x.st, &gr));
    CK(cudaGraphInstantiate(&x.gx, gr, 0));
    CK(cudaGraphDestroy(gr));
  }
  for (int r = 0; r < W; ++r)
    for (int c = 0; c < 3; ++c) c0[r][c] = onecat::comm::hier_gather_block0_calls(comm[r], c + 1);

  const long replays = (iters + K - 1) / K;
  const int chunk = (int)std::max(1L, std::min(replays, 2000L / K));
  std::atomic<int> arrived(0), stop(0);
  std::atomic<long> done(0);
  long cpu_bad = 0, cpu_checked = 0;
  std::vector<std::vector<uint8_t>> last(W);
  std::chrono::steady_clock::time_point t0, t1;
  auto barrier = [&](int& gen) {
    const int gg = ++gen;
    arrived++;
    while (arrived.load() < gg * W) std::this_thread::yield();
  };
  std::vector<std::thread> th;
  for (int r = 0; r < W; ++r) {
    th.emplace_back([&, r] {
      CK(cudaSetDevice(onecat_session_device_id(sess[r])));
      Rank& x = R[r];
      int gen = 0;
      CK(cudaGraphLaunch(x.gx, x.st));  // warm-up replay (calls 0..K-1)
      CK(cudaStreamSynchronize(x.st));
      barrier(gen);
      if (r == 0) t0 = std::chrono::steady_clock::now();
      for (long rp = 0; rp < replays; rp += chunk) {
        const long qn = std::min<long>(chunk, replays - rp);
        for (long j = 0; j < qn; ++j) CK(cudaGraphLaunch(x.gx, x.st));
        CK(cudaStreamSynchronize(x.st));
        if (check) {  // a2a: all 4 received slots; pf: slot 2 LSE block
          const size_t off = is_a2a ? 0 : (size_t)(2 * slot + g.oofs);
          const size_t n = is_a2a ? (size_t)(4 * slot) : (size_t)rows * H * 4;
          last[r].resize(n);
          CK(cudaMemcpy(last[r].data(), x.recv + off, n, cudaMemcpyDeviceToHost));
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
            for (int p = 0; p < W; ++p) {
              if (is_a2a) {
                for (int src = 0; src < 4; ++src) {
                  const __half* o = reinterpret_cast<const __half*>(last[p].data() + (size_t)src * slot);
                  const float* l = reinterpret_cast<const float*>(last[p].data() + (size_t)src * slot + g.oofs);
                  for (uint32_t e = 0; e < (uint32_t)(rows * H * D); e += 97)
                    cpu_bad += __half2float(o[e]) != __half2float(__float2half_rn(gen_o(src, p, e, s_last)));
                  for (uint32_t t = 0; t < (uint32_t)(rows * H); ++t) {
                    float v = gen_l(src, p, t, s_last);
                    if (neg && src == 1 && p == 0 && t == 0u && (s_last & 63u) == 7u) v = 50.0f;
                    cpu_bad += l[t] != v;
                  }
                }
              } else {  // slot 2 LSE = m + log(wa + wb) of the cross pair (FP32 on the CPU: 1e-4)
                const float* l = reinterpret_cast<const float*>(last[p].data());
                for (uint32_t t = 0; t < (uint32_t)(rows * H); ++t) {
                  const float a = gen_l(px[p], p, t, s_last), b = gen_l(py[p], p, t, s_last);
                  const bool ea = a > -1e20f, eb = b > -1e20f;
                  float want = -1e30f;
                  if (ea || eb) {
                    const float m = std::max(ea ? a : -1e30f, eb ? b : -1e30f);
                    want = m + std::log((ea ? std::exp(a - m) : 0.0f) + (eb ? std::exp(b - m) : 0.0f));
                  }
                  cpu_bad += !(std::fabs(l[t] - want) <= 1e-4f * std::max(1.0f, std::fabs(want)));
                }
              }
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

  u64 bad[3] = {0, 0, 0};
  unsigned mxe = 0;
  double mean = 0, p50 = 0, p99 = 0, mx = 0;
  for (int r = 0; r < W; ++r) {
    CK(cudaSetDevice(onecat_session_device_id(sess[r])));
    u64 b[4] = {0, 0, 0, 0};
    unsigned m = 0;
    CK(cudaMemcpy(b, R[r].bad, 32, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&m, R[r].mx, 4, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i) bad[i] += b[i];
    mxe = std::max(mxe, m);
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
  // Route check: block-0 counters of classes 1 (a2a), 2 (pf in-pair), 3 (pf cross).
  long route_bad = 0;
  {
    const long reps = done.load() + 1;  // + warm-up replay
    const long want_a2a = is_a2a ? per * K * reps : 0, want_pf = is_pf ? per * K * reps : 0;
    for (int r = 0; r < W; ++r) {
      const long long a2 = onecat::comm::hier_gather_block0_calls(comm[r], 1) - c0[r][0];
      const long long pp = onecat::comm::hier_gather_block0_calls(comm[r], 2) - c0[r][1];
      const long long pc = onecat::comm::hier_gather_block0_calls(comm[r], 3) - c0[r][2];
      route_bad += (a2 != want_a2a) + (pp != want_pf) + (pc != want_pf);
      if (r == 0)
        std::printf("  route: pf launches rank0 pair %lld (want %ld) cross %lld (want %ld) a2a %lld (want %ld)\n",
                    pp, want_pf, pc, want_pf, a2, want_a2a);
    }
  }
  uint32_t aborted = 0;
  for (int r = 0; r < W; ++r) {
    int32_t a, c;
    uint32_t ab = 0;
    OK(onecat_comm_hier_gather_status(comm[r], &a, &c, &ab));
    aborted |= ab;
  }
  const u64 wrong = bad[0] + bad[1] + bad[2];
  std::printf(
      "%-5s %-4s rows %d %6ld B: %s mean %.2f p50 %.2f p99 %.2f max %.1f us | wall/call %.2f us | calls %ld | "
      "wrong %llu (route %llu, exact %llu, >2ulp %llu, max err %.3f ulp) | cpu-ref %ld wrong in %ld checks | "
      "route %s%s%s%s\n",
      mode.c_str(), op.c_str(), rows, slot, check ? "(check run, no timer)" : "in-graph", mean, p50, p99, mx,
      calls ? el * 1e6 / (double)calls : 0.0, calls, wrong, bad[0], bad[1], bad[2], mxe / 1000.0, cpu_bad,
      cpu_checked, route_bad ? "WRONG" : "ok", aborted ? " ABORTED(spin timeout)" : "",
      stop.load() == 9 ? " STOPPED(new uncorrectable AER)" : "",
      neg ? " (negative control: wrong must be > 0)" : "");
  const long unc = aer_report();
  for (int r = 0; r < W; ++r) onecat_comm_destroy(comm[r]);
  if (unc || stop.load() == 9) { std::printf("ABORT: new uncorrectable PCIe error\n"); return 9; }
  if (aborted) return 6;
  if (stop.load() != 0 && stop.load() != 1) return 6;
  if (neg) return (wrong && !route_bad) ? 0 : 7;
  return (wrong || cpu_bad || route_bad) ? 5 : 0;
}
