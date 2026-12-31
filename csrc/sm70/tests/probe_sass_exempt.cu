// SPDX-License-Identifier: Apache-2.0
// Does Volta honour the SASS `exempt` mark (arXiv:2611.24437)? One-GPU hardware probe, not a CTest.
//
// One CTA. The early warp reaches __syncthreads() while the late warp still spins. The early warp then
// runs one probed instruction and a shared-memory load, and reads the SM clock around each. The
// tool `onecat-sass` patches this executable, so every arm runs the same instructions
// (see docs/design/sm70-sass-exempt.md). All times are SM cycles relative to the late warp's arrival:
// a negative value was issued while the barrier was still pending.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define CHECK(expr)                                                                     \
  do {                                                                                  \
    const cudaError_t err_ = (expr);                                                    \
    if (err_ != cudaSuccess) {                                                          \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
      std::exit(2);                                                                     \
    }                                                                                   \
  } while (0)

enum Op : int { kFadd, kSel, kDfma, kMufu, kF2f, kF2i, kI2f, kPopc, kFlo, kS2r, kLdc, kLdgConst, kShfl, kLoop, kIf, kLdgWeak, kLds, kOps };
static const char* const kNames[kOps] = {
    "FADD (arith)", "SEL (arith)", "DFMA (fp64)", "MUFU", "F2F", "F2I", "I2F", "POPC", "FLO", "S2R", "LDC",
    "LDG.CONSTANT", "SHFL", "BRA loop", "divergent loop", "LDG (control)", "LDS (control)"};

struct Stamp {
  long long arrive;  // before the barrier
  long long bar;     // first clock read after it
  long long op;      // after the probed instruction issued
  long long lds;     // after the shared-memory load issued
  int seen;          // value the other warp stored just before its barrier
};

__constant__ int c_table[64] = {3, 1, 4, 1, 5, 9, 2, 6};

template <int kOp>
__device__ __forceinline__ void probed(const float* __restrict__ ro, const float* rw, int lane, int n,
                                       volatile int* sm, float x, int* sink) {
  float f = x;
  int i = lane;
  double d = __hiloint2double(n, lane);
  if constexpr (kOp == kFadd) asm volatile("add.f32 %0, %1, %1;" : "=f"(f) : "f"(x));
  if constexpr (kOp == kSel) asm volatile("{ .reg .pred p; setp.gt.s32 p, %1, 3; selp.b32 %0, %1, %2, p; }" : "=r"(i) : "r"(lane), "r"(n));
  if constexpr (kOp == kDfma) asm volatile("fma.rn.f64 %0, %1, %1, %1;" : "=d"(d) : "d"(d));
  if constexpr (kOp == kMufu) asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(f) : "f"(x));
  if constexpr (kOp == kF2f) { short h; asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x)); i = h; }
  if constexpr (kOp == kF2i) asm volatile("cvt.rni.s32.f32 %0, %1;" : "=r"(i) : "f"(x));
  if constexpr (kOp == kI2f) asm volatile("cvt.rn.f32.s32 %0, %1;" : "=f"(f) : "r"(lane));
  if constexpr (kOp == kPopc) asm volatile("popc.b32 %0, %1;" : "=r"(i) : "r"(lane));
  if constexpr (kOp == kFlo) asm volatile("bfind.u32 %0, %1;" : "=r"(i) : "r"(lane));
  if constexpr (kOp == kS2r) asm volatile("mov.u32 %0, %%laneid;" : "=r"(i));
  if constexpr (kOp == kLdc) { asm volatile("add.s32 %0, %1, 1;" : "=r"(i) : "r"(lane)); i = c_table[i]; asm volatile("" :: "r"(i)); }
  if constexpr (kOp == kLdgConst) asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(f) : "l"(ro + lane));
  if constexpr (kOp == kLdgWeak) asm volatile("ld.global.f32 %0, [%1];" : "=f"(f) : "l"(rw + lane));
  if constexpr (kOp == kLds) i = sm[lane];
  if constexpr (kOp == kShfl) asm volatile("shfl.sync.bfly.b32 %0, %1, 1, 31, -1;" : "=r"(i) : "r"(lane));
  if constexpr (kOp == kLoop) for (int k = 0; k < n; ++k) asm volatile("add.f32 %0, %0, %1;" : "+f"(f) : "f"(x));
  if constexpr (kOp == kIf) for (int k = 0; k < (lane & 3); ++k) asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(f));
  // Integer ALU only, so the probed instruction is the only one a barrier could hold here.
  *sink = __float_as_int(f) ^ i ^ __double2hiint(d) ^ __double2loint(d);
}

template <int kOp>
__global__ void sass_probe_op(Stamp* out, int* sinks, const float* __restrict__ ro, const float* rw, int n, float x, int spin) {
  __shared__ volatile int sm[64];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  sm[threadIdx.x] = -1;
  __syncthreads();
  Stamp s;
  const long long t0 = clock64();
  if (warp == 1) while (clock64() - t0 < spin) {}
  sm[threadIdx.x] = spin + threadIdx.x;
  s.arrive = clock64();
  __syncthreads();
  s.bar = clock64();
  int sink;
  probed<kOp>(ro, rw, lane, n, sm, x, &sink);
  s.op = clock64();
  s.seen = sm[threadIdx.x ^ 32];
  s.lds = clock64();
  s.seen -= spin + (threadIdx.x ^ 32);
  sinks[threadIdx.x] = sink;
  out[threadIdx.x] = s;
}

// Three warps. Warp 0 arrives first and exits right after the barrier. Warp 1 waits. Warp 2 is late.
// If an exempt EXIT miscounted the barrier, warp 1 would be released before warp 2 arrives.
__global__ void sass_probe_exit(Stamp* out, int spin) {
  __shared__ volatile int sm[96];
  const int warp = threadIdx.x >> 5;
  sm[threadIdx.x] = -1;
  __syncthreads();
  Stamp s;
  const long long t0 = clock64();
  while (clock64() - t0 < warp * spin) {}
  sm[threadIdx.x] = spin + threadIdx.x;
  s.arrive = clock64();
  if (warp == 0) out[threadIdx.x] = s;
  __syncthreads();
  if (warp == 0) return;
  s.seen = sm[threadIdx.x ^ 96] - spin - (threadIdx.x ^ 96);
  s.lds = clock64();
  s.bar = s.op = s.lds;
  out[threadIdx.x] = s;
}

// Uneven work per warp between barriers (the paper's EmbeddingBag case): one warp in eight has a long bag.
// Two buffers need only one barrier per bag, and the next bag's read-only loads come before the first shared
// access after it. So an early warp has work it can do ahead if the hardware lets it.
// WARNING: the `probe-defer-exempt` arm of this kernel crashed with Xid 13 (Out Of Range Address) on a V100.
// See docs/design/sm70-sass-exempt.md before running it: it needs an idle card and no other GPU work.
__global__ void sass_probe_bag(float* out, const float* __restrict__ ro, int mask, int iters, int shortn, int longn) {
  __shared__ float part[2][256];
  const int warp = threadIdx.x >> 5;
  float acc = 0.f;
  for (int it = 0; it < iters; ++it) {
    const int n = ((warp + it) & 7) == 0 ? longn : shortn;
    unsigned at = (blockIdx.x * 7919u + threadIdx.x * 131u + it * 65537u);
    float sum = 0.f;
    for (int k = 0; k < n; ++k, at = at * 1664525u + 1013904223u) sum += ro[at & mask];
    if (it > 0) acc += part[(it - 1) & 1][(threadIdx.x + 32) & 255];
    part[it & 1][threadIdx.x] = sum;
    __syncthreads();
  }
  out[blockIdx.x * 256 + threadIdx.x] = acc + part[(iters - 1) & 1][(threadIdx.x + 32) & 255];
}

static long long median(std::vector<long long> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <typename Launch>
static bool probe(const char* name, int warps, int early, int late, int reps, Stamp* dev, Launch launch) {
  std::vector<long long> bar, op, lds;
  std::vector<Stamp> h(warps * 32);
  long long bad = 0;
  for (int r = 0; r < reps; ++r) {
    launch();
    CHECK(cudaMemcpy(h.data(), dev, h.size() * sizeof(Stamp), cudaMemcpyDeviceToHost));
    const Stamp &e = h[early * 32], &l = h[late * 32];
    bar.push_back(e.bar - l.arrive);
    op.push_back(e.op - l.arrive);
    lds.push_back(e.lds - l.arrive);
    for (int t = 32 * std::min(early, late); t < 32 * (std::max(early, late) + 1); ++t) bad += h[t].seen != 0;
  }
  const auto mm = std::minmax_element(op.begin(), op.end());
  std::printf("%-16s after-BAR %6lld  after-op %6lld [%lld..%lld]  after-LDS %6lld  %s  stale %lld\n", name, median(bar),
              median(op), *mm.first, *mm.second, median(lds), median(op) < 0 ? "ISSUED-EARLY" : "blocked     ", bad);
  return bad == 0;
}

template <int kOp>
static bool probe_ops(Stamp* dev, int* sinks, const float* ro, int spin, int reps) {
  if constexpr (kOp < kOps) {
    const bool ok = probe(kNames[kOp], 2, 0, 1, reps, dev, [&] {
      sass_probe_op<kOp><<<1, 64>>>(dev, sinks, ro, ro, 5, 1.25f, spin);
      CHECK(cudaDeviceSynchronize());
    });
    return probe_ops<kOp + 1>(dev, sinks, ro, spin, reps) && ok;
  }
  return true;
}

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 15, spin = 4000, n = 1 << 24;
  Stamp* dev;
  float *ro, *out;
  CHECK(cudaMalloc(&dev, 96 * sizeof(Stamp)));
  CHECK(cudaMalloc(&ro, n * sizeof(float)));
  std::vector<float> host(n);
  for (int i = 0; i < n; ++i) host[i] = static_cast<float>(i % 1021);
  CHECK(cudaMemcpy(ro, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  const int blocks = 80 * 4;
  CHECK(cudaMalloc(&out, blocks * 256 * sizeof(float)));
  std::printf("late warp spins %d cycles, %d launches, medians in SM cycles relative to its arrival\n", spin, reps);
  bool ok = probe_ops<0>(dev, reinterpret_cast<int*>(out), ro, spin, reps);
  ok &= probe("EXIT, 3 warps", 3, 1, 2, reps, dev, [&] {
    sass_probe_exit<<<1, 96>>>(dev, spin);
    CHECK(cudaDeviceSynchronize());
  });
  for (int per_sm : {1, 4}) {
    std::vector<double> ms;
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    for (int r = 0; r < reps + 3; ++r) {
      CHECK(cudaEventRecord(a));
      sass_probe_bag<<<80 * per_sm, 256>>>(out, ro, n - 1, 400, 16, 176);
      CHECK(cudaEventRecord(b));
      CHECK(cudaEventSynchronize(b));
      float t;
      CHECK(cudaEventElapsedTime(&t, a, b));
      if (r >= 3) ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    std::vector<float> res(80 * per_sm * 256);
    CHECK(cudaMemcpy(res.data(), out, res.size() * sizeof(float), cudaMemcpyDeviceToHost));
    uint64_t hash = 1469598103934665603ull;
    for (float f : res) {
      uint32_t u;
      static_assert(sizeof u == sizeof f);
      __builtin_memcpy(&u, &f, sizeof u);
      hash = (hash ^ u) * 1099511628211ull;
    }
    std::printf("uneven bags, %d CTA/SM: median %.4f ms [%.4f..%.4f] n=%zu output %016llx\n", per_sm,
                ms[ms.size() / 2], ms.front(), ms.back(), ms.size(), static_cast<unsigned long long>(hash));
  }
  std::printf("%s\n", ok ? "PROBE OK: every load after the barrier saw the other warp's store" : "PROBE FAIL: stale load");
  return ok ? 0 : 1;
}
