// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Kernels of the tag-free wire of the hierarchical TP4 all-reduce
// (ONECAT_HIER_TP4_BARE=1). Protocol, slot rules and byte counts: nvlink_hier_bare.cuh.
// Inboxes, per-block counters, the sticky abort word and the ~2 s spin bound are those of
// nvlink_hier_tp4.cu; on a group with this wire the tagged kernels never run.
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
#include "comm/nvlink_comm_common.cuh"
#include "comm/nvlink_hier_bare.cuh"

namespace onecat::comm {

namespace {

constexpr long long kBareSpinCycles = 3000000000LL;  // ~2 s at 1.4-1.5 GHz

__device__ __forceinline__ uint64_t bv_ld(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void bv_st(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ uint32_t bv_ld_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void bv_st_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ float bare_h2f(uint32_t b) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(b)));
}

struct BareDevice {
  uint32_t* abort_flag;

  __device__ __forceinline__ void push(uint64_t* p, uint64_t w) const { bv_st(p, w); }

  __device__ __forceinline__ bool recv(uint64_t* p, uint64_t& w) const {
    uint32_t k = 0;
    long long t0 = 0;
    for (;;) {
      w = bv_ld(p);
      if (bare_full(w)) {
        bv_st(p, kBareEmpty64);
        return true;
      }
      if (((++k) & 1023u) == 0u) {
        if (bv_ld_u32(abort_flag) != 0u) return false;
        const long long now = clock64();
        if (k == 1024u) {
          t0 = now;
        } else if (now - t0 > kBareSpinCycles) {
          bv_st_u32(abort_flag, 1u);
          __threadfence_system();  // flag visible before any later push of this thread
          return false;
        }
      }
    }
  }

  __device__ __forceinline__ uint64_t add2(uint64_t x, uint64_t y) const {
    const float lo = __uint_as_float(static_cast<uint32_t>(x)) +
                     __uint_as_float(static_cast<uint32_t>(y));
    const float hi = __uint_as_float(static_cast<uint32_t>(x >> 32)) +
                     __uint_as_float(static_cast<uint32_t>(y >> 32));
    return static_cast<uint64_t>(__float_as_uint(lo)) |
           (static_cast<uint64_t>(__float_as_uint(hi)) << 32);
  }

  __device__ __forceinline__ uint64_t addend(uint64_t w, uint32_t h) const {
    const float lo = __uint_as_float(static_cast<uint32_t>(w)) + bare_h2f(h);
    const float hi = __uint_as_float(static_cast<uint32_t>(w >> 32)) + bare_h2f(h >> 16);
    return static_cast<uint64_t>(__float_as_uint(lo)) |
           (static_cast<uint64_t>(__float_as_uint(hi)) << 32);
  }

  __device__ __forceinline__ uint64_t sum4(uint64_t a, uint64_t b, uint64_t c, uint64_t d) const {
    uint64_t r = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int sh = 16 * j;
      const float s = (bare_h2f(static_cast<uint32_t>(a >> sh)) +
                       bare_h2f(static_cast<uint32_t>(b >> sh))) +
                      (bare_h2f(static_cast<uint32_t>(c >> sh)) +
                       bare_h2f(static_cast<uint32_t>(d >> sh)));
      r |= static_cast<uint64_t>(__half_as_ushort(__float2half_rn(s))) << sh;
    }
    return r;
  }
};

enum BareFmt : int { kBareF16 = 0, kBareF32 = 1, kBareF32Add = 2 };

template <int FMT>
__global__ __launch_bounds__(kHierThreads, 4) void p2p_hier_tp4_bare_kernel(
    BareArgs a, uint32_t* ctr, uint32_t* abort_flag) {
  const uint32_t seq = bv_ld_u32(ctr + blockIdx.x);
  // Sticky abort: one pinned-host read per block, issued now, consumed at the end.
  const uint32_t aborted0 = (threadIdx.x == 0) ? bv_ld_u32(abort_flag) : 0u;
  const size_t base = static_cast<size_t>(seq & 1u) * kHierSlotWords;
  const bool alive = (seq & kBareDeadCtr) == 0u;
  bool ok = false;
  const int t = static_cast<int>(blockIdx.x) * kHierThreads + static_cast<int>(threadIdx.x);
  BareDevice m{abort_flag};
  if constexpr (FMT == kBareF16) {
    BareF16Thread x;
    x.load(a, t);
    if (alive) {
      x.push_raw(a, base, m);
      ok = x.relay(a, base, m) && x.finish(a, base, m) && x.forward(a, base, m) &&
           x.take(a, base, m);
    }
    // A failed wait in the block, or an abort raised before this call: NaN, never stale values.
    ok = !__syncthreads_or((!ok) || (aborted0 != 0u));
    if (!ok) x.poison(a);
  } else {
    BareF32Thread x;
    x.load<FMT == kBareF32Add>(a, t, m);
    if (alive) {
      x.push_raw(a, base, m);
      ok = x.pair_sum(a, base, m) && x.finish(a, base, m) && x.take(a, base, m);
    }
    ok = !__syncthreads_or((!ok) || (aborted0 != 0u));
    if (!ok) x.poison(a);
  }
  if (threadIdx.x == 0) bv_st_u32(ctr + blockIdx.x, bare_next(seq, ok));
}

using BareKernel = void (*)(BareArgs, uint32_t*, uint32_t*);

BareKernel bare_pick(int fmt) {
  switch (fmt) {
    case kBareF16:
      return p2p_hier_tp4_bare_kernel<kBareF16>;
    case kBareF32Add:
      return p2p_hier_tp4_bare_kernel<kBareF32Add>;
    default:
      return p2p_hier_tp4_bare_kernel<kBareF32>;
  }
}

}  // namespace

bool hier_bare_setup(HierTp4State& h) {
  for (int r = 0; r < 4; ++r) {
    detail::ScopedDevice sd(h.dev[r]);
    if (sd.err != cudaSuccess) return false;
    for (uint64_t* p : {h.l1[r], h.l3[r], h.l2_vram[r]}) {
      if (p == nullptr || cudaMemset(p, 0xFF, kHierInboxBytes) != cudaSuccess) return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
  }
  return true;
}

OnecatStatus hier_bare_launch(const HierTp4Args& h, const void* send_buf, void* recv_buf,
                              size_t count, bool f32, const void* addend, OnecatStream stream) {
  BareArgs a{};
  a.in = send_buf;
  a.out = recv_buf;
  a.add = addend;
  a.pair0_mine = h.l1_mine;
  a.pair1_mine = h.l3_mine;
  a.cross_mine = h.l2_mine;
  a.pair0_peer = h.l1_peer;
  a.pair1_peer = h.l3_peer;
  a.cross_peer = h.l2_cross;
  a.count = static_cast<int32_t>(count);
  a.pos = h.pos;
  a.al8 = ((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) &
           7u) == 0u;
  const int blocks = hier_bare_blocks(count, f32, kHierThreads);
  const BareKernel k = bare_pick(!f32 ? kBareF16 : (addend ? kBareF32Add : kBareF32));
  k<<<blocks, kHierThreads, 0, detail::unwrap_stream(stream)>>>(a, h.ctr, h.abort_flag);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

void preload_comm_hier_bare_module() {
  cudaFuncAttributes attr{};
  for (int fmt = kBareF16; fmt <= kBareF32Add; ++fmt) {
    (void)cudaFuncGetAttributes(&attr, bare_pick(fmt));
  }
}

}  // namespace onecat::comm
