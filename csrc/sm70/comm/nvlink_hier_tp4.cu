// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Switch-Aware Hierarchical TP4 AllReduce (PCIe switch pairs, SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
//
// Topology: GPUs at positions {0,1} share PCIe switch A, {2,3} share switch B.
// Position p: in-pair partner p^1, cross partner p^2. Element units of 3 are
// interleaved in warp-sized groups of 32: even groups are owned by positions
// {0,2}, odd groups by {1,3}. One thread = one own unit + one partner unit.
//
//   L1  p -> p^1  raw inputs of the partner-owned unit        (in-pair P2P push)
//   L2  p -> p^2  pair partial sums of the own unit           (host RAM or P2P push)
//   L3  p -> p^1  final values of the own unit                (in-pair P2P push)
//
//   final = fp16((x[p] + x[p^1]) + (x[p^2] + x[p^3]))  (FP32, commutative => all
//   ranks bit-identical). FP16 `exact` sends both raw FP16 inputs of the pair on
//   L2 (2 words / 3 elems; the receiver rebuilds the same FP32 partial, so there
//   is one rounding, equal to a CPU FP32 reference). FP16 `fast` rounds the pair
//   partial to FP16 on both sides before the cross add (1 word / 3 elems, still
//   bit-identical across ranks). FP32 payloads send FP32 partials (3 words).
//
// Words: 8 bytes = 3 x FP16 + 16-bit tag, or 1 x FP32 + 32-bit tag. Tag = per-block
// call counter + 1; slots double-buffered by counter parity; receivers spin on a
// plain volatile 8-byte load (no flags, no fences, no peer reads). FP16 and FP32
// calls use separate inbox regions and separate counters (word layouts and tag
// widths differ, so a shared inbox lets a stale word of one format match the
// other's tag). A slot word is only ever written by the same (block, thread) of
// the same class on the peer rank, so per-block counters stay in lockstep even
// when the element count (grid size) changes between calls. Writers re-stamp
// every slot of their block on calls 0 and 1 mod 16,384, so a stale word is at
// most 16,386 calls old and a 16-bit tag never aliases.
// ONECAT_HIER_TP4_F32PACK=1 (off by default) sends 3 x FP32 as 2 words of 48 bits + a
// 16-bit tag instead of 3 words (nvlink_hier_f32pack.cuh): same calls, same sum order,
// same bits, 2/3 of the bytes on every link. It takes over the FP32 inboxes and counters.
// ONECAT_HIER_TP4_BARE=1 (off by default) replaces these kernels by the tag-free wire of
// nvlink_hier_bare.cuh: same calls, same sum order, fewer bytes on every link.
// Spins are bounded (~2 s). On timeout the shared pinned abort word is raised
// (sticky). A block that saw a failed wait, or found the abort word set at
// kernel start, writes NaN to all of its outputs: no call ever returns stale
// data. The host entry point returns ONECAT_ERR_ABORTED from then on and the
// engine checks onecat_comm_hier_status once per step (onecat-ops hier_check).
#include "comm/nvlink_comm_common.cuh"
#include "comm/nvlink_hier_bare.cuh"

#include <climits>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace onecat::comm {

namespace {

enum HierFmt : int {
  kFmtH16 = 0,
  kFmtH16Exact = 1,
  kFmtF32 = 2,
  kFmtF32Pack = 3,     // packed FP32 wire
  kFmtF32PackAdd = 4,  // the same, input = FP32 `in` + FP16 `add`
};
constexpr int kHierPlainFmts = 3;
constexpr int kHierFmts = 5;

constexpr long long kHierSpinCycles = 3000000000LL;  // ~2 s at 1.4-1.5 GHz
constexpr uint32_t kHierStampMask = 0x3FFEu;          // calls 0,1 mod 16384
// Multi-word units (FP32: 3 words, exact FP16 on L2: 2 words) are stored planar:
// word j of unit u at j * kHierPlane + u, so one warp store covers 256 contiguous
// bytes (a strided layout splits it into scattered 8-byte PCIe writes).
constexpr size_t kHierPlane = static_cast<size_t>(kHierCapUnits);

__device__ __forceinline__ uint64_t hv_ld(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void hv_st(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint32_t hv_ld_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void hv_st_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ uint64_t pack_h3(uint32_t h0, uint32_t h1,
                                            uint32_t h2, uint32_t tag) {
  return static_cast<uint64_t>(h0 & 0xFFFFu) |
         (static_cast<uint64_t>(h1 & 0xFFFFu) << 16) |
         (static_cast<uint64_t>(h2 & 0xFFFFu) << 32) |
         (static_cast<uint64_t>(tag & 0xFFFFu) << 48);
}

__device__ __forceinline__ uint64_t pack_f1(uint32_t fbits, uint32_t tag) {
  return static_cast<uint64_t>(fbits) | (static_cast<uint64_t>(tag) << 32);
}

__device__ __forceinline__ float h2f(uint32_t bits) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(bits & 0xFFFFu)));
}

__device__ __forceinline__ uint32_t f2h(float f) {
  return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(f)));
}

// Spin on one local (or pinned host) word until its tag matches.
template <bool TAG32>
__device__ __forceinline__ bool hier_wait(const uint64_t* p, uint32_t tag,
                                          uint32_t* abort_flag, uint64_t& w) {
  const uint32_t want = TAG32 ? tag : (tag & 0xFFFFu);
  uint32_t k = 0;
  long long t0 = 0;
  for (;;) {
    w = hv_ld(p);
    const uint32_t got = TAG32 ? static_cast<uint32_t>(w >> 32)
                               : static_cast<uint32_t>(w >> 48);
    if (got == want) return true;
    if (((++k) & 1023u) == 0u) {
      if (hv_ld_u32(abort_flag) != 0u) return false;
      const long long now = clock64();
      if (k == 1024u) {
        t0 = now;
      } else if (now - t0 > kHierSpinCycles) {
        hv_st_u32(abort_flag, 1u);
        __threadfence_system();  // flag visible before any later push of this thread
        return false;
      }
    }
  }
}

template <bool F32>
__device__ __forceinline__ void hier_load_unit(const void* in, int u, int count,
                                               uint32_t (&b)[3]) {
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int e = u * 3 + j;
    if (e < count) {
      b[j] = F32 ? __float_as_uint(static_cast<const float*>(in)[e])
                 : static_cast<uint32_t>(static_cast<const uint16_t*>(in)[e]);
    } else {
      b[j] = 0u;
    }
  }
}

template <bool F32>
__device__ __forceinline__ void hier_store_unit(void* out, int u, int count,
                                                const uint32_t (&b)[3]) {
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int e = u * 3 + j;
    if (e < count) {
      if constexpr (F32) {
        static_cast<float*>(out)[e] = __uint_as_float(b[j]);
      } else {
        static_cast<uint16_t*>(out)[e] = static_cast<uint16_t>(b[j]);
      }
    }
  }
}

// in[e] + add[e], the FP32 sum v41_add_fp32_fp16_kernel writes.
__device__ __forceinline__ void hier_add_unit(const void* add, int u, int count,
                                              uint32_t (&b)[3]) {
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    const int e = u * 3 + j;
    if (e < count) {
      b[j] = __float_as_uint(__uint_as_float(b[j]) + h2f(static_cast<const uint16_t*>(add)[e]));
    }
  }
}

// Push one unit (raw inputs or finals) as 1 H16 word, 3 F32 words or 2 packed F32 words.
template <bool F32, bool PACK = false>
__device__ __forceinline__ void hier_push_unit(uint64_t* dst,
                                               const uint32_t (&b)[3],
                                               uint32_t tag) {
  if constexpr (PACK) {
    hv_st(dst, hier_f32p_w0(b[0], b[1], tag));
    hv_st(dst + kHierPlane, hier_f32p_w1(b[1], b[2], tag));
  } else if constexpr (F32) {
    hv_st(dst, pack_f1(b[0], tag));
    hv_st(dst + kHierPlane, pack_f1(b[1], tag));
    hv_st(dst + 2 * kHierPlane, pack_f1(b[2], tag));
  } else {
    hv_st(dst, pack_h3(b[0], b[1], b[2], tag));
  }
}

template <bool F32, bool PACK = false>
__device__ __forceinline__ bool hier_recv_unit(const uint64_t* src, uint32_t tag,
                                               uint32_t* abort_flag,
                                               uint32_t (&b)[3]) {
  uint64_t w = 0;
  bool ok = true;
  if constexpr (PACK) {
    uint64_t w1 = 0;
    ok = hier_wait<false>(src, tag, abort_flag, w);
    ok = ok && hier_wait<false>(src + kHierPlane, tag, abort_flag, w1);
    hier_f32p_unpack(w, w1, b);
  } else if constexpr (F32) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      ok = ok && hier_wait<true>(src + j * kHierPlane, tag, abort_flag, w);
      b[j] = static_cast<uint32_t>(w);
    }
  } else {
    ok = hier_wait<false>(src, tag, abort_flag, w);
#pragma unroll
    for (int j = 0; j < 3; ++j) b[j] = static_cast<uint32_t>(w >> (16 * j)) & 0xFFFFu;
  }
  return ok;
}

template <int FMT>
__global__ __launch_bounds__(kHierThreads, 4) void p2p_hier_tp4_allreduce_kernel(
    HierTp4Args a) {
  constexpr bool kPack = (FMT == kFmtF32Pack || FMT == kFmtF32PackAdd);
  constexpr bool kF32 = (FMT == kFmtF32) || kPack;
  constexpr size_t kW2 =
      kPack ? 2u : (kF32 ? 3u : (FMT == kFmtH16Exact ? 2u : 1u));  // L2 planes

  const uint32_t seq = hv_ld_u32(a.ctr + blockIdx.x);
  // Sticky abort: one pinned-host read per block, issued now, consumed at the end
  // (its latency overlaps the exchange).
  const uint32_t aborted0 = (threadIdx.x == 0) ? hv_ld_u32(a.abort_flag) : 0u;
  const uint32_t tag = seq + 1u;
  const size_t base = static_cast<size_t>(seq & 1u) * kHierSlotWords;
  const int t = static_cast<int>(blockIdx.x) * kHierThreads + static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int pg = t >> 5;
  const int u_own = ((((pg << 1) | a.own_bit)) << 5) | lane;
  const int u_prt = ((((pg << 1) | (a.own_bit ^ 1))) << 5) | lane;
  const int nunits = (a.count + 2) / 3;
  const bool has_own = u_own < nunits;
  const bool has_prt = u_prt < nunits;
  const bool stamp = (seq & kHierStampMask) == 0u;

  uint32_t mine[3], prt[3];
  hier_load_unit<kF32>(a.in, u_own, a.count, mine);
  hier_load_unit<kF32>(a.in, u_prt, a.count, prt);
  if constexpr (FMT == kFmtF32PackAdd) {
    hier_add_unit(a.add, u_own, a.count, mine);
    hier_add_unit(a.add, u_prt, a.count, prt);
  }

  // L1 push: partner-owned raw inputs (or a tag refresh of an unused slot).
  if (has_prt || stamp) {
    hier_push_unit<kF32, kPack>(a.l1_peer + base + static_cast<size_t>(u_prt), prt, tag);
  }

  bool ok = true;
  if (has_own) {
    // L1 receive + pair partial (FP32, commutative within the pair).
    uint32_t pr[3];
    ok = hier_recv_unit<kF32, kPack>(a.l1_mine + base + static_cast<size_t>(u_own),
                                     tag, a.abort_flag, pr);
    float s[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      s[j] = kF32 ? (__uint_as_float(mine[j]) + __uint_as_float(pr[j]))
                  : (h2f(mine[j]) + h2f(pr[j]));
    }
    // L2: exchange pair partials with the cross-switch partner.
    uint64_t* x = a.l2_cross + base + static_cast<size_t>(u_own);
    const uint64_t* y = a.l2_mine + base + static_cast<size_t>(u_own);
    uint32_t fin[3];
    if constexpr (kPack) {
      const uint32_t sb[3] = {__float_as_uint(s[0]), __float_as_uint(s[1]),
                              __float_as_uint(s[2])};
      if (ok) hier_push_unit<true, true>(x, sb, tag);
      uint32_t q[3] = {0u, 0u, 0u};
      if (ok) ok = hier_recv_unit<true, true>(y, tag, a.abort_flag, q);
#pragma unroll
      for (int j = 0; j < 3; ++j) fin[j] = __float_as_uint(s[j] + __uint_as_float(q[j]));
    } else if constexpr (kF32) {
      if (ok) {
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          hv_st(x + j * kHierPlane, pack_f1(__float_as_uint(s[j]), tag));
        }
      }
      uint32_t q[3] = {0u, 0u, 0u};
      if (ok) ok = hier_recv_unit<true>(y, tag, a.abort_flag, q);
#pragma unroll
      for (int j = 0; j < 3; ++j) fin[j] = __float_as_uint(s[j] + __uint_as_float(q[j]));
    } else if constexpr (FMT == kFmtH16Exact) {
      if (ok) {
        hv_st(x, pack_h3(mine[0], mine[1], mine[2], tag));
        hv_st(x + kHierPlane, pack_h3(pr[0], pr[1], pr[2], tag));
      }
      uint32_t qa[3] = {0u, 0u, 0u}, qb[3] = {0u, 0u, 0u};
      if (ok) ok = hier_recv_unit<false>(y, tag, a.abort_flag, qa);
      if (ok) ok = hier_recv_unit<false>(y + kHierPlane, tag, a.abort_flag, qb);
#pragma unroll
      for (int j = 0; j < 3; ++j) fin[j] = f2h(s[j] + (h2f(qa[j]) + h2f(qb[j])));
    } else {
      uint32_t p16[3];
#pragma unroll
      for (int j = 0; j < 3; ++j) p16[j] = f2h(s[j]);
      if (ok) hv_st(x, pack_h3(p16[0], p16[1], p16[2], tag));
      uint32_t q[3] = {0u, 0u, 0u};
      if (ok) ok = hier_recv_unit<false>(y, tag, a.abort_flag, q);
#pragma unroll
      for (int j = 0; j < 3; ++j) fin[j] = f2h(h2f(p16[j]) + h2f(q[j]));
    }
    // L3: publish own finals locally and to the in-pair partner.
    if (ok) {
      hier_store_unit<kF32>(a.out, u_own, a.count, fin);
      hier_push_unit<kF32, kPack>(a.l3_peer + base + static_cast<size_t>(u_own), fin, tag);
    }
  } else if (stamp) {
    const uint32_t z[3] = {0u, 0u, 0u};
    uint64_t* x = a.l2_cross + base + static_cast<size_t>(u_own);
#pragma unroll
    for (size_t j = 0; j < kW2; ++j) {
      hv_st(x + j * kHierPlane, (kF32 && !kPack) ? pack_f1(0u, tag) : pack_h3(0u, 0u, 0u, tag));
    }
    hier_push_unit<kF32, kPack>(a.l3_peer + base + static_cast<size_t>(u_own), z, tag);
  }

  // L3 receive: finals of the partner-owned unit.
  if (has_prt && ok) {
    uint32_t o[3];
    ok = hier_recv_unit<kF32, kPack>(a.l3_mine + base + static_cast<size_t>(u_prt), tag,
                                     a.abort_flag, o);
    if (ok) hier_store_unit<kF32>(a.out, u_prt, a.count, o);
  }

  // Any failed wait in the block, or an abort raised before this call: the whole
  // block's outputs become NaN (never stale values).
  if (__syncthreads_or((!ok) || (aborted0 != 0u))) {
    const uint32_t nan = kF32 ? 0x7FC00000u : 0x7E00u;
    const uint32_t z[3] = {nan, nan, nan};
    if (has_own) hier_store_unit<kF32>(a.out, u_own, a.count, z);
    if (has_prt) hier_store_unit<kF32>(a.out, u_prt, a.count, z);
  }
  if (threadIdx.x == 0) hv_st_u32(a.ctr + blockIdx.x, seq + 1u);
}

using HierKernel = void (*)(HierTp4Args);

// HOST_L2 and P2P_L2 share one kernel: only the L2 pointers differ.
HierKernel hier_pick(int fmt) {
  switch (fmt) {
    case kFmtH16:
      return p2p_hier_tp4_allreduce_kernel<kFmtH16>;
    case kFmtH16Exact:
      return p2p_hier_tp4_allreduce_kernel<kFmtH16Exact>;
    case kFmtF32Pack:
      return p2p_hier_tp4_allreduce_kernel<kFmtF32Pack>;
    case kFmtF32PackAdd:
      return p2p_hier_tp4_allreduce_kernel<kFmtF32PackAdd>;
    default:
      return p2p_hier_tp4_allreduce_kernel<kFmtF32>;
  }
}

__global__ void hier_probe_kernel(uint64_t* dst, uint64_t v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    hv_st(dst, v);
    __threadfence_system();
  }
}

// ---- Host-side topology probe ----

std::string hier_env(const char* key) {
  const char* v = std::getenv(key);
  std::string s = v ? v : "";
  for (char& c : s) c = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
  return s;
}

bool hier_pci_path(int dev, std::vector<std::string>& comps) {
  char bus[32] = {};
  if (cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  std::string id(bus);
  for (char& c : id) c = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
  char resolved[PATH_MAX] = {};
  if (realpath(("/sys/bus/pci/devices/" + id).c_str(), resolved) == nullptr) return false;
  comps.clear();
  std::string cur;
  for (const char* p = resolved; *p; ++p) {
    if (*p == '/') {
      if (!cur.empty()) comps.push_back(cur);
      cur.clear();
    } else {
      cur.push_back(*p);
    }
  }
  if (!cur.empty()) comps.push_back(cur);
  return !comps.empty();
}

int hier_common_depth(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
  return static_cast<int>(n);
}

// Finds the pairing {a,b},{c,d} whose in-pair PCI ancestors are strictly deeper
// than every cross-pair ancestor (= two GPUs behind each of two switches).
bool hier_find_pairs(const int32_t* dev_ids, int32_t pos[4]) {
  std::vector<std::string> path[4];
  for (int r = 0; r < 4; ++r) {
    if (!hier_pci_path(dev_ids[r], path[r])) return false;
  }
  static const int kMatch[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
  int best = -1;
  int best_score = 0;
  for (int m = 0; m < 3; ++m) {
    const int a = kMatch[m][0], b = kMatch[m][1], c = kMatch[m][2], d = kMatch[m][3];
    const int in_min = std::min(hier_common_depth(path[a], path[b]),
                                hier_common_depth(path[c], path[d]));
    const int cross_max = std::max(
        std::max(hier_common_depth(path[a], path[c]), hier_common_depth(path[a], path[d])),
        std::max(hier_common_depth(path[b], path[c]), hier_common_depth(path[b], path[d])));
    if (in_min - cross_max > best_score) {
      best_score = in_min - cross_max;
      best = m;
    }
  }
  if (best < 0) return false;
  for (int k = 0; k < 4; ++k) pos[kMatch[best][k]] = k;
  return true;
}

bool hier_can_access(int a, int b) {
  int ok = 0;
  if (cudaDeviceCanAccessPeer(&ok, a, b) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return ok != 0;
}

bool hier_enable_peer(int a, int b) {
  detail::ScopedDevice sd(a);
  if (sd.err != cudaSuccess) return false;
  const cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
  if (e == cudaErrorPeerAccessAlreadyEnabled) {
    (void)cudaGetLastError();
    return true;
  }
  if (e != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

// Live 8-byte push writer -> reader into the reader's inbox word `slot`, readback on host.
bool hier_probe_link(int wdev, int rdev, uint64_t* inbox, size_t slot, bool host_mem,
                     uint64_t magic) {
  {
    detail::ScopedDevice sd(wdev);
    if (sd.err != cudaSuccess) return false;
    hier_probe_kernel<<<1, 32>>>(inbox + slot, magic);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  uint64_t got = 0;
  if (host_mem) {
    got = *reinterpret_cast<volatile uint64_t*>(inbox + slot);
    inbox[slot] = 0;
  } else {
    detail::ScopedDevice sd(rdev);
    if (sd.err != cudaSuccess ||
        cudaMemcpy(&got, inbox + slot, sizeof(got), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemset(inbox + slot, 0, sizeof(got)) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
  }
  return got == magic;
}

bool hier_alloc(HierTp4State& h, bool host_l2) {
  for (int r = 0; r < 4; ++r) {
    detail::ScopedDevice sd(h.dev[r]);
    if (sd.err != cudaSuccess) return false;
    void* p = nullptr;
    auto dev_zero = [&](size_t bytes) -> void* {
      void* q = nullptr;
      if (cudaMalloc(&q, bytes) != cudaSuccess) return nullptr;
      if (cudaMemset(q, 0, bytes) != cudaSuccess) {
        (void)cudaFree(q);
        return nullptr;
      }
      return q;
    };
    if ((p = dev_zero(kHierInboxBytes)) == nullptr) return false;
    h.l1[r] = static_cast<uint64_t*>(p);
    if ((p = dev_zero(kHierInboxBytes)) == nullptr) return false;
    h.l3[r] = static_cast<uint64_t*>(p);
    if ((p = dev_zero(sizeof(uint32_t) * kHierMaxBlocks * kHierClasses)) == nullptr) {
      return false;
    }
    h.ctr[r] = static_cast<uint32_t*>(p);
    if (host_l2) {
      if (cudaHostAlloc(&p, kHierInboxBytes, cudaHostAllocMapped | cudaHostAllocPortable) !=
          cudaSuccess) {
        return false;
      }
      std::memset(p, 0, kHierInboxBytes);
      h.l2_host[r] = static_cast<uint64_t*>(p);
    } else {
      if ((p = dev_zero(kHierInboxBytes)) == nullptr) return false;
      h.l2_vram[r] = static_cast<uint64_t*>(p);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) return false;
  }
  void* ab = nullptr;
  if (cudaHostAlloc(&ab, 256, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
    return false;
  }
  std::memset(ab, 0, 256);
  h.abort_host = static_cast<uint32_t*>(ab);
  return true;
}

bool hier_build_args(HierTp4State& h, bool host_l2) {
  int32_t rank_at[4] = {};
  for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
  for (int r = 0; r < 4; ++r) {
    detail::ScopedDevice sd(h.dev[r]);
    if (sd.err != cudaSuccess) return false;
    auto map_host = [&](void* hp, void** out) -> bool {
      if (cudaHostGetDevicePointer(out, hp, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      return true;
    };
    const int partner = rank_at[h.pos[r] ^ 1];
    const int cross = rank_at[h.pos[r] ^ 2];
    HierTp4Args a{};
    a.l1_mine = h.l1[r];
    a.l3_mine = h.l3[r];
    a.l1_peer = h.l1[partner];
    a.l3_peer = h.l3[partner];
    a.ctr = h.ctr[r];
    a.own_bit = h.pos[r] & 1;
    a.pos = h.pos[r];
    void* dp = nullptr;
    if (host_l2) {
      if (!map_host(h.l2_host[r], &dp)) return false;
      a.l2_mine = static_cast<uint64_t*>(dp);
      if (!map_host(h.l2_host[cross], &dp)) return false;
      a.l2_cross = static_cast<uint64_t*>(dp);
    } else {
      a.l2_mine = h.l2_vram[r];
      a.l2_cross = h.l2_vram[cross];
    }
    if (!map_host(h.abort_host, &dp)) return false;
    a.abort_flag = static_cast<uint32_t*>(dp);
    // Class c: its own inbox region and its own per-block counters.
    for (int c = 0; c < kHierClasses; ++c) {
      const size_t off = static_cast<size_t>(c) * kHierClassWords;
      HierTp4Args& ac = h.args[r][c];
      ac = a;
      ac.l1_mine += off;
      ac.l3_mine += off;
      ac.l1_peer += off;
      ac.l3_peer += off;
      ac.l2_mine += off;
      ac.l2_cross += off;
      ac.ctr += static_cast<size_t>(c) * kHierMaxBlocks;
    }
  }
  return true;
}

}  // namespace

void HierTp4State::release() noexcept {
  for (int r = 0; r < 4; ++r) {
    if (l1[r] || l3[r] || l2_vram[r] || ctr[r]) {
      detail::ScopedDevice sd(dev[r]);
      if (l1[r]) (void)cudaFree(l1[r]);
      if (l3[r]) (void)cudaFree(l3[r]);
      if (l2_vram[r]) (void)cudaFree(l2_vram[r]);
      if (ctr[r]) (void)cudaFree(ctr[r]);
    }
    if (l2_host[r]) (void)cudaFreeHost(l2_host[r]);
    l1[r] = l3[r] = l2_vram[r] = l2_host[r] = nullptr;
    ctr[r] = nullptr;
  }
  if (abort_host) (void)cudaFreeHost(abort_host);
  abort_host = nullptr;
  mode = HierTp4Mode::OFF;
  multirow = false;
  f32pack = HierF32PackSwitch{};
  bare = false;
}

void hier_tp4_setup(P2PGroup& g) {
  HierTp4State& h = g.hier;
  const std::string want = hier_env("ONECAT_HIER_TP4");
  if (want.empty() || want == "0" || want == "off") return;
  auto say = [&](const char* why) {
    std::fprintf(stderr, "[1cat-comm] hierarchical TP4 AR off (%s); flat path kept\n", why);
  };
  if (want != "auto" && want != "1" && want != "host" && want != "p2p") {
    say("unknown ONECAT_HIER_TP4 value");
    return;
  }
  if (g.world_size != 4 || g.all_p2p || !g.host_mapped) {
    say("needs TP=4 on a host-mapped (non-NVLink) group");
    return;
  }
  // M1 safety gate: any listed CUDA device must not carry P2P traffic.
  const std::string deny = hier_env("ONECAT_HIER_TP4_DENY");
  for (size_t i = 0; i < deny.size();) {
    size_t j = deny.find(',', i);
    if (j == std::string::npos) j = deny.size();
    const std::string tok = deny.substr(i, j - i);
    i = j + 1;
    if (tok.empty()) continue;
    const int d = std::atoi(tok.c_str());
    for (int r = 0; r < 4; ++r) {
      if (g.device_ids[r] == d) {
        say("device listed in ONECAT_HIER_TP4_DENY");
        return;
      }
    }
  }
  for (int r = 0; r < 4; ++r) h.dev[r] = g.device_ids[r];
  if (!hier_find_pairs(h.dev, h.pos)) {
    say("no two-switch pairing found in the PCI tree");
    return;
  }
  int32_t rank_at[4] = {};
  for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
  for (int p = 0; p < 4; ++p) {
    if (!hier_can_access(h.dev[rank_at[p]], h.dev[rank_at[p ^ 1]])) {
      say("in-pair P2P not available");
      return;
    }
  }
  bool cross_ok = true;
  for (int p = 0; p < 4; ++p) {
    cross_ok = cross_ok && hier_can_access(h.dev[rank_at[p]], h.dev[rank_at[p ^ 2]]);
  }
  if (want == "p2p" && !cross_ok) {
    say("cross-switch P2P not available");
    return;
  }
  const bool host_l2 = (want == "host") || !cross_ok;
  h.exact = hier_env("ONECAT_HIER_TP4_EXACT") != "0";
  for (int p = 0; p < 4; ++p) {
    bool en = hier_enable_peer(h.dev[rank_at[p]], h.dev[rank_at[p ^ 1]]);
    if (en && !host_l2) en = hier_enable_peer(h.dev[rank_at[p]], h.dev[rank_at[p ^ 2]]);
    if (!en) {
      say("cudaDeviceEnablePeerAccess failed");
      return;
    }
  }
  if (!hier_alloc(h, host_l2) || !hier_build_args(h, host_l2)) {
    (void)cudaGetLastError();
    h.release();
    say("inbox allocation failed");
    return;
  }
  // Live silicon probe of every link the protocol pushes over.
  bool ok = true;
  for (int p = 0; p < 4 && ok; ++p) {
    const int w = rank_at[p], q = rank_at[p ^ 1], x = rank_at[p ^ 2];
    const uint64_t magic = 0x1CA7000000000000ull | (uint64_t(0xA5u) << 24) |
                           (uint64_t(w) << 8) | uint64_t(q);
    ok = hier_probe_link(h.dev[w], h.dev[q], h.l1[q], static_cast<size_t>(p), false, magic);
    ok = ok && hier_probe_link(h.dev[w], h.dev[q], h.l3[q], static_cast<size_t>(p), false,
                               magic ^ 0xFFull);
    if (ok && host_l2) {
      ok = hier_probe_link(h.dev[w], h.dev[x], h.l2_host[x], static_cast<size_t>(p), true,
                           magic ^ 0xFF00ull);
    } else if (ok) {
      ok = hier_probe_link(h.dev[w], h.dev[x], h.l2_vram[x], static_cast<size_t>(p), false,
                           magic ^ 0xFF00ull);
    }
  }
  if (!ok) {
    h.release();
    say("P2P silicon probe failed");
    return;
  }
  h.mode = host_l2 ? HierTp4Mode::HOST_L2 : HierTp4Mode::P2P_L2;
  std::fprintf(stderr,
               "[1cat-comm] TP=4 hierarchical switch-aware AR on: pairs (GPU%d,GPU%d) + "
               "(GPU%d,GPU%d), level 2 via %s, FP16 %s, FP32 pair-sum order, <= %zu bytes/call "
               "(larger calls flat)\n",
               h.dev[rank_at[0]], h.dev[rank_at[1]], h.dev[rank_at[2]], h.dev[rank_at[3]],
               host_l2 ? "pinned host RAM" : "direct cross-switch P2P",
               h.exact ? "exact (one rounding)" : "FAST (FP16 partials)", kHierMaxBytes);
  const char* mr = std::getenv("ONECAT_HIER_MULTIROW");
  const int32_t mrv = hier_multirow_parse(mr);
  h.multirow = mrv == 1;
  if (mrv == 1) {
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical TP4 AR multi-row chunking on: calls of %zu..%zu bytes "
                 "run as <= %d back-to-back calls of <= %zu bytes (larger calls flat)\n",
                 kHierMaxBytes + 1u, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks,
                 kHierMaxBytes);
  } else if (mrv < 0) {
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical TP4 AR multi-row chunking off (unknown "
                 "ONECAT_HIER_MULTIROW value); calls above %zu bytes flat\n",
                 kHierMaxBytes);
  }
  h.f32pack = hier_f32pack_parse(std::getenv("ONECAT_HIER_TP4_F32PACK"),
                                 std::getenv("ONECAT_HIER_TP4_F32PACK_ADD"));
  if (h.f32pack.unknown) {
    std::fprintf(stderr,
                 "[1cat-comm] unknown ONECAT_HIER_TP4_F32PACK / ONECAT_HIER_TP4_F32PACK_ADD value "
                 "(treated as off)\n");
  }
  if (h.f32pack.pack) {
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical TP4 AR packed FP32 wire on: 3 values in 2 words, <= %zu "
                 "bytes per launch, fused FP16 add %s\n",
                 kHierF32PackArBytes, h.f32pack.add ? "on" : "off");
  }
  const int32_t bare = hier_multirow_parse(std::getenv("ONECAT_HIER_TP4_BARE"));
  if (bare == 1 && !host_l2 && h.exact) {
    if (!hier_bare_setup(h)) {
      (void)cudaGetLastError();
      h.release();
      say("tag-free wire setup failed");
      return;
    }
    h.bare = true;
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical TP4 AR tag-free wire on: <= %zu FP32 / %zu FP16 bytes per "
                 "launch, fused FP16 add on (replaces the packed FP32 wire)\n",
                 kHierBareF32Bytes, kHierBareF16Bytes);
  } else if (bare != 0) {
    std::fprintf(stderr, "[1cat-comm] hierarchical TP4 AR tag-free wire off (%s)\n",
                 bare < 0 ? "unknown ONECAT_HIER_TP4_BARE value"
                          : "needs cross-switch P2P and exact FP16 sums");
  }
}

bool hier_tp4_call_fits(size_t count, OnecatDtype dtype) noexcept {
  size_t esz = 0;
  if (dtype == ONECAT_DTYPE_FP16) {
    esz = 2;
  } else if (dtype == ONECAT_DTYPE_FP32) {
    esz = 4;
  } else {
    return false;
  }
  return count != 0 && count <= kHierMaxElems && count <= kHierMaxBytes / esz;
}

bool hier_tp4_multirow_fits(size_t count, OnecatDtype dtype, const void* send_buf,
                            const void* recv_buf) noexcept {
  size_t esz = 0;
  if (dtype == ONECAT_DTYPE_FP16) {
    esz = 2;
  } else if (dtype == ONECAT_DTYPE_FP32) {
    esz = 4;
  } else {
    return false;
  }
  if (count == 0 || count > kHierArMultiRowMaxBytes / esz) return false;
  const size_t bytes = count * esz;
  if (hier_chunk_plan(bytes, kHierMaxBytes, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks,
                      nullptr) == 0) {
    return false;
  }
  if (send_buf == nullptr || recv_buf == nullptr) return false;
  const auto s = reinterpret_cast<uintptr_t>(send_buf);
  const auto r = reinterpret_cast<uintptr_t>(recv_buf);
  if (((s | r) & (esz - 1u)) != 0u) return false;
  return s == r || s + bytes <= r || r + bytes <= s;
}

namespace {

// One in-cap hierarchical call; the caller has checked eligibility and the
// abort word.
OnecatStatus hier_ar_launch(OnecatComm comm, const HierTp4State& h, const void* send_buf,
                            void* recv_buf, size_t count, OnecatDtype dtype,
                            OnecatStream stream, const void* addend) {
  const int cls = (dtype == ONECAT_DTYPE_FP32) ? 1 : 0;
  if (h.bare) {
    return hier_bare_launch(h.args[comm->rank][cls], send_buf, recv_buf, count, cls == 1, addend,
                            stream);
  }
  HierTp4Args a = h.args[comm->rank][cls];
  a.in = send_buf;
  a.out = recv_buf;
  a.count = static_cast<int32_t>(count);
  a.add = addend;
  const int nunits = static_cast<int>((count + 2u) / 3u);
  const int npairs = ((nunits + 31) / 32 + 1) / 2;
  const int blocks = (npairs * 32 + kHierThreads - 1) / kHierThreads;
  const int fmt32 = !h.f32pack.pack ? kFmtF32 : (addend ? kFmtF32PackAdd : kFmtF32Pack);
  const int fmt = (dtype == ONECAT_DTYPE_FP32) ? fmt32 : (h.exact ? kFmtH16Exact : kFmtH16);
  const HierKernel k = hier_pick(fmt);
  k<<<blocks, kHierThreads, 0, detail::unwrap_stream(stream)>>>(a);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus hier_ar_aborted() {
  onecat::detail::set_last_error(
      "hierarchical TP4 all-reduce aborted earlier (bounded spin timed out on a rank); "
      "results since then are NaN, recreate the comm group");
  return ONECAT_ERR_ABORTED;
}

// The all-reduce; `addend` != nullptr (FP32 on the packed or tag-free wire only) = FP16 values the
// kernel adds to send_buf first.
OnecatStatus hier_ar_run(OnecatComm comm, const void* send_buf, void* recv_buf, size_t count,
                         OnecatDtype dtype, OnecatStream stream, const void* addend) {
  if (!comm || !comm->p2p_group) return ONECAT_ERR_UNSUPPORTED;
  P2PGroup& g = *comm->p2p_group;
  const HierTp4State& h = g.hier;
  if (h.mode == HierTp4Mode::OFF || g.world_size != 4) return ONECAT_ERR_UNSUPPORTED;
  const bool single = hier_tp4_call_fits(count, dtype);
  if (!single && !(h.multirow && hier_tp4_multirow_fits(count, dtype, send_buf, recv_buf))) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const uintptr_t esz = (dtype == ONECAT_DTYPE_FP16) ? 2u : 4u;
  if (((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) &
       (esz - 1u)) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (*reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) return hier_ar_aborted();
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  if (single) return hier_ar_launch(comm, h, send_buf, recv_buf, count, dtype, stream, addend);
  // Multi-row: consecutive in-cap sub-ranges, back to back on the same stream.
  // From here on only OK or an error is returned (never UNSUPPORTED).
  const size_t total = count * esz;
  size_t chunk = 0;
  const bool f32 = dtype == ONECAT_DTYPE_FP32;
  const int32_t n = h.bare ? hier_bare_plan(total, f32, &chunk)
                           : hier_ar_plan(total, f32 && h.f32pack.pack, &chunk);
  const auto* in = static_cast<const uint8_t*>(send_buf);
  auto* out = static_cast<uint8_t*>(recv_buf);
  const auto* add = static_cast<const uint8_t*>(addend);
  for (int32_t i = 0; i < n; ++i) {
    const size_t off = static_cast<size_t>(i) * chunk;
    const size_t len = hier_chunk_len(total, chunk, n, i);
    if (i > 0 && *reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) {
      return hier_ar_aborted();
    }
    const OnecatStatus st = hier_ar_launch(comm, h, in + off, out + off, len / esz, dtype, stream,
                                           add ? add + off / 2 : nullptr);
    if (st != ONECAT_OK) return st == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_INTERNAL : st;
  }
  return ONECAT_OK;
}

}  // namespace

OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf,
                                 void* recv_buf, size_t count,
                                 OnecatDtype dtype, OnecatStream stream) {
  return hier_ar_run(comm, send_buf, recv_buf, count, dtype, stream, nullptr);
}

long long hier_tp4_block0_calls(OnecatComm comm, int cls) {
  if (!comm || !comm->p2p_group || cls < 0 || cls >= kHierClasses) return -1;
  const HierTp4State& h = comm->p2p_group->hier;
  if (h.mode == HierTp4Mode::OFF) return -1;
  detail::ScopedDevice sd(comm->device_id);
  uint32_t v = 0;
  if (sd.err != cudaSuccess ||
      cudaMemcpy(&v, h.args[comm->rank][cls].ctr, sizeof(v), cudaMemcpyDeviceToHost) !=
          cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return v;
}

int hier_tp4_f32pack_state(OnecatComm comm) {
  if (!comm || !comm->p2p_group || comm->p2p_group->hier.mode == HierTp4Mode::OFF) return 0;
  const HierF32PackSwitch& s = comm->p2p_group->hier.f32pack;
  return (s.pack ? 1 : 0) | (s.add ? 2 : 0) | (comm->p2p_group->hier.bare ? 4 : 0);
}

void preload_comm_hier_module(bool f32pack) {
  cudaFuncAttributes attr{};
  for (int fmt = 0; fmt < (f32pack ? kHierFmts : kHierPlainFmts); ++fmt) {
    (void)cudaFuncGetAttributes(&attr, hier_pick(fmt));
  }
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_hier_status(OnecatComm comm, int32_t* out_mode,
                                                    int32_t* out_exact,
                                                    int32_t* out_position,
                                                    uint32_t* out_aborted) {
  if (!comm || !out_mode || !out_exact || !out_position || !out_aborted) {
    onecat::detail::set_last_error("onecat_comm_hier_status: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_mode = 0;
  *out_exact = 0;
  *out_position = -1;
  *out_aborted = 0;
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group) {
    return ONECAT_OK;
  }
  const onecat::comm::HierTp4State& h = comm->p2p_group->hier;
  if (h.mode == onecat::comm::HierTp4Mode::OFF) return ONECAT_OK;
  *out_mode = static_cast<int32_t>(h.mode);
  *out_exact = h.exact ? 1 : 0;
  *out_position = h.pos[comm->rank];
  *out_aborted = *reinterpret_cast<volatile const uint32_t*>(h.abort_host);
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_hier_all_reduce_add_fp32(
    OnecatComm comm, const float* send_fp32, const void* add_fp16, float* recv_fp32, size_t count,
    OnecatStream stream) {
  using namespace onecat::comm;
  if (!comm || !send_fp32 || !add_fp16 || !recv_fp32) {
    onecat::detail::set_last_error("onecat_comm_hier_all_reduce_add_fp32: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group ||
      !(comm->p2p_group->hier.f32pack.add || comm->p2p_group->hier.bare)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  // The kernels write recv while later launches still read the addend.
  if (count == 0 || count > kHierArMultiRowMaxBytes / sizeof(float)) return ONECAT_ERR_UNSUPPORTED;
  const auto a = reinterpret_cast<uintptr_t>(add_fp16);
  const auto r = reinterpret_cast<uintptr_t>(recv_fp32);
  if ((a & 1u) != 0u || (a < r + count * 4u && r < a + count * 2u)) return ONECAT_ERR_UNSUPPORTED;
  return hier_ar_run(comm, send_fp32, recv_fp32, count, ONECAT_DTYPE_FP32, stream, add_fp16);
}
