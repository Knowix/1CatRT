// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Switch-Aware Pair-First TP4 AllGather / AllToAll (PCIe switch pairs, SM70).
// SILICON HYGIENE: Zero local-memory spill (lmem == 0), <= 64 regs, 100% AOT sm_70.
//
// Topology: GPUs at positions {0,1} share PCIe switch A, {2,3} share switch B.
// Position p: in-pair partner q = p^1, cross partner x = p^2, diagonal y = p^3.
// Only the links p <-> q (in-pair P2P) and p <-> x (cross: direct P2P or pinned
// host RAM) carry traffic; y's data reaches p through q. This is the link set
// the M1 safety gate and the M4 all-reduce soak tests ran on.
//
// Each rank has an in-pair inbox A (local VRAM) and a cross inbox B (local VRAM
// or pinned host), two planes each. Thread u of block u / 128 handles unit u
// (6 bytes = 3 halves) of every slice on every card:
//
//   all_gather (slice = my S bytes)              all_to_all (slice j goes to rank j)
//   push q.A0[u] = mine[u]                       push q.A0[u] = send[q][u]
//   push x.B0[u] = mine[u]                       push x.B0[u] = send[x][u]
//                                                push x.B1[u] = send[y][u]   (x forwards it to y)
//   wait B0[u] = x's slice   -> out[x], fwd      wait B0[u] = x -> me        -> out[x]
//                                                wait B1[u] = x -> q (fwd)
//   push q.A1[u] = fwd (x's slice)               push q.A1[u] = fwd
//   wait A0[u] = q's slice   -> out[q]           wait A0[u] = q -> me        -> out[q]
//   wait A1[u] = y's slice   -> out[y]           wait A1[u] = y -> me        -> out[y]
//   out[me][u] = mine[u]                         out[me][u] = send[me][u]
//
// Cross-switch bytes per card per call: S (all_gather), 2S (all_to_all, the
// minimum: two of the three destinations sit behind the other switch).
// Critical path: one cross hop + one in-pair hop.
//
// Words: 8 bytes = 3 x 16-bit payload + 16-bit tag (tag = per-block call counter
// + 1). Slots are double-buffered by counter parity; all_gather and all_to_all
// use separate inbox regions and counters. A slot word is only ever written by
// the same (block, thread) of the same class on one fixed peer, so per-block
// counters stay in lockstep when the slice size (grid) changes between calls.
// Writers re-stamp the slots of unused units of their block on calls 0 and 1
// mod 16,384, so a stale word is at most 16,386 calls old and a 16-bit tag never
// aliases (same rule as the M4 all-reduce; CPU model in test_hier_gather_plan).
// Spins are bounded (~2 s); on timeout the shared pinned abort word is raised
// (sticky). A block that saw a failed wait, or found the abort word set at
// kernel start, writes 0xFF to every output byte it owns (NaN for FP16/FP32
// payloads): no call returns stale data. The host entry points return
// ONECAT_ERR_ABORTED from then on and the engine checks
// onecat_comm_hier_gather_status once per step (onecat-ops hier_gather_check).
#include "comm/nvlink_comm_common.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace onecat::comm {

namespace {

constexpr long long kHgSpinCycles = 3000000000LL;  // ~2 s at 1.4-1.5 GHz
constexpr uint32_t kHgStampMask = 0x3FFEu;         // calls 0,1 mod 16384
constexpr uint64_t kHgPayloadMask = 0x0000FFFFFFFFFFFFull;

__device__ __forceinline__ uint64_t hg_ld(const uint64_t* p) {
  uint64_t v;
  asm volatile("ld.volatile.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void hg_st(uint64_t* p, uint64_t v) {
  asm volatile("st.volatile.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ uint32_t hg_ld_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void hg_st_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Spin on one local (or pinned host) word until its 16-bit tag matches.
__device__ __forceinline__ bool hg_wait(const uint64_t* p, uint32_t tag, uint32_t* abort_flag,
                                        uint64_t& w) {
  const uint32_t want = tag & 0xFFFFu;
  uint32_t k = 0;
  long long t0 = 0;
  for (;;) {
    w = hg_ld(p);
    if (static_cast<uint32_t>(w >> 48) == want) return true;
    if (((++k) & 1023u) == 0u) {
      if (hg_ld_u32(abort_flag) != 0u) return false;
      const long long now = clock64();
      if (k == 1024u) {
        t0 = now;
      } else if (now - t0 > kHgSpinCycles) {
        hg_st_u32(abort_flag, 1u);
        __threadfence_system();  // flag visible before any later push of this thread
        return false;
      }
    }
  }
}

// Unit u of a slice of `nhalf` 16-bit halves: halves 3u .. 3u+2 (fewer at the end).
__device__ __forceinline__ uint64_t hg_ld_unit(const uint16_t* s, int u, int nhalf) {
  const int h = 3 * u;
  uint64_t v = 0;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    if (h + j < nhalf) v |= static_cast<uint64_t>(s[h + j]) << (16 * j);
  }
  return v;
}

__device__ __forceinline__ void hg_st_unit(uint16_t* d, int u, int nhalf, uint64_t v) {
  const int h = 3 * u;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    if (h + j < nhalf) d[h + j] = static_cast<uint16_t>(v >> (16 * j));
  }
}

template <bool A2A>
__global__ __launch_bounds__(kHgThreads, 4) void p2p_hier_gather_kernel(HierGatherArgs a) {
  const uint32_t seq = hg_ld_u32(a.ctr + blockIdx.x);
  // Sticky abort: one pinned-host read per block, issued now, consumed at the end.
  const uint32_t aborted0 = (threadIdx.x == 0) ? hg_ld_u32(a.abort_flag) : 0u;
  const uint32_t tag = seq + 1u;
  const uint64_t tg = static_cast<uint64_t>(tag & 0xFFFFu) << 48;
  const size_t base = static_cast<size_t>(seq & 1u) * kHgSlotWords;
  const int u = static_cast<int>(blockIdx.x) * kHgThreads + static_cast<int>(threadIdx.x);
  const int nhalf = a.slice_bytes >> 1;
  const int nunits = (nhalf + 2) / 3;
  const bool has = u < nunits;
  const bool stamp = (seq & kHgStampMask) == 0u;
  const size_t sl = static_cast<size_t>(a.stride_bytes >> 1);  // halves between rank slices
  const auto* in = static_cast<const uint16_t*>(a.in);
  auto* out = static_cast<uint16_t*>(a.out);

  uint64_t d_self = 0, d_q = 0, d_x = 0, d_y = 0;
  if (has) {
    if constexpr (A2A) {
      d_self = hg_ld_unit(in + static_cast<size_t>(a.rank) * sl, u, nhalf);
      d_q = hg_ld_unit(in + static_cast<size_t>(a.rank_q) * sl, u, nhalf);
      d_x = hg_ld_unit(in + static_cast<size_t>(a.rank_x) * sl, u, nhalf);
      d_y = hg_ld_unit(in + static_cast<size_t>(a.rank_y) * sl, u, nhalf);
    } else {
      d_self = hg_ld_unit(in, u, nhalf);
      d_q = d_self;
      d_x = d_self;
    }
  }

  uint64_t* a0_peer = a.a_peer + base + static_cast<size_t>(u);
  uint64_t* a1_peer = a0_peer + kHgPlaneWords;
  uint64_t* b0_cross = a.b_cross + base + static_cast<size_t>(u);
  // Level 1 pushes: everything that depends only on my own input (or a tag
  // refresh of a slot this thread owns but does not use this call).
  if (has || stamp) {
    hg_st(a0_peer, d_q | tg);
    hg_st(b0_cross, d_x | tg);
    if constexpr (A2A) hg_st(b0_cross + kHgPlaneWords, d_y | tg);
  }

  bool ok = true;
  if (has) {
    const uint64_t* b0_mine = a.b_mine + base + static_cast<size_t>(u);
    const uint64_t* a0_mine = a.a_mine + base + static_cast<size_t>(u);
    uint64_t w = 0;
    ok = hg_wait(b0_mine, tag, a.abort_flag, w);
    const uint64_t v_x = w & kHgPayloadMask;
    uint64_t fwd = v_x;
    if constexpr (A2A) {
      if (ok) ok = hg_wait(b0_mine + kHgPlaneWords, tag, a.abort_flag, w);
      fwd = w & kHgPayloadMask;
    }
    // Level 2: forward what the cross partner sent for my in-pair partner.
    if (ok) {
      hg_st(a1_peer, fwd | tg);
      hg_st_unit(out + static_cast<size_t>(a.rank_x) * sl, u, nhalf, v_x);
    }
    if (ok) {
      ok = hg_wait(a0_mine, tag, a.abort_flag, w);
      if (ok) hg_st_unit(out + static_cast<size_t>(a.rank_q) * sl, u, nhalf, w & kHgPayloadMask);
    }
    if (ok) {
      ok = hg_wait(a0_mine + kHgPlaneWords, tag, a.abort_flag, w);
      if (ok) hg_st_unit(out + static_cast<size_t>(a.rank_y) * sl, u, nhalf, w & kHgPayloadMask);
    }
    if (ok) hg_st_unit(out + static_cast<size_t>(a.rank) * sl, u, nhalf, d_self);
  } else if (stamp) {
    hg_st(a1_peer, tg);
  }

  // Any failed wait in the block, or an abort raised before this call: every
  // output byte of the block's units becomes 0xFF (never stale data).
  if (__syncthreads_or((!ok) || (aborted0 != 0u))) {
    if (has) {
      const uint64_t ff = kHgPayloadMask;
      for (int s = 0; s < 4; ++s) hg_st_unit(out + static_cast<size_t>(s) * sl, u, nhalf, ff);
    }
  }
  if (threadIdx.x == 0) hg_st_u32(a.ctr + blockIdx.x, seq + 1u);
}

// Pair-first DCP O+LSE hops (classes 2 / 3). One peer per call, one hop:
//   CROSS == false (class 2): plane 0 <- my slice for rank_q, plane 1 <- my
//     slice for rank_y, pushed to the in-pair partner; I receive the partner's
//     slices for me (plane 0 -> out slot 0) and for rank_x (plane 1 -> slot 1).
//   CROSS == true (class 3): plane 0 <- slot 0 of `in`, pushed to the cross
//     partner; I receive its plane 0 into slot 0 of `out`.
// Same tags, parity, bounded spin, sticky abort and 0xFF fill as the gather.
// Each class only ever writes and waits on its own planes, written by the same
// (block, thread) of the same class on the one peer it talks to, so its
// per-block counters stay in lockstep; a call re-stamps both of its planes
// (used or not) on calls 0 and 1 mod 16,384.
template <bool CROSS>
__global__ __launch_bounds__(kHgThreads, 4) void p2p_hier_pf_kernel(HierGatherArgs a) {
  const uint32_t seq = hg_ld_u32(a.ctr + blockIdx.x);
  const uint32_t aborted0 = (threadIdx.x == 0) ? hg_ld_u32(a.abort_flag) : 0u;
  const uint32_t tag = seq + 1u;
  const uint64_t tg = static_cast<uint64_t>(tag & 0xFFFFu) << 48;
  const size_t base = static_cast<size_t>(seq & 1u) * kHgSlotWords;
  const int u = static_cast<int>(blockIdx.x) * kHgThreads + static_cast<int>(threadIdx.x);
  const int nhalf = a.slice_bytes >> 1;
  const int nunits = (nhalf + 2) / 3;
  const bool has = u < nunits;
  const bool stamp = (seq & kHgStampMask) == 0u;
  const size_t sl = static_cast<size_t>(a.stride_bytes >> 1);  // halves between slots
  const auto* in = static_cast<const uint16_t*>(a.in);
  auto* out = static_cast<uint16_t*>(a.out);
  // Push target and receive inbox: in-pair -> a planes, cross -> b planes.
  uint64_t* dst = (CROSS ? a.b_cross : a.a_peer) + base + static_cast<size_t>(u);
  const uint64_t* src = (CROSS ? a.b_mine : a.a_mine) + base + static_cast<size_t>(u);
  uint64_t d0 = 0, d1 = 0;
  if (has) {
    if constexpr (CROSS) {
      d0 = hg_ld_unit(in, u, nhalf);
    } else {
      d0 = hg_ld_unit(in + static_cast<size_t>(a.rank_q) * sl, u, nhalf);
      d1 = hg_ld_unit(in + static_cast<size_t>(a.rank_y) * sl, u, nhalf);
    }
  }
  if (has || stamp) {
    hg_st(dst, d0 | tg);
    if (!CROSS || stamp) hg_st(dst + kHgPlaneWords, d1 | tg);
  }
  bool ok = true;
  if (has) {
    uint64_t w = 0;
    ok = hg_wait(src, tag, a.abort_flag, w);
    if (ok) hg_st_unit(out, u, nhalf, w & kHgPayloadMask);
    if constexpr (!CROSS) {
      if (ok) ok = hg_wait(src + kHgPlaneWords, tag, a.abort_flag, w);
      if (ok) hg_st_unit(out + sl, u, nhalf, w & kHgPayloadMask);
    }
  }
  if (__syncthreads_or((!ok) || (aborted0 != 0u))) {
    if (has) {
      hg_st_unit(out, u, nhalf, kHgPayloadMask);
      if constexpr (!CROSS) hg_st_unit(out + sl, u, nhalf, kHgPayloadMask);
    }
  }
  if (threadIdx.x == 0) hg_st_u32(a.ctr + blockIdx.x, seq + 1u);
}

__global__ void hg_probe_kernel(uint64_t* dst, uint64_t v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    hg_st(dst, v);
    __threadfence_system();
  }
}

// ---- Host-side topology probe (same rules as the M4 all-reduce) ----

std::string hg_env(const char* key) {
  const char* v = std::getenv(key);
  std::string s = v ? v : "";
  for (char& c : s) c = static_cast<char>((c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c);
  return s;
}

bool hg_pci_path(int dev, std::vector<std::string>& comps) {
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

int hg_common_depth(const std::vector<std::string>& a, const std::vector<std::string>& b) {
  size_t n = 0;
  while (n < a.size() && n < b.size() && a[n] == b[n]) ++n;
  return static_cast<int>(n);
}

// Finds the pairing {a,b},{c,d} whose in-pair PCI ancestors are strictly deeper
// than every cross-pair ancestor (= two GPUs behind each of two switches).
bool hg_find_pairs(const int32_t* dev_ids, int32_t pos[4]) {
  std::vector<std::string> path[4];
  for (int r = 0; r < 4; ++r) {
    if (!hg_pci_path(dev_ids[r], path[r])) return false;
  }
  static const int kMatch[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
  int best = -1;
  int best_score = 0;
  for (int m = 0; m < 3; ++m) {
    const int a = kMatch[m][0], b = kMatch[m][1], c = kMatch[m][2], d = kMatch[m][3];
    const int in_min =
        std::min(hg_common_depth(path[a], path[b]), hg_common_depth(path[c], path[d]));
    const int cross_max =
        std::max(std::max(hg_common_depth(path[a], path[c]), hg_common_depth(path[a], path[d])),
                 std::max(hg_common_depth(path[b], path[c]), hg_common_depth(path[b], path[d])));
    if (in_min - cross_max > best_score) {
      best_score = in_min - cross_max;
      best = m;
    }
  }
  if (best < 0) return false;
  for (int k = 0; k < 4; ++k) pos[kMatch[best][k]] = k;
  return true;
}

bool hg_can_access(int a, int b) {
  int ok = 0;
  if (cudaDeviceCanAccessPeer(&ok, a, b) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return ok != 0;
}

bool hg_enable_peer(int a, int b) {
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
bool hg_probe_link(int wdev, int rdev, uint64_t* inbox, size_t slot, bool host_mem,
                   uint64_t magic) {
  {
    detail::ScopedDevice sd(wdev);
    if (sd.err != cudaSuccess) return false;
    hg_probe_kernel<<<1, 32>>>(inbox + slot, magic);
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

bool hg_alloc(HierGatherState& h, bool host_l2) {
  for (int r = 0; r < 4; ++r) {
    detail::ScopedDevice sd(h.dev[r]);
    if (sd.err != cudaSuccess) return false;
    auto dev_zero = [&](size_t bytes) -> void* {
      void* q = nullptr;
      if (cudaMalloc(&q, bytes) != cudaSuccess) return nullptr;
      if (cudaMemset(q, 0, bytes) != cudaSuccess) {
        (void)cudaFree(q);
        return nullptr;
      }
      return q;
    };
    void* p = nullptr;
    if ((p = dev_zero(kHgInboxBytes)) == nullptr) return false;
    h.a[r] = static_cast<uint64_t*>(p);
    if ((p = dev_zero(sizeof(uint32_t) * kHgMaxBlocks * kHgClasses)) == nullptr) return false;
    h.ctr[r] = static_cast<uint32_t*>(p);
    if (host_l2) {
      if (cudaHostAlloc(&p, kHgInboxBytes, cudaHostAllocMapped | cudaHostAllocPortable) !=
          cudaSuccess) {
        return false;
      }
      std::memset(p, 0, kHgInboxBytes);
      h.b_host[r] = static_cast<uint64_t*>(p);
    } else {
      if ((p = dev_zero(kHgInboxBytes)) == nullptr) return false;
      h.b_vram[r] = static_cast<uint64_t*>(p);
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

bool hg_build_args(HierGatherState& h, bool host_l2) {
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
    const int diag = rank_at[h.pos[r] ^ 3];
    HierGatherArgs a{};
    a.a_mine = h.a[r];
    a.a_peer = h.a[partner];
    a.ctr = h.ctr[r];
    a.rank = r;
    a.rank_q = partner;
    a.rank_x = cross;
    a.rank_y = diag;
    void* dp = nullptr;
    if (host_l2) {
      if (!map_host(h.b_host[r], &dp)) return false;
      a.b_mine = static_cast<uint64_t*>(dp);
      if (!map_host(h.b_host[cross], &dp)) return false;
      a.b_cross = static_cast<uint64_t*>(dp);
    } else {
      a.b_mine = h.b_vram[r];
      a.b_cross = h.b_vram[cross];
    }
    if (!map_host(h.abort_host, &dp)) return false;
    a.abort_flag = static_cast<uint32_t*>(dp);
    for (int c = 0; c < kHgClasses; ++c) {
      const size_t off = static_cast<size_t>(c) * kHgClassWords;
      HierGatherArgs& ac = h.args[r][c];
      ac = a;
      ac.a_mine += off;
      ac.a_peer += off;
      ac.b_mine += off;
      ac.b_cross += off;
      ac.ctr += static_cast<size_t>(c) * kHgMaxBlocks;
    }
  }
  return true;
}

bool hg_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) {
  return a < b + bn && b < a + an;
}

// Parity, alignment, overlap and in-place rules on a full slice of S bytes.
bool hg_layout_ok(size_t slice_bytes, const void* send_buf, const void* recv_buf, int32_t rank,
                  bool all_to_all) noexcept {
  if ((slice_bytes & 1u) != 0u) return false;
  if (send_buf == nullptr || recv_buf == nullptr || rank < 0 || rank > 3) return false;
  const auto s = reinterpret_cast<uintptr_t>(send_buf);
  const auto r = reinterpret_cast<uintptr_t>(recv_buf);
  if (((s | r) & 1u) != 0u) return false;
  const size_t recv_bytes = 4u * slice_bytes;
  if (all_to_all) return !hg_overlap(s, recv_bytes, r, recv_bytes);
  if (s == r + static_cast<uintptr_t>(rank) * slice_bytes) return true;  // exactly in place
  return !hg_overlap(s, slice_bytes, r, recv_bytes);
}

OnecatStatus hg_aborted() {
  onecat::detail::set_last_error(
      "hierarchical TP4 gather aborted earlier (bounded spin timed out on a rank); "
      "outputs since then are 0xFF, recreate the comm group");
  return ONECAT_ERR_ABORTED;
}

// One in-cap kernel call: `len` bytes of every rank slice, rank slices `stride`
// bytes apart (stride == len for an unchunked call).
OnecatStatus hg_launch_one(OnecatComm comm, const HierGatherState& h, const void* send_buf,
                           void* recv_buf, size_t len, size_t stride, OnecatStream stream,
                           bool a2a) {
  HierGatherArgs a = h.args[comm->rank][a2a ? 1 : 0];
  a.in = send_buf;
  a.out = recv_buf;
  a.slice_bytes = static_cast<int32_t>(len);
  a.stride_bytes = static_cast<int32_t>(stride);
  const int nunits = static_cast<int>((len / 2u + 2u) / 3u);
  const int blocks = (nunits + kHgThreads - 1) / kHgThreads;
  cudaStream_t cs = detail::unwrap_stream(stream);
  if (a2a) {
    p2p_hier_gather_kernel<true><<<blocks, kHgThreads, 0, cs>>>(a);
  } else {
    p2p_hier_gather_kernel<false><<<blocks, kHgThreads, 0, cs>>>(a);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus hg_launch(OnecatComm comm, const void* send_buf, void* recv_buf, size_t slice_bytes,
                       OnecatStream stream, bool a2a) {
  if (!comm || !comm->p2p_group) return ONECAT_ERR_UNSUPPORTED;
  P2PGroup& g = *comm->p2p_group;
  const HierGatherState& h = g.hgather;
  if (h.mode == HierGatherMode::OFF || g.world_size != 4 || comm->rank < 0 || comm->rank > 3) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool single = hier_gather_call_fits(slice_bytes, send_buf, recv_buf, comm->rank, a2a);
  if (!single && !(h.multirow && hier_gather_multirow_fits(slice_bytes, send_buf, recv_buf,
                                                            comm->rank, a2a))) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (*reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) return hg_aborted();
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  if (single) {
    return hg_launch_one(comm, h, send_buf, recv_buf, slice_bytes, slice_bytes, stream, a2a);
  }
  // Multi-row: chunk i = bytes [off, off + len) of every rank slice, back to back on
  // the same stream. From here on only OK or an error is returned (never UNSUPPORTED).
  size_t chunk = 0;
  const int32_t n = hier_chunk_plan(slice_bytes, kHgMaxSliceBytes, kHgMultiRowMaxSliceBytes,
                                    kHgMultiRowMaxChunks, &chunk);
  const auto* in = static_cast<const uint8_t*>(send_buf);
  auto* out = static_cast<uint8_t*>(recv_buf);
  for (int32_t i = 0; i < n; ++i) {
    const size_t off = static_cast<size_t>(i) * chunk;
    const size_t len = hier_chunk_len(slice_bytes, chunk, n, i);
    if (i > 0 && *reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) {
      return hg_aborted();
    }
    const OnecatStatus st =
        hg_launch_one(comm, h, in + off, out + off, len, slice_bytes, stream, a2a);
    if (st != ONECAT_OK) return st == ONECAT_ERR_UNSUPPORTED ? ONECAT_ERR_INTERNAL : st;
  }
  return ONECAT_OK;
}

}  // namespace

void HierGatherState::release() noexcept {
  for (int r = 0; r < 4; ++r) {
    if (a[r] || b_vram[r] || ctr[r]) {
      detail::ScopedDevice sd(dev[r]);
      if (a[r]) (void)cudaFree(a[r]);
      if (b_vram[r]) (void)cudaFree(b_vram[r]);
      if (ctr[r]) (void)cudaFree(ctr[r]);
    }
    if (b_host[r]) (void)cudaFreeHost(b_host[r]);
    a[r] = b_vram[r] = b_host[r] = nullptr;
    ctr[r] = nullptr;
  }
  if (abort_host) (void)cudaFreeHost(abort_host);
  abort_host = nullptr;
  mode = HierGatherMode::OFF;
  multirow = false;
}

void hier_gather_setup(P2PGroup& g) {
  HierGatherState& h = g.hgather;
  const std::string want = hg_env("ONECAT_HIER_GATHER");
  if (want.empty() || want == "0" || want == "off") return;
  auto say = [&](const char* why) {
    std::fprintf(stderr, "[1cat-comm] hierarchical TP4 gather off (%s); flat path kept\n", why);
  };
  if (want != "auto" && want != "1" && want != "host" && want != "p2p") {
    say("unknown ONECAT_HIER_GATHER value");
    return;
  }
  if (g.world_size != 4 || g.all_p2p || !g.host_mapped) {
    say("needs TP=4 on a host-mapped (non-NVLink) group");
    return;
  }
  // M1 safety gate (shared with the all-reduce): a listed CUDA device must not
  // carry P2P traffic.
  const std::string deny = hg_env("ONECAT_HIER_TP4_DENY");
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
  if (!hg_find_pairs(h.dev, h.pos)) {
    say("no two-switch pairing found in the PCI tree");
    return;
  }
  int32_t rank_at[4] = {};
  for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
  for (int p = 0; p < 4; ++p) {
    if (!hg_can_access(h.dev[rank_at[p]], h.dev[rank_at[p ^ 1]])) {
      say("in-pair P2P not available");
      return;
    }
  }
  bool cross_ok = true;
  for (int p = 0; p < 4; ++p) {
    cross_ok = cross_ok && hg_can_access(h.dev[rank_at[p]], h.dev[rank_at[p ^ 2]]);
  }
  if (want == "p2p" && !cross_ok) {
    say("cross-switch P2P not available");
    return;
  }
  const bool host_l2 = (want == "host") || !cross_ok;
  for (int p = 0; p < 4; ++p) {
    bool en = hg_enable_peer(h.dev[rank_at[p]], h.dev[rank_at[p ^ 1]]);
    if (en && !host_l2) en = hg_enable_peer(h.dev[rank_at[p]], h.dev[rank_at[p ^ 2]]);
    if (!en) {
      say("cudaDeviceEnablePeerAccess failed");
      return;
    }
  }
  if (!hg_alloc(h, host_l2) || !hg_build_args(h, host_l2)) {
    (void)cudaGetLastError();
    h.release();
    say("inbox allocation failed");
    return;
  }
  // Live silicon probe of every link the protocol pushes over (in-pair, cross).
  bool ok = true;
  for (int p = 0; p < 4 && ok; ++p) {
    const int w = rank_at[p], q = rank_at[p ^ 1], x = rank_at[p ^ 2];
    const uint64_t magic = 0x1CA7000000000000ull | (uint64_t(0x6Au) << 24) |
                           (uint64_t(w) << 8) | uint64_t(q);
    ok = hg_probe_link(h.dev[w], h.dev[q], h.a[q], static_cast<size_t>(p), false, magic);
    if (ok && host_l2) {
      ok = hg_probe_link(h.dev[w], h.dev[x], h.b_host[x], static_cast<size_t>(p), true,
                         magic ^ 0xFF00ull);
    } else if (ok) {
      ok = hg_probe_link(h.dev[w], h.dev[x], h.b_vram[x], static_cast<size_t>(p), false,
                         magic ^ 0xFF00ull);
    }
  }
  if (!ok) {
    h.release();
    say("P2P silicon probe failed");
    return;
  }
  h.mode = host_l2 ? HierGatherMode::HOST_L2 : HierGatherMode::P2P_L2;
  std::fprintf(stderr,
               "[1cat-comm] TP=4 hierarchical pair-first gather on: pairs (GPU%d,GPU%d) + "
               "(GPU%d,GPU%d), cross hop via %s, all_gather + all_to_all, <= %zu bytes/slice "
               "(larger calls flat)\n",
               h.dev[rank_at[0]], h.dev[rank_at[1]], h.dev[rank_at[2]], h.dev[rank_at[3]],
               host_l2 ? "pinned host RAM" : "direct cross-switch P2P", kHgMaxSliceBytes);
  const int32_t mrv = hier_multirow_parse(std::getenv("ONECAT_HIER_MULTIROW"));
  h.multirow = mrv == 1;
  if (mrv == 1) {
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical pair-first gather multi-row chunking on: slices of "
                 "%zu..%zu bytes run as <= %d back-to-back calls of <= %zu bytes/slice (larger "
                 "calls flat)\n",
                 kHgMaxSliceBytes + 1u, kHgMultiRowMaxSliceBytes, kHgMultiRowMaxChunks,
                 kHgMaxSliceBytes);
  } else if (mrv < 0) {
    std::fprintf(stderr,
                 "[1cat-comm] hierarchical pair-first gather multi-row chunking off (unknown "
                 "ONECAT_HIER_MULTIROW value); slices above %zu bytes flat\n",
                 kHgMaxSliceBytes);
  }
}

bool hier_gather_call_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                           int32_t rank, bool all_to_all) noexcept {
  if (slice_bytes < 2u || slice_bytes > kHgMaxSliceBytes) return false;
  return hg_layout_ok(slice_bytes, send_buf, recv_buf, rank, all_to_all);
}

bool hier_gather_multirow_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                               int32_t rank, bool all_to_all) noexcept {
  if (hier_chunk_plan(slice_bytes, kHgMaxSliceBytes, kHgMultiRowMaxSliceBytes,
                      kHgMultiRowMaxChunks, nullptr) == 0) {
    return false;
  }
  return hg_layout_ok(slice_bytes, send_buf, recv_buf, rank, all_to_all);
}

OnecatStatus hier_tp4_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream) {
  return hg_launch(comm, send_buf, recv_buf, slice_bytes, stream, false);
}

OnecatStatus hier_tp4_all_to_all(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream) {
  return hg_launch(comm, send_buf, recv_buf, slice_bytes, stream, true);
}

OnecatStatus hier_pf_exchange(OnecatComm comm, const void* send_buf, void* recv_buf,
                              size_t slice_bytes, size_t stride_bytes, bool cross,
                              OnecatStream stream) {
  if (!comm || !comm->p2p_group) return ONECAT_ERR_UNSUPPORTED;
  P2PGroup& g = *comm->p2p_group;
  const HierGatherState& h = g.hgather;
  if (h.mode == HierGatherMode::OFF || g.world_size != 4 || comm->rank < 0 || comm->rank > 3) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (!send_buf || !recv_buf || slice_bytes < 2u || (slice_bytes & 1u) != 0u ||
      stride_bytes < slice_bytes || (stride_bytes & 1u) != 0u ||
      stride_bytes > static_cast<size_t>(INT32_MAX) ||
      ((reinterpret_cast<uintptr_t>(send_buf) | reinterpret_cast<uintptr_t>(recv_buf)) & 1u) != 0u) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  size_t chunk = slice_bytes;
  int32_t n = 1;
  if (slice_bytes > kHgMaxSliceBytes) {
    if (!h.multirow) return ONECAT_ERR_UNSUPPORTED;  // chunked calls ride the multi-row switch
    n = hier_chunk_plan(slice_bytes, kHgMaxSliceBytes, kHgMultiRowMaxSliceBytes,
                        kHgMultiRowMaxChunks, &chunk);
    if (n == 0) return ONECAT_ERR_UNSUPPORTED;
  }
  // Inputs: in-pair reads slots 0..3 of send_buf, cross reads slot 0; outputs:
  // in-pair writes slots 0..1 of recv_buf, cross slot 0. They must not overlap.
  const size_t in_span = cross ? slice_bytes : 3u * stride_bytes + slice_bytes;
  const size_t out_span = cross ? slice_bytes : stride_bytes + slice_bytes;
  if (hg_overlap(reinterpret_cast<uintptr_t>(send_buf), in_span,
                 reinterpret_cast<uintptr_t>(recv_buf), out_span)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  if (*reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) return hg_aborted();
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const auto* in = static_cast<const uint8_t*>(send_buf);
  auto* out = static_cast<uint8_t*>(recv_buf);
  cudaStream_t cs = detail::unwrap_stream(stream);
  for (int32_t i = 0; i < n; ++i) {
    const size_t off = static_cast<size_t>(i) * chunk;
    const size_t len = n == 1 ? slice_bytes : hier_chunk_len(slice_bytes, chunk, n, i);
    if (i > 0 && *reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) {
      return hg_aborted();
    }
    HierGatherArgs a = h.args[comm->rank][cross ? kHgClassPfCross : kHgClassPfPair];
    a.in = in + off;
    a.out = out + off;
    a.slice_bytes = static_cast<int32_t>(len);
    a.stride_bytes = static_cast<int32_t>(stride_bytes);
    const int nunits = static_cast<int>((len / 2u + 2u) / 3u);
    const int blocks = (nunits + kHgThreads - 1) / kHgThreads;
    if (cross) {
      p2p_hier_pf_kernel<true><<<blocks, kHgThreads, 0, cs>>>(a);
    } else {
      p2p_hier_pf_kernel<false><<<blocks, kHgThreads, 0, cs>>>(a);
    }
    ONECAT_CUDA_CHECK(cudaGetLastError());
  }
  return ONECAT_OK;
}

OnecatStatus hier_pf_peers(OnecatComm comm, int32_t* q, int32_t* x, int32_t* y) {
  if (!comm || !comm->p2p_group || !q || !x || !y) return ONECAT_ERR_UNSUPPORTED;
  const HierGatherState& h = comm->p2p_group->hgather;
  if (h.mode == HierGatherMode::OFF || comm->p2p_group->world_size != 4 || comm->rank < 0 ||
      comm->rank > 3) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const HierGatherArgs& a = h.args[comm->rank][kHgClassPfPair];
  *q = a.rank_q;
  *x = a.rank_x;
  *y = a.rank_y;
  return ONECAT_OK;
}

void preload_comm_hier_gather_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, p2p_hier_gather_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, p2p_hier_gather_kernel<true>);
  (void)cudaFuncGetAttributes(&attr, p2p_hier_pf_kernel<false>);
  (void)cudaFuncGetAttributes(&attr, p2p_hier_pf_kernel<true>);
}

// Harness/test hook: calls counted by block 0 of class `cls` on `comm`'s rank
// (device read; not for the hot path). -1 when the path is off.
long long hier_gather_block0_calls(OnecatComm comm, int cls) {
  if (!comm || !comm->p2p_group || cls < 0 || cls >= kHgClasses) return -1;
  const HierGatherState& h = comm->p2p_group->hgather;
  if (h.mode == HierGatherMode::OFF) return -1;
  detail::ScopedDevice sd(comm->device_id);
  uint32_t v = 0;
  if (sd.err != cudaSuccess ||
      cudaMemcpy(&v, h.ctr[comm->rank] + static_cast<size_t>(cls) * kHgMaxBlocks, sizeof(v),
                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return static_cast<long long>(v);
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_hier_gather_status(OnecatComm comm, int32_t* out_mode,
                                                       int32_t* out_position,
                                                       uint32_t* out_aborted) {
  if (!comm || !out_mode || !out_position || !out_aborted) {
    onecat::detail::set_last_error("onecat_comm_hier_gather_status: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_mode = 0;
  *out_position = -1;
  *out_aborted = 0;
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group) {
    return ONECAT_OK;
  }
  const onecat::comm::HierGatherState& h = comm->p2p_group->hgather;
  if (h.mode == onecat::comm::HierGatherMode::OFF) return ONECAT_OK;
  *out_mode = static_cast<int32_t>(h.mode);
  *out_position = h.pos[comm->rank];
  *out_aborted = *reinterpret_cast<volatile const uint32_t*>(h.abort_host);
  return ONECAT_OK;
}

extern "C" OnecatStatus onecat_comm_hier_pf_exchange(OnecatComm comm, const void* send_buf,
                                                     void* recv_buf, size_t slice_bytes,
                                                     size_t stride_bytes, int32_t cross,
                                                     OnecatStream stream) {
  if (!comm || comm->backend != onecat::comm::CommBackend::LOCAL_P2P) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  return onecat::comm::hier_pf_exchange(comm, send_buf, recv_buf, slice_bytes, stride_bytes,
                                        cross != 0, stream);
}

extern "C" OnecatStatus onecat_comm_hier_pf_peers(OnecatComm comm, int32_t* out_q,
                                                  int32_t* out_x, int32_t* out_y) {
  if (!out_q || !out_x || !out_y) {
    onecat::detail::set_last_error("onecat_comm_hier_pf_peers: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_q = *out_x = *out_y = -1;
  if (!comm || comm->backend != onecat::comm::CommBackend::LOCAL_P2P) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  return onecat::comm::hier_pf_peers(comm, out_q, out_x, out_y);
}
