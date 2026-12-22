// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 pipelined pair-first TP4 bulk collectives for prefill
// (PCIe two-switch boxes, SM70). Protocol and exactness: nvlink_prefill_bulk.cuh.
// SILICON HYGIENE: zero local-memory spill (lmem == 0), 100% AOT sm_70.
//
// Positions: GPUs at {0,1} share switch A, {2,3} switch B (from the PCI tree, same
// rule as the M4 paths). Rank r: partner q (same switch), cross partner x (other
// switch, same index), diagonal y. Links used: r -> q (in-pair inbox; partner VRAM
// in PAIR mode = push-only P2P, pinned host RAM in HOST mode) and r -> x (cross
// inbox, always pinned host RAM: written by r, read by x). Never r -> y, never a
// peer read, never cudaMemcpyPeer. One message = one piece <= 128 KiB per link.
//
// Safety: every spin is bounded (~2 s of clock64); a timeout raises the shared
// sticky abort word in pinned host RAM. A block whose wait failed, or that finds the
// word set at start, writes 0xFF over every output byte it owns in the call. From
// then on the entry points return ONECAT_ERR_ABORTED and the engine fails the step
// (onecat-ops prefill_comm_check). Calls outside [kPcMinSliceBytes, kPcMaxCallBytes]
// (all_reduce: count <= 131,072 or > 64 MiB) return UNSUPPORTED before any GPU work
// and take the unchanged flat path. The decision depends on sizes only, so all four
// ranks always take the same path for the same call.
#include "comm/nvlink_comm_common.cuh"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace onecat::comm {

static_assert(kPcFlatOneShotMaxElems == kOneShotMaxElems,
              "prefill bulk all_reduce must start exactly where the flat RS+AG starts");
static_assert(kPcFlatStageSlotBytes == kStageSlotBytes,
              "FP16 VEC16 body/tail split mirrors the flat RS+AG chunking");
static_assert(kPcRoundBytes % kPcPieceMax == 0 && kPcMaxSlots <= 64, "slot geometry");

namespace {

constexpr long long kPcSpinCycles = 3000000000LL;  // ~2 s at 1.4-1.5 GHz

__device__ __forceinline__ uint32_t pc_ld_vol_u32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void pc_st_vol_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void pc_st_cg_u32(uint32_t* p, uint32_t v) {
  asm volatile("st.global.cg.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void pc_st_cg_u8(uint8_t* p, uint8_t v) {
  const uint16_t w = v;
  asm volatile("st.global.cg.u8 [%0], %1;" ::"l"(p), "h"(w) : "memory");
}

// Leader-only bounded spin on a flag (eq) or ack (ge, signed distance).
__device__ bool pc_spin(const uint32_t* f, uint32_t tag, bool ge, uint32_t* abort_flag) {
  uint32_t k = 0;
  const long long t0 = clock64();
  for (;;) {
    const uint32_t v = ld_acquire_sys_u32(f);
    if (ge ? (static_cast<int32_t>(v - tag) >= 0) : (v == tag)) return true;
    ++k;
    if (k > 32u) __nanosleep(100);
    if ((k & 255u) == 0u) {
      if (pc_ld_vol_u32(abort_flag) != 0u) return false;
      if (clock64() - t0 > kPcSpinCycles) {
        pc_st_vol_u32(abort_flag, 1u);
        __threadfence_system();
        return false;
      }
    }
  }
}

struct PcDevCtx {
  uint32_t* abort_flag;
  int* sh;

  __device__ int tid() const { return static_cast<int>(threadIdx.x); }
  __device__ int nthr() const { return static_cast<int>(blockDim.x); }
  __device__ void sync() const { __syncthreads(); }

  __device__ bool wait(const uint32_t* f, uint32_t tag, bool ge) const {
    __syncthreads();  // every thread has read the previous broadcast
    if (threadIdx.x == 0) sh[0] = pc_spin(f, tag, ge, abort_flag) ? 1 : 0;
    __syncthreads();
    return sh[0] != 0;
  }
  __device__ bool wait_eq(const uint32_t* f, uint32_t tag) const { return wait(f, tag, false); }
  __device__ bool wait_ge(const uint32_t* f, uint32_t tag) const { return wait(f, tag, true); }
  __device__ bool aborted() const {
    __syncthreads();
    if (threadIdx.x == 0) sh[0] = pc_ld_vol_u32(abort_flag) != 0u ? 1 : 0;
    __syncthreads();
    return sh[0] != 0;
  }
  // Data (and reads that must finish first) before the flag / ack: every thread
  // fences, then one release store from the leader.
  __device__ void publish(uint32_t* f, uint32_t v) const {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) st_release_sys_u32(f, v);
  }

  __device__ void copy(uint8_t* dr, uint8_t* dl, const uint8_t* s, size_t n, bool s_inbox) const {
    const uintptr_t al = reinterpret_cast<uintptr_t>(s) | reinterpret_cast<uintptr_t>(dr) |
                         reinterpret_cast<uintptr_t>(dl);
    const size_t t0 = threadIdx.x, st = blockDim.x;
    if ((al & 15u) == 0u && (n & 15u) == 0u) {
      const auto* sv = reinterpret_cast<const uint4*>(s);
      auto* rv = reinterpret_cast<uint4*>(dr);
      auto* lv = reinterpret_cast<uint4*>(dl);
      for (size_t i = t0; i < (n >> 4); i += st) {
        const uint4 v = s_inbox ? ld_global_cv_v4_u32(sv + i) : sv[i];
        if (rv) st_cg_v4_u32(rv + i, v);
        if (lv) lv[i] = v;
      }
    } else if ((al & 3u) == 0u && (n & 3u) == 0u) {
      const auto* sv = reinterpret_cast<const uint32_t*>(s);
      auto* rv = reinterpret_cast<uint32_t*>(dr);
      auto* lv = reinterpret_cast<uint32_t*>(dl);
      for (size_t i = t0; i < (n >> 2); i += st) {
        const uint32_t v = s_inbox ? ld_global_cv_u32(sv + i) : sv[i];
        if (rv) pc_st_cg_u32(rv + i, v);
        if (lv) lv[i] = v;
      }
    } else {
      for (size_t i = t0; i < n; i += st) {
        const uint8_t v = s_inbox ? ld_global_cv_u8(s + i) : s[i];
        if (dr) pc_st_cg_u8(dr + i, v);
        if (dl) dl[i] = v;
      }
    }
  }
  __device__ void fill_ff(uint8_t* d, size_t n) const {
    for (size_t i = threadIdx.x; i < n; i += blockDim.x) d[i] = 0xFFu;
  }

  __device__ float ldf32(const uint8_t* p, size_t i, bool inbox) const {
    const auto* w = reinterpret_cast<const uint32_t*>(p) + i;
    return __uint_as_float(inbox ? ld_global_cv_u32(w) : *w);
  }
  __device__ float ldf16(const uint8_t* p, size_t i, bool inbox) const {
    const auto* w = reinterpret_cast<const uint16_t*>(p) + i;
    return __half2float(u16_to_half(inbox ? ld_global_cv_u16(w) : *w));
  }
  __device__ void stf32(uint8_t* p, size_t i, float v) const {
    reinterpret_cast<float*>(p)[i] = v;
  }
  __device__ void stf16_rn(uint8_t* p, size_t i, float v) const {
    reinterpret_cast<__half*>(p)[i] = __float2half_rn(v);
  }
  __device__ float add(float x, float y) const { return __fadd_rn(x, y); }
  __device__ uint32_t load_ctr(const uint32_t* c) const { return pc_ld_vol_u32(c); }
  __device__ void store_ctr(uint32_t* c, uint32_t v) const { pc_st_vol_u32(c, v); }
};

__global__ __launch_bounds__(kPcThreads, 2) void p2p_prefill_bulk_kernel(PcArgs a) {
  __shared__ int sh[1];
  PcDevCtx c{a.abort_flag, sh};
  pc_run_block(c, a, static_cast<int>(blockIdx.x));
}

__global__ void pc_probe_kernel(uint32_t* dst, uint32_t v) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    pc_st_vol_u32(dst, v);
    __threadfence_system();
  }
}

// ---- Host side: topology (same rules as the M4 paths, optb/m4 + optb/m4-gather) ----

std::string pc_env(const char* key) {
  const char* v = std::getenv(key);
  std::string s = v ? v : "";
  for (char& ch : s) ch = static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch - 'A' + 'a') : ch);
  return s;
}

bool pc_pci_path(int dev, std::vector<std::string>& comps) {
  char bus[32] = {};
  if (cudaDeviceGetPCIBusId(bus, sizeof(bus), dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  std::string id(bus);
  for (char& ch : id) ch = static_cast<char>((ch >= 'A' && ch <= 'Z') ? (ch - 'A' + 'a') : ch);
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

int pc_common_depth(const std::vector<std::string>& x, const std::vector<std::string>& y) {
  size_t n = 0;
  while (n < x.size() && n < y.size() && x[n] == y[n]) ++n;
  return static_cast<int>(n);
}

// Pairing {a,b},{c,d} whose in-pair PCI ancestors are strictly deeper than every
// cross-pair ancestor (two GPUs behind each of two switches) -> positions.
bool pc_find_pairs(const int32_t* dev_ids, int32_t pos[4]) {
  std::vector<std::string> path[4];
  for (int r = 0; r < 4; ++r) {
    if (!pc_pci_path(dev_ids[r], path[r])) return false;
  }
  static const int kMatch[3][4] = {{0, 1, 2, 3}, {0, 2, 1, 3}, {0, 3, 1, 2}};
  int best = -1, best_score = 0;
  for (int m = 0; m < 3; ++m) {
    const int w = kMatch[m][0], x = kMatch[m][1], y = kMatch[m][2], z = kMatch[m][3];
    const int in_min = std::min(pc_common_depth(path[w], path[x]), pc_common_depth(path[y], path[z]));
    const int cross_max =
        std::max(std::max(pc_common_depth(path[w], path[y]), pc_common_depth(path[w], path[z])),
                 std::max(pc_common_depth(path[x], path[y]), pc_common_depth(path[x], path[z])));
    if (in_min - cross_max > best_score) {
      best_score = in_min - cross_max;
      best = m;
    }
  }
  if (best < 0) return false;
  for (int k = 0; k < 4; ++k) pos[kMatch[best][k]] = k;
  return true;
}

bool pc_enable_peer(int dev, int peer) {
  int can = 0;
  if (cudaDeviceCanAccessPeer(&can, dev, peer) != cudaSuccess || !can) {
    (void)cudaGetLastError();
    return false;
  }
  detail::ScopedDevice sd(dev);
  if (sd.err != cudaSuccess) return false;
  const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0);
  if (e != cudaSuccess) (void)cudaGetLastError();
  return e == cudaSuccess || e == cudaErrorPeerAccessAlreadyEnabled;
}

void* pc_host_alloc(size_t bytes) {
  void* p = nullptr;
  if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  std::memset(p, 0, bytes);
  return p;
}

void* pc_dev_alloc(int dev, size_t bytes) {
  detail::ScopedDevice sd(dev);
  if (sd.err != cudaSuccess) return nullptr;
  void* p = nullptr;
  if (cudaMalloc(&p, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  if (cudaMemset(p, 0, bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
    (void)cudaGetLastError();
    (void)cudaFree(p);
    return nullptr;
  }
  return p;
}

template <class T>
bool pc_map(int dev, void* host, T** out) {
  detail::ScopedDevice sd(dev);
  void* d = nullptr;
  if (sd.err != cudaSuccess || cudaHostGetDevicePointer(&d, host, 0) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  *out = static_cast<T*>(d);
  return true;
}

bool pc_alloc(PrefillCommState& h) {
  const bool pair = h.mode == PcMode::PAIR;
  for (int r = 0; r < 4; ++r) {
    h.a_buf[r] = pair ? pc_dev_alloc(h.dev[r], kPcInboxBytes) : pc_host_alloc(kPcInboxBytes);
    h.b_host[r] = pc_host_alloc(kPcInboxBytes);
    h.ack_host[r] = static_cast<uint32_t*>(pc_host_alloc(kPcAckWords * sizeof(uint32_t)));
    h.last[r] = static_cast<uint32_t*>(pc_dev_alloc(h.dev[r], kPcAckWords * sizeof(uint32_t)));
    h.ctr[r] = static_cast<uint32_t*>(pc_dev_alloc(h.dev[r], kPcMaxSlots * sizeof(uint32_t)));
    h.scratch[r] = static_cast<uint8_t*>(pc_dev_alloc(h.dev[r], kPcRoundBytes));
    if (!h.a_buf[r] || !h.b_host[r] || !h.ack_host[r] || !h.last[r] || !h.ctr[r] || !h.scratch[r]) {
      return false;
    }
  }
  h.abort_host = static_cast<uint32_t*>(pc_host_alloc(256));
  return h.abort_host != nullptr;
}

bool pc_build_args(PrefillCommState& h) {
  const bool pair = h.mode == PcMode::PAIR;
  int32_t rank_at[4] = {};
  for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
  for (int r = 0; r < 4; ++r) {
    const int q = rank_at[h.pos[r] ^ 1], x = rank_at[h.pos[r] ^ 2], y = rank_at[h.pos[r] ^ 3];
    const int d = h.dev[r];
    PcArgs a{};
    uint8_t *a_mine = nullptr, *a_q = nullptr, *b_mine = nullptr, *b_x = nullptr;
    if (pair) {
      a_mine = static_cast<uint8_t*>(h.a_buf[r]);
      a_q = static_cast<uint8_t*>(h.a_buf[q]);  // partner VRAM through peer access
    } else if (!pc_map(d, h.a_buf[r], &a_mine) || !pc_map(d, h.a_buf[q], &a_q)) {
      return false;
    }
    uint32_t *ack_m = nullptr, *ack_q = nullptr, *ack_x = nullptr;
    if (!pc_map(d, h.b_host[r], &b_mine) || !pc_map(d, h.b_host[x], &b_x) ||
        !pc_map(d, h.ack_host[r], &ack_m) || !pc_map(d, h.ack_host[q], &ack_q) ||
        !pc_map(d, h.ack_host[x], &ack_x) || !pc_map(d, h.abort_host, &a.abort_flag)) {
      return false;
    }
    a.a_data = a_mine;
    a.a_flags = reinterpret_cast<const uint32_t*>(a_mine + kPcInboxDataBytes);
    a.b_data = b_mine;
    a.b_flags = reinterpret_cast<const uint32_t*>(b_mine + kPcInboxDataBytes);
    a.q_a_data = a_q;
    a.q_a_flags = reinterpret_cast<uint32_t*>(a_q + kPcInboxDataBytes);
    a.x_b_data = b_x;
    a.x_b_flags = reinterpret_cast<uint32_t*>(b_x + kPcInboxDataBytes);
    a.ack_mine = ack_m;
    a.ack_q = ack_q;
    a.ack_x = ack_x;
    a.last = h.last[r];
    a.ctr = h.ctr[r];
    a.scratch = h.scratch[r];
    a.rank = r;
    a.rank_q = q;
    a.rank_x = x;
    a.rank_y = y;
    a.piece = static_cast<int32_t>(h.piece);
    a.slots = h.slots;
    h.args[r] = a;
  }
  // all_reduce roles need pairs {rank0, rank1}, {rank2, rank3} with 0<->2, 1<->3 across.
  h.ar_ok = true;
  for (int r = 0; r < 4; ++r) {
    h.ar_ok = h.ar_ok && h.args[r].rank_q == (r ^ 1) && h.args[r].rank_x == (r ^ 2);
  }
  return true;
}

// Live push of one word over every link the mode uses, read back on the host.
bool pc_probe(PrefillCommState& h) {
  const bool pair = h.mode == PcMode::PAIR;
  for (int r = 0; r < 4; ++r) {
    const PcArgs& a = h.args[r];
    const uint32_t magic_q = 0x1CA70000u | (uint32_t(r) << 4) | uint32_t(a.rank_q);
    const uint32_t magic_x = 0x2CA70000u | (uint32_t(r) << 4) | uint32_t(a.rank_x);
    {
      detail::ScopedDevice sd(h.dev[r]);
      if (sd.err != cudaSuccess) return false;
      pc_probe_kernel<<<1, 32>>>(reinterpret_cast<uint32_t*>(a.q_a_data), magic_q);
      pc_probe_kernel<<<1, 32>>>(reinterpret_cast<uint32_t*>(a.x_b_data), magic_x);
      if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    uint32_t got_q = 0;
    auto* bq = static_cast<uint8_t*>(h.a_buf[a.rank_q]);
    if (pair) {
      detail::ScopedDevice sd(h.dev[a.rank_q]);
      if (sd.err != cudaSuccess || cudaMemcpy(&got_q, bq, 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
          cudaMemset(bq, 0, 4) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    } else {
      got_q = *reinterpret_cast<volatile uint32_t*>(bq);
      *reinterpret_cast<volatile uint32_t*>(bq) = 0u;
    }
    auto* bx = static_cast<uint8_t*>(h.b_host[a.rank_x]);
    const uint32_t got_x = *reinterpret_cast<volatile uint32_t*>(bx);
    *reinterpret_cast<volatile uint32_t*>(bx) = 0u;
    if (got_q != magic_q || got_x != magic_x) return false;
  }
  return true;
}

bool pc_overlap(uintptr_t a, size_t an, uintptr_t b, size_t bn) { return a < b + bn && b < a + an; }

OnecatStatus pc_launch(OnecatComm comm, const void* send, void* recv, uint64_t n, int op,
                       bool vec16, OnecatStream stream) {
  const PrefillCommState& h = comm->p2p_group->pcomm;
  if (*reinterpret_cast<volatile const uint32_t*>(h.abort_host) != 0u) {
    detail::set_last_error(
        "prefill bulk comm aborted earlier (a bounded spin timed out on a rank); outputs since "
        "then are 0xFF, recreate the comm group");
    return ONECAT_ERR_ABORTED;
  }
  detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  PcArgs a = h.args[comm->rank];
  a.in = send;
  a.out = recv;
  a.n = n;
  a.op = op;
  a.vec16 = vec16 ? 1 : 0;
  p2p_prefill_bulk_kernel<<<a.slots, kPcThreads, 0, detail::unwrap_stream(stream)>>>(a);
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

size_t pc_max_bytes(OnecatComm comm) { return comm->p2p_group->pcomm.max_bytes; }

bool pc_active(OnecatComm comm, uint32_t op_bit) {
  if (!comm || !comm->p2p_group || comm->rank < 0 || comm->rank > 3) return false;
  const PrefillCommState& h = comm->p2p_group->pcomm;
  return h.mode != PcMode::OFF && (h.ops & op_bit) != 0u && !h.bypass[comm->rank];
}

}  // namespace

void PrefillCommState::release() noexcept {
  for (int r = 0; r < 4; ++r) {
    detail::ScopedDevice sd(dev[r]);
    if (a_buf[r]) (void)(mode == PcMode::PAIR ? cudaFree(a_buf[r]) : cudaFreeHost(a_buf[r]));
    if (b_host[r]) (void)cudaFreeHost(b_host[r]);
    if (ack_host[r]) (void)cudaFreeHost(ack_host[r]);
    if (last[r]) (void)cudaFree(last[r]);
    if (ctr[r]) (void)cudaFree(ctr[r]);
    if (scratch[r]) (void)cudaFree(scratch[r]);
    a_buf[r] = b_host[r] = nullptr;
    ack_host[r] = last[r] = ctr[r] = nullptr;
    scratch[r] = nullptr;
  }
  if (abort_host) (void)cudaFreeHost(abort_host);
  abort_host = nullptr;
  mode = PcMode::OFF;
}

bool pc_parse_ops(const std::string& s, uint32_t* ops) noexcept {
  if (s.empty()) {
    *ops = kPcOpAll;
    return true;
  }
  uint32_t m = 0;
  for (size_t i = 0; i <= s.size();) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    const std::string t = s.substr(i, j - i);
    i = j + 1;
    if (t == "ag") {
      m |= kPcOpAg;
    } else if (t == "a2a") {
      m |= kPcOpA2a;
    } else if (t == "ar") {
      m |= kPcOpAr;
    } else if (t == "ar16") {
      m |= kPcOpAr16;
    } else if (t == "ar32") {
      m |= kPcOpAr32;
    } else if (!t.empty()) {
      return false;
    }
  }
  *ops = m;
  return m != 0u;
}

bool pc_parse_piece(const std::string& s, size_t* piece) noexcept {
  if (s.empty()) {
    *piece = kPcPieceDefault;
    return true;
  }
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0') return false;
  if (v != 16384u && v != 32768u && v != 65536u && v != 131072u) return false;
  *piece = static_cast<size_t>(v);
  return true;
}

bool pc_parse_slots(const std::string& s, size_t piece, int32_t* slots) noexcept {
  if (piece < kPcPieceMin || piece > kPcPieceMax) return false;
  const size_t full = kPcRoundBytes / piece;
  if (s.empty()) {
    *slots = static_cast<int32_t>(full);
    return true;
  }
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0') return false;
  if (v < 2u || v > static_cast<unsigned long long>(full) || (v & (v - 1u)) != 0u) return false;
  *slots = static_cast<int32_t>(v);
  return true;
}

bool pc_parse_max_bytes(const std::string& s, size_t* max_bytes) noexcept {
  if (s.empty()) {
    *max_bytes = kPcMaxCallBytes;
    return true;
  }
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
  if (end == s.c_str() || *end != '\0') return false;
  if (v < kPcMinSliceBytes || v > kPcMaxCallBytes) return false;
  *max_bytes = static_cast<size_t>(v);
  return true;
}

void prefill_comm_setup(P2PGroup& g) {
  PrefillCommState& h = g.pcomm;
  const std::string want = pc_env("ONECAT_PREFILL_COMM");
  if (want.empty() || want == "0" || want == "off") return;
  auto say = [&](const char* why) {
    std::fprintf(stderr, "[1cat-comm] prefill bulk comm off (%s); flat path kept\n", why);
  };
  if (want != "host" && want != "pair") {
    say("unknown ONECAT_PREFILL_COMM value (off | host | pair)");
    return;
  }
  uint32_t ops = 0;
  size_t piece = 0;
  if (!pc_parse_ops(pc_env("ONECAT_PREFILL_COMM_OPS"), &ops)) {
    say("bad ONECAT_PREFILL_COMM_OPS (comma list of ag, a2a, ar, ar16, ar32)");
    return;
  }
  if (!pc_parse_piece(pc_env("ONECAT_PREFILL_COMM_PIECE"), &piece)) {
    say("bad ONECAT_PREFILL_COMM_PIECE (16384 | 32768 | 65536 | 131072)");
    return;
  }
  int32_t slots = 0;
  size_t max_bytes = 0;
  if (!pc_parse_slots(pc_env("ONECAT_PREFILL_COMM_SLOTS"), piece, &slots)) {
    say("bad ONECAT_PREFILL_COMM_SLOTS (2..64, power of two, slots x piece <= 1 MiB)");
    return;
  }
  if (!pc_parse_max_bytes(pc_env("ONECAT_PREFILL_COMM_MAX_BYTES"), &max_bytes)) {
    say("bad ONECAT_PREFILL_COMM_MAX_BYTES (65536..67108864)");
    return;
  }
  if (g.world_size != 4 || g.all_p2p || !g.host_mapped) {
    say("needs TP=4 on a host-mapped (non-NVLink) group");
    return;
  }
  const std::string deny = pc_env("ONECAT_HIER_TP4_DENY");  // M1 per-device deny list
  for (size_t i = 0; i < deny.size();) {
    size_t j = deny.find(',', i);
    if (j == std::string::npos) j = deny.size();
    const std::string tok = deny.substr(i, j - i);
    i = j + 1;
    if (tok.empty()) continue;
    for (int r = 0; r < 4; ++r) {
      if (g.device_ids[r] == std::atoi(tok.c_str())) {
        say("device listed in ONECAT_HIER_TP4_DENY");
        return;
      }
    }
  }
  for (int r = 0; r < 4; ++r) h.dev[r] = g.device_ids[r];
  if (!pc_find_pairs(h.dev, h.pos)) {
    say("no two-switch pairing found in the PCI tree");
    return;
  }
  h.mode = want == "pair" ? PcMode::PAIR : PcMode::HOST;
  h.piece = piece;
  h.slots = slots;
  h.max_bytes = max_bytes;
  h.ops = ops;
  if (h.mode == PcMode::PAIR) {
    int32_t rank_at[4] = {};
    for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
    for (int p = 0; p < 4; ++p) {
      if (!pc_enable_peer(h.dev[rank_at[p]], h.dev[rank_at[p ^ 1]])) {
        h.mode = PcMode::OFF;
        say("in-pair P2P not available");
        return;
      }
    }
  }
  if (!pc_alloc(h) || !pc_build_args(h)) {
    (void)cudaGetLastError();
    h.release();
    say("inbox allocation failed");
    return;
  }
  if (!pc_probe(h)) {
    h.release();
    say("link probe failed");
    return;
  }
  if (!h.ar_ok) h.ops &= ~kPcOpAr;
  std::string ol;
  if (h.ops & kPcOpAg) ol += "ag,";
  if (h.ops & kPcOpA2a) ol += "a2a,";
  if ((h.ops & kPcOpAr) == kPcOpAr) {
    ol += "ar,";  // both dtypes: today's default line, unchanged
  } else if (h.ops & kPcOpAr16) {
    ol += "ar16,";
  } else if (h.ops & kPcOpAr32) {
    ol += "ar32,";
  }
  if (!ol.empty()) ol.pop_back();
  int32_t rank_at[4] = {};
  for (int r = 0; r < 4; ++r) rank_at[h.pos[r]] = r;
  std::fprintf(stderr,
               "[1cat-comm] TP=4 prefill bulk comm on: mode=%s (%s), pairs (GPU%d,GPU%d) + "
               "(GPU%d,GPU%d), piece=%zu B, slots=%d (unconfirmed <= %zu B per link), ops=%s, "
               "calls %zu..%zu B (all_reduce > %zu elems)\n",
               h.mode == PcMode::PAIR ? "pair" : "host",
               h.mode == PcMode::PAIR ? "in-pair push-only P2P, cross via pinned host RAM"
                                      : "all hops via pinned host RAM",
               h.dev[rank_at[0]], h.dev[rank_at[1]], h.dev[rank_at[2]], h.dev[rank_at[3]], h.piece,
               h.slots, 4u * pc_round_bytes(static_cast<int>(h.piece), h.slots), ol.c_str(),
               kPcMinSliceBytes, h.max_bytes, kPcFlatOneShotMaxElems);
}

bool prefill_comm_fits(int op, uint64_t n, size_t elem_bytes) noexcept {
  if (op == kPcAllGather || op == kPcAllToAll) {
    return n >= kPcMinSliceBytes && n <= kPcMaxCallBytes;
  }
  if (op == kPcAllReduceF32 || op == kPcAllReduceF16) {
    return elem_bytes == pc_elem_bytes(op) && n > kPcFlatOneShotMaxElems &&
           n * elem_bytes <= kPcMaxCallBytes;
  }
  return false;
}

OnecatStatus prefill_bulk_all_gather(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_bytes, OnecatStream stream) {
  if (!pc_active(comm, kPcOpAg) || !prefill_comm_fits(kPcAllGather, slice_bytes, 1) ||
      slice_bytes > pc_max_bytes(comm)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const auto s = reinterpret_cast<uintptr_t>(send), r = reinterpret_cast<uintptr_t>(recv);
  const bool in_place = s == r + static_cast<uintptr_t>(comm->rank) * slice_bytes;
  if (!send || !recv || (!in_place && pc_overlap(s, slice_bytes, r, 4u * slice_bytes))) {
    detail::set_last_error("prefill bulk all_gather: send overlaps recv without being in place");
    return ONECAT_ERR_INVALID_ARG;
  }
  return pc_launch(comm, send, recv, slice_bytes, kPcAllGather, false, stream);
}

OnecatStatus prefill_bulk_all_to_all(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_bytes, OnecatStream stream) {
  if (!pc_active(comm, kPcOpA2a) || !prefill_comm_fits(kPcAllToAll, slice_bytes, 1) ||
      slice_bytes > pc_max_bytes(comm)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const auto s = reinterpret_cast<uintptr_t>(send), r = reinterpret_cast<uintptr_t>(recv);
  if (!send || !recv || pc_overlap(s, 4u * slice_bytes, r, 4u * slice_bytes)) {
    detail::set_last_error("prefill bulk all_to_all: send and recv overlap");
    return ONECAT_ERR_INVALID_ARG;
  }
  return pc_launch(comm, send, recv, slice_bytes, kPcAllToAll, false, stream);
}

OnecatStatus prefill_bulk_all_reduce(OnecatComm comm, const void* send, void* recv, size_t count,
                                     OnecatDtype dtype, OnecatStream stream) {
  const int op = dtype == ONECAT_DTYPE_FP16 ? kPcAllReduceF16
                 : dtype == ONECAT_DTYPE_FP32 ? kPcAllReduceF32
                                              : -1;
  if (op < 0 || !pc_active(comm, pc_op_bit(op)) ||
      !prefill_comm_fits(op, count, op == kPcAllReduceF16 ? 2u : 4u) ||
      count * pc_elem_bytes(op) > pc_max_bytes(comm)) {
    return ONECAT_ERR_UNSUPPORTED;
  }
  const size_t bytes = count * pc_elem_bytes(op);
  const auto s = reinterpret_cast<uintptr_t>(send), r = reinterpret_cast<uintptr_t>(recv);
  if (!send || !recv || (s != r && pc_overlap(s, bytes, r, bytes))) {
    detail::set_last_error("prefill bulk all_reduce: send and recv partially overlap");
    return ONECAT_ERR_INVALID_ARG;
  }
  // Same VEC16 test as p2p_all_reduce (FP16 body/tail arithmetic depends on it).
  const bool vec16 = ((s | r) & 15u) == 0u;
  return pc_launch(comm, send, recv, count, op, vec16, stream);
}

void preload_comm_prefill_bulk_module() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, p2p_prefill_bulk_kernel);
}

void prefill_bulk_bypass(OnecatComm comm, bool on) {
  if (comm && comm->p2p_group && comm->rank >= 0 && comm->rank < 4) {
    comm->p2p_group->pcomm.bypass[comm->rank] = on;
  }
}

long long prefill_bulk_block0_rounds(OnecatComm comm) {
  if (!comm || !comm->p2p_group || comm->rank < 0 || comm->rank > 3) return -1;
  const PrefillCommState& h = comm->p2p_group->pcomm;
  if (h.mode == PcMode::OFF) return -1;
  detail::ScopedDevice sd(comm->device_id);
  uint32_t v = 0;
  if (sd.err != cudaSuccess ||
      cudaMemcpy(&v, h.ctr[comm->rank], sizeof(v), cudaMemcpyDeviceToHost) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  return static_cast<long long>(v);
}

}  // namespace onecat::comm

extern "C" OnecatStatus onecat_comm_prefill_comm_status(OnecatComm comm, int32_t* out_mode,
                                                        int32_t* out_piece_bytes,
                                                        uint32_t* out_aborted) {
  if (!comm || !out_mode || !out_piece_bytes || !out_aborted) {
    onecat::detail::set_last_error("onecat_comm_prefill_comm_status: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_mode = 0;
  *out_piece_bytes = 0;
  *out_aborted = 0;
  if (comm->backend != onecat::comm::CommBackend::LOCAL_P2P || !comm->p2p_group) return ONECAT_OK;
  const onecat::comm::PrefillCommState& h = comm->p2p_group->pcomm;
  if (h.mode == onecat::comm::PcMode::OFF) return ONECAT_OK;
  *out_mode = static_cast<int32_t>(h.mode);
  *out_piece_bytes = static_cast<int32_t>(h.piece);
  *out_aborted = *reinterpret_cast<volatile const uint32_t*>(h.abort_host);
  return ONECAT_OK;
}
