// SPDX-License-Identifier: Apache-2.0
// 1CatRT — kernels and C ABI of the row-owned residual transports (see nvlink_row_owned.cuh). A file of its own: no
// existing kernel is recompiled, and nothing here runs unless the engine calls it.

#include "comm/nvlink_comm_common.cuh"
#include "comm/nvlink_row_owned.cuh"

#include "onecat/comm.h"

namespace onecat::comm {

static_assert(kRoStageWords * kRoWordBytes == kStageSlotBytes);

namespace {

template <bool HALF>
struct RoGpuCtx {
  using V = uint4;
  struct Acc {
    float a[HALF ? 8 : 4];
  };
  size_t first, step;
  uint32_t* const* flags;
  int self;
  uint32_t gen;

  __device__ __forceinline__ void put(uint4* p, uint4 v) const { st_cg_v4_u32(p, v); }
  __device__ __forceinline__ uint4 get(const uint4* p) const { return ld_global_cv_v4_u32(p); }
  __device__ __forceinline__ void barrier() const { p2p_block_barrier<kRoRanks>(flags, self, kRoRanks, gen); }
  __device__ __forceinline__ Acc zero() const {
    Acc r;
    for (float& x : r.a) x = 0.0f;
    return r;
  }
  __device__ __forceinline__ void add(Acc& r, uint4 v, bool is_rank0) const {
    float* a = r.a;
    if constexpr (HALF) {
      if (is_rank0) {
        unpack_u4_to_f8(v, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
      } else {
        add_u4_to_f8(v, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
      }
    } else {
      a[0] += __uint_as_float(v.x);
      a[1] += __uint_as_float(v.y);
      a[2] += __uint_as_float(v.z);
      a[3] += __uint_as_float(v.w);
    }
  }
  __device__ __forceinline__ uint4 pack(const Acc& r) const {
    const float* a = r.a;
    if constexpr (HALF) {
      return pack_f8_to_u4(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]);
    } else {
      return make_uint4(__float_as_uint(a[0]), __float_as_uint(a[1]), __float_as_uint(a[2]),
                        __float_as_uint(a[3]));
    }
  }
};

template <bool HALF>
__device__ __forceinline__ RoGpuCtx<HALF> ro_ctx(const P2PDevTable* tbl, int self, uint32_t gen) {
  return {static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
          static_cast<size_t>(gridDim.x) * blockDim.x, tbl->ready_flags[gen & 1u], self, gen};
}

template <bool HALF>
__global__ __launch_bounds__(256, 4) void p2p_row_scatter_add_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* src, uint4* dst, size_t slice, size_t total, int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  auto c = ro_ctx<HALF>(tbl, self, gen);
  ro_scatter_add(c, reinterpret_cast<uint4* const*>(tbl->stage_in[gen & 1u]), src, dst, slice, total, self);
  p2p_commit_generation(tbl, gen);
}

template <bool ONCE>
__global__ __launch_bounds__(256, 4) void p2p_gather_ranges_kernel(const P2PDevTable* __restrict__ tbl, uint4* buf,
                                                                   RoRanges r, int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  auto c = ro_ctx<true>(tbl, self, gen);
  ro_gather<ONCE>(c, reinterpret_cast<uint4* const*>(tbl->stage_in[gen & 1u]), buf, r, self);
  p2p_commit_generation(tbl, gen);
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

// Four cards over host-mapped memory, and the flat path is the one that carries large sums.
bool row_owned_group_ok(const OnecatCommImpl* comm) {
  if (!comm || comm->backend != CommBackend::LOCAL_P2P || !comm->p2p_group) return false;
  const P2PGroup& g = *comm->p2p_group;
  return g.world_size == kRoRanks && g.host_mapped && !g.all_p2p && g.pcomm.mode == PcMode::OFF &&
         comm->rank >= 0 && comm->rank < kRoRanks;
}

}  // namespace
}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_row_owned_ready(OnecatComm comm, int32_t* out_ready) {
  using namespace onecat::comm;
  if (!out_ready) {
    onecat::detail::set_last_error("onecat_comm_row_owned_ready: null argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_ready = 0;
  if (!row_owned_group_ok(comm)) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  // Load this file's module now: a first load while a peer's kernel spins could block (see preload_comm_*).
  cudaFuncAttributes attr{};
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_row_scatter_add_kernel<true>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_row_scatter_add_kernel<false>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_gather_ranges_kernel<true>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_gather_ranges_kernel<false>));
  *out_ready = 1;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_reduce_scatter_rows(OnecatComm comm, const void* send_buf, void* recv_buf,
                                             int64_t num_rows, int64_t slice_rows, int64_t row_elems,
                                             OnecatDtype dtype, OnecatStream stream) {
  using namespace onecat::comm;
  if (!row_owned_group_ok(comm)) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: needs TP4 over host-mapped PCIe, flat path");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool half = dtype == ONECAT_DTYPE_FP16;
  if ((!half && dtype != ONECAT_DTYPE_FP32) || !send_buf || !recv_buf || !aligned16(send_buf) ||
      !aligned16(recv_buf) || num_rows <= 0 || slice_rows <= 0 || row_elems <= 0 || num_rows > 4 * slice_rows) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const size_t row_bytes = static_cast<size_t>(row_elems) * (half ? 2u : 4u);
  const size_t slice = static_cast<size_t>(slice_rows) * row_bytes / kRoWordBytes;
  const size_t total = static_cast<size_t>(num_rows) * row_bytes / kRoWordBytes;
  // At or below kOneShotMaxElems the flat all_reduce adds in another order: refuse instead of changing bits.
  if (row_bytes % kRoWordBytes != 0 || slice > kRoSliceWords ||
      static_cast<size_t>(num_rows) * static_cast<size_t>(row_elems) <= kOneShotMaxElems) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: unsupported size");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const P2PDevTable* tbl = comm->p2p_group->dev_tables[comm->rank];
  const int blocks = choose_ar_blocks(slice, 1);
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const auto* s = static_cast<const uint4*>(send_buf);
  auto* d = static_cast<uint4*>(recv_buf);
  if (half) {
    p2p_row_scatter_add_kernel<true><<<blocks, kThreadsPerBlock, 0, st>>>(tbl, s, d, slice, total, comm->rank);
  } else {
    p2p_row_scatter_add_kernel<false><<<blocks, kThreadsPerBlock, 0, st>>>(tbl, s, d, slice, total, comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_all_gather_ranges(OnecatComm comm, void* buf, const int64_t* byte_off,
                                           OnecatStream stream) {
  using namespace onecat::comm;
  if (!row_owned_group_ok(comm)) {
    onecat::detail::set_last_error("onecat_comm_all_gather_ranges: needs TP4 over host-mapped PCIe, flat path");
    return ONECAT_ERR_UNSUPPORTED;
  }
  size_t off[kRoRanks + 1] = {};
  bool ok = buf && byte_off && aligned16(buf) && byte_off[0] == 0;
  size_t top = 0;
  for (int p = 0; ok && p <= kRoRanks; ++p) {
    ok = byte_off[p] >= 0 && byte_off[p] % static_cast<int64_t>(kRoWordBytes) == 0 &&
         (p == 0 || byte_off[p] >= byte_off[p - 1]) && byte_off[p] <= static_cast<int64_t>(kStageSlotBytes);
    off[p] = ok ? static_cast<size_t>(byte_off[p]) / kRoWordBytes : 0;
    if (ok && p > 0) top = std::max(top, off[p] - off[p - 1]);
  }
  if (!ok) {
    onecat::detail::set_last_error("onecat_comm_all_gather_ranges: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (top == 0) return ONECAT_OK;
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  P2PGroup& g = *comm->p2p_group;
  const int self = comm->rank;
  const RoRanges r = ro_ranges(off, self);
  const int blocks = choose_ar_blocks(top, 1);
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  if (g.flat_once[self]) {
    p2p_gather_ranges_kernel<true><<<blocks, kThreadsPerBlock, 0, st>>>(g.dev_tables[self],
                                                                        static_cast<uint4*>(buf), r, self);
  } else {
    p2p_gather_ranges_kernel<false><<<blocks, kThreadsPerBlock, 0, st>>>(g.dev_tables[self],
                                                                         static_cast<uint4*>(buf), r, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
