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
  uint32_t first, step;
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
  return {blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x, tbl->ready_flags[gen & 1u], self, gen};
}

template <bool HALF>
__global__ __launch_bounds__(256, 4) void p2p_row_scatter_add_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* rows, uint4* packed, RoRange r, int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  auto c = ro_ctx<HALF>(tbl, self, gen);
  ro_scatter_add(c, reinterpret_cast<uint4* const*>(tbl->stage_in[gen & 1u]), rows, packed, r, self);
  p2p_commit_generation(tbl, gen);
}

template <bool ONCE>
__global__ __launch_bounds__(256, 4) void p2p_row_gather_kernel(
    const P2PDevTable* __restrict__ tbl, const uint4* packed, uint4* rows, RoRange r, int self) {
  const uint32_t gen = ld_global_cv_u32(tbl->local_gen) + 1u;
  auto c = ro_ctx<true>(tbl, self, gen);
  ro_gather<ONCE>(c, reinterpret_cast<uint4* const*>(tbl->stage_in[gen & 1u]), packed, rows, r, self);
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

// The range of rows [first_row, num_rows) at `row_bytes` a row; false = arguments the kernels cannot take.
bool row_range(const void* a, const void* b, int64_t first_row, int64_t num_rows, int64_t row_bytes, RoRange* r) {
  constexpr int64_t kGroup = kRoGroupRows;
  if (!a || !b || a == b || !aligned16(a) || !aligned16(b) || first_row < 0 || first_row >= num_rows ||
      first_row % kGroup != 0 || num_rows % kGroup != 0 || row_bytes <= 0 ||
      row_bytes % static_cast<int64_t>(kRoWordBytes) != 0 ||
      num_rows > static_cast<int64_t>(kStageSlotBytes) / row_bytes) {
    return false;
  }
  *r = {static_cast<uint32_t>(kGroup * row_bytes / static_cast<int64_t>(kRoWordBytes)),
        static_cast<uint32_t>(first_row / kGroup), static_cast<uint32_t>(num_rows / kGroup)};
  return ro_most(*r) <= kRoSliceWords;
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
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_row_gather_kernel<true>));
  ONECAT_CUDA_CHECK(cudaFuncGetAttributes(&attr, p2p_row_gather_kernel<false>));
  *out_ready = 1;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_reduce_scatter_rows(OnecatComm comm, const void* rows, void* packed, int64_t first_row,
                                             int64_t num_rows, int64_t row_elems, OnecatDtype dtype,
                                             OnecatStream stream) {
  using namespace onecat::comm;
  if (!row_owned_group_ok(comm)) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: needs TP4 over host-mapped PCIe, flat path");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const bool half = dtype == ONECAT_DTYPE_FP16;
  RoRange r{};
  if ((!half && dtype != ONECAT_DTYPE_FP32) || row_elems <= 0 ||
      !row_range(rows, packed, first_row, num_rows, row_elems * (half ? 2 : 4), &r)) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  // At or below kOneShotMaxElems the flat all_reduce of the step adds in another order: refuse instead of changing bits.
  if (static_cast<size_t>(num_rows) * static_cast<size_t>(row_elems) <= kOneShotMaxElems) {
    onecat::detail::set_last_error("onecat_comm_reduce_scatter_rows: unsupported size");
    return ONECAT_ERR_UNSUPPORTED;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  const P2PDevTable* tbl = comm->p2p_group->dev_tables[comm->rank];
  const int blocks = choose_ar_blocks(ro_most(r), 1);  // the same on every card: the barrier is per block
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const auto* s = static_cast<const uint4*>(rows);
  auto* d = static_cast<uint4*>(packed);
  if (half) {
    p2p_row_scatter_add_kernel<true><<<blocks, kThreadsPerBlock, 0, st>>>(tbl, s, d, r, comm->rank);
  } else {
    p2p_row_scatter_add_kernel<false><<<blocks, kThreadsPerBlock, 0, st>>>(tbl, s, d, r, comm->rank);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

OnecatStatus onecat_comm_all_gather_rows(OnecatComm comm, const void* packed, void* rows, int64_t first_row,
                                         int64_t num_rows, int64_t row_bytes, OnecatStream stream) {
  using namespace onecat::comm;
  if (!row_owned_group_ok(comm)) {
    onecat::detail::set_last_error("onecat_comm_all_gather_rows: needs TP4 over host-mapped PCIe, flat path");
    return ONECAT_ERR_UNSUPPORTED;
  }
  RoRange r{};
  if (!row_range(packed, rows, first_row, num_rows, row_bytes, &r)) {
    onecat::detail::set_last_error("onecat_comm_all_gather_rows: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice sd(comm->device_id);
  ONECAT_CUDA_CHECK(sd.err);
  P2PGroup& g = *comm->p2p_group;
  const int self = comm->rank;
  const int blocks = choose_ar_blocks(ro_most(r), 1);
  cudaStream_t st = onecat::detail::unwrap_stream(stream);
  const auto* s = static_cast<const uint4*>(packed);
  auto* d = static_cast<uint4*>(rows);
  if (g.flat_once[self]) {
    p2p_row_gather_kernel<true><<<blocks, kThreadsPerBlock, 0, st>>>(g.dev_tables[self], s, d, r, self);
  } else {
    p2p_row_gather_kernel<false><<<blocks, kThreadsPerBlock, 0, st>>>(g.dev_tables[self], s, d, r, self);
  }
  ONECAT_CUDA_CHECK(cudaGetLastError());
  return ONECAT_OK;
}

}  // extern "C"
