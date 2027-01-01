// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 CPU-assisted prefill AllReduce for GPUs without peer access.
#ifndef ONECAT_COMM_HOST_REDUCE_HPP
#define ONECAT_COMM_HOST_REDUCE_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onecat/comm.h"

namespace onecat::comm {

// Requested by ONECAT_HOST_REDUCE, read when a group is created: unset = time
// both paths and keep the faster one, "0" = off, any other value = on.
enum class HostReduceMode { AUTO, OFF, ON };
HostReduceMode host_reduce_mode() noexcept;

// Sum + residual add of `n` FP16 values per rank. `res` may be null and may
// equal `out`. Bit-identical to the GPU kernels, which come in two kinds:
//   prefill push kernel        round((v0+v2) + (v1+v3) + res)
//   `rank_order`, RS+AG + norm round(round(((v0+v1)+v2)+v3) + res)
// Null when this CPU lacks AVX2 + F16C.
using HostSumFn = void (*)(const uint16_t* const* in, const uint16_t* res,
                           uint16_t* out, size_t n);
HostSumFn host_sum_fp16(int32_t world_size, bool rank_order) noexcept;

// Every rank uploads its partial sum once, CPU threads add the ranks and the
// residual, and every rank downloads the new residual once. A reduce-scatter +
// all-gather staged in host memory moves 2(W-1)/W times the tensor in each
// direction on every GPU link; this moves it once. Up and down run at the same
// time, in chunks, on the copy engines.
class HostReduce {
 public:
  // Null when the CPU, the driver or the host memory cannot support it.
  static std::unique_ptr<HostReduce> create(const int32_t* device_ids,
                                            int32_t world_size);
  virtual ~HostReduce() = default;

  virtual bool fits(int32_t num_tokens, int32_t hidden_size) const noexcept = 0;

  // Starts rows [row_begin, row_begin + row_count) once the work already on
  // `stream` is done. All ranks must start the same row ranges in the same
  // order. The new residual lands in `residual_inout` (or in `hidden_inout`
  // when there is no residual). `residual_chained`: see comm.h.
  virtual OnecatStatus begin(int32_t rank, const OnecatCommRmsNormDesc& desc,
                             int32_t row_begin, int32_t row_count,
                             bool residual_chained, cudaStream_t stream) = 0;

  // Makes `stream` wait for the oldest range that was started on `rank`.
  virtual OnecatStatus finish(int32_t rank, cudaStream_t stream) = 0;
};

}  // namespace onecat::comm

#endif  // ONECAT_COMM_HOST_REDUCE_HPP
