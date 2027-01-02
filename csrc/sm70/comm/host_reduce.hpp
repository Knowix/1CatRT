// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 CPU-assisted AllReduce for prefill-sized calls on GPUs without peer access.
#ifndef ONECAT_COMM_HOST_REDUCE_HPP
#define ONECAT_COMM_HOST_REDUCE_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onecat/comm.h"

namespace onecat::comm {

// Sum of `n` values per rank (n a multiple of 8), added in rank order like the flat RS + AG kernels:
//   FP16  round(((v0 + v1) + v2) + v3), the additions in FP32
//   FP32  (((0 + v0) + v1) + v2) + v3
// Same bits as those kernels for every input that is not a NaN. Null when this CPU lacks AVX2 + F16C,
// or for another world size than 2 and 4.
using HostSumFn = void (*)(const void* const* in, void* out, size_t n);
HostSumFn host_sum(int32_t world_size, OnecatDtype dtype) noexcept;

// Every rank uploads its tensor once, CPU threads add the ranks, every rank downloads the sum once.
// The flat RS + AG staged in host memory moves 2(W-1)/W times the tensor up and down every GPU link in
// two phases that wait for each other; this moves it once each way, both ways at the same time, in
// chunks. The copy engines do it, so no kernel holds the SMs while the bytes are on the way.
class HostReduce {
 public:
  static constexpr size_t kDefaultChunkBytes = 512u * 1024u;

  // Null when the CPU, the driver or the host memory cannot support it.
  static std::unique_ptr<HostReduce> create(const int32_t* device_ids, int32_t world_size,
                                            size_t chunk_bytes);
  virtual ~HostReduce() = default;

  // Starts recv = sum of `send` over the ranks; `send` may equal `recv`. count: a multiple of 8. Starts
  // after the work already on `stream`. Neither buffer may be touched before finish(*slot). Two sums may be
  // open at once: the upload of the second runs beside the download of the first. Like every collective: each
  // rank's own thread makes the same calls in the same order.
  virtual OnecatStatus begin(int32_t rank, const void* send, void* recv, size_t count, OnecatDtype dtype,
                             cudaStream_t stream, int32_t* slot) = 0;

  // Makes `stream` wait for the sum that begin() put into `slot`.
  virtual OnecatStatus finish(int32_t rank, int32_t slot, cudaStream_t stream) = 0;

  // begin and finish in one call.
  OnecatStatus all_reduce(int32_t rank, const void* send, void* recv, size_t count, OnecatDtype dtype,
                          cudaStream_t stream) {
    int32_t slot = 0;
    const OnecatStatus st = begin(rank, send, recv, count, dtype, stream, &slot);
    return st == ONECAT_OK ? finish(rank, slot, stream) : st;
  }

  // Sums `rank` started so far.
  virtual uint64_t calls(int32_t rank) const noexcept = 0;
};

}  // namespace onecat::comm

#endif  // ONECAT_COMM_HOST_REDUCE_HPP
