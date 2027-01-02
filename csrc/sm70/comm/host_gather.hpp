// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 AllGather that runs beside compute, for prefill-sized calls on GPUs without peer access.
#ifndef ONECAT_COMM_HOST_GATHER_HPP
#define ONECAT_COMM_HOST_GATHER_HPP

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>

#include "onecat/comm.h"

namespace onecat::comm {

// Each rank uploads its slice to pinned host memory once and downloads the slices of the others, on the
// copy engines and on streams of its own. No kernel holds the SMs, so a gather whose input is ready early
// is hidden behind the layers that run before its result is read.
class HostGather {
 public:
  // Largest slice: 1,310 rows of 12,800 bytes.
  static constexpr size_t kMaxSliceBytes = 16u * 1024u * 1024u;

  // Null when the driver or the host memory cannot support it.
  static std::unique_ptr<HostGather> create(const int32_t* device_ids, int32_t world_size, size_t chunk_bytes);
  virtual ~HostGather() = default;

  // Starts recv[p * slice_bytes ..] = `send` of rank p once the work already on `stream` is done. Neither
  // buffer may be touched before finish(). One gather at a time per rank; every rank makes the same calls
  // in the same order.
  virtual OnecatStatus begin(int32_t rank, const void* send, void* recv, size_t slice_bytes,
                             cudaStream_t stream) = 0;

  // Makes `stream` wait for the gather that was started.
  virtual OnecatStatus finish(int32_t rank, cudaStream_t stream) = 0;
};

}  // namespace onecat::comm

#endif  // ONECAT_COMM_HOST_GATHER_HPP
