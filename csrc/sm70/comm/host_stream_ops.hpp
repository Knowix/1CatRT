// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Stream memory operations on pinned host flags, for the host-staged prefill collectives.
#ifndef ONECAT_COMM_HOST_STREAM_OPS_HPP
#define ONECAT_COMM_HOST_STREAM_OPS_HPP

#include <cuda.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>

#include "comm/comm_internal.hpp"

namespace onecat::comm {

inline constexpr size_t kHostFlagStride = 16u;  // u32 per flag: one cache line per writer

// From the driver library by name, so that the library needs no link against libcuda.
struct StreamMemOps {
  using Fn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
  Fn wait_fn = nullptr;
  Fn write_fn = nullptr;

  static const StreamMemOps& get() {
    static const StreamMemOps ops = []() {
      StreamMemOps o;
      if (void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL); h != nullptr) {
        o.wait_fn = reinterpret_cast<Fn>(dlsym(h, "cuStreamWaitValue32_v2"));
        o.write_fn = reinterpret_cast<Fn>(dlsym(h, "cuStreamWriteValue32_v2"));
      }
      return o;
    }();
    return ops;
  }
  bool ok() const noexcept { return wait_fn != nullptr && write_fn != nullptr; }

  // `stream` goes on once the flag reached `value` (cyclic compare).
  OnecatStatus wait(cudaStream_t stream, CUdeviceptr flag, uint32_t value) const {
    return check(wait_fn(stream, flag, value, CU_STREAM_WAIT_VALUE_GEQ), "cuStreamWaitValue32");
  }
  // Writes the flag after the work before it on `stream`.
  OnecatStatus write(cudaStream_t stream, CUdeviceptr flag, uint32_t value) const {
    return check(write_fn(stream, flag, value, CU_STREAM_WRITE_VALUE_DEFAULT), "cuStreamWriteValue32");
  }

 private:
  static OnecatStatus check(CUresult res, const char* what) {
    if (res == CUDA_SUCCESS) return ONECAT_OK;
    detail::set_last_error("host-staged collective: %s failed (%d)", what, static_cast<int>(res));
    return ONECAT_ERR_CUDA;
  }
};

inline void store_host_flag(uint32_t* p, uint32_t v) noexcept {
  std::atomic_ref<uint32_t>(*p).store(v, std::memory_order_release);
}

}  // namespace onecat::comm

#endif  // ONECAT_COMM_HOST_STREAM_OPS_HPP
