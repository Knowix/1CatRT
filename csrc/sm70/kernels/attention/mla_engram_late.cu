// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — DeepSeek-V4.1 Engram rows that land after the graph launch.
// Zero getenv, lmem == 0.
//
// With ONECAT_DSV41_ENGRAM_LATE=1 (read by the Rust side) the host no longer waits for the
// Engram row fetch before a decode / verify graph launch. The fetch writes the rows into a
// slot of a host-mapped ring and then publishes `ready[slot] = seq`. This kernel, captured into
// the graph right before the channel's first consumer (layer 1 or layer 14), waits for that
// word, copies the slot into the device row buffer, and records `consumed[slot] = seq` so the
// host may refill the slot. The bytes, their length and their destination are those of the
// old `cudaMemcpyAsync` upload, so everything downstream is unchanged.

#include <cstring>

#include "mla_common.cuh"

namespace {

constexpr uint64_t kLateErrBit = 1ull << 63;

__device__ __forceinline__ uint64_t globaltimer_ns() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// arm[0] = seq, arm[1] = slot, arm[2] = bytes. seq 0: capture / warm-up (no wait, no copy).
// After the wait the kernel writes arm[0] = -1, so a replay the host did not arm (seq -1) is
// reported (*err = 4) instead of copying a stale slot.
__global__ __launch_bounds__(256, 1) void v41_engram_late_wait_copy_kernel(
    int64_t* __restrict__ arm, const uint8_t* ring, int64_t slot_bytes, int64_t num_slots,
    const uint64_t* ready, uint64_t* consumed, uint32_t* err, uint8_t* __restrict__ dst,
    int64_t timeout_ns) {
  __shared__ int s_go;
  __shared__ int64_t s_slot;
  __shared__ int64_t s_bytes;
  __shared__ uint64_t s_seq;
  if (threadIdx.x == 0) {
    const int64_t seq = *reinterpret_cast<const volatile int64_t*>(arm);
    const int64_t slot = *reinterpret_cast<const volatile int64_t*>(arm + 1);
    const int64_t bytes = *reinterpret_cast<const volatile int64_t*>(arm + 2);
    int go = 0;
    if (seq > 0 && slot >= 0 && slot < num_slots && bytes >= 0 && bytes <= slot_bytes && (bytes & 15) == 0) {
      const volatile uint64_t* w = ready + slot;
      const uint64_t t0 = globaltimer_ns();
      go = 1;
      for (;;) {
        const uint64_t v = *w;
        if (v == static_cast<uint64_t>(seq)) break;
        if (v == (static_cast<uint64_t>(seq) | kLateErrBit)) {
          *reinterpret_cast<volatile uint32_t*>(err) = 1u;  // host fetch failed
          go = 0;
          break;
        }
        if (static_cast<int64_t>(globaltimer_ns() - t0) > timeout_ns) {
          *reinterpret_cast<volatile uint32_t*>(err) = 2u;  // timed out
          go = 0;
          break;
        }
        __nanosleep(256);
      }
      __threadfence_system();  // acquire: the slot bytes were written before the ready word
    } else if (seq < 0) {
      *reinterpret_cast<volatile uint32_t*>(err) = 4u;  // replay without a fresh arm record
    } else if (seq != 0) {
      *reinterpret_cast<volatile uint32_t*>(err) = 3u;  // malformed arm record
    }
    if (seq != 0) *reinterpret_cast<volatile int64_t*>(arm) = -1;  // disarm
    s_go = go;
    s_slot = slot;
    s_bytes = bytes;
    s_seq = static_cast<uint64_t>(seq);
  }
  __syncthreads();
  if (!s_go) return;
  const uint4* src = reinterpret_cast<const uint4*>(ring + s_slot * slot_bytes);
  uint4* out = reinterpret_cast<uint4*>(dst);
  const int64_t n = s_bytes >> 4;
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    out[i] = __ldcv(src + i);  // host-mapped: never served from a stale cache line
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *reinterpret_cast<volatile uint64_t*>(consumed + s_slot) = s_seq;
  }
}

}  // namespace

OnecatStatus onecat_engram_late_wait_copy(int64_t* arm, const uint8_t* ring,
                                          int64_t slot_bytes, int64_t num_slots,
                                          const uint64_t* ready,
                                          uint64_t* consumed, uint32_t* err, uint8_t* dst,
                                          int64_t timeout_ns, OnecatStream stream) {
  if (!arm || !ring || !ready || !consumed || !err || !dst || slot_bytes <= 0 || num_slots <= 0 ||
      (slot_bytes & 15) != 0 || timeout_ns <= 0 ||
      (reinterpret_cast<uintptr_t>(ring) & 15) != 0 ||
      (reinterpret_cast<uintptr_t>(dst) & 15) != 0) {
    onecat::detail::set_last_error("onecat_engram_late_wait_copy: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err, "onecat_engram_late_wait_copy");
  }
  v41_engram_late_wait_copy_kernel<<<1, 256, 0, onecat::detail::unwrap_stream(stream)>>>(
      arm, ring, slot_bytes, num_slots, ready, consumed, err, dst, timeout_ns);
  return onecat::detail::check_cuda(cudaGetLastError(), "onecat_engram_late_wait_copy");
}

OnecatStatus onecat_host_mapped_alloc(size_t bytes, void** out_host, void** out_dev) {
  if (!out_host || !out_dev || bytes == 0) {
    onecat::detail::set_last_error("onecat_host_mapped_alloc: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_host = nullptr;
  *out_dev = nullptr;
  void* h = nullptr;
  cudaError_t e = cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
  if (e != cudaSuccess) return onecat::detail::check_cuda(e, "onecat_host_mapped_alloc");
  std::memset(h, 0, bytes);
  void* d = nullptr;
  e = cudaHostGetDevicePointer(&d, h, 0);
  if (e != cudaSuccess) {
    cudaFreeHost(h);
    return onecat::detail::check_cuda(e, "onecat_host_mapped_alloc (device pointer)");
  }
  *out_host = h;
  *out_dev = d;
  return ONECAT_OK;
}

OnecatStatus onecat_host_mapped_free(void* host) {
  if (!host) return ONECAT_OK;
  return onecat::detail::check_cuda(cudaFreeHost(host), "onecat_host_mapped_free");
}

OnecatStatus onecat_stream_is_capturing(OnecatStream stream, int32_t* out) {
  if (!out) {
    onecat::detail::set_last_error("onecat_stream_is_capturing: null out");
    return ONECAT_ERR_INVALID_ARG;
  }
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  cudaError_t e = cudaStreamIsCapturing(onecat::detail::unwrap_stream(stream), &st);
  if (e != cudaSuccess) return onecat::detail::check_cuda(e, "onecat_stream_is_capturing");
  *out = st == cudaStreamCaptureStatusActive ? 1 : 0;
  return ONECAT_OK;
}
