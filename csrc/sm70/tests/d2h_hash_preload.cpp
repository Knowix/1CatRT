// SPDX-License-Identifier: Apache-2.0
// LD_PRELOAD shim for bit-exact A/B runs of the sm_70 tests: hashes every device-to-host copy, in call
// order, and writes one line per copy to $ONECAT_D2H_LOG. Two runs of the same test produced the same
// kernel outputs when their logs are equal. Async copies are completed before hashing.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include <cuda_runtime_api.h>
#include <dlfcn.h>

namespace {

bool to_host(const void* src, cudaMemcpyKind kind) {
  if (kind != cudaMemcpyDefault) return kind == cudaMemcpyDeviceToHost;
  cudaPointerAttributes a{};
  return cudaPointerGetAttributes(&a, src) == cudaSuccess && a.type == cudaMemoryTypeDevice;
}

void log_copy(const void* dst, size_t n) {
  static std::mutex mu;
  static FILE* const f = [] {
    const char* p = std::getenv("ONECAT_D2H_LOG");
    return p != nullptr ? std::fopen(p, "w") : nullptr;
  }();
  if (f == nullptr) return;
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(dst)[i]) * 1099511628211ull;
  const std::lock_guard<std::mutex> lk(mu);
  std::fprintf(f, "%zu %016llx\n", n, static_cast<unsigned long long>(h));
  std::fflush(f);
}

template <typename F>
F next(F, const char* name) {
  return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}

}  // namespace

extern "C" cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind kind) {
  static const auto real = next(&cudaMemcpy, "cudaMemcpy");
  const cudaError_t e = real(dst, src, n, kind);
  if (e == cudaSuccess && to_host(src, kind)) log_copy(dst, n);
  return e;
}

extern "C" cudaError_t cudaMemcpyAsync(void* dst, const void* src, size_t n, cudaMemcpyKind kind, cudaStream_t st) {
  static const auto real = next(&cudaMemcpyAsync, "cudaMemcpyAsync");
  const cudaError_t e = real(dst, src, n, kind, st);
  if (e == cudaSuccess && to_host(src, kind) && cudaStreamSynchronize(st) == cudaSuccess) log_copy(dst, n);
  return e;
}
