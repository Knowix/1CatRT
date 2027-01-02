// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 AllGather that runs beside compute, for prefill-sized calls on GPUs without peer access.
//
// Chunk `s` of a slice (a counter that never restarts), gather `n`:
//   GPU r, up:    wait until every peer has read gather n - 1 -> copy chunk s up -> write s to sent[r]
//   GPU r, down:  for each peer p: wait for sent[p] >= s -> copy chunk s of p down; at the end write n to read[r]
#include "comm/host_gather.hpp"

#include <algorithm>
#include <cstring>

#include "comm/comm_internal.hpp"
#include "comm/host_stream_ops.hpp"

namespace onecat::comm {

namespace {

struct RankState {
  int32_t device = -1;
  cudaStream_t up = nullptr;
  cudaStream_t down = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t sent = nullptr;
  cudaEvent_t landed = nullptr;
  uint8_t* slice = nullptr;  // pinned host RAM, read by the peers
  CUdeviceptr flags_dev = 0;
  uint32_t next_chunk = 1;
  uint32_t gathers = 0;
  bool open = false;
};

class HostGatherImpl final : public HostGather {
 public:
  HostGatherImpl(int32_t world_size, size_t chunk_bytes) : world_size_(world_size), chunk_bytes_(chunk_bytes) {}

  ~HostGatherImpl() override {
    // A call that failed on one rank leaves the others waiting for its flags: let their streams go.
    if (flags_ != nullptr) {
      for (int32_t i = 0; i < 2 * world_size_; ++i) {
        uint32_t last = 0;
        for (const RankState& s : ranks_) last = std::max(last, i < world_size_ ? s.next_chunk : s.gathers);
        store_host_flag(flags_ + static_cast<size_t>(i) * kHostFlagStride, last + 1u);
      }
    }
    for (int32_t r = 0; r < world_size_; ++r) {
      RankState& s = ranks_[r];
      detail::ScopedDevice sd(s.device);
      for (cudaStream_t q : {s.up, s.down}) {
        if (q == nullptr) continue;
        (void)cudaStreamSynchronize(q);
        (void)cudaStreamDestroy(q);
      }
      for (cudaEvent_t e : {s.ready, s.sent, s.landed}) {
        if (e) (void)cudaEventDestroy(e);
      }
    }
    for (RankState& s : ranks_) {
      if (s.slice) (void)cudaFreeHost(s.slice);
    }
    if (flags_) (void)cudaFreeHost(flags_);
  }

  OnecatStatus init(const int32_t* device_ids) {
    for (int32_t r = 0; r < world_size_; ++r) ranks_[r].device = device_ids[r];
    detail::ScopedDevice sd0(device_ids[0]);
    ONECAT_CUDA_CHECK(sd0.err);
    constexpr unsigned int kHost = cudaHostAllocMapped | cudaHostAllocPortable;
    const size_t flag_bytes = 2u * static_cast<size_t>(world_size_) * kHostFlagStride * sizeof(uint32_t);
    void* p = nullptr;
    ONECAT_CUDA_CHECK(cudaHostAlloc(&p, flag_bytes, kHost));
    std::memset(p, 0, flag_bytes);
    flags_ = static_cast<uint32_t*>(p);
    for (int32_t r = 0; r < world_size_; ++r) {
      ONECAT_CUDA_CHECK(cudaHostAlloc(&p, kMaxSliceBytes, kHost));
      ranks_[r].slice = static_cast<uint8_t*>(p);
    }
    for (int32_t r = 0; r < world_size_; ++r) {
      RankState& s = ranks_[r];
      detail::ScopedDevice sd(s.device);
      ONECAT_CUDA_CHECK(sd.err);
      ONECAT_CUDA_CHECK(cudaStreamCreateWithFlags(&s.up, cudaStreamNonBlocking));
      ONECAT_CUDA_CHECK(cudaStreamCreateWithFlags(&s.down, cudaStreamNonBlocking));
      for (cudaEvent_t* e : {&s.ready, &s.sent, &s.landed}) {
        ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
      }
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&p, flags_, 0));
      s.flags_dev = reinterpret_cast<CUdeviceptr>(p);
    }
    return ONECAT_OK;
  }

  OnecatStatus begin(int32_t rank, const void* send, void* recv, size_t slice_bytes, cudaStream_t stream) override {
    RankState& s = ranks_[rank];
    if (s.open || slice_bytes == 0 || slice_bytes > kMaxSliceBytes) {
      detail::set_last_error("host gather: slice of %zu bytes, %s", slice_bytes,
                             s.open ? "the gather before was not finished" : "outside 1 .. 16 MiB");
      return ONECAT_ERR_INVALID_ARG;
    }
    detail::ScopedDevice sd(s.device);
    ONECAT_CUDA_CHECK(sd.err);
    const StreamMemOps& ops = StreamMemOps::get();
    const auto sent = [&](int32_t r) { return s.flags_dev + flag_offset(r); };
    const auto read = [&](int32_t r) { return s.flags_dev + flag_offset(world_size_ + r); };
    const uint32_t first = s.next_chunk;
    const uint32_t chunks = static_cast<uint32_t>((slice_bytes + chunk_bytes_ - 1) / chunk_bytes_);
    const uint32_t gather = s.gathers + 1u;
    const auto* src = static_cast<const uint8_t*>(send);
    auto* dst = static_cast<uint8_t*>(recv);
    auto size_of = [&](uint32_t k) { return std::min(chunk_bytes_, slice_bytes - k * chunk_bytes_); };

    ONECAT_CUDA_CHECK(cudaEventRecord(s.ready, stream));
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(s.up, s.ready, 0));
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(s.down, s.ready, 0));
    for (int32_t p = 0; p < world_size_; ++p) {
      if (p == rank) continue;
      if (const OnecatStatus st = ops.wait(s.up, read(p), gather - 1u); st != ONECAT_OK) return st;
    }
    for (uint32_t k = 0; k < chunks; ++k) {
      const size_t at = k * chunk_bytes_;
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(s.slice + at, src + at, size_of(k), cudaMemcpyDeviceToHost, s.up));
      if (const OnecatStatus st = ops.write(s.up, sent(rank), first + k); st != ONECAT_OK) return st;
    }
    ONECAT_CUDA_CHECK(cudaEventRecord(s.sent, s.up));

    uint8_t* own = dst + static_cast<size_t>(rank) * slice_bytes;
    if (own != src) ONECAT_CUDA_CHECK(cudaMemcpyAsync(own, src, slice_bytes, cudaMemcpyDeviceToDevice, s.down));
    for (uint32_t k = 0; k < chunks; ++k) {
      const size_t at = k * chunk_bytes_;
      for (int32_t step = 1; step < world_size_; ++step) {
        const int32_t p = (rank + step) % world_size_;
        if (const OnecatStatus st = ops.wait(s.down, sent(p), first + k); st != ONECAT_OK) return st;
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst + static_cast<size_t>(p) * slice_bytes + at, ranks_[p].slice + at,
                                          size_of(k), cudaMemcpyHostToDevice, s.down));
      }
    }
    if (const OnecatStatus st = ops.write(s.down, read(rank), gather); st != ONECAT_OK) return st;
    ONECAT_CUDA_CHECK(cudaEventRecord(s.landed, s.down));
    s.next_chunk = first + chunks;
    s.gathers = gather;
    s.open = true;
    return ONECAT_OK;
  }

  OnecatStatus finish(int32_t rank, cudaStream_t stream) override {
    RankState& s = ranks_[rank];
    if (!s.open) {
      detail::set_last_error("host gather: finish without begin");
      return ONECAT_ERR_INVALID_ARG;
    }
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(stream, s.sent, 0));
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(stream, s.landed, 0));
    s.open = false;
    return ONECAT_OK;
  }

 private:
  static size_t flag_offset(int32_t i) noexcept { return static_cast<size_t>(i) * kHostFlagStride * sizeof(uint32_t); }

  const int32_t world_size_;
  const size_t chunk_bytes_;
  RankState ranks_[kMaxP2PRanks];
  uint32_t* flags_ = nullptr;  // sent[world_size], read[world_size]
};

}  // namespace

std::unique_ptr<HostGather> HostGather::create(const int32_t* device_ids, int32_t world_size, size_t chunk_bytes) {
  if (!StreamMemOps::get().ok()) return nullptr;
  auto impl = std::make_unique<HostGatherImpl>(world_size, chunk_bytes);
  if (impl->init(device_ids) != ONECAT_OK) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return impl;
}

}  // namespace onecat::comm
