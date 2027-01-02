// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 CPU-assisted AllReduce for prefill-sized calls on GPUs without peer access.
//
// Order of events for chunk `s` (a counter that never restarts):
//   GPU r:  copy its values up -> write s to up_flag[r]
//   CPU  :  wait for every up_flag >= s -> add -> write down_flag[s % ring]
//   GPU r:  wait for down_flag[s % ring] >= s -> copy the sum down
// The GPU side uses stream memory operations, so no kernel spins on an SM.
// Every rank has kSlots upload slots and the group kSlots result slots; passes take them in turn. A rank
// uploads into a slot only after it downloaded everything of the pass that had the slot before, and the CPU
// writes a chunk of a result slot only after every rank uploaded the new values of that chunk. So a slot can
// be used again by every kSlots-th pass, and a pass uploads while the one before it still downloads.
#include "comm/host_reduce.hpp"

#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include "comm/comm_internal.hpp"
#include "comm/host_stream_ops.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace onecat::comm {

namespace {

// One pass holds 819 rows of 5,120 FP16 values; longer calls take several passes.
constexpr size_t kSlotBytes = 8u * 1024u * 1024u;
constexpr int32_t kSlots = 2;
constexpr size_t kArenaBytes = kSlotBytes * kSlots;
constexpr uint32_t kRing = 4096u;    // power of two, more chunks than can be open at once
constexpr unsigned kMaxWorkers = 4u;
constexpr int kSpinsBeforeYield = 4096;
constexpr int kYieldsBeforeSleep = 256;

inline bool reached(uint32_t have, uint32_t want) noexcept {
  return static_cast<int32_t>(have - want) >= 0;
}

inline uint32_t load_flag(uint32_t* p) noexcept {
  return std::atomic_ref<uint32_t>(*p).load(std::memory_order_acquire);
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__)
  _mm_pause();
#endif
}

#if defined(__x86_64__)
__attribute__((target("avx2,f16c"))) inline __m256 load8h(const void* p, size_t i) {
  return _mm256_cvtph_ps(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(p) + i)));
}

template <int W>
__attribute__((target("avx2,f16c"))) void sum_fp16_avx2(const void* const* in, void* out, size_t n) {
  for (size_t i = 0; i < n; i += 8) {
    __m256 s = load8h(in[0], i);
    for (int r = 1; r < W; ++r) s = _mm256_add_ps(s, load8h(in[r], i));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(static_cast<uint16_t*>(out) + i),
                     _mm256_cvtps_ph(s, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
  }
}

template <int W>
__attribute__((target("avx2,f16c"))) void sum_fp32_avx2(const void* const* in, void* out, size_t n) {
  for (size_t i = 0; i < n; i += 8) {
    __m256 s = _mm256_setzero_ps();  // turns a sum of -0 into +0, as the kernel does
    for (int r = 0; r < W; ++r) s = _mm256_add_ps(s, _mm256_loadu_ps(static_cast<const float*>(in[r]) + i));
    _mm256_storeu_ps(static_cast<float*>(out) + i, s);
  }
}
#endif

struct Chunk {
  size_t offset = 0;  // in the arenas
  size_t count = 0;
  size_t elem_bytes = 0;
  HostSumFn sum = nullptr;
};

struct RankState {
  int32_t device = -1;
  cudaStream_t up = nullptr;
  cudaStream_t down = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t landed[kSlots] = {};
  int32_t next_slot = 0;
  uint32_t next_seq = 1;
  uint64_t calls = 0;
  uint8_t* upload = nullptr;
  CUdeviceptr up_flag_dev = 0;
  CUdeviceptr down_flags_dev = 0;
};

class HostReduceImpl final : public HostReduce {
 public:
  HostReduceImpl(int32_t world_size, size_t chunk_bytes)
      : world_size_(world_size), chunk_bytes_(chunk_bytes), ring_(kRing) {}

  ~HostReduceImpl() override {
    stop_.store(true, std::memory_order_release);
    publish(posted_.load() + 1u);  // wakes the workers that sleep
    for (auto& t : workers_) t.join();
    // A call that failed on one rank leaves the others waiting for its chunks: let their streams go.
    if (down_flags_ != nullptr) {
      for (uint32_t i = 0; i < kRing; ++i) store_host_flag(&down_flags_[i], posted_.load() + kRing);
    }
    for (int32_t r = 0; r < world_size_; ++r) {
      RankState& s = ranks_[r];
      detail::ScopedDevice sd(s.device);
      for (cudaStream_t q : {s.up, s.down}) {
        if (q == nullptr) continue;
        (void)cudaStreamSynchronize(q);
        (void)cudaStreamDestroy(q);
      }
      if (s.ready) (void)cudaEventDestroy(s.ready);
      for (cudaEvent_t e : s.landed) {
        if (e) (void)cudaEventDestroy(e);
      }
      if (s.upload) (void)cudaFreeHost(s.upload);
    }
    if (result_) (void)cudaFreeHost(result_);
    if (up_flags_) (void)cudaFreeHost(up_flags_);
    if (down_flags_) (void)cudaFreeHost(down_flags_);
  }

  OnecatStatus init(const int32_t* device_ids) {
    for (int32_t r = 0; r < world_size_; ++r) ranks_[r].device = device_ids[r];
    detail::ScopedDevice sd0(device_ids[0]);
    ONECAT_CUDA_CHECK(sd0.err);
    auto alloc = [&](auto** out, size_t bytes) -> OnecatStatus {
      void* p = nullptr;
      ONECAT_CUDA_CHECK(cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
      std::memset(p, 0, bytes);
      *out = static_cast<std::remove_pointer_t<decltype(out)>>(p);
      return ONECAT_OK;
    };
    OnecatStatus st = alloc(&result_, kArenaBytes);
    if (st == ONECAT_OK) {
      st = alloc(&up_flags_, static_cast<size_t>(world_size_) * kHostFlagStride * sizeof(uint32_t));
    }
    if (st == ONECAT_OK) st = alloc(&down_flags_, kRing * sizeof(uint32_t));
    for (int32_t r = 0; st == ONECAT_OK && r < world_size_; ++r) {
      st = alloc(&ranks_[r].upload, kArenaBytes);
    }
    if (st != ONECAT_OK) return st;

    for (int32_t r = 0; r < world_size_; ++r) {
      RankState& s = ranks_[r];
      detail::ScopedDevice sd(s.device);
      ONECAT_CUDA_CHECK(sd.err);
      ONECAT_CUDA_CHECK(cudaStreamCreateWithFlags(&s.up, cudaStreamNonBlocking));
      ONECAT_CUDA_CHECK(cudaStreamCreateWithFlags(&s.down, cudaStreamNonBlocking));
      ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
      for (cudaEvent_t& e : s.landed) ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      void* p = nullptr;
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&p, up_flags_ + static_cast<size_t>(r) * kHostFlagStride, 0));
      s.up_flag_dev = reinterpret_cast<CUdeviceptr>(p);
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&p, down_flags_, 0));
      s.down_flags_dev = reinterpret_cast<CUdeviceptr>(p);
    }

    // At most a quarter of the CPU's threads; they sleep between prefills.
    num_workers_ = std::clamp(std::thread::hardware_concurrency() / 4u, 1u, kMaxWorkers);
    workers_.reserve(num_workers_);
    for (uint32_t w = 0; w < num_workers_; ++w) {
      workers_.emplace_back([this, w]() { work(w); });
    }
    return ONECAT_OK;
  }

  OnecatStatus begin(int32_t rank, const void* send, void* recv, size_t count, OnecatDtype dtype,
                     cudaStream_t stream, int32_t* slot) override {
    const HostSumFn sum = host_sum(world_size_, dtype);
    if (sum == nullptr || count == 0 || (count & 7u) != 0) {
      detail::set_last_error("host reduce: unsupported call (count %zu, dtype %d)", count,
                             static_cast<int>(dtype));
      return ONECAT_ERR_INVALID_ARG;
    }
    RankState& s = ranks_[rank];
    detail::ScopedDevice sd(s.device);
    ONECAT_CUDA_CHECK(sd.err);
    const size_t elem = dtype_element_bytes(dtype);
    const size_t pass = kSlotBytes / elem;
    ONECAT_CUDA_CHECK(cudaEventRecord(s.ready, stream));
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(s.up, s.ready, 0));
    for (size_t done = 0; done < count; done += pass) {
      *slot = s.next_slot;
      const OnecatStatus st = one_pass(s, rank, static_cast<const uint8_t*>(send) + done * elem,
                                       static_cast<uint8_t*>(recv) + done * elem,
                                       std::min(pass, count - done), elem, sum);
      if (st != ONECAT_OK) return st;
    }
    ++s.calls;
    return ONECAT_OK;
  }

  // A slot that a later pass took again is waited for with that pass: later than needed, never too early,
  // because the download stream runs in order.
  OnecatStatus finish(int32_t rank, int32_t slot, cudaStream_t stream) override {
    if (slot < 0 || slot >= kSlots) {
      detail::set_last_error("host reduce: no slot %d", slot);
      return ONECAT_ERR_INVALID_ARG;
    }
    RankState& s = ranks_[rank];
    detail::ScopedDevice sd(s.device);
    ONECAT_CUDA_CHECK(sd.err);
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(stream, s.landed[slot], 0));
    return ONECAT_OK;
  }

  uint64_t calls(int32_t rank) const noexcept override { return ranks_[rank].calls; }

 private:
  OnecatStatus one_pass(RankState& s, int32_t rank, const uint8_t* src, uint8_t* dst, size_t count,
                        size_t elem, HostSumFn sum) {
    const size_t per_chunk = chunk_bytes_ / elem;
    const uint32_t seq0 = s.next_seq;
    const uint32_t chunks = static_cast<uint32_t>((count + per_chunk - 1) / per_chunk);
    const cudaEvent_t landed = s.landed[s.next_slot];
    const size_t base = static_cast<size_t>(s.next_slot) * kSlotBytes;
    auto chunk = [&](uint32_t k) {
      const size_t first = static_cast<size_t>(k) * per_chunk;
      return Chunk{base + first * elem, std::min(per_chunk, count - first), elem, sum};
    };
    if (rank == 0) post(seq0, chunks, chunk);

    const StreamMemOps& ops = StreamMemOps::get();
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(s.up, landed, 0));  // the slot is free again
    for (uint32_t k = 0; k < chunks; ++k) {
      const Chunk c = chunk(k);
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(s.upload + c.offset, src + (c.offset - base), c.count * elem,
                                        cudaMemcpyDeviceToHost, s.up));
      if (const OnecatStatus st = ops.write(s.up, s.up_flag_dev, seq0 + k); st != ONECAT_OK) return st;
    }
    for (uint32_t k = 0; k < chunks; ++k) {
      const Chunk c = chunk(k);
      const uint32_t seq = seq0 + k;
      const OnecatStatus st = ops.wait(s.down, s.down_flags_dev + (seq % kRing) * sizeof(uint32_t), seq);
      if (st != ONECAT_OK) return st;
      ONECAT_CUDA_CHECK(
          cudaMemcpyAsync(dst + (c.offset - base), result_ + c.offset, c.count * elem, cudaMemcpyHostToDevice,
                          s.down));
    }
    ONECAT_CUDA_CHECK(cudaEventRecord(landed, s.down));
    s.next_seq = seq0 + chunks;
    s.next_slot = (s.next_slot + 1) % kSlots;
    return ONECAT_OK;
  }

  template <typename ChunkOf>
  void post(uint32_t seq0, uint32_t chunks, const ChunkOf& chunk) {
    for (uint32_t k = 0; k < chunks; ++k) {
      const uint32_t seq = seq0 + k;
      // Wait until the last user of this ring slot is done with it.
      while (!reached(load_flag(&down_flags_[seq % kRing]), seq - kRing)) {
        publish(seq - 1u);
        std::this_thread::yield();
      }
      ring_[seq % kRing] = chunk(k);
    }
    publish(seq0 + chunks - 1u);
  }

  void publish(uint32_t seq) {
    posted_.store(seq, std::memory_order_release);
    posted_.notify_all();
  }

  // Spins, then yields, until `ready()`; false when the group is being destroyed
  // or, with `max_yields`, when it took too long.
  template <typename Ready>
  bool spin_until(const Ready& ready, int max_yields) {
    for (int yields = 0; max_yields == 0 || yields < max_yields; ++yields) {
      for (int i = 0; i < kSpinsBeforeYield; ++i) {
        if (stop_.load(std::memory_order_acquire)) return false;
        if (ready()) return true;
        cpu_relax();
      }
      sched_yield();
    }
    return false;
  }

  // The workers take turns at the chunks.
  void work(uint32_t id) {
    const void* in[kMaxP2PRanks] = {};
    for (uint32_t seq = (id == 0u) ? num_workers_ : id;; seq += num_workers_) {
      const auto posted = [&]() { return reached(posted_.load(std::memory_order_acquire), seq); };
      while (!spin_until(posted, kYieldsBeforeSleep)) {
        const uint32_t last = posted_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        if (!reached(last, seq)) posted_.wait(last);
      }
      const Chunk c = ring_[seq % kRing];
      for (int32_t r = 0; r < world_size_; ++r) {
        uint32_t* flag = up_flags_ + static_cast<size_t>(r) * kHostFlagStride;
        if (!spin_until([&]() { return reached(load_flag(flag), seq); }, 0)) return;
        in[r] = ranks_[r].upload + c.offset;
      }
      c.sum(in, result_ + c.offset, c.count);
      store_host_flag(&down_flags_[seq % kRing], seq);
    }
  }

  const int32_t world_size_;
  const size_t chunk_bytes_;
  RankState ranks_[kMaxP2PRanks];
  uint8_t* result_ = nullptr;  // shared: every rank downloads the same sum
  uint32_t* up_flags_ = nullptr;
  uint32_t* down_flags_ = nullptr;

  std::vector<Chunk> ring_;
  std::atomic<uint32_t> posted_{0};
  std::atomic<bool> stop_{false};
  uint32_t num_workers_ = 1;
  std::vector<std::thread> workers_;
};

}  // namespace

HostSumFn host_sum(int32_t world_size, OnecatDtype dtype) noexcept {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
    if (dtype == ONECAT_DTYPE_FP16) {
      if (world_size == 2) return &sum_fp16_avx2<2>;
      if (world_size == 4) return &sum_fp16_avx2<4>;
    } else if (dtype == ONECAT_DTYPE_FP32) {
      if (world_size == 2) return &sum_fp32_avx2<2>;
      if (world_size == 4) return &sum_fp32_avx2<4>;
    }
  }
#endif
  (void)world_size;
  (void)dtype;
  return nullptr;
}

std::unique_ptr<HostReduce> HostReduce::create(const int32_t* device_ids, int32_t world_size,
                                               size_t chunk_bytes) {
  if (host_sum(world_size, ONECAT_DTYPE_FP16) == nullptr || !StreamMemOps::get().ok()) {
    return nullptr;
  }
  auto impl = std::make_unique<HostReduceImpl>(world_size, chunk_bytes);
  if (impl->init(device_ids) != ONECAT_OK) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return impl;
}

}  // namespace onecat::comm
