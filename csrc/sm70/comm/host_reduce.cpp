// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 CPU-assisted prefill AllReduce for GPUs without peer access.
//
// Order of events for chunk `s` (a counter that never restarts):
//   GPU r:  copy partial sum up -> write s to up_flag[r]
//   CPU  :  wait for every up_flag >= s -> add -> write down_flag[s % ring]
//   GPU r:  wait for down_flag[s % ring] >= s -> copy result down
// The GPU side uses stream memory operations, so no kernel spins on an SM.
// A rank overwrites its own upload rows, and the CPU overwrites the shared
// result rows, only after the previous sum of those rows was downloaded.
#include "comm/host_reduce.hpp"

#include <cuda.h>
#include <dlfcn.h>
#include <sched.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "comm/comm_internal.hpp"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace onecat::comm {

namespace {

// Covers 4,096-token chunks at the largest hidden size the kernels take, 8,192.
constexpr size_t kArenaBytes = 64u * 1024u * 1024u;
// A range of rows moves in four chunks within these limits. Large chunks use a
// shared PCIe link better; with several, the way down starts before the way up
// has ended.
constexpr size_t kMinChunkBytes = 128u * 1024u;
constexpr size_t kMaxChunkBytes = 1024u * 1024u;
constexpr uint32_t kRing = 16384u;  // power of two
constexpr uint32_t kMaxOpen = 16u;
constexpr size_t kFlagStride = 16u;  // one cache line per rank's upload flag
constexpr int kSpinsBeforeYield = 4096;
constexpr int kYieldsBeforeSleep = 256;

using StreamValueFn = CUresult (*)(CUstream, CUdeviceptr, cuuint32_t,
                                   unsigned int);

struct StreamMemOps {
  StreamValueFn wait = nullptr;
  StreamValueFn write = nullptr;
};

const StreamMemOps& stream_mem_ops() {
  static const StreamMemOps ops = []() {
    StreamMemOps o;
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h != nullptr) {
      o.wait = reinterpret_cast<StreamValueFn>(
          dlsym(h, "cuStreamWaitValue32_v2"));
      o.write = reinterpret_cast<StreamValueFn>(
          dlsym(h, "cuStreamWriteValue32_v2"));
    }
    return o;
  }();
  return ops;
}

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
__attribute__((target("avx2,f16c"))) inline __m256 load8(const uint16_t* p) {
  return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

__attribute__((target("avx2,f16c"))) inline __m128i round8(__m256 v) {
  return _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

template <int W, bool kRankOrder>
__attribute__((target("avx2,f16c"))) void sum_fp16_avx2(
    const uint16_t* const* in, const uint16_t* res, uint16_t* out, size_t n) {
  for (size_t i = 0; i < n; i += 8) {
    __m256 s;
    if constexpr (W == 2) {
      s = _mm256_add_ps(load8(in[0] + i), load8(in[1] + i));
    } else if constexpr (kRankOrder) {
      s = _mm256_add_ps(load8(in[0] + i), load8(in[1] + i));
      s = _mm256_add_ps(s, load8(in[2] + i));
      s = _mm256_add_ps(s, load8(in[3] + i));
    } else {
      s = _mm256_add_ps(_mm256_add_ps(load8(in[0] + i), load8(in[2] + i)),
                        _mm256_add_ps(load8(in[1] + i), load8(in[3] + i)));
    }
    if (kRankOrder) s = _mm256_cvtph_ps(round8(s));
    if (res != nullptr) s = _mm256_add_ps(s, load8(res + i));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out + i), round8(s));
  }
}
#endif

struct Chunk {
  size_t offset = 0;
  size_t bytes = 0;
  const uint8_t* residual = nullptr;  // arena to add from, or none
  bool rank_order = false;
};

struct RankState {
  int32_t device = -1;
  cudaStream_t up = nullptr;
  cudaStream_t down = nullptr;
  cudaEvent_t ready = nullptr;
  cudaEvent_t landed[kMaxOpen] = {};
  uint32_t opened = 0;
  uint32_t closed = 0;
  uint32_t next_seq = 1;
  uint8_t* upload = nullptr;
  CUdeviceptr up_flag_dev = 0;
  CUdeviceptr down_flags_dev = 0;
};

class HostReduceImpl final : public HostReduce {
 public:
  explicit HostReduceImpl(int32_t world_size)
      : world_size_(world_size),
        sum_{host_sum_fp16(world_size, false), host_sum_fp16(world_size, true)},
        ring_(kRing) {}

  ~HostReduceImpl() override {
    stop_.store(true, std::memory_order_release);
    publish(posted_.load() + 1u);  // wakes the workers that sleep
    for (auto& t : workers_) t.join();
    for (int32_t r = 0; r < world_size_; ++r) {
      RankState& s = ranks_[r];
      detail::ScopedDevice sd(s.device);
      if (s.up) (void)cudaStreamDestroy(s.up);
      if (s.down) (void)cudaStreamDestroy(s.down);
      if (s.ready) (void)cudaEventDestroy(s.ready);
      for (cudaEvent_t e : s.landed) {
        if (e) (void)cudaEventDestroy(e);
      }
      if (s.upload) (void)cudaFreeHost(s.upload);
    }
    if (result_) (void)cudaFreeHost(result_);
    if (residual_) (void)cudaFreeHost(residual_);
    if (up_flags_) (void)cudaFreeHost(up_flags_);
    if (down_flags_) (void)cudaFreeHost(down_flags_);
  }

  OnecatStatus init(const int32_t* device_ids) {
    for (int32_t r = 0; r < world_size_; ++r) ranks_[r].device = device_ids[r];
    detail::ScopedDevice sd0(device_ids[0]);
    ONECAT_CUDA_CHECK(sd0.err);
    const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable;
    auto alloc = [&](auto** out, size_t bytes) -> OnecatStatus {
      void* p = nullptr;
      ONECAT_CUDA_CHECK(cudaHostAlloc(&p, bytes, flags));
      std::memset(p, 0, bytes);
      *out = static_cast<std::remove_pointer_t<decltype(out)>>(p);
      return ONECAT_OK;
    };
    OnecatStatus st = alloc(&result_, kArenaBytes);
    if (st == ONECAT_OK) st = alloc(&residual_, kArenaBytes);
    if (st == ONECAT_OK) {
      st = alloc(&up_flags_, static_cast<size_t>(world_size_) * kFlagStride *
                                 sizeof(uint32_t));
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
      ONECAT_CUDA_CHECK(
          cudaStreamCreateWithFlags(&s.up, cudaStreamNonBlocking));
      ONECAT_CUDA_CHECK(
          cudaStreamCreateWithFlags(&s.down, cudaStreamNonBlocking));
      ONECAT_CUDA_CHECK(
          cudaEventCreateWithFlags(&s.ready, cudaEventDisableTiming));
      for (cudaEvent_t& e : s.landed) {
        ONECAT_CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
      }
      void* p = nullptr;
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(
          &p, up_flags_ + static_cast<size_t>(r) * kFlagStride, 0));
      s.up_flag_dev = reinterpret_cast<CUdeviceptr>(p);
      ONECAT_CUDA_CHECK(cudaHostGetDevicePointer(&p, down_flags_, 0));
      s.down_flags_dev = reinterpret_cast<CUdeviceptr>(p);
    }

    // Up to half of the CPU's threads; they sleep between prefills.
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    uint32_t n = 1;
    while (n < 8u && n * 2u <= hw / 2u) n *= 2u;
    num_workers_ = n;
    workers_.reserve(n);
    for (uint32_t w = 0; w < n; ++w) {
      workers_.emplace_back([this, w]() { work(w); });
    }
    return ONECAT_OK;
  }

  bool fits(int32_t num_tokens, int32_t hidden_size) const noexcept override {
    return num_tokens > 0 && hidden_size > 0 && (hidden_size & 7) == 0 &&
           static_cast<size_t>(num_tokens) * static_cast<size_t>(hidden_size) *
                   sizeof(uint16_t) <=
               kArenaBytes;
  }

  OnecatStatus begin(int32_t rank, const OnecatCommRmsNormDesc& desc,
                     int32_t row_begin, int32_t row_count, bool residual_chained,
                     cudaStream_t stream) override {
    RankState& s = ranks_[rank];
    if (row_begin < 0 || row_count <= 0 ||
        row_begin + row_count > desc.num_tokens ||
        !fits(desc.num_tokens, desc.hidden_size) ||
        s.opened - s.closed >= kMaxOpen) {
      detail::set_last_error(
          "host reduce: invalid rows [%d, +%d) of %d or too many open ranges",
          row_begin, row_count, desc.num_tokens);
      return ONECAT_ERR_INVALID_ARG;
    }
    detail::ScopedDevice sd(s.device);
    ONECAT_CUDA_CHECK(sd.err);

    const size_t row_bytes =
        static_cast<size_t>(desc.hidden_size) * sizeof(uint16_t);
    const size_t chunk_bytes =
        std::clamp(static_cast<size_t>(row_count) * row_bytes / 4u,
                   kMinChunkBytes, kMaxChunkBytes);
    const int32_t chunk_rows =
        static_cast<int32_t>(std::max<size_t>(1u, chunk_bytes / row_bytes));
    const uint32_t seq0 = s.next_seq;
    const uint32_t chunks =
        static_cast<uint32_t>((row_count + chunk_rows - 1) / chunk_rows);
    auto rows_of = [&](uint32_t k, size_t* off, size_t* bytes) {
      const int32_t first = static_cast<int32_t>(k) * chunk_rows;
      *off = static_cast<size_t>(row_begin + first) * row_bytes;
      *bytes = static_cast<size_t>(std::min(chunk_rows, row_count - first)) *
               row_bytes;
    };

    // After a chained AllReduce the residual is what the CPU wrote last time.
    const uint8_t* residual = (desc.residual_inout == nullptr) ? nullptr
                              : residual_chained               ? result_
                                                               : residual_;
    // Token counts that do not divide by the world size take another GPU path,
    // with its own order of additions; follow it so outputs stay the same.
    const bool rank_order = desc.num_tokens % world_size_ != 0;
    if (rank == 0) post(seq0, chunks, residual, rank_order, rows_of);

    const auto* hidden = static_cast<const uint8_t*>(desc.hidden_inout);
    ONECAT_CUDA_CHECK(cudaEventRecord(s.ready, stream));
    ONECAT_CUDA_CHECK(cudaStreamWaitEvent(s.up, s.ready, 0));
    if (residual != nullptr && !residual_chained) {
      // Row r*T/W .. (r+1)*T/W is the part of the residual that every prefill
      // AllReduce path keeps valid on rank r.
      const int64_t t = desc.num_tokens;
      const int32_t lo = std::max<int32_t>(
          row_begin, static_cast<int32_t>(t * rank / world_size_));
      const int32_t hi =
          std::min<int32_t>(row_begin + row_count,
                            static_cast<int32_t>(t * (rank + 1) / world_size_));
      if (lo < hi) {
        const size_t off = static_cast<size_t>(lo) * row_bytes;
        ONECAT_CUDA_CHECK(cudaMemcpyAsync(
            residual_ + off,
            static_cast<const uint8_t*>(desc.residual_inout) + off,
            static_cast<size_t>(hi - lo) * row_bytes, cudaMemcpyDeviceToHost,
            s.up));
      }
    }
    const StreamMemOps& ops = stream_mem_ops();
    for (uint32_t k = 0; k < chunks; ++k) {
      size_t off = 0, bytes = 0;
      rows_of(k, &off, &bytes);
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(s.upload + off, hidden + off, bytes,
                                        cudaMemcpyDeviceToHost, s.up));
      OnecatStatus st = driver_check(
          ops.write(s.up, s.up_flag_dev, seq0 + k,
                    CU_STREAM_WRITE_VALUE_DEFAULT),
          "cuStreamWriteValue32");
      if (st != ONECAT_OK) return st;
    }

    auto* dst = static_cast<uint8_t*>(
        desc.residual_inout ? desc.residual_inout : desc.hidden_inout);
    for (uint32_t k = 0; k < chunks; ++k) {
      size_t off = 0, bytes = 0;
      rows_of(k, &off, &bytes);
      const uint32_t seq = seq0 + k;
      OnecatStatus st = driver_check(
          ops.wait(s.down,
                   s.down_flags_dev + (seq % kRing) * sizeof(uint32_t), seq,
                   CU_STREAM_WAIT_VALUE_GEQ),
          "cuStreamWaitValue32");
      if (st != ONECAT_OK) return st;
      ONECAT_CUDA_CHECK(cudaMemcpyAsync(dst + off, result_ + off, bytes,
                                        cudaMemcpyHostToDevice, s.down));
    }
    ONECAT_CUDA_CHECK(cudaEventRecord(s.landed[s.opened % kMaxOpen], s.down));
    ++s.opened;
    s.next_seq = seq0 + chunks;
    return ONECAT_OK;
  }

  OnecatStatus finish(int32_t rank, cudaStream_t stream) override {
    RankState& s = ranks_[rank];
    if (s.opened == s.closed) {
      detail::set_last_error("host reduce: finish without begin");
      return ONECAT_ERR_INVALID_ARG;
    }
    ONECAT_CUDA_CHECK(
        cudaStreamWaitEvent(stream, s.landed[s.closed % kMaxOpen], 0));
    ++s.closed;
    return ONECAT_OK;
  }

 private:
  static OnecatStatus driver_check(CUresult res, const char* what) {
    if (res == CUDA_SUCCESS) return ONECAT_OK;
    detail::set_last_error("host reduce: %s failed (%d)", what,
                           static_cast<int>(res));
    return ONECAT_ERR_CUDA;
  }

  template <typename RowsOf>
  void post(uint32_t seq0, uint32_t chunks, const uint8_t* residual,
            bool rank_order, const RowsOf& rows_of) {
    for (uint32_t k = 0; k < chunks; ++k) {
      const uint32_t seq = seq0 + k;
      // Wait until the last user of this ring slot is done with it.
      while (!reached(load_flag(&down_flags_[seq % kRing]), seq - kRing)) {
        publish(seq - 1u);
        std::this_thread::yield();
      }
      Chunk& c = ring_[seq % kRing];
      rows_of(k, &c.offset, &c.bytes);
      c.residual = residual;
      c.rank_order = rank_order;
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
    const uint16_t* in[kMaxP2PRanks] = {};
    for (uint32_t seq = (id == 0u) ? num_workers_ : id;; seq += num_workers_) {
      const auto posted = [&]() {
        return reached(posted_.load(std::memory_order_acquire), seq);
      };
      while (!spin_until(posted, kYieldsBeforeSleep)) {
        const uint32_t last = posted_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) return;
        if (!reached(last, seq)) posted_.wait(last);
      }
      const Chunk& c = ring_[seq % kRing];
      auto at = [&](const uint8_t* arena) {
        return reinterpret_cast<const uint16_t*>(arena + c.offset);
      };
      for (int32_t r = 0; r < world_size_; ++r) {
        uint32_t* flag = up_flags_ + static_cast<size_t>(r) * kFlagStride;
        const auto landed = [&]() { return reached(load_flag(flag), seq); };
        if (!spin_until(landed, 0)) return;
        in[r] = at(ranks_[r].upload);
      }
      sum_[c.rank_order](in, c.residual ? at(c.residual) : nullptr,
                         reinterpret_cast<uint16_t*>(result_ + c.offset),
                         c.bytes / sizeof(uint16_t));
      std::atomic_ref<uint32_t>(down_flags_[seq % kRing])
          .store(seq, std::memory_order_release);
    }
  }

  const int32_t world_size_;
  const HostSumFn sum_[2];  // indexed by Chunk::rank_order
  RankState ranks_[kMaxP2PRanks];
  uint8_t* result_ = nullptr;    // shared: every rank downloads the same rows
  uint8_t* residual_ = nullptr;  // each rank uploads the residual rows it owns
  uint32_t* up_flags_ = nullptr;
  uint32_t* down_flags_ = nullptr;

  std::vector<Chunk> ring_;
  std::atomic<uint32_t> posted_{0};
  std::atomic<bool> stop_{false};
  uint32_t num_workers_ = 1;
  std::vector<std::thread> workers_;
};

}  // namespace

HostReduceMode host_reduce_mode() noexcept {
  const char* v = std::getenv("ONECAT_HOST_REDUCE");
  if (v == nullptr || v[0] == '\0' || std::strcmp(v, "auto") == 0) {
    return HostReduceMode::AUTO;
  }
  return (v[0] == '0') ? HostReduceMode::OFF : HostReduceMode::ON;
}

HostSumFn host_sum_fp16(int32_t world_size, bool rank_order) noexcept {
#if defined(__x86_64__)
  if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("f16c")) {
    if (world_size == 2) {
      return rank_order ? &sum_fp16_avx2<2, true> : &sum_fp16_avx2<2, false>;
    }
    if (world_size == 4) {
      return rank_order ? &sum_fp16_avx2<4, true> : &sum_fp16_avx2<4, false>;
    }
  }
#endif
  (void)world_size;
  (void)rank_order;
  return nullptr;
}

std::unique_ptr<HostReduce> HostReduce::create(const int32_t* device_ids,
                                               int32_t world_size) {
  const StreamMemOps& ops = stream_mem_ops();
  if (host_sum_fp16(world_size, false) == nullptr || ops.wait == nullptr ||
      ops.write == nullptr) {
    return nullptr;
  }
  auto impl = std::make_unique<HostReduceImpl>(world_size);
  if (impl->init(device_ids) != ONECAT_OK) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return impl;
}

}  // namespace onecat::comm
