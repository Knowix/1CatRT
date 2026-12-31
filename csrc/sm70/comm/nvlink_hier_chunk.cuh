// SPDX-License-Identifier: Apache-2.0
// Multi-row chunk plan for the switch-aware TP4 collectives (hierarchical
// all-reduce and pair-first all_gather / all_to_all). Pure host code, no CUDA:
// shared by the library, the CPU tests and the GPU harnesses.
//
// A decode / verify step with T rows (T = 2..8) makes every per-step
// collective T times larger than at T = 1, so most calls exceed the per-call
// caps that the GPU gates tested (all-reduce 40,960 payload bytes, gather
// 20,480 bytes per rank slice). With ONECAT_HIER_MULTIROW=on such a call is
// cut into n balanced chunks, each an ordinary in-cap call of the unchanged
// kernel, issued back to back on the caller's stream. No launch ever moves
// more than one in-cap call does; above the multi-row ceiling the call stays
// on the flat path (prefill).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace onecat::comm {

// Chunk lengths are multiples of 16 bytes, so every chunk pointer keeps the
// alignment of the base pointer (FP16 / FP32 elements, 16-byte vector loads).
inline constexpr size_t kHierChunkAlign = 16;

// Ceilings of the multi-row path (8 decode rows of DeepSeek V4.1 TP4):
// all-reduce: 8 x 5,120 FP32 = 163,840 bytes = 4 calls of 40,960;
// gather: 8 x 16,448 (O+LSE all_to_all slot) = 131,584 bytes/slice = 7 calls of <= 20,480.
inline constexpr size_t kHierArMultiRowMaxBytes = 163840;
inline constexpr int32_t kHierArMultiRowMaxChunks = 4;
inline constexpr size_t kHgMultiRowMaxSliceBytes = 131584;
inline constexpr int32_t kHgMultiRowMaxChunks = 7;

// Plan for `total` bytes with per-call cap `cap` (a multiple of 16): returns
// the number of chunks n >= 2 and writes the chunk length (all chunks but the
// last; the last one is total - (n - 1) * chunk, > 0). Returns 0 when the call
// fits one call (total <= cap), exceeds `ceiling`, or would need more than
// `max_chunks` chunks. A pure function of its arguments, so all 4 ranks make
// the same plan.
inline int32_t hier_chunk_plan(size_t total, size_t cap, size_t ceiling, int32_t max_chunks,
                               size_t* chunk) noexcept {
  if (cap == 0 || cap % kHierChunkAlign != 0 || total <= cap || total > ceiling) return 0;
  const size_t n = (total + cap - 1) / cap;
  if (n < 2 || n > static_cast<size_t>(max_chunks)) return 0;
  size_t c = (total + n - 1) / n;
  c = (c + kHierChunkAlign - 1) / kHierChunkAlign * kHierChunkAlign;
  if (c > cap || (n - 1) * c >= total) return 0;
  if (chunk != nullptr) *chunk = c;
  return static_cast<int32_t>(n);
}

// Length of chunk i (0-based) of a plan.
inline size_t hier_chunk_len(size_t total, size_t chunk, int32_t n, int32_t i) noexcept {
  return (i + 1 < n) ? chunk : total - static_cast<size_t>(n - 1) * chunk;
}

// ONECAT_HIER_MULTIROW value: 1 = on ("on", "1"), 0 = off (unset, empty, "0",
// "off"), -1 = unknown value (treated as off; the setup says so).
inline int32_t hier_multirow_parse(const char* v) noexcept {
  if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) {
    return 0;
  }
  if (std::strcmp(v, "on") == 0 || std::strcmp(v, "1") == 0) return 1;
  return -1;
}


// ---- ONECAT_HIER_BIGCHUNK (option 2, auditor CHECKPOINT-12; off by default) ----
// Multi-row calls run as fewer, larger launches: the per-launch cap of the
// multi-row plan becomes `big` x the CP-10 cap (all-reduce 40,960 -> 81,920 /
// 163,840 B, gather slice 20,480 -> 40,960 / 81,920 B). Single-row calls, the
// multi-row eligibility rule and the ceilings are unchanged; with the switch
// off (factor 1) every plan below is exactly the CP-10 plan of ed27662dd.
inline constexpr int32_t kHierBigMax = 4;

// Factor: 1 = off (unset, empty, "0", "off"), 2 = "x2", 4 = "x4"; -1 = unknown
// value (treated as off; the setup says so). "max" is not ruled in.
inline int32_t hier_bigchunk_parse(const char* v) noexcept {
  if (v == nullptr || v[0] == '\0' || std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0) {
    return 1;
  }
  if (std::strcmp(v, "x2") == 0) return 2;
  if (std::strcmp(v, "x4") == 0) return 4;
  return -1;
}

// Launch plan of one multi-row call of `total` bytes: returns the number of
// launches n and writes the length of every launch but the last (the last is
// total - (n - 1) * chunk). big == 1: exactly hier_chunk_plan(total, cap, ...).
// big == 2 or 4: one launch when cap < total <= big * cap, else hier_chunk_plan
// with the cap big * cap. 0 = no plan (total <= cap: a single in-cap call;
// total above the ceiling or more than max_chunks launches: flat; other big).
inline int32_t hier_bigchunk_plan(size_t total, size_t cap, int32_t big, size_t ceiling,
                                  int32_t max_chunks, size_t* chunk) noexcept {
  if (big <= 1) return hier_chunk_plan(total, cap, ceiling, max_chunks, chunk);
  if ((big != 2 && big != kHierBigMax) || total <= cap || total > ceiling) return 0;
  const size_t bcap = cap * static_cast<size_t>(big);
  if (total <= bcap) {
    if (chunk != nullptr) *chunk = total;
    return 1;
  }
  return hier_chunk_plan(total, bcap, ceiling, max_chunks, chunk);
}

// Grid sizes (blocks of 128 threads) of one launch, as computed by the
// launchers (nvlink_hier_tp4.cu hier_ar_launch, nvlink_hier_gather.cu
// hg_launch_one).
inline int32_t hier_ar_grid_blocks(size_t count) noexcept {
  const size_t nunits = (count + 2u) / 3u;
  const size_t npairs = ((nunits + 31u) / 32u + 1u) / 2u;
  return static_cast<int32_t>((npairs * 32u + 127u) / 128u);
}
inline int32_t hier_gather_grid_blocks(size_t len) noexcept {
  const size_t nunits = (len / 2u + 2u) / 3u;
  return static_cast<int32_t>((nunits + 127u) / 128u);
}

// Re-stamp launches among the block-0 counter values [a, b): both kernels refresh
// every slot of their grid when (counter & 0x3FFE) == 0, i.e. counter values 0 and 1
// mod 16,384 (kHierStampMask / kHgStampMask). Harness reporting only.
inline long long hier_restamp_count(long long a, long long b) noexcept {
  auto upto = [](long long n) {
    return (n / 16384) * 2 + (n % 16384 < 2 ? n % 16384 : 2);
  };
  return b > a ? upto(b) - upto(a) : 0;
}

}  // namespace onecat::comm
