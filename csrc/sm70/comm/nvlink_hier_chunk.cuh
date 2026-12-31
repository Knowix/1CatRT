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

}  // namespace onecat::comm
