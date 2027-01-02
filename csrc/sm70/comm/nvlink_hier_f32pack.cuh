// SPDX-License-Identifier: Apache-2.0
// Packed FP32 wire of the hierarchical TP4 all-reduce (ONECAT_HIER_TP4_F32PACK=1,
// off by default). Pure integer code and size rules, no CUDA calls: shared by the
// kernel, the CPU tests and the GPU harness.
//
// The plain FP32 wire sends one value per 8-byte word (32-bit value + 32-bit tag),
// so a unit of 3 values takes 3 words and half of the link carries tags. Here a
// unit takes 2 words with the FP16 word layout: 48 payload bits + 16-bit tag each,
//   word 0 = b0[31:0]  | b1[15:0] << 32 | tag << 48
//   word 1 = b1[31:16] | b2[31:0] << 16 | tag << 48
// The payload is the raw bit pattern, so every value (NaN payloads, -0, denormals)
// arrives unchanged. Each word carries its own tag, so the two words may land in
// any order. The 16-bit tag needs the re-stamp rule of nvlink_hier_tp4.cu, which
// the kernel already applies to every word layout.
//
// 40,960 payload bytes put 40,960 bytes on the cross-switch link in the plain
// wire; the packed wire reaches that at 61,440. One packed launch may therefore
// carry 61,440 payload bytes: more payload, same burst per link and direction.
#pragma once

#include "comm/nvlink_hier_chunk.cuh"

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define ONECAT_HIER_HD __host__ __device__ __forceinline__
#else
#define ONECAT_HIER_HD inline
#endif

namespace onecat::comm {

inline constexpr size_t kHierPlainArBytes = 40960;    // per launch, FP16 and plain FP32
inline constexpr size_t kHierF32PackArBytes = 61440;  // per launch, packed FP32

ONECAT_HIER_HD uint64_t hier_f32p_w0(uint32_t b0, uint32_t b1, uint32_t tag) {
  return static_cast<uint64_t>(b0) | (static_cast<uint64_t>(b1 & 0xFFFFu) << 32) |
         (static_cast<uint64_t>(tag & 0xFFFFu) << 48);
}

ONECAT_HIER_HD uint64_t hier_f32p_w1(uint32_t b1, uint32_t b2, uint32_t tag) {
  return static_cast<uint64_t>(b1 >> 16) | (static_cast<uint64_t>(b2) << 16) |
         (static_cast<uint64_t>(tag & 0xFFFFu) << 48);
}

ONECAT_HIER_HD void hier_f32p_unpack(uint64_t w0, uint64_t w1, uint32_t (&b)[3]) {
  b[0] = static_cast<uint32_t>(w0);
  b[1] = (static_cast<uint32_t>(w0 >> 32) & 0xFFFFu) | (static_cast<uint32_t>(w1) << 16);
  b[2] = static_cast<uint32_t>(w1 >> 16);
}

// Launch plan of an eligible all-reduce call of `total` bytes: number of back-to-back
// launches (1 = one launch of `total`), 0 when no plan exists. `packed` = FP32 call on
// the packed wire. packed == false gives exactly the plan of the plain path.
inline int32_t hier_ar_plan(size_t total, bool packed, size_t* chunk) noexcept {
  const size_t cap = packed ? kHierF32PackArBytes : kHierPlainArBytes;
  if (total != 0 && total <= cap) {
    if (chunk != nullptr) *chunk = total;
    return 1;
  }
  return hier_chunk_plan(total, cap, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks, chunk);
}

// What the setup makes of ONECAT_HIER_TP4_F32PACK / ONECAT_HIER_TP4_F32PACK_ADD.
struct HierF32PackSwitch {
  bool pack = false;     // packed FP32 wire
  bool add = false;      // all-reduce that adds the FP16 addend itself; needs pack
  bool unknown = false;  // a value that is neither on nor off was given (treated as off)
};

// ONECAT_HIER_TP4_F32PACK: "1"/"on" = on; unset, empty, "0", "off" = off; any other
// value = off. ONECAT_HIER_TP4_F32PACK_ADD follows it when unset or empty and can only
// turn the fused add off.
inline HierF32PackSwitch hier_f32pack_parse(const char* pack, const char* add) noexcept {
  HierF32PackSwitch s;
  const int32_t p = hier_multirow_parse(pack);
  const bool add_unset = add == nullptr || add[0] == '\0';
  const int32_t a = add_unset ? 1 : hier_multirow_parse(add);
  s.pack = p == 1;
  s.add = s.pack && a == 1;
  s.unknown = p < 0 || a < 0;
  return s;
}

}  // namespace onecat::comm
