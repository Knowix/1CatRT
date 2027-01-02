// SPDX-License-Identifier: Apache-2.0
//
// 1CatRT V2 — internal launcher of the decode2 rows GEMM (moe_exl3_rows2.cu), used by the grouped
// EXL3 prefill path in moe_exl3.cu when ONECAT_MOE_EXL3_GROUPED_DECODE2 is set.
#pragma once

#include "onecat/types.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace onecat::sm70::exl3_rows2 {

// One projection: y = x @ What[e] for every compact row of every local expert e.
struct Proj {
  const uint32_t* trellis;
  const int64_t* offs;  // [E] word offset of each expert
  const int32_t* k2;    // [E] half-bit rate (unused when Args::uniform_k2 != 0)
  const half* x;        // [rows, k], pair-permuted per 16-element k-tile (perm_elem)
  float* y;             // [ksplit, rows, n], natural order
};

struct Args {
  Proj a, b;             // b used for blockIdx.y >= ne (second projection)
  const int32_t* offs;   // [ne + 1] first compact row of each local expert
  int32_t ne;            // local experts
  int32_t k, n, ksplit, uniform_k2;
  int64_t split_stride;  // rows * n
};

// Groups of 8 rows that one decode of a tile serves: 2 or 4 (0 = default). Same bits for every value.
constexpr int kDefaultGroups = 4;

OnecatStatus launch(const Args& g, int groups, bool two, cudaStream_t stream);

}  // namespace onecat::sm70::exl3_rows2
