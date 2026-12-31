// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-row-kernel — which FP16 GEMMs with 1..8 rows take the skinny GEMV family.
// Pure host code, no CUDA (tests/test_fp16_rows_route.cpp).
#pragma once

#include <cstdint>

namespace onecat::sm70::fp16_detail {

// The ratio-2 compressor products of DeepSeek-V4.1 (wkv / wgate): [rows, H] x [512, H] with FP32 output.
constexpr bool fp16_is_compressor_shape(int32_t n, int32_t k, bool out_fp32) {
  return out_fp32 && n == 512 && k >= 1024;
}

// true: skinny GEMV family (1 / 2..4 / 5..8 row templates, same per-row arithmetic from 2 rows on).
// false: cuBLAS. `comp_rows8` (ONECAT_DSV41_COMP_ROWS8) keeps the compressor products of 5..8 rows in the
// GEMV family, so that a verify round gives a row the same bits at 2 to 8 rows.
constexpr bool fp16_use_skinny_gemv(int32_t m, int32_t n, int32_t k, bool out_fp32, bool comp_rows8) {
  return m <= 8 && (m <= 4 || n < 256 || n > 4096 || k < 1024 ||
                    (comp_rows8 && fp16_is_compressor_shape(n, k, out_fp32)));
}

}  // namespace onecat::sm70::fp16_detail
