// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-row-kernel — CPU check of the row-count routing of FP16 GEMMs (no GPU).
//  1. Switch off: the route equals the rule it replaced, for every m 1..64 and a grid of (n, k, output type).
//  2. Switch on: only FP32 [512, K >= 1024] products of 5..8 rows change, from cuBLAS to the GEMV family,
//     so the compressor takes one family at 2..8 rows.
#include "kernels/gemm/fp16_rows_route.h"

#include <cstdio>

using onecat::sm70::fp16_detail::fp16_use_skinny_gemv;

namespace {
bool old_rule(int m, int n, int k) { return m <= 8 && (m <= 4 || n < 256 || n > 4096 || k < 1024); }
}  // namespace

int main() {
  const int ns[] = {1, 8, 16, 32, 128, 192, 255, 256, 384, 496, 512, 528, 1024, 4096, 4097, 32320};
  const int ks[] = {64, 512, 1023, 1024, 1280, 5120, 20480};
  int bad = 0, changed = 0;
  for (int m = 1; m <= 64; ++m) {
    for (int n : ns) {
      for (int k : ks) {
        for (int f32 = 0; f32 < 2; ++f32) {
          const bool was = old_rule(m, n, k);
          const bool off = fp16_use_skinny_gemv(m, n, k, f32 != 0, false);
          const bool on = fp16_use_skinny_gemv(m, n, k, f32 != 0, true);
          const bool target = m >= 5 && m <= 8 && n == 512 && k >= 1024 && f32 == 1;
          if (off != was || on != (was || target)) {
            std::printf("BAD m=%d n=%d k=%d fp32=%d was=%d off=%d on=%d\n", m, n, k, f32, was, off, on);
            ++bad;
          }
          changed += on != off;
        }
      }
    }
  }
  for (int m = 2; m <= 8; ++m) bad += !fp16_use_skinny_gemv(m, 512, 5120, true, true);
  bad += fp16_use_skinny_gemv(5, 512, 5120, true, false);  // the switch is needed
  bad += changed != 4 * 4;                                 // 4 row counts x 4 values of k >= 1024
  std::printf("test_fp16_rows_route: %s (%d changed routes)\n", bad == 0 ? "PASS" : "FAIL", changed);
  return bad == 0 ? 0 : 1;
}
