// SPDX-License-Identifier: Apache-2.0
// Host-only dispatch decisions of the FP8-QPN8 prefill GEMM paths, written as pure
// functions of the *dispatch rows*. Shared by the launchers (dense_tiled_hmma.cuh,
// dense_linear_unified.cu, fp8_gemm_prefill.cu, cublaslt_nn_cache.cuh) and the CPU
// CTest tests/test_gemm_dispatch_plan.cpp.
//
// Why: a prefill micro-batch (a row range of a step, ONECAT_PREFILL_OVERLAP) must
// make every kernel / tile / split-K choice its whole step makes, or its rows get
// another FP32 summation order. Descriptors carry `plan_m` (the step's rows, 0 =
// off); every choice below takes gemm_dispatch_rows(m, plan_m), while grids and
// extents keep the real m. No CUDA types, no env lookups.
#pragma once

#include <cstddef>
#include <cstdint>

namespace onecat::sm70::dense_detail {

// plan_m is valid when 0 (off) or >= m (a plan never shrinks the workspace need).
inline constexpr bool gemm_plan_m_valid(int32_t m, int32_t plan_m) noexcept {
  return plan_m == 0 || plan_m >= m;
}

// Rows every dispatch choice uses: plan_m when it exceeds m, else m.
inline constexpr int32_t gemm_dispatch_rows(int32_t m, int32_t plan_m) noexcept {
  return plan_m > m ? plan_m : m;
}

// True when a launch of m rows is planned as a larger step (plan_m > m).
inline constexpr bool gemm_is_planned(int32_t m, int32_t plan_m) noexcept {
  return plan_m > m;
}

inline constexpr int32_t gemm_plan_ceil_div(int32_t a, int32_t b) noexcept {
  return (a + b - 1) / b;
}

// Optimal BM selection for zero-padding on key decode/spec batches:
//   M <= 64             -> BM = 64 (gy=1, 0% pad at C=8 DFlash2-7 M=64!)
//   65..80 or 129..160  -> BM = 80 (gy=1/2, 0% pad at C=16/32 MTP-4 M=80,160!)
//   81..128 or >= 161   -> BM = 64 (gy=2/3/4, 0% pad at M=128,192,256,512!)
inline int select_tiled_bm(int32_t m) noexcept {
  if ((m > 64 && m <= 80) || (m > 128 && m <= 160)) return 80;
  return 64;
}

// Body of select_tiled_splitk without the workspace pointer check (ws_usable =
// workspace non-null and 16-byte aligned). `m` here is the dispatch rows.
inline int tiled_splitk_core(int32_t gx, int32_t gy, int32_t m,
                             int32_t n_partials, int32_t k, bool direct_push,
                             bool ws_usable, size_t workspace_bytes) noexcept {
  if (!ws_usable) {
    return 1;
  }
  const int32_t base_ctas = gx * gy;
  const int32_t num_k64 = k >> 6;
  if (direct_push && base_ctas >= 80) {
    return 1;
  }
  int sk = 1;
  if (direct_push) {
    if (base_ctas <= 40 && num_k64 >= 32) {
      sk = 4;
    } else if (base_ctas <= 40 && num_k64 >= 16) {
      sk = 2;
    }
  } else {
    if (base_ctas <= 20 && num_k64 >= 32) {
      sk = 8;
    } else if (base_ctas <= 40 && num_k64 >= 16) {
      sk = 4;
    } else if (base_ctas <= 80 && num_k64 >= 16) {
      sk = 2;
    } else if (base_ctas <= 40 && num_k64 >= 8) {
      sk = 2;
    }
  }
  while (sk > 1) {
    const size_t need = static_cast<size_t>(sk) * static_cast<size_t>(m) *
                        static_cast<size_t>(n_partials) * sizeof(float);
    if (need <= workspace_bytes) break;
    sk >>= 1;
  }
  return sk;
}

// Tile height and split-K of dense_tiled_hmma for `dm` dispatch rows. The grid's
// y extent is ceil(m / bm) with the real m; bm and sk come from dm only.
struct TiledHmmaPlan {
  int bm;
  int sk;
};

inline TiledHmmaPlan tiled_hmma_plan(int32_t dm, int32_t n_out, int32_t k,
                                     bool fuse_silu_mul, bool direct_push,
                                     bool bm80_supported, bool ws_usable,
                                     size_t workspace_bytes) noexcept {
  const int bm = bm80_supported ? select_tiled_bm(dm) : 64;
  const int32_t gx = fuse_silu_mul ? gemm_plan_ceil_div(n_out, 64)
                                   : gemm_plan_ceil_div(n_out, 128);
  const int32_t gy = gemm_plan_ceil_div(dm, bm);
  const int32_t n_part = fuse_silu_mul ? (n_out * 2) : n_out;
  const int sk = tiled_splitk_core(gx, gy, dm, n_part, k, direct_push,
                                   ws_usable, workspace_bytes);
  return TiledHmmaPlan{bm, sk};
}

// launch_fp8_qpn8_dense routing for `dm` dispatch rows.
enum class Fp8DenseRoute : int { kSmallM = 0, kTiled = 1, kUnsupported = 2 };

inline Fp8DenseRoute fp8_qpn8_dense_route(int32_t dm, int32_t n_out, int32_t k,
                                          int32_t bk, bool a_fp16_aligned16,
                                          bool fuse_silu_mul,
                                          int32_t n_ba) noexcept {
  const bool bk_pow2 = ((bk & (bk - 1)) == 0);
  const bool tiled_eligible = (dm >= 17 && dm <= 512 && a_fp16_aligned16 &&
                               bk_pow2 && (k % 64) == 0);
  // Route small/L2-hot weights (<= 4 MiB or N < 1024) at M <= 48 and medium
  // weights at M <= 32 to small-M direct coop_batch; route large weights
  // (> 4 MiB, N >= 1024) at M >= 33 (or deep K > 8192 at M >= 17) to
  // SMEM-staged dense_tiled_hmma.
  const bool prefer_tiled_mid_m =
      tiled_eligible && !fuse_silu_mul && n_ba <= 0 && n_out >= 1024 &&
      ((dm >= 33 &&
        static_cast<size_t>(n_out) * static_cast<size_t>(k) >= (4u << 20)) ||
       (dm >= 17 && k > 8192));
  if (dm <= 16 || (dm <= 48 && !prefer_tiled_mid_m)) {
    return Fp8DenseRoute::kSmallM;
  }
  return tiled_eligible ? Fp8DenseRoute::kTiled : Fp8DenseRoute::kUnsupported;
}

// onecat_gemm_fp8 first choice for `dm` dispatch rows: the direct QPN8 HMMA
// path (M <= 256, may fall through on UNSUPPORTED), the decode / no-workspace
// direct kernel, or the prefill dequant + GEMM path.
inline bool gemm_fp8_try_qpn8_dense(int32_t dm, bool qpn8, bool has_bias,
                                    int32_t n, int32_t k, int32_t block_n,
                                    int32_t block_k) noexcept {
  return qpn8 && !has_bias && dm <= 256 && (n % 32) == 0 && (k % 64) == 0 &&
         (block_n % 32) == 0 && (block_k % 16) == 0;
}

inline bool gemm_fp8_use_direct_kernel(int32_t dm, bool has_workspace) noexcept {
  return dm <= 16 || !has_workspace;
}

// cuBLASLt NN tile class (index into kTilesBig / kTilesMid / kTilesSmall of
// cublaslt_nn_cache.cuh) for m_lt weight columns and `n_lt` dispatch rows.
inline int lt_nn_tile_class(int32_t m_lt, int32_t n_lt) noexcept {
  if (m_lt >= 256 && n_lt >= 128) return 0;
  return (n_lt >= 128) ? 1 : 2;
}

}  // namespace onecat::sm70::dense_detail
