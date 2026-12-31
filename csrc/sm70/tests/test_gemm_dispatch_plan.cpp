// SPDX-License-Identifier: Apache-2.0
// CPU-only CTest for the FP8-QPN8 prefill GEMM dispatch plan
// (kernels/gemm/gemm_dispatch_plan.h, `plan_m` in OnecatGemmFp8Desc /
// OnecatDenseLinearExDesc). Three properties:
//   1. Off is today: with plan_m = 0 every choice equals a literal copy of the
//      selection code at b0756b763 (select_tiled_bm, select_tiled_splitk, the
//      launch_fp8_qpn8_dense routing, the onecat_gemm_fp8 path rules and the
//      cuBLASLt NN tile order), over a grid of shapes and every M in 1..1024.
//   2. The fault exists (negative control): a 256-row launch makes other
//      choices than a 512-row launch for some shapes (split-K, the gemm_fp8
//      family at M <= 256), so a micro-batch without a plan would change rows.
//   3. A plan removes it: for every m <= plan_m the choices equal the plan_m
//      launch's, and the plan's split-K workspace need covers the m rows.
#include "kernels/gemm/gemm_dispatch_plan.h"

#include <cstdint>
#include <cstdio>
#include <vector>

using namespace onecat::sm70::dense_detail;

static int g_fail = 0;
static long g_checks = 0;
#define EXPECT(c, ...)                   \
  do {                                   \
    ++g_checks;                          \
    if (!(c)) {                          \
      if (++g_fail <= 20) {              \
        std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
        std::printf(__VA_ARGS__);        \
        std::printf("\n");               \
      }                                  \
    }                                    \
  } while (0)

// ---- Literal reference copies of the selection code at b0756b763 ----
namespace ref {
int select_tiled_bm(int32_t m) {
  if ((m > 64 && m <= 80) || (m > 128 && m <= 160)) return 80;
  return 64;
}
int select_tiled_splitk(int32_t gx, int32_t gy, int32_t m, int32_t n_partials,
                        int32_t k, bool direct_push, bool ws_ok,
                        size_t workspace_bytes) {
  if (!ws_ok) return 1;
  const int32_t base_ctas = gx * gy;
  const int32_t num_k64 = k >> 6;
  if (direct_push && base_ctas >= 80) return 1;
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
// launch_dense_tiled_hmma_typed: bm, gy, sk.
void tiled(int32_t m, int32_t n_out, int32_t k, bool fuse, bool dp, bool bm80,
           bool ws_ok, size_t ws, int* bm, int* sk) {
  *bm = bm80 ? select_tiled_bm(m) : 64;
  const int gx = fuse ? (n_out + 63) / 64 : (n_out + 127) / 128;
  const int gy = (m + *bm - 1) / *bm;
  const int32_t n_part = fuse ? n_out * 2 : n_out;
  *sk = select_tiled_splitk(gx, gy, m, n_part, k, dp, ws_ok, ws);
}
// launch_fp8_qpn8_dense: 0 small-m, 1 tiled, 2 unsupported.
int route(int32_t m, int32_t n_out, int32_t k, int32_t bk, bool a_ok, bool fuse,
          int32_t n_ba) {
  const bool bk_pow2 = ((bk & (bk - 1)) == 0);
  const bool tiled_eligible =
      (m >= 17 && m <= 512 && a_ok && bk_pow2 && (k % 64) == 0);
  const bool prefer_tiled_mid_m =
      tiled_eligible && !fuse && n_ba <= 0 && n_out >= 1024 &&
      ((m >= 33 && static_cast<size_t>(n_out) * static_cast<size_t>(k) >=
                       (4u << 20)) ||
       (m >= 17 && k > 8192));
  if (m <= 16 || (m <= 48 && !prefer_tiled_mid_m)) return 0;
  return tiled_eligible ? 1 : 2;
}
bool fp8_fast(int32_t m, bool qpn8, bool bias, int32_t n, int32_t k, int32_t bn,
              int32_t bk) {
  return qpn8 && !bias && m <= 256 && (n % 32) == 0 && (k % 64) == 0 &&
         (bn % 32) == 0 && (bk % 16) == 0;
}
bool fp8_direct(int32_t m, bool has_ws) { return m <= 16 || !has_ws; }
int lt_cls(int32_t m_lt, int32_t n_lt) {
  return (m_lt >= 256 && n_lt >= 128) ? 0 : ((n_lt >= 128) ? 1 : 2);
}
}  // namespace ref

int main() {
  const std::vector<int32_t> ns = {32,   128,  256,  512,  576,  1024, 1536,
                                   2048, 2560, 3072, 4096, 5120, 6144, 8192,
                                   10240, 12288, 16384, 24576, 32768};
  const std::vector<int32_t> ks = {64, 128, 512, 1024, 1536, 2048, 4096,
                                   5120, 6144, 7168, 8192, 12288, 16384};
  const std::vector<size_t> wss = {0, 1u << 20, 16u << 20, 64u << 20,
                                   292u << 20};

  // ---- 1. Off is today ----
  for (int32_t n : ns) {
    for (int32_t k : ks) {
      for (size_t ws : wss) {
        for (int f = 0; f < 2; ++f) {
          for (int dp = 0; dp < 2; ++dp) {
            for (int b80 = 0; b80 < 2; ++b80) {
              for (int32_t m = 1; m <= 1024; m += (m < 64 ? 1 : 7)) {
                int rbm = 0, rsk = 0;
                ref::tiled(m, n, k, f, dp, b80, ws > 0, ws, &rbm, &rsk);
                const TiledHmmaPlan p = tiled_hmma_plan(
                    gemm_dispatch_rows(m, 0), n, k, f, dp, b80, ws > 0, ws);
                EXPECT(p.bm == rbm && p.sk == rsk,
                       "off tiled n=%d k=%d m=%d ws=%zu f=%d dp=%d: %d/%d vs %d/%d",
                       n, k, m, ws, f, dp, p.bm, p.sk, rbm, rsk);
              }
            }
          }
        }
      }
      for (int32_t bk : {16, 32, 128}) {
        for (int a = 0; a < 2; ++a) {
          for (int f = 0; f < 2; ++f) {
            for (int32_t nba : {0, 64}) {
              for (int32_t m = 1; m <= 1024; ++m) {
                EXPECT(static_cast<int>(fp8_qpn8_dense_route(
                           gemm_dispatch_rows(m, 0), n, k, bk, a, f, nba)) ==
                           ref::route(m, n, k, bk, a, f, nba),
                       "off route n=%d k=%d m=%d", n, k, m);
              }
            }
          }
        }
        for (int32_t bn : {32, 128}) {
          for (int32_t m = 1; m <= 1024; ++m) {
            for (int q = 0; q < 2; ++q) {
              for (int bias = 0; bias < 2; ++bias) {
                EXPECT(gemm_fp8_try_qpn8_dense(gemm_dispatch_rows(m, 0), q,
                                               bias, n, k, bn, bk) ==
                           ref::fp8_fast(m, q, bias, n, k, bn, bk),
                       "off fp8 fast n=%d k=%d m=%d", n, k, m);
              }
            }
          }
        }
      }
      for (int32_t m = 1; m <= 1024; ++m) {
        EXPECT(lt_nn_tile_class(n, gemm_dispatch_rows(m, 0)) ==
                   ref::lt_cls(n, m),
               "off lt n=%d m=%d", n, m);
        for (int w = 0; w < 2; ++w) {
          EXPECT(gemm_fp8_use_direct_kernel(gemm_dispatch_rows(m, 0), w) ==
                     ref::fp8_direct(m, w),
                 "off direct m=%d", m);
        }
      }
    }
  }

  // ---- 2. The fault exists without a plan (256-row launch vs 512) ----
  int sk_diff = 0, fam_diff = 0;
  for (int32_t n : ns) {
    for (int32_t k : ks) {
      int b1 = 0, s1 = 0, b2 = 0, s2 = 0;
      ref::tiled(256, n, k, false, false, true, true, 292u << 20, &b1, &s1);
      ref::tiled(512, n, k, false, false, true, true, 292u << 20, &b2, &s2);
      sk_diff += (b1 != b2 || s1 != s2);
      fam_diff += ref::fp8_fast(256, true, false, n, k, 32, 32) !=
                  ref::fp8_fast(512, true, false, n, k, 32, 32);
    }
  }
  std::printf("negative control: %d of %zu (N, K) shapes change bm/split-K and "
              "%d change the gemm_fp8 family at 256 vs 512 rows\n",
              sk_diff, ns.size() * ks.size(), fam_diff);
  EXPECT(sk_diff > 0, "negative control: no split-K difference found");
  EXPECT(fam_diff > 0, "negative control: no gemm_fp8 family difference found");
  {
    int b1 = 0, s1 = 0, b2 = 0, s2 = 0;  // the example of OVERLAP-PROPOSAL 4.1
    ref::tiled(256, 1536, 1024, false, false, true, true, 292u << 20, &b1, &s1);
    ref::tiled(512, 1536, 1024, false, false, true, true, 292u << 20, &b2, &s2);
    EXPECT(s1 == 2 && s2 == 1, "N=1536 K=1024: sk %d at 256, %d at 512", s1, s2);
  }

  // ---- 3. A plan removes it ----
  for (int32_t pm : {160, 192, 228, 256, 384, 420, 512}) {
    for (int32_t n : ns) {
      for (int32_t k : ks) {
        for (size_t ws : wss) {
          for (int f = 0; f < 2; ++f) {
            const TiledHmmaPlan whole =
                tiled_hmma_plan(pm, n, k, f, false, true, ws > 0, ws);
            for (int32_t m = 1; m <= pm; ++m) {
              EXPECT(gemm_plan_m_valid(m, pm), "valid m=%d pm=%d", m, pm);
              const int32_t dm = gemm_dispatch_rows(m, pm);
              const TiledHmmaPlan part =
                  tiled_hmma_plan(dm, n, k, f, false, true, ws > 0, ws);
              EXPECT(part.bm == whole.bm && part.sk == whole.sk,
                     "plan tiled pm=%d m=%d n=%d k=%d", pm, m, n, k);
              const size_t n_part = static_cast<size_t>(f ? n * 2 : n);
              const size_t need_m = static_cast<size_t>(part.sk) *
                                    static_cast<size_t>(m) * n_part * 4u;
              EXPECT(part.sk == 1 || need_m <= ws,
                     "plan workspace pm=%d m=%d n=%d k=%d", pm, m, n, k);
              EXPECT(fp8_qpn8_dense_route(dm, n, k, 32, true, f, 0) ==
                         fp8_qpn8_dense_route(pm, n, k, 32, true, f, 0),
                     "plan route pm=%d m=%d", pm, m);
              EXPECT(gemm_fp8_try_qpn8_dense(dm, true, false, n, k, 32, 32) ==
                         gemm_fp8_try_qpn8_dense(pm, true, false, n, k, 32, 32),
                     "plan fp8 family pm=%d m=%d", pm, m);
              EXPECT(lt_nn_tile_class(n, dm) == lt_nn_tile_class(n, pm),
                     "plan lt tile pm=%d m=%d", pm, m);
              EXPECT(gemm_fp8_use_direct_kernel(dm, true) ==
                         gemm_fp8_use_direct_kernel(pm, true),
                     "plan direct pm=%d m=%d", pm, m);
            }
          }
        }
      }
    }
  }

  // ---- 4. plan_m validity and the off value ----
  EXPECT(gemm_plan_m_valid(256, 0) && gemm_plan_m_valid(256, 256) &&
             gemm_plan_m_valid(256, 512) && !gemm_plan_m_valid(256, 255) &&
             !gemm_plan_m_valid(256, -1),
         "plan_m validity");
  EXPECT(!gemm_is_planned(256, 0) && !gemm_is_planned(256, 256) &&
             gemm_is_planned(256, 512),
         "gemm_is_planned");

  std::printf("test_gemm_dispatch_plan: %ld checks, %d failed -> %s\n", g_checks,
              g_fail, g_fail == 0 ? "ALL OK" : "FAIL");
  return g_fail == 0 ? 0 : 1;
}
