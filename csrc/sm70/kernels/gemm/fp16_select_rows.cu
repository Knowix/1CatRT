// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — FP16 x FP16 -> FP32 GEMM of a slice of rows with the algorithm of the whole chunk (SM70).
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.
//
// cublasGemmEx picks algorithm, tile and split of K from the row count: the router gate (n 384, k 5120) runs algo 21
// split 13 at 512 rows and algo 3 split 20 at 256, and rounds differently. Here the heuristic query that cublasGemmEx
// itself issues is made for the chunk's rows (onecat_gemm_select_rows), and that algorithm runs on the slice. One that
// does not fit the slice is an error, never a silent fallback.
// Measured first for PR #22, which read the query from a cuBLASLt trace (cuBLAS 12.8, sm_70).

#include "fp16_gemm_common.cuh"

#include <cublasLt.h>

#include <map>
#include <mutex>
#include <tuple>

namespace {

using onecat::sm70::check_cublas;

// The heuristic preference `cublasGemmEx` passes on this stack (CUBLAS 12.8,
// sm_70; from a cuBLASLt trace): maxWorkspaceSizeinBytes=4194304,
// implMask=18446744069414584319, minBytesAlignment* = pointer alignment (<=
// 16).
constexpr uint64_t kGemmExWsPref = 4194304ull;
constexpr uint64_t kGemmExImplMask = 18446744069414584319ull;

uint32_t ptr_align(const void* p) {
  const uintptr_t v = reinterpret_cast<uintptr_t>(p);
  uint32_t a = 16;
  while (a > 1 && (v & (a - 1)) != 0) a >>= 1;
  return a;
}

// Row-major C[M, N] = A[M, K] @ B[N, K]^T  <=>  column-major Lt: A_lt = B (k x
// n, OP_T), B_lt = A (k x m), C (n x m).
struct LtDescs {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t la = nullptr;
  cublasLtMatrixLayout_t lb = nullptr;
  cublasLtMatrixLayout_t lc = nullptr;
  ~LtDescs() {
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
  }
  bool init(int n, int m, int k, int sm_count) {
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS)
      return false;
    const cublasOperation_t opT = CUBLAS_OP_T;
    const cublasOperation_t opN = CUBLAS_OP_N;
    if (cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &opT,
                                       sizeof(opT)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &opN,
                                       sizeof(opN)) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
                                       &sm_count, sizeof(sm_count)) !=
            CUBLAS_STATUS_SUCCESS) {
      return false;
    }
    return cublasLtMatrixLayoutCreate(&la, CUDA_R_16F, k, n, k) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutCreate(&lb, CUDA_R_16F, k, m, k) ==
               CUBLAS_STATUS_SUCCESS &&
           cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, n) ==
               CUBLAS_STATUS_SUCCESS;
  }
};

using PlanKey = std::tuple<int, int, int, int, uint32_t, uint32_t,
                           uint32_t>;  // dev, n, rows, k, align A/B/C
std::mutex g_rowsu;
std::map<PlanKey, cublasLtMatmulAlgo_t> g_plan_algo;

// The algo `cublasGemmEx` would run for rows rows: its own heuristic query,
// one result.
bool plan_algo(cublasLtHandle_t lt, int dev, int sm_count, int n, int rows,
               int k, uint32_t al_a, uint32_t al_b, uint32_t al_c,
               cublasLtMatmulAlgo_t* out) {
  const PlanKey key{dev, n, rows, k, al_a, al_b, al_c};
  {
    std::lock_guard<std::mutex> lk(g_rowsu);
    auto it = g_plan_algo.find(key);
    if (it != g_plan_algo.end()) {
      *out = it->second;
      return true;
    }
  }
  LtDescs d;
  if (!d.init(n, rows, k, sm_count)) return false;
  cublasLtMatmulPreference_t pref = nullptr;
  if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS)
    return false;
  const uint64_t ws = kGemmExWsPref;
  const uint64_t mask = kGemmExImplMask;
  bool ok = cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws,
                sizeof(ws)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_IMPL_MASK, &mask, sizeof(mask)) ==
                CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &al_a,
                sizeof(al_a)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &al_b,
                sizeof(al_b)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &al_c,
                sizeof(al_c)) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatmulPreferenceSetAttribute(
                pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &al_c,
                sizeof(al_c)) == CUBLAS_STATUS_SUCCESS;
  cublasLtMatmulHeuristicResult_t res{};
  int got = 0;
  ok = ok &&
       cublasLtMatmulAlgoGetHeuristic(lt, d.op, d.la, d.lb, d.lc, d.lc, pref, 1,
                                      &res, &got) == CUBLAS_STATUS_SUCCESS &&
       got >= 1 && res.state == CUBLAS_STATUS_SUCCESS;
  cublasLtMatmulPreferenceDestroy(pref);
  if (!ok) return false;
  std::lock_guard<std::mutex> lk(g_rowsu);
  if (g_plan_algo.size() < 256) g_plan_algo[key] = res.algo;
  *out = res.algo;
  return true;
}

}  // namespace

namespace onecat::sm70::fp16_detail {

OnecatStatus launch_fp32_out_as_rows(OnecatSession sess, const OnecatGemmFp16Desc* desc, int32_t rows, int dev,
                                     cudaStream_t cu_stream) {
  if (desc->bias != nullptr) {
    onecat::detail::set_last_error("onecat_gemm_fp16: no bias for a slice of a chunk");
    return ONECAT_ERR_UNSUPPORTED;
  }
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
  if (lt == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16 (slice): no cuBLASLt handle");
    return ONECAT_ERR_UNSUPPORTED;
  }
  int sm_count = 0;
  OnecatStatus st = onecat::detail::check_cuda(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev),
      "onecat_gemm_fp16 (slice)");
  if (st != ONECAT_OK) return st;
  const uint32_t al_a = ptr_align(desc->b);
  const uint32_t al_b = ptr_align(desc->a);
  const uint32_t al_c = ptr_align(desc->c);
  cublasLtMatmulAlgo_t algo{};
  if (!plan_algo(lt, dev, sm_count, desc->n, rows, desc->k, al_a, al_b, al_c,
                 &algo)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16 (slice): no cuBLASLt heuristic result for the chunk");
    return ONECAT_ERR_UNSUPPORTED;
  }
  LtDescs d;
  if (!d.init(desc->n, desc->m, desc->k, sm_count)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16 (slice): cuBLASLt descriptor setup failed");
    return ONECAT_ERR_INTERNAL;
  }
  cublasLtMatmulHeuristicResult_t chk{};
  if (cublasLtMatmulAlgoCheck(lt, d.op, d.la, d.lb, d.lc, d.lc, &algo, &chk) !=
          CUBLAS_STATUS_SUCCESS ||
      chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16 (slice): the chunk's algo does not fit the slice (no "
        "fallback: it would change bits)");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const float alpha = desc->alpha;
  const float beta = desc->beta;
  return check_cublas(cublasLtMatmul(lt, d.op, &alpha, desc->b, d.la, desc->a,
                                     d.lb, &beta, desc->c, d.lc, desc->c, d.lc,
                                     &algo, ws, ws_bytes, cu_stream),
                      "onecat_gemm_fp16 (slice) cublasLtMatmul");
}

}  // namespace onecat::sm70::fp16_detail
