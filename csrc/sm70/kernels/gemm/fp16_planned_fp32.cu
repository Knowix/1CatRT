// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — W13 OV-1 (CHECKPOINT-17 N6): planned FP16 x FP16 -> FP32
// GEMM (SM70). STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env
// lookups. lmem == 0.
//
// `onecat_gemm_fp16` sends FP32-output GEMMs either to the tiny-N HMMA kernel
// (split-K picked from M) or to `cublasGemmEx`, whose cuBLASLt heuristic picks
// algo / tile / split-K from M (OV-1a o12201853: router gate n384 k5120 runs
// algo 21 128x128 split 13 at M = 512 and algo 3 256x128 split 20 at M = 256).
// A micro-batch of a prefill chunk must take the chunk's choice.
// `onecat_gemm_fp16_planned` makes every choice for plan_m rows and computes m
// rows:
//   - tiny-N / skinny routes: today's kernels, route and split-K chosen for
//   plan_m (`try_launch_fp16_decode`);
//   - otherwise cuBLASLt with the heuristic query `cublasGemmEx` itself issues
//   (same descriptors, preference and
//     one requested result, read from the CUBLASLT_LOG trace of OV-1a) at
//     plan_m rows; that algo is then checked and run at m rows. An algo that
//     does not fit m is an error, never a silent fallback.
// plan_m <= 0 calls `onecat_gemm_fp16` unchanged. The OV-1a harness checks
// plan_m = m against `cublasGemmEx` (open point 1: 0 bytes) before any split is
// trusted.

#include "fp16_gemm_common.cuh"

#include <cublasLt.h>

#include <map>
#include <mutex>
#include <tuple>

namespace {

using onecat::sm70::check_cublas;

// The heuristic preference `cublasGemmEx` passes on this stack (CUBLAS 12.8,
// sm_70; OV-1a cuBLASLt trace): maxWorkspaceSizeinBytes=4194304,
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
                           uint32_t>;  // dev, n, plan_m, k, align A/B/C
std::mutex g_plan_mu;
std::map<PlanKey, cublasLtMatmulAlgo_t> g_plan_algo;

// The algo `cublasGemmEx` would run for plan_m rows: its own heuristic query,
// one result.
bool plan_algo(cublasLtHandle_t lt, int dev, int sm_count, int n, int plan_m,
               int k, uint32_t al_a, uint32_t al_b, uint32_t al_c,
               cublasLtMatmulAlgo_t* out) {
  const PlanKey key{dev, n, plan_m, k, al_a, al_b, al_c};
  {
    std::lock_guard<std::mutex> lk(g_plan_mu);
    auto it = g_plan_algo.find(key);
    if (it != g_plan_algo.end()) {
      *out = it->second;
      return true;
    }
  }
  LtDescs d;
  if (!d.init(n, plan_m, k, sm_count)) return false;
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
  std::lock_guard<std::mutex> lk(g_plan_mu);
  if (g_plan_algo.size() < 256) g_plan_algo[key] = res.algo;
  *out = res.algo;
  return true;
}

}  // namespace

extern "C" OnecatStatus onecat_gemm_fp16_planned(OnecatSession sess,
                                                 const OnecatGemmFp16Desc* desc,
                                                 int32_t plan_m,
                                                 OnecatStream stream) {
  if (plan_m <= 0) {
    return onecat_gemm_fp16(sess, desc, stream);
  }
  if (sess == nullptr || desc == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: null session or desc");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (desc->m <= 0 || desc->n <= 0 || desc->k <= 0 || plan_m < desc->m ||
      desc->a == nullptr || desc->b == nullptr || desc->c == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: need 0 < m <= plan_m, n, k > 0, non-null "
        "a/b/c");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (!desc->out_fp32 || desc->bias != nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: only FP32 output without bias has a plan");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const int dev = onecat::sm70::resolve_device(sess, stream);
  onecat::detail::ScopedDevice dev_guard(dev);
  if (dev_guard.err != cudaSuccess) {
    return onecat::detail::check_cuda(dev_guard.err,
                                      "onecat_gemm_fp16_planned");
  }
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);

  {  // 1. tiny-N / skinny routes: today's kernels, choices for plan_m rows.
    bool handled = false;
    const OnecatStatus st = onecat::sm70::fp16_detail::try_launch_fp16_decode(
        sess, desc, cu_stream, &handled, plan_m);
    if (handled) return st;
  }

  // 2. cuBLASLt with cublasGemmEx's own heuristic choice for plan_m rows, run
  // at m rows.
  cublasLtHandle_t lt = onecat::detail::unwrap_cublaslt(sess);
  size_t ws_bytes = 0;
  void* ws = onecat::detail::unwrap_cublas_ws(sess, &ws_bytes);
  if (lt == nullptr) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: no cuBLASLt handle");
    return ONECAT_ERR_UNSUPPORTED;
  }
  int sm_count = 0;
  OnecatStatus st = onecat::detail::check_cuda(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev),
      "onecat_gemm_fp16_planned");
  if (st != ONECAT_OK) return st;
  const uint32_t al_a = ptr_align(desc->b);
  const uint32_t al_b = ptr_align(desc->a);
  const uint32_t al_c = ptr_align(desc->c);
  cublasLtMatmulAlgo_t algo{};
  if (!plan_algo(lt, dev, sm_count, desc->n, plan_m, desc->k, al_a, al_b, al_c,
                 &algo)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: no cuBLASLt heuristic result for plan_m");
    return ONECAT_ERR_UNSUPPORTED;
  }
  LtDescs d;
  if (!d.init(desc->n, desc->m, desc->k, sm_count)) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: cuBLASLt descriptor setup failed");
    return ONECAT_ERR_INTERNAL;
  }
  cublasLtMatmulHeuristicResult_t chk{};
  if (cublasLtMatmulAlgoCheck(lt, d.op, d.la, d.lb, d.lc, d.lc, &algo, &chk) !=
          CUBLAS_STATUS_SUCCESS ||
      chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > ws_bytes) {
    onecat::detail::set_last_error(
        "onecat_gemm_fp16_planned: the plan_m algo does not fit m rows (no "
        "fallback: it would change bits)");
    return ONECAT_ERR_UNSUPPORTED;
  }
  const float alpha = desc->alpha;
  const float beta = desc->beta;
  return check_cublas(cublasLtMatmul(lt, d.op, &alpha, desc->b, d.la, desc->a,
                                     d.lb, &beta, desc->c, d.lc, desc->c, d.lc,
                                     &algo, ws, ws_bytes, cu_stream),
                      "onecat_gemm_fp16_planned cublasLtMatmul");
}
