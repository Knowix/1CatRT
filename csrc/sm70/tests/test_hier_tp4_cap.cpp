// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Hierarchical TP4 all-reduce size cap (CPU only, no GPU).
// The hierarchical path is soak-tested only up to 40,960 payload bytes per
// call; anything larger must be refused (ONECAT_ERR_UNSUPPORTED) so the caller
// takes the flat host-mapped path. This checks the eligibility rule compiled
// into lib1cat_sm70 and the no-group refusal of the entry point.
#include "onecat/comm.h"
#include "onecat/types.h"

#include <cstddef>
#include <cstdio>

namespace onecat::comm {
// Internal symbols of lib1cat_sm70 (csrc/sm70/comm/nvlink_hier_tp4.cuh).
bool hier_tp4_call_fits(size_t count, OnecatDtype dtype) noexcept;
OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf,
                                 void* recv_buf, size_t count,
                                 OnecatDtype dtype, OnecatStream stream);
}  // namespace onecat::comm

namespace {

int g_failures = 0;

void expect(OnecatDtype dt, size_t count, bool want, const char* what) {
  const bool got = onecat::comm::hier_tp4_call_fits(count, dt);
  const size_t esz = dt == ONECAT_DTYPE_FP16 ? 2u : (dt == ONECAT_DTYPE_FP32 ? 4u : 2u);
  std::printf("[%s] %-30s count=%-6zu bytes=%-6zu -> %s\n", got == want ? " OK " : "FAIL",
              what, count, count * esz, got ? "hier" : "flat (UNSUPPORTED)");
  if (got != want) ++g_failures;
}

}  // namespace

int main() {
  using onecat::comm::hier_tp4_call_fits;
  // FP16: 20,480 elements = 40,960 bytes is the largest hierarchical call.
  expect(ONECAT_DTYPE_FP16, 1, true, "FP16 1 element");
  expect(ONECAT_DTYPE_FP16, 4096, true, "FP16 8 KiB");
  expect(ONECAT_DTYPE_FP16, 20480, true, "FP16 40,960 B (cap)");
  expect(ONECAT_DTYPE_FP16, 20481, false, "FP16 40,962 B (cap + 1 elem)");
  expect(ONECAT_DTYPE_FP16, 49152, false, "FP16 96 KiB (old kernel max)");
  expect(ONECAT_DTYPE_FP16, 49153, false, "FP16 old max + 1");
  // FP32: 10,240 elements = 40,960 bytes.
  expect(ONECAT_DTYPE_FP32, 10240, true, "FP32 40,960 B (cap)");
  expect(ONECAT_DTYPE_FP32, 10241, false, "FP32 40,964 B (cap + 1 elem)");
  expect(ONECAT_DTYPE_FP32, 49152, false, "FP32 192 KiB (old kernel max)");
  // Never eligible: empty calls and other dtypes.
  expect(ONECAT_DTYPE_FP16, 0, false, "FP16 0 elements");
  expect(ONECAT_DTYPE_FP32, 0, false, "FP32 0 elements");
  expect(ONECAT_DTYPE_BF16, 16, false, "BF16 any size");
  // Exhaustive byte boundary: for every element count, eligible <=> bytes <= 40,960.
  int boundary_bad = 0;
  for (size_t n = 1; n <= 65536; ++n) {
    if (hier_tp4_call_fits(n, ONECAT_DTYPE_FP16) != (n * 2 <= 40960)) ++boundary_bad;
    if (hier_tp4_call_fits(n, ONECAT_DTYPE_FP32) != (n * 4 <= 40960)) ++boundary_bad;
  }
  std::printf("[%s] exhaustive 1..65536 elems FP16+FP32: %d mismatches\n",
              boundary_bad == 0 ? " OK " : "FAIL", boundary_bad);
  if (boundary_bad != 0) ++g_failures;
  // The entry point refuses without a group, before touching any GPU state.
  const OnecatStatus st = onecat::comm::hier_tp4_all_reduce(nullptr, nullptr, nullptr, 20481,
                                                            ONECAT_DTYPE_FP16, nullptr);
  std::printf("[%s] hier_tp4_all_reduce(no comm, 20481 FP16) = %d (want %d UNSUPPORTED)\n",
              st == ONECAT_ERR_UNSUPPORTED ? " OK " : "FAIL", static_cast<int>(st),
              static_cast<int>(ONECAT_ERR_UNSUPPORTED));
  if (st != ONECAT_ERR_UNSUPPORTED) ++g_failures;
  std::printf("%s (%d failures)\n", g_failures == 0 ? "ALL OK" : "FAILED", g_failures);
  return g_failures == 0 ? 0 : 1;
}
