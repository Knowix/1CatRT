// SPDX-License-Identifier: Apache-2.0
//
// 1CatRT V2 — the decode2 rows GEMM of the grouped EXL3 prefill path (see moe_exl3_rows2.cuh).
// Opt-in (ONECAT_MOE_EXL3_GROUPED_DECODE2); exl3_moe_rows_kernel in moe_exl3.cu is unchanged.
// STRICT HYGIENE: zero Torch / ATen / c10 / Python, zero getenv, lmem == 0B.

#include "../common/sm70_common.cuh"
#include "moe_exl3_rows2.cuh"

namespace onecat::sm70::exl3_rows2 {
namespace {

template <int MG>
__global__ void __launch_bounds__(kWarps * 32, MinBlocks<MG>::v)
    exl3_moe_rows2_kernel(const Args g) {
  __shared__ float red[kWarps][8 * MG][32];
  rows_kernel_body<TrellisSrc, MG>(g, red);
}

}  // namespace

OnecatStatus launch(const Args& g, int groups, bool two, cudaStream_t stream) {
  const dim3 grid(g.n / 32, two ? 2 * g.ne : g.ne, g.ksplit);
  switch (groups == 0 ? kDefaultGroups : groups) {
    case 2: exl3_moe_rows2_kernel<2><<<grid, kWarps * 32, 0, stream>>>(g); break;
    case 4: exl3_moe_rows2_kernel<4><<<grid, kWarps * 32, 0, stream>>>(g); break;
    default:
      onecat::detail::set_last_error("exl3 rows2: groups per decode must be 0, 2 or 4");
      return ONECAT_ERR_INVALID_ARG;
  }
  return onecat::sm70::check_kernel_launch("exl3_moe_rows2");
}

}  // namespace onecat::sm70::exl3_rows2
