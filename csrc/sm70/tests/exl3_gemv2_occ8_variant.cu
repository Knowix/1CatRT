// SPDX-License-Identifier: Apache-2.0 AND MIT
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// 1CatRT V2 — benchmark-only build of moe_exl3_v2.cu for test_exl3_affine_hoist:
// the same gemv2 kernels with >= 8 blocks per SM (<= 64 registers instead of 72),
// so that occupancy and the affine hoist can be timed apart. Not in
// lib1cat_sm70.so: the server cannot reach it.
#define ONECAT_EXL3_GEMV2_MIN_BLOCKS 8
#define onecat_moe_exl3_gemv2 exl3_occ8_gemv2
#define onecat_moe_exl3_forward2 exl3_occ8_forward2

#include "../kernels/moe/moe_exl3_v2.cu"
