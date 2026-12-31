// SPDX-License-Identifier: Apache-2.0
// CPU reference for whole compressed rows, shared by test_kv_fp4_codec (host) and test_mla_kv_fp4 (V100).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#include "kernels/attention/mla_kv_fp4_codec.cuh"

namespace onecat::test {

/// `dim / group` 4-bit groups starting at `x` into `code` (dim / 2 bytes) and `scale` (one byte per group).
inline void encode_fp4_groups(int32_t kind, const float* x, int dim, int group, uint8_t* code, uint8_t* scale) {
  for (int g = 0; g < dim / group; ++g) {
    uint32_t w[4];
    scale[g] = static_cast<uint8_t>(kvfp4::encode_block(kind, x + g * group, group, w));
    std::memcpy(code + g * (group / 2), w, static_cast<size_t>(group) / 2);
  }
}

/// One mixed latent row: 288 B of codes and 32 B of scales (ONECAT_MLA_KV_FP4_ROPE_INT8).
inline void encode_mixed_row(const float* x, uint8_t* code, uint8_t* scale) {
  using namespace onecat::kvfp4;
  encode_fp4_groups(onecat::kvq::kFp4E4m3, x, kRopeFirst, kLatentGroup, code, scale);
  float amax = 0.0f;
  for (int i = kRopeFirst; i < kLatentDim; ++i) amax = std::fmax(amax, std::fabs(x[i]));
  const float s = i8_group_scale(amax), inv = i8_group_inv_scale(amax);
  for (int i = 0; i < kRopeDim; ++i)
    code[kMixedFp4CodeBytes + i] = static_cast<uint8_t>(i8_group_code(x[kRopeFirst + i], inv));
  std::memcpy(scale + kMixedFp4ScaleBytes, &s, 4);
}

}  // namespace onecat::test
