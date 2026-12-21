// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — EXL3 routed-expert MoE workspace layout (host only, no CUDA).
//
// One definition of the byte layout shared by onecat_moe_exl3_workspace_size,
// onecat_moe_exl3_grouped_workspace_size, the grouped forward's row capacity
// and tests/test_exl3_layout.cpp, so the size the query returns and the rows
// the forward accepts cannot drift apart. Every array is padded to 256 B.

#pragma once

#include <cstddef>

namespace onecat::sm70::exl3_layout {

constexpr size_t kHalfBytes = 2;  // fp16
constexpr size_t kFloatBytes = 4;
constexpr size_t kIntBytes = 4;   // int32
constexpr size_t kRowArrays = 6;  // xg, xu, yg, yu, h, yd

inline size_t align256(size_t v) { return (v + 255u) & ~static_cast<size_t>(255u); }

// Per-row buffers for S rows (slots on the per-slot path, compact rows on the
// grouped path): xg, xu [S, H] fp16; yg, yu [Z, S, I] fp32; h [S, I] fp16;
// yd [Z, S, H] fp32.
struct FwdLayout {
  size_t xg, xu, yg, yu, h, yd, total;
};

inline FwdLayout rows_layout(size_t S, size_t H, size_t I, size_t Z) {
  FwdLayout L{};
  size_t off = 0;
  L.xg = off; off += align256(S * H * kHalfBytes);
  L.xu = off; off += align256(S * H * kHalfBytes);
  L.yg = off; off += align256(Z * S * I * kFloatBytes);
  L.yu = off; off += align256(Z * S * I * kFloatBytes);
  L.h = off;  off += align256(S * I * kHalfBytes);
  L.yd = off; off += align256(Z * S * H * kFloatBytes);
  L.total = off;
  return L;
}

// Grouped path: index arrays at the head of the workspace, sized for S slots.
struct GroupedIdx {
  size_t offs, slot_row, row_slot, row_expert, total;
};

inline GroupedIdx grouped_index_layout(size_t S, size_t E) {
  GroupedIdx g{};
  size_t off = 0;
  g.offs = off;       off += align256((E + 1) * kIntBytes);
  g.slot_row = off;   off += align256(S * kIntBytes);
  g.row_slot = off;   off += align256(S * kIntBytes);
  g.row_expert = off; off += align256(S * kIntBytes);
  g.total = off;
  return g;
}

inline size_t row_bytes(size_t H, size_t I, size_t Z) {
  return 2 * H * kHalfBytes + 2 * Z * I * kFloatBytes + I * kHalfBytes + Z * H * kFloatBytes;
}

// The most rows whose rows_layout fits in `bytes` (exact, padding included).
// rows_layout(c).total >= c * row_bytes, so bytes / row_bytes is an upper
// bound; the padding is < kRowArrays * 256 B, so the loop steps back at most
// a couple of rows.
inline size_t rows_capacity(size_t bytes, size_t H, size_t I, size_t Z) {
  const size_t per_row = row_bytes(H, I, Z);
  if (per_row == 0) return 0;
  size_t c = bytes / per_row;
  while (c > 0 && rows_layout(c, H, I, Z).total > bytes) --c;
  return c;
}

// Grouped workspace with no halving: index arrays + rows for every slot.
inline size_t grouped_workspace_bytes(size_t S, size_t E, size_t H, size_t I, size_t Z) {
  return grouped_index_layout(S, E).total + rows_layout(S, H, I, Z).total;
}

}  // namespace onecat::sm70::exl3_layout
