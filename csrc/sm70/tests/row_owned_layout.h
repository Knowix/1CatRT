// SPDX-License-Identifier: Apache-2.0
// Test-only: where a row of the step sits when each of four cards keeps its 128 rows together. Used by test_row_owned_plan
// (CPU) and test_row_owned_bits (one GPU). Packed row q belongs to card q / 128.
//   ranges  card p owns rows [128p, 128p + 128)                  (ONECAT_DSV41_ROW_OWNED as built)
//   dealt   blocks of 16 rows go to cards 0, 1, 2, 3, 0, ...     (proposed; the engine does not use it)
#pragma once

namespace ro_layout {
constexpr int kRanks = 4, kSlice = 128, kGroup = 16, kRows = kRanks * kSlice;

constexpr int pos_ranges(int row) { return row; }
constexpr int pos_dealt(int row) {
  const int block = row / kGroup;
  return (block % kRanks) * kSlice + (block / kRanks) * kGroup + row % kGroup;
}
constexpr int owner(int packed) { return packed / kSlice; }
}  // namespace ro_layout
