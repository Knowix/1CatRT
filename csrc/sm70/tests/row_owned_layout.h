// SPDX-License-Identifier: Apache-2.0
// Test-only: where a row of the step sits when four cards each keep 128 rows, dealt out in blocks of 16 to cards
// 0, 1, 2, 3, 0, ... (ONECAT_DSV41_ROW_OWNED). Written apart from comm/nvlink_row_owned.cuh, so the tests compare two
// versions. Packed row q belongs to card q / 128 and is its row q % 128.
#pragma once

namespace ro_layout {
constexpr int kRanks = 4, kSlice = 128, kGroup = 16, kRows = kRanks * kSlice;

constexpr int pos_dealt(int row) {
  const int block = row / kGroup;
  return (block % kRanks) * kSlice + (block / kRanks) * kGroup + row % kGroup;
}
constexpr int owner(int packed) { return packed / kSlice; }
}  // namespace ro_layout
