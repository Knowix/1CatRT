// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — EXL3 routed-expert MoE workspace layout (host only, no CUDA).
//
// One definition of the byte layout shared by onecat_moe_exl3_workspace_size,
// onecat_moe_exl3_grouped_workspace_size, the grouped forward's row capacity
// and tests/test_exl3_layout.cpp, so the size the query returns and the rows
// the forward accepts cannot drift apart. Every array is padded to 256 B.
// The decode3 path (moe_exl3_v3.cu) adds its control block, its compact group
// list and its slice rule here, as plain functions the CPU tests run too.

#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define ONECAT_EXL3_HD __host__ __device__ inline
#else
#define ONECAT_EXL3_HD inline
#endif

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

// ---- decode3 (onecat_moe_exl3_forward3) ----

constexpr int kGroupRows = 8;       // m8n8k4 A rows = slots per group
constexpr int kMaxSlots3 = 256;     // slots the in-kernel compaction handles
constexpr int kQuarters = 4;        // fp32 sub-chains per split-K part (decode2's 4 warps)
constexpr int kFillGroupSlices = 12;  // slice while groups * slices stays <= this

// One expert decode serving up to 8 slots. Unused rows are -1.
struct GroupDesc {
  int32_t expert;
  int32_t nrows;
  int32_t rows[kGroupRows];
};
static_assert(sizeof(GroupDesc) == 40, "GroupDesc layout");

struct ActiveSlot {
  int32_t slot, expert;
};

struct Ctl3 {
  int32_t num_groups, num_active, slices;
};

// fp32 partial planes the workspace holds per slot. ksplit 1: one per quarter,
// so any slice count can store its quarters apart; ksplit > 1: one per part.
ONECAT_EXL3_HD int planes3(int ksplit) { return ksplit == 1 ? kQuarters : ksplit; }

// k-slices per (group, projection, column group). ksplit 1: 4 / 2 / 1, the most
// that keep groups * slices <= kFillGroupSlices (about one work item per
// resident block for the 5120 x 2304 experts; an unmeasured default). `force`
// (1, 2 or 4) overrides it. ksplit > 1: the parts themselves.
ONECAT_EXL3_HD int pick_slices(int groups, int ksplit, int force) {
  if (ksplit != 1) return ksplit;
  if (force == 1 || force == 2 || force == 4) return force;
  if (groups * 4 <= kFillGroupSlices) return 4;
  return groups * 2 <= kFillGroupSlices ? 2 : 1;
}

// gemv3 work items: item = ((group * nproj + proj) * slices + slice) * ncol + col
// (col = one of the n / 128 column groups).
struct WorkItem {
  int32_t group, proj, slice, col;
};
ONECAT_EXL3_HD WorkItem work_item(int item, int nproj, int slices, int ncol) {
  const int zc = item / ncol, gp = zc / slices;
  return WorkItem{gp / nproj, gp % nproj, zc % slices, item % ncol};
}
// slices > ksplit: a slice's quarters are stored apart (plane = quarter);
// otherwise a slice is one split-K part, summed in the block (plane = slice).
ONECAT_EXL3_HD bool quarters_apart(int slices, int ksplit) { return slices != ksplit; }

// Every quarter must be the same whole number of k-tiles (then the ranges are
// exactly those of decode2's ksplit_range / warp_range).
inline bool quarters_ok(size_t k, size_t Z) {
  return Z >= 1 && k % 16 == 0 && k >= 64 * Z && (k / 16) % (kQuarters * Z) == 0;
}

// Compaction, one slot at a time; e[S] = local expert per slot (< 0 = not this
// rank). Pure functions of (e, S, s): the kernel's threads and the CPU test run
// the same code.
ONECAT_EXL3_HD int slot_rank(const int32_t* e, int s) {  // earlier slots of the same expert
  if (e[s] < 0) return -1;
  int r = 0;
  for (int t = 0; t < s; ++t) r += e[t] == e[s] ? 1 : 0;
  return r;
}
ONECAT_EXL3_HD bool rank_leads(int rank) { return rank >= 0 && (rank & (kGroupRows - 1)) == 0; }
ONECAT_EXL3_HD int active_before(const int32_t* e, int s) {
  int n = 0;
  for (int t = 0; t < s; ++t) n += e[t] >= 0 ? 1 : 0;
  return n;
}
ONECAT_EXL3_HD int leaders_before(const int32_t* rank, int s) {
  int n = 0;
  for (int t = 0; t < s; ++t) n += rank_leads(rank[t]) ? 1 : 0;
  return n;
}
// The group led by slot s: s and the next up to 7 slots of its expert.
ONECAT_EXL3_HD void fill_group(const int32_t* e, int S, int s, GroupDesc* g) {
  int n = 0;
  for (int t = s; t < S && n < kGroupRows; ++t) {
    if (e[t] == e[s]) g->rows[n++] = t;
  }
  g->expert = e[s];
  g->nrows = n;
  for (int i = n; i < kGroupRows; ++i) g->rows[i] = -1;
}

// decode3 workspace: control arrays at the head, then rows_layout with
// planes3(Z) fp32 planes.
struct Fwd3Layout {
  size_t ctl, counters, groups, active, tok_off;
  size_t rows;  // offset of `r`
  FwdLayout r;
  size_t total;
};

inline Fwd3Layout fwd3_layout(size_t T, size_t top_k, size_t H, size_t I, size_t Z) {
  const size_t S = T * top_k;
  Fwd3Layout L{};
  size_t off = 0;
  L.ctl = off;      off += align256(sizeof(Ctl3));
  L.counters = off; off += align256(2 * kIntBytes);
  L.groups = off;   off += align256(S * sizeof(GroupDesc));
  L.active = off;   off += align256(S * sizeof(ActiveSlot));
  L.tok_off = off;  off += align256((T + 1) * kIntBytes);
  L.rows = off;
  L.r = rows_layout(S, H, I, static_cast<size_t>(planes3(static_cast<int>(Z))));
  L.total = off + L.r.total;
  return L;
}

}  // namespace onecat::sm70::exl3_layout
