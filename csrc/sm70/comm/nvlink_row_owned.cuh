// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the two transports of the row-owned residual (ONECAT_DSV41_ROW_OWNED, DeepSeek-V4.1 prefill, TP4 over
// host-mapped PCIe). Rows are cut into four slices; card p owns rows [p * slice, min((p + 1) * slice, rows)).
//
//   ro_scatter_add  every card writes the owners' rows into the owners' stage_in, one barrier, the owner adds the
//                   four parts in rank order 0..3. Same arithmetic per element as the add phase of
//                   p2p_allreduce_rs_ag_fp32 / fp16_kernel (FP32: from 0.0f; FP16: rank 0 unpacked first, FP32
//                   sums, one rounding). Its result phase is not run: each card keeps its own rows only.
//   ro_gather       in-place all-gather of four consecutive ranges of any length (bytes only).
//
// Both use stage_in, ready_flags and the generation counter of the flat kernels, one generation per launch. A slot is
// written again two generations later; the launch in between can only pass its barrier after every card finished this
// one, so no unread word is overwritten (the rule of p2p_allgather_oneshot_kernel).
//
// The bodies are templates over a block context, so test_row_owned_plan (CPU) runs this very code. A context has:
//   V, Acc; first, step (this block's share of an index loop); put(V*, V); V get(const V*); barrier();
//   Acc zero(); add(Acc&, V, bool is_rank0); V pack(Acc)
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define ONECAT_RO_HD __host__ __device__ __forceinline__
#else
#define ONECAT_RO_HD inline
#endif

namespace onecat::comm {

inline constexpr int kRoRanks = 4;
inline constexpr size_t kRoWordBytes = 16;                          // everything moves in 16-byte words
inline constexpr size_t kRoStageWords = 16u * 1024u * 1024u / kRoWordBytes;  // = kStageSlotBytes / 16
inline constexpr size_t kRoSliceWords = kRoStageWords / kRoRanks;   // one sender's room in an owner's stage_in

// Words of slice `p` when `total` words are cut into slices of `slice` words.
ONECAT_RO_HD constexpr size_t ro_len(int p, size_t slice, size_t total) {
  const size_t lo = static_cast<size_t>(p) * slice;
  return lo >= total ? 0 : (total - lo < slice ? total - lo : slice);
}

template <class C>
ONECAT_RO_HD void ro_scatter_add(C& c, typename C::V* const* stage, const typename C::V* src,
                                 typename C::V* dst, size_t slice, size_t total, int self) {
  using V = typename C::V;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
  const size_t n1 = ro_len(p1, slice, total), n2 = ro_len(p2, slice, total), n3 = ro_len(p3, slice, total);
  const size_t mine = static_cast<size_t>(self) * kRoSliceWords;
  const V *s1 = src + p1 * slice, *s2 = src + p2 * slice, *s3 = src + p3 * slice;
  V *b1 = stage[p1] + mine, *b2 = stage[p2] + mine, *b3 = stage[p3] + mine;
  const size_t top = total < slice ? total : slice;  // no slice is longer than slice 0
  for (size_t k = c.first; k < top; k += c.step) {
    if (k < n1) c.put(b1 + k, s1[k]);
    if (k < n2) c.put(b2 + k, s2[k]);
    if (k < n3) c.put(b3 + k, s3[k]);
  }
  c.barrier();
  const V* box = stage[self];
  const V* own = src + static_cast<size_t>(self) * slice;
  V* out = dst + static_cast<size_t>(self) * slice;
  const size_t n = ro_len(self, slice, total);
  for (size_t k = c.first; k < n; k += c.step) {
    typename C::Acc a = c.zero();
    for (int p = 0; p < kRoRanks; ++p) {
      const V v = p == self ? own[k] : c.get(box + static_cast<size_t>(p) * kRoSliceWords + k);
      c.add(a, v, p == 0);
    }
    out[k] = c.pack(a);
  }
}

// The four ranges as seen from one card: index 0 is its own, index s that of card (self + s) & 3.
struct RoRanges {
  size_t lo[kRoRanks], n[kRoRanks];
};
// off[0..4]: card p owns words [off[p], off[p + 1]).
ONECAT_RO_HD RoRanges ro_ranges(const size_t* off, int self) {
  RoRanges r{};
  for (int s = 0; s < kRoRanks; ++s) {
    const int p = (self + s) & 3;
    r.lo[s] = off[p];
    r.n[s] = off[p + 1] - off[p];
  }
  return r;
}

// ONCE: one copy into the own stage, read there by the peers; else one copy into every peer's stage (as the flat
// kernels with ONECAT_FLAT_ONCE on / off). A word sits at its place in `buf` in every stage.
template <bool ONCE, class C>
ONECAT_RO_HD void ro_gather(C& c, typename C::V* const* stage, typename C::V* buf, const RoRanges& r, int self) {
  using V = typename C::V;
  V *own = stage[self], *t1 = stage[(self + 1) & 3], *t2 = stage[(self + 2) & 3], *t3 = stage[(self + 3) & 3];
  for (size_t k = c.first; k < r.n[0]; k += c.step) {
    const size_t at = r.lo[0] + k;
    const V v = buf[at];
    if constexpr (ONCE) {
      c.put(own + at, v);
    } else {
      c.put(t1 + at, v);
      c.put(t2 + at, v);
      c.put(t3 + at, v);
    }
  }
  c.barrier();
  const V *f1 = ONCE ? t1 : own, *f2 = ONCE ? t2 : own, *f3 = ONCE ? t3 : own;
  const size_t n1 = r.n[1], n2 = r.n[2], n3 = r.n[3];
  size_t top = n1 > n2 ? n1 : n2;
  top = n3 > top ? n3 : top;
  for (size_t k = c.first; k < top; k += c.step) {
    if (k < n1) buf[r.lo[1] + k] = c.get(f1 + r.lo[1] + k);
    if (k < n2) buf[r.lo[2] + k] = c.get(f2 + r.lo[2] + k);
    if (k < n3) buf[r.lo[3] + k] = c.get(f3 + r.lo[3] + k);
  }
}

}  // namespace onecat::comm
