// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the two transports of the row-owned residual (ONECAT_DSV41_ROW_OWNED, DeepSeek-V4.1 prefill, TP4 over
// host-mapped PCIe). The rows of a step are dealt out in groups of 16: group g belongs to card g % 4, which keeps its
// groups together, group g as its number g / 4 ("packed"). So any end of a step is spread evenly over the cards. Both calls
// take only the groups [first, end) of the step; packed groups before them are neither read nor written.
//
//   ro_scatter_add  every card writes the owners' rows into the owners' stage_in, one barrier, the owner adds the
//                   four parts in rank order 0..3. Same arithmetic per element as the add phase of
//                   p2p_allreduce_rs_ag_fp32 / fp16_kernel (FP32: from 0.0f; FP16: rank 0 unpacked first, FP32
//                   sums, one rounding). Its result phase is not run: each card keeps its own rows only, packed.
//   ro_gather       every card sends its packed rows and writes all rows of the range in step order (bytes only).
// Input and output must not overlap: another card's block may still be reading while this one writes.
//
// Both use stage_in, ready_flags and the generation counter of the flat kernels, one generation per launch. A slot is
// written again two generations later; the launch in between can only pass its barrier after every card finished this
// one, so no unread word is overwritten (the rule of p2p_allgather_oneshot_kernel).
//
// The bodies are templates over a block context, so test_row_owned_plan (CPU) runs this very code. A context has:
//   V, Acc; first, step (uint32_t, this block's share of an index loop); put(V*, V); V get(const V*); barrier();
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

inline constexpr int kRoGroupRows = 16;                             // rows per group (the mHC kernels' work group)

// One range of groups of a step, `gw` words each. Words of a card's packed rows are counted from its group 0, words of the
// step's rows from group `first`.
struct RoRange {
  uint32_t gw, first, end;
};
// Of the step's groups [0, g), how many card p owns; so card p holds [ro_lo(p, first), ro_lo(p, end)) of a range.
ONECAT_RO_HD constexpr uint32_t ro_lo(int p, uint32_t g) { return (g + 3u - static_cast<uint32_t>(p)) >> 2; }
// Words of a range that card p owns.
ONECAT_RO_HD constexpr uint32_t ro_words(const RoRange& r, int p) { return (ro_lo(p, r.end) - ro_lo(p, r.first)) * r.gw; }
ONECAT_RO_HD constexpr uint32_t ro_most(const RoRange& r) {
  uint32_t m = 0;
  for (int p = 0; p < kRoRanks; ++p) m = ro_words(r, p) > m ? ro_words(r, p) : m;
  return m;
}
// Where packed word w of card p sits among the rows of the range.
ONECAT_RO_HD constexpr uint32_t ro_at(const RoRange& r, int p, uint32_t w) {
  return w + (3u * (w / r.gw) + static_cast<uint32_t>(p) - r.first) * r.gw;
}

// `rows`: the range's rows in step order. `packed`: this card's rows.
template <class C>
ONECAT_RO_HD void ro_scatter_add(C& c, typename C::V* const* stage, const typename C::V* rows,
                                 typename C::V* packed, const RoRange& r, int self) {
  using V = typename C::V;
  const size_t mine = static_cast<size_t>(self) * kRoSliceWords;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
  const uint32_t n1 = ro_words(r, p1), n2 = ro_words(r, p2), n3 = ro_words(r, p3), top = ro_most(r);
  const uint32_t w1 = ro_lo(p1, r.first) * r.gw, w2 = ro_lo(p2, r.first) * r.gw, w3 = ro_lo(p3, r.first) * r.gw;
  V *b1 = stage[p1] + mine, *b2 = stage[p2] + mine, *b3 = stage[p3] + mine;
  for (uint32_t k = c.first; k < top; k += c.step) {
    if (k < n1) c.put(b1 + k, rows[ro_at(r, p1, w1 + k)]);
    if (k < n2) c.put(b2 + k, rows[ro_at(r, p2, w2 + k)]);
    if (k < n3) c.put(b3 + k, rows[ro_at(r, p3, w3 + k)]);
  }
  c.barrier();
  const V* box = stage[self];
  const uint32_t n = ro_words(r, self), w = ro_lo(self, r.first) * r.gw;
  for (uint32_t k = c.first; k < n; k += c.step) {
    typename C::Acc a = c.zero();
    for (int p = 0; p < kRoRanks; ++p) {
      const V v = p == self ? rows[ro_at(r, self, w + k)] : c.get(box + static_cast<size_t>(p) * kRoSliceWords + k);
      c.add(a, v, p == 0);
    }
    packed[w + k] = c.pack(a);
  }
}

// ONCE: one copy into the own stage, read there by the peers; else one copy into every peer's stage (as the flat
// kernels with ONECAT_FLAT_ONCE on / off). A word sits in every stage where it sits in `rows`.
template <bool ONCE, class C>
ONECAT_RO_HD void ro_gather(C& c, typename C::V* const* stage, const typename C::V* packed, typename C::V* rows,
                            const RoRange& r, int self) {
  using V = typename C::V;
  const int p1 = (self + 1) & 3, p2 = (self + 2) & 3, p3 = (self + 3) & 3;
  V *own = stage[self], *t1 = stage[p1], *t2 = stage[p2], *t3 = stage[p3];
  const uint32_t n = ro_words(r, self), w = ro_lo(self, r.first) * r.gw;
  for (uint32_t k = c.first; k < n; k += c.step) {
    const uint32_t at = ro_at(r, self, w + k);
    const V v = packed[w + k];
    rows[at] = v;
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
  const uint32_t n1 = ro_words(r, p1), n2 = ro_words(r, p2), n3 = ro_words(r, p3), top = ro_most(r);
  const uint32_t w1 = ro_lo(p1, r.first) * r.gw, w2 = ro_lo(p2, r.first) * r.gw, w3 = ro_lo(p3, r.first) * r.gw;
  for (uint32_t k = c.first; k < top; k += c.step) {
    if (k < n1) {
      const uint32_t at = ro_at(r, p1, w1 + k);
      rows[at] = c.get(f1 + at);
    }
    if (k < n2) {
      const uint32_t at = ro_at(r, p2, w2 + k);
      rows[at] = c.get(f2 + at);
    }
    if (k < n3) {
      const uint32_t at = ro_at(r, p3, w3 + k);
      rows[at] = c.get(f3 + at);
    }
  }
}

}  // namespace onecat::comm
