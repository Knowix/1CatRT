// SPDX-License-Identifier: Apache-2.0
// Tag-free ("bare") wire of the hierarchical TP4 all-reduce (ONECAT_HIER_TP4_BARE=1, off by
// default, level 2 over P2P only). Per-thread protocol steps and size rules, no CUDA calls:
// shared by the kernels (nvlink_hier_bare.cu) and the CPU model test (test_hier_bare).
//
// The tagged wires spend a quarter of every link on tags. Here a slot word is 64 payload bits
// and arrival is seen from the payload itself: an inbox lane (32 bits) holds kBareEmpty until
// the peer's write lands, and the reader puts kBareEmpty back after it took the value. Each
// 32-bit lane is checked on its own, so nothing depends on 8-byte stores arriving whole or in
// order. A payload lane equal to kBareEmpty is a NaN in both formats (0xFFFFFFFF; as two FP16,
// 0xFFFF twice) and travels as another NaN (bit 16 flipped): only that NaN's payload bits change.
//
// Slots are double-buffered by the per-block call counter, as in nvlink_hier_tp4.cu. A rank can
// only finish call n + 1 after each of its two peers has started it, so the reader's reset from
// call n is done before the writer uses the same slot again in call n + 2. Every word that is
// pushed is also received in the same call. That argument ends with a timeout (sticky abort), and
// there are no tags to tell an old value from a new one, so a block whose call failed marks its
// counter dead and never pushes again: a slower card cannot take a later call's value.
//
// One unit = one 8-byte word (4 FP16 or 2 FP32), interleaved in warp-sized groups of 32 units
// (256 contiguous bytes per warp store). Sum order and rounding are those of the tagged wires:
// (x[p] + x[p^1]) + (x[p^2] + x[p^3]) in FP32, one rounding for FP16.
//
// FP32, unit owners alternate between the two cards of a pair (as on the tagged wire):
//   L1 raw to the in-pair owner, L2 pair sums both ways across, L3 finals in the pair.
//   Cross-switch bytes per direction and element: 4 (packed tagged wire: 5.33).
// FP16, unit owners rotate over the four positions. Owner k, partner a = k^1, cross b = k^2,
// diagonal d = k^3; only the in-pair and cross links of the tagged wire are used:
//   at once  a -> k raw, b -> k raw (cross), d -> a raw (cross)
//   then     a -> k the raw value of d; k sums; k -> a and k -> b (cross) the result; b -> d
//   Raw FP16 values cross one way and the rounded result the other way, so the cross link
//   carries 3 bytes per direction and element (tagged exact wire: 5.33), and two thirds of
//   them need no earlier hop.
#pragma once

#include "comm/nvlink_hier_chunk.cuh"

#include <cstddef>
#include <cstdint>

#if defined(ONECAT_BARE_HD)
// set by the CPU test, which has no device code
#elif defined(__CUDACC__)
#define ONECAT_BARE_HD __host__ __device__ __forceinline__
#else
#define ONECAT_BARE_HD inline
#endif

namespace onecat::comm {

inline constexpr uint32_t kBareEmpty = 0xFFFFFFFFu;  // memset(0xFF) makes an empty inbox
inline constexpr uint64_t kBareEmpty64 = ~0ull;

// Per-block call counter: bit 0 picks the slot buffer, the top bit means the block is dead.
inline constexpr uint32_t kBareDeadCtr = 0x80000000u;

// Payload bytes per launch. The cross-switch burst per card stays at the 40,960 bytes of the
// largest FP32 launch of the tagged wires: FP32 0.5 x 81,920, FP16 0.75 x 53,248 = 39,936.
inline constexpr size_t kHierBareF32Bytes = 81920;
inline constexpr size_t kHierBareF16Bytes = 53248;

// Launch plan of an eligible call of `total` bytes (see hier_ar_plan).
inline int32_t hier_bare_plan(size_t total, bool f32, size_t* chunk) noexcept {
  const size_t cap = f32 ? kHierBareF32Bytes : kHierBareF16Bytes;
  if (total != 0 && total <= cap) {
    if (chunk != nullptr) *chunk = total;
    return 1;
  }
  return hier_chunk_plan(total, cap, kHierArMultiRowMaxBytes, kHierArMultiRowMaxChunks, chunk);
}

// Blocks of `threads` threads for `count` elements; each thread owns one unit of each owner.
inline int32_t hier_bare_blocks(size_t count, bool f32, int32_t threads) noexcept {
  const int32_t units = static_cast<int32_t>(f32 ? (count + 1u) / 2u : (count + 3u) / 4u);
  const int32_t owners = f32 ? 2 : 4;
  const int32_t sets = ((units + 31) / 32 + owners - 1) / owners;
  return (sets * 32 + threads - 1) / threads;
}

// The pointers and sizes one thread works with (a slice of HierTp4Args).
struct BareArgs {
  const void* in;
  void* out;
  const void* add;     // FP16 addend (FP32 kernel with ADD) or unused
  uint64_t* pair0_mine;   // in-pair inbox A, this rank
  uint64_t* pair1_mine;   // in-pair inbox B (FP16: relayed raw values; FP32: finals)
  uint64_t* cross_mine;   // cross inbox
  uint64_t* pair0_peer;
  uint64_t* pair1_peer;
  uint64_t* cross_peer;
  int32_t count;
  int32_t pos;         // 0..3: pos ^ 1 = in-pair partner, pos ^ 2 = cross partner
  bool al8;            // in and out are 8-byte aligned
};

ONECAT_BARE_HD uint32_t bare_next(uint32_t seq, bool ok) {
  return ok ? (seq + 1u) & ~kBareDeadCtr : (seq | kBareDeadCtr);
}

ONECAT_BARE_HD bool bare_full(uint64_t w) {
  return static_cast<uint32_t>(w) != kBareEmpty && static_cast<uint32_t>(w >> 32) != kBareEmpty;
}

ONECAT_BARE_HD uint64_t bare_fix(uint64_t w) {
  if (static_cast<uint32_t>(w) == kBareEmpty) w ^= 0x10000ull;
  if (static_cast<uint32_t>(w >> 32) == kBareEmpty) w ^= 0x10000ull << 32;
  return w;
}

// Unit u of an array of T (uint16_t or uint32_t); elements past `count` read as 0.
template <typename T>
ONECAT_BARE_HD uint64_t bare_load(const void* in, int u, int count, bool al8) {
  constexpr int k = 8 / static_cast<int>(sizeof(T));
  if (al8 && (u + 1) * k <= count) return static_cast<const uint64_t*>(in)[u];
  uint64_t w = 0;
  for (int j = 0; j < k; ++j) {
    const int e = u * k + j;
    if (e < count) w |= static_cast<uint64_t>(static_cast<const T*>(in)[e]) << (64 / k * j);
  }
  return w;
}

template <typename T>
ONECAT_BARE_HD void bare_store(void* out, int u, int count, bool al8, uint64_t w) {
  constexpr int k = 8 / static_cast<int>(sizeof(T));
  if (al8 && (u + 1) * k <= count) {
    static_cast<uint64_t*>(out)[u] = w;
    return;
  }
  for (int j = 0; j < k; ++j) {
    const int e = u * k + j;
    if (e < count) static_cast<T*>(out)[e] = static_cast<T>(w >> (64 / k * j));
  }
}

// `M` supplies the arithmetic and the memory operations:
//   push(p, w)        posted 8-byte store into a peer's inbox
//   recv(p, w)        wait for a full word, empty the slot; false on timeout / abort
//   add2(x, y)        two FP32 lanes
//   sum4(a, b, c, d)  four FP16 lanes: fp16((a + b) + (c + d)) in FP32
//   addend(w, h)      two FP32 lanes + two FP16 values (low 32 bits of h)
// The steps are called in order by one thread. On every card a step only waits for words pushed
// by an earlier step on another card, so the four cards cannot wait for each other in a circle.

struct BareF32Thread {
  int own, prt;
  bool has_own, has_prt;
  uint64_t mine, other;

  template <bool ADD, class M>
  ONECAT_BARE_HD void load(const BareArgs& a, int t, M& m) {
    const int lane = t & 31, g = (t >> 5) << 1, bit = a.pos & 1;
    own = ((g | bit) << 5) | lane;
    prt = ((g | (bit ^ 1)) << 5) | lane;
    const int units = (a.count + 1) / 2;
    has_own = own < units;
    has_prt = prt < units;
    mine = bare_load<uint32_t>(a.in, own, a.count, a.al8);
    other = bare_load<uint32_t>(a.in, prt, a.count, a.al8);
    if constexpr (ADD) {
      mine = m.addend(mine, half2(a.add, own, a.count));
      other = m.addend(other, half2(a.add, prt, a.count));
    }
  }
  ONECAT_BARE_HD static uint32_t half2(const void* add, int u, int count) {
    const auto* h = static_cast<const uint16_t*>(add);
    const int e = u * 2;
    return (e < count ? h[e] : 0u) |
           (e + 1 < count ? static_cast<uint32_t>(h[e + 1]) << 16 : 0u);
  }
  template <class M>
  ONECAT_BARE_HD void push_raw(const BareArgs& a, size_t base, M& m) {
    if (has_prt) m.push(a.pair0_peer + base + prt, bare_fix(other));
  }
  template <class M>
  ONECAT_BARE_HD bool pair_sum(const BareArgs& a, size_t base, M& m) {
    if (!has_own) return true;
    uint64_t w = 0;
    if (!m.recv(a.pair0_mine + base + own, w)) return false;
    mine = m.add2(mine, w);
    m.push(a.cross_peer + base + own, bare_fix(mine));
    return true;
  }
  template <class M>
  ONECAT_BARE_HD bool finish(const BareArgs& a, size_t base, M& m) {
    if (!has_own) return true;
    uint64_t w = 0;
    if (!m.recv(a.cross_mine + base + own, w)) return false;
    const uint64_t fin = bare_fix(m.add2(mine, w));
    m.push(a.pair1_peer + base + own, fin);
    bare_store<uint32_t>(a.out, own, a.count, a.al8, fin);
    return true;
  }
  template <class M>
  ONECAT_BARE_HD bool take(const BareArgs& a, size_t base, M& m) {
    if (!has_prt) return true;
    uint64_t w = 0;
    if (!m.recv(a.pair1_mine + base + prt, w)) return false;
    bare_store<uint32_t>(a.out, prt, a.count, a.al8, w);
    return true;
  }
  ONECAT_BARE_HD void poison(const BareArgs& a) const {
    const uint64_t nan = 0x7FC000007FC00000ull;
    if (has_own) bare_store<uint32_t>(a.out, own, a.count, a.al8, nan);
    if (has_prt) bare_store<uint32_t>(a.out, prt, a.count, a.al8, nan);
  }
};

struct BareF16Thread {
  int first;  // unit owned by position 0; position k owns first + 32 k
  int units;
  uint64_t x_own, x_pair, x_cross, x_diag;  // this rank's raw values, by unit owner

  ONECAT_BARE_HD int unit(int owner) const { return first + 32 * owner; }
  ONECAT_BARE_HD bool has(int owner) const { return unit(owner) < units; }

  ONECAT_BARE_HD void load(const BareArgs& a, int t) {
    first = ((t >> 5) << 7) | (t & 31);
    units = (a.count + 3) / 4;
    x_own = bare_load<uint16_t>(a.in, unit(a.pos), a.count, a.al8);
    x_pair = bare_load<uint16_t>(a.in, unit(a.pos ^ 1), a.count, a.al8);
    x_cross = bare_load<uint16_t>(a.in, unit(a.pos ^ 2), a.count, a.al8);
    x_diag = bare_load<uint16_t>(a.in, unit(a.pos ^ 3), a.count, a.al8);
  }
  template <class M>
  ONECAT_BARE_HD void push_raw(const BareArgs& a, size_t base, M& m) {
    if (has(a.pos ^ 1)) m.push(a.pair0_peer + base + unit(a.pos ^ 1), bare_fix(x_pair));
    if (has(a.pos ^ 2)) m.push(a.cross_peer + base + unit(a.pos ^ 2), bare_fix(x_cross));
    if (has(a.pos ^ 3)) m.push(a.cross_peer + base + unit(a.pos ^ 3), bare_fix(x_diag));
  }
  // The diagonal card's raw value came to this card; hand it to the partner, its owner.
  template <class M>
  ONECAT_BARE_HD bool relay(const BareArgs& a, size_t base, M& m) {
    if (!has(a.pos ^ 1)) return true;
    uint64_t w = 0;
    if (!m.recv(a.cross_mine + base + unit(a.pos ^ 1), w)) return false;
    m.push(a.pair1_peer + base + unit(a.pos ^ 1), w);
    return true;
  }
  template <class M>
  ONECAT_BARE_HD bool finish(const BareArgs& a, size_t base, M& m) {
    if (!has(a.pos)) return true;
    const int u = unit(a.pos);
    uint64_t pa = 0, cb = 0, cd = 0;
    if (!m.recv(a.pair0_mine + base + u, pa)) return false;
    if (!m.recv(a.cross_mine + base + u, cb)) return false;
    if (!m.recv(a.pair1_mine + base + u, cd)) return false;
    const uint64_t fin = bare_fix(m.sum4(x_own, pa, cb, cd));
    m.push(a.cross_peer + base + u, fin);
    m.push(a.pair0_peer + base + u, fin);
    bare_store<uint16_t>(a.out, u, a.count, a.al8, fin);
    return true;
  }
  // The cross partner's result: keep it and forward it inside the pair.
  template <class M>
  ONECAT_BARE_HD bool forward(const BareArgs& a, size_t base, M& m) {
    if (!has(a.pos ^ 2)) return true;
    const int u = unit(a.pos ^ 2);
    uint64_t w = 0;
    if (!m.recv(a.cross_mine + base + u, w)) return false;
    m.push(a.pair0_peer + base + u, w);
    bare_store<uint16_t>(a.out, u, a.count, a.al8, w);
    return true;
  }
  template <class M>
  ONECAT_BARE_HD bool take(const BareArgs& a, size_t base, M& m) {
    uint64_t w = 0;
    if (has(a.pos ^ 1)) {
      if (!m.recv(a.pair0_mine + base + unit(a.pos ^ 1), w)) return false;
      bare_store<uint16_t>(a.out, unit(a.pos ^ 1), a.count, a.al8, w);
    }
    if (has(a.pos ^ 3)) {
      if (!m.recv(a.pair0_mine + base + unit(a.pos ^ 3), w)) return false;
      bare_store<uint16_t>(a.out, unit(a.pos ^ 3), a.count, a.al8, w);
    }
    return true;
  }
  ONECAT_BARE_HD void poison(const BareArgs& a) const {
    for (int k = 0; k < 4; ++k) {
      if (has(k)) bare_store<uint16_t>(a.out, unit(k), a.count, a.al8, 0x7E007E007E007E00ull);
    }
  }
};

}  // namespace onecat::comm
