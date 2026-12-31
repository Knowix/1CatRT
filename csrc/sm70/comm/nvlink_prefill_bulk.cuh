// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Pipelined pair-first TP4 bulk collectives for PREFILL-sized
// calls on PCIe V100 boxes built from two switches with two GPUs each.
//
// Why: in host-mapped mode (no NVLink, no native peer atomics) every flat TP4
// collective stages through pinned host RAM: all_gather writes 3 copies of the
// slice into host RAM, every byte crosses a switch uplink twice, and the write
// and read phases run one after the other. Prefill (MiB slices) reaches ~0.8 GB/s
// per GPU that way. This path moves the same bytes in pieces of <= 128 KiB with
// one flag per piece (writer -> reader) and one ack per piece (reader -> writer),
// so the up and down directions overlap, in-pair traffic can stay inside the
// switch (mode PAIR: in-pair inbox in the partner's VRAM, push-only P2P) and only
// cross-switch bytes go through pinned host RAM.
//
// Exactness:
//  - all_gather / all_to_all only move bytes: output == flat output, byte for byte.
//  - all_reduce reproduces the flat RS+AG kernels' arithmetic per element:
//      FP32: ((((0 + x0) + x1) + x2) + x3)                       (vec and scalar paths)
//      FP16: half_rn((((f(x0)) + f(x1)) + f(x2)) + f(x3))        (VEC16 body)
//            half_rn(((((0 + f(x0)) + f(x1)) + f(x2)) + f(x3))   (VEC16 tail, scalar path)
//    with x_r = rank r's input. The pair {rank0, rank1} forms s01 = first two adds
//    (FP32, sent across as 4 bytes per element), the pair {rank2, rank3} adds x2
//    then x3 and rounds once: same operations, same order, same result.
//    It is only taken where the flat path would run RS+AG (count > 131,072).
//
// The protocol below (pc_run_block) is written once against a small context
// interface so the CTest test_prefill_comm_plan runs the very same code on CPU
// threads (4 ranks x slots blocks) against flat reference semantics.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define PC_HD __host__ __device__ __forceinline__
#else
#define PC_HD inline
#endif

namespace onecat::comm {

inline constexpr int32_t kPcRanks = 4;
inline constexpr int32_t kPcThreads = 256;
// Largest round = bytes per plane and parity (slots x piece). The window
// (slots per round, ONECAT_PREFILL_COMM_SLOTS) can be smaller: unconfirmed bytes
// per directed link are at most 2 planes x 2 parities x slots x piece.
inline constexpr size_t kPcRoundBytes = size_t(1) << 20;
// Piece (= one flagged message on one link): 16 / 32 / 64 / 128 KiB.
inline constexpr size_t kPcPieceMin = 16384;
inline constexpr size_t kPcPieceMax = 131072;
inline constexpr size_t kPcPieceDefault = 32768;
inline constexpr int32_t kPcMaxSlots = static_cast<int32_t>(kPcRoundBytes / kPcPieceMin);  // 64
// Calls below this per-rank slice size keep the flat path (all decode calls are
// <= 16,448 B and belong to the M4 decode paths).
inline constexpr size_t kPcMinSliceBytes = 65536;
// Largest slice (all_gather / all_to_all) or tensor (all_reduce) this path takes.
inline constexpr size_t kPcMaxCallBytes = size_t(64) << 20;
// Must equal kOneShotMaxElems / kStageSlotBytes of nvlink_comm_common.cuh
// (static_assert in nvlink_prefill_bulk.cu): the flat path runs RS+AG above it.
inline constexpr size_t kPcFlatOneShotMaxElems = 131072;
inline constexpr size_t kPcFlatStageSlotBytes = size_t(16) << 20;

// Memory layout. Inbox (one per rank and link class): data[plane 2][parity 2]
// [kPcRoundBytes] followed by flags[plane 2][parity 2][kPcMaxSlots] (u32).
inline constexpr size_t kPcInboxDataBytes = 4u * kPcRoundBytes;
inline constexpr size_t kPcFlagWords = 4u * static_cast<size_t>(kPcMaxSlots);
inline constexpr size_t kPcInboxBytes = kPcInboxDataBytes + kPcFlagWords * sizeof(uint32_t);
// Ack array (one per rank, pinned host): [link 2][plane 2][parity 2][kPcMaxSlots].
inline constexpr size_t kPcAckWords = 8u * static_cast<size_t>(kPcMaxSlots);

enum class PcMode : int32_t { OFF = 0, HOST = 1, PAIR = 2 };
enum PcOp : int32_t { kPcAllGather = 0, kPcAllToAll = 1, kPcAllReduceF32 = 2, kPcAllReduceF16 = 3 };
enum PcLink : int32_t { kPcLinkPair = 0, kPcLinkCross = 1 };

// Protocol section (also seen by PC_PROTOCOL_ONLY users: CTest, bench_prefill_comm).
// Op mask of ONECAT_PREFILL_COMM_OPS: all_gather, all_to_all, fp16 all_reduce,
// fp32 all_reduce.
// "ar" = both all_reduce bits (kPcOpAr), "ar16" / "ar32" one of them.
inline constexpr uint32_t kPcOpAg = 1u, kPcOpA2a = 2u, kPcOpAr16 = 4u, kPcOpAr32 = 8u;
inline constexpr uint32_t kPcOpAr = kPcOpAr16 | kPcOpAr32;
inline constexpr uint32_t kPcOpAll = kPcOpAg | kPcOpA2a | kPcOpAr;

// Mask bit of a PcOp (0 for an unknown op): used by the all_reduce hook and the
// harness route rule.
inline constexpr uint32_t pc_op_bit(int op) noexcept {
  return op == kPcAllGather ? kPcOpAg
         : op == kPcAllToAll ? kPcOpA2a
         : op == kPcAllReduceF16 ? kPcOpAr16
         : op == kPcAllReduceF32 ? kPcOpAr32
                                  : 0u;
}

// Per-rank kernel arguments (pointers valid in that rank's device context).
struct PcArgs {
  const void* in;
  void* out;
  uint8_t* scratch;            // local VRAM, kPcRoundBytes (all_reduce partials)
  const uint8_t* a_data;       // my in-pair inbox (VRAM in PAIR, pinned host in HOST)
  const uint32_t* a_flags;
  const uint8_t* b_data;       // my cross inbox (pinned host)
  const uint32_t* b_flags;
  uint8_t* q_a_data;           // in-pair partner's in-pair inbox (write)
  uint32_t* q_a_flags;
  uint8_t* x_b_data;           // cross partner's cross inbox (write)
  uint32_t* x_b_flags;
  const uint32_t* ack_mine;    // my ack array (pinned host): readers confirm my pushes
  uint32_t* last;              // local VRAM, kPcAckWords: tag of my last push per ack slot
  uint32_t* ack_q;             // partner's ack array (I confirm its pushes on link pair)
  uint32_t* ack_x;             // cross partner's ack array (I confirm its pushes on link cross)
  uint32_t* ctr;               // per-block round counters (local VRAM, kPcMaxSlots)
  uint32_t* abort_flag;        // pinned host word shared by the 4 ranks (sticky)
  uint64_t n;                  // all_gather / all_to_all: slice bytes; all_reduce: elements
  int32_t op;                  // PcOp
  int32_t rank, rank_q, rank_x, rank_y;
  int32_t piece;               // piece bytes (power of two, kPcPieceMin..kPcPieceMax)
  int32_t slots;               // pieces per round = grid size (even, slots x piece <= kPcRoundBytes)
  int32_t vec16;               // all_reduce FP16: flat kernel took its VEC16 body
};

// ---- Pure helpers (host and device) ----

PC_HD size_t pc_min(size_t a, size_t b) { return a < b ? a : b; }

PC_HD size_t pc_data_off(int plane, int par, int slot, int piece) {
  return (static_cast<size_t>(plane) * 2u + static_cast<size_t>(par)) * kPcRoundBytes +
         static_cast<size_t>(slot) * static_cast<size_t>(piece);
}
PC_HD size_t pc_flag_idx(int plane, int par, int slot) {
  return (static_cast<size_t>(plane) * 2u + static_cast<size_t>(par)) *
             static_cast<size_t>(kPcMaxSlots) +
         static_cast<size_t>(slot);
}
PC_HD size_t pc_ack_idx(int link, int plane, int par, int slot) {
  return ((static_cast<size_t>(link) * 2u + static_cast<size_t>(plane)) * 2u +
          static_cast<size_t>(par)) *
             static_cast<size_t>(kPcMaxSlots) +
         static_cast<size_t>(slot);
}

PC_HD bool pc_is_reduce(int op) { return op == kPcAllReduceF32 || op == kPcAllReduceF16; }
PC_HD size_t pc_elem_bytes(int op) { return op == kPcAllReduceF16 ? 2u : 4u; }
// all_reduce elements per piece: the FP32 partial s01 (4 B / element) fills a piece.
PC_HD size_t pc_ar_piece_elems(int piece) { return static_cast<size_t>(piece) / 4u; }

// Bytes per round of all_gather / all_to_all (per plane and parity).
PC_HD size_t pc_round_bytes(int piece, int slots) {
  return static_cast<size_t>(piece) * static_cast<size_t>(slots);
}
// Rounds of one call (same on every rank: depends on sizes only).
PC_HD uint32_t pc_rounds(int op, uint64_t n, int piece, int slots) {
  const uint64_t per_round = pc_is_reduce(op)
                                 ? static_cast<uint64_t>(slots) * pc_ar_piece_elems(piece)
                                 : static_cast<uint64_t>(pc_round_bytes(piece, slots));
  const uint64_t r = (n + per_round - 1u) / per_round;
  return static_cast<uint32_t>(r == 0u ? 1u : r);
}

// FP16 flat RS+AG: does element e start from 0.0f (VEC16 tail or scalar path)?
// VEC16 body (unpack of rank 0) starts from f(x0). Mirrors
// p2p_allreduce_rs_ag_fp16_kernel: kMaxSliceVec = ((slot / 16) - 2) / 4,
// kMaxChunk = kMaxSliceVec * 4 * 8 halves, vec_count = chunk >> 3 per chunk.
PC_HD bool pc_f16_zero_start(uint64_t e, uint64_t count, bool vec16) {
  if (!vec16) return true;
  const uint64_t slice_vec = ((kPcFlatStageSlotBytes / 16u) - 2u) / 4u;
  const uint64_t kchunk = slice_vec * 4u * 8u;
  const uint64_t c0 = (e / kchunk) * kchunk;
  const uint64_t chunk = (count - c0 < kchunk) ? (count - c0) : kchunk;
  return (e - c0) >= ((chunk >> 3) << 3);
}

// all_reduce roles of block (slot) b: pair A = ranks {0,1}, pair B = {2,3}.
// a = pair-A member that forms s01 for this piece, b = pair-B member that
// finishes it (a and b are cross partners), a2 / b2 their partners.
PC_HD int pc_ar_role_a(int slot) { return slot & 1; }
PC_HD int pc_ar_role_b(int slot) { return 2 + (slot & 1); }

// ---- The protocol, generic over a block context C ----
//
// C provides (block-cooperative unless noted; every call is made by all threads):
//   int tid(), nthr();  void sync();
//   bool wait_eq(const uint32_t* f, uint32_t tag);    // flag == tag, bounded, block-uniform
//   bool wait_ge(const uint32_t* f, uint32_t tag);    // (int32)(ack - tag) >= 0, bounded
//   void publish(uint32_t* f, uint32_t v);            // fence(sys) + sync + leader store
//   void copy(uint8_t* d_remote, uint8_t* d_local, const uint8_t* s, size_t n, bool s_inbox);
//       either destination may be null; d_remote lives on another device or in pinned
//       host RAM (streaming store); s_inbox: source written by another device (uncached)
//   void fill_ff(uint8_t* d, size_t n);
//   float ldf32(const uint8_t* p, size_t i, bool inbox);  float ldf16(...)  (as float)
//   void stf32(uint8_t* p, size_t i, float v);  void stf16_rn(uint8_t* p, size_t i, float v);
//   float add(float a, float b);                       // IEEE RN single add, no contraction
//   uint32_t load_ctr(const uint32_t* c);  void store_ctr(uint32_t* c, uint32_t v);
//   bool aborted();                                    // sticky abort word (block-uniform)

template <class C>
struct PcBlock {
  C& c;
  const PcArgs& a;
  int b;          // slot = block index
  uint32_t tag;   // this round's tag
  int par;        // this round's parity
  bool ok;

  // Push n bytes from src into the peer inbox of `link`, plane `plane`, after the
  // reader confirmed my previous push into the same slot (its tag is kept in
  // a.last: not every slot is written every round, e.g. all_reduce roles).
  // Optional local copy d_local of the same bytes.
  PC_HD void push(int link, int plane, const uint8_t* src, size_t n, bool src_inbox,
                  uint8_t* d_local) {
    if (!ok) return;
    const size_t ai = pc_ack_idx(link, plane, par, b);
    ok = c.wait_ge(a.ack_mine + ai, c.load_ctr(a.last + ai));
    if (!ok) return;
    const size_t off = pc_data_off(plane, par, b, a.piece);
    uint8_t* dst = (link == kPcLinkPair ? a.q_a_data : a.x_b_data) + off;
    uint32_t* fl = (link == kPcLinkPair ? a.q_a_flags : a.x_b_flags) + pc_flag_idx(plane, par, b);
    if (n != 0u) c.copy(dst, d_local, src, n, src_inbox);
    c.publish(fl, tag);
    if (c.tid() == 0) c.store_ctr(a.last + ai, tag);
  }
  // Wait for the piece of this round in my inbox of `link` / `plane`.
  PC_HD const uint8_t* recv(int link, int plane) {
    if (!ok) return nullptr;
    const uint32_t* fl = (link == kPcLinkPair ? a.a_flags : a.b_flags) + pc_flag_idx(plane, par, b);
    ok = c.wait_eq(fl, tag);
    if (!ok) return nullptr;
    return (link == kPcLinkPair ? a.a_data : a.b_data) + pc_data_off(plane, par, b, a.piece);
  }
  // Confirm to the writer that the slot may be reused.
  PC_HD void ack(int link, int plane) {
    if (!ok) return;
    uint32_t* w = (link == kPcLinkPair ? a.ack_q : a.ack_x) + pc_ack_idx(link, plane, par, b);
    c.publish(w, tag);
  }

  // all_gather (gather = true) / all_to_all piece of round t.
  PC_HD void copy_round(uint32_t t, bool gather) {
    const size_t S = static_cast<size_t>(a.n);
    const size_t off = static_cast<size_t>(t) * pc_round_bytes(a.piece, a.slots) +
                       static_cast<size_t>(b) * static_cast<size_t>(a.piece);
    const size_t n = off >= S ? 0u : pc_min(static_cast<size_t>(a.piece), S - off);
    const auto* in = static_cast<const uint8_t*>(a.in);
    auto* out = static_cast<uint8_t*>(a.out);
    auto src_for = [&](int dst_rank) -> const uint8_t* {
      return gather ? in + off : in + static_cast<size_t>(dst_rank) * S + off;
    };
    auto out_of = [&](int src_rank) -> uint8_t* { return out + static_cast<size_t>(src_rank) * S + off; };
    push(kPcLinkPair, 0, src_for(a.rank_q), n, false, nullptr);
    push(kPcLinkCross, 0, src_for(a.rank_x), n, false, nullptr);
    if (!gather) push(kPcLinkCross, 1, src_for(a.rank_y), n, false, nullptr);
    if (ok && n != 0u && out_of(a.rank) != src_for(a.rank)) {
      c.copy(nullptr, out_of(a.rank), src_for(a.rank), n, false);
    }
    // Cross piece: x's slice (all_gather: also forwarded to q) / x -> me.
    const uint8_t* p = recv(kPcLinkCross, 0);
    if (gather) {
      push(kPcLinkPair, 1, p, n, true, out_of(a.rank_x));  // to q, plus my out[x]
    } else if (ok && n != 0u) {
      c.copy(nullptr, out_of(a.rank_x), p, n, true);
    }
    ack(kPcLinkCross, 0);
    if (!gather) {  // x -> q, forwarded
      p = recv(kPcLinkCross, 1);
      push(kPcLinkPair, 1, p, n, true, nullptr);
      ack(kPcLinkCross, 1);
    }
    p = recv(kPcLinkPair, 0);
    if (ok && n != 0u) c.copy(nullptr, out_of(a.rank_q), p, n, true);
    ack(kPcLinkPair, 0);
    p = recv(kPcLinkPair, 1);
    if (ok && n != 0u) c.copy(nullptr, out_of(a.rank_y), p, n, true);
    ack(kPcLinkPair, 1);
  }

  // all_reduce piece of round t (rank-order arithmetic of the flat RS+AG kernels).
  PC_HD void reduce_round(uint32_t t) {
    const bool f16 = a.op == kPcAllReduceF16;
    const size_t eb = pc_elem_bytes(a.op);
    const size_t pe = pc_ar_piece_elems(a.piece);
    const uint64_t N = a.n;
    const uint64_t e0 = (static_cast<uint64_t>(t) * static_cast<uint64_t>(a.slots) +
                         static_cast<uint64_t>(b)) * pe;
    const size_t ne = e0 >= N ? 0u : static_cast<size_t>(pc_min(pe, static_cast<size_t>(N - e0)));
    const auto* in = static_cast<const uint8_t*>(a.in) + e0 * eb;
    auto* out = static_cast<uint8_t*>(a.out) + e0 * eb;
    const int ra = pc_ar_role_a(b), rb = pc_ar_role_b(b);
    const bool is_a = a.rank == ra, is_b = a.rank == rb;
    auto ld = [&](const uint8_t* p, size_t i, bool inbox) -> float {
      return f16 ? c.ldf16(p, i, inbox) : c.ldf32(p, i, inbox);
    };
    if (!is_a && !is_b) {  // helper: give my raw piece to the partner, then take the result
      push(kPcLinkPair, 0, in, ne * eb, false, nullptr);
      const uint8_t* r = recv(kPcLinkPair, 1);
      if (ok && ne != 0u) c.copy(nullptr, out, r, ne * eb, true);
      ack(kPcLinkPair, 1);
      return;
    }
    if (is_a) {
      // s01 = (start + x0) + x1 in FP32, where start is 0 or (FP16 VEC16 body) none.
      const uint8_t* o = recv(kPcLinkPair, 0);
      uint8_t* s = a.scratch + static_cast<size_t>(b) * static_cast<size_t>(a.piece);
      if (ok) {
        const bool own0 = a.rank == 0;
        for (size_t i = static_cast<size_t>(c.tid()); i < ne; i += static_cast<size_t>(c.nthr())) {
          const float x0 = own0 ? ld(in, i, false) : ld(o, i, true);
          const float x1 = own0 ? ld(o, i, true) : ld(in, i, false);
          const bool zs = !f16 || pc_f16_zero_start(e0 + i, N, a.vec16 != 0);
          const float s0 = zs ? c.add(0.0f, x0) : x0;
          c.stf32(s, i, c.add(s0, x1));
        }
        c.sync();
      }
      ack(kPcLinkPair, 0);
      push(kPcLinkCross, 0, s, ne * 4u, false, nullptr);
      const uint8_t* r = recv(kPcLinkCross, 1);
      push(kPcLinkPair, 1, r, ne * eb, true, out);  // result to my partner and my out
      ack(kPcLinkCross, 1);
      return;
    }
    // is_b: r = (s01 + x2) + x3, rounded once (FP16) into out, then out to b2 and a.
    const uint8_t* s = recv(kPcLinkCross, 0);
    const uint8_t* o = recv(kPcLinkPair, 0);
    if (ok) {
      const bool own2 = a.rank == 2;
      for (size_t i = static_cast<size_t>(c.tid()); i < ne; i += static_cast<size_t>(c.nthr())) {
        const float s01 = c.ldf32(s, i, true);
        const float x2 = own2 ? ld(in, i, false) : ld(o, i, true);
        const float x3 = own2 ? ld(o, i, true) : ld(in, i, false);
        const float r = c.add(c.add(s01, x2), x3);
        if (f16) {
          c.stf16_rn(out, i, r);
        } else {
          c.stf32(out, i, r);
        }
      }
      c.sync();
    }
    ack(kPcLinkCross, 0);
    ack(kPcLinkPair, 0);
    push(kPcLinkPair, 1, out, ne * eb, false, nullptr);
    push(kPcLinkCross, 1, out, ne * eb, false, nullptr);
  }

  // Output bytes this block owns in round t (for the 0xFF fill after an abort).
  PC_HD void fill_round(uint32_t t) {
    auto* out = static_cast<uint8_t*>(a.out);
    if (pc_is_reduce(a.op)) {
      const size_t eb = pc_elem_bytes(a.op), pe = pc_ar_piece_elems(a.piece);
      const uint64_t e0 = (static_cast<uint64_t>(t) * static_cast<uint64_t>(a.slots) +
                           static_cast<uint64_t>(b)) * pe;
      if (e0 < a.n) c.fill_ff(out + e0 * eb, pc_min(pe, static_cast<size_t>(a.n - e0)) * eb);
      return;
    }
    const size_t S = static_cast<size_t>(a.n);
    const size_t off = static_cast<size_t>(t) * pc_round_bytes(a.piece, a.slots) +
                       static_cast<size_t>(b) * static_cast<size_t>(a.piece);
    if (off >= S) return;
    const size_t n = pc_min(static_cast<size_t>(a.piece), S - off);
    for (int r = 0; r < kPcRanks; ++r) c.fill_ff(out + static_cast<size_t>(r) * S + off, n);
  }
};

// One block (slot b) of one call: every round of the call, then the counter.
// A failed wait (timeout or abort word) stops the block; it then writes 0xFF to
// every output byte it owns in this call, so no caller ever sees stale data.
template <class C>
PC_HD void pc_run_block(C& c, const PcArgs& a, int b) {
  const uint32_t seq0 = c.load_ctr(a.ctr + b);
  const uint32_t rounds = pc_rounds(a.op, a.n, a.piece, a.slots);
  PcBlock<C> k{c, a, b, 0u, 0, !c.aborted()};
  for (uint32_t t = 0; t < rounds && k.ok; ++t) {
    k.tag = seq0 + t + 1u;
    k.par = static_cast<int>((seq0 + t) & 1u);
    if (pc_is_reduce(a.op)) {
      k.reduce_round(t);
    } else {
      k.copy_round(t, a.op == kPcAllGather);
    }
  }
  if (!k.ok) {
    for (uint32_t t = 0; t < rounds; ++t) k.fill_round(t);
  }
  c.sync();
  if (c.tid() == 0) c.store_ctr(a.ctr + b, seq0 + rounds);
}

#if !defined(PC_PROTOCOL_ONLY)
}  // namespace onecat::comm

#include "comm/comm_internal.hpp"

#include <string>

namespace onecat::comm {

struct PrefillCommState {
  PcMode mode = PcMode::OFF;
  size_t piece = kPcPieceDefault;
  int32_t slots = 0;                  // pieces per round (window)
  size_t max_bytes = kPcMaxCallBytes; // per-call cap (slice or tensor bytes)
  uint32_t ops = 0;
  bool ar_ok = false;                 // ranks {0,1} / {2,3} are the switch pairs
  bool bypass[4] = {};                // harness only: force the flat path on a rank
  int32_t pos[4] = {};                // rank -> position (pos^1 partner, pos^2 cross)
  int32_t dev[4] = {};
  void* a_buf[4] = {};                // in-pair inbox: VRAM (PAIR) or pinned host (HOST)
  void* b_host[4] = {};               // cross inbox, pinned host
  uint32_t* ack_host[4] = {};         // ack arrays, pinned host
  uint32_t* last[4] = {};             // VRAM
  uint32_t* ctr[4] = {};              // VRAM
  uint8_t* scratch[4] = {};           // VRAM, kPcRoundBytes
  uint32_t* abort_host = nullptr;     // pinned host, shared, sticky
  PcArgs args[4] = {};

  PrefillCommState() = default;
  PrefillCommState(const PrefillCommState&) = delete;
  PrefillCommState& operator=(const PrefillCommState&) = delete;
  ~PrefillCommState() { release(); }
  void release() noexcept;
};

struct P2PGroup;

// Init only: ONECAT_PREFILL_COMM = off (default) | host | pair,
// ONECAT_PREFILL_COMM_PIECE = 16384 | 32768 (default) | 65536 | 131072,
// ONECAT_PREFILL_COMM_OPS = comma list of ag, a2a, ar, ar16, ar32 (default all;
//   ar = ar16 + ar32),
// ONECAT_PREFILL_COMM_SLOTS = pieces per round, 2..64, power of two,
//   slots x piece <= 1 MiB (default 1 MiB / piece): the in-flight window,
// ONECAT_PREFILL_COMM_MAX_BYTES = largest slice / tensor taken (65536..64 MiB,
//   default 64 MiB); larger calls keep the flat path (safety ramp).
// ONECAT_HIER_TP4_DENY (M1 deny list) turns it off. Never fails the group.
void prefill_comm_setup(P2PGroup& g);
bool pc_parse_ops(const std::string& s, uint32_t* ops) noexcept;
bool pc_parse_piece(const std::string& s, size_t* piece) noexcept;
bool pc_parse_slots(const std::string& s, size_t piece, int32_t* slots) noexcept;
bool pc_parse_max_bytes(const std::string& s, size_t* max_bytes) noexcept;
// Size rule (identical on every rank): op = PcOp, n = slice bytes (all_gather /
// all_to_all) or elements (all_reduce).
bool prefill_comm_fits(int op, uint64_t n, size_t elem_bytes) noexcept;

// ONECAT_ERR_UNSUPPORTED (no error set): path off, op disabled or size outside the
// rule -> caller takes the flat path. ONECAT_ERR_ABORTED: sticky abort.
OnecatStatus prefill_bulk_all_gather(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_bytes, OnecatStream stream);
OnecatStatus prefill_bulk_all_to_all(OnecatComm comm, const void* send, void* recv,
                                     size_t slice_bytes, OnecatStream stream);
OnecatStatus prefill_bulk_all_reduce(OnecatComm comm, const void* send, void* recv, size_t count,
                                     OnecatDtype dtype, OnecatStream stream);
void preload_comm_prefill_bulk_module();
// Harness hooks (not on the hot path): force the flat path on this rank; rounds
// counted by block 0 on this rank (-1 when off).
void prefill_bulk_bypass(OnecatComm comm, bool on);
long long prefill_bulk_block0_rounds(OnecatComm comm);
#endif  // !PC_PROTOCOL_ONLY

}  // namespace onecat::comm
