// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Switch-aware hierarchical TP4 AllReduce for PCIe V100 boxes
// built from two PCIe switches with two GPUs each (no NVLink full mesh).
//
// Level 1: in-pair exchange under one switch (direct P2P push).
// Level 2: pair partial sums cross the switches, either via pinned host RAM
//          (HOST_L2) or by direct cross-switch P2P push (P2P_L2).
// Level 3: in-pair forward of the final values.
// Every hop is a pure push of self-tagged 8-byte words (3 x FP16 + 16-bit tag,
// 1 x FP32 + 32-bit tag, or with ONECAT_HIER_TP4_F32PACK=1 3 x FP32 in 2 words with
// a 16-bit tag each); receivers spin with plain volatile 8-byte loads.
// See nvlink_hier_tp4.cu for the protocol and the flat fallback rules.
#pragma once

#include "comm/comm_internal.hpp"
#include "comm/nvlink_hier_chunk.cuh"
#include "comm/nvlink_hier_f32pack.cuh"

#include <cstddef>
#include <cstdint>

namespace onecat::comm {

inline constexpr int32_t kHierThreads = 128;
inline constexpr int32_t kHierMaxBlocks = 64;
inline constexpr int32_t kHierUnitElems = 3;
// Units (3 elements each) addressable by the largest grid: each thread owns
// one unit and forwards one partner unit.
inline constexpr int32_t kHierCapUnits = 2 * kHierMaxBlocks * kHierThreads;
inline constexpr size_t kHierMaxElems =
    static_cast<size_t>(kHierCapUnits) * kHierUnitElems;  // 49,152
// Engine cap: only calls of at most 40,960 payload bytes (20,480 FP16 or
// 10,240 FP32 elements) take the hierarchical path; the sizes the kernel could
// address beyond that (up to kHierMaxElems) were never soak-tested, so larger
// calls return UNSUPPORTED and go flat.
inline constexpr size_t kHierMaxBytes = 40960;
static_assert(kHierMaxBytes == kHierPlainArBytes);
// Words per parity slot (<= 3 words per unit).
inline constexpr size_t kHierSlotWords = static_cast<size_t>(kHierCapUnits) * 3u;
// FP16 and FP32 calls never share inbox words or call counters: each word
// layout (class) has its own 2-parity inbox region and its own per-block
// counters, so a stale word of one format can never carry a tag the other
// format waits for (tags of different widths alias otherwise).
inline constexpr int32_t kHierClasses = 2;  // 0 = FP16 (exact or fast), 1 = FP32
inline constexpr size_t kHierClassWords = 2u * kHierSlotWords;  // 2 parities
inline constexpr size_t kHierInboxBytes =
    static_cast<size_t>(kHierClasses) * kHierClassWords * sizeof(uint64_t);  // 1.5 MiB

enum class HierTp4Mode : int32_t { OFF = 0, HOST_L2 = 1, P2P_L2 = 2 };

// Per-rank kernel arguments (all pointers valid in that rank's device context).
struct HierTp4Args {
  const void* in;
  void* out;
  uint64_t* l1_mine;   // local VRAM: partner's raw inputs for my own units
  uint64_t* l2_mine;   // local VRAM (P2P_L2) or pinned host (HOST_L2)
  uint64_t* l3_mine;   // local VRAM: partner's finals for its own units
  uint64_t* l1_peer;   // in-pair partner's L1 inbox (P2P)
  uint64_t* l3_peer;   // in-pair partner's L3 inbox (P2P)
  uint64_t* l2_cross;  // cross partner's L2 inbox (P2P VRAM or pinned host)
  uint32_t* ctr;       // per-block call counters of this class (local VRAM)
  uint32_t* abort_flag;  // pinned host word shared by the 4 ranks (sticky)
  int32_t count;
  int32_t own_bit;     // position & 1
  int32_t pos;         // position 0..3
  const void* add;     // FP16 addend of the fused shared + routed add, else unused
};

struct HierTp4State {
  HierTp4Mode mode = HierTp4Mode::OFF;
  bool exact = true;  // single FP16 rounding (raw pair inputs cross on level 2)
  // ONECAT_HIER_MULTIROW=on: calls above kHierMaxBytes up to kHierArMultiRowMaxBytes
  // run as <= 4 back-to-back in-cap calls (nvlink_hier_chunk.cuh).
  bool multirow = false;
  // ONECAT_HIER_TP4_F32PACK=1: FP32 calls use the packed wire (nvlink_hier_f32pack.cuh)
  // in the class-1 inboxes; the plain FP32 kernel then never runs on this group, so the
  // two word layouts never share an inbox and no extra memory is needed.
  HierF32PackSwitch f32pack;
  // ONECAT_HIER_TP4_BARE=1 (needs P2P_L2 and exact): all calls use the tag-free wire
  // (nvlink_hier_bare.cuh) in the same inboxes; the tagged kernels then never run.
  bool bare = false;
  int32_t pos[kMaxP2PRanks] = {};  // rank -> position (pos^1 partner, pos^2 cross)
  int32_t dev[4] = {};
  uint64_t* l1[4] = {};
  uint64_t* l3[4] = {};
  uint64_t* l2_vram[4] = {};
  uint64_t* l2_host[4] = {};
  uint32_t* ctr[4] = {};  // kHierClasses x kHierMaxBlocks per rank
  uint32_t* abort_host = nullptr;
  HierTp4Args args[4][kHierClasses] = {};

  HierTp4State() = default;
  HierTp4State(const HierTp4State&) = delete;
  HierTp4State& operator=(const HierTp4State&) = delete;
  ~HierTp4State() { release(); }
  void release() noexcept;
};

struct P2PGroup;

// Init-time only: reads ONECAT_HIER_TP4* env, probes the switch topology and
// P2P paths, allocates inboxes. Never fails the group: on any problem the mode
// stays OFF and the flat host-mapped path is used.
void hier_tp4_setup(P2PGroup& g);

// Pure size/dtype eligibility: FP16 or FP32, 1 <= count, count * elem_size <=
// kHierMaxBytes. Callers outside hier_tp4_all_reduce (fused norm) use it to
// skip the hierarchical attempt; hier_tp4_all_reduce applies it itself.
bool hier_tp4_call_fits(size_t count, OnecatDtype dtype) noexcept;

// Pure multi-row rule (used only when ONECAT_HIER_MULTIROW=on): FP16 or FP32,
// kHierMaxBytes < count * elem_size <= kHierArMultiRowMaxBytes, both pointers
// non-null and naturally aligned, and send == recv or the two ranges disjoint.
// Such a call runs as hier_chunk_plan(...) back-to-back in-cap calls on
// consecutive sub-ranges; the all-reduce is element-wise, so every element gets
// the same value as from one unchunked hierarchical call.
bool hier_tp4_multirow_fits(size_t count, OnecatDtype dtype, const void* send_buf,
                            const void* recv_buf) noexcept;

// Returns ONECAT_ERR_UNSUPPORTED (without setting an error) when the call is
// not eligible, so the caller falls through to the flat path. Chunked
// (multi-row) calls are checked in full before the first chunk is launched;
// after that only ONECAT_OK or an error (never UNSUPPORTED) is returned, so a
// caller never runs the flat path over a partly reduced in-place buffer. Returns
// ONECAT_ERR_ABORTED once any rank's bounded spin has timed out: the abort is
// sticky, every later kernel writes NaN outputs, and the group must be
// recreated.
OnecatStatus hier_tp4_all_reduce(OnecatComm comm, const void* send_buf,
                                 void* recv_buf, size_t count,
                                 OnecatDtype dtype, OnecatStream stream);

// Launches of word class `cls` (0 = FP16, 1 = FP32) block 0 of this rank has run since
// the group was made; -1 when the path is off. Synchronous device read: harness only.
long long hier_tp4_block0_calls(OnecatComm comm, int cls);
// Wire state of the group: bit 0 = packed FP32, bit 1 = its fused add, bit 2 = tag-free wire.
// Harness only.
int hier_tp4_f32pack_state(OnecatComm comm);

void preload_comm_hier_module(bool f32pack);

// Tag-free wire (nvlink_hier_bare.cu). Setup marks every inbox slot empty; launch runs one
// in-cap call with this rank's class arguments.
bool hier_bare_setup(HierTp4State& h);
OnecatStatus hier_bare_launch(const HierTp4Args& h, const void* send_buf, void* recv_buf,
                              size_t count, bool f32, const void* addend, OnecatStream stream);
void preload_comm_hier_bare_module();

}  // namespace onecat::comm
