// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Switch-aware pair-first TP4 AllGather / AllToAll for PCIe
// V100 boxes built from two PCIe switches with two GPUs each (no NVLink).
//
// Copy collectives only: bytes are moved, never combined, so the result is
// byte-identical to the flat host-mapped path by construction.
// Every hop is a pure push of self-tagged 8-byte words (6 payload bytes +
// 16-bit tag) over two kinds of links only: in-pair (p <-> p^1, same switch)
// and cross partner (p <-> p^2, other switch, direct P2P or pinned host RAM).
// The diagonal (p -> p^3) is never used: its data is forwarded by a pair
// member. Receivers spin with plain volatile 8-byte loads (bounded, sticky
// abort). See nvlink_hier_gather.cu for the protocol.
#pragma once

#include "comm/comm_internal.hpp"
#include "comm/nvlink_hier_chunk.cuh"

#include <cstddef>
#include <cstdint>

namespace onecat::comm {

inline constexpr int32_t kHgThreads = 128;
inline constexpr int32_t kHgMaxBlocks = 32;
// One unit = 6 payload bytes (3 x 16-bit halves) per 8-byte word.
inline constexpr int32_t kHgUnitBytes = 6;
inline constexpr int32_t kHgCapUnits = kHgMaxBlocks * kHgThreads;  // 4,096 units
// Engine cap: at most 20,480 bytes per rank slice (all_gather: the slice each
// rank contributes; all_to_all: the slice for one destination). Every DeepSeek
// V4.1 TP4 decode call is at most 16,448 bytes per slice. Cross-switch bytes
// per card per call stay <= 40,960 payload bytes (all_to_all sends two slices
// across), inside the M1 / M4 40 KiB envelope. Larger calls go flat.
inline constexpr size_t kHgMaxSliceBytes = 20480;
// Two classes (0 = all_gather, 1 = all_to_all), each with its own inbox
// region and per-block counters. Per class: 2 parities x 2 planes x units.
inline constexpr int32_t kHgClasses = 2;
inline constexpr size_t kHgPlaneWords = static_cast<size_t>(kHgCapUnits);
inline constexpr size_t kHgSlotWords = 2u * kHgPlaneWords;   // 2 planes
inline constexpr size_t kHgClassWords = 2u * kHgSlotWords;   // 2 parities
inline constexpr size_t kHgInboxBytes =
    static_cast<size_t>(kHgClasses) * kHgClassWords * sizeof(uint64_t);  // 256 KiB

// ONECAT_HIER_BIGCHUNK=x2 / x4 (nvlink_hier_chunk.cuh): multi-row launches of up
// to 40,960 / 81,920 bytes per slice need 54 / 107 blocks, so those settings use
// kernel instantiations with a 2x / 4x grid limit and inbox plane (512 KiB /
// 1 MiB per inbox). Off keeps the layout above unchanged.

enum class HierGatherMode : int32_t { OFF = 0, HOST_L2 = 1, P2P_L2 = 2 };

// Per-rank kernel arguments (pointers valid in that rank's device context).
struct HierGatherArgs {
  const void* in;
  void* out;
  uint64_t* a_mine;   // in-pair inbox (local VRAM): plane 0 direct, plane 1 forwarded
  uint64_t* b_mine;   // cross inbox: plane 0 direct, plane 1 to forward (all_to_all)
  uint64_t* a_peer;   // in-pair partner's in-pair inbox (P2P)
  uint64_t* b_cross;  // cross partner's cross inbox (P2P VRAM or pinned host)
  uint32_t* ctr;      // per-block call counters of this class (local VRAM)
  uint32_t* abort_flag;  // pinned host word shared by the 4 ranks (sticky)
  int32_t slice_bytes;   // bytes of this call per rank slice (<= kHgMaxSliceBytes)
  int32_t stride_bytes;  // bytes between rank slices in out (and in, all_to_all): the
                         // full slice; > slice_bytes only for a multi-row chunk
  int32_t rank;        // my rank (slice index)
  int32_t rank_q;      // in-pair partner's rank
  int32_t rank_x;      // cross partner's rank
  int32_t rank_y;      // cross partner's partner (diagonal) rank
};

struct HierGatherState {
  HierGatherMode mode = HierGatherMode::OFF;
  // ONECAT_HIER_MULTIROW=on: slices above kHgMaxSliceBytes up to
  // kHgMultiRowMaxSliceBytes run as <= 7 back-to-back in-cap calls on strided
  // sub-ranges of every slice (nvlink_hier_chunk.cuh).
  bool multirow = false;
  // ONECAT_HIER_BIGCHUNK factor (1 = off; 2 / 4 only together with multirow):
  // the multi-row per-launch cap is big x kHgMaxSliceBytes; the grid limit and
  // inbox plane (words) are big x kHgMaxBlocks and big x kHgCapUnits.
  int32_t big = 1;
  int32_t pos[kMaxP2PRanks] = {};  // rank -> position (pos^1 partner, pos^2 cross)
  int32_t dev[4] = {};
  uint64_t* a[4] = {};
  uint64_t* b_vram[4] = {};
  uint64_t* b_host[4] = {};
  uint32_t* ctr[4] = {};  // kHgClasses x (big x kHgMaxBlocks) per rank
  uint32_t* abort_host = nullptr;
  HierGatherArgs args[4][kHgClasses] = {};

  HierGatherState() = default;
  HierGatherState(const HierGatherState&) = delete;
  HierGatherState& operator=(const HierGatherState&) = delete;
  ~HierGatherState() { release(); }
  void release() noexcept;
};

struct P2PGroup;

// Init-time only: reads ONECAT_HIER_GATHER (off | host | p2p | auto), honours
// ONECAT_HIER_TP4_DENY, probes the switch topology and P2P links, allocates the
// inboxes. Never fails the group: on any problem the mode stays OFF and the
// flat host-mapped path is used.
void hier_gather_setup(P2PGroup& g);

// Pure eligibility rule (no GPU state): 2 <= slice_bytes <= kHgMaxSliceBytes,
// even, both pointers non-null and 2-byte aligned; all_to_all: send and recv
// do not overlap; all_gather: disjoint, or exactly in place (send ==
// recv + rank * slice_bytes).
bool hier_gather_call_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                           int32_t rank, bool all_to_all) noexcept;

// Pure multi-row rule (used only when ONECAT_HIER_MULTIROW=on): the same
// parity, alignment, overlap and in-place rules on the full slice, with
// kHgMaxSliceBytes < slice_bytes <= kHgMultiRowMaxSliceBytes. Chunk i covers
// bytes [off_i, off_i + len_i) of every rank slice (stride = slice_bytes), so
// every output byte is the same input byte as on the flat path.
bool hier_gather_multirow_fits(size_t slice_bytes, const void* send_buf, const void* recv_buf,
                               int32_t rank, bool all_to_all) noexcept;

// Return ONECAT_ERR_UNSUPPORTED (without setting an error) when the path is
// off or the call is not eligible, so the caller takes the flat path. Return
// ONECAT_ERR_ABORTED once any rank's bounded spin has timed out (sticky; every
// later kernel writes 0xFF bytes, the group must be recreated).
OnecatStatus hier_tp4_all_gather(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);
OnecatStatus hier_tp4_all_to_all(OnecatComm comm, const void* send_buf, void* recv_buf,
                                 size_t slice_bytes, OnecatStream stream);

void preload_comm_hier_gather_module();

// Harness/test hook: calls counted by block 0 of class `cls` (0 = all_gather,
// 1 = all_to_all) on this rank; -1 when the path is off. Device read, never on
// the hot path.
long long hier_gather_block0_calls(OnecatComm comm, int cls);

}  // namespace onecat::comm
