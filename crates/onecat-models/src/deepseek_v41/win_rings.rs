// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec-graphs — window-ring storage and the KV floor of the state/KV sizing.
//
// G5 (2026-12-19, 16K context, DSpark reserve ~905 MiB/rank on top of the 2,048 MiB headroom) failed
// at load: KV capacity 8,640 tokens on rank 1. With the reserve the margin above the headroom at
// sizing time is only ~84-106 MiB per rank, and two things ate it before the KV pool was sized:
//   1. the prefix-snapshot resolver sizes its slots from that whole margin and does not know the KV
//      pool still has to hold `max_context` tokens;
//   2. the window rings are one allocation per layer (~1.3-1.6 MiB at 9-11 total slots), and the
//      device allocator rounds each up to 2 MiB: 40 x 2 = 80 MiB measured (`d_used_mib="+80.0"` on
//      every rank) where the resolver budgeted ~55 MiB.
// Fix, only when the drafter reserve is active (default path unchanged): the rings live in ONE
// pooled allocation (`WinRings::alloc(.., pooled = true)`), and the resolver sees
// `headroom + kv_floor_bytes(max_context)`, so prefix snapshots never take the bytes one full
// context needs. `win_rings_tests.rs` replays the G5 rank-1 numbers through both paths.

use std::ffi::c_void;

use anyhow::Result;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_plan::SM70ExecutionPlan;

use super::types::DSV41_WIN_RING_LEN;

/// Device allocation granule for buffers of 1 MiB and more (cudaMalloc rounds them to 2 MiB).
pub(super) const DEVICE_ALLOC_GRANULE: usize = 2 << 20;

/// Bytes of one state slot in one layer's window ring: [144, 512] FP16.
pub(super) const WIN_RING_SLOT_BYTES: usize = (DSV41_WIN_RING_LEN as usize) * 512 * 2;

/// Rounds an allocation the way the device allocator charges it (only sizes >= 1 MiB).
pub(super) fn charged_bytes(nbytes: usize) -> usize {
    if nbytes < (1 << 20) {
        nbytes
    } else {
        nbytes.div_ceil(DEVICE_ALLOC_GRANULE) * DEVICE_ALLOC_GRANULE
    }
}

/// Device bytes the window rings cost: `num_layers` buffers of `total_slots` slots, or one pool.
pub(super) fn ring_charged_bytes(total_slots: usize, num_layers: usize, pooled: bool) -> usize {
    let per_layer = total_slots * WIN_RING_SLOT_BYTES;
    if pooled {
        charged_bytes(per_layer * num_layers)
    } else {
        charged_bytes(per_layer) * num_layers
    }
}

/// Bytes the INT8+DCP KV pool needs so that `usable_kv_blocks` (as `usable_kv_blocks_for`
/// computes it) covers one `max_context` sequence: ceil(blocks / dcp) physical blocks + 1 (the
/// `- 1` there is the dummy block).
pub(super) fn kv_floor_bytes(
    max_context: usize,
    block_size: usize,
    dcp_size: usize,
    bytes_per_phys_block: usize,
) -> u64 {
    let blocks = max_context.div_ceil(block_size.max(1));
    let phys = blocks.div_ceil(dcp_size.max(1)) + 1;
    (phys * bytes_per_phys_block) as u64
}

/// Bytes of one physical KV block over all compressed caches: per comp row INT8 KV (512 B + 8 FP32
/// scales) + INT8 indexer K (128 B + 2 FP32 scales) = 680 B.
pub(super) fn kv_bytes_per_phys_block(comp_cache_ratios: &[i32], block_size: usize) -> usize {
    comp_cache_ratios
        .iter()
        .map(|&r| (block_size / (r.max(1) as usize)) * (512 + 8 * 4 + 128 + 2 * 4))
        .sum()
}

/// KV floor handed to the prefix-slot resolver: one full `max_context` when the DSpark reserve is
/// active or W18 no-DCP holds the whole KV per rank (`gate`), else 0 (default sizing unchanged).
pub(super) fn kv_floor_for(
    gate: bool,
    plan: &SM70ExecutionPlan,
    dcp_size: usize,
    bytes_per_phys_block: usize,
) -> u64 {
    if !gate {
        return 0;
    }
    kv_floor_bytes(
        plan.max_context,
        plan.block_size,
        dcp_size,
        bytes_per_phys_block,
    )
}

/// `usable_kv_blocks` of the KV sizing in `init.rs`: whole physical blocks of `avail_for_kv`,
/// minus one, times dcp, capped at 2.25M and aligned down to a multiple of dcp.
pub(super) fn usable_kv_blocks_for(
    avail_for_kv: u64,
    bytes_per_phys_block: usize,
    dcp_size: usize,
) -> usize {
    let dcp = dcp_size.max(1);
    let max_safe_phys = (avail_for_kv as usize)
        .checked_div(bytes_per_phys_block)
        .unwrap_or(65_536);
    let raw = max_safe_phys
        .saturating_sub(1)
        .saturating_mul(dcp)
        .min(2_250_000);
    (raw / dcp) * dcp
}

/// Per-layer window rings `[total_slots, 144, 512]` FP16: one buffer per layer (default), or one
/// pooled buffer with a layer stride (DSpark reserve active). Same addresses inside a layer.
pub(super) struct WinRings {
    bufs: Vec<DeviceBuffer>,
    /// Per layer: (buffer index, byte offset).
    at: Vec<(usize, usize)>,
}

impl WinRings {
    pub(super) fn alloc(
        sess: &Session,
        num_layers: usize,
        layer_bytes: usize,
        pooled: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        let mut bufs = Vec::new();
        let mut at = Vec::with_capacity(num_layers);
        if pooled {
            bufs.push(sess.alloc_zeroed(layer_bytes * num_layers, stream)?);
            at.extend((0..num_layers).map(|i| (0, i * layer_bytes)));
        } else {
            for i in 0..num_layers {
                bufs.push(sess.alloc_zeroed(layer_bytes, stream)?);
                at.push((i, 0));
            }
        }
        Ok(Self { bufs, at })
    }

    pub(super) fn len(&self) -> usize {
        self.at.len()
    }

    pub(super) fn ptr(&self, layer: usize) -> *const c_void {
        let (b, o) = self.at[layer];
        self.bufs[b].offset_ptr(o)
    }

    pub(super) fn mut_ptr(&self, layer: usize) -> *mut c_void {
        let (b, o) = self.at[layer];
        self.bufs[b].offset_mut_ptr(o)
    }

    pub(super) fn dev(&self, layer: usize, byte_off: usize) -> DevicePtr {
        let (b, o) = self.at[layer];
        DevicePtr::from_buf_offset(&self.bufs[b], o + byte_off)
    }

    pub(super) fn dev_mut(&self, layer: usize, byte_off: usize) -> DeviceMutPtr {
        let (b, o) = self.at[layer];
        DeviceMutPtr::from_buf_offset(&self.bufs[b], o + byte_off)
    }
}

#[cfg(test)]
#[path = "win_rings_tests.rs"]
mod tests;
