// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — DeepSeek-V4.1 host copies for the L2 host tier (`--hicache-gb`, default 0 = off).
//
// What a parked conversation needs, per rank:
//   - its compressed KV blocks: latent codes + scales and index-key codes + scales of each of the 4
//     compressed caches (INT8: 27,200 B per 16-token block; packed 4-bit: 16,960 or 14,240 B);
//   - one state snapshot: the 144-row FP16 window ring of every layer and the FP32 partial state of
//     every ratio-2 compressor (`copy_prefix_state_slots` copies the same set).
// Not copied, because a restore from a GPU snapshot does not carry them either: the DSpark context
// rings (zeroed on every restore) and the Engram 3-token history (seeded from the prompt tokens).
//
// Both copies are plain byte copies over the host path. No kernel runs and nothing is converted, so
// a restored block or snapshot is the same bytes. With DCP a rank copies only the blocks it owns.

use std::cell::RefCell;

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, HostMutPtr, HostPtr, OnecatStream};
use onecat_plan::Dsv41KvFormat;

use super::DeepseekV41Rank;
use super::localkv_plan::keep_after_refill;
use super::win_rings::WIN_RING_SLOT_BYTES;

/// Bytes of one compressor (C2) partial state: `[2, 512]` FP32.
const C2_SLOT_BYTES: usize = 2 * 512 * 4;
/// Buffers of one compressed cache: latent codes, latent scales, index-key codes, index-key scales
/// (`Dsv41KvFormat::row_bytes` order).
const BUFS: usize = 4;

thread_local! {
    /// Virtual KV blocks this rank thread refilled from host RAM and has not yet told the block tracks about.
    static KV_REFILLED: RefCell<Vec<i32>> = const { RefCell::new(Vec::new()) };
}

/// One contiguous device range of a block or snapshot and its place in the packed host slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Segment {
    /// KV: index `cache * 4 + kind`. State: ring layer, then compressor states.
    pub buf: usize,
    pub device_off: usize,
    pub host_off: usize,
    pub bytes: usize,
}

/// Owned physical block of virtual block `vb`, or `None` when another DCP rank owns it.
pub(super) fn owned_block(vb: usize, dcp_size: usize, dcp_rank: usize) -> Option<usize> {
    let dcp = dcp_size.max(1);
    (vb % dcp == dcp_rank).then_some(vb / dcp)
}

/// The packed layout of physical block `phys` over all compressed caches.
pub(super) fn block_segments(
    ratios: &[i32],
    block_size: i32,
    fmt: Dsv41KvFormat,
    phys: usize,
) -> Vec<Segment> {
    let mut out = Vec::with_capacity(ratios.len() * BUFS);
    let mut host_off = 0usize;
    for (c, &r) in ratios.iter().enumerate() {
        let rows = (block_size / r.max(1)) as usize;
        for (kind, row) in fmt.row_bytes().iter().enumerate() {
            let bytes = rows * row;
            out.push(Segment {
                buf: c * BUFS + kind,
                device_off: phys * bytes,
                host_off,
                bytes,
            });
            host_off += bytes;
        }
    }
    out
}

/// The packed layout of state slot `slot`: window rings first, then the compressor states.
pub(super) fn state_segments(ring_layers: usize, c2_states: usize, slot: usize) -> Vec<Segment> {
    let ring = (0..ring_layers).map(|l| (l, WIN_RING_SLOT_BYTES));
    let c2 = (0..c2_states).map(|c| (ring_layers + c, C2_SLOT_BYTES));
    let mut host_off = 0usize;
    ring.chain(c2)
        .map(|(buf, bytes)| {
            let s = Segment {
                buf,
                device_off: slot * bytes,
                host_off,
                bytes,
            };
            host_off += bytes;
            s
        })
        .collect()
}

fn total_bytes(segments: &[Segment]) -> usize {
    segments.iter().map(|s| s.bytes).sum()
}

/// Scheduler snapshot slot -> this rank's physical state slot. Only snapshot slots are ever parked.
pub(super) fn physical_snapshot_slot(
    slot: usize,
    logical_start: usize,
    physical_start: usize,
    num_slots: usize,
) -> Result<usize> {
    ensure!(
        slot >= logical_start && slot - logical_start < num_slots,
        "DSV41 host park: slot {slot} is not a snapshot slot ({logical_start}..{})",
        logical_start + num_slots
    );
    Ok(slot - logical_start + physical_start)
}

/// Virtual blocks refilled from host RAM since the last call (this rank thread).
pub(super) fn take_kv_refilled() -> Vec<i32> {
    KV_REFILLED.with(RefCell::take)
}

/// Direction and host address of a packed copy.
#[derive(Clone, Copy)]
enum Copy {
    ToHost(HostMutPtr),
    FromHost(HostPtr),
}

impl DeepseekV41Rank {
    pub(super) fn park_block_bytes(&self) -> usize {
        total_bytes(&block_segments(
            &self.comp_cache_ratios,
            self.block_size,
            self.kv_fmt,
            0,
        ))
    }

    /// Bytes of one snapshot; 0 (no host tier) for a pipeline split or without snapshot slots.
    pub(super) fn park_state_bytes(&self) -> usize {
        if self.pp_size > 1 || self.num_prefix_slots == 0 {
            return 0;
        }
        total_bytes(&self.park_state_segments(0))
    }

    fn park_state_segments(&self, slot: usize) -> Vec<Segment> {
        state_segments(
            self.win_ring_caches.len(),
            self.c2_partial_states.len(),
            slot,
        )
    }

    fn park_kv_buffer(&self, index: usize) -> &DeviceBuffer {
        let cache = index / BUFS;
        match index % BUFS {
            0 => &self.comp_kv_i8[cache],
            1 => &self.comp_kv_scales[cache],
            2 => &self.k_idx_i8[cache],
            _ => &self.k_idx_scales[cache],
        }
    }

    fn park_copy_block(
        &self,
        vb: usize,
        copy: Copy,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        ensure!(
            vb < self.usable_kv_blocks,
            "DSV41 host park: block {vb} of {}",
            self.usable_kv_blocks
        );
        let mut copied = 0;
        if let Some(phys) = owned_block(vb, self.dcp_size, self.dcp_rank) {
            for s in block_segments(&self.comp_cache_ratios, self.block_size, self.kv_fmt, phys) {
                let buf = self.park_kv_buffer(s.buf);
                ensure!(
                    s.device_off + s.bytes <= buf.len(),
                    "DSV41 host park: block {vb} past its KV buffer"
                );
                copy_segment(
                    DeviceMutPtr::from_buf_offset(buf, s.device_off),
                    &s,
                    copy,
                    dma,
                )?;
                copied += s.bytes;
            }
        }
        ops_mem::event_record(done, dma)?;
        Ok(copied)
    }

    fn park_copy_state(
        &self,
        slot: usize,
        copy: Copy,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        let phys = physical_snapshot_slot(
            slot,
            crate::ModelRunner::gdn_prefix_slot_start(self).max(0) as usize,
            self.prefix_slot_start.max(0) as usize,
            self.num_prefix_slots,
        )?;
        let segments = self.park_state_segments(phys);
        let layers = self.win_ring_caches.len();
        for s in &segments {
            let device = if s.buf < layers {
                self.win_ring_caches.dev_mut(s.buf, s.device_off)
            } else {
                DeviceMutPtr::from_buf_offset(&self.c2_partial_states[s.buf - layers], s.device_off)
            };
            copy_segment(device, s, copy, dma)?;
        }
        ops_mem::event_record(done, dma)?;
        Ok(total_bytes(&segments))
    }

    pub(super) fn park_kv_out(
        &self,
        vb: usize,
        dst: HostMutPtr,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_copy_block(vb, Copy::ToHost(dst), dma, done)
    }

    pub(super) fn park_kv_in(
        &self,
        src: HostPtr,
        vb: usize,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        KV_REFILLED.with_borrow_mut(|v| v.push(vb as i32));
        self.park_copy_block(vb, Copy::FromHost(src), dma, done)
    }

    pub(super) fn park_state_out(
        &self,
        slot: usize,
        dst: HostMutPtr,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_copy_state(slot, Copy::ToHost(dst), dma, done)
    }

    pub(super) fn park_state_in(
        &self,
        src: HostPtr,
        slot: usize,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_copy_state(slot, Copy::FromHost(src), dma, done)
    }

    /// Tells everything that tracks pool blocks by id which of them were refilled from host RAM. Runs before
    /// every state restore AND before every step: when a returning chat is stopped, or its first chunk has to
    /// wait, the scheduler sends its KV blocks with another chat's step, which restores no state. The prefill
    /// KV shadow (`ONECAT_PREFILL_LOCALKV`, DCP only) goes only if one of its own blocks was refilled. The
    /// decode copies (`ONECAT_DSV41_LOCALCOPY`) are tracked by the same ids; all of them go.
    pub(super) fn park_note_refilled(&mut self) {
        let blocks = take_kv_refilled();
        if !blocks.is_empty() {
            self.localkv.track = keep_after_refill(self.localkv.track.take(), &blocks);
            self.localcopy.pool_refilled();
        }
    }
}

fn copy_segment(device: DeviceMutPtr, s: &Segment, copy: Copy, dma: OnecatStream) -> Result<()> {
    match copy {
        Copy::ToHost(dst) => ops_mem::memcpy_d2h_host_async(
            dst.byte_add(s.host_off),
            DevicePtr::from_raw_u64(device.as_u64()),
            s.bytes,
            dma,
        ),
        Copy::FromHost(src) => {
            ops_mem::memcpy_h2d_host_async(device, src.byte_add(s.host_off), s.bytes, dma)
        }
    }
}

#[cfg(test)]
#[path = "host_park_tests.rs"]
mod tests;
