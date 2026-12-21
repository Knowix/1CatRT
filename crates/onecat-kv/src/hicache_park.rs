// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — exact host layout of the L2 HiCache for models whose state snapshot is much
// larger than a KV block (DeepSeek-V4.1: 5.9 MB snapshot against 27.2 KB per block).
//
// The generic layout charges 1/16 snapshot to every block and lets a rank allocate one snapshot
// buffer per block that ever carried one, so pinned RAM has no real limit. The park layout has two
// fixed pools instead: KV slots and `state_cap` snapshot buffers. When a snapshot leaves the index (its
// block was evicted from RAM, or a newer snapshot needs the buffer) the index emits a RELEASE op, and
// the rank returns the buffer. Ops are executed in order, so a rank never holds more than `state_cap`.
//
// With DCP a block lives on one rank only. Slot ids are then `local * shards + shard`, so each rank
// stores only its own blocks (`slot / shards`) and no RAM is reserved for blocks of other ranks.

use std::collections::{HashSet, VecDeque};

use crate::block_pool::PagedKvPool;
use crate::hicache::{HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, L2HostHiCache};

/// Fixed pools of the park layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParkLayout {
    /// KV block slots of one shard (= of one rank).
    pub kv_slots_per_shard: usize,
    /// Snapshot buffers of every rank.
    pub state_slots: usize,
    /// DCP size (1: every rank stores every block).
    pub shards: usize,
}

impl ParkLayout {
    pub fn total_kv_slots(&self) -> usize {
        self.kv_slots_per_shard * self.shards.max(1)
    }
}

/// Book-keeping of the park layout inside [`L2HostHiCache`].
#[derive(Debug)]
pub(crate) struct ParkIndex {
    pub(crate) layout: ParkLayout,
    /// Hashes of the entries that own a snapshot buffer.
    pub(crate) states: HashSet<u64>,
    /// L2 slots whose snapshot buffer the ranks must return, oldest first.
    pub(crate) released: Vec<usize>,
    free: Vec<VecDeque<usize>>,
    next: Vec<usize>,
}

impl ParkIndex {
    pub(crate) fn new(layout: ParkLayout) -> Self {
        let shards = layout.shards.max(1);
        Self {
            layout: ParkLayout { shards, ..layout },
            states: HashSet::new(),
            released: Vec::new(),
            free: vec![VecDeque::new(); shards],
            next: vec![0; shards],
        }
    }

    /// A free KV slot of `shard`, without evicting anything.
    pub(crate) fn take_slot(&mut self, shard: usize) -> Option<usize> {
        let shards = self.layout.shards;
        let shard = shard % shards;
        if let Some(slot) = self.free[shard].pop_front() {
            return Some(slot);
        }
        let local = self.next[shard];
        (local < self.layout.kv_slots_per_shard).then(|| {
            self.next[shard] += 1;
            local * shards + shard
        })
    }

    pub(crate) fn free_slot(&mut self, slot: usize) {
        self.free[slot % self.layout.shards].push_back(slot);
    }

    /// The entry `hash` in `slot` no longer has a snapshot.
    pub(crate) fn drop_state(&mut self, hash: u64, slot: usize) {
        if self.states.remove(&hash) {
            self.released.push(slot);
        }
    }
}

/// `true` for an op that only returns the snapshot buffer of `l2_slot_id`.
pub fn is_state_release(op: &HiCacheEvictOp) -> bool {
    op.l1_block_id == HICACHE_SKIP_KV_EVICT_L1_BLOCK && op.gdn_snapshot_slot.is_none()
}

impl PagedKvPool {
    /// Enables the L2 host tier with the exact park layout.
    pub fn enable_park(&mut self, layout: ParkLayout, bytes_per_block: usize) {
        self.hicache = (layout.total_kv_slots() > 0 && layout.state_slots > 0).then(|| {
            L2HostHiCache::new(layout.total_kv_slots() * bytes_per_block, bytes_per_block)
                .with_dcp_size(self.dcp_size)
                .with_park_layout(layout)
        });
    }

    /// Whether the L2 tier uses the park layout.
    pub fn is_parked_layout(&self) -> bool {
        self.hicache.as_ref().is_some_and(L2HostHiCache::is_park)
    }

    /// Park layout only: marks the parked blocks a request is about to restore as the most recent ones,
    /// so that parking another conversation to make room does not push them out of RAM first.
    pub fn touch_parked(&mut self, hashes: &[u64]) {
        if let Some(l2) = self.hicache.as_mut().filter(|l2| l2.is_park()) {
            for &h in hashes {
                l2.touch(h);
            }
        }
    }

    /// Plans the D2H copy of an evicted KV block, after the buffer releases it caused.
    pub(crate) fn offload_block(&mut self, block_hash: u64, phys_id: usize) {
        let Some(l2) = self.hicache.as_mut() else {
            return;
        };
        let op = l2.record_evict(block_hash, phys_id, None, None);
        self.push_state_releases();
        self.pending_evict_ops.extend(op);
    }

    /// Queues the snapshot-buffer releases of the park layout.
    pub(crate) fn push_state_releases(&mut self) {
        let Some(l2) = self.hicache.as_mut() else {
            return;
        };
        for l2_slot_id in l2.take_released_states() {
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash: 0,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id,
                gdn_snapshot_slot: None,
            });
        }
    }

    /// Park layout of [`Self::attach_evicted_gdn_snapshot`]: always a separate snapshot-only op, so
    /// that it runs after the releases that made room for it.
    pub(crate) fn attach_parked_state(&mut self, block_hash: u64, gpu_slot: usize) -> bool {
        let Some(l2) = self.hicache.as_mut() else {
            return false;
        };
        let had = l2.has_gdn_snapshot(block_hash);
        let ok = l2.attach_gdn_snapshot(block_hash, gpu_slot, None);
        let slot = l2.slot_of(block_hash);
        self.push_state_releases();
        if ok
            && !had
            && let Some(l2_slot_id) = slot
        {
            self.pending_evict_ops.push(HiCacheEvictOp {
                block_hash,
                l1_block_id: HICACHE_SKIP_KV_EVICT_L1_BLOCK,
                l2_slot_id,
                gdn_snapshot_slot: Some(gpu_slot),
            });
        }
        ok
    }
}

#[cfg(test)]
#[path = "hicache_park_tests.rs"]
mod tests;
