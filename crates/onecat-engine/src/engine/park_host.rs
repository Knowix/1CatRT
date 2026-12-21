// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — rank side of the exact L2 park layout (DeepSeek-V4.1, `--hicache-gb`).
//
// Two pinned slabs of fixed size are allocated at load: KV slots and snapshot buffers. Nothing is
// allocated while serving. `ParkSlots` turns the scheduler's ops into an ordered copy list (plain
// book-keeping, tested without a GPU); `ParkHost` runs that list on its own stream over the flat host
// path. The compute stream waits for the copies, so they never overlap a P2P transfer.

use std::collections::HashMap;
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use onecat_kv::{
    HICACHE_SKIP_KV_EVICT_L1_BLOCK, HiCacheEvictOp, HiCachePrefetchOp, ParkLayout, is_state_release,
};
use onecat_models::ModelRunner;
use onecat_models::blocks::PagedKvArena;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Event, OnecatStream, PinnedBuf, Session, Stream};
use onecat_plan::{ModelConfig, ModelFamily, SM70ExecutionPlan};
use tracing::{info, warn};

use super::rank_worker_init::RankHiCacheHost;
use super::types::hicache_per_rank_bytes;

/// Host RAM that must stay available after a rank allocated its slabs (OS, Engram table pages).
const MIN_HOST_AVAILABLE_BYTES: u64 = 8 << 30;
/// One snapshot buffer is budgeted per this many tokens, the engine's periodic checkpoint distance.
const TOKENS_PER_PARKED_STATE: usize = crate::scheduler::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;

/// Splits `per_rank_bytes` into KV slots and snapshot buffers. `None`: the family uses the generic
/// layout, or the budget does not hold one snapshot with its KV. Scheduler and ranks both call this.
pub(super) fn park_layout(
    family: ModelFamily,
    per_rank_bytes: usize,
    kv_block_bytes: usize,
    state_bytes: usize,
    block_size: usize,
    dcp_size: usize,
) -> Option<ParkLayout> {
    if !family.uses_host_park_layout() || kv_block_bytes == 0 || state_bytes == 0 {
        return None;
    }
    let shards = dcp_size.max(1);
    let blocks_per_state = (TOKENS_PER_PARKED_STATE / block_size.max(1)).div_ceil(shards);
    let unit = blocks_per_state * kv_block_bytes + state_bytes;
    let state_slots = per_rank_bytes / unit;
    if state_slots == 0 {
        return None;
    }
    Some(ParkLayout {
        kv_slots_per_shard: (per_rank_bytes - state_slots * state_bytes) / kv_block_bytes,
        state_slots,
        shards,
    })
}

/// One planned copy. `kv` is this rank's KV slot, `buf` a snapshot buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ParkCopy {
    KvOut { block: usize, kv: usize },
    StateOut { slot: usize, buf: usize },
    KvIn { kv: usize, block: usize },
    StateIn { buf: usize, slot: usize },
}

/// Which snapshot buffer belongs to which L2 slot.
#[derive(Debug)]
pub(super) struct ParkSlots {
    layout: ParkLayout,
    state_of: HashMap<usize, usize>,
    free: Vec<usize>,
}

impl ParkSlots {
    pub(super) fn new(layout: ParkLayout) -> Self {
        Self {
            layout,
            state_of: HashMap::new(),
            free: (0..layout.state_slots).rev().collect(),
        }
    }

    fn kv_slot(&self, l2_slot: usize, block: usize) -> Result<usize> {
        let shards = self.layout.shards;
        ensure!(
            l2_slot < self.layout.total_kv_slots() && l2_slot % shards == block % shards,
            "host park: block {block} in L2 slot {l2_slot} ({:?})",
            self.layout
        );
        Ok(l2_slot / shards)
    }

    /// Ordered copies of one step: all parks, then all restores.
    pub(super) fn plan(
        &mut self,
        evict: &[HiCacheEvictOp],
        prefetch: &[HiCachePrefetchOp],
    ) -> Result<Vec<ParkCopy>> {
        let mut out = Vec::with_capacity(evict.len() + prefetch.len() + 2);
        for op in evict {
            if is_state_release(op) {
                self.free.extend(self.state_of.remove(&op.l2_slot_id));
                continue;
            }
            if op.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK {
                out.push(ParkCopy::KvOut {
                    block: op.l1_block_id,
                    kv: self.kv_slot(op.l2_slot_id, op.l1_block_id)?,
                });
            }
            if let Some(slot) = op.gdn_snapshot_slot {
                let buf = match self.state_of.get(&op.l2_slot_id) {
                    Some(&b) => b,
                    None => {
                        let Some(b) = self.free.pop() else {
                            bail!("host park: more than {} snapshots", self.layout.state_slots);
                        };
                        self.state_of.insert(op.l2_slot_id, b);
                        b
                    }
                };
                out.push(ParkCopy::StateOut { slot, buf });
            }
        }
        for op in prefetch {
            out.push(ParkCopy::KvIn {
                kv: self.kv_slot(op.l2_slot_id, op.dst_l1_block_id)?,
                block: op.dst_l1_block_id,
            });
            if let Some(slot) = op.dst_gdn_snapshot_slot {
                let Some(&buf) = self.state_of.get(&op.l2_slot_id) else {
                    bail!("host park: L2 slot {} holds no snapshot", op.l2_slot_id);
                };
                out.push(ParkCopy::StateIn { buf, slot });
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct ParkTotals {
    kv_out: u64,
    states_out: u64,
    kv_in: u64,
    states_in: u64,
    bytes_out: u64,
    bytes_in: u64,
}

/// Pinned slabs and DMA stream of one rank.
pub(super) struct ParkHost {
    slots: ParkSlots,
    kv: PinnedBuf<u8>,
    states: PinnedBuf<u8>,
    kv_block_bytes: usize,
    state_bytes: usize,
    rank: usize,
    totals: ParkTotals,
    dma_stream: Stream,
    compute_ready: Event,
    dma_done: Event,
}

/// `MemAvailable` of `/proc/meminfo` in bytes.
fn parse_mem_available(meminfo: &str) -> Option<u64> {
    let line = meminfo.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let kib: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kib * 1024)
}

fn check_host_ram(needed: u64, available: Option<u64>) -> Result<()> {
    if let Some(avail) = available {
        ensure!(
            avail >= needed.saturating_add(MIN_HOST_AVAILABLE_BYTES),
            "host park: a rank needs {} MiB of pinned RAM and {} MiB must stay available, but only \
             {} MiB are; lower --hicache-gb",
            needed >> 20,
            MIN_HOST_AVAILABLE_BYTES >> 20,
            avail >> 20
        );
    }
    Ok(())
}

impl ParkHost {
    fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        plan: &SM70ExecutionPlan,
        family: ModelFamily,
        runner: &dyn ModelRunner,
    ) -> Result<Option<Self>> {
        if !plan.enable_prefix_cache || plan.hicache_cpu_gb <= 0.0 {
            return Ok(None);
        }
        let kv_block_bytes = runner.kv_host_bytes_per_block();
        let state_bytes = runner.gdn_host_bytes_per_slot();
        let Some(layout) = park_layout(
            family,
            hicache_per_rank_bytes(plan.hicache_cpu_gb, world_size),
            kv_block_bytes,
            state_bytes,
            plan.block_size,
            plan.dcp_size,
        ) else {
            warn!(
                rank,
                hicache_gb = plan.hicache_cpu_gb,
                kv_block_bytes,
                state_bytes,
                "host park is OFF: no snapshot slots, or the budget holds no snapshot with its KV"
            );
            return Ok(None);
        };
        let kv_bytes = layout.kv_slots_per_shard * kv_block_bytes;
        let states_bytes = layout.state_slots * state_bytes;
        let available = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| parse_mem_available(&m));
        check_host_ram((kv_bytes + states_bytes) as u64, available)?;
        let start = Instant::now();
        let kv = PinnedBuf::zeroed(kv_bytes).context("host park: pinned KV slab")?;
        let states = PinnedBuf::zeroed(states_bytes).context("host park: pinned snapshot slab")?;
        info!(
            rank,
            kv_slots_per_rank = layout.kv_slots_per_shard,
            shards = layout.shards,
            kv_tokens = layout.total_kv_slots() * plan.block_size,
            snapshots = layout.state_slots,
            kv_block_bytes,
            state_bytes,
            pinned_mib = (kv_bytes + states_bytes) >> 20,
            alloc_ms = start.elapsed().as_millis() as u64,
            "host park is ON (--hicache-gb): idle conversations move to pinned host RAM"
        );
        Ok(Some(Self {
            slots: ParkSlots::new(layout),
            kv,
            states,
            kv_block_bytes,
            state_bytes,
            rank,
            totals: ParkTotals::default(),
            dma_stream: Stream::new(sess, false)?,
            compute_ready: Event::new(sess, false)?,
            dma_done: Event::new(sess, false)?,
        }))
    }

    fn execute(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        if evict_ops.is_empty() && prefetch_ops.is_empty() {
            return Ok(());
        }
        let copies = self.slots.plan(evict_ops, prefetch_ops)?;
        if copies.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        let dma = self.dma_stream.raw();
        let done = &self.dma_done;
        ops_mem::event_record(&self.compute_ready, compute_stream)?;
        ops_mem::stream_wait_event(dma, &self.compute_ready)?;
        let kv_at = |kv: usize| kv * self.kv_block_bytes;
        let state_at = |buf: usize| buf * self.state_bytes;
        let t = &mut self.totals;
        let mut states = 0usize;
        for &c in &copies {
            match c {
                ParkCopy::KvOut { block, kv } => {
                    let dst = self.kv.as_host_mut_ptr().byte_add(kv_at(kv));
                    t.bytes_out +=
                        runner.evict_kv_block_to_host_async(block, dst, dma, done)? as u64;
                    t.kv_out += 1;
                }
                ParkCopy::StateOut { slot, buf } => {
                    let dst = self.states.as_host_mut_ptr().byte_add(state_at(buf));
                    t.bytes_out +=
                        runner.evict_gdn_slot_to_host_async(slot, dst, dma, done)? as u64;
                    t.states_out += 1;
                    states += 1;
                }
                ParkCopy::KvIn { kv, block } => {
                    let src = self.kv.as_host_ptr().byte_add(kv_at(kv));
                    t.bytes_in +=
                        runner.prefetch_kv_block_from_host_async(src, block, dma, done)? as u64;
                    t.kv_in += 1;
                }
                ParkCopy::StateIn { buf, slot } => {
                    let src = self.states.as_host_ptr().byte_add(state_at(buf));
                    t.bytes_in +=
                        runner.prefetch_gdn_slot_from_host_async(src, slot, dma, done)? as u64;
                    t.states_in += 1;
                    states += 1;
                }
            }
        }
        PagedKvArena::wait_dma_event(compute_stream, done)?;
        // One line per parked or restored snapshot (not per block evicted while decoding).
        if self.rank == 0 && states > 0 {
            info!(
                copies = copies.len(),
                states,
                issue_ms = format_args!("{:.2}", start.elapsed().as_secs_f64() * 1e3),
                total = ?self.totals,
                "host park copies"
            );
        }
        Ok(())
    }
}

/// The L2 host tier of a rank: the generic layout or the exact park layout.
pub(super) enum RankHostTier {
    HiCache(RankHiCacheHost),
    Park(ParkHost),
}

impl RankHostTier {
    pub(super) fn alloc(
        sess: &Session,
        rank: usize,
        world_size: usize,
        plan: &SM70ExecutionPlan,
        model_cfg: &ModelConfig,
        runner: &dyn ModelRunner,
    ) -> Result<Option<Self>> {
        if model_cfg.family.uses_host_park_layout() {
            return Ok(
                ParkHost::alloc(sess, rank, world_size, plan, model_cfg.family, runner)?
                    .map(Self::Park),
            );
        }
        Ok(RankHiCacheHost::alloc(
            sess,
            rank,
            world_size,
            plan,
            model_cfg.has_recurrent_prefix_state(),
            runner,
        )?
        .map(Self::HiCache))
    }

    pub(super) fn execute_ops(
        &mut self,
        runner: &dyn ModelRunner,
        evict_ops: &[HiCacheEvictOp],
        prefetch_ops: &[HiCachePrefetchOp],
        compute_stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::HiCache(h) => h.execute_ops(runner, evict_ops, prefetch_ops, compute_stream),
            Self::Park(p) => p.execute(runner, evict_ops, prefetch_ops, compute_stream),
        }
    }

    pub(super) fn sync_stream(&self) -> Result<()> {
        match self {
            Self::HiCache(h) => h.sync_stream(),
            Self::Park(p) => Ok(p.dma_stream.sync()?),
        }
    }
}

impl Drop for ParkHost {
    fn drop(&mut self) {
        let _ = self.dma_stream.sync();
    }
}

#[cfg(test)]
#[path = "answer_snap_chat_tests.rs"]
mod answer_snap_chat;
#[cfg(test)]
#[path = "park_chat_sim_tests.rs"]
mod chat_sim;
#[cfg(test)]
#[path = "park_chat_tests.rs"]
mod chat_tests;
#[cfg(test)]
#[path = "park_copy_sim_tests.rs"]
mod copy_sim;
#[cfg(test)]
#[path = "park_copy_tests.rs"]
mod copy_tests;
#[cfg(test)]
#[path = "park_rehearsal_tests.rs"]
mod rehearsal;
#[cfg(test)]
#[path = "park_shadow_sim_tests.rs"]
mod shadow_sim;
#[cfg(test)]
#[path = "park_host_tests.rs"]
mod tests;
