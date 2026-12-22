// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — the top block ids of the KV pool on loan to the DSpark drafter (off by default).
//
// `loan_enable(L)` withholds the ids [num_blocks - L, num_blocks) from every free list: while they are lent
// (`Drafter`), no sequence, prefix restore, park/unpark or PD reserve can get one, because every allocation path
// pops through `pop_free_unhashed`. Given back (`Pool`), they are free blocks again, kept in a list of their own
// that is used only once the normal free list is empty, so the top of the pool empties first when demand falls.
// The runner moves the memory behind those ids (`ONECAT_DSV41_SPEC_LEND`, onecat-models `spec_lend.rs`); the
// scheduler decides when (onecat-engine `scheduler/drafter_loan.rs`). Off (`loan: None`): `push_free_unhashed` and
// `pop_free_unhashed` are the old `push_back` / `pop_front` on the shard lists, nothing else changes.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};

use crate::block_pool::PagedKvPool;

/// Where the lent ids are: with the drafter (withheld) or in the pool (free or in use).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolLoanState {
    Drafter,
    Pool,
}

/// Wall-clock age of radix accesses from samples `(radix tick, time)`: an access with tick `t` had happened by
/// the time of the first sample whose tick is `>= t`. Used to evict only history older than the keep time.
#[derive(Debug, Default, Clone)]
pub struct LoanAgeClock {
    samples: VecDeque<(u64, Instant)>,
}

/// One sample per second at most: the clock holds at most `keep` seconds + 2 samples.
const CLOCK_STEP: Duration = Duration::from_secs(1);

impl LoanAgeClock {
    /// Records the current radix tick. `keep` = `None` (history always wins): nothing is ever old.
    pub fn note(&mut self, tick: u64, now: Instant, keep: Option<Duration>) {
        let due = self
            .samples
            .back()
            .is_none_or(|&(t, at)| t != tick && now.saturating_duration_since(at) >= CLOCK_STEP);
        if due {
            self.samples.push_back((tick, now));
        }
        // Keep one sample at or before `now - keep` (it answers for every older tick) and all newer ones.
        let Some(keep) = keep else {
            self.samples.truncate(1);
            return;
        };
        while self.samples.len() >= 2 && self.samples[1].1 + keep <= now {
            self.samples.pop_front();
        }
    }

    /// True only when an access with radix tick `tick` surely lies `keep` or more in the past.
    pub fn older_than(&self, tick: u64, now: Instant, keep: Option<Duration>) -> bool {
        let Some(keep) = keep else {
            return false;
        };
        self.samples
            .iter()
            .find(|&&(t, _)| t >= tick)
            .is_some_and(|&(_, at)| at + keep <= now)
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

#[derive(Debug)]
pub(crate) struct PoolLoan {
    /// First lent id; the lent ids are `lo..num_blocks`.
    pub(crate) lo: usize,
    pub(crate) state: PoolLoanState,
    /// `Pool`: the free lent ids, handed out after the normal free list. Empty in `Drafter`.
    pub(crate) tail_free: VecDeque<i32>,
    pub(crate) clock: LoanAgeClock,
}

impl PagedKvPool {
    /// Frees `id` (ref 0, not cached): a lent id goes to the tail list, every other id to its shard list.
    pub(crate) fn push_free_unhashed(&mut self, id: i32) {
        if let Some(l) = self.loan.as_mut()
            && id as usize >= l.lo
        {
            if l.state == PoolLoanState::Drafter {
                // Cannot happen: no path hands out a withheld id. Keep it withheld (not counted as free);
                // `loan_reclaim` lists every lent id afresh.
                debug_assert!(false, "lent block {id} released while lent");
                return;
            }
            l.tail_free.push_back(id);
        } else {
            let shard = (id as usize) % self.dcp_size;
            self.free_unhashed_shards[shard].push_back(id);
        }
        self.free_unhashed_count += 1;
    }

    /// Takes a free id from `shard`, then (in `Pool`) from the tail list.
    pub(crate) fn pop_free_unhashed(&mut self, shard: usize) -> Option<i32> {
        let id = match self.free_unhashed_shards[shard].pop_front() {
            Some(id) => id,
            None => {
                let l = self.loan.as_mut()?;
                if l.state != PoolLoanState::Pool {
                    return None;
                }
                l.tail_free.pop_front()?
            }
        };
        self.free_unhashed_count -= 1;
        Some(id)
    }

    /// Whether `pop_free_unhashed(shard)` has an id: the shard list, then (loan in `Pool`) the free lent ids. With
    /// the loan off this is the old "shard list not empty" test (CP-73 F-g: an evicted lent id goes to the lent
    /// list, so the old test kept evicting past it).
    pub(crate) fn shard_or_lent_free(&self, shard: usize) -> bool {
        !self.free_unhashed_shards[shard].is_empty()
            || self
                .loan
                .as_ref()
                .is_some_and(|l| l.state == PoolLoanState::Pool && !l.tail_free.is_empty())
    }

    /// Lends the top `lent_blocks` ids to the drafter. Only on a fresh pool without DCP shards.
    pub fn loan_enable(&mut self, lent_blocks: usize) -> Result<()> {
        ensure!(self.loan.is_none(), "W29 loan: already enabled");
        ensure!(
            self.dcp_size == 1,
            "W29 loan: needs one DCP shard (got {})",
            self.dcp_size
        );
        ensure!(
            self.hicache.is_none(),
            "W29 loan: refused with the host cache or chat parking on (a queued card-to-host copy could read a \
             lent block; CP-73 F-a)"
        );
        ensure!(
            lent_blocks > 0 && lent_blocks < self.num_blocks,
            "W29 loan: {lent_blocks} lent blocks of {}",
            self.num_blocks
        );
        ensure!(
            self.seqs.is_empty()
                && self.radix.total_cached_blocks() == 0
                && self.free_unhashed_count == self.num_blocks,
            "W29 loan: only on a fresh pool"
        );
        let lo = self.num_blocks - lent_blocks;
        self.free_unhashed_shards[0].retain(|&id| (id as usize) < lo);
        self.free_unhashed_count -= lent_blocks;
        self.loan = Some(PoolLoan {
            lo,
            state: PoolLoanState::Drafter,
            tail_free: VecDeque::new(),
            clock: LoanAgeClock::default(),
        });
        Ok(())
    }

    pub fn loan_state(&self) -> Option<PoolLoanState> {
        self.loan.as_ref().map(|l| l.state)
    }

    /// Number of lent ids (0 when off).
    pub fn loan_blocks(&self) -> usize {
        self.loan.as_ref().map_or(0, |l| self.num_blocks - l.lo)
    }

    /// First lent id (`num_blocks` when off).
    pub fn loan_first_block(&self) -> usize {
        self.loan.as_ref().map_or(self.num_blocks, |l| l.lo)
    }

    /// `Drafter -> Pool`: the lent ids become free blocks (handed out last). The caller has the memory behind
    /// them mapped before any step that uses one runs.
    pub fn loan_reclaim(&mut self) -> Result<()> {
        let n = self.num_blocks;
        let Some(l) = self.loan.as_mut() else {
            bail!("W29 loan: reclaim with the loan off");
        };
        ensure!(
            l.state == PoolLoanState::Drafter,
            "W29 loan: reclaim in {:?}",
            l.state
        );
        let lo = l.lo;
        if let Some(b) = self.blocks[lo..n]
            .iter()
            .position(|b| b.ref_count != 0 || b.in_radix)
        {
            bail!("W29 loan: lent block {} is in use", lo + b);
        }
        l.tail_free = (lo..n).map(|id| id as i32).collect();
        l.state = PoolLoanState::Pool;
        self.free_unhashed_count += n - lo;
        Ok(())
    }

    /// Free uncached ids outside the lent range (what the pool has without the drafter's memory).
    pub fn loan_free_nonlent(&self) -> usize {
        self.free_unhashed_count - self.loan.as_ref().map_or(0, |l| l.tail_free.len())
    }

    /// `Pool` and every lent id free and uncached.
    pub fn loan_tail_clear(&self) -> bool {
        self.loan.as_ref().is_some_and(|l| {
            l.state == PoolLoanState::Pool && l.tail_free.len() == self.num_blocks - l.lo
        })
    }

    /// Lent ids held by a sequence (`ref > 0`) and lent ids only cached (`ref == 0`, in the radix).
    pub fn loan_tail_usage(&self) -> (usize, usize) {
        let Some(l) = self.loan.as_ref() else {
            return (0, 0);
        };
        let tail = &self.blocks[l.lo..self.num_blocks];
        let used = tail.iter().filter(|b| b.ref_count > 0).count();
        let cached = tail
            .iter()
            .filter(|b| b.ref_count == 0 && b.in_radix)
            .count();
        (used, cached)
    }

    /// `Pool -> Drafter`: withholds the lent ids again. Needs [`Self::loan_tail_clear`].
    pub fn loan_lend(&mut self) -> Result<()> {
        ensure!(
            self.loan_tail_clear(),
            "W29 loan: lend with lent ids in use or cached"
        );
        let n = self.num_blocks;
        let Some(l) = self.loan.as_mut() else {
            bail!("W29 loan: lend with the loan off");
        };
        l.tail_free.clear();
        l.state = PoolLoanState::Drafter;
        self.free_unhashed_count -= n - l.lo;
        Ok(())
    }

    /// Samples the radix clock (once per scheduling pass is enough).
    pub fn loan_note_time(&mut self, now: Instant, keep: Option<Duration>) {
        let tick = self.radix.tick;
        if let Some(l) = self.loan.as_mut() {
            l.clock.note(tick, now, keep);
        }
    }

    /// Whether the radix access `tick` lies `keep` or more in the past (`keep` `None`: never).
    fn loan_is_old(&self, tick: u64, now: Instant, keep: Option<Duration>) -> bool {
        self.loan
            .as_ref()
            .is_some_and(|l| l.clock.older_than(tick, now, keep))
    }

    /// Cached history older than `keep` that eviction can free, as `(blocks below the lent range, blocks in it)`.
    ///
    /// A node counts when it is unpinned, its last access is older than `keep`, and every node below it counts
    /// too: then repeated leaf eviction frees all of it. Every turn of a multi-turn chat is one node of a chain;
    /// all of them count once the chat is old (CP-73 F-i: the first head counted the last node of each chain only).
    pub fn loan_old_history(&self, now: Instant, keep: Option<Duration>) -> (usize, usize) {
        if self.loan.is_none() || keep.is_none() {
            return (0, 0);
        }
        let lo = self.loan_first_block();
        let nodes = &self.radix.nodes;
        // Pre-order from the root; children are decided before their parent by walking it backwards.
        let mut order = Vec::with_capacity(self.radix.live_node_count() + 1);
        let mut stack = vec![crate::unified_radix::ROOT_ID];
        while let Some(id) = stack.pop() {
            order.push(id);
            if let Some(n) = nodes.get(id).and_then(Option::as_ref) {
                stack.extend(n.children.values().copied());
            }
        }
        let mut ok = vec![false; nodes.len()];
        let (mut low, mut tail) = (0usize, 0usize);
        for &id in order.iter().rev() {
            if id == crate::unified_radix::ROOT_ID {
                continue;
            }
            let Some(n) = nodes.get(id).and_then(Option::as_ref) else {
                continue;
            };
            let free_below = n.children.values().all(|&c| ok[c]);
            if free_below && n.lock_ref == 0 && self.loan_is_old(n.last_access_tick, now, keep) {
                ok[id] = true;
                for &b in &n.blocks {
                    if (b as usize) >= lo {
                        tail += 1;
                    } else {
                        low += 1;
                    }
                }
            }
        }
        (low, tail)
    }

    /// The least recently used evictable leaf older than `keep`, in the pool's eviction order (orphans first).
    fn loan_old_leaf(
        &self,
        now: Instant,
        keep: Option<Duration>,
    ) -> Option<crate::unified_radix::NodeId> {
        keep?;
        (0u8..=1).find_map(|rank| {
            self.radix
                .evictable_leaves
                .range((rank, 0, 0)..(rank + 1, 0, 0))
                .next()
                .filter(|&&(_, tick, _)| self.loan_is_old(tick, now, keep))
                .map(|&(_, _, id)| id)
        })
    }

    /// Evicts up to `max` blocks from the end of leaf `id` (unpinned, childless) to free ids; returns
    /// `(blocks freed, of them lent ids)`.
    fn loan_evict_leaf(&mut self, id: crate::unified_radix::NodeId, max: usize) -> (usize, usize) {
        let lo = self.loan_first_block();
        let evicted = self.radix.evict_from_leaf(id, max);
        let mut tail = 0;
        for (&h, &b) in evicted.hashes.iter().zip(&evicted.block_ids) {
            self.offload_block(h, b as usize);
            let blk = &mut self.blocks[b as usize];
            debug_assert!(blk.ref_count == 0 && blk.in_radix);
            blk.in_radix = false;
            self.push_free_unhashed(b);
            tail += usize::from(b as usize >= lo);
        }
        let n = evicted.block_ids.len();
        self.evicted_hashes.extend(evicted.hashes);
        (n, tail)
    }

    /// Evicts history older than `keep`, least recently used leaf first (from its newest end), at most
    /// `max_blocks`. Returns the blocks evicted.
    pub fn loan_evict_old(
        &mut self,
        now: Instant,
        keep: Option<Duration>,
        max_blocks: usize,
    ) -> usize {
        let mut n = 0;
        while n < max_blocks {
            let Some(id) = self.loan_old_leaf(now, keep) else {
                break;
            };
            let got = self.loan_evict_leaf(id, max_blocks - n).0;
            if got == 0 {
                break;
            }
            n += got;
        }
        n
    }

    /// What a lend-back would need now (pure; `None` when off or the drafter already holds the memory).
    pub fn loan_lend_check(
        &self,
        now: Instant,
        keep: Option<Duration>,
        want: usize,
    ) -> Option<LendCheck> {
        if self.loan_state() != Some(PoolLoanState::Pool) {
            return None;
        }
        let (used, cached) = self.loan_tail_usage();
        let (old_low, old_tail) = self.loan_old_history(now, keep);
        Some(LendCheck {
            tail_used: used,
            tail_cached: cached,
            tail_young: cached - old_tail.min(cached),
            free_low: self.loan_free_nonlent(),
            old_low,
            want,
        })
    }

    /// `Pool -> Drafter` with the cached history in the lent range moved down instead of evicted (CP-73 F-i):
    /// evicts history older than `keep` (least recently used first) only while the moves lack room, moves every
    /// remaining cached lent block to a free id below the lent range (radix ids follow), then withholds the lent
    /// ids. Returns the moves `(lent id, new id)` the ranks copy before they unmap, or `None` (nothing changed)
    /// when the check fails. Young history is never evicted here; a lent id held by a running chat blocks it.
    pub fn loan_lend_moving(
        &mut self,
        now: Instant,
        keep: Option<Duration>,
        want: usize,
    ) -> Result<Option<Vec<(i32, i32)>>> {
        let Some(c) = self.loan_lend_check(now, keep, want) else {
            return Ok(None);
        };
        if !c.ok() {
            return Ok(None);
        }
        // Every evicted block helps by one: a low id is one more free target, a lent id one move fewer.
        let mut cached = c.tail_cached;
        while self.loan_free_nonlent() < cached + want {
            let short = cached + want - self.loan_free_nonlent();
            let Some(id) = self.loan_old_leaf(now, keep) else {
                break;
            };
            let (got, tail) = self.loan_evict_leaf(id, short);
            if got == 0 {
                break;
            }
            cached -= tail;
        }
        let free_low = self.loan_free_nonlent();
        ensure!(
            free_low >= cached + want,
            "W29 loan: lend-back check passed but only {free_low} free ids below the lent range for {cached} moves \
             + {want}"
        );
        let lo = self.loan_first_block();
        let mut moves = Vec::with_capacity(cached);
        let mut where_in: Vec<(crate::unified_radix::NodeId, usize)> = Vec::new();
        for (nid, slot) in self.radix.nodes.iter().enumerate() {
            if let Some(n) = slot {
                for (i, &b) in n.blocks.iter().enumerate() {
                    if (b as usize) >= lo {
                        where_in.push((nid, i));
                    }
                }
            }
        }
        ensure!(
            where_in.len() == cached,
            "W29 loan: {} cached lent blocks in the radix, {cached} counted",
            where_in.len()
        );
        for (nid, i) in where_in {
            let Some(dst) = self.free_unhashed_shards[0].pop_front() else {
                bail!("W29 loan: no free id below the lent range for a move");
            };
            self.free_unhashed_count -= 1;
            let Some(node) = self.radix.node_mut(nid) else {
                bail!("W29 loan: radix node {nid} vanished during the moves");
            };
            let src = std::mem::replace(&mut node.blocks[i], dst);
            debug_assert!((dst as usize) < lo && (src as usize) >= lo);
            let (s, d) = (src as usize, dst as usize);
            ensure!(
                self.blocks[s].ref_count == 0
                    && self.blocks[s].in_radix
                    && self.blocks[d].ref_count == 0
                    && !self.blocks[d].in_radix,
                "W29 loan: move {src} -> {dst} of a block in use"
            );
            self.blocks[s].in_radix = false;
            self.blocks[d].in_radix = true;
            self.push_free_unhashed(src);
            moves.push((src, dst));
        }
        self.loan_lend()?;
        Ok(Some(moves))
    }
}

/// The numbers behind a lend-back decision (blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LendCheck {
    /// Lent ids held by a running chat (`ref > 0`): the lend-back waits until 0.
    pub tail_used: usize,
    /// Lent ids that hold cached history (moved down at the lend-back).
    pub tail_cached: usize,
    /// Of them, history younger than the keep time.
    pub tail_young: usize,
    /// Free ids below the lent range.
    pub free_low: usize,
    /// History older than the keep time below the lent range (evictable for room).
    pub old_low: usize,
    /// Free ids the pool must keep after the lend-back (need + margin + band).
    pub want: usize,
}

impl LendCheck {
    /// No running chat holds a lent id, and the young cached lent blocks fit below the lent range with `want`
    /// to spare (old history goes first).
    pub fn ok(&self) -> bool {
        self.tail_used == 0 && self.free_low + self.old_low >= self.tail_young + self.want
    }
}

impl crate::unified_radix::UnifiedRadixCache {
    /// Evicts up to `max` blocks from the end of the unpinned childless leaf `id` (any rank): the whole leaf when
    /// `max` covers it (its parent may become a leaf), else its newest `max` blocks. The same steps as the two
    /// branches of `evict_blocks`, for one chosen leaf (W29 loan: oldest first, past young orphans that
    /// `evict_blocks` would take first).
    pub(crate) fn evict_from_leaf(
        &mut self,
        id: crate::unified_radix::NodeId,
        max: usize,
    ) -> crate::unified_radix::EvictedBlocks {
        use crate::unified_radix::{EvictedBlocks, ROOT_ID};
        let mut out = EvictedBlocks::default();
        let requires = self.requires_state_component;
        let Some((rank, tick, len, ok)) = self.node(id).map(|n| {
            (
                self.leaf_evict_rank(n),
                n.last_access_tick,
                n.blocks.len(),
                n.lock_ref == 0 && n.children.is_empty() && id != ROOT_ID,
            )
        }) else {
            return out;
        };
        if max == 0 || !ok || !self.evictable_leaves.remove(&(rank, tick, id)) {
            return out;
        }
        let n = max.min(len);
        if n < len {
            let mut new_rank = rank;
            if let Some(node) = self.nodes.get_mut(id).and_then(Option::as_mut) {
                for _ in 0..n {
                    if let (Some(k), Some(b)) = (node.keys.pop(), node.blocks.pop()) {
                        self.hash_to_node.remove(&k);
                        if self.state_anchors.remove(&k) {
                            node.state_count = node.state_count.saturating_sub(1);
                        }
                        out.hashes.push(k);
                        out.block_ids.push(b);
                    }
                }
                new_rank = u8::from(!(requires && node.state_count == 0));
            }
            self.total_blocks -= n;
            self.evictable_blocks -= n;
            if rank == 0 {
                self.orphan_kv_blocks_reclaimed =
                    self.orphan_kv_blocks_reclaimed.saturating_add(n as u64);
            }
            self.evictable_leaves.insert((new_rank, tick, id));
            return out;
        }
        let Some(node) = self.nodes.get_mut(id).and_then(Option::take) else {
            return out;
        };
        self.free_ids.push(id);
        self.live_nodes -= 1;
        for (&k, &b) in node.keys.iter().rev().zip(node.blocks.iter().rev()) {
            self.hash_to_node.remove(&k);
            self.state_anchors.remove(&k);
            out.hashes.push(k);
            out.block_ids.push(b);
        }
        self.total_blocks -= len;
        self.evictable_blocks -= len;
        if rank == 0 {
            self.orphan_kv_blocks_reclaimed =
                self.orphan_kv_blocks_reclaimed.saturating_add(len as u64);
        }
        if let (Some(pid), Some(&first)) = (node.parent, node.keys.first()) {
            let promote = self.node_mut(pid).and_then(|p| {
                p.children.remove(&first);
                (pid != ROOT_ID && p.lock_ref == 0 && p.children.is_empty()).then(|| {
                    (
                        u8::from(!(requires && p.state_count == 0)),
                        p.last_access_tick,
                    )
                })
            });
            if let Some((r, t)) = promote {
                self.evictable_leaves.insert((r, t, pid));
            }
        }
        out
    }
}

#[cfg(test)]
#[path = "block_pool_loan_tests.rs"]
mod tests;
