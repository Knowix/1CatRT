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

    /// Lends the top `lent_blocks` ids to the drafter. Only on a fresh pool without DCP shards.
    pub fn loan_enable(&mut self, lent_blocks: usize) -> Result<()> {
        ensure!(self.loan.is_none(), "W29 loan: already enabled");
        ensure!(
            self.dcp_size == 1,
            "W29 loan: needs one DCP shard (got {})",
            self.dcp_size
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

    /// Whether the least recently used evictable leaf exists and is older than `keep`.
    fn lru_leaf_is_old(&self, now: Instant, keep: Option<Duration>) -> bool {
        let Some(l) = self.loan.as_ref() else {
            return false;
        };
        self.radix
            .evictable_leaves
            .first()
            .is_some_and(|&(_, tick, _)| l.clock.older_than(tick, now, keep))
    }

    /// Evicts least recently used cached blocks while they are older than `keep`, at most `max_blocks`.
    pub fn loan_evict_old(
        &mut self,
        now: Instant,
        keep: Option<Duration>,
        max_blocks: usize,
    ) -> usize {
        let mut n = 0;
        while n < max_blocks
            && self.lru_leaf_is_old(now, keep)
            && self.evict_one_radix_to_unhashed()
        {
            n += 1;
        }
        n
    }

    /// Cached blocks older than `keep` that could be evicted now (for the reclaim decision), at most `limit`.
    pub fn loan_old_evictable(&self, now: Instant, keep: Option<Duration>, limit: usize) -> usize {
        let Some(l) = self.loan.as_ref() else {
            return 0;
        };
        let mut n = 0usize;
        for &(_, tick, id) in &self.radix.evictable_leaves {
            if n >= limit || !l.clock.older_than(tick, now, keep) {
                break;
            }
            n += self.radix.node(id).map_or(0, |node| node.blocks.len());
        }
        n.min(limit)
    }

    /// `Pool`, no lent id held by a sequence, some only cached: evicts old LRU history until the tail is clear
    /// or the LRU leaf is younger than `keep`. Returns the blocks evicted.
    pub fn loan_evict_old_for_tail(&mut self, now: Instant, keep: Option<Duration>) -> usize {
        let (used, mut cached) = self.loan_tail_usage();
        if used > 0 || self.loan_state() != Some(PoolLoanState::Pool) {
            return 0;
        }
        let mut n = 0;
        while cached > 0 && self.lru_leaf_is_old(now, keep) {
            let before = self.loan.as_ref().map_or(0, |l| l.tail_free.len());
            if !self.evict_one_radix_to_unhashed() {
                break;
            }
            n += 1;
            if self.loan.as_ref().map_or(0, |l| l.tail_free.len()) > before {
                cached -= 1;
            }
        }
        n
    }
}

#[cfg(test)]
#[path = "block_pool_loan_tests.rs"]
mod tests;
