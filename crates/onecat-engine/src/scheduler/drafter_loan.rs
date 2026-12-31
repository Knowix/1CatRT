// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — scheduler side of the drafter loan (`ONECAT_DSV41_SPEC_LEND`, off by default).
//
// On only when every rank reports `ModelRunner::drafter_loan` (DeepSeek-V4.1, DSpark, `SPEC_SOLO=lean`). The pool's
// top ids `[lo, total)` are lent to the drafter at load (withheld: never handed out). At each safe point of the
// engine loop (nothing in flight, deferred syncs flushed) `drafter_loan_due` decides one hand-over:
//   reclaim (to Pool)    free ids outside the lent range + history older than the keep time < need + margin,
//                        i.e. the next passes would otherwise evict young history, preempt, or leave a waiting
//                        prompt out. Drafting stops; the lent ids become free ids, handed out after all others.
//   lend back (to Drafter)  at most one chat runs, none waits, 30 s or more since the reclaim, enough room with
//                        a band over the reclaim line, and the lent ids free and uncached (old history in them
//                        is evicted first; history younger than the keep time keeps them in the pool).
// A hand-over pauses every rank for 0.1-0.5 s (MEASURED by the one-card VMM probe: lend ~0.4 s, reclaim ~0.1 s),
// so the band and the 30 s dwell keep it rare. No drafting while the pool holds the memory or a hand-over is due.
// `max_kv` comes from the runner (`SpecSolo`), never from a fixed 16,384.

use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use onecat_kv::PoolLoanState;
use onecat_models::{AgreedLoan, LoanTo};
use tracing::info;

use super::ContinuousScheduler;

/// Free blocks kept over the next passes' need before the drafter's memory is taken back (32,768 tokens).
pub const LOAN_MARGIN_BLOCKS: usize = 2048;
/// Extra free blocks needed to lend the memory back (hysteresis over the reclaim line; 65,536 tokens).
pub const LOAN_BAND_BLOCKS: usize = 4096;
/// No lend-back sooner than this after a reclaim.
pub const LOAN_DWELL: Duration = Duration::from_secs(30);

#[derive(Debug, Clone)]
pub struct LoanPolicy {
    pub(super) agreed: AgreedLoan,
    reclaimed_at: Option<Instant>,
    due: Option<LoanTo>,
}

impl ContinuousScheduler {
    /// Turns the loan on (`Some`): lends the pool's top ids to the drafter. Needs solo drafting (`lean`).
    pub fn with_drafter_loan(mut self, agreed: Option<AgreedLoan>) -> Result<Self> {
        let Some(a) = agreed else {
            return Ok(self);
        };
        ensure!(
            self.spec_solo.is_some_and(|s| s.lean),
            "drafter loan: needs solo drafting (ONECAT_DSV41_SPEC_SOLO=lean) with MTP active"
        );
        ensure!(
            a.to == LoanTo::Drafter && a.epoch == 0,
            "drafter loan: ranks start at {:?} epoch {}",
            a.to,
            a.epoch
        );
        let total = self.kv_pool.total_blocks();
        self.kv_pool.loan_enable(a.lent_blocks(total))?;
        info!(
            lent_blocks = a.lent_blocks(total),
            pool_blocks = total,
            lent_tokens = a.lent_blocks(total) * self.kv_pool.block_size(),
            keep_s = ?a.keep_s,
            margin = LOAN_MARGIN_BLOCKS,
            band = LOAN_BAND_BLOCKS,
            "W29 drafter loan on: the drafter holds the pool's top blocks until the pool needs them"
        );
        self.drafter_loan = Some(LoanPolicy {
            agreed: a,
            reclaimed_at: None,
            due: None,
        });
        Ok(self)
    }

    pub fn drafter_loan(&self) -> Option<AgreedLoan> {
        self.drafter_loan.as_ref().map(|p| p.agreed)
    }

    /// Where the pool sees the lent ids (`None` = off).
    pub fn drafter_loan_state(&self) -> Option<PoolLoanState> {
        self.kv_pool.loan_state()
    }

    fn loan_keep(&self) -> Option<Duration> {
        self.drafter_loan
            .as_ref()
            .and_then(|p| p.agreed.keep_s)
            .map(Duration::from_secs)
    }

    /// Blocks the next passes may take: every running row's next round or prefill chunk, and the whole prompt
    /// of the first waiting request.
    pub(super) fn loan_need_blocks(&self) -> usize {
        let bs = self.kv_pool.block_size().max(1);
        let decode = (self.mtp_steps + 1).div_ceil(bs) + 1;
        let running: usize = self
            .running
            .iter()
            .map(|s| {
                if s.is_prefilling() {
                    let left = s.req.prompt_tokens.len() - s.prompt_processed;
                    left.min(self.prefill_chunk).div_ceil(bs) + 1
                } else {
                    decode
                }
            })
            .sum();
        let waiting = self
            .waiting
            .front()
            .map_or(0, |w| w.req.prompt_tokens.len().div_ceil(bs) + 1);
        running + waiting
    }

    /// Free ids outside the lent range plus history older than the keep time, at most `limit`.
    fn loan_avail(&self, now: Instant, limit: usize) -> usize {
        let free = self.kv_pool.loan_free_nonlent();
        if free >= limit {
            return free;
        }
        free + self
            .kv_pool
            .loan_old_evictable(now, self.loan_keep(), limit - free)
    }

    /// At a safe point: whether a hand-over should run now (then `drafter_loan_begin`). Off: always `false`.
    pub fn drafter_loan_due(&mut self, now: Instant) -> bool {
        let Some(p) = self.drafter_loan.as_ref() else {
            return false;
        };
        let keep = self.loan_keep();
        let reclaimed_at = p.reclaimed_at;
        self.kv_pool.loan_note_time(now, keep);
        let need = self.loan_need_blocks();
        let to = match self.kv_pool.loan_state() {
            Some(PoolLoanState::Drafter) => {
                let want = need + LOAN_MARGIN_BLOCKS;
                (self.loan_avail(now, want) < want).then_some(LoanTo::Pool)
            }
            Some(PoolLoanState::Pool) => {
                let want = need + LOAN_MARGIN_BLOCKS + LOAN_BAND_BLOCKS;
                let calm = self.waiting.is_empty()
                    && self.running.len() <= 1
                    && reclaimed_at.is_none_or(|t| now.duration_since(t) >= LOAN_DWELL);
                if calm && self.loan_avail(now, want) >= want {
                    self.kv_pool.loan_evict_old_for_tail(now, keep);
                    self.kv_pool.loan_tail_clear().then_some(LoanTo::Drafter)
                } else {
                    None
                }
            }
            None => None,
        };
        if let Some(p) = self.drafter_loan.as_mut() {
            p.due = to;
        }
        to.is_some()
    }

    /// Whether draft rounds may run: the drafter holds its memory and no hand-over is due. Off: `true`.
    pub(super) fn drafting_allowed(&self) -> bool {
        self.drafter_loan.as_ref().is_none_or(|p| {
            p.due.is_none() && self.kv_pool.loan_state() == Some(PoolLoanState::Drafter)
        })
    }

    /// Starts the hand-over `drafter_loan_due` chose: `(epoch, to)` for the ranks. To the drafter, the lent ids
    /// are withheld here, before any rank unmaps them.
    pub fn drafter_loan_begin(&mut self) -> Result<Option<(u64, LoanTo)>> {
        let Some((epoch, due)) = self
            .drafter_loan
            .as_ref()
            .map(|p| (p.agreed.epoch + 1, p.due))
        else {
            return Ok(None);
        };
        let Some(to) = due else {
            return Ok(None);
        };
        if to == LoanTo::Drafter {
            self.kv_pool.loan_lend()?;
        }
        Ok(Some((epoch, to)))
    }

    /// After every rank answered hand-over `epoch`: to the pool, the lent ids become free ids now.
    pub fn drafter_loan_done(&mut self, epoch: u64, to: LoanTo, now: Instant) -> Result<()> {
        let Some(p) = self.drafter_loan.as_ref() else {
            bail!("drafter loan: hand-over {epoch} with the loan off");
        };
        ensure!(
            p.due == Some(to) && epoch == p.agreed.epoch + 1,
            "drafter loan: hand-over {epoch} to {to:?}, expected {:?} after {}",
            p.due,
            p.agreed.epoch
        );
        if to == LoanTo::Pool {
            self.kv_pool.loan_reclaim()?;
        }
        let total = self.kv_pool.total_blocks();
        if let Some(p) = self.drafter_loan.as_mut() {
            p.agreed.epoch = epoch;
            p.agreed.to = to;
            p.due = None;
            if to == LoanTo::Pool {
                p.reclaimed_at = Some(now);
            }
        }
        info!(
            epoch,
            to = ?to,
            free_blocks = self.kv_pool.free_blocks(),
            pool_blocks = total,
            running = self.running.len(),
            waiting = self.waiting.len(),
            "W29 drafter loan: hand-over done"
        );
        Ok(())
    }
}
