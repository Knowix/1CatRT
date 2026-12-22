// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — scheduler side of the drafter loan (`ONECAT_DSV41_SPEC_LEND`, off by default).
//
// On only when every rank reports `ModelRunner::drafter_loan` (DeepSeek-V4.1, DSpark, `SPEC_SOLO=lean`). The pool's
// top ids `[lo, total)` are lent to the drafter at load (withheld: never handed out). At each safe point of the
// engine loop (nothing in flight, deferred syncs flushed, acks drained) `drafter_loan_due` decides one hand-over:
//   reclaim (to Pool)    free ids outside the lent range + history older than the keep time (whole chains, every
//                        turn of a multi-turn chat) < need + margin, i.e. the next passes would otherwise evict
//                        young history, preempt, or leave a waiting prompt out. `need` counts what the next passes
//                        allocate: running prefills to their end, decode rows, the uncached part of the first
//                        waiting prompt. Drafting stops; the lent ids become free ids, handed out after all others.
//   lend back (to Drafter)  at most one chat runs, none waits, 30 s or more since the reclaim, no lent id held by a
//                        running chat, and room below the lent range for every young cached lent block plus need +
//                        margin + band (old history counts as room). Then the pool evicts old history only as far
//                        as the room needs, moves the cached lent blocks down (the ranks copy them before the
//                        unmap), and lends. Young history is never evicted for the drafter (DESIGN.md section 10).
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
/// While the pool holds the memory, the lend-back room is checked at most this often (it scans the lent ids and
/// the radix).
pub const LOAN_CHECK_EVERY: Duration = Duration::from_millis(250);

/// One hand-over to run: (epoch, side, block moves `(src, dst)` done before the remap).
pub type LoanHandOver = (u64, LoanTo, Vec<(i32, i32)>);

#[derive(Debug, Clone)]
pub struct LoanPolicy {
    pub(super) agreed: AgreedLoan,
    reclaimed_at: Option<Instant>,
    /// The hand-over decided at the last safe point: side, when, and the free ids to keep (`want`).
    due: Option<(LoanTo, Instant, usize)>,
    take_backs: u64,
    lend_backs: u64,
    /// Last lend-back room check (`LOAN_CHECK_EVERY`).
    checked_at: Option<Instant>,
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
            take_backs: 0,
            lend_backs: 0,
            checked_at: None,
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

    /// Blocks the next passes may take: every running prefill to the end of its prompt (as admission counts
    /// it, CP-73 F-c), every decoding row's next round, and the uncached part of the first waiting prompt (a
    /// chat's next turn finds its history cached; counting its whole prompt would take the memory back for
    /// nothing).
    pub(super) fn loan_need_blocks(&self) -> usize {
        let bs = self.kv_pool.block_size().max(1);
        let decode = (self.mtp_steps + 1).div_ceil(bs) + 1;
        let running: usize = self
            .running
            .iter()
            .map(|s| {
                if s.is_prefilling() {
                    let total = s.req.prompt_tokens.len().div_ceil(bs);
                    let have = self.kv_pool.block_table(s.req.id).map_or(0, <[i32]>::len);
                    total.saturating_sub(have) + 1
                } else {
                    decode
                }
            })
            .sum();
        let waiting = self.waiting.front().map_or(0, |w| {
            let r = &w.req;
            // With prefix reuse off a cached history is not matched: the whole prompt is read.
            let cached = if self.allow_prefix_reuse {
                let resident =
                    self.peek_resident_hashes(&r.prompt_tokens, &r.vision_images, r.lora_hash());
                self.peek_matched_prefix_blocks(&resident)
            } else {
                0
            };
            r.prompt_tokens.len().div_ceil(bs).saturating_sub(cached) + 1
        });
        running + waiting
    }

    /// At a safe point: whether a hand-over should run now (then `drafter_loan_begin`). Off: always `false`.
    pub fn drafter_loan_due(&mut self, now: Instant) -> bool {
        let Some(p) = self.drafter_loan.as_ref() else {
            return false;
        };
        let keep = self.loan_keep();
        let reclaimed_at = p.reclaimed_at;
        let check_due = p
            .checked_at
            .is_none_or(|t| now.saturating_duration_since(t) >= LOAN_CHECK_EVERY);
        self.kv_pool.loan_note_time(now, keep);
        let need = self.loan_need_blocks();
        let (to, want) = match self.kv_pool.loan_state() {
            Some(PoolLoanState::Drafter) => {
                let want = need + LOAN_MARGIN_BLOCKS;
                let free = self.kv_pool.loan_free_nonlent();
                let short = free < want && free + self.kv_pool.loan_old_history(now, keep).0 < want;
                (short.then_some(LoanTo::Pool), want)
            }
            Some(PoolLoanState::Pool) => {
                let want = need + LOAN_MARGIN_BLOCKS + LOAN_BAND_BLOCKS;
                let calm = check_due
                    && self.waiting.is_empty()
                    && self.running.len() <= 1
                    && reclaimed_at.is_none_or(|t| now.duration_since(t) >= LOAN_DWELL);
                if calm && let Some(p) = self.drafter_loan.as_mut() {
                    p.checked_at = Some(now);
                }
                let room = calm
                    && self
                        .kv_pool
                        .loan_lend_check(now, keep, want)
                        .is_some_and(|c| c.ok());
                (room.then_some(LoanTo::Drafter), want)
            }
            None => (None, 0),
        };
        if let Some(p) = self.drafter_loan.as_mut() {
            p.due = to.map(|t| (t, now, want));
        }
        to.is_some()
    }

    /// Whether draft rounds may run: the drafter holds its memory and no hand-over is due. Off: `true`.
    pub(super) fn drafting_allowed(&self) -> bool {
        self.drafter_loan.as_ref().is_none_or(|p| {
            p.due.is_none() && self.kv_pool.loan_state() == Some(PoolLoanState::Drafter)
        })
    }

    /// Starts the hand-over `drafter_loan_due` chose: `(epoch, to, moves)` for the ranks. To the drafter, the pool
    /// moves its cached lent blocks down and withholds the lent ids here, before any rank copies or unmaps;
    /// `None` (and nothing due any more) when the room is gone.
    pub fn drafter_loan_begin(&mut self) -> Result<Option<LoanHandOver>> {
        let Some((epoch, due)) = self
            .drafter_loan
            .as_ref()
            .map(|p| (p.agreed.epoch + 1, p.due))
        else {
            return Ok(None);
        };
        let Some((to, at, want)) = due else {
            return Ok(None);
        };
        let mut moves = Vec::new();
        if to == LoanTo::Drafter {
            let keep = self.loan_keep();
            match self.kv_pool.loan_lend_moving(at, keep, want)? {
                Some(m) => moves = m,
                None => {
                    if let Some(p) = self.drafter_loan.as_mut() {
                        p.due = None;
                    }
                    return Ok(None);
                }
            }
        }
        Ok(Some((epoch, to, moves)))
    }

    /// After every rank answered hand-over `epoch`: to the pool, the lent ids become free ids now.
    pub fn drafter_loan_done(&mut self, epoch: u64, to: LoanTo, now: Instant) -> Result<()> {
        let Some(p) = self.drafter_loan.as_ref() else {
            bail!("drafter loan: hand-over {epoch} with the loan off");
        };
        ensure!(
            p.due.map(|d| d.0) == Some(to) && epoch == p.agreed.epoch + 1,
            "drafter loan: hand-over {epoch} to {to:?}, expected {:?} after {}",
            p.due.map(|d| d.0),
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
                p.take_backs += 1;
            } else {
                p.lend_backs += 1;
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

    /// Take-backs and lend-backs so far (`(0, 0)` when off).
    pub fn drafter_loan_counts(&self) -> (u64, u64) {
        self.drafter_loan
            .as_ref()
            .map_or((0, 0), |p| (p.take_backs, p.lend_backs))
    }
}
