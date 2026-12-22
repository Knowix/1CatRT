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
// "Old" is the keep time (`keep:<s>`), or with `auto` the ski-rental rule (onecat-kv `loan_age.rs`): history is old
// once the drafting time a lone chat gained or lost since its last use reaches the time to read it again (half
// that for history no later turn came back to). The benefit counts decoded tokens of a lone chat at the MEASURED
// rates below, not wall time; the decision is the scheduler's alone, the ranks follow its hand-overs.

use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use onecat_kv::{AutoAge, LoanAge, PoolLoanState};
use onecat_models::{AgreedLoan, LoanKeep, LoanTo};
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

/// `auto` rates (MEASURED): plain decode of one chat 50-52 tok/s; drafting at 16,384 tokens of context 106.6 (code)
/// and 86.5 (prose) tok/s, at 94,208 tokens 74.7 and 90.6 tok/s (W27 L27A, 2026-12-22 20:47Z, n = 1; speed valid
/// per CP-76, tokens on HOLD). The rule uses the mean of code and prose at each depth, linear in between and flat
/// outside. Reading 803 tok/s with FP16 sums up to 261K (F5T).
pub const LOAN_AUTO_PLAIN_TOK_S: f64 = 50.0;
pub const LOAN_AUTO_DRAFT_TOK_S: [(usize, f64); 2] = [(16_384, 96.55), (94_208, 82.65)];
pub const LOAN_AUTO_READ_TOK_S: f64 = 803.0;
/// Share of its re-read time a history that no later turn came back to must wait (one-shot chats go first).
pub const LOAN_AUTO_ONE_SHOT_WEIGHT: f64 = 0.5;
/// Block hashes of "came back" marks kept (oldest dropped first).
const LOAN_AUTO_MARKS: usize = 4096;

/// Drafting speed of one chat alone at context depth `depth` (tok/s) as `auto` assumes it.
pub fn loan_auto_draft_tok_s(depth: usize) -> f64 {
    let [(d0, r0), (d1, r1)] = LOAN_AUTO_DRAFT_TOK_S;
    let x = depth.clamp(d0, d1);
    r0 + (r1 - r0) * (x - d0) as f64 / (d1 - d0) as f64
}

/// Seconds one token decoded alone gains with drafting at context depth `depth` (`auto`).
pub fn loan_auto_gain_s(depth: usize) -> f64 {
    (1.0 / LOAN_AUTO_PLAIN_TOK_S - 1.0 / loan_auto_draft_tok_s(depth)).max(0.0)
}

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
    /// `auto`: drafting seconds a lone chat gained or lost so far, and the lone chat's (id, tokens) at the last pass.
    benefit_s: f64,
    solo: Option<(u64, usize)>,
    /// `auto`: block hashes where a later turn found its chat's history, oldest first; running ids already marked.
    returned: HashSet<u64>,
    returned_order: VecDeque<u64>,
    marked: HashSet<u64>,
}

/// The age rule of the switch value, with the `auto` inputs as they stand.
fn loan_age(p: &LoanPolicy, block_size: usize) -> LoanAge<'_> {
    match p.agreed.keep {
        LoanKeep::Secs(s) => LoanAge::Keep(Some(Duration::from_secs(s))),
        LoanKeep::Inf => LoanAge::Keep(None),
        LoanKeep::Auto { fallback_s } => LoanAge::Auto(AutoAge {
            benefit_s: p.benefit_s,
            reread_s_per_block: block_size as f64 / LOAN_AUTO_READ_TOK_S,
            one_shot_weight: LOAN_AUTO_ONE_SHOT_WEIGHT,
            returned: &p.returned,
            fallback: Duration::from_secs(fallback_s),
        }),
    }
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
            keep = ?a.keep,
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
            benefit_s: 0.0,
            solo: None,
            returned: HashSet::new(),
            returned_order: VecDeque::new(),
            marked: HashSet::new(),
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

    /// `auto` inputs, once per pass: the lone decoding chat's new tokens add their drafting gain to the benefit;
    /// a newly admitted turn that found cached history marks the block where it matched (its chat came back).
    fn loan_account(&mut self) {
        let Some(p) = self.drafter_loan.as_ref() else {
            return;
        };
        let bs = self.kv_pool.block_size().max(1);
        let lone = (self.running.len() == 1 && self.waiting.is_empty())
            .then(|| &self.running[0])
            .filter(|s| !s.is_prefilling());
        let solo = lone.map(|s| (s.req.id, s.generated_tokens.len()));
        let gain = match (p.solo, solo, lone) {
            (Some((id0, n0)), Some((id, n)), Some(s)) if id0 == id && n > n0 => {
                (n - n0) as f64 * loan_auto_gain_s(s.kv_len)
            }
            _ => 0.0,
        };
        let mut marks = Vec::new();
        if matches!(p.agreed.keep, LoanKeep::Auto { .. }) {
            for s in self
                .running
                .iter()
                .filter(|s| !p.marked.contains(&s.req.id))
            {
                let cached = s
                    .req
                    .prompt_tokens
                    .len()
                    .saturating_sub(s.initial_uncached_tokens);
                let blocks = cached / bs;
                let mark = (blocks > 0)
                    .then(|| {
                        let head = &s.req.prompt_tokens
                            [..(blocks * bs + 1).min(s.req.prompt_tokens.len())];
                        self.peek_resident_hashes(head, &s.req.vision_images, s.req.lora_hash())
                    })
                    .and_then(|h| (h.len() == blocks).then(|| h[blocks - 1]));
                // A chat that came back: the end of this turn's prompt is its history too (text prompts; the
                // newest turn must not look one-shot).
                let mut hs: Vec<u64> = mark.into_iter().collect();
                if !hs.is_empty() && s.req.vision_images.is_empty() {
                    let full = s.req.prompt_tokens.len() / bs * bs;
                    hs.extend(
                        self.kv_pool
                            .compute_block_hashes_for_lora(
                                &s.req.prompt_tokens[..full],
                                s.req.lora_hash(),
                            )
                            .last(),
                    );
                }
                marks.push((s.req.id, hs));
            }
        }
        let running: HashSet<u64> = self.running.iter().map(|s| s.req.id).collect();
        let Some(p) = self.drafter_loan.as_mut() else {
            return;
        };
        p.benefit_s += gain;
        p.solo = solo;
        p.marked.retain(|id| running.contains(id));
        for (id, hs) in marks {
            p.marked.insert(id);
            for h in hs {
                if p.returned.insert(h) {
                    p.returned_order.push_back(h);
                }
            }
            while p.returned_order.len() > LOAN_AUTO_MARKS
                && let Some(old) = p.returned_order.pop_front()
            {
                p.returned.remove(&old);
            }
        }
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
        if self.drafter_loan.is_none() {
            return false;
        }
        self.loan_account();
        let need = self.loan_need_blocks();
        let bs = self.kv_pool.block_size().max(1);
        let calm = self.waiting.is_empty() && self.running.len() <= 1;
        let Some(p) = self.drafter_loan.as_ref() else {
            return false;
        };
        let age = loan_age(p, bs);
        let check_due = p
            .checked_at
            .is_none_or(|t| now.saturating_duration_since(t) >= LOAN_CHECK_EVERY);
        let dwell = p
            .reclaimed_at
            .is_none_or(|t| now.duration_since(t) >= LOAN_DWELL);
        self.kv_pool.loan_note_time(now, age);
        let (to, want, checked) = match self.kv_pool.loan_state() {
            Some(PoolLoanState::Drafter) => {
                let want = need + LOAN_MARGIN_BLOCKS;
                let free = self.kv_pool.loan_free_nonlent();
                let short = free < want && free + self.kv_pool.loan_old_history(now, age).0 < want;
                (short.then_some(LoanTo::Pool), want, false)
            }
            Some(PoolLoanState::Pool) => {
                let want = need + LOAN_MARGIN_BLOCKS + LOAN_BAND_BLOCKS;
                let calm = check_due && calm && dwell;
                let room = calm
                    && self
                        .kv_pool
                        .loan_lend_check(now, age, want)
                        .is_some_and(|c| c.ok());
                (room.then_some(LoanTo::Drafter), want, calm)
            }
            None => (None, 0, false),
        };
        if let Some(p) = self.drafter_loan.as_mut() {
            p.due = to.map(|t| (t, now, want));
            if checked {
                p.checked_at = Some(now);
            }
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
            let bs = self.kv_pool.block_size().max(1);
            let lent = match self.drafter_loan.as_ref() {
                Some(p) => self.kv_pool.loan_lend_moving(at, loan_age(p, bs), want)?,
                None => None,
            };
            match lent {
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
            benefit_s = self.drafter_loan.as_ref().map_or(0.0, |p| p.benefit_s),
            "W29 drafter loan: hand-over done"
        );
        Ok(())
    }

    /// `auto`: drafting seconds a lone chat gained or lost so far (0 when off).
    pub fn drafter_loan_benefit_s(&self) -> f64 {
        self.drafter_loan.as_ref().map_or(0.0, |p| p.benefit_s)
    }

    /// Take-backs and lend-backs so far (`(0, 0)` when off).
    pub fn drafter_loan_counts(&self) -> (u64, u64) {
        self.drafter_loan
            .as_ref()
            .map_or((0, 0), |p| (p.take_backs, p.lend_backs))
    }
}
