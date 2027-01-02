// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — prompt lookup in the scheduler (`ONECAT_PROMPT_LOOKUP`, off by default; docs/features/prompt-lookup.md).
//
// When the end of a chat's text already stood earlier in the same chat, the tokens that followed there are a free draft.
// The verify step checks them like any drafter's: the engine draws the target's own token at every row and keeps drafts
// while they are equal, so the output distribution is the target's at any temperature (engine/sampler/spec.rs).
//   own rounds   a round replaces the usual step for every writing chat, so it runs only when each of them has a repeat;
//                one chat without a repeat keeps the usual step (a loaded drafter's round, or a plain step) for all.
//                The gate (lookup_gate.rs) also wants more tokens per second than that step should yield, and no chat
//                may fall behind it for the others' sake (a short repeat that often misleads).
//   overrides    a model whose rounds are fused with its device drafter keeps those rounds; a long repeat replaces that
//                chat's drafts.
// A chat whose lookups keep missing pauses (lookup_index.rs). Off (`None`): nothing here changes a decision.

#[path = "lookup_gate.rs"]
mod lookup_gate;
#[path = "lookup_index.rs"]
pub(crate) mod lookup_index;
#[cfg(test)]
#[path = "prompt_lookup_off_trace_tests.rs"]
mod off_trace_tests;
#[cfg(test)]
#[path = "prompt_lookup_replay_tests.rs"]
mod replay_tests;
#[cfg(test)]
#[path = "prompt_lookup_sampling_tests.rs"]
mod sampling_tests;
#[cfg(test)]
#[path = "prompt_lookup_sim_tests.rs"]
mod sim;
#[cfg(test)]
#[path = "prompt_lookup_tests.rs"]
mod tests;

use std::time::Instant;

use onecat_models::{LOOKUP_MAX_CHATS, LookupCaps};
use onecat_plan::PromptLookupConfig;

use self::lookup_gate::{GAIN_MARGIN, LookupGate, StepShape};
use self::lookup_index::{ChatLookup, Repeat};
use super::{ActiveSequence, ContinuousScheduler, ScheduledMtpRound, ScheduledWork};

/// Tokens indexed per scheduling step, over all chats (a longer prompt takes a few steps).
const INDEX_BUDGET: usize = 32_768;
const LOG_ROUNDS: u64 = 1_000;

/// Totals since the start, for logs, `/metrics` and the bench report.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub struct LookupCounters {
    /// Rounds that carried at least one copied draft.
    pub rounds: u64,
    /// Copied drafts verified (one per chat and round), their tokens, and the tokens the target agreed with.
    pub drafts: u64,
    pub proposed: u64,
    pub accepted: u64,
    /// Pauses of a chat after misses.
    pub cooldowns: u64,
    /// Steps where a repeat was found but the usual step ran: another writing chat had none, or it should be faster.
    pub declined: u64,
}

#[derive(Debug)]
pub(super) struct PromptLookup {
    cfg: PromptLookupConfig,
    caps: LookupCaps,
    gate: LookupGate,
    counters: LookupCounters,
    /// `counters` at the last log line.
    logged: LookupCounters,
    /// A step launched ahead is in flight, so the next step must be a plain one.
    hold: bool,
    /// The held step found a draft worth a round: launch nothing ahead of it.
    due: bool,
    inflight: Option<StepShape>,
    round_tokens: usize,
    /// `LookupGate::price` of the lookup round in flight.
    round_price: (f64, f64),
    last_step_end: Option<f64>,
    epoch: Instant,
    /// Tokens per chat of the device drafter's own rounds (overrides).
    drafter_yield: Option<f64>,
    /// Replaces the wall clock (tests, replays), in microseconds.
    clock_us: Option<f64>,
}

/// How a verify row counts in the statistics.
pub(super) struct RowCredit {
    pub(super) proposed: usize,
    pub(super) accepted: usize,
    /// The drafter's own work: its controllers learn from it, and its state is in step afterwards.
    pub(super) drafter: bool,
    pub(super) own_round: bool,
}

/// Books row `i` of a verify round that accepted `j` of `k` drafts.
pub(super) fn credit_row(
    lookup: &mut Option<PromptLookup>,
    seq: &mut ActiveSequence,
    lens: &[u8],
    i: usize,
    (j, k): (usize, usize),
) -> RowCredit {
    let mut credit = RowCredit {
        proposed: k,
        accepted: j,
        drafter: true,
        own_round: false,
    };
    let Some(pl) = lookup.as_mut() else {
        return credit;
    };
    let own = pl.caps.own_rounds && !lens.is_empty();
    pl.round_tokens += j + 1;
    let len = lens.get(i).map_or(0, |&l| usize::from(l));
    if own {
        (credit.proposed, credit.accepted) = (len, j.min(len));
        if let Some(chat) = seq.lookup.as_mut() {
            let (ratio, usual) = pl.round_price;
            chat.lead += (j + 1) as f64 / usual - ratio;
        }
    }
    credit.own_round = own;
    credit.drafter = !own && len == 0;
    if len > 0 {
        pl.counters.drafts += 1;
        pl.counters.proposed += len as u64;
        pl.counters.accepted += j.min(len) as u64;
        if let Some(chat) = seq.lookup.as_mut()
            && chat.observe(&pl.cfg, j.min(len), len)
        {
            pl.counters.cooldowns += 1;
        }
    } else if credit.drafter {
        let y = pl.drafter_yield.get_or_insert((j + 1) as f64);
        *y += 0.1 * ((j + 1) as f64 - *y);
    }
    credit
}

impl PromptLookup {
    /// One line when the last chat is done, and every `LOG_ROUNDS` rounds.
    fn log(&mut self, idle: bool) {
        let new = self.counters.rounds - self.logged.rounds;
        if new >= LOG_ROUNDS || (idle && self.counters != self.logged) {
            let (total, last) = (self.counters, self.counters.since(&self.logged));
            tracing::info!(
                rounds = total.rounds,
                draft_tokens = total.proposed,
                accepted_tokens = total.accepted,
                cooldowns = total.cooldowns,
                declined = total.declined,
                new_rounds = last.rounds,
                new_accept_rate = last.accept_rate().map(|r| (r * 1000.0).round() / 1000.0),
                "prompt lookup totals"
            );
            self.logged = self.counters;
        }
    }

    /// The repeat at the end of `seq`'s text, if it is indexed, not pausing and long enough.
    fn repeat(&self, seq: &mut ActiveSequence, min: usize, budget: &mut usize) -> Option<Repeat> {
        let room = seq.req.prompt_tokens.len() + seq.req.sampling.max_tokens.min(1 << 20);
        let chat = seq
            .lookup
            .get_or_insert_with(|| Box::new(ChatLookup::new(&self.cfg, room)));
        let ready = chat.extend(&seq.all_tokens, budget);
        let found = if chat.paused() || !ready {
            None
        } else {
            // The device takes token ids only (a vision placeholder can be negative).
            chat.find(&seq.all_tokens, min)
                .filter(|r| seq.all_tokens[r.src..].iter().take(8).all(|&t| t >= 0))
        };
        chat.watch(&seq.all_tokens, found);
        found
    }
}

impl ContinuousScheduler {
    /// Turns prompt lookup on when the switch is set and the runner supports it.
    pub fn with_prompt_lookup(
        mut self,
        cfg: Option<PromptLookupConfig>,
        caps: Option<LookupCaps>,
    ) -> Self {
        self.prompt_lookup = cfg.zip(caps).map(|(cfg, caps)| {
            tracing::info!(?cfg, ?caps, "prompt lookup on (ONECAT_PROMPT_LOOKUP)");
            PromptLookup {
                cfg,
                caps,
                gate: LookupGate::new(cfg.row_cost),
                counters: LookupCounters::default(),
                logged: LookupCounters::default(),
                hold: false,
                due: false,
                inflight: None,
                round_tokens: 0,
                round_price: (1.0, 1.0),
                last_step_end: None,
                epoch: Instant::now(),
                drafter_yield: None,
                clock_us: None,
            }
        });
        self
    }

    /// `None` = off.
    pub fn lookup_counters(&self) -> Option<LookupCounters> {
        self.prompt_lookup.as_ref().map(|p| p.counters)
    }

    /// `schedule_next` for a step the GPU already runs ahead of its commit: it cannot become a lookup round.
    pub fn schedule_next_ahead(&mut self) -> Option<ScheduledWork> {
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.hold = true;
        }
        let work = self.schedule_next();
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.hold = false;
        }
        work
    }

    /// The step after the one just scheduled should be a lookup round, so nothing may be launched ahead of it.
    pub fn lookup_due(&self) -> bool {
        self.prompt_lookup.as_ref().is_some_and(|p| p.due)
    }

    #[cfg(test)]
    pub(super) fn set_lookup_clock(&mut self, us: f64) {
        if let Some(pl) = self.prompt_lookup.as_mut() {
            pl.clock_us = Some(us);
        }
    }

    /// The end of a step: times the one in flight when a decode step came right before it.
    pub(super) fn time_lookup_step(&mut self, is_decode: bool) {
        let Some(pl) = self.prompt_lookup.as_mut() else {
            return;
        };
        let now = pl
            .clock_us
            .unwrap_or_else(|| pl.epoch.elapsed().as_secs_f64() * 1e6);
        let tokens = std::mem::take(&mut pl.round_tokens);
        let shape = pl.inflight.take();
        if is_decode && let (Some(prev), Some(s)) = (pl.last_step_end, shape) {
            pl.gate.observe(s, tokens.max(s.chats), now - prev);
        }
        pl.last_step_end = is_decode.then_some(now);
        pl.log(self.running.is_empty());
    }

    /// Notes the decode step that runs next.
    pub(super) fn note_lookup_step(&mut self, work: Option<&ScheduledWork>) {
        let Some(pl) = self.prompt_lookup.as_mut() else {
            return;
        };
        pl.inflight = match work {
            None => None,
            Some(ScheduledWork::Standard(s)) => Some(StepShape {
                chats: s.seqs.len(),
                rows: s.seqs.len(),
                lookup: false,
            }),
            Some(ScheduledWork::MtpRound(r)) => {
                let (chats, k) = (r.seq_ids.len(), r.round.mtp_steps.max(0) as usize);
                let lookup = pl.caps.own_rounds && !r.lookup_lens.is_empty();
                let bucket = onecat_models::lookup_bucket(&pl.caps.tiers, chats, k);
                Some(StepShape {
                    chats,
                    rows: bucket.filter(|_| lookup).unwrap_or(chats) * (k + 1),
                    lookup,
                })
            }
        };
    }

    /// Own rounds: one verify round for all writing chats (`draft` can use the loaded drafter, `ordinary` cannot),
    /// when each of them has a repeat and the copied drafts should beat the usual step.
    pub(super) fn next_lookup(
        &mut self,
        draft: &[usize],
        ordinary: &[usize],
    ) -> Option<ScheduledMtpRound> {
        let mut pl = self.prompt_lookup.take()?;
        pl.due = false;
        let round = self.lookup_round(&mut pl, draft, ordinary);
        self.prompt_lookup = Some(pl);
        round
    }

    fn lookup_round(
        &mut self,
        pl: &mut PromptLookup,
        draft: &[usize],
        ordinary: &[usize],
    ) -> Option<ScheduledMtpRound> {
        let chats = draft.len() + ordinary.len();
        let drafter = pl.caps.drafter;
        if !pl.caps.own_rounds
            || !(1..=LOOKUP_MAX_CHATS).contains(&chats)
            || (drafter && (!ordinary.is_empty() || !self.drafting_allowed()))
        {
            return None;
        }
        let mut rows: Vec<usize> = draft.iter().chain(ordinary).copied().collect();
        rows.sort_unstable();
        let min = if drafter {
            pl.cfg.over_drafter
        } else {
            pl.cfg.min_match
        };
        let mut budget = INDEX_BUDGET;
        // Every chat is asked, also after one without a repeat: the index and the scores must keep up.
        let repeats: Vec<Repeat> = rows
            .iter()
            .filter_map(|&i| pl.repeat(&mut self.running[i], min, &mut budget))
            .collect();
        if repeats.is_empty() || !rows.iter().all(|&i| self.can_verify(i)) {
            return None;
        }
        // A chat without a repeat would get one token from a round that costs it a whole usual step.
        if repeats.len() < chats {
            pl.counters.declined += 1;
            return None;
        }
        let mut widths: Vec<usize> = pl.caps.tiers.iter().map(|t| t.1).collect();
        widths.sort_unstable();
        widths.dedup();
        widths.retain(|&k| self.lookup_fits(&rows, k, pl.caps.max_kv));
        let mut options = Vec::with_capacity(widths.len());
        for &k in &widths {
            let Some(bucket) = onecat_models::lookup_bucket(&pl.caps.tiers, chats, k) else {
                continue;
            };
            let price = pl.gate.price(chats, drafter, bucket * (k + 1))?;
            let (mut tokens, mut fair) = (0.0, true);
            for (&i, r) in rows.iter().zip(&repeats) {
                let seq = &self.running[i];
                let done = seq.generated_tokens.len();
                let left = seq.req.sampling.max_tokens.saturating_sub(done).max(1);
                let chat = seq.lookup.as_deref();
                let e = chat.map_or(1.0, |c| c.expected(*r, k));
                let e = e.min(left as f64);
                tokens += e;
                // Nobody pays for the others' copies: see `ChatLookup::lead`.
                let lead = chat.map_or(0.0, |c| c.lead) + e / price.1 - price.0;
                fair &= lead >= -(1.0 + pl.cfg.lag * done as f64 / price.1);
            }
            if fair {
                options.push((k, price, (bucket * (k + 1), tokens)));
            }
        }
        let priced: Vec<(usize, f64)> = options.iter().map(|o| o.2).collect();
        let Some(best) = pl.gate.pick(chats, drafter, &priced) else {
            pl.counters.declined += u64::from(!widths.is_empty());
            return None;
        };
        if pl.hold {
            pl.due = true;
            return None;
        }
        let (k, price, _) = options[best];
        pl.round_price = price;
        let mut round = self.build_mtp_round(&rows, k)?;
        for (&i, r) in rows.iter().zip(&repeats) {
            let seq = &mut self.running[i];
            let chat = seq.lookup.as_mut()?;
            chat.draft(&seq.all_tokens, *r, k, &mut round.round.host_drafts);
            round.lookup_lens.push(k as u8);
        }
        pl.gate.ran();
        pl.counters.rounds += 1;
        tracing::debug!(
            target: "onecat_engine::spec_round",
            seq_ids = ?round.seq_ids, k, lens = ?round.lookup_lens,
            "scheduled prompt-lookup round"
        );
        Some(round)
    }

    /// Overrides: puts long repeats in place of the device drafter's tokens in the round just built.
    pub(super) fn override_drafts(&mut self, rows: &[usize], round: &mut ScheduledMtpRound) {
        let Some(pl) = self.prompt_lookup.as_mut().filter(|p| !p.caps.own_rounds) else {
            return;
        };
        let k = round.round.mtp_steps.max(0) as usize;
        let bar = pl.drafter_yield.unwrap_or(1.0) * GAIN_MARGIN;
        let mut budget = INDEX_BUDGET;
        let mut drafts = Vec::with_capacity(rows.len() * k);
        let mut lens = Vec::with_capacity(rows.len());
        for &i in rows {
            let seq = &mut self.running[i];
            let repeat = pl.repeat(seq, pl.cfg.over_drafter, &mut budget);
            match (repeat, seq.lookup.as_mut()) {
                (Some(r), Some(c)) if c.expected(r, k) > bar => {
                    c.draft(&seq.all_tokens, r, k, &mut drafts);
                    lens.push(k as u8);
                }
                (r, _) => {
                    pl.counters.declined += u64::from(r.is_some());
                    drafts.extend(std::iter::repeat_n(-1, k));
                    lens.push(0);
                }
            }
        }
        if lens.iter().any(|&l| l > 0) {
            pl.counters.rounds += 1;
            round.round.host_drafts = drafts;
            round.lookup_lens = lens;
        }
    }

    /// Whether chat `i` can go through a verify step at all (as `can_draft`, without the drafter's conditions).
    fn can_verify(&self, i: usize) -> bool {
        let seq = &self.running[i];
        let prefix = self
            .detok_states
            .get(&seq.req.id)
            .map_or("", |d| d.decoded_text.as_str());
        Self::supports_spec_request(&seq.req)
            && !seq.needs_penalty_seed
            && !seq.needs_engram_seed
            && seq
                .req
                .token_mask
                .as_ref()
                .is_none_or(|m| m.supports_spec_verify(prefix))
    }

    /// Length, state slots and KV blocks for `k` drafts per chat.
    fn lookup_fits(&self, rows: &[usize], k: usize, max_kv: usize) -> bool {
        let limit = self.max_context.min(max_kv);
        let mut free = self.kv_pool.free_blocks();
        self.free_gdn_slots.len() >= rows.len() * (k + 1)
            && rows.iter().all(|&i| {
                let seq = &self.running[i];
                let need = self.extra_kv_blocks_needed(seq.req.id, seq.kv_len, k + 1);
                let fits = seq.kv_len + k < limit && need <= free;
                free = free.saturating_sub(need);
                fits
            })
    }
}
