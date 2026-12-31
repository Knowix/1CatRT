// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefill-share — new prompts while other chats write (opt-in, default OFF).
//
// Switch A, `ONECAT_PREFILL_SHORT_FIRST=<N>` (recommended 4096): a prompt with at most N tokens left to read
// goes before longer ones. Guard: later prompts may overtake a long prompt by at most its own length, or
// 2 x N if that is more; after that it keeps its place in the arrival order until it is done.
//
// Switch B, `ONECAT_PREFILL_DECODE_SHARE=<percent>` (example 25): while a long prompt is read (more than N
// tokens at admission, 4096 when switch A is off), the writing chats get this share of the time instead of
// exactly one decode step per chunk. Short prompts keep the engine's rule. One step always runs.
//
// `ONECAT_PREFILL_ONE_PROMPT=1` (proposed by W13): a prefill step holds rows of one prompt only. Today the
// next prompt fills the room a finished prompt leaves, which costs that prompt the DCP fast path and can cost
// a step the long-prompt skip. Price: one partly filled step per prompt.
//
// DCP mode: one prompt at a time can be read on the fast path (`ONECAT_PREFILL_LOCALKV`, localkv_plan.rs). It
// must be alone in its steps, start at row 0 and never be interrupted; else every later chunk of it costs about
// 1 to 2 s more. So switch A does not interrupt a prompt while it is on that path: a short prompt then waits
// for at most the rows that fit there (about 17,400 at 17 MiB).
//
// The order comes from token counts, the decode share from the measured step times. One coordinator decides
// and sends the same step to every rank, so the ranks cannot disagree. The switches change which rows share a
// step and in which order. As today with several chats, that can move the last digits of a result.
// Single pipeline stage without a Prefill Lane only; ignored elsewhere.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

use super::policy::order_prefill_indices;
use super::{ActiveSequence, ContinuousScheduler, SchedulePolicy};

const ENV_SHORT_FIRST: &str = "ONECAT_PREFILL_SHORT_FIRST";
const ENV_DECODE_SHARE: &str = "ONECAT_PREFILL_DECODE_SHARE";
const ENV_ONE_PROMPT: &str = "ONECAT_PREFILL_ONE_PROMPT";
/// Prompts above this many tokens count as long for switch B when switch A is off.
const LONG_PROMPT_TOKENS: usize = 4_096;

/// Parses `N`: unset, empty and `0` are off, else 512..=65536. Anything else is an error (treated as off).
pub(super) fn parse_short_first(v: Option<&str>) -> Result<usize, String> {
    match v.map(str::trim) {
        None | Some("" | "0") => Ok(0),
        Some(s) => match s.parse::<usize>() {
            Ok(n) if (512..=65_536).contains(&n) => Ok(n),
            _ => Err(format!("{ENV_SHORT_FIRST}={s}: expected 0 or 512..=65536")),
        },
    }
}

/// Parses the percent: unset, empty and `0` are off, else 1..=75.
pub(super) fn parse_decode_share(v: Option<&str>) -> Result<usize, String> {
    match v.map(str::trim) {
        None | Some("" | "0") => Ok(0),
        Some(s) => match s.parse::<usize>() {
            Ok(p) if (1..=75).contains(&p) => Ok(p),
            _ => Err(format!("{ENV_DECODE_SHARE}={s}: expected 0..=75")),
        },
    }
}

/// Reads one switch once, logs it when it is on, and falls back to off (with an error line) when malformed.
pub(super) fn env_switch(
    cell: &'static OnceLock<usize>,
    name: &'static str,
    parse: impl Fn(Option<&str>) -> Result<usize, String>,
) -> usize {
    *cell.get_or_init(|| match parse(std::env::var(name).ok().as_deref()) {
        Ok(0) => 0,
        Ok(n) => {
            tracing::info!(switch = name, value = n, "W20 prefill switch on");
            n
        }
        Err(e) => {
            tracing::error!("W20 prefill switch ignored: {e}");
            0
        }
    })
}

pub(super) fn short_first_from_env() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    env_switch(&N, ENV_SHORT_FIRST, parse_short_first)
}

/// Parses an on/off switch: unset, empty and `0` are off, `1` is on.
pub(super) fn parse_on_off(name: &str, v: Option<&str>) -> Result<usize, String> {
    match v.map(str::trim) {
        None | Some("" | "0") => Ok(0),
        Some("1") => Ok(1),
        Some(s) => Err(format!("{name}={s}: expected 0 or 1")),
    }
}

pub(super) fn one_prompt_from_env() -> bool {
    static ON: OnceLock<usize> = OnceLock::new();
    env_switch(&ON, ENV_ONE_PROMPT, |v| parse_on_off(ENV_ONE_PROMPT, v)) == 1
}

pub(super) fn decode_share_from_env() -> usize {
    static P: OnceLock<usize> = OnceLock::new();
    env_switch(&P, ENV_DECODE_SHARE, parse_decode_share)
}

/// Switch B: after each chunk of a long prompt the writers are owed `chunk time * percent / (100 - percent)`.
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct DecodeShare {
    percent: u64,
    /// The prefill step in flight is a long prompt's and other chats write.
    armed: bool,
    owed_us: u64,
}

impl DecodeShare {
    /// One chunk counts for at most this long, so a stalled step cannot hold the new chat back.
    const MAX_CHUNK_US: u64 = 5_000_000;

    /// A prefill step was handed out.
    pub(super) fn arm(&mut self, long_prompt_with_writers: bool) {
        self.owed_us = 0;
        self.armed = self.percent > 0 && long_prompt_with_writers;
    }

    pub(super) fn observe(&mut self, is_decode: bool, step_us: u64) {
        if is_decode {
            self.owed_us = self.owed_us.saturating_sub(step_us);
        } else if std::mem::take(&mut self.armed) {
            self.owed_us = step_us.min(Self::MAX_CHUNK_US) * self.percent / (100 - self.percent);
        }
    }

    pub(super) fn owed(&self) -> bool {
        self.owed_us > 0
    }

    pub(super) fn clear(&mut self) {
        self.armed = false;
        self.owed_us = 0;
    }
}

impl ActiveSequence {
    /// Prompt tokens still to read.
    pub(super) fn prompt_left(&self) -> usize {
        self.req
            .prompt_tokens
            .len()
            .saturating_sub(self.prompt_processed)
    }
}

/// Tokens by which later prompts may overtake a prompt that had `uncached` tokens to read at admission.
pub(super) fn overtake_limit(uncached: usize, short: usize) -> usize {
    uncached.max(short.saturating_mul(2))
}

/// Whether a later short prompt goes before `s`: `s` is long and has not used up its limit.
pub(super) fn may_be_overtaken(
    s: &ActiveSequence,
    short: usize,
    overtaken: &HashMap<u64, usize>,
) -> bool {
    let passed = overtaken.get(&s.req.id).copied().unwrap_or(0);
    s.prompt_left() > short && passed < overtake_limit(s.initial_uncached_tokens, short)
}

/// Switch A order over arrival order `running`: the prompt on the DCP fast path (`fast`), then prompts with at
/// most `short` tokens left and long prompts that used up their overtake limit, then the other long ones;
/// arrival order inside each group.
pub(super) fn short_first_order(
    running: &[ActiveSequence],
    short: usize,
    overtaken: &HashMap<u64, usize>,
    fast: Option<u64>,
) -> Vec<usize> {
    let mut order: Vec<usize> = (0..running.len())
        .filter(|&i| running[i].is_prefilling())
        .collect();
    order.sort_by_key(|&i| {
        let s = &running[i];
        (
            fast != Some(s.req.id),
            may_be_overtaken(s, short, overtaken),
        )
    });
    order
}

impl ContinuousScheduler {
    /// Overrides the env-derived switch A (tests and explicit configs), 0 = off.
    pub fn with_prefill_short_first(mut self, tokens: usize) -> Self {
        self.prefill_short_first = tokens;
        self
    }

    /// Overrides the env-derived switch B (tests and explicit configs), 0 = off, at most 75.
    pub fn with_prefill_decode_share(mut self, percent: usize) -> Self {
        self.policy.share.percent = percent.min(75) as u64;
        self
    }

    /// Overrides the env-derived one-prompt-per-step switch (tests and explicit configs).
    pub fn with_prefill_one_prompt(mut self, on: bool) -> Self {
        self.prefill_one_prompt = on;
        self
    }

    /// Whether a prefill step that already holds a prompt must not take another one.
    pub(super) fn prefill_step_closed(&self, prompts: usize) -> bool {
        self.prefill_one_prompt && prompts > 0 && self.prefill_switches_allowed()
    }

    /// Switch B: arms the decode share when the step's first prompt is a long one and other chats write.
    pub(super) fn arm_decode_share(&mut self, first_seq: Option<u64>, mixed: bool) {
        let long = match self.prefill_short_first {
            0 => LONG_PROMPT_TOKENS,
            n => n,
        };
        let is_long = self
            .running
            .iter()
            .any(|s| Some(s.req.id) == first_seq && s.initial_uncached_tokens > long);
        let on = mixed && is_long && self.prefill_switches_allowed();
        self.policy.share.arm(on);
    }

    /// The W20 switches act on a single pipeline stage without a Prefill Lane.
    pub(super) fn prefill_switches_allowed(&self) -> bool {
        self.policy.pp_stages() <= 1 && !self.prefill_lane_enabled()
    }

    /// Switch A order for the next prefill step, or `None` = keep the engine's own order.
    pub(super) fn short_first_prefill_order(&self) -> Option<Vec<usize>> {
        (self.prefill_short_first > 0 && self.prefill_switches_allowed()).then(|| {
            short_first_order(
                &self.running,
                self.prefill_short_first,
                &self.prefill_overtaken,
                self.prefill_fast_track.map(|(id, _)| id),
            )
        })
    }

    /// The order in which the prompts being read get their rows: switch A, else the engine's own order.
    pub(super) fn prefill_step_order(&self, hold_tails: bool) -> Vec<usize> {
        self.short_first_prefill_order().unwrap_or_else(|| {
            let arrival = hold_tails
                || self.policy.pp_stages() <= 1
                || self.policy.schedule_policy() == SchedulePolicy::Fcfs;
            order_prefill_indices(&self.running, Instant::now(), arrival)
        })
    }

    /// Books `rows` read for running index `served` on every earlier prompt that comes after it in `order`.
    /// Counts survive a preemption (same id, back in `waiting`) and go when the request is gone.
    pub(super) fn note_prefill_overtake(&mut self, order: &[usize], served: usize, rows: usize) {
        if self.prefill_short_first == 0 || !self.prefill_switches_allowed() {
            return;
        }
        let (running, waiting) = (&self.running, &self.waiting);
        self.prefill_overtaken.retain(|id, _| {
            running.iter().any(|s| s.req.id == *id) || waiting.iter().any(|w| w.req.id == *id)
        });
        let after = order.iter().skip_while(|&&i| i != served).skip(1);
        for &i in after.filter(|&&i| i < served) {
            *self
                .prefill_overtaken
                .entry(self.running[i].req.id)
                .or_insert(0) += rows;
        }
    }

    /// Overrides the rows one prompt can keep on the DCP fast path (tests), 0 = no fast path.
    #[cfg(test)]
    pub(crate) fn with_prefill_fast_rows(mut self, rows: usize) -> Self {
        self.prefill_fast_rows = rows;
        self
    }

    /// Books a prefill step of `chunks` (`(running index, start, end)`) and mirrors which prompt the model
    /// keeps on the DCP fast path. Used for ordering only: a wrong guess costs time, never a result.
    pub(super) fn note_prefill_step(&mut self, chunks: &[(usize, usize, usize)]) {
        if self.prefill_fast_rows == 0 || self.kv_pool.dcp_size() < 2 {
            return;
        }
        let track = self.prefill_fast_track;
        self.prefill_fast_track = match *chunks {
            [(idx, start, end)] => {
                let id = self.running[idx].req.id;
                let fits = end - start > 16 && end <= self.prefill_fast_rows;
                (fits && (start == 0 || track == Some((id, start)))).then_some((id, end))
            }
            _ => track.filter(|&(id, _)| !chunks.iter().any(|c| self.running[c.0].req.id == id)),
        };
    }
}
