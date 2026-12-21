// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-lookup-window — prompt lookup appended to a fully confident DSpark window (exact).
//
// `ONECAT_DSV41_SPEC_LOOKUP=<W>:<L>` (off by default; needs dspark, CUDA graph rounds and
// `ONECAT_DSV41_SPEC_WINDOW`). DSpark still makes `ONECAT_DSV41_SPEC_K` drafts and the confidence
// window still cuts them. Only when all K pass the cut AND the text repeats itself (the last `L`
// or more tokens occurred before, and the K tokens that followed there are exactly DSpark's K
// drafts) the round is widened to `W` drafts: the tokens that followed there are drafts `K+1..=W`.
// Text that copies its prompt (code edits, quotes, boilerplate) then moves `W + 1` tokens per round
// instead of `K + 1`; every other round is what it was.
//
// Exactness: the extra drafts are only drafts. The engine keeps `drafts[m] == verify[m]` prefixes,
// so every emitted token is the target's own greedy token at its position. The verify graph has
// `W + 1` rows in those rounds; like any other width its rows can differ from another width's by
// summation rounding (the class the window already has), never by accepting a wrong draft.
//
// Every rank takes the same decision: it is a pure function of the gathered confidences, the
// gathered drafts and the token history, which each rank builds from the same step inputs.
//
// Limits: one sequence per round (`max_batch` 1: aux rows of a narrower verify are packed per
// sequence). Sampled rounds and eager rounds verify all `W` drafts (lookup tokens, else the last
// draft repeated), because the engine's sampler reads every row.

use anyhow::{Result, anyhow, ensure};
use onecat_plan::ModelFamily;
use tracing::info;

use crate::MtpRoundInput;

use super::DeepseekV41Rank;
use super::spec::{ENV_SPEC, ENV_SPEC_K, MAX_ROUND_K, SpecMode};
use super::spec_graph::ENV_SPEC_GRAPHS;
use super::spec_window::{DRAFT_PAD, ENV_SPEC_WINDOW};

pub const ENV_SPEC_LOOKUP: &str = "ONECAT_DSV41_SPEC_LOOKUP";
/// Longest suffix compared: longer matches are equally good.
const MAX_MATCH: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LookupConfig {
    /// DSpark drafts per round (`ONECAT_DSV41_SPEC_K`).
    pub draft_k: usize,
    /// Drafts of a widened round.
    pub width: usize,
    /// Shortest repeated suffix that may widen a round.
    pub min_match: usize,
}

fn is_off(v: Option<&str>) -> bool {
    matches!(v.map(str::trim), None | Some("" | "0" | "off"))
}

/// On for this model family in this process's environment (the engine then seeds cached prompt prefixes into the
/// token history, as for the n-gram drafter).
pub fn spec_lookup_requested(family: ModelFamily) -> bool {
    let var = |k: &str| std::env::var(k).ok();
    family == ModelFamily::DeepseekV41
        && !is_off(var(ENV_SPEC_LOOKUP).as_deref())
        && !is_off(var(ENV_SPEC).as_deref())
}

impl LookupConfig {
    /// `None` when off. `draft_k` = the parsed `ONECAT_DSV41_SPEC_K`.
    pub fn parse(
        get: impl Fn(&str) -> Option<String>,
        mode: SpecMode,
        draft_k: usize,
    ) -> Result<Option<Self>> {
        let v = get(ENV_SPEC_LOOKUP);
        let v = v.as_deref();
        if is_off(v) {
            return Ok(None);
        }
        let v = v.unwrap_or_default().trim();
        let (width, min_match) = v
            .split_once(':')
            .and_then(|(w, l)| Some((w.trim().parse().ok()?, l.trim().parse().ok()?)))
            .ok_or_else(|| {
                anyhow!("{ENV_SPEC_LOOKUP}={v}: expected off or <drafts>:<shortest match>")
            })?;
        ensure!(
            mode == SpecMode::Dspark,
            "{ENV_SPEC_LOOKUP}: needs {ENV_SPEC}=dspark"
        );
        ensure!(
            draft_k < width && width <= MAX_ROUND_K,
            "{ENV_SPEC_LOOKUP}={v}: drafts must be {ENV_SPEC_K} + 1 = {}..={MAX_ROUND_K}",
            draft_k + 1
        );
        ensure!(
            (2..=MAX_MATCH).contains(&min_match),
            "{ENV_SPEC_LOOKUP}={v}: shortest match must be 2..={MAX_MATCH}"
        );
        ensure!(
            !is_off(get(ENV_SPEC_WINDOW).as_deref()),
            "{ENV_SPEC_LOOKUP}: needs {ENV_SPEC_WINDOW} (a round is widened only after the cut)"
        );
        Ok(Some(Self {
            draft_k,
            width,
            min_match,
        }))
    }

    pub fn check(&self, max_batch: usize, graphs: bool, rank: usize) -> Result<()> {
        ensure!(
            graphs,
            "{ENV_SPEC_LOOKUP}: needs CUDA graphs and {ENV_SPEC_GRAPHS}=1"
        );
        ensure!(
            max_batch == 1,
            "{ENV_SPEC_LOOKUP}: one sequence only (max_batch {max_batch})"
        );
        if rank == 0 {
            info!(
                draft_k = self.draft_k,
                width = self.width,
                min_match = self.min_match,
                "DSV41 spec lookup config"
            );
        }
        Ok(())
    }

    /// Drafts `draft_k..width` when the history continues exactly like `drafts` (DSpark's).
    pub fn extension(&self, hist: &[i32], drafts: &[i32]) -> Option<Vec<i32>> {
        let next = continuation(hist, self.width, self.min_match)?;
        (drafts.len() == self.draft_k && next[..self.draft_k] == *drafts)
            .then(|| next[self.draft_k..].to_vec())
    }

    /// All `k` drafts of a round that must verify every row: DSpark's, then the lookup's when it
    /// agrees, else the last draft repeated.
    pub fn fill(&self, hist: &[i32], drafts: &[i32], k: usize) -> Vec<i32> {
        let mut out = drafts.to_vec();
        if let Some(ext) = self.extension(hist, drafts) {
            out.extend(ext);
        }
        out.resize(k, drafts.last().copied().unwrap_or(0));
        out
    }

    /// Graph round: DSpark's `draft_k` drafts and the window's width `w` -> `width` drafts and the
    /// width to verify. Only a full window (`w == draft_k`) can grow; drafts past `w` are pads.
    pub fn widen(&self, hist: &[i32], mut drafts: Vec<i32>, w: usize) -> (Vec<i32>, usize) {
        let ext = (w == self.draft_k)
            .then(|| self.extension(hist, &drafts))
            .flatten();
        let w = ext.as_ref().map_or(w, |_| self.width);
        drafts.extend(ext.unwrap_or_default());
        drafts.resize(self.width, DRAFT_PAD);
        (drafts, w)
    }
}

/// The `n` tokens that followed the most recent earlier occurrence of the longest repeated suffix
/// of `hist` (`min_match..=MAX_MATCH` tokens); `None` when the longest one is shorter. A copy that
/// reaches the end of `hist` goes on into its own output (text that repeats with a short period).
pub fn continuation(hist: &[i32], n: usize, min_match: usize) -> Option<Vec<i32>> {
    let (&last, head) = hist.split_last()?;
    let (mut best, mut at) = (0usize, 0usize);
    for end in (0..head.len()).rev() {
        if head[end] != last {
            continue;
        }
        let len = head[..=end]
            .iter()
            .rev()
            .zip(hist.iter().rev())
            .take(MAX_MATCH)
            .take_while(|(a, b)| a == b)
            .count();
        if len > best {
            (best, at) = (len, end + 1);
            if best == MAX_MATCH {
                break;
            }
        }
    }
    (best >= min_match).then(|| {
        let mut out: Vec<i32> = Vec::with_capacity(n);
        for i in at..at + n {
            out.push(hist.get(i).copied().unwrap_or_else(|| out[i - hist.len()]));
        }
        out
    })
}

/// TEST ONLY (branch optb/w20-lookup-ab10, never serving): `ONECAT_DSV41_SPEC_AB=<digits>` names
/// the arm of every request in order, so one engine process compares them on the same load and link
/// state: 0 = DSpark cut at 4 drafts, 1 = DSpark at K, 2 = DSpark at K + lookup. Requests after the
/// last digit run arm 0. Every rank reads the same string and sees the same steps.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AbSwitch {
    plan: Vec<u8>,
    request: usize,
}

pub const ENV_SPEC_AB: &str = "ONECAT_DSV41_SPEC_AB";

impl AbSwitch {
    /// `None` when unset; an empty or any other string is an error.
    pub fn parse(v: Option<&str>) -> Result<Option<Self>> {
        let Some(v) = v.map(str::trim) else {
            return Ok(None);
        };
        ensure!(
            !v.is_empty() && v.bytes().all(|c| (b'0'..=b'2').contains(&c)),
            "{ENV_SPEC_AB}: one digit 0, 1 or 2 per request, got {v:?}"
        );
        Ok(Some(Self {
            plan: v.bytes().map(|c| c - b'0').collect(),
            request: 0,
        }))
    }

    /// A new request starts with the step that holds its position 0 (every rank sees the same steps).
    pub fn observe_prefill(&mut self, input: &crate::StepInput) {
        let start = input.query_start_loc.first().copied().unwrap_or(0).max(0) as usize;
        if input.num_seqs == 1 && input.positions.get(start) == Some(&0) {
            self.request += 1;
        }
    }

    pub fn arm(&self) -> u8 {
        let i = self.request.checked_sub(1);
        i.and_then(|i| self.plan.get(i)).copied().unwrap_or(0)
    }

    pub fn request(&self) -> usize {
        self.request
    }
}

impl DeepseekV41Rank {
    /// History of the round's only sequence, with the lookup switch; `None` when off.
    fn spec_lookup(&self, round: &MtpRoundInput) -> Option<(LookupConfig, &[i32])> {
        let s = self.spec.as_ref()?;
        let slot = round.mtp_seq_slots.first().copied().unwrap_or(-1);
        let hist = s.ngram.history(slot);
        // A history that does not end with the round's token (never seen so far) is not this text.
        let same = hist.last() == round.last_accepted_tokens.first();
        Some((s.cfg.lookup?, if same { hist } else { &[] }))
    }

    /// Graph rounds: DSpark's drafts and the picked width -> the round's K drafts and width
    /// (sampled rounds: all K). Unchanged when off.
    pub(super) fn spec_lookup_widen(
        &mut self,
        round: &MtpRoundInput,
        drafts: Vec<i32>,
        w: usize,
    ) -> (Vec<i32>, usize) {
        let Some((cfg, hist)) = self.spec_lookup(round) else {
            return (drafts, w);
        };
        let (drafts, wide) = if round.materialize_logits {
            (cfg.fill(hist, &drafts, cfg.width), cfg.width)
        } else {
            match self
                .spec
                .as_ref()
                .and_then(|s| s.ab.as_ref())
                .map(|a| a.arm())
            {
                Some(0) => cfg.widen(&[], drafts, w.min(4)),
                Some(1) => cfg.widen(&[], drafts, w),
                _ => cfg.widen(hist, drafts, w),
            }
        };
        if let Some(s) = self.spec.as_mut() {
            s.window.widened(w, wide);
        }
        (drafts, wide)
    }

    /// Eager rounds: every one of the round's K drafts. Unchanged when off.
    pub(super) fn spec_lookup_fill(&self, round: &MtpRoundInput, drafts: Vec<i32>) -> Vec<i32> {
        match self.spec_lookup(round) {
            Some((cfg, hist)) => cfg.fill(hist, &drafts, round.mtp_steps.max(0) as usize),
            None => drafts,
        }
    }
}

#[cfg(test)]
#[path = "spec_lookup_tests.rs"]
mod tests;
