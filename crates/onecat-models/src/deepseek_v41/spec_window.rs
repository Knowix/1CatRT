// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-spec — DSpark draft confidence and a confidence-cut verify window (exact).
//
// Off by default. Two flags, read once when spec decoding is built:
//
// - `ONECAT_DSV41_SPEC_CONF=1`: the drafter's Markov steps also compute the drafter's top-1
//   probability of every draft (`onecat_spec_markov_step_local_argmax_lse_bf16` + the `_conf`
//   pick: same argmax and tie-break, so the draft tokens do not change). Rank 0 logs one
//   `DSV41 spec conf` line per graph round with the probabilities, the verified width and the
//   accepted count: the data a threshold is tuned on.
// - `ONECAT_DSV41_SPEC_WINDOW=p:<t>` (cut at the first draft whose probability is below `t`) or
//   `cum:<t>` (cut where the running product of probabilities falls below `t`), with
//   `ONECAT_DSV41_SPEC_WINDOW_MIN` (default 1) drafts always verified. Turns CONF on. A graph
//   round then verifies only the first `w <= K` drafts (`w + 1` rows) with a verify graph captured
//   for that width (`spec_capture_widths` lists `min..K`; the engine captures verify-only graphs
//   for the widths below K, `onecat-engine/src/engine/spec_extra_capture.rs`), and hands the
//   engine K drafts / K + 1 verify tokens padded with `DRAFT_PAD` / `VERIFY_PAD`.
//
// Exactness: the engine's greedy accept is `while m < K && drafts[m] == verify[m]`. Rows `0..=w`
// are the target's own greedy tokens at their positions, computed by the same verify forward as an
// uncut round would (only the number of rows differs); `drafts[w] = DRAFT_PAD` (< 0) never equals
// a token, so the accept stops at `w` at the latest and the emitted tokens are `verify[0..=j]`,
// `j <= w`. Padded rows are never read. Every committed token is the target's greedy token, as in
// an uncut round; the cut only changes how many drafts are offered. Rounding: the verify forward
// with fewer rows uses the same multi-row path, so a row's logits can differ from the uncut round
// by summation-order rounding only (the class M8 already has vs FULL); the GPU plan checks tokens.
//
// Limits (fall back to the full K window, never to a wrong result): one sequence per round
// (bucket 1: aux rows of a narrower verify are packed per sequence), greedy rounds only (sampled
// rounds need every row's logits), graph rounds only, widths whose verify graph exists (the
// engine fails start-up unless every rank captured it, so all ranks agree). The cut decision is a
// pure function of the probabilities, which every rank computes from the same gathered bytes.

use anyhow::{Result, anyhow, bail, ensure};
use tracing::info;

use crate::blocks::SpecRoundHelpers;
use crate::{MtpRoundInput, MtpSyncInput};

use super::spec::{MAX_ROUND_K, MAX_SPEC_K, SpecConfig, SpecMode};
use super::spec_stats::trim_hist;

pub const ENV_SPEC_CONF: &str = "ONECAT_DSV41_SPEC_CONF";
pub const ENV_SPEC_WINDOW: &str = "ONECAT_DSV41_SPEC_WINDOW";
pub const ENV_SPEC_WINDOW_MIN: &str = "ONECAT_DSV41_SPEC_WINDOW_MIN";

/// Draft placed after the cut: never equal to a token, so the greedy accept stops there.
pub const DRAFT_PAD: i32 = -1;
/// Verify row past the cut: never read (the accept stops at the cut row).
pub const VERIFY_PAD: i32 = -2;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowPolicy {
    Off,
    /// Cut at the first draft whose top-1 probability is below the threshold.
    Prob(f32),
    /// Cut where the running product of top-1 probabilities falls below the threshold.
    Cum(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindowConfig {
    /// Compute (and log) the drafter's top-1 probability per draft.
    pub conf: bool,
    pub policy: WindowPolicy,
    /// Drafts always verified (1..=K).
    pub min_w: usize,
}

impl WindowConfig {
    pub const OFF: Self = Self {
        conf: false,
        policy: WindowPolicy::Off,
        min_w: 1,
    };

    pub fn on(&self) -> bool {
        self.policy != WindowPolicy::Off
    }

    /// Parses the flags for spec width `k`; everything off when unset.
    pub fn parse(get: impl Fn(&str) -> Option<String>, k: usize) -> Result<Self> {
        let conf = match get(ENV_SPEC_CONF).as_deref().map(str::trim) {
            None | Some("" | "0" | "off") => false,
            Some("1" | "on") => true,
            Some(v) => bail!("{ENV_SPEC_CONF}={v}: expected 0 or 1"),
        };
        let policy = parse_policy(get(ENV_SPEC_WINDOW).as_deref())?;
        let min_w = match get(ENV_SPEC_WINDOW_MIN).as_deref().map(str::trim) {
            None | Some("") => 1,
            Some(v) => v
                .parse::<usize>()
                .map_err(|_| anyhow!("{ENV_SPEC_WINDOW_MIN}={v}: not a number"))?,
        };
        if !conf && policy == WindowPolicy::Off {
            return Ok(Self::OFF);
        }
        if policy != WindowPolicy::Off {
            ensure!(
                (2..=MAX_SPEC_K).contains(&k),
                "{ENV_SPEC_WINDOW}: needs ONECAT_DSV41_SPEC_K in 2..={MAX_SPEC_K} (got {k})"
            );
            ensure!(
                (1..k).contains(&min_w),
                "{ENV_SPEC_WINDOW_MIN}={min_w}: must be 1..{k} (K = {k})"
            );
        }
        Ok(Self {
            conf: conf || policy != WindowPolicy::Off,
            policy,
            min_w,
        })
    }

    /// Verify widths below K the window can cut to (captured with the K tier).
    pub fn extra_widths(&self, k: usize) -> Vec<usize> {
        if self.on() {
            (self.min_w..k).rev().collect()
        } else {
            Vec::new()
        }
    }
}

fn parse_policy(v: Option<&str>) -> Result<WindowPolicy> {
    let v = match v.map(str::trim) {
        None | Some("" | "0" | "off") => return Ok(WindowPolicy::Off),
        Some(v) => v,
    };
    let (kind, t) = v
        .split_once(':')
        .ok_or_else(|| anyhow!("{ENV_SPEC_WINDOW}={v}: expected off, p:<t> or cum:<t>"))?;
    let t: f32 = t
        .trim()
        .parse()
        .map_err(|_| anyhow!("{ENV_SPEC_WINDOW}={v}: threshold is not a number"))?;
    ensure!(
        t.is_finite() && t > 0.0 && t < 1.0,
        "{ENV_SPEC_WINDOW}={v}: threshold must be in (0, 1)"
    );
    match kind.trim() {
        "p" | "prob" => Ok(WindowPolicy::Prob(t)),
        "cum" => Ok(WindowPolicy::Cum(t)),
        k => bail!("{ENV_SPEC_WINDOW}={v}: unknown policy {k} (p or cum)"),
    }
}

/// Number of drafts to verify (`min_w..=k`) from the top-1 probabilities of drafts `0..k`.
/// A NaN or missing probability counts as low.
pub fn cut_width(conf: &[f32], policy: WindowPolicy, min_w: usize, k: usize) -> usize {
    let min_w = min_w.clamp(1, k.max(1));
    let first_low = match policy {
        WindowPolicy::Off => return k,
        WindowPolicy::Prob(t) => (0..k).find(|&i| conf.get(i).is_none_or(|&p| p.is_nan() || p < t)),
        WindowPolicy::Cum(t) => {
            let mut prod = 1.0f32;
            (0..k).find(|&i| {
                let p = conf.get(i).copied().unwrap_or(f32::NAN);
                prod *= p;
                prod.is_nan() || prod < t
            })
        }
    };
    first_low.unwrap_or(k).clamp(min_w, k)
}

/// The round cut to `w` drafts per sequence (verify rows `L..=L+w`).
pub fn cut_round(round: &MtpRoundInput, w: usize) -> Result<MtpRoundInput> {
    let b = round.num_seqs.max(0) as usize;
    let k = round.mtp_steps.max(0) as usize;
    let (k1, w1) = (k + 1, w + 1);
    ensure!(
        (1..=k).contains(&w)
            && round.verify_slot_mapping.len() == b * k1
            && round.out_state_slots.len() == b * k1,
        "window cut: {b} seqs x K={k} to w={w} ({} slot maps, {} candidates)",
        round.verify_slot_mapping.len(),
        round.out_state_slots.len()
    );
    let keep =
        |v: &[i32]| -> Vec<i32> { v.chunks(k1).flat_map(|c| c[..w1].iter().copied()).collect() };
    let mut out = round.clone();
    out.mtp_steps = w as i32;
    out.verify_slot_mapping = keep(&round.verify_slot_mapping);
    out.out_state_slots = keep(&round.out_state_slots);
    Ok(out)
}

/// The first `w` drafts of each sequence's `k`.
pub fn cut_drafts(drafts: &[i32], b: usize, k: usize, w: usize) -> Vec<i32> {
    drafts
        .chunks(k.max(1))
        .take(b)
        .flat_map(|c| c[..w.min(c.len())].iter().copied())
        .collect()
}

/// Back to the engine's `[b, k]` drafts and `[b, k + 1]` verify tokens: drafts past the cut are
/// `DRAFT_PAD`, verify rows past the cut `VERIFY_PAD`.
pub fn widen_outputs(
    drafts: &[i32],
    verify: &[i32],
    b: usize,
    w: usize,
    k: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    ensure!(
        w <= k && drafts.len() == b * k && verify.len() == b * (w + 1),
        "window widen: {b} seqs, w={w}, K={k}, {} drafts, {} verify rows",
        drafts.len(),
        verify.len()
    );
    let mut d = Vec::with_capacity(b * k);
    let mut v = Vec::with_capacity(b * (k + 1));
    for s in 0..b {
        let ds = &drafts[s * k..(s + 1) * k];
        d.extend_from_slice(&ds[..w]);
        d.extend(std::iter::repeat_n(DRAFT_PAD, k - w));
        v.extend_from_slice(&verify[s * (w + 1)..(s + 1) * (w + 1)]);
        v.extend(std::iter::repeat_n(VERIFY_PAD, k - w));
    }
    Ok((d, v))
}

/// Window counters (rank 0 logs them next to the acceptance summary).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct WindowStats {
    /// Graph rounds that went through the window decision.
    pub rounds: u64,
    pub cut_rounds: u64,
    /// Drafts actually verified, and accepted among them.
    pub offered: u64,
    pub accepted: u64,
    /// `width_hist[w]`: rounds that verified `w` drafts.
    pub width_hist: [u64; MAX_ROUND_K + 1],
    /// Cuts not taken: more than one sequence, sampled round, or width not captured.
    pub skipped: u64,
}

/// The round in flight: probabilities and the verified width, for the sync's log line.
#[derive(Debug, Clone, PartialEq)]
struct PendingConf {
    round: u64,
    conf: Vec<f32>,
    w: usize,
    k: usize,
}

/// Per-rank window state (`Dsv41Spec::window`).
#[derive(Debug, Clone)]
pub struct SpecWindow {
    pub cfg: WindowConfig,
    pub stats: WindowStats,
    /// W30 `ONECAT_DSV41_SPEC_MULTI`: rounds of 2..=`multi` greedy chats verify one common width
    /// (`spec_multi::common_width`); 1 = off.
    pub multi: usize,
    rank: usize,
    pending: Option<PendingConf>,
}

impl SpecWindow {
    pub fn new(cfg: WindowConfig, rank: usize) -> Self {
        Self {
            cfg,
            stats: WindowStats::default(),
            multi: 1,
            rank,
            pending: None,
        }
    }

    /// From the environment for a spec config: CONF needs the dspark drafter, WINDOW also needs
    /// graph rounds (`graphs`).
    pub fn build(
        get: impl Fn(&str) -> Option<String>,
        spec: &SpecConfig,
        graphs: bool,
        rank: usize,
    ) -> Result<Self> {
        let dspark = spec.mode == SpecMode::Dspark;
        let cfg = WindowConfig::parse(get, spec.draft_k())?;
        ensure!(
            !cfg.conf || dspark,
            "{ENV_SPEC_CONF}/{ENV_SPEC_WINDOW}: need ONECAT_DSV41_SPEC=dspark (drafter probabilities)"
        );
        ensure!(
            !cfg.on() || graphs,
            "{ENV_SPEC_WINDOW}: needs CUDA graphs and ONECAT_DSV41_SPEC_GRAPHS=1 (verify graph per width)"
        );
        if rank == 0 && cfg.conf {
            info!(conf = cfg.conf, policy = ?cfg.policy, min_w = cfg.min_w, "DSV41 spec window config");
        }
        Ok(Self::new(cfg, rank))
    }

    /// Width to verify in a graph round of `b` sequences with `k` drafts. `greedy` = the engine
    /// needs no logits; `has_width(w)` = the verify graph for `w` drafts exists (the engine's extra
    /// capture fails start-up unless every rank holds it). Falls back to `k`.
    pub fn pick(
        &mut self,
        conf: &[f32],
        b: usize,
        k: usize,
        greedy: bool,
        has_width: impl Fn(usize) -> bool,
    ) -> usize {
        if !self.cfg.on() {
            return k;
        }
        self.stats.rounds += 1;
        let shared = greedy && (2..=self.multi).contains(&b);
        let want = if shared {
            super::spec_multi::common_width(conf, b, k, self.cfg.min_w, &has_width).unwrap_or(k)
        } else {
            cut_width(conf, self.cfg.policy, self.cfg.min_w, k)
        };
        let w = if want < k && (!greedy || (b != 1 && !shared) || !has_width(want)) {
            self.stats.skipped += 1;
            k
        } else {
            want
        };
        self.stats.cut_rounds += u64::from(w < k);
        self.stats.width_hist[w.min(MAX_ROUND_K)] += 1;
        w
    }

    /// A lookup round (spec_lookup.rs) verifies `to` drafts where the cut had picked `from`.
    pub fn widened(&mut self, from: usize, to: usize) {
        if self.cfg.on() && from != to {
            let h = &mut self.stats.width_hist;
            h[from] = h[from].saturating_sub(1);
            h[to.min(MAX_ROUND_K)] += 1;
        }
    }

    /// Keeps graph round `round`'s probabilities (sequence 0) until its sync.
    pub fn note_round(&mut self, round: u64, conf: &[f32], w: usize, k: usize) {
        if self.cfg.conf {
            self.pending = Some(PendingConf {
                round,
                conf: conf.iter().take(k).copied().collect(),
                w,
                k,
            });
        }
    }

    /// At the sync of round `round` (`Dsv41Spec::stats.rounds`): counts the verified width's
    /// outcome for sequence 0 and logs the round on rank 0. A pending entry of another round (an
    /// eager round ran in between) is dropped. Every `every` rounds rank 0 logs the summary.
    pub fn observe(&mut self, sync: &MtpSyncInput, round: u64, every: u64) {
        let k = sync.mtp_steps.max(0) as usize;
        let alive = sync.mtp_seq_slots.first().is_some_and(|&s| s >= 0);
        let acc = alive.then(|| SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, 0, k));
        if let Some(p) = self.pending.take().filter(|p| p.round == round)
            && let Some(j) = acc
        {
            if self.cfg.on() {
                self.stats.offered += p.w as u64;
                self.stats.accepted += j.min(p.w) as u64;
            }
            if self.rank == 0 {
                info!(round = p.round, k = p.k, w = p.w, acc = j, conf = ?p.conf, "DSV41 spec conf");
            }
        }
        if self.rank == 0 && self.cfg.on() && every > 0 && round > 0 && round.is_multiple_of(every)
        {
            info!(window = %self.summary(), "DSV41 spec window");
        }
    }

    pub fn summary(&self) -> String {
        let s = &self.stats;
        format!(
            "policy={:?} min_w={} rounds={} cut_rounds={} skipped={} offered={} accepted={} \
             acceptance_offered={:.4} width_hist={:?}",
            self.cfg.policy,
            self.cfg.min_w,
            s.rounds,
            s.cut_rounds,
            s.skipped,
            s.offered,
            s.accepted,
            if s.offered == 0 {
                0.0
            } else {
                s.accepted as f64 / s.offered as f64
            },
            trim_hist(&s.width_hist)
        )
    }
}

impl Drop for SpecWindow {
    fn drop(&mut self) {
        if self.rank == 0 && self.cfg.on() && self.stats.rounds > 0 {
            info!(window = %self.summary(), "DSV41 spec window (final)");
        }
    }
}

#[cfg(test)]
#[path = "spec_window_tests.rs"]
mod tests;
