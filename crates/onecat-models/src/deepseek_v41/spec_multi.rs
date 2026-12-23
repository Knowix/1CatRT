// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-multi-draft — drafting while 2 or 3 chats write at once (W30, off by default).
//
// `ONECAT_DSV41_SPEC_MULTI` (needs `ONECAT_DSV41_SPEC=dspark`, `ONECAT_DSV41_SPEC_SOLO`, spec graphs and a window
// `ONECAT_DSV41_SPEC_WINDOW`, whose drafter probabilities it reads):
//   unset / `0` / `off` / `1`  today's behaviour (W27 solo drafting: rounds only while one chat writes).
//   `2` / `3`                  up to that many writing chats share one draft round. Every chat in the round verifies
//                              the same number of drafts `w` (one common width), chosen from all chats' drafter
//                              probabilities so that the round gives the most expected tokens per ms, with at most
//                              `MULTI_MAX_ROWS` (8) verify rows in all (the largest size whose sums stay on the audited
//                              P2P launches). A wider round is never chosen; `w >= 1`.
//   anything else              the load stops.
//
// What else changes with MULTI on (nothing of it runs with the switch unset):
//   - the engine drafts up to MULTI rows per round and captures spec graphs for buckets 1..=MULTI eagerly
//     (`onecat-engine/src/engine/spec_multi_buckets.rs`), verify widths of buckets >= 2 only up to 8 rows;
//   - under `SPEC_SOLO=lean`, plain steps (and decode graphs) of up to MULTI rows, rounded up to a power of two, keep
//     the drafter context (`spec_solo::step_commits_ctx_multi`);
//   - after a narrower verify of 2+ chats the accepted rows' drafter context is committed with the verify's own row
//     stride (`w + 1` per chat), not `K + 1` (`SpecCommit::row_stride`);
//   - the scheduler runs a shared round only for 2..=MULTI writers that are all greedy (no logits, no logprobs), have no
//     token mask, fit the verify graphs' length, and whose recent accepted drafts per round pay for it
//     (`onecat-engine/src/scheduler/spec_multi.rs`); otherwise one plain step for all writers, as W27 does.
// Tokens: a shared round verifies greedily as a solo round does. Its verify forward has `b * (w + 1)` rows, a plain step
// `b` rows: the last bits of a row can differ at a near-tie (rule (c') of CP-20), as drafting does today.

use anyhow::{Result, bail, ensure};

use super::spec::{SpecConfig, SpecMode};
use super::spec_solo::SoloMode;
use super::spec_window::WindowConfig;

pub const ENV_SPEC_MULTI: &str = "ONECAT_DSV41_SPEC_MULTI";

/// Most verify rows of a shared round: 8 rows keep every sum on audited P2P launches (CONC-CAPS, ROWS5).
pub const MULTI_MAX_ROWS: usize = crate::SpecSolo::MULTI_MAX_ROWS;
/// Most chats in a shared round.
pub const MULTI_MAX_WRITERS: usize = 3;

/// The switch: `writers` = 1 is off (solo drafting as W27 built it).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecMulti {
    /// Most chats in one round; 1 = off.
    pub writers: usize,
    /// W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS` (spec_widths.rs): per-chat widths instead of one common width.
    pub widths: bool,
    /// TEST ONLY `ONECAT_DSV41_SPEC_MULTI_WIDTHS_PIN=today:N` (spec_widths.rs): the first `pin` shared rounds run at
    /// today's common width under today's gate; 0 = off (always without `widths`).
    pub pin: u32,
}

impl SpecMulti {
    pub const OFF: Self = Self {
        writers: 1,
        widths: false,
        pin: 0,
    };

    pub fn on(&self) -> bool {
        self.writers >= 2
    }
}

/// `1` = off. Anything but off / 1 / 2 / 3 is refused.
pub fn parse_spec_multi(v: Option<&str>) -> Result<usize> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off" | "1") => Ok(1),
        Some("2") => Ok(2),
        Some("3") => Ok(3),
        Some(x) => bail!("{ENV_SPEC_MULTI}={x}: expected off, 2 or 3"),
    }
}

/// A set switch with drafting off stops the load (as W27's CP-50 ON-5); also refuses bad values.
pub fn multi_set_without_spec(
    cfg: &SpecConfig,
    get: impl Fn(&str) -> Option<String>,
) -> Result<()> {
    let writers = parse_spec_multi(get(ENV_SPEC_MULTI).as_deref())?;
    ensure!(
        writers == 1 || cfg.mode != SpecMode::Off,
        "{ENV_SPEC_MULTI} needs ONECAT_DSV41_SPEC=dspark"
    );
    widths_need_multi(writers, &get)?;
    Ok(())
}

/// The switch for this load. Refused unless the drafter, solo drafting, spec graphs and the window are on; refused
/// with prompt lookup (its widening is for one chat), with the drafter loan (W29: its memory may be in the KV pool
/// while several chats run) and with fewer chat slots than writers.
pub fn spec_multi_for(
    cfg: &SpecConfig,
    solo: Option<SoloMode>,
    window: &WindowConfig,
    graphs: bool,
    max_batch: usize,
    get: impl Fn(&str) -> Option<String>,
) -> Result<SpecMulti> {
    let writers = parse_spec_multi(get(ENV_SPEC_MULTI).as_deref())?;
    let (widths, pin) = widths_need_multi(writers, &get)?;
    if writers == 1 {
        return Ok(SpecMulti::OFF);
    }
    ensure!(
        cfg.mode == SpecMode::Dspark,
        "{ENV_SPEC_MULTI} works with the DSpark drafter only (ONECAT_DSV41_SPEC=dspark)"
    );
    ensure!(
        solo.is_some(),
        "{ENV_SPEC_MULTI} needs {} (ring or lean)",
        super::spec_solo::ENV_SPEC_SOLO
    );
    ensure!(
        graphs,
        "{ENV_SPEC_MULTI} needs CUDA graphs and ONECAT_DSV41_SPEC_GRAPHS=1"
    );
    ensure!(
        window.on(),
        "{ENV_SPEC_MULTI} needs {} (the common width reads the drafter's probabilities)",
        super::spec_window::ENV_SPEC_WINDOW
    );
    ensure!(
        cfg.lookup.is_none(),
        "{ENV_SPEC_MULTI} is refused with ONECAT_DSV41_SPEC_LOOKUP (its widening is for one chat)"
    );
    ensure!(
        writers <= max_batch,
        "{ENV_SPEC_MULTI}={writers}: more writers than chat slots (MAX_CONC {max_batch})"
    );
    // CP-81 F-1: the smallest width the window may pick must fit the 8 verify rows for every shared round size;
    // without this a round of `writers` chats finds no width and runs the full K graph (10 or 15 rows).
    ensure!(
        writers * (window.min_w + 1) <= MULTI_MAX_ROWS,
        "{ENV_SPEC_MULTI}={writers} with {}={}: a round of {writers} chats would verify {} rows, the limit is \
         {MULTI_MAX_ROWS} (leave the minimum unset, or at most {})",
        super::spec_window::ENV_SPEC_WINDOW_MIN,
        window.min_w,
        writers * (window.min_w + 1),
        MULTI_MAX_ROWS / writers - 1
    );
    let lend = super::spec_lend::parse_spec_lend(get(super::spec_lend::ENV_SPEC_LEND).as_deref())?;
    ensure!(
        lend.is_none(),
        "{ENV_SPEC_MULTI} is refused with {} (the loan lends back only while one chat runs)",
        super::spec_lend::ENV_SPEC_LEND
    );
    Ok(SpecMulti {
        writers,
        widths,
        pin,
    })
}

/// W30 B1: `ONECAT_DSV41_SPEC_MULTI_WIDTHS` parsed; set (1) without shared rounds (`writers` 1) stops the load. The
/// test-only pin (`ONECAT_DSV41_SPEC_MULTI_WIDTHS_PIN`) parsed too; set without the widths switch it stops the load.
fn widths_need_multi(writers: usize, get: impl Fn(&str) -> Option<String>) -> Result<(bool, u32)> {
    use super::spec_widths::{
        ENV_SPEC_MULTI_WIDTHS, ENV_SPEC_MULTI_WIDTHS_PIN, parse_spec_widths, parse_widths_pin,
    };
    let widths = parse_spec_widths(get(ENV_SPEC_MULTI_WIDTHS).as_deref())?;
    ensure!(
        !widths || writers >= 2,
        "{ENV_SPEC_MULTI_WIDTHS}=1 needs {ENV_SPEC_MULTI} 2 or 3"
    );
    let pin = parse_widths_pin(get(ENV_SPEC_MULTI_WIDTHS_PIN).as_deref())?;
    ensure!(
        pin == 0 || widths,
        "{ENV_SPEC_MULTI_WIDTHS_PIN} (test only) needs {ENV_SPEC_MULTI_WIDTHS}=1"
    );
    Ok((widths, pin))
}

/// Drafter confidence bins (top-1 probability) and the share of drafts that were right in each, MEASURED on the
/// verified drafts of W20 full8 M11-g (813 rounds) and W27's L27A (734 rounds); W30 `multi-draft/tools/md_replay.py`.
const CONF_EDGES: [f32; 10] = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97, 0.995, 0.9995];
/// Draft 1 (the top bin measured 1.0; capped at 0.999 as the later drafts).
const RIGHT_FIRST: [f32; 11] = [
    0.125, 0.25, 0.264, 0.45, 0.583, 0.701, 0.627, 0.774, 0.936, 0.976, 0.999,
];
/// Drafts 2-4, given the drafts before them were right.
const RIGHT_NEXT: [f32; 11] = [
    0.125, 0.25, 0.264, 0.45, 0.583, 0.701, 0.612, 0.755, 0.901, 0.972, 0.999,
];

/// Share of drafts right at drafter probability `p` (a NaN counts as the lowest bin).
pub fn right_share(p: f32, first: bool) -> f32 {
    let bin = if p.is_nan() {
        0
    } else {
        CONF_EDGES.iter().take_while(|&&e| p >= e).count()
    };
    if first {
        RIGHT_FIRST[bin]
    } else {
        RIGHT_NEXT[bin]
    }
}

/// Wall ms of a step with `rows` verify rows (1..=8): MEASURED medians at 1, 2, 4, 5 rows (pin15 T0/T, W27 P1/P3/S1/S3:
/// 19.3, 23.7, 32.6, 37.5); 3 rows midway [INFERRED]; 6-8 rows at 4.5 ms per row [INFERRED, never measured].
const ROW_MS: [f32; 9] = [0.0, 19.3, 23.7, 28.15, 32.6, 37.5, 42.0, 46.5, 51.0];
/// Draft pass, sync and the missing lookahead of a round: 2.75 ms for one chat [MEASURED-derived, L27A], +2.0 ms per
/// further chat [INFERRED, never measured]. The same for every width of one round, so it only weighs the choice.
fn round_overhead_ms(b: usize) -> f32 {
    2.75 + 2.0 * (b.saturating_sub(1) as f32)
}

/// The common width for a round of `b` chats with `k` drafts each: the `w` in `1..=k` with the most expected tokens
/// per ms, among widths with at most `MULTI_MAX_ROWS` rows whose verify graph exists (`has_width`). `conf` holds the
/// `b * k` drafter probabilities, chat by chat. `None` when no width qualifies (the caller falls back to K).
pub fn common_width(
    conf: &[f32],
    b: usize,
    k: usize,
    min_w: usize,
    has_width: impl Fn(usize) -> bool,
) -> Option<usize> {
    if b == 0 || k == 0 {
        return None;
    }
    let mut best: Option<(f32, usize)> = None;
    for w in min_w.max(1)..=k {
        if b * (w + 1) > MULTI_MAX_ROWS || !has_width(w) {
            continue;
        }
        let mut tokens = b as f32;
        for s in 0..b {
            let mut p = 1.0f32;
            for j in 0..w {
                let c = conf.get(s * k + j).copied().unwrap_or(f32::NAN);
                p *= right_share(c, j == 0);
                tokens += p;
            }
        }
        let rate = tokens / (ROW_MS[b * (w + 1)] + round_overhead_ms(b));
        if best.is_none_or(|(r, _)| rate > r) {
            best = Some((rate, w));
        }
    }
    best.map(|(_, w)| w)
}

/// The accepted rows' drafter-context rows of a sync: `(slot, position)` per row, `row_stride` rows per chat (the
/// verify's own rows per chat), rows past the accepted index skipped (slot -1).
pub fn commit_rows(
    phys: &[i32],
    accept_idx: &[i32],
    base_pos: &[i32],
    row_stride: usize,
) -> (Vec<i32>, Vec<i32>) {
    let n = phys.len() * row_stride;
    let (mut slots, mut pos) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (i, &ph) in phys.iter().enumerate() {
        let acc = accept_idx.get(i).copied().unwrap_or(0);
        for j in 0..row_stride as i32 {
            slots.push(if ph >= 0 && j <= acc { ph } else { -1 });
            pos.push(base_pos.get(i).copied().unwrap_or(0) + j);
        }
    }
    (slots, pos)
}

#[cfg(test)]
#[path = "spec_multi_tests.rs"]
mod tests;
