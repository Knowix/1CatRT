// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w21-relax — relaxed (LOSSY, opt-in) acceptance of DSpark drafts.
//
// Off by default: with `ONECAT_DSV41_SPEC_RELAX` unset (or `off`) nothing in this file runs and
// the engine's exact greedy acceptance (`while drafts[m] == verify[m]`) is untouched.
//
// `ONECAT_DSV41_SPEC_RELAX=<rule>:<param>`:
// - `exact:0`     no draft is ever kept by relaxation; the per-row statistics and the per-round
//                 log still run (quality control and overhead check: same tokens as unset).
// - `mars:<t>`    Maya's rule (maya-volta-deepseek `relax_keep`, "MARS-style"): a draft the exact
//                 rule rejected is kept when it is the target's second choice and p2 / p1 >= t
//                 (softmax at T = 1 over the full vocabulary).
// - `ratio:<a>`   kept when p(draft) / p1 >= a, at any rank.
// - `typ:<e>`     typical acceptance (Medusa, Cai et al. 2024): kept when
//                 p(draft) >= min(e, sqrt(e) * exp(-H)), H the row's entropy.
// The walk is Maya's: from the first row, a row is kept when its draft equals the target's
// argmax (the exact verdict) or passes the rule; the first row that fails both ends the walk, and
// that row's argmax is the round's last token (as in the exact rule). Kept drafts are written
// into the verify tokens (`verify[t] = drafts[t]`), so the engine's unchanged accept loop takes
// them. This is consistent state: the verify forward was fed exactly these drafts, so the KV, the
// c2 / Engram histories and the DSpark ctx ring of rows `t + 1..` already hold them.
//
// Every TP rank computes per-row statistics of its FP16 logits shard (one kernel,
// `onecat_spec_relax_stats_fp16`), all-gathers them (8 FP32 per row), and merges them on the host
// in rank order; the rule is a pure function of those bytes, so every rank decides the same.
// Deterministic: no RNG, fixed reduction orders, `>=` comparisons in f64.
//
// Rank 0 logs one `DSV41 spec relax round` line per sequence and round (emitted ids, which of
// them are not the target's argmax, their target logprobs and the argmax logprobs) and the running
// summary with the acceptance log period. Greedy rounds only: a round that materialises logits
// for sampling keeps the exact rule (counted as skipped).

use anyhow::{Result, anyhow, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use tracing::info;

use crate::MtpRoundInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::spec::{MAX_SPEC_K, SpecConfig, SpecMode};

pub const ENV_SPEC_RELAX: &str = "ONECAT_DSV41_SPEC_RELAX";
/// FP32 values per verify row in the kernel output.
pub const RELAX_STATS: usize = 8;

/// The acceptance rule (see the file header).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelaxRule {
    Off,
    Exact,
    Mars(f64),
    Ratio(f64),
    Typical(f64),
}

impl RelaxRule {
    pub fn parse(v: Option<&str>) -> Result<Self> {
        let v = match v.map(str::trim) {
            None | Some("" | "0" | "off") => return Ok(Self::Off),
            Some(v) => v,
        };
        let (kind, p) = v.split_once(':').ok_or_else(|| {
            anyhow!("{ENV_SPEC_RELAX}={v}: expected off, exact:0, mars:<t>, ratio:<a> or typ:<e>")
        })?;
        let p: f64 = p
            .trim()
            .parse()
            .map_err(|_| anyhow!("{ENV_SPEC_RELAX}={v}: parameter is not a number"))?;
        ensure!(
            p.is_finite(),
            "{ENV_SPEC_RELAX}={v}: parameter must be finite"
        );
        let unit = |p: f64| -> Result<f64> {
            ensure!(
                p > 0.0 && p <= 1.0,
                "{ENV_SPEC_RELAX}={v}: parameter must be in (0, 1]"
            );
            Ok(p)
        };
        match kind.trim() {
            "exact" => Ok(Self::Exact),
            "mars" => Ok(Self::Mars(unit(p)?)),
            "ratio" => Ok(Self::Ratio(unit(p)?)),
            "typ" | "typical" => Ok(Self::Typical(unit(p)?)),
            k => bail!("{ENV_SPEC_RELAX}={v}: unknown rule {k} (exact, mars, ratio, typ)"),
        }
    }

    pub fn on(&self) -> bool {
        *self != Self::Off
    }

    /// Whether `draft` (not the argmax `top1` of this row) is kept.
    pub fn keeps(&self, row: &RowStats, top1: i32, draft: i32) -> bool {
        if draft < 0 || draft == top1 || !row.draft_logit.is_finite() || !row.top1.0.is_finite() {
            return false;
        }
        let gap = f64::from(row.draft_logit) - f64::from(row.top1.0); // ln(p(d) / p1) <= 0
        match *self {
            Self::Off | Self::Exact => false,
            Self::Mars(t) => row.second_for(top1).1 == draft && gap.exp() >= t,
            Self::Ratio(a) => gap.exp() >= a,
            Self::Typical(e) => {
                let p = (f64::from(row.draft_logit) - row.lse).exp();
                p >= e.min(e.sqrt() * (-row.entropy).exp())
            }
        }
    }
}

/// One verify row, merged over the TP ranks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowStats {
    /// (logit, id) of the best and second-best token (lower id wins a tie; id -1 = none).
    pub top1: (f32, i32),
    pub top2: (f32, i32),
    /// log-sum-exp of the row's logits and the entropy of its softmax (nats).
    pub lse: f64,
    pub entropy: f64,
    /// Logit of the row's draft token (-inf: no draft or no rank owns it).
    pub draft_logit: f32,
}

impl RowStats {
    /// Target log-probability of a token with this logit.
    pub fn lp(&self, logit: f32) -> f64 {
        f64::from(logit) - self.lse
    }

    /// The best token other than `argmax` (the engine's argmax id of this row).
    pub fn second_for(&self, argmax: i32) -> (f32, i32) {
        if self.top1.1 == argmax {
            self.top2
        } else {
            self.top1
        }
    }
}

fn better(v: f32, id: i32, bv: f32, bid: i32) -> bool {
    if v.is_nan() || id < 0 {
        return false;
    }
    bid < 0 || v > bv || (v == bv && id < bid)
}

/// Merges `[tp][rows][RELAX_STATS]` kernel outputs (rank order) into per-row statistics.
pub fn merge_rows(gathered: &[f32], tp: usize, rows: usize) -> Result<Vec<RowStats>> {
    ensure!(
        tp >= 1 && gathered.len() >= tp * rows * RELAX_STATS,
        "relax merge: {} values for {tp} ranks x {rows} rows",
        gathered.len()
    );
    let mut out = Vec::with_capacity(rows);
    for r in 0..rows {
        let at = |rank: usize| &gathered[(rank * rows + r) * RELAX_STATS..][..RELAX_STATS];
        let (mut b1, mut b2) = ((f32::NEG_INFINITY, -1i32), (f32::NEG_INFINITY, -1i32));
        let mut mx = f64::NEG_INFINITY;
        let mut dl = f32::NEG_INFINITY;
        for rank in 0..tp {
            let s = at(rank);
            for (v, id) in [(s[0], s[1].to_bits() as i32), (s[2], s[3].to_bits() as i32)] {
                if better(v, id, b1.0, b1.1) {
                    b2 = b1;
                    b1 = (v, id);
                } else if better(v, id, b2.0, b2.1) {
                    b2 = (v, id);
                }
            }
            if s[1].to_bits() as i32 >= 0 && s[0].is_finite() {
                mx = mx.max(f64::from(s[0]));
            }
            if s[6].is_finite() && (dl == f32::NEG_INFINITY || s[6] > dl) {
                dl = s[6];
            }
        }
        // Z = sum_r a_r e^(m_r - M); E[l - M] = sum_r e^(m_r - M) (b_r + (m_r - M) a_r) / Z.
        let (mut z, mut el) = (0f64, 0f64);
        if mx.is_finite() {
            for rank in 0..tp {
                let s = at(rank);
                if s[1].to_bits() as i32 >= 0 && s[0].is_finite() {
                    let d = f64::from(s[0]) - mx;
                    let w = d.exp();
                    z += w * f64::from(s[4]);
                    el += w * (f64::from(s[5]) + d * f64::from(s[4]));
                }
            }
        }
        let (lse, entropy) = if z > 0.0 {
            (mx + z.ln(), z.ln() - el / z)
        } else {
            (f64::INFINITY, 0.0)
        };
        out.push(RowStats {
            top1: b1,
            top2: b2,
            lse,
            entropy,
            draft_logit: dl,
        });
    }
    Ok(out)
}

/// One sequence's outcome in a round.
#[derive(Debug, Clone, PartialEq)]
pub struct SeqRelax {
    /// Verified drafts (the window's width), drafts accepted by the exact rule, accepted in all.
    pub w: usize,
    pub exact_m: usize,
    pub m: usize,
    /// Emitted tokens (`m + 1`), whether each is not the row's argmax, their target logprobs and
    /// the argmax logprobs of the same rows.
    pub toks: Vec<i32>,
    pub alt: Vec<bool>,
    pub lp: Vec<f64>,
    pub top1_lp: Vec<f64>,
}

impl SeqRelax {
    pub fn kept(&self) -> usize {
        self.alt.iter().filter(|&&a| a).count()
    }
}

/// Applies `rule` to a round of `b` sequences with `w` drafts each (`drafts` `[b, w]`, `verify`
/// `[b, w + 1]` argmax ids, `stats` per verify row). Rewrites kept rows of `verify` to the draft.
pub fn apply(
    rule: RelaxRule,
    drafts: &[i32],
    verify: &mut [i32],
    stats: &[RowStats],
    b: usize,
    w: usize,
) -> Result<Vec<SeqRelax>> {
    let w1 = w + 1;
    ensure!(
        drafts.len() == b * w && verify.len() == b * w1 && stats.len() == b * w1,
        "relax apply: {b} seqs, w={w}, {} drafts, {} verify, {} stats",
        drafts.len(),
        verify.len(),
        stats.len()
    );
    let mut out = Vec::with_capacity(b);
    for s in 0..b {
        let d = &drafts[s * w..(s + 1) * w];
        let v = &mut verify[s * w1..(s + 1) * w1];
        let st = &stats[s * w1..(s + 1) * w1];
        let mut exact_m = 0;
        while exact_m < w && d[exact_m] == v[exact_m] {
            exact_m += 1;
        }
        let mut m = exact_m;
        let mut alt = vec![false; w1];
        while m < w {
            if d[m] == v[m] {
                m += 1;
            } else if rule.keeps(&st[m], v[m], d[m]) {
                v[m] = d[m];
                alt[m] = true;
                m += 1;
            } else {
                break;
            }
        }
        let toks = v[..=m].to_vec();
        let lp = (0..=m)
            .map(|t| {
                if alt[t] {
                    st[t].lp(st[t].draft_logit)
                } else {
                    st[t].lp(st[t].top1.0)
                }
            })
            .collect();
        let top1_lp = (0..=m).map(|t| st[t].lp(st[t].top1.0)).collect();
        alt.truncate(m + 1);
        out.push(SeqRelax {
            w,
            exact_m,
            m,
            toks,
            alt,
            lp,
            top1_lp,
        });
    }
    Ok(out)
}

/// Running totals (rank 0 logs them).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RelaxStats {
    pub rounds: u64,
    pub seq_rounds: u64,
    /// Rounds that kept the exact rule (sampled rounds).
    pub skipped: u64,
    pub offered: u64,
    pub exact_accepted: u64,
    pub accepted: u64,
    pub kept: u64,
    pub emitted: u64,
    /// Emitted tokens whose target logprob is not finite (counted out of the sums).
    pub nonfinite: u64,
    pub nll_sum: f64,
    pub nll_top1_sum: f64,
    /// Sum over relaxed tokens of lp(argmax) - lp(token) (nats).
    pub gap_sum: f64,
}

impl RelaxStats {
    pub fn observe(&mut self, s: &SeqRelax) {
        self.seq_rounds += 1;
        self.offered += s.w as u64;
        self.exact_accepted += s.exact_m as u64;
        self.accepted += s.m as u64;
        self.kept += s.kept() as u64;
        for t in 0..s.toks.len() {
            self.emitted += 1;
            if !(s.lp[t].is_finite() && s.top1_lp[t].is_finite()) {
                self.nonfinite += 1;
                continue;
            }
            self.nll_sum -= s.lp[t];
            self.nll_top1_sum -= s.top1_lp[t];
            if s.alt[t] {
                self.gap_sum += s.top1_lp[t] - s.lp[t];
            }
        }
    }

    pub fn summary(&self, rule: RelaxRule) -> String {
        let n = (self.emitted - self.nonfinite).max(1) as f64;
        format!(
            "rule={rule:?} rounds={} seq_rounds={} skipped={} offered={} exact_accepted={} \
             accepted={} kept={} emitted={} nonfinite={} alt_frac={:.5} mean_nll={:.5} \
             mean_nll_top1={:.5} gap_mean_relaxed={:.5}",
            self.rounds,
            self.seq_rounds,
            self.skipped,
            self.offered,
            self.exact_accepted,
            self.accepted,
            self.kept,
            self.emitted,
            self.nonfinite,
            self.kept as f64 / (self.emitted.max(1)) as f64,
            self.nll_sum / n,
            self.nll_top1_sum / n,
            if self.kept == 0 {
                0.0
            } else {
                self.gap_sum / self.kept as f64
            },
        )
    }
}

/// Device buffers (allocated on first use; a few KiB).
pub struct RelaxBufs {
    pub rows_cap: usize,
    pub ids: DeviceBuffer,
    pub out: DeviceBuffer,
    pub gathered: DeviceBuffer,
}

/// Per-rank relaxed-acceptance state (`Dsv41Spec::relax`).
pub struct SpecRelax {
    pub rule: RelaxRule,
    pub stats: RelaxStats,
    pub rank: usize,
    pub bufs: Option<RelaxBufs>,
}

impl SpecRelax {
    pub fn new(rule: RelaxRule, rank: usize) -> Self {
        Self {
            rule,
            stats: RelaxStats::default(),
            rank,
            bufs: None,
        }
    }

    /// From the environment for a spec config: needs the dspark drafter.
    pub fn build(
        get: impl Fn(&str) -> Option<String>,
        spec: &SpecConfig,
        rank: usize,
    ) -> Result<Self> {
        let rule = RelaxRule::parse(get(ENV_SPEC_RELAX).as_deref())?;
        ensure!(
            !rule.on() || spec.mode == SpecMode::Dspark,
            "{ENV_SPEC_RELAX}: needs ONECAT_DSV41_SPEC=dspark"
        );
        if rank == 0 && rule.on() {
            info!(rule = ?rule, "DSV41 spec relax config (LOSSY acceptance unless exact:0)");
        }
        Ok(Self::new(rule, rank))
    }

    /// Records a round's outcomes; rank 0 logs each sequence and, every `every` rounds, the summary.
    pub fn record(&mut self, round: u64, outs: &[SeqRelax], every: u64) {
        self.stats.rounds += 1;
        for (s, o) in outs.iter().enumerate() {
            self.stats.observe(o);
            if self.rank == 0 {
                let f = |v: &[f64]| {
                    v.iter()
                        .map(|x| format!("{x:.4}"))
                        .collect::<Vec<_>>()
                        .join(",")
                };
                let alt: String = o.alt.iter().map(|&a| if a { '1' } else { '0' }).collect();
                info!(
                    round,
                    seq = s,
                    w = o.w,
                    exact_m = o.exact_m,
                    m = o.m,
                    kept = o.kept(),
                    toks = ?o.toks,
                    alt = %alt,
                    lp = %f(&o.lp),
                    top1_lp = %f(&o.top1_lp),
                    "DSV41 spec relax round"
                );
            }
        }
        if self.rank == 0 && every > 0 && self.stats.rounds.is_multiple_of(every) {
            info!(relax = %self.stats.summary(self.rule), "DSV41 spec relax");
        }
    }
}

impl Drop for SpecRelax {
    fn drop(&mut self) {
        if self.rank == 0 && self.rule.on() && self.stats.rounds > 0 {
            info!(relax = %self.stats.summary(self.rule), "DSV41 spec relax (final)");
        }
    }
}

/// Draft id of every verify row (`[b, w + 1]`; the last row of a sequence has none).
pub fn row_draft_ids(drafts: &[i32], b: usize, w: usize) -> Vec<i32> {
    let mut ids = Vec::with_capacity(b * (w + 1));
    for s in 0..b {
        ids.extend_from_slice(&drafts[s * w..(s + 1) * w]);
        ids.push(-1);
    }
    ids
}

impl DeepseekV41Rank {
    /// `spec_finish_verify`: D2H of the `n` greedy verify tokens, then the relaxed rule
    /// (`spec_relax_verify`; returns at once when the flag is off). It must run before the
    /// sampling logits, which would overwrite the lm_head logits it reads; a sampled round keeps
    /// the exact rule. `drafts` is `[b, round.mtp_steps]`.
    pub(super) fn spec_verify_tokens(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        drafts: &[i32],
        n: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let mut verify = vec![0i32; n];
        self.lm_head
            .d_verify_tokens
            .copy_to_host_slice(&mut verify, stream)?;
        self.spec_relax_verify(sess, comm, round, drafts, &mut verify, stream)?;
        Ok(verify)
    }

    /// `ONECAT_DSV41_SPEC_RELAX`: after a greedy verify (outside any graph, after the argmax
    /// D2H), the relaxed rule on `round`'s rows (`drafts` `[b, w]`, `verify` `[b, w + 1]`, `w` =
    /// `round.mtp_steps`). No-op when the flag is off. Every rank runs it (one all_gather).
    pub(super) fn spec_relax_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        drafts: &[i32],
        verify: &mut [i32],
        stream: OnecatStream,
    ) -> Result<()> {
        let (rule, every, round_no) = match self.spec.as_ref() {
            Some(s) if s.relax.rule.on() => (s.relax.rule, s.cfg.log_every, s.stats.rounds + 1),
            _ => return Ok(()),
        };
        if round.materialize_logits {
            self.spec_mut()?.relax.stats.skipped += 1;
            return Ok(());
        }
        let b = round.num_seqs.max(0) as usize;
        let w = round.mtp_steps.max(0) as usize;
        let rows = b * (w + 1);
        let tp = self.tp_size.max(1);
        ensure!(
            self.lm_head.vocab_owned() && !self.lm_head.has_qpn4_certify(),
            "{ENV_SPEC_RELAX}: needs the exact FP16 vocab-sharded lm_head logits (no QPN4 verify)"
        );
        let cap = self.step_io.max_batch.max(b) * (MAX_SPEC_K + 1);
        ensure!(rows <= cap, "{ENV_SPEC_RELAX}: {rows} verify rows > {cap}");
        let have = self
            .spec
            .as_ref()
            .and_then(|s| s.relax.bufs.as_ref())
            .map(|bf| bf.rows_cap);
        if have.is_none_or(|c| c < cap) {
            let bufs = RelaxBufs {
                rows_cap: cap,
                ids: sess.alloc_zeroed(cap * 4, stream)?,
                out: sess.alloc_zeroed(cap * RELAX_STATS * 4, stream)?,
                gathered: sess.alloc_zeroed(tp * cap * RELAX_STATS * 4, stream)?,
            };
            self.spec_mut()?.relax.bufs = Some(bufs);
        }
        let ids = row_draft_ids(drafts, b, w);
        let mut host = vec![0f32; tp * rows * RELAX_STATS];
        {
            let bufs = self
                .spec
                .as_ref()
                .and_then(|s| s.relax.bufs.as_ref())
                .ok_or_else(|| anyhow!("{ENV_SPEC_RELAX}: buffers missing"))?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&bufs.ids), &ids, stream)?;
            ops_spec::spec_relax_stats_fp16(
                DevicePtr::from_buf(&self.lm_head.d_logits),
                DevicePtr::from_buf(&bufs.ids),
                DeviceMutPtr::from_buf(&bufs.out),
                rows as i32,
                self.lm_head.vocab_local,
                self.lm_head.vocab_offset,
                stream,
            )?;
            let src = if tp > 1 {
                ops_comm::all_gather(
                    require_comm(comm, "relax stats gather")?,
                    DevicePtr::from_buf(&bufs.out),
                    DeviceMutPtr::from_buf(&bufs.gathered),
                    rows * RELAX_STATS,
                    OnecatDtype::ONECAT_DTYPE_FP32,
                    stream,
                )?;
                &bufs.gathered
            } else {
                &bufs.out
            };
            ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_buf(src), stream)?;
            ops_mem::stream_sync(stream)?;
        }
        let stats = merge_rows(&host, tp, rows)?;
        let outs = apply(rule, drafts, verify, &stats, b, w)?;
        self.spec_mut()?.relax.record(round_no, &outs, every);
        Ok(())
    }
}

#[cfg(test)]
#[path = "spec_relax_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "spec_relax_gpu_check.rs"]
mod gpu_check;
