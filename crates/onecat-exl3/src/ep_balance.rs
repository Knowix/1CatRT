// SPDX-License-Identifier: Apache-2.0
// 1CatRT — EP placement for the shortest barrier wait (issue #90). Every rank waits in the MoE
// all-reduce for the rank with the most routed-expert work, so experts that are picked together
// are put on different ranks. Any rank count and interconnect: a placement changes which rank
// owns an expert, not what is sent.
//
// `ep_opt::optimize_layer` balances slots of single tokens. This objective adds three things:
//   rows  a verify step with drafting on runs 2-5 consecutive tokens and decodes an expert they
//         share once: pairs are counted over windows of 1..4 tokens, each expert once per window
//   K     a GEMV of a higher-K expert takes longer: pairs are weighted by the experts' mean bits
//   gate  short logs leave most pairs unseen: observed pair counts are blended with the co-routing
//         that the similarity of the two experts' router-gate rows predicts, on a curve fitted
//         to the same training log
//
// Byte rule: as `Budget::Exact` in `ep_opt` (experts of identical bytes trade places only), so
// each rank keeps exactly the expert bytes and count of the default LPT placement.

use anyhow::{Result, ensure};

use crate::ep_opt::{Budget, CoStats, OptConfig, Rng, optimize_pairs};
use crate::route_log::LayerRoutes;

/// `k_x2` (2 x bits per weight) of every expert of a layer: `k13` for w1 and w3, `k2` for w2.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExpertBits {
    pub k13: Vec<f64>,
    pub k2: Vec<f64>,
}

impl ExpertBits {
    /// 1 + mean bits per weight: the pair weight of an expert.
    fn weight(&self, e: usize) -> f64 {
        1.0 + (2.0 * self.k13[e] + self.k2[e]) / 6.0
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct BalanceConfig {
    /// `(rows, weight)`: windows of `rows` consecutive tokens and their share of the objective.
    pub mix: Vec<(usize, f64)>,
    /// Share of the gate-similarity estimate in the pair counts (0 = the log only).
    pub gate_prior: f64,
    pub restarts: usize,
    pub max_passes: usize,
    pub seed: u64,
}

impl Default for BalanceConfig {
    fn default() -> Self {
        Self {
            mix: vec![(1, 1.0), (2, 1.0), (3, 0.6), (4, 0.3)],
            gate_prior: 0.5,
            restarts: 100,
            max_passes: 40,
            seed: 1,
        }
    }
}

/// First token of every window of `rows` consecutive tokens of one prompt; with `decode_only`,
/// only tokens logged one per step.
pub fn windows(r: &LayerRoutes, rows: usize, decode_only: bool) -> Vec<usize> {
    let n = r.tokens();
    if rows == 0 || n < rows {
        return Vec::new();
    }
    let single = |t: usize| {
        (t == 0 || r.step[t - 1] != r.step[t]) && (t + 1 == n || r.step[t + 1] != r.step[t])
    };
    (0..=n - rows)
        .filter(|&t| r.seg[t] == r.seg[t + rows - 1] && (!decode_only || (t..t + rows).all(single)))
        .collect()
}

/// Distinct experts of a window, ascending.
fn distinct(r: &LayerRoutes, start: usize, rows: usize, out: &mut Vec<usize>) {
    out.clear();
    for t in start..start + rows {
        out.extend(r.token(t).iter().map(|&e| usize::from(e)));
    }
    out.sort_unstable();
    out.dedup();
}

/// Expected picks and pair counts per window, summed over `mix` (`tokens` = 1: already means).
pub fn window_stats(r: &LayerRoutes, num_experts: usize, mix: &[(usize, f64)]) -> CoStats {
    let e = num_experts;
    let (mut f, mut co) = (vec![0.0; e], vec![0.0; e * e]);
    let mut ids = Vec::new();
    for &(rows, weight) in mix {
        let ws = windows(r, rows, false);
        let w = weight / ws.len().max(1) as f64;
        for t in ws {
            distinct(r, t, rows, &mut ids);
            for (a, &i) in ids.iter().enumerate() {
                f[i] += w;
                for &j in &ids[..a] {
                    co[i * e + j] += w;
                    co[j * e + i] += w;
                }
            }
        }
    }
    CoStats {
        e,
        tokens: 1.0,
        f,
        co,
    }
}

/// Cosine similarity of every pair of router-gate rows (`gate`: num_experts x hidden), after
/// removing the mean row.
pub fn gate_cosine(gate: &[f32], num_experts: usize) -> Result<Vec<f64>> {
    let e = num_experts;
    ensure!(
        e > 0 && !gate.is_empty() && gate.len().is_multiple_of(e),
        "router gate has {} values for {e} experts",
        gate.len()
    );
    let h = gate.len() / e;
    let mut mean = vec![0.0f64; h];
    for row in gate.chunks_exact(h) {
        for (m, &x) in mean.iter_mut().zip(row) {
            *m += f64::from(x) / e as f64;
        }
    }
    let rows: Vec<Vec<f64>> = gate
        .chunks_exact(h)
        .map(|row| {
            let v: Vec<f64> = row
                .iter()
                .zip(&mean)
                .map(|(&x, m)| f64::from(x) - m)
                .collect();
            let n = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
            v.into_iter().map(|x| x / n).collect()
        })
        .collect();
    let mut c = vec![1.0; e * e];
    for i in 0..e {
        for j in 0..i {
            let d: f64 = rows[i].iter().zip(&rows[j]).map(|(a, b)| a * b).sum();
            c[i * e + j] = d;
            c[j * e + i] = d;
        }
    }
    ensure!(c.iter().all(|x| x.is_finite()), "router gate is not finite");
    Ok(c)
}

const COS_BINS: usize = 40;

/// Replaces `prior` of every pair count by the count expected from the two experts' pick rates
/// and gate similarity: pairs are put in equal-size bins by cosine and each bin's ratio of seen
/// to independent co-routing is measured on `s` itself.
pub fn blend_gate(s: &mut CoStats, cos: &[f64], prior: f64) {
    let e = s.e;
    let mut sorted: Vec<f64> = (0..e)
        .flat_map(|i| (0..i).map(move |j| (i, j)))
        .map(|(i, j)| cos[i * e + j])
        .collect();
    if sorted.is_empty() || prior <= 0.0 {
        return;
    }
    sorted.sort_by(f64::total_cmp);
    let edges: Vec<f64> = (1..COS_BINS)
        .map(|b| sorted[b * (sorted.len() - 1) / COS_BINS])
        .collect();
    let bin = |c: f64| edges.partition_point(|&x| x <= c);
    let (mut seen, mut indep) = (vec![0.0; COS_BINS], vec![0.0; COS_BINS]);
    for i in 0..e {
        for j in 0..i {
            let b = bin(cos[i * e + j]);
            seen[b] += s.co[i * e + j];
            indep[b] += s.f[i] * s.f[j];
        }
    }
    for i in 0..e {
        for j in 0..e {
            if i != j {
                let b = bin(cos[i * e + j]);
                let g = s.f[i] * s.f[j] * seen[b] / indep[b].max(1e-30);
                let c = &mut s.co[i * e + j];
                *c = prior * g + (1.0 - prior) * *c;
            }
        }
    }
}

/// One layer: `init` is its LPT placement, `cos` its [`gate_cosine`] (`None`: the log only).
#[derive(Clone, Copy)]
pub struct LayerInput<'a> {
    pub tp: usize,
    pub bytes: &'a [u64],
    pub init: &'a [usize],
    pub bits: &'a ExpertBits,
    pub cos: Option<&'a [f64]>,
}

/// Places one layer's experts; every rank keeps its LPT bytes and count.
pub fn balance_layer(train: &LayerRoutes, x: LayerInput, cfg: &BalanceConfig) -> Vec<usize> {
    let e = x.bytes.len();
    let mut s = window_stats(train, e, &cfg.mix);
    if let Some(cos) = x.cos {
        blend_gate(&mut s, cos, cfg.gate_prior);
    }
    for i in 0..e {
        for j in 0..e {
            s.co[i * e + j] *= x.bits.weight(i) * x.bits.weight(j);
        }
    }
    let opt = OptConfig {
        budget: Budget::Exact,
        batch: 1.0,
        restarts: cfg.restarts,
        max_passes: cfg.max_passes,
        refine_candidates: 0,
        seed: cfg.seed,
    };
    optimize_pairs(&s, x.tp, x.bytes, x.init, &opt)
}

/// Routed GEMV time of one rank from its distinct experts, us. Two fits (stage 0 = w1 and w3,
/// stage 1 = w2) to per-rank GEMV durations traced on V100 at 1-5 rows; they are reported side
/// by side because neither reproduces the traces exactly (wait within +20 % at 1 row, +17 % at
/// 2-5 rows). Used to score placements, never by the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GemvModel {
    /// Smooth maximum of a latency (slowest expert) and a throughput (total bits) term.
    Smooth,
    /// Larger of the slowest expert alone and a line in total bits and expert count.
    Floor,
}

pub const MODELS: [GemvModel; 2] = [GemvModel::Smooth, GemvModel::Floor];

impl GemvModel {
    /// `sum` / `max` of `k_x2` over the rank's `n` distinct experts in `stage`.
    fn stage_us(self, stage: usize, n: usize, sum: f64, max: f64) -> f64 {
        match self {
            Self::Smooth => {
                let [a0, a1, b0, b1, p, idle] = [
                    [27.698, 8.3126, 2.7286, 7.2994, 4.0109, 6.6427],
                    [5.5088, 5.5468, 0.7665, 3.3448, 7.5293, 3.6790],
                ][stage];
                if n == 0 {
                    return idle;
                }
                ((a0 + a1 * max).powf(p) + (b0 + b1 * sum).powf(p)).powf(1.0 / p)
            }
            Self::Floor => {
                let [idle, a0, a1, g0, g1, g2, h] = [
                    [6.6, 18.0, 8.5, -6.8214, 4.9302, 9.6018, -12.008],
                    [3.35, 7.7, 4.4, -3.4613, 1.2069, 9.0729, -4.6505],
                ][stage];
                let one = a0 + a1 * max;
                match n {
                    0 => idle,
                    1 => one,
                    _ => {
                        let short = 4usize.saturating_sub(n) as f64;
                        one.max(g0 + g1 * sum + g2 * n as f64 - h * short)
                    }
                }
            }
        }
    }
}

/// Scores of one placement on one layer at one row count, means over windows.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RowEval {
    pub windows: usize,
    /// Busiest rank minus mean rank, us, per [`MODELS`] entry: the predicted barrier wait.
    pub wait_us: [f64; 2],
    /// Busiest rank, us, per [`MODELS`] entry.
    pub busiest_us: [f64; 2],
    /// Busiest rank minus mean rank in distinct experts (no cost model).
    pub excess_slots: f64,
}

impl RowEval {
    /// Adds `o`, weighting both by their windows.
    pub fn merge(&mut self, o: &Self) {
        let n = self.windows + o.windows;
        if n == 0 {
            return;
        }
        let (a, b) = (self.windows as f64 / n as f64, o.windows as f64 / n as f64);
        for m in 0..2 {
            self.wait_us[m] = a * self.wait_us[m] + b * o.wait_us[m];
            self.busiest_us[m] = a * self.busiest_us[m] + b * o.busiest_us[m];
        }
        self.excess_slots = a * self.excess_slots + b * o.excess_slots;
        self.windows = n;
    }
}

/// Scores `owner` on every decode window of `rows` tokens.
pub fn evaluate_rows(
    r: &LayerRoutes,
    owner: &[usize],
    tp: usize,
    bits: &ExpertBits,
    rows: usize,
) -> RowEval {
    let ws = windows(r, rows, true);
    let mut ev = RowEval {
        windows: ws.len(),
        ..Default::default()
    };
    let per = 1.0 / ws.len().max(1) as f64;
    let mut ids = Vec::new();
    // Per rank: count, then (sum, max) of k_x2 for each stage.
    let mut acc = vec![(0usize, [(0.0f64, 0.0f64); 2]); tp];
    for t in ws {
        distinct(r, t, rows, &mut ids);
        acc.fill((0, [(0.0, 0.0); 2]));
        for &e in &ids {
            let a = &mut acc[owner[e]];
            a.0 += 1;
            for (s, k) in a.1.iter_mut().zip([bits.k13[e], bits.k2[e]]) {
                *s = (s.0 + k, s.1.max(k));
            }
        }
        for (m, model) in MODELS.iter().enumerate() {
            let (mut max, mut sum) = (0.0f64, 0.0);
            for (n, st) in &acc {
                let us: f64 = (0..2)
                    .map(|s| model.stage_us(s, *n, st[s].0, st[s].1))
                    .sum();
                max = max.max(us);
                sum += us;
            }
            ev.wait_us[m] += per * (max - sum / tp as f64);
            ev.busiest_us[m] += per * max;
        }
        let most = acc.iter().map(|a| a.0).max().unwrap_or(0);
        ev.excess_slots += per * (most as f64 - ids.len() as f64 / tp as f64);
    }
    ev
}

/// Fold of every prompt for cross-validation. Prompts of one `same_text` range (inclusive) share
/// text and always land in one fold, so no fold is scored on text it was fitted on.
pub fn prompt_folds(
    prompts: usize,
    same_text: &[(usize, usize)],
    folds: usize,
    seed: u64,
) -> Result<Vec<usize>> {
    let mut group: Vec<usize> = (0..prompts).collect();
    for &(a, b) in same_text {
        ensure!(
            a <= b && b < prompts,
            "prompt range {a}-{b} is not within the {prompts} logged prompts"
        );
        ensure!(
            (a..=b).all(|p| group[p] == p),
            "prompt range {a}-{b} overlaps another one"
        );
        group[a..=b].fill(a);
    }
    let mut ids = group.clone();
    ids.dedup();
    ensure!(
        folds >= 2 && folds <= ids.len(),
        "{folds} folds need 2 to {} groups of independent prompts",
        ids.len()
    );
    let mut rng = Rng(seed);
    for i in (1..ids.len()).rev() {
        ids.swap(i, rng.below(i + 1));
    }
    let mut fold = vec![0; prompts];
    for (i, g) in ids.iter().enumerate() {
        for (p, x) in group.iter().enumerate() {
            if x == g {
                fold[p] = i % folds;
            }
        }
    }
    Ok(fold)
}

#[cfg(test)]
#[path = "ep_balance_tests.rs"]
mod tests;
