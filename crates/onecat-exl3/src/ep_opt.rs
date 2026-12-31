// SPDX-License-Identifier: Apache-2.0
// 1CatRT — EP placement optimizer (W9). Per layer, chooses which rank owns each routed expert so
// that the busiest rank of a decode step has as few slots as possible, from logged router ids.
//
// A decode step waits for its slowest rank, and at T=1 a rank's routed time follows its slot
// count n_r (GEMV time does not follow K: m2/perf/SUMMARY.md). Objective (exact): mean over
// logged tokens of c(max_r n_r), c = per-rank cost by slot count (`CostModel`).
//
// Search: swaps (and, under a byte slack, moves) guided by a smooth surrogate,
//   sum_t sum_r n_r(t)^2 = k*T + 2 * sum_{i<j on the same rank} co(i, j)
// (co = how often experts i and j are routed together), plus, for batches of B tokens,
// (B - 1) * sum_r p_r^2 (p_r = expected slots per token on rank r: frequency balance). Swap
// gains are O(1) from W[e][r] = sum_{j on r} co(e, j). Then an exact-objective refinement over
// the best surrogate candidates (B = 1 only). Restarts shuffle experts within a byte class, so
// every start keeps each rank's bytes and expert count.
//
// Budget::Exact only swaps experts of identical bytes: every rank keeps exactly the LPT bytes
// and count of every layer (no VRAM or KV change). Budget::Slack allows any swap or move that
// keeps every rank at or under (largest LPT rank of the layer + slack).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::route_log::LayerRoutes;

/// Per-rank routed time by local slot count, microseconds (THEORETICAL unless measured).
#[derive(Debug, Clone, PartialEq)]
pub struct CostModel {
    pub us: Vec<f64>,
}

impl CostModel {
    /// Fit to m2's bench_ep (mma, ksplit 1, uniform routing, one V100): c(0) = 16.4 us (no slot),
    /// mean owner 111.5 us, mean slowest of 4 = 163.2 us. With c(n) = 16.4 + a * n^p the two
    /// means give a = 87.4, p = 0.51 (THEORETICAL: two moments, 64 draws per T).
    pub fn bench_ep_fit(max_slots: usize) -> Self {
        let us = (0..=max_slots)
            .map(|n| {
                16.4 + if n == 0 {
                    0.0
                } else {
                    87.4 * (n as f64).powf(0.51)
                }
            })
            .collect();
        Self { us }
    }

    pub fn c(&self, n: usize) -> f64 {
        match self.us.get(n) {
            Some(&v) => v,
            None => {
                let l = self.us.len();
                let step = if l >= 2 {
                    self.us[l - 1] - self.us[l - 2]
                } else {
                    0.0
                };
                self.us[l - 1] + step * (n + 1 - l) as f64
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Budget {
    Exact,
    /// Extra bytes a rank may hold in this layer above the largest LPT rank.
    Slack(u64),
}

#[derive(Debug, Clone)]
pub struct OptConfig {
    pub budget: Budget,
    /// Tokens per decode step the surrogate targets (1 = single-stream decode).
    pub batch: f64,
    pub restarts: usize,
    pub max_passes: usize,
    pub refine_candidates: usize,
    pub seed: u64,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            budget: Budget::Exact,
            batch: 1.0,
            restarts: 8,
            max_passes: 30,
            refine_candidates: 16,
            seed: 1,
        }
    }
}

/// splitmix64: deterministic, no dependency.
#[derive(Debug, Clone)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n.max(1) as u64) as usize
    }
}

/// Routing statistics of one layer: f[e] = tokens routed to e, co[i * E + j] = tokens routed to
/// both i and j (diagonal 0).
pub struct CoStats {
    pub e: usize,
    pub tokens: f64,
    pub f: Vec<f64>,
    pub co: Vec<f64>,
}

impl CoStats {
    pub fn from_routes(r: &LayerRoutes, num_experts: usize) -> Self {
        let e = num_experts;
        let mut f = vec![0.0; e];
        let mut co = vec![0.0; e * e];
        for t in 0..r.tokens() {
            let ids = r.token(t);
            for (a, &i) in ids.iter().enumerate() {
                f[i as usize] += 1.0;
                for &j in &ids[a + 1..] {
                    if i != j {
                        co[i as usize * e + j as usize] += 1.0;
                        co[j as usize * e + i as usize] += 1.0;
                    }
                }
            }
        }
        Self {
            e,
            tokens: r.tokens() as f64,
            f,
            co,
        }
    }
}

/// Surrogate state for one layer and one placement.
struct Sur<'a> {
    s: &'a CoStats,
    tp: usize,
    bytes: &'a [u64],
    cap: u64,
    budget: Budget,
    bw: f64,
    owner: Vec<usize>,
    count: Vec<usize>,
    w: Vec<f64>,
    fr: Vec<f64>,
    br: Vec<u64>,
}

impl<'a> Sur<'a> {
    fn new(
        s: &'a CoStats,
        tp: usize,
        bytes: &'a [u64],
        cap: u64,
        cfg: &OptConfig,
        owner: Vec<usize>,
    ) -> Self {
        let e = s.e;
        let mut x = Self {
            s,
            tp,
            bytes,
            cap,
            budget: cfg.budget,
            bw: (cfg.batch - 1.0).max(0.0),
            owner,
            count: vec![0; tp],
            w: vec![0.0; e * tp],
            fr: vec![0.0; tp],
            br: vec![0; tp],
        };
        for (i, &b) in bytes.iter().enumerate().take(e) {
            let r = x.owner[i];
            x.count[r] += 1;
            x.fr[r] += s.f[i];
            x.br[r] += b;
            for j in 0..e {
                x.w[j * tp + r] += s.co[j * e + i];
            }
        }
        x
    }

    fn co(&self, i: usize, j: usize) -> f64 {
        self.s.co[i * self.s.e + j]
    }

    fn freq_delta(&self, a: usize, da: f64, b: usize, db: f64) -> f64 {
        let t2 = (self.s.tokens * self.s.tokens).max(1.0);
        let (fa, fb) = (self.fr[a], self.fr[b]);
        ((fa + da).powi(2) + (fb + db).powi(2) - fa * fa - fb * fb) / t2
    }

    fn swap_delta(&self, e: usize, f: usize) -> f64 {
        let (a, b, tp) = (self.owner[e], self.owner[f], self.tp);
        let c = self.co(e, f);
        let dc = (self.w[e * tp + b] - c) - self.w[e * tp + a] + (self.w[f * tp + a] - c)
            - self.w[f * tp + b];
        let d = self.s.f[f] - self.s.f[e];
        2.0 * dc / self.s.tokens.max(1.0) + self.bw * self.freq_delta(a, d, b, -d)
    }

    fn move_delta(&self, e: usize, b: usize) -> f64 {
        let (a, tp) = (self.owner[e], self.tp);
        let dc = self.w[e * tp + b] - self.w[e * tp + a];
        let fe = self.s.f[e];
        2.0 * dc / self.s.tokens.max(1.0) + self.bw * self.freq_delta(a, -fe, b, fe)
    }

    fn swap_ok(&self, e: usize, f: usize) -> bool {
        let (a, b) = (self.owner[e], self.owner[f]);
        if a == b {
            return false;
        }
        let (be, bf) = (self.bytes[e], self.bytes[f]);
        match self.budget {
            Budget::Exact => be == bf,
            Budget::Slack(_) => {
                self.br[a] - be + bf <= self.cap && self.br[b] - bf + be <= self.cap
            }
        }
    }

    fn move_ok(&self, e: usize, b: usize) -> bool {
        let a = self.owner[e];
        matches!(self.budget, Budget::Slack(_))
            && a != b
            && self.count[a] > 1
            && self.br[b] + self.bytes[e] <= self.cap
    }

    fn apply_move(&mut self, e: usize, b: usize) {
        let (a, tp, n) = (self.owner[e], self.tp, self.s.e);
        for x in 0..n {
            let c = self.s.co[x * n + e];
            self.w[x * tp + a] -= c;
            self.w[x * tp + b] += c;
        }
        self.fr[a] -= self.s.f[e];
        self.fr[b] += self.s.f[e];
        self.br[a] -= self.bytes[e];
        self.br[b] += self.bytes[e];
        self.count[a] -= 1;
        self.count[b] += 1;
        self.owner[e] = b;
    }

    fn apply_swap(&mut self, e: usize, f: usize) {
        let (a, b) = (self.owner[e], self.owner[f]);
        self.apply_move(e, b);
        self.apply_move(f, a);
    }

    /// Best-improvement descent per expert, hottest first. Returns the passes run.
    fn descend(&mut self, max_passes: usize) -> usize {
        let mut order: Vec<usize> = (0..self.s.e).collect();
        order.sort_by(|&x, &y| self.s.f[y].total_cmp(&self.s.f[x]).then(x.cmp(&y)));
        for pass in 0..max_passes {
            let mut improved = false;
            for &e in &order {
                let mut best: (f64, Option<(usize, bool)>) = (-1e-12, None);
                for f in 0..self.s.e {
                    if self.swap_ok(e, f) {
                        let d = self.swap_delta(e, f);
                        if d < best.0 {
                            best = (d, Some((f, true)));
                        }
                    }
                }
                for b in 0..self.tp {
                    if self.move_ok(e, b) {
                        let d = self.move_delta(e, b);
                        if d < best.0 {
                            best = (d, Some((b, false)));
                        }
                    }
                }
                match best.1 {
                    Some((f, true)) => self.apply_swap(e, f),
                    Some((b, false)) => self.apply_move(e, b),
                    None => continue,
                }
                improved = true;
            }
            if !improved {
                return pass + 1;
            }
        }
        max_passes
    }
}

/// Exact T=1 objective state: per-token rank counts.
struct Exact<'a> {
    r: &'a LayerRoutes,
    cost: &'a CostModel,
    tp: usize,
    cnt: Vec<u8>,
    of: Vec<Vec<u32>>,
}

impl<'a> Exact<'a> {
    fn new(r: &'a LayerRoutes, cost: &'a CostModel, tp: usize, owner: &[usize]) -> Self {
        let mut of = vec![Vec::new(); owner.len()];
        let mut cnt = vec![0u8; r.tokens() * tp];
        for t in 0..r.tokens() {
            for &e in r.token(t) {
                of[e as usize].push(t as u32);
                cnt[t * tp + owner[e as usize]] += 1;
            }
        }
        Self {
            r,
            cost,
            tp,
            cnt,
            of,
        }
    }

    fn row_cost(&self, row: &[u8], a: usize, da: i32, b: usize, db: i32) -> f64 {
        let mut m = 0i32;
        for (r, &n) in row.iter().enumerate() {
            let v = i32::from(n) + if r == a { da } else { 0 } + if r == b { db } else { 0 };
            m = m.max(v);
        }
        self.cost.c(m as usize)
    }

    /// Exact change of sum_t c(max_r n_r) if e (on a) and f (on b) swap (f = None: e moves to b).
    fn delta(&self, e: usize, f: Option<usize>, a: usize, b: usize) -> f64 {
        let tp = self.tp;
        let mut d = 0.0;
        let has = |t: usize, x: usize| self.r.token(t).iter().any(|&y| y as usize == x);
        for &t in &self.of[e] {
            let t = t as usize;
            if f.is_some_and(|f| has(t, f)) {
                continue;
            }
            let row = &self.cnt[t * tp..(t + 1) * tp];
            d += self.row_cost(row, a, -1, b, 1) - self.row_cost(row, 0, 0, 0, 0);
        }
        if let Some(f) = f {
            for &t in &self.of[f] {
                let t = t as usize;
                if has(t, e) {
                    continue;
                }
                let row = &self.cnt[t * tp..(t + 1) * tp];
                d += self.row_cost(row, b, -1, a, 1) - self.row_cost(row, 0, 0, 0, 0);
            }
        }
        d
    }

    fn apply(&mut self, x: usize, from: usize, to: usize) {
        for &t in &self.of[x] {
            let t = t as usize;
            self.cnt[t * self.tp + from] -= 1;
            self.cnt[t * self.tp + to] += 1;
        }
    }

    fn total(&self) -> f64 {
        (0..self.r.tokens())
            .map(|t| self.row_cost(&self.cnt[t * self.tp..(t + 1) * self.tp], 0, 0, 0, 0))
            .sum()
    }
}

/// Exact refinement: for each expert, the `m` best surrogate swaps/moves are scored exactly.
fn refine(s: &mut Sur, x: &mut Exact, m: usize, max_passes: usize) {
    let mut order: Vec<usize> = (0..s.s.e).collect();
    order.sort_by(|&p, &q| s.s.f[q].total_cmp(&s.s.f[p]).then(p.cmp(&q)));
    for _ in 0..max_passes {
        let mut improved = false;
        for &e in &order {
            let a = s.owner[e];
            let mut cand: Vec<(f64, usize, bool)> = (0..s.s.e)
                .filter(|&f| s.swap_ok(e, f))
                .map(|f| (s.swap_delta(e, f), f, true))
                .chain(
                    (0..s.tp)
                        .filter(|&b| s.move_ok(e, b))
                        .map(|b| (s.move_delta(e, b), b, false)),
                )
                .collect();
            cand.sort_by(|p, q| p.0.total_cmp(&q.0).then(p.1.cmp(&q.1)));
            let mut best: (f64, Option<(usize, bool)>) = (-1e-9, None);
            for &(_, y, swap) in cand.iter().take(m) {
                let d = if swap {
                    x.delta(e, Some(y), a, s.owner[y])
                } else {
                    x.delta(e, None, a, y)
                };
                if d < best.0 {
                    best = (d, Some((y, swap)));
                }
            }
            match best.1 {
                Some((f, true)) => {
                    let b = s.owner[f];
                    x.apply(e, a, b);
                    x.apply(f, b, a);
                    s.apply_swap(e, f);
                }
                Some((b, false)) => {
                    x.apply(e, a, b);
                    s.apply_move(e, b);
                }
                None => continue,
            }
            improved = true;
        }
        if !improved {
            break;
        }
    }
}

/// Shuffles experts across ranks within each byte class (keeps every rank's bytes and count).
pub fn shuffle_within_classes(owner: &[usize], bytes: &[u64], rng: &mut Rng) -> Vec<usize> {
    let mut out = owner.to_vec();
    let mut classes: std::collections::BTreeMap<u64, Vec<usize>> = Default::default();
    for (e, &b) in bytes.iter().enumerate() {
        classes.entry(b).or_default().push(e);
    }
    for members in classes.values() {
        let mut slots: Vec<usize> = members.iter().map(|&e| owner[e]).collect();
        for i in (1..slots.len()).rev() {
            slots.swap(i, rng.below(i + 1));
        }
        for (&e, &r) in members.iter().zip(&slots) {
            out[e] = r;
        }
    }
    out
}

/// Optimizes one layer. `init` is the LPT placement (also the first start).
pub fn optimize_layer(
    train: &LayerRoutes,
    num_experts: usize,
    tp: usize,
    bytes: &[u64],
    init: &[usize],
    cost: &CostModel,
    cfg: &OptConfig,
) -> Vec<usize> {
    let stats = CoStats::from_routes(train, num_experts);
    let mut lpt_rank = vec![0u64; tp];
    for (e, &r) in init.iter().enumerate() {
        lpt_rank[r] += bytes[e];
    }
    let cap = lpt_rank.iter().copied().max().unwrap_or(0)
        + match cfg.budget {
            Budget::Exact => 0,
            Budget::Slack(s) => s,
        };
    let mut rng = Rng(cfg.seed);
    let mut best: Option<(f64, Vec<usize>)> = None;
    for start in 0..cfg.restarts.max(1) {
        let owner = if start == 0 {
            init.to_vec()
        } else {
            shuffle_within_classes(init, bytes, &mut rng)
        };
        let mut s = Sur::new(&stats, tp, bytes, cap, cfg, owner);
        s.descend(cfg.max_passes);
        let mut x = Exact::new(train, cost, tp, &s.owner);
        if cfg.batch <= 1.0 && cfg.refine_candidates > 0 {
            refine(&mut s, &mut x, cfg.refine_candidates, cfg.max_passes);
        }
        let j = x.total();
        if best.as_ref().is_none_or(|(b, _)| j < *b - 1e-9) {
            best = Some((j, s.owner));
        }
    }
    best.map(|(_, o)| o).unwrap_or_else(|| init.to_vec())
}

/// Minimizes the pair surrogate alone over `cfg.restarts` starts (`stats.co` may hold any
/// non-negative pair weights, see `ep_balance`). `init` is the LPT placement, also the first start.
pub fn optimize_pairs(
    stats: &CoStats,
    tp: usize,
    bytes: &[u64],
    init: &[usize],
    cfg: &OptConfig,
) -> Vec<usize> {
    let mut rng = Rng(cfg.seed);
    let mut best: Option<(f64, Vec<usize>)> = None;
    let mut cap = vec![0u64; tp];
    for (&b, &r) in bytes.iter().zip(init) {
        cap[r] += b;
    }
    let cap = cap.iter().copied().max().unwrap_or(0)
        + match cfg.budget {
            Budget::Exact => 0,
            Budget::Slack(s) => s,
        };
    for start in 0..cfg.restarts.max(1) {
        let owner = if start == 0 {
            init.to_vec()
        } else {
            shuffle_within_classes(init, bytes, &mut rng)
        };
        let mut s = Sur::new(stats, tp, bytes, cap, cfg, owner);
        s.descend(cfg.max_passes);
        let j: f64 = (0..stats.e).map(|e| s.w[e * tp + s.owner[e]]).sum();
        if best.as_ref().is_none_or(|(b, _)| j < *b - 1e-12) {
            best = Some((j, s.owner));
        }
    }
    best.map(|(_, o)| o).unwrap_or_else(|| init.to_vec())
}

/// Held-out style metrics of one placement on one layer's routes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerEval {
    pub tokens: usize,
    /// Mean over tokens of max_r n_r (T = 1).
    pub mean_max: f64,
    /// hist[n] = share of tokens whose busiest rank has n slots.
    pub hist: Vec<f64>,
    /// Mean c(max_r n_r), us (THEORETICAL cost model).
    pub mean_cost_us: f64,
    /// `(B, mean max_r N_r)` for B tokens from distinct prompts per step (sampled).
    pub batch_max: Vec<(usize, f64)>,
    /// Mean over steps with >= 64 tokens of max_r N_r / (k * n / tp); 1.0 = perfectly even.
    pub prefill_ratio: Option<f64>,
}

pub fn evaluate(
    r: &LayerRoutes,
    owner: &[usize],
    tp: usize,
    cost: &CostModel,
    batches: &[usize],
    seed: u64,
) -> LayerEval {
    let k = r.top_k;
    let n = r.tokens();
    let mut ev = LayerEval {
        tokens: n,
        hist: vec![0.0; k + 1],
        ..Default::default()
    };
    if n == 0 {
        return ev;
    }
    let mut row = vec![0usize; tp];
    let counts = |t: usize, row: &mut Vec<usize>| {
        row.iter_mut().for_each(|v| *v = 0);
        for &e in r.token(t) {
            row[owner[e as usize]] += 1;
        }
    };
    for t in 0..n {
        counts(t, &mut row);
        let m = row.iter().copied().max().unwrap_or(0);
        ev.mean_max += m as f64;
        ev.hist[m.min(k)] += 1.0;
        ev.mean_cost_us += cost.c(m);
    }
    ev.mean_max /= n as f64;
    ev.mean_cost_us /= n as f64;
    ev.hist.iter_mut().for_each(|h| *h /= n as f64);
    let mut rng = Rng(seed);
    let samples = 2000;
    for &b in batches {
        let mut sum = 0.0;
        for _ in 0..samples {
            let mut acc = vec![0usize; tp];
            let mut segs: Vec<u32> = Vec::with_capacity(b);
            for _ in 0..b {
                // Distinct prompts when the log has enough of them (concurrent streams).
                let mut t = rng.below(n);
                for _ in 0..16 {
                    if !segs.contains(&r.seg[t]) {
                        break;
                    }
                    t = rng.below(n);
                }
                segs.push(r.seg[t]);
                counts(t, &mut row);
                acc.iter_mut().zip(&row).for_each(|(a, v)| *a += v);
            }
            sum += acc.iter().copied().max().unwrap_or(0) as f64;
        }
        ev.batch_max.push((b, sum / samples as f64));
    }
    let (mut ratio, mut steps) = (0.0, 0usize);
    let mut t = 0;
    while t < n {
        let s = r.step[t];
        let mut acc = vec![0usize; tp];
        let t0 = t;
        while t < n && r.step[t] == s {
            counts(t, &mut row);
            acc.iter_mut().zip(&row).for_each(|(a, v)| *a += v);
            t += 1;
        }
        let len = t - t0;
        if len >= 64 {
            let ideal = (k * len) as f64 / tp as f64;
            ratio += acc.iter().copied().max().unwrap_or(0) as f64 / ideal;
            steps += 1;
        }
    }
    ev.prefill_ratio = (steps > 0).then(|| ratio / steps as f64);
    ev
}

/// Runs `f(layer)` for every layer on up to `threads` threads; results in layer order.
pub fn par_layers<T: Send>(layers: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<Option<T>>> = Mutex::new((0..layers).map(|_| None).collect());
    std::thread::scope(|sc| {
        for _ in 0..threads.clamp(1, layers.max(1)) {
            sc.spawn(|| {
                loop {
                    let l = next.fetch_add(1, Ordering::Relaxed);
                    if l >= layers {
                        break;
                    }
                    let v = f(l);
                    if let Ok(mut o) = out.lock() {
                        o[l] = Some(v);
                    }
                }
            });
        }
    });
    // Every slot is filled: workers stop only when all layers are taken (panic = abort).
    out.into_inner()
        .unwrap_or_default()
        .into_iter()
        .flatten()
        .collect()
}

#[cfg(test)]
#[path = "ep_opt_tests.rs"]
mod tests;
