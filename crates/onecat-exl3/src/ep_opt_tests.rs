// SPDX-License-Identifier: Apache-2.0
// Synthetic-routing tests of the EP placement optimizer (CPU only).

use super::*;
use crate::plan::place_experts_lpt;

const E: usize = 64;
const TP: usize = 4;
const K: usize = 6;

fn routes(tokens: &[[u16; K]], seg_every: usize) -> LayerRoutes {
    let mut r = LayerRoutes {
        top_k: K,
        ..Default::default()
    };
    for (t, ids) in tokens.iter().enumerate() {
        r.ids.extend_from_slice(ids);
        r.seg.push((t / seg_every) as u32);
        r.step.push(t as u32);
    }
    r
}

/// Tokens that always route to one of a few fixed groups of 6 experts. Group g holds experts
/// {g, g+4, g+8, ...}, all on one rank under LPT with equal bytes (round robin by id).
fn grouped(n: usize, seed: u64) -> Vec<[u16; K]> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let g = rng.below(4) as u16;
            let mut ids = [0u16; K];
            for (i, v) in ids.iter_mut().enumerate() {
                *v = g + 4 * i as u16;
            }
            ids
        })
        .collect()
}

fn uniform(n: usize, seed: u64) -> Vec<[u16; K]> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| {
            let mut ids = [0u16; K];
            let mut i = 0;
            while i < K {
                let e = rng.below(E) as u16;
                if !ids[..i].contains(&e) {
                    ids[i] = e;
                    i += 1;
                }
            }
            ids
        })
        .collect()
}

fn rank_bytes(owner: &[usize], bytes: &[u64]) -> (Vec<u64>, Vec<usize>) {
    let (mut b, mut c) = (vec![0u64; TP], vec![0usize; TP]);
    for (e, &r) in owner.iter().enumerate() {
        b[r] += bytes[e];
        c[r] += 1;
    }
    (b, c)
}

#[test]
fn cost_model_matches_bench_ep_fit() {
    let c = CostModel::bench_ep_fit(6);
    assert!((c.c(0) - 16.4).abs() < 1e-9);
    assert!((c.c(2) - 140.8).abs() < 0.2, "{}", c.c(2));
    assert!((c.c(3) - 169.4).abs() < 0.2, "{}", c.c(3));
    // Linear extrapolation past the table.
    assert!(c.c(8) > c.c(6));
}

#[test]
fn grouped_routing_is_split_across_ranks() {
    let bytes = vec![100u64; E];
    let lpt = place_experts_lpt(&bytes, TP);
    let train = routes(&grouped(4000, 7), 100);
    let test = routes(&grouped(2000, 8), 100);
    let cost = CostModel::bench_ep_fit(K);
    let before = evaluate(&test, &lpt, TP, &cost, &[4], 1);
    assert!(
        (before.mean_max - 6.0).abs() < 1e-9,
        "LPT stacks each group on one rank"
    );
    let opt = optimize_layer(&train, E, TP, &bytes, &lpt, &cost, &OptConfig::default());
    let after = evaluate(&test, &opt, TP, &cost, &[4], 1);
    assert!(
        (after.mean_max - 2.0).abs() < 1e-9,
        "ideal 6 over 4 ranks: {}",
        after.mean_max
    );
    assert!(after.mean_cost_us < before.mean_cost_us);
    assert_eq!(rank_bytes(&opt, &bytes), rank_bytes(&lpt, &bytes));
}

#[test]
fn exact_budget_keeps_every_rank_bytes_and_count() {
    // Two byte classes: an expert may only trade places with one of its own size.
    let bytes: Vec<u64> = (0..E).map(|e| if e % 3 == 0 { 150 } else { 100 }).collect();
    let lpt = place_experts_lpt(&bytes, TP);
    let train = routes(&grouped(3000, 3), 100);
    let cost = CostModel::bench_ep_fit(K);
    let opt = optimize_layer(&train, E, TP, &bytes, &lpt, &cost, &OptConfig::default());
    assert_eq!(rank_bytes(&opt, &bytes), rank_bytes(&lpt, &bytes));
    let (b, a) = (
        evaluate(&train, &lpt, TP, &cost, &[], 1).mean_max,
        evaluate(&train, &opt, TP, &cost, &[], 1).mean_max,
    );
    assert!(a < b, "{a} !< {b}");
}

#[test]
fn slack_budget_never_exceeds_the_cap() {
    let bytes: Vec<u64> = (0..E).map(|e| 100 + (e as u64 % 5) * 7).collect();
    let lpt = place_experts_lpt(&bytes, TP);
    let cap0 = rank_bytes(&lpt, &bytes).0.into_iter().max().unwrap();
    let train = routes(&grouped(3000, 4), 100);
    let cost = CostModel::bench_ep_fit(K);
    let cfg = OptConfig {
        budget: Budget::Slack(50),
        ..Default::default()
    };
    let opt = optimize_layer(&train, E, TP, &bytes, &lpt, &cost, &cfg);
    let (b, c) = rank_bytes(&opt, &bytes);
    assert!(b.iter().all(|&x| x <= cap0 + 50), "{b:?} cap {}", cap0 + 50);
    assert!(c.iter().all(|&x| x >= 1));
    assert!(evaluate(&train, &opt, TP, &cost, &[], 1).mean_max < 6.0);
}

#[test]
fn uniform_routing_has_nothing_to_gain() {
    // Any balanced placement is equivalent under uniform routing: held-out gain must be ~0
    // (the optimizer may only fit noise; this bounds how much it can overfit).
    let bytes = vec![100u64; E];
    let lpt = place_experts_lpt(&bytes, TP);
    let train = routes(&uniform(3000, 11), 100);
    let test = routes(&uniform(20000, 12), 100);
    let cost = CostModel::bench_ep_fit(K);
    let opt = optimize_layer(&train, E, TP, &bytes, &lpt, &cost, &OptConfig::default());
    let (b, a) = (
        evaluate(&test, &lpt, TP, &cost, &[], 1).mean_max,
        evaluate(&test, &opt, TP, &cost, &[], 1).mean_max,
    );
    assert!((a - b).abs() < 0.05, "uniform: lpt {b} opt {a}");
}

#[test]
fn batch_surrogate_balances_frequency() {
    // Experts 0..8 are hot and all on rank 0 under a skewed LPT start; batch decode needs them
    // spread out even though they never share a token.
    let bytes = vec![100u64; E];
    let start = place_experts_lpt(&bytes, TP);
    let mut rng = Rng(5);
    let tokens: Vec<[u16; K]> = (0..4000)
        .map(|_| {
            let hot = (4 * rng.below(8)) as u16; // 0, 4, ..., 28: rank 0 under round robin
            let mut ids = [hot, 0, 0, 0, 0, 0];
            let mut i = 1;
            while i < K {
                let e = (32 + rng.below(32)) as u16;
                if !ids[..i].contains(&e) {
                    ids[i] = e;
                    i += 1;
                }
            }
            ids
        })
        .collect();
    let train = routes(&tokens, 50);
    let cost = CostModel::bench_ep_fit(K);
    let cfg = OptConfig {
        batch: 8.0,
        ..Default::default()
    };
    let opt = optimize_layer(&train, E, TP, &bytes, &start, &cost, &cfg);
    let b = evaluate(&train, &start, TP, &cost, &[8], 3).batch_max[0].1;
    let a = evaluate(&train, &opt, TP, &cost, &[8], 3).batch_max[0].1;
    assert!(a < b - 1.0, "batch 8 busiest rank: lpt {b} opt {a}");
}

#[test]
fn evaluate_reports_prefill_imbalance() {
    let bytes = vec![100u64; E];
    let lpt = place_experts_lpt(&bytes, TP);
    let mut r = routes(&grouped(128, 2), 1000);
    r.step.iter_mut().for_each(|s| *s = 0); // one 128-token prefill step
    let ev = evaluate(&r, &lpt, TP, &CostModel::bench_ep_fit(K), &[], 1);
    let p = ev.prefill_ratio.unwrap();
    assert!(p > 1.0 && p <= 4.0, "{p}");
}

#[test]
fn par_layers_keeps_order() {
    let v = par_layers(10, 3, |l| l * 2);
    assert_eq!(v, (0..10).map(|l| l * 2).collect::<Vec<_>>());
}
