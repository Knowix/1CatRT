// SPDX-License-Identifier: Apache-2.0
// Tests of the barrier placement objective on SYNTHETIC routing (CPU only). The replay of real
// router logs is `dsv41_ep_place --objective barrier`; these tests prove the invariants and that
// structure which exists is found, not the gain on a real model.

use super::*;
use crate::placement::PlacementMap;
use crate::plan::place_experts_lpt;

const E: usize = 96;
const K: usize = 6;
const TPS: [usize; 5] = [2, 3, 4, 6, 8];

struct Fixture {
    bytes: Vec<u64>,
    bits: ExpertBits,
    gate: Vec<f32>,
    /// Topic of every expert.
    topic: Vec<usize>,
}

/// 12 topics of 8 experts; a token takes 5 experts of its topic and one of any. The gate rows of
/// one topic point the same way. Bits (and so bytes) come in three classes.
fn fixture(seed: u64) -> Fixture {
    let mut rng = Rng(seed);
    let mut topic: Vec<usize> = (0..E).map(|e| e % 12).collect();
    for i in (1..E).rev() {
        topic.swap(i, rng.below(i + 1));
    }
    let k: Vec<f64> = (0..E).map(|_| (2 + rng.below(3)) as f64).collect();
    let mut gate = Vec::new();
    for &t in &topic {
        for h in 0..24 {
            let noise = rng.below(1000) as f32 / 1000.0 - 0.5;
            gate.push(if h == t { 2.0 } else { 0.0 } + 0.4 * noise);
        }
    }
    Fixture {
        bytes: k.iter().map(|&k| 1000 * k as u64).collect(),
        bits: ExpertBits {
            k13: k.clone(),
            k2: k,
        },
        gate,
        topic,
    }
}

/// `prompts` prompts of `len` tokens, the first `prefill` of each in one step.
fn log(fx: &Fixture, prompts: usize, len: usize, prefill: usize, seed: u64) -> LayerRoutes {
    let mut rng = Rng(seed);
    let mut r = LayerRoutes {
        top_k: K,
        ..Default::default()
    };
    let mut step = 0;
    for p in 0..prompts {
        for t in 0..len {
            let topic = rng.below(12);
            let of: Vec<usize> = (0..E).filter(|&e| fx.topic[e] == topic).collect();
            let mut ids: Vec<u16> = Vec::new();
            while ids.len() < K {
                let e = if ids.len() < 5 {
                    of[rng.below(of.len())]
                } else {
                    rng.below(E)
                } as u16;
                if !ids.contains(&e) {
                    ids.push(e);
                }
            }
            r.ids.extend(ids);
            r.seg.push(p as u32);
            r.step.push(step);
            if t + 1 >= prefill {
                step += 1;
            }
        }
    }
    r
}

fn per_rank(owner: &[usize], bytes: &[u64], tp: usize) -> Vec<(u64, usize)> {
    let mut v = vec![(0, 0); tp];
    for (&r, &b) in owner.iter().zip(bytes) {
        v[r].0 += b;
        v[r].1 += 1;
    }
    v
}

fn quick() -> BalanceConfig {
    BalanceConfig {
        restarts: 6,
        ..Default::default()
    }
}

#[test]
fn every_tp_keeps_one_owner_and_every_rank_its_bytes() {
    let fx = fixture(3);
    let train = log(&fx, 8, 60, 20, 4);
    let cos = gate_cosine(&fx.gate, E).unwrap();
    for tp in TPS {
        let lpt = place_experts_lpt(&fx.bytes, tp);
        let x = LayerInput {
            tp,
            bytes: &fx.bytes,
            init: &lpt,
            bits: &fx.bits,
            cos: Some(&cos),
        };
        let own = balance_layer(&train, x, &quick());
        // One rank per expert, in range, no rank empty; survives the map file.
        assert_eq!(own.len(), E);
        let map = PlacementMap {
            tp,
            num_experts: E,
            owners: vec![own.clone()],
            ..Default::default()
        };
        map.validate().unwrap();
        assert_eq!(PlacementMap::parse(&map.to_text()).unwrap(), map);
        assert_eq!(
            per_rank(&own, &fx.bytes, tp),
            per_rank(&lpt, &fx.bytes, tp),
            "tp {tp}"
        );
        assert_ne!(own, lpt, "tp {tp}: nothing moved");
        // Same input, same map.
        assert_eq!(own, balance_layer(&train, x, &quick()));
    }
}

#[test]
fn synthetic_held_out_wait_drops_at_every_tp_and_row_count() {
    let fx = fixture(5);
    let (train, test) = (log(&fx, 20, 80, 20, 6), log(&fx, 20, 80, 20, 7));
    let cos = gate_cosine(&fx.gate, E).unwrap();
    for tp in TPS {
        let lpt = place_experts_lpt(&fx.bytes, tp);
        let x = LayerInput {
            tp,
            bytes: &fx.bytes,
            init: &lpt,
            bits: &fx.bits,
            cos: Some(&cos),
        };
        let own = balance_layer(&train, x, &quick());
        for rows in 1..=4 {
            let a = evaluate_rows(&test, &lpt, tp, &fx.bits, rows);
            let b = evaluate_rows(&test, &own, tp, &fx.bits, rows);
            assert!(a.windows > 500 && a.windows == b.windows);
            for m in 0..2 {
                assert!(
                    b.wait_us[m] < 0.8 * a.wait_us[m],
                    "tp {tp} rows {rows} model {m}: {:?} -> {:?}",
                    a.wait_us,
                    b.wait_us
                );
                assert!(b.busiest_us[m] < a.busiest_us[m]);
            }
        }
    }
}

#[test]
fn gate_prior_helps_when_the_log_is_short() {
    let fx = fixture(8);
    let (train, test) = (log(&fx, 2, 30, 1, 9), log(&fx, 20, 80, 1, 10));
    let cos = gate_cosine(&fx.gate, E).unwrap();
    let lpt = place_experts_lpt(&fx.bytes, 4);
    let wait = |cos: Option<&[f64]>| {
        let x = LayerInput {
            tp: 4,
            bytes: &fx.bytes,
            init: &lpt,
            bits: &fx.bits,
            cos,
        };
        let own = balance_layer(&train, x, &quick());
        evaluate_rows(&test, &own, 4, &fx.bits, 1).wait_us[0]
    };
    let (log_only, with_gate) = (wait(None), wait(Some(&cos)));
    assert!(with_gate < log_only, "{with_gate} !< {log_only}");
}

#[test]
fn windows_stay_in_a_prompt_and_out_of_prefill() {
    let r = LayerRoutes {
        top_k: 1,
        ids: vec![0; 7],
        w: Vec::new(),
        seg: vec![0, 0, 0, 0, 1, 1, 1],
        step: vec![0, 0, 1, 2, 3, 4, 5],
    };
    assert_eq!(windows(&r, 1, false).len(), 7);
    assert_eq!(windows(&r, 2, false), vec![0, 1, 2, 4, 5]);
    assert_eq!(windows(&r, 1, true), vec![2, 3, 4, 5, 6]);
    assert_eq!(windows(&r, 2, true), vec![2, 4, 5]);
    assert!(windows(&r, 8, false).is_empty());
}

#[test]
fn a_shared_expert_counts_once_per_window() {
    let r = LayerRoutes {
        top_k: 2,
        ids: vec![0, 1, 0, 2],
        w: Vec::new(),
        seg: vec![0, 0],
        step: vec![0, 1],
    };
    let s = window_stats(&r, 3, &[(2, 1.0)]);
    assert_eq!(s.f, vec![1.0, 1.0, 1.0]);
    assert_eq!(s.co[1], 1.0); // pair 0-1
    assert_eq!(s.co[5], 1.0); // pair 1-2: different tokens, same step
    let bits = ExpertBits {
        k13: vec![3.0; 3],
        k2: vec![3.0; 3],
    };
    // Rank 0 owns expert 0 and 1, rank 1 owns 2: 2 against 1 distinct experts.
    let ev = evaluate_rows(&r, &[0, 0, 1], 2, &bits, 2);
    assert_eq!((ev.windows, ev.excess_slots), (1, 0.5));
    assert!(ev.wait_us.iter().all(|&w| w > 0.0));
}

#[test]
fn folds_keep_prompts_with_shared_text_together() {
    let f = prompt_folds(10, &[(2, 4), (7, 8)], 3, 1).unwrap();
    assert!(f[2] == f[3] && f[3] == f[4] && f[7] == f[8]);
    assert!((0..3).all(|k| f.contains(&k)));
    assert_eq!(f, prompt_folds(10, &[(2, 4), (7, 8)], 3, 1).unwrap());
    assert!(prompt_folds(10, &[(8, 10)], 3, 1).is_err());
    assert!(prompt_folds(10, &[(2, 4), (4, 5)], 3, 1).is_err());
    assert!(prompt_folds(3, &[(0, 2)], 2, 1).is_err());
}

#[test]
fn gate_shape_and_values_are_checked() {
    assert!(gate_cosine(&[1.0; 7], 2).is_err());
    assert!(gate_cosine(&[], 2).is_err());
    assert!(gate_cosine(&[f32::NAN, 0.0, 1.0, 2.0], 2).is_err());
    let c = gate_cosine(&[1.0, 0.0, -1.0, 0.0], 2).unwrap();
    assert!((c[1] + 1.0).abs() < 1e-12);
}

#[test]
fn merge_weights_by_windows() {
    let e = |windows, w| RowEval {
        windows,
        wait_us: [w, w],
        busiest_us: [w, w],
        excess_slots: w,
    };
    let mut a = RowEval::default();
    a.merge(&e(1, 4.0));
    a.merge(&e(3, 0.0));
    a.merge(&RowEval::default());
    assert_eq!((a.windows, a.wait_us), (4, [1.0, 1.0]));
}
