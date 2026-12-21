// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-layered — CPU proof of the layered cut (`ONECAT_DSV41_PROMPT_SKIP_LAYERED=1`), with the
// dependency simulator of `prompt_skip_tests.rs`.

use super::prompt_skip::{
    DSV41_PROMPT_SKIP_CUT_LAYER as CUT, DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP,
    DSV41_PROMPT_SKIP_TOP_CUT_LAYER as TOP, prompt_chunk_cut_layer, prompt_chunk_skippable,
    prompt_cut_reach,
};
use super::prompt_skip_tests::{Sim, plan_chunks, simulate_cuts};

fn cuts(n: usize, targets: &[usize], layered: bool) -> Vec<usize> {
    plan_chunks(n, 0, 512, targets)
        .into_iter()
        .map(|(a, b)| prompt_chunk_cut_layer(a, b, n, KEEP, layered, targets).unwrap_or(40))
        .collect()
}

#[test]
fn reach_is_127_rows_per_layer_and_ends_at_the_w16_keep() {
    assert_eq!(prompt_cut_reach(CUT, KEEP), KEEP);
    assert_eq!(prompt_cut_reach(CUT + 1, KEEP), 2_414);
    assert_eq!(prompt_cut_reach(TOP, KEEP), 255);
    for c in CUT + 1..TOP {
        assert_eq!(
            prompt_cut_reach(c, KEEP) - prompt_cut_reach(c + 1, KEEP),
            127
        );
    }
}

#[test]
fn layered_off_is_the_w16_rule() {
    for n in [100usize, 2_048, 2_668, 3_180, 7_588, 16_000] {
        for targets in [vec![], vec![(n - 1) / 16 * 16]] {
            for (a, b) in plan_chunks(n, 0, 512, &targets) {
                assert_eq!(
                    prompt_chunk_cut_layer(a, b, n, KEEP, false, &targets),
                    prompt_chunk_skippable(a, b, n, KEEP, &targets).then_some(CUT),
                );
            }
        }
    }
}

/// The chunk plans of the engine's own prompts (replay mark `(n - 1) / 16 * 16`), 40 = every layer.
#[test]
fn cuts_of_the_measured_prompts() {
    assert_eq!(cuts(512, &[496], true), [40, 40]);
    assert_eq!(cuts(1_024, &[1_008], true), [37, 40, 40]);
    assert_eq!(cuts(2_048, &[2_032], true), [29, 33, 37, 40, 40]);
    assert_eq!(cuts(2_048, &[2_032], false), [40; 5]);
    let p19 = cuts(7_596, &[7_584], true);
    assert_eq!(p19[..9], [20; 9]);
    assert_eq!(p19[9..], [21, 25, 29, 33, 37, 40, 40]);
}

#[test]
fn layered_cut_is_exact_everywhere() {
    for &n in &[
        300usize, 512, 700, 1_000, 1_024, 1_535, 2_048, 2_668, 3_181, 4_096, 5_000, 7_596, 16_384,
        20_011,
    ] {
        for &chunk in &[512usize, 1_024, 300, 64] {
            for &p0 in &[0usize, 1_024, 9_000] {
                if p0 >= n {
                    continue;
                }
                let replay = (n - 1) / 16 * 16;
                let mut late: Vec<usize> =
                    (1..).map(|i| i * 8_192).take_while(|&t| t < n).collect();
                late.push(replay);
                let split = vec![n / 3 / 16 * 16, n / 2 / 16 * 16, replay];
                for targets in [vec![], vec![replay], late, split] {
                    let mut targets: Vec<usize> = targets.into_iter().filter(|&t| t > p0).collect();
                    targets.dedup();
                    let rule = |layered| {
                        let t = targets.clone();
                        move |a, b| prompt_chunk_cut_layer(a, b, n, KEEP, layered, &t)
                    };
                    let (f, saved) = simulate_cuts(n, p0, chunk, &targets, rule(true));
                    assert!(
                        f.ok(),
                        "n={n} chunk={chunk} p0={p0} targets={targets:?}: {f:?}"
                    );
                    let (_, w16) = simulate_cuts(n, p0, chunk, &targets, rule(false));
                    assert!(saved >= w16);
                    if targets.is_empty() && p0 == 0 && n >= 255 + chunk {
                        assert!(saved > w16, "n={n} chunk={chunk}: nothing more skipped");
                    }
                }
            }
        }
    }
}

/// The margin over the exact need: 127 rows (the W16 keep asks for the last 128 final states, logits need one).
/// One layer lower at the same distance is still exact, so the cut layer's own ring write is part of the margin;
/// two layers lower is not exact.
#[test]
fn margin_is_one_layer() {
    let n = 3_000;
    let lower = |by: usize| {
        simulate_cuts(n, 0, 1, &[], |a, b| {
            let cut = prompt_chunk_cut_layer(a, b, n, KEEP, true, &[])?;
            Some(if cut > CUT + by { cut - by } else { cut })
        })
        .0
    };
    assert!(lower(0).ok());
    assert!(lower(1).ok(), "{:?}", lower(1));
    let f = lower(2);
    assert!(f.logits && !f.decode_ring.is_empty(), "{f:?}");
}

/// D1 with cuts: a snapshot at any `t >= max(end + reach(cut))` is exact, whatever targets the cuts were
/// planned with; this is the bound the scheduler records as `exact_from`.
#[test]
fn a_late_snapshot_at_exact_from_is_exact() {
    for n in [2_048usize, 5_000, 7_596] {
        let mut sim = Sim::new(n, 0);
        let mut exact_from = 0;
        for (a, b) in plan_chunks(n, 0, 16, &[]) {
            // cuts change every 512 rows as in the engine; 16-row pieces let every boundary be a snapshot
            let (ca, cb) = (a / 512 * 512, (a / 512 * 512 + 512).min(n));
            let cut = prompt_chunk_cut_layer(ca, cb, n, KEEP, true, &[]);
            if let Some(c) = cut {
                exact_from = exact_from.max(cb + prompt_cut_reach(c, KEEP));
            }
            sim.run_chunk(a, b, cut);
            if b >= exact_from {
                assert!(
                    sim.rings_ok_at(b).is_empty() && sim.dspark_bad_at(b) == 0,
                    "n={n} t={b}"
                );
            }
        }
        assert!(exact_from <= n);
    }
}
