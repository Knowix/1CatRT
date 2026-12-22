// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w26-marks — CPU proof that periodic snapshot marks need not stop the prompt skip
// (`ONECAT_DSV41_PROMPT_SKIP_MARKS`, scheduler side in onecat-engine `scheduler/prompt_skip.rs`).
//
// The scheduler then plans each chunk's cut from the targets without the periodic marks, keeps every target as a
// chunk end (so the chunk plan is unchanged), raises `exact_from = end + reach(cut)` for each cut chunk (and, with
// `ONECAT_DSV41_ROW_TAIL`, to the next planned state), and saves a snapshot at a target only when the target is not
// below `exact_from` (the D1 check). This file replays exactly that rule in the row-by-row dependency simulator of
// `prompt_skip_tests.rs` and checks: last-row logits, decode windows, DSpark rows, every compressed row, and every
// snapshot that is saved.

use super::prompt_skip::{
    DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP, prompt_chunk_cut_layer, prompt_cut_reach, prompt_state_end,
};
use super::prompt_skip_tests::{Sim, plan_chunks};
use super::row_owned::splits;

const LAYERS: usize = 40;

/// What one run of the rule gives.
#[derive(Debug, Default)]
struct Outcome {
    /// Every final value (logits, decode windows, DSpark rows, compressed rows) exact.
    finals_ok: bool,
    /// Targets whose snapshot was saved and was stale (must stay empty).
    stale_saved: Vec<usize>,
    /// Targets refused by the D1 check, and how many of them would have been stale.
    refused: Vec<usize>,
    refused_stale: usize,
    /// Layer rows not run.
    rows_not_run: usize,
}

/// One prompt of `n` rows from `p0`, chunks of 512 cut at every target; `free_periodic` = the W26 switch.
fn run(
    n: usize,
    p0: usize,
    periodic: &[usize],
    others: &[usize],
    layered: bool,
    row_tail: bool,
    free_periodic: bool,
) -> Outcome {
    let mut targets: Vec<usize> = periodic
        .iter()
        .chain(others)
        .copied()
        .filter(|&t| t > p0 && t < n)
        .collect();
    targets.sort_unstable();
    targets.dedup();
    let guard: Vec<usize> = if free_periodic {
        targets
            .iter()
            .copied()
            .filter(|t| !periodic.contains(t))
            .collect()
    } else {
        targets.clone()
    };
    let mut sim = Sim::new(n, p0);
    let mut out = Outcome::default();
    let mut exact_from = 0usize;
    for (a, b) in plan_chunks(n, p0, 512, &targets) {
        let cut = prompt_chunk_cut_layer(a, b, n, KEEP, layered, &guard);
        if let Some(c) = cut {
            exact_from = exact_from.max(b + prompt_cut_reach(c, KEEP));
            out.rows_not_run += (LAYERS - 1 - c) * (b - a);
        }
        sim.gap = None;
        if row_tail && layered && splits(b - a, 512) {
            // the scheduler's `prompt_chunk_state_end` sees every target, periodic marks included
            if let Some(at) = prompt_state_end(a, b, n, &targets) {
                exact_from = exact_from.max(at);
                sim.gap = Some(at - b);
            }
        }
        sim.run_chunk(a, b, cut);
        if targets.contains(&b) {
            let stale = !sim.rings_ok_at(b).is_empty() || sim.dspark_bad_at(b) > 0;
            if b < exact_from {
                out.refused.push(b);
                out.refused_stale += usize::from(stale);
            } else if stale {
                out.stale_saved.push(b);
            }
        }
    }
    let f = {
        let mut sim_ok = sim.out_ok[LAYERS - 1][n - 1];
        sim_ok &= sim.rings_ok_at(n).is_empty() && sim.dspark_bad_at(n) == 0;
        sim_ok &= sim.out_ok[19].iter().all(|&o| o);
        sim_ok
    };
    out.finals_ok = f;
    out
}

/// The planner's grid: periodic marks at multiples of `stride` (8,192 doubled to fit the slots).
fn grid(n: usize, stride: usize) -> Vec<usize> {
    (1..)
        .map(|i| i * stride)
        .take_while(|&t| t + 256 < n)
        .collect()
}

#[test]
fn marks_that_do_not_stop_the_skip_leave_every_saved_state_exact() {
    let mut refused_stale = 0;
    let mut gained = 0;
    for &n in &[9_000usize, 17_000, 24_593, 33_011, 41_000] {
        let replay = (n - 1) / 16 * 16;
        for &p0 in &[0usize, 4_096, 16_400] {
            if p0 + 512 >= n {
                continue;
            }
            for &stride in &[8_192usize, 16_384] {
                let periodic = grid(n, stride);
                for others in [vec![replay], vec![n / 3 / 16 * 16, replay]] {
                    for (layered, row_tail) in [(false, false), (true, false), (true, true)] {
                        let on = run(n, p0, &periodic, &others, layered, row_tail, true);
                        let off = run(n, p0, &periodic, &others, layered, row_tail, false);
                        let tag = format!(
                            "n={n} p0={p0} stride={stride} others={others:?} layered={layered} tail={row_tail}"
                        );
                        assert!(on.finals_ok && off.finals_ok, "{tag}: finals");
                        assert!(
                            on.stale_saved.is_empty(),
                            "{tag}: stale snapshot saved {:?}",
                            on.stale_saved
                        );
                        assert!(
                            off.stale_saved.is_empty(),
                            "{tag}: (switch off) {:?}",
                            off.stale_saved
                        );
                        assert!(on.rows_not_run >= off.rows_not_run, "{tag}: less skipped");
                        // Only periodic marks are refused in addition to what the switch-off run refuses.
                        for t in &on.refused {
                            assert!(
                                periodic.contains(t) || off.refused.contains(t),
                                "{tag}: target {t} refused"
                            );
                        }
                        refused_stale += on.refused_stale;
                        gained += on.rows_not_run - off.rows_not_run;
                    }
                }
            }
        }
    }
    // The D1 refusal carries the proof: without it stale snapshots would be saved.
    assert!(
        refused_stale > 0,
        "no refused snapshot was stale: the check would be vacuous"
    );
    assert!(gained > 0, "the switch never skipped more");
}

/// The 16K turn of the long chats (E128 shape, `MAX_CONC=1` and 42 slots or the main setup): restored at 114,688 rows,
/// one periodic mark at 122,880, replay end at 131,072. The switch cuts six chunks more and refuses only that mark.
#[test]
fn a_16k_turn_with_one_mark_cuts_six_chunks_more() {
    let (n, p0) = (131_073usize, 114_688usize);
    let periodic = [122_880usize];
    let others = [(n - 1) / 16 * 16];
    let off = run(n, p0, &periodic, &others, false, false, false);
    let on = run(n, p0, &periodic, &others, false, false, true);
    assert!(off.finals_ok && on.finals_ok && on.stale_saved.is_empty());
    assert!(off.refused.is_empty());
    assert_eq!(on.refused, [122_880]);
    assert_eq!(on.refused_stale, 1);
    assert_eq!(
        (on.rows_not_run - off.rows_not_run) / (LAYERS - 1 - 20),
        6 * 512
    );
}
