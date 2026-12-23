// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w26-marks — scheduler tests for `ONECAT_DSV41_PROMPT_SKIP_MARKS` (periodic snapshot marks and the skip).
// The row-level proof that a save at or above `exact_from` is exact is in onecat-models
// `deepseek_v41/prompt_skip_marks_tests.rs`; here: the chunk plan, the cuts, the saves and the D1 bound.

use std::collections::BTreeMap;

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_models::deepseek_v41::{DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP, prompt_cut_reach};

use super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::prompt_skip_tests::{dummy_tokenizer, make_req};
use super::{ContinuousScheduler, PromptSkipMarks, ScheduledWork, parse_prompt_skip_marks};
use crate::request::GenerateRequest;

use PromptSkipMarks::{All, Keep, Turns};

/// The main setup's scheduler: `MAX_CONC=5`, 32 snapshot slots, chunks of 512, 8,192-row marks.
fn main_sched(skip: bool, layered: bool, marks: PromptSkipMarks) -> ContinuousScheduler {
    let kv = PagedKvPool::new(60_000, 16, true);
    ContinuousScheduler::new(kv, 5, 5, 512, 262_144, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(5, 32)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_prompt_skip_keep(skip.then_some(KEEP))
        .with_prompt_skip_layered(layered)
        .with_prompt_skip_marks(marks)
}

/// Prefill steps `(start, end, cut)`, planned saves (rows) and the request's periodic marks at admission.
#[derive(Debug, Default, PartialEq)]
struct Run {
    steps: Vec<(usize, usize, u8)>,
    saves: Vec<usize>,
    periodic: Vec<usize>,
}

impl Run {
    fn bounds(&self) -> Vec<(usize, usize)> {
        self.steps.iter().map(|s| (s.0, s.1)).collect()
    }

    fn cut_rows(&self) -> usize {
        self.steps
            .iter()
            .filter(|s| s.2 != 0)
            .map(|s| s.1 - s.0)
            .sum()
    }

    /// Histogram of cuts, 40 = every layer.
    fn cuts(&self) -> BTreeMap<u8, usize> {
        let mut h = BTreeMap::new();
        for s in &self.steps {
            *h.entry(if s.2 == 0 { 40 } else { s.2 }).or_insert(0) += 1;
        }
        h
    }

    /// The D1 bound holds for every save: no cut step before it reaches past it (`end + reach(cut) <= save`).
    fn saves_exact(&self) -> bool {
        self.saves.iter().all(|&t| {
            self.steps
                .iter()
                .filter(|s| s.2 != 0 && s.1 <= t)
                .all(|s| s.1 + prompt_cut_reach(usize::from(s.2), KEEP) <= t)
        })
    }
}

fn run_req(sched: &mut ContinuousScheduler, req: GenerateRequest) -> Run {
    let tok = dummy_tokenizer();
    let id = req.id;
    sched.enqueue(req);
    let mut run = Run::default();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        if step.input.is_pure_decode {
            break;
        }
        assert_eq!(step.input.num_seqs, 1);
        if run.steps.is_empty() {
            let seq = sched.running.iter().find(|s| s.req.id == id).unwrap();
            run.periodic = seq.periodic_checkpoints.clone();
        }
        let a = step.input.positions[0] as usize;
        run.steps.push((
            a,
            a + step.input.num_tokens as usize,
            step.input.prompt_skip.cut,
        ));
        run.saves.extend(
            step.pending_gdn_saves
                .iter()
                .filter(|s| s.0 == id)
                .map(|s| s.1),
        );
        sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
    }
    run
}

fn cold(sched: &mut ContinuousScheduler, n: usize) -> Run {
    run_req(sched, make_req(1, n).0)
}

/// A first request of `first` rows, then a second one that repeats it and adds `more` rows (a new turn).
fn turn(sched: &mut ContinuousScheduler, first: usize, more: usize) -> (Run, Run) {
    let (r1, _rx1) = make_req(1, first);
    let (mut r2, _rx2) = make_req(2, first + more);
    r2.prompt_tokens[..first].copy_from_slice(&r1.prompt_tokens);
    let a = run_req(sched, r1);
    let b = run_req(sched, r2);
    (a, b)
}

#[test]
fn the_switch_parses_three_values_and_refuses_others() {
    for v in [None, Some(""), Some("0"), Some("keep"), Some(" keep ")] {
        assert_eq!(parse_prompt_skip_marks(v), Ok(Keep), "{v:?}");
    }
    assert_eq!(parse_prompt_skip_marks(Some("turns")), Ok(Turns));
    assert_eq!(parse_prompt_skip_marks(Some(" all\n")), Ok(All));
    for v in ["1", "on", "ALL", "turn", "keep,all"] {
        assert!(parse_prompt_skip_marks(Some(v)).is_err(), "{v}");
    }
}

#[test]
fn unset_means_keep() {
    let kv = PagedKvPool::new(1_024, 16, false);
    let s = ContinuousScheduler::new(kv, 4, 4, 512, 65_536, false, 0, 0, vec![63]);
    if std::env::var_os("ONECAT_DSV41_PROMPT_SKIP_MARKS").is_none() {
        assert_eq!(s.prompt_skip_marks, Keep);
    }
}

/// `all` on cold prompts: same chunk plan as the skip-off run, more rows cut, and only periodic saves dropped.
#[test]
fn all_keeps_the_chunk_plan_and_drops_only_periodic_saves() {
    for n in [16_385usize, 33_000, 94_209] {
        for layered in [false, true] {
            let off = cold(&mut main_sched(false, false, Keep), n);
            let keep = cold(&mut main_sched(true, layered, Keep), n);
            let all = cold(&mut main_sched(true, layered, All), n);
            let tag = format!("n={n} layered={layered}");
            assert!(
                !off.periodic.is_empty(),
                "{tag}: the planner must place marks"
            );
            assert_eq!(off.bounds(), keep.bounds(), "{tag}: plan keep");
            assert_eq!(off.bounds(), all.bounds(), "{tag}: plan all");
            assert_eq!(
                off.saves, keep.saves,
                "{tag}: keep saves what the skip-off run saves"
            );
            assert!(all.cut_rows() > keep.cut_rows(), "{tag}: nothing more cut");
            assert!(keep.saves_exact() && all.saves_exact(), "{tag}: D1 bound");
            for t in &keep.saves {
                assert!(
                    all.saves.contains(t) || all.periodic.contains(t),
                    "{tag}: lost save {t}"
                );
            }
            for t in &all.saves {
                assert!(keep.saves.contains(t), "{tag}: new save {t}");
            }
            assert!(
                all.saves.contains(&((n - 1) / 16 * 16)),
                "{tag}: replay end saved"
            );
            assert_eq!(
                all.steps.last().unwrap().2,
                0,
                "{tag}: the last step runs every layer"
            );
        }
    }
}

/// `turns`: a cold prompt is planned as today; the turn after it (restored prefix) cuts through its marks.
#[test]
fn turns_waits_for_a_restored_prefix() {
    let (k1, k2) = turn(&mut main_sched(true, true, Keep), 20_000, 16_385);
    let (t1, t2) = turn(&mut main_sched(true, true, Turns), 20_000, 16_385);
    assert_eq!(k1, t1, "the cold first request is planned as today");
    assert_eq!(
        k2.steps[0].0, 19_984,
        "the turn restores the first request's replay end"
    );
    assert_eq!(k2.periodic, [24_576, 32_768]);
    assert_eq!(k2.bounds(), t2.bounds());
    assert!(t2.cut_rows() > k2.cut_rows());
    assert!(k2.saves.contains(&24_576) && k2.saves.contains(&32_768));
    assert!(!t2.saves.contains(&24_576) && !t2.saves.contains(&32_768));
    assert!(t2.saves.contains(&36_384), "the turn's own end is saved");
    assert!(t2.saves_exact());
}

/// CP-54 F-61-1: `turns` frees the marks only of a request that restored a turn end. A new chat that restores a periodic
/// mark or a shared beginning of another chat (the auditor's A, B, C case) is planned as with the switch unset; a later turn
/// of that new chat (it restores the new chat's own end) cuts through its marks.
#[test]
fn turns_keeps_the_marks_of_a_new_chat_with_a_shared_beginning() {
    let shared = 9_456;
    let (a, _ra) = make_req(1, 40_000);
    let (mut b, _rb) = make_req(2, shared + 50_000);
    b.prompt_tokens[..shared].copy_from_slice(&a.prompt_tokens[..shared]);
    let (mut c, _rc) = make_req(3, 39_456 + 5_000);
    c.prompt_tokens[..39_456].copy_from_slice(&b.prompt_tokens[..39_456]);
    let (mut b2, _rb2) = make_req(4, shared + 50_000 + 16_385);
    b2.prompt_tokens[..shared + 50_000].copy_from_slice(&b.prompt_tokens);
    let clone = |r: &GenerateRequest, id: u64| {
        let (mut x, rx) = make_req(id, r.prompt_tokens.len());
        x.prompt_tokens.copy_from_slice(&r.prompt_tokens);
        (x, rx)
    };
    let mut runs = Vec::new();
    for mode in [Keep, Turns] {
        let mut s = main_sched(true, true, mode);
        let (ra, rb, rc, rb2) = (clone(&a, 1), clone(&b, 2), clone(&c, 3), clone(&b2, 4));
        let out = [
            run_req(&mut s, ra.0),
            run_req(&mut s, rb.0),
            run_req(&mut s, rc.0),
            run_req(&mut s, rb2.0),
        ];
        for r in &out {
            assert!(r.saves_exact(), "{mode:?}");
        }
        runs.push(out);
    }
    let (keep, turns) = (&runs[0], &runs[1]);
    assert_eq!(keep[1].steps[0].0, 8_192, "B restores A's periodic mark");
    for i in 0..3 {
        assert_eq!(
            keep[i], turns[i],
            "request {i}: no turn end restored, planned as unset"
        );
    }
    assert!(
        !keep[1].periodic.is_empty() && keep[1].saves.len() > 2,
        "B keeps and saves its marks"
    );
    assert_eq!(
        keep[3].steps[0].0, 59_440,
        "B's next turn restores B's own end"
    );
    assert!(!keep[3].periodic.is_empty());
    assert_eq!(keep[3].bounds(), turns[3].bounds());
    assert!(
        turns[3].cut_rows() > keep[3].cut_rows(),
        "the turn cuts through its marks"
    );
    for m in &keep[3].periodic {
        assert!(
            keep[3].saves.contains(m) && !turns[3].saves.contains(m),
            "mark {m}"
        );
    }
}

/// Split targets (shared beginnings) and the replay end still guard; only periodic marks are left out.
#[test]
fn split_and_replay_targets_still_guard() {
    let mut s = main_sched(true, false, All);
    let (r, _rx) = make_req(1, 40_000);
    s.enqueue(r);
    let Some(ScheduledWork::Standard(_step)) = s.schedule_next() else {
        panic!("first chunk");
    };
    assert_eq!(
        s.running[0].periodic_checkpoints,
        [8_192, 16_384, 24_576, 32_768]
    );
    s.running[0].add_split_target(16_384);
    let guard = s.prompt_guard_targets(&s.running[0]).into_owned();
    assert_eq!(guard, [16_384, 39_984]);
    assert_eq!(
        s.prompt_chunk_cut(Some(0), 0, 13_312, 13_824),
        None,
        "split guards"
    );
    assert_eq!(
        s.prompt_chunk_cut(Some(0), 0, 22_016, 22_528),
        Some(20),
        "periodic does not"
    );
    assert_eq!(
        s.prompt_chunk_cut(Some(0), 0, 37_376, 37_888),
        None,
        "replay end guards"
    );
    let mut k = main_sched(true, false, Keep);
    let (r, _rx2) = make_req(1, 40_000);
    k.enqueue(r);
    let _ = k.schedule_next();
    assert_eq!(
        k.prompt_guard_targets(&k.running[0]).len(),
        k.running[0].checkpoint_targets.len()
    );
    assert_eq!(
        k.prompt_chunk_cut(Some(0), 0, 22_016, 22_528),
        None,
        "keep: the mark at 24,576 guards"
    );
}

/// The performance model (`lab-notes/optb/research/w26/prefill_long.py`) uses these cut counts for a cold 94,209-row
/// prompt in the main setup; the real scheduler must give the same (plus the last 16-row step, which runs every layer).
#[test]
fn the_cut_counts_of_the_w26_model() {
    let n = 94_209;
    let skip = cold(&mut main_sched(true, false, Keep), n);
    assert_eq!(skip.periodic, [16_384, 32_768, 49_152, 65_536, 81_920]);
    assert_eq!(skip.cuts(), BTreeMap::from([(20, 148), (40, 37)]));
    let layered = cold(&mut main_sched(true, true, Keep), n);
    let want = |c20, each, full| {
        BTreeMap::from([
            (20, c20),
            (21, each),
            (24, each),
            (28, each),
            (32, each),
            (36, each),
            (40, full),
        ])
    };
    assert_eq!(layered.cuts(), want(148, 6, 7));
    let free = cold(&mut main_sched(true, true, All), n);
    assert_eq!(free.cuts(), want(178, 1, 2));
}
