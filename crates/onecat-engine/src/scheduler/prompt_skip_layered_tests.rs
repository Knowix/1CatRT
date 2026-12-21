// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-layered — scheduler tests for the layered cut (`StepInput::prompt_skip_cut` 21..=38).

use onecat_models::deepseek_v41::{DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP, prompt_cut_reach};

use super::prompt_skip_tests::{dummy_tokenizer, hybrid_sched, make_req, plain_sched};
use super::{ContinuousScheduler, ScheduledWork};

/// `(start, end, cut)` of every prefill step and every planned `(seq_id, rows)` state save.
type Run = (Vec<(usize, usize, u8)>, Vec<(u64, usize)>);

fn run(sched: &mut ContinuousScheduler, id: u64, len: usize) -> Run {
    let tok = dummy_tokenizer();
    let (req, _rx) = make_req(id, len);
    sched.enqueue(req);
    let (mut chunks, mut saves) = (Vec::new(), Vec::new());
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        if step.input.is_pure_decode {
            break;
        }
        let a = step.input.positions[0] as usize;
        chunks.push((
            a,
            a + step.input.num_tokens as usize,
            step.input.prompt_skip_cut,
        ));
        saves.extend(step.pending_gdn_saves.iter().map(|s| (s.0, s.1)));
        assert!(step.input.prompt_skip_cut == 0 || step.input.logit_token_indices.is_empty());
        sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
    }
    (chunks, saves)
}

fn bounds(c: &[(usize, usize, u8)]) -> Vec<(usize, usize)> {
    c.iter().map(|c| (c.0, c.1)).collect()
}

#[test]
fn layered_marks_short_prompts_and_keeps_the_chunk_plan() {
    for n in [512usize, 1_024, 2_048, 2_600, 7_596] {
        let (off, saves_off) = run(&mut hybrid_sched(None), 1, n);
        let (w16, _) = run(&mut hybrid_sched(Some(KEEP)), 1, n);
        let mut s = hybrid_sched(Some(KEEP)).with_prompt_skip_layered(true);
        let (on, saves_on) = run(&mut s, 1, n);
        assert_eq!(bounds(&off), bounds(&on), "n={n}: chunk plan");
        assert_eq!(saves_off, saves_on, "n={n}: snapshots");
        assert!(off.iter().all(|c| c.2 == 0));
        for (a, b) in w16.iter().zip(&on) {
            assert!(a.2 == 0 || (a.2 == 20 && b.2 == 20), "n={n}: {a:?} {b:?}");
        }
        assert_eq!(on.iter().any(|c| c.2 > 20), n >= 1_024, "n={n}: {on:?}");
    }
    let (on, _) = run(
        &mut hybrid_sched(Some(KEEP)).with_prompt_skip_layered(true),
        1,
        2_048,
    );
    assert_eq!(
        on.iter().map(|c| c.2).collect::<Vec<_>>(),
        [29, 33, 37, 0, 0]
    );
}

#[test]
fn layered_needs_the_skip_itself() {
    let (c, _) = run(
        &mut plain_sched(None).with_prompt_skip_layered(true),
        1,
        7_588,
    );
    assert!(c.iter().all(|c| c.2 == 0));
    let mut pp = plain_sched(Some(KEEP))
        .with_prompt_skip_layered(true)
        .with_pp_stages(2);
    assert!(run(&mut pp, 1, 7_588).0.iter().all(|c| c.2 == 0));
}

/// D1: a split target added late lies below `exact_from = end + reach(cut)` and is refused.
#[test]
fn layered_chunks_raise_the_d1_bound() {
    let mut sched = hybrid_sched(Some(KEEP)).with_prompt_skip_layered(true);
    let tok = dummy_tokenizer();
    let (first, _r1) = make_req(1, 2_048);
    let (mut second, _r2) = make_req(2, 1_800);
    second.prompt_tokens[..1_300].copy_from_slice(&first.prompt_tokens[..1_300]);
    sched.enqueue(first);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("first chunk");
    };
    assert_eq!(step.input.prompt_skip_cut, 29);
    sched.commit_step(&step, &[7], &tok);
    let from = 512 + prompt_cut_reach(29, KEEP);
    assert_eq!(sched.prompt_skip_exact_from.get(&1), Some(&from));
    assert!(from > 1_296 && from <= 2_032);
    sched.enqueue(second);
    let mut saves = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        saves.extend(step.pending_gdn_saves.iter().map(|s| (s.0, s.1)));
        sched.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
    }
    assert!(!saves.contains(&(1, 1_296)), "stale split saved: {saves:?}");
    assert!(
        saves.contains(&(1, 2_032)),
        "own replay mark saved: {saves:?}"
    );
}

/// Two prompts in one step: the step runs up to the higher cut; a chunk that must run fully clears it.
#[test]
fn a_shared_step_takes_the_highest_cut() {
    let mut sched = plain_sched(Some(KEEP)).with_prompt_skip_layered(true);
    let (a, _ra) = make_req(1, 200);
    let (b, _rb) = make_req(2, 7_588);
    sched.enqueue(a);
    sched.enqueue(b);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("shared step");
    };
    assert_eq!((step.input.num_seqs, step.input.prompt_skip_cut), (2, 0));

    let mut s = plain_sched(Some(KEEP)).with_prompt_skip_layered(true);
    for (id, n) in [(1u64, 7_588usize), (2, 2_048)] {
        let (r, _rx) = make_req(id, n);
        s.enqueue(r);
    }
    let _ = s.schedule_next();
    let (i1, i2) = (0, s.running.iter().position(|r| r.req.id == 2));
    if let Some(i2) = i2 {
        let one = s.prompt_chunk_cut(Some(0), i1, 0, 256);
        assert_eq!(one, Some(20));
        let both = s.prompt_chunk_cut(one, i2, 0, 256);
        assert!(both > Some(20), "{both:?}");
        assert_eq!(s.prompt_chunk_cut(both, i2, 1_900, 2_048), None);
        assert_eq!(s.prompt_chunk_cut(None, i1, 0, 256), None);
    }
}
