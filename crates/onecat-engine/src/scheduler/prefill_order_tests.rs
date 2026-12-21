// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefill-share — cancel, pause (KV push-out), re-admission and limits of the W20 switches.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokio::sync::mpsc;

use super::prefill_order::{overtake_limit, parse_decode_share, parse_on_off, parse_short_first};
use super::*;

fn sched(blocks: usize, slots: usize) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(blocks, 16, true),
        slots,
        slots,
        512,
        65_536,
        true,
        0,
        0,
        vec![63],
    )
    .with_hybrid_prefix_cache(slots as i32, 32)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    )
    .with_prompt_skip_keep(None)
}

/// `shared` tokens every prompt has in common, then `own` tokens of its own.
fn req(id: u64, shared: usize, own: usize, out: usize) -> (GenerateRequest, CancellationToken) {
    let (tx, rx) = mpsc::unbounded_channel();
    std::mem::forget(rx);
    let mut prompt: Vec<i32> = (0..shared).map(|i| (i % 977) as i32 + 100).collect();
    prompt.extend((0..own).map(|i| (id * 100_003 + (i as u64 * 31) % 9_973) as i32 + 2_000));
    let cancel = CancellationToken::new();
    let r = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            max_tokens: out,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: cancel.clone(),
        tx,
    };
    (r, cancel)
}

fn next(s: &mut ContinuousScheduler) -> ScheduledStep {
    match s.schedule_next() {
        Some(ScheduledWork::Standard(step)) => step,
        _ => panic!("expected a step"),
    }
}

/// Runs one step of 1,000 us per prefill row-block or 30,000 us per decode; returns (ids, rows, decode).
fn run(s: &mut ContinuousScheduler) -> (Vec<u64>, usize, bool) {
    let step = next(s);
    s.commit_step_fast(&step, &vec![10; step.seqs.len()]);
    let decode = step.input.is_pure_decode;
    s.observe_step_timing(decode, if decode { 30_000 } else { 900_000 });
    let ids = step.seqs.iter().map(|m| m.seq_id).collect();
    (ids, step.input.num_tokens as usize, decode)
}

fn read(s: &ContinuousScheduler, id: u64) -> Option<usize> {
    let seq = s.running.iter().find(|q| q.req.id == id)?;
    Some(seq.prompt_processed)
}

#[test]
fn malformed_values_are_errors_and_every_default_is_off() {
    assert_eq!(parse_short_first(None), Ok(0));
    assert_eq!(parse_short_first(Some("4096")), Ok(4096));
    assert!(parse_short_first(Some("100")).is_err() && parse_short_first(Some("4k")).is_err());
    assert_eq!(parse_decode_share(Some(" 25 ")), Ok(25));
    assert!(parse_decode_share(Some("76")).is_err() && parse_decode_share(Some("-1")).is_err());
    assert_eq!(parse_on_off("X", Some("0")), Ok(0));
    assert_eq!(parse_on_off("X", Some("1")), Ok(1));
    assert!(parse_on_off("X", Some("on")).is_err());
    let s = sched(1_000, 5);
    assert!(s.prefill_short_first == 0 && !s.prefill_one_prompt);
    assert!(s.short_first_prefill_order().is_none());
}

#[test]
fn a_flood_of_short_prompts_delays_a_long_one_by_its_own_length_at_most() {
    for (own, limit) in [(20_000, 20_000), (5_000, 8_192)] {
        assert_eq!(overtake_limit(own, 4_096), limit);
        let mut s = sched(40_000, 5).with_prefill_short_first(4_096);
        s.enqueue(req(1, 0, own, 2).0);
        run(&mut s);
        let (mut id, mut other, mut shorts_done) = (2, 0usize, 0);
        while read(&s, 1).is_some_and(|r| r < own) {
            while s.running_count() + s.waiting_count() < 5 {
                s.enqueue(req(id, 0, 3_000, 1).0);
                id += 1;
            }
            let before = read(&s, 1).unwrap();
            let (_, rows, decode) = run(&mut s);
            // Room that is left in the long prompt's own steps delays nobody.
            if !decode && read(&s, 1) == Some(before) {
                other += rows;
                shorts_done += 1;
            }
            assert!(other <= limit + 512, "{own}: overtaken by {other}");
        }
        assert!(
            other > limit - 1_024,
            "{own}: the flood was real: {other} in {shorts_done} steps"
        );
    }
}

/// DCP: a prompt that is still on the fast path is not interrupted; one that is off it is.
#[test]
fn a_short_prompt_waits_for_the_dcp_fast_path_only() {
    for (fast_rows, first) in [(17_440, 1), (0, 2)] {
        let kv = PagedKvPool::new(40_000, 16, true).with_dcp_size(4);
        let mut s = ContinuousScheduler::new(kv, 5, 5, 512, 65_536, true, 0, 0, vec![63])
            .with_prompt_skip_keep(None)
            .with_prefill_short_first(4_096)
            .with_prefill_fast_rows(fast_rows);
        s.enqueue(req(1, 0, 10_000, 1).0);
        run(&mut s);
        s.enqueue(req(2, 0, 600, 1).0);
        run(&mut s);
        let mut done = Vec::new();
        while done.is_empty() {
            let step = next(&mut s);
            done.extend(
                step.seqs
                    .iter()
                    .filter(|m| m.produces_output)
                    .map(|m| m.seq_id),
            );
            s.commit_step_fast(&step, &vec![10; step.seqs.len()]);
        }
        assert_eq!(done[0], first, "fast rows {fast_rows}");
    }
}

#[test]
fn a_pushed_out_long_prompt_keeps_its_count_and_a_finished_one_leaves_none() {
    let mut s = sched(40_000, 5).with_prefill_short_first(4_096);
    s.enqueue(req(1, 0, 20_000, 1).0);
    run(&mut s);
    s.enqueue(req(2, 0, 2_000, 1).0);
    run(&mut s);
    assert_eq!(s.prefill_overtaken.get(&1), Some(&512));
    let idx = s.running.iter().position(|q| q.req.id == 1).unwrap();
    s.preempt_running_at(idx);
    run(&mut s);
    assert!(s.prefill_overtaken[&1] >= 512, "back in, same count");
    while s.has_work() {
        run(&mut s);
    }
    s.enqueue(req(3, 0, 600, 1).0);
    run(&mut s);
    assert!(s.prefill_overtaken.is_empty());
}

#[test]
fn decode_share_follows_the_measured_times_and_ends_with_the_writers() {
    let mut s = sched(40_000, 5).with_prefill_decode_share(25);
    let (w, stop) = req(1, 0, 600, 1_000);
    s.enqueue(w);
    while read(&s, 1) != Some(600) {
        run(&mut s);
    }
    s.enqueue(req(2, 0, 9_000, 1).0);
    assert!(!run(&mut s).2, "a new prompt starts at once");
    // 900 ms of reading at 25 % = 300 ms owed = 10 steps of 30 ms.
    for _ in 0..3 {
        let n = (0..).take_while(|_| run(&mut s).2).count();
        assert_eq!(n, 10);
    }
    assert!(run(&mut s).2);
    stop.cancel();
    while s.has_work() {
        assert!(!run(&mut s).2, "nobody writes: nothing is owed");
    }
    // A short prompt keeps the engine's rule.
    s.enqueue(req(3, 0, 600, 1_000).0);
    while read(&s, 3) != Some(600) {
        run(&mut s);
    }
    s.enqueue(req(4, 0, 4_000, 1).0);
    run(&mut s);
    assert!(run(&mut s).2 && !run(&mut s).2);
}

#[test]
fn one_prompt_per_step_leaves_the_room_empty() {
    // The last 8 tokens after the final block boundary (592) are a step of their own.
    for (on, prompts, rows) in [(false, 2, 512), (true, 1, 80)] {
        let mut s = sched(4_000, 5).with_prefill_one_prompt(on);
        s.enqueue(req(1, 0, 600, 1).0);
        s.enqueue(req(2, 0, 700, 1).0);
        run(&mut s);
        let (ids, n, _) = run(&mut s);
        assert_eq!((ids.len(), n), (prompts, rows), "one prompt: {on}");
        while s.has_work() {
            let step = next(&mut s);
            assert!(!on || step.input.is_pure_decode || step.seqs.len() == 1);
            s.commit_step_fast(&step, &vec![10; step.seqs.len()]);
        }
    }
}

#[test]
fn switches_do_nothing_on_pipeline_stages() {
    let mut s = sched(40_000, 5)
        .with_prefill_short_first(4_096)
        .with_prefill_decode_share(25)
        .with_prefill_one_prompt(true)
        .with_pp_stages(4);
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    run(&mut s);
    assert!(s.running_count() == 2);
    assert!(s.short_first_prefill_order().is_none() && !s.prefill_step_closed(1));
}
