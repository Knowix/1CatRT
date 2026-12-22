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
    assert!(s.prefill_short_first == 0 && !s.prefill_one_prompt && !s.prefill_shared_wait);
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

fn wait_sched() -> ContinuousScheduler {
    sched(40_000, 5).with_prefill_shared_wait(true)
}

#[test]
fn the_second_chat_waits_then_restores_the_shared_beginning() {
    let mut s = wait_sched();
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    let mut rows = 0;
    while s.has_work() {
        rows += match run(&mut s) {
            (_, n, false) => n,
            _ => 0,
        };
        assert!(s.waiting_count() == 0 || read(&s, 1).is_some_and(|r| r <= 8_000));
    }
    assert_eq!(rows, 11_000 + 3_500);
    assert_eq!(s.prefix_cache_hit_tokens(), 8_000);
}

/// W13's case: with the layered skip on, five chats that arrive together read the beginning once. When the
/// skip's guard refuses the first chat's snapshot, because the others came too late, they share the second's.
#[test]
fn five_chats_with_one_beginning_read_it_once_with_the_layered_skip_on() {
    let rows = |shared: usize, own: usize, late: usize| {
        let mut s = wait_sched()
            .with_prompt_skip_keep(Some(0))
            .with_prompt_skip_layered(true);
        s.enqueue(req(1, shared, own, 1).0);
        for _ in 0..late {
            run(&mut s);
        }
        (2..6).for_each(|id| s.enqueue(req(id, shared, own, 1).0));
        let (mut n, mut waited) = (0, false);
        while s.has_work() {
            let (_, r, decode) = run(&mut s);
            n += if decode { 0 } else { r };
            waited |= !s.shared_waits.is_empty();
        }
        (n + late * 512, waited)
    };
    assert_eq!(rows(8_192, 64, 0), (8_192 + 5 * 64, true));
    assert_eq!(rows(2_048, 600, 0), (2_048 + 5 * 600, true));
    assert_eq!(rows(2_048, 600, 1), (2 * 2_048 + 5 * 600, true));
}

/// The same with rows left out of the exchanges (`ONECAT_DSV41_ROW_TAIL`): the chats read as few rows, and no snapshot
/// is taken where an earlier step left rows out.
#[test]
fn a_shared_beginning_is_exact_when_steps_leave_rows_out() {
    for (shared, own, late, rows) in [
        (8_192, 64, false, 8_192 + 5 * 64),
        (2_048, 600, false, 2_048 + 5 * 600),
        (2_048, 600, true, 2 * 2_048 + 5 * 600),
        // Here only the bound of ROW_TAIL refuses the late snapshot, not the one of the layered skip.
        (592, 64, true, 5 * 656),
        (912, 100, true, 5 * 1_012),
    ] {
        let mut s = wait_sched()
            .with_prompt_skip_keep(Some(0))
            .with_prompt_skip_layered(true)
            .with_prompt_row_tail(true);
        let (mut read, mut left_out, mut saved) = (0, 0, Vec::new());
        // Per chat, the first row whose state is exact after the steps so far.
        let mut exact: HashMap<u64, usize> = HashMap::new();
        s.enqueue(req(1, shared, own, 1).0);
        let mut first = late;
        if !late {
            (2..6).for_each(|id| s.enqueue(req(id, shared, own, 1).0));
        }
        while s.has_work() {
            let step = next(&mut s);
            if let Some(gap) = step.input.prompt_skip.state_gap {
                assert_eq!(step.seqs.len(), 1);
                let id = step.seqs[0].seq_id;
                exact.insert(id, step.input.seq_lens[0] as usize + gap as usize);
                left_out += 1;
            }
            for &(id, at, ..) in &step.pending_gdn_saves {
                let from = exact.get(&id).copied().unwrap_or(0);
                assert!(at >= from, "chat {id}: snapshot at {at}, exact from {from}");
                saved.push((id, at));
            }
            if !step.input.is_pure_decode {
                read += step.input.num_tokens as usize;
            }
            s.commit_step_fast(&step, &vec![10; step.seqs.len()]);
            if std::mem::take(&mut first) {
                (2..6).for_each(|id| s.enqueue(req(id, shared, own, 1).0));
            }
        }
        assert_eq!(read, rows, "{shared} shared, {own} own, late {late}");
        assert!(left_out > 0);
        assert_eq!(saved.contains(&(1, shared)), !late, "{saved:?}");
    }
}

#[test]
fn a_cancelled_reader_hands_the_beginning_to_the_next_chat() {
    let mut s = wait_sched();
    let (a, stop) = req(1, 8_000, 3_000, 1);
    s.enqueue(a);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    s.enqueue(req(3, 8_000, 4_000, 1).0);
    for _ in 0..4 {
        run(&mut s);
    }
    assert_eq!((s.running_count(), s.shared_waits.len()), (1, 2));
    stop.cancel();
    run(&mut s);
    // 2 reads now, 3 waits for 2.
    assert_eq!((s.running_count(), s.waiting_count()), (1, 1));
    assert!(s.waits_for_shared_beginning(3) && !s.waits_for_shared_beginning(2));
    let mut rows = 512;
    while s.has_work() {
        rows += run(&mut s).1;
    }
    assert_eq!(rows, 11_500 + 4_000);
}

#[test]
fn a_cancelled_waiter_leaves_nothing_behind() {
    let mut s = wait_sched();
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    let (b, stop) = req(2, 8_000, 3_500, 1);
    s.enqueue(b);
    run(&mut s);
    assert_eq!(s.shared_waits.len(), 1);
    stop.cancel();
    run(&mut s);
    assert!(s.shared_waits.is_empty() && s.waiting_count() == 0);
}

#[test]
fn a_pushed_out_reader_does_not_leave_the_waiter_stuck() {
    let mut s = wait_sched();
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    for _ in 0..4 {
        run(&mut s);
    }
    s.preempt_running_at(0);
    assert!(!s.waits_for_shared_beginning(2), "no reader, no wait");
    let mut rows = 0;
    while s.has_work() {
        rows += run(&mut s).1;
    }
    assert_eq!(
        rows,
        11_000 + 3_500,
        "one of them reads, the other restores"
    );
}

#[test]
fn no_wait_when_it_would_cost_time_or_save_little() {
    // Too little in common.
    let mut s = wait_sched();
    s.enqueue(req(1, 1_000, 3_000, 1).0);
    s.enqueue(req(2, 1_000, 3_000, 1).0);
    run(&mut s);
    assert!(s.shared_waits.is_empty() && s.running_count() == 2);
    // With switch A the short prompt goes before the long one, so waiting for the long one would cost time.
    for (short, waits) in [(4_096, 0), (0, 1)] {
        let mut s = wait_sched().with_prefill_short_first(short);
        s.enqueue(req(9, 0, 9_000, 1).0);
        run(&mut s);
        s.enqueue(req(1, 2_000, 30_000, 1).0);
        run(&mut s);
        s.enqueue(req(2, 2_000, 1_500, 1).0);
        run(&mut s);
        assert_eq!(s.shared_waits.len(), waits);
    }
    // The rows between the reader and the end were read without the upper layers: no snapshot possible.
    let mut s = wait_sched().with_prompt_skip_keep(Some(0));
    s.enqueue(req(1, 4_000, 20_000, 1).0);
    for _ in 0..4 {
        run(&mut s);
    }
    s.enqueue(req(2, 4_000, 3_000, 1).0);
    run(&mut s);
    assert!(s.shared_waits.is_empty() && s.running_count() == 2);
}

/// A prompt that came in while another one waited is read after it.
#[test]
fn a_waiting_chat_is_read_before_those_that_arrived_later() {
    let mut s = wait_sched();
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    run(&mut s);
    s.enqueue(req(3, 0, 9_000, 1).0);
    run(&mut s);
    assert!(read(&s, 3).is_some() && s.waits_for_shared_beginning(2));
    while s.waits_for_shared_beginning(2) {
        run(&mut s);
    }
    run(&mut s);
    let ids: Vec<u64> = s.running.iter().map(|q| q.req.id).collect();
    assert_eq!(ids, [1, 2, 3]);
}

#[test]
fn a_waiting_chat_keeps_its_place_among_the_running_ones() {
    let mut s = sched(40_000, 2).with_prefill_shared_wait(true);
    s.enqueue(req(1, 8_000, 3_000, 50).0);
    s.enqueue(req(2, 8_000, 3_500, 50).0);
    run(&mut s);
    s.enqueue(req(3, 0, 600, 50).0);
    run(&mut s);
    assert_eq!((s.running_count(), s.waiting_count()), (1, 2));
    while s.running_count() < 2 {
        run(&mut s);
    }
    assert!(read(&s, 2).is_some() && read(&s, 3).is_none());
}

#[test]
fn switches_do_nothing_on_pipeline_stages() {
    let mut s = wait_sched()
        .with_prefill_short_first(4_096)
        .with_prefill_decode_share(25)
        .with_prefill_one_prompt(true)
        .with_pp_stages(4);
    s.enqueue(req(1, 8_000, 3_000, 1).0);
    s.enqueue(req(2, 8_000, 3_500, 1).0);
    run(&mut s);
    assert!(s.shared_waits.is_empty() && s.running_count() == 2);
    assert!(s.short_first_prefill_order().is_none() && !s.prefill_step_closed(1));
}

/// Little KV, random arrivals, cancels, push-outs and aborted steps, every mix of switches, with and
/// without the host tier: every request that is not cancelled ends, and nothing is left over.
#[test]
fn random_cancels_and_push_outs_never_block_or_leak() {
    let (mut waits, mut pushed, mut aborted) = (0, 0u64, 0);
    for seed in 0..120u64 {
        let mut x = seed * 7_919 + 1;
        let mut rnd = move |n: u64| {
            x = x
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (x >> 33) % n
        };
        let mut s = sched([700, 1_200, 40_000][rnd(3) as usize], 5)
            .with_prefill_short_first([0, 1_024, 4_096][rnd(3) as usize])
            .with_prefill_decode_share([0, 25, 60][rnd(3) as usize])
            .with_prefill_one_prompt(rnd(2) == 1)
            .with_prefill_shared_wait(rnd(4) > 0)
            .with_prompt_skip_keep((rnd(2) == 1).then_some(0))
            .with_prompt_skip_layered(rnd(2) == 1)
            .with_prompt_row_tail(rnd(2) == 1);
        if rnd(3) == 0 {
            s = s.with_hicache(1 << 24, 1 << 14);
        }
        let free = s.kv_blocks_free();
        let mut live = HashMap::new();
        let mut gone = HashSet::new();
        let (mut id, mut steps) = (0u64, 0);
        while id < 12 || s.has_work() {
            if id < 12 && (rnd(6) == 0 || !s.has_work()) {
                id += 1;
                let shared = [0, 2_000, 5_000][rnd(3) as usize];
                let own = 100 + rnd(4_000) as usize;
                let (r, c) = req(id, shared, own, 1 + rnd(20) as usize);
                live.insert(id, c);
                s.enqueue(r);
            }
            if rnd(25) == 0 {
                let v = 1 + rnd(id);
                live[&v].cancel();
                gone.insert(v);
            }
            if rnd(40) == 0 && s.running_count() > 0 {
                let at = rnd(s.running_count() as u64) as usize;
                s.preempt_running_at(at);
                pushed += 1;
            }
            match s.schedule_next() {
                Some(ScheduledWork::Standard(step)) => {
                    if rnd(60) == 0 && !step.input.is_pure_decode {
                        for m in &step.seqs {
                            m.cancel.cancel();
                        }
                        s.commit_aborted_step(&step);
                        aborted += 1;
                    } else {
                        s.commit_step_fast(&step, &vec![10; step.seqs.len()]);
                        let d = step.input.is_pure_decode;
                        s.observe_step_timing(d, 1 + rnd(if d { 60_000 } else { 2_000_000 }));
                    }
                }
                Some(ScheduledWork::MtpRound(_)) => panic!("no drafting here"),
                None => {
                    s.reject_unadmittable_waiting();
                }
            }
            waits += usize::from(!s.shared_waits.is_empty());
            steps += 1;
            assert!(
                steps < 20_000,
                "seed {seed}: stuck with {} waiting",
                s.waiting_count()
            );
        }
        assert!(s.shared_waits.is_empty(), "seed {seed}");
        assert_eq!(s.free_gdn_slots.len(), 5, "seed {seed}: state slots");
        assert_eq!(s.kv_blocks_free(), free, "seed {seed}: KV blocks");
    }
    assert!(
        waits > 200 && pushed > 150 && aborted > 15,
        "{waits} {pushed} {aborted}"
    );
}
