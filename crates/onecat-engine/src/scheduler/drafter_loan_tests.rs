// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — scheduler tests of the drafter loan (`ONECAT_DSV41_SPEC_LEND`), CPU only: an
// engine loop is simulated with a fake clock; a hand-over completes at once (the ranks' part is the lab unit's).

use std::time::{Duration, Instant};

use onecat_kv::{PagedKvPool, PoolLoanState};
use onecat_models::{AgreedLoan, LoanTo};
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;

use super::drafter_loan::{LOAN_BAND_BLOCKS, LOAN_DWELL, LOAN_MARGIN_BLOCKS};
use super::spec_solo_tests::{dummy_tokenizer, lean, req};
use super::{ContinuousScheduler, ScheduledWork};

const K: usize = 4;
const EOS: i32 = 127;
const BLOCKS: usize = 16_384;
const LENT: usize = 3_000;
const PASS: Duration = Duration::from_millis(50);

fn loan(keep_s: Option<u64>) -> AgreedLoan {
    AgreedLoan {
        lo: BLOCKS - LENT,
        keep_s,
        epoch: 0,
        to: LoanTo::Drafter,
    }
}

/// DSV41-like scheduler with solo drafting (`lean`), prefill chunk 4,096, and the loan as given.
fn sched(keep_s: Option<Option<u64>>) -> ContinuousScheduler {
    let conc = 5;
    let kv = PagedKvPool::new(BLOCKS, 16, true);
    ContinuousScheduler::new(
        kv,
        conc + 2 + conc * (K + 1),
        conc,
        4_096,
        262_144,
        false,
        K,
        1,
        vec![EOS],
    )
    .with_model_family(ModelFamily::DeepseekV41)
    .with_spec_dynamic(false)
    .with_spec_solo(lean(262_144))
    .with_drafter_loan(keep_s.map(loan))
    .unwrap()
}

fn step(s: &mut ContinuousScheduler, tok: &Tokenizer) -> String {
    match s.schedule_next() {
        Some(ScheduledWork::Standard(st)) => {
            let ids: Vec<String> = st.seqs.iter().map(|m| m.seq_id.to_string()).collect();
            let kind = if st.input.is_pure_decode { "D" } else { "P" };
            s.commit_step(&st, &vec![10; st.seqs.len()], tok);
            format!("{kind} {}", ids.join(","))
        }
        Some(ScheduledWork::MtpRound(r)) => {
            let b = r.seq_ids.len();
            let ids: Vec<String> = r.seq_ids.iter().map(u64::to_string).collect();
            s.commit_mtp_round(&r, &vec![20; b * K], &vec![20; b * (K + 1)], Some(b), tok);
            format!("R {}", ids.join(","))
        }
        None => "-".to_string(),
    }
}

/// One loop pass: the safe point (a due hand-over completes), then one work item. Checks that no lent id is
/// handed out while the drafter holds them.
fn pass(s: &mut ContinuousScheduler, tok: &Tokenizer, now: Instant) -> (String, Option<LoanTo>) {
    let mut done = None;
    if s.drafter_loan_due(now) {
        let (epoch, to) = s.drafter_loan_begin().unwrap().unwrap();
        s.drafter_loan_done(epoch, to, now).unwrap();
        done = Some(to);
    }
    let label = step(s, tok);
    if s.kv_pool.loan_state() == Some(PoolLoanState::Drafter) {
        assert_eq!(
            s.kv_pool.loan_tail_usage(),
            (0, 0),
            "lent id in use while lent"
        );
        assert!(!label.starts_with('R') || s.drafting_allowed());
    } else {
        assert!(
            !label.starts_with('R'),
            "a round while the pool holds the drafter's memory"
        );
    }
    (label, done)
}

#[test]
fn off_changes_nothing() {
    // Risk 10 / byte-for-byte off path: the same trace with the loan points called or not.
    let tok = dummy_tokenizer();
    let mut traces = Vec::new();
    for call in [false, true] {
        let mut s = sched(None);
        let t0 = Instant::now();
        let (a, _ra) = req(1, 40, 60);
        s.enqueue(a);
        let mut t = Vec::new();
        let mut keep_rx = Vec::new();
        for i in 0..60u32 {
            if i == 5 {
                let (b, rb) = req(2, 9_000, 8);
                keep_rx.push(rb);
                s.enqueue(b);
            }
            if call {
                assert!(!s.drafter_loan_due(t0 + PASS * i));
                assert!(s.drafter_loan_begin().unwrap().is_none());
            }
            t.push(step(&mut s, &tok));
        }
        assert!(s.drafter_loan().is_none());
        traces.push(t);
    }
    assert_eq!(traces[0], traces[1]);
    assert!(traces[0].iter().any(|x| x == "R 1"));
}

#[test]
fn one_chat_drafts_with_the_memory_lent() {
    // Risk 1: rounds run while lent; no lent id is ever handed out (checked in `pass`).
    let tok = dummy_tokenizer();
    let mut s = sched(Some(Some(1_800)));
    assert_eq!(s.kv_blocks_free(), BLOCKS - LENT);
    let (a, _ra) = req(1, 200, 300);
    s.enqueue(a);
    let t0 = Instant::now();
    let labels: Vec<String> = (0..40u32)
        .map(|i| pass(&mut s, &tok, t0 + PASS * i).0)
        .collect();
    assert_eq!(labels[0], "P 1");
    assert!(labels[1..].iter().all(|x| x == "R 1"), "{labels:?}");
    assert_eq!(s.drafter_loan().unwrap().epoch, 0);
}

#[test]
fn a_long_prompt_takes_the_memory_back_then_drafting_resumes() {
    // Risks 1, 4 (pool side), 9: reclaim before the prompt would need the tail; plain steps while the pool holds
    // it; lend-back once the tail is clear, then rounds again in the same answer.
    let tok = dummy_tokenizer();
    let mut s = sched(Some(Some(1)));
    let (a, _ra) = req(1, 200, 100_000);
    s.enqueue(a);
    let t0 = Instant::now();
    let mut now = t0;
    for _ in 0..5 {
        now += PASS;
        pass(&mut s, &tok, now);
    }
    // 224,000 tokens = 14,000 blocks: more than the 13,384 the pool has without the drafter's memory.
    let (b, _rb) = req(2, 224_000, 2);
    s.enqueue(b);
    now += PASS;
    let (_, done) = pass(&mut s, &tok, now);
    assert_eq!(done, Some(LoanTo::Pool), "reclaim at the first safe point");
    let mut used_tail = false;
    let mut back_at = None;
    for _ in 0..4_000 {
        now += PASS;
        let (label, done) = pass(&mut s, &tok, now);
        used_tail |= s.kv_pool.loan_tail_usage().0 > 0;
        if done == Some(LoanTo::Drafter) {
            back_at = Some(now);
        }
        if back_at.is_some() && label == "R 1" {
            break;
        }
    }
    assert!(used_tail, "the long prompt used the reclaimed ids");
    let back = back_at.expect("lend-back after the long chat ended");
    assert!(back.duration_since(t0) >= LOAN_DWELL);
    assert_eq!(s.kv_pool.loan_state(), Some(PoolLoanState::Drafter));
    assert_eq!(s.drafter_loan().unwrap().epoch, 2);
}

#[test]
fn young_history_keeps_the_memory_in_the_pool() {
    // Option c (risk 9): history in the lent ids used less than `keep` ago wins over the drafter.
    let tok = dummy_tokenizer();
    let keep = 120u64;
    let mut s = sched(Some(Some(keep)));
    let (b, _rb) = req(2, 224_000, 2);
    s.enqueue(b);
    let t0 = Instant::now();
    let mut now = t0;
    let mut reclaimed = None;
    let mut back = None;
    let mut ended = None;
    for _ in 0..8_000 {
        now += PASS;
        let (_, done) = pass(&mut s, &tok, now);
        match done {
            Some(LoanTo::Pool) => reclaimed = Some(now),
            Some(LoanTo::Drafter) => {
                back = Some(now);
                break;
            }
            None => {}
        }
        if ended.is_none() && s.running_count() == 0 && reclaimed.is_some() {
            ended = Some(now);
            assert!(
                s.kv_pool.loan_tail_usage().1 > 0,
                "the chat's history is cached in lent ids"
            );
        }
    }
    let (ended, back) = (
        ended.unwrap(),
        back.expect("lend-back once the history is old"),
    );
    assert!(reclaimed.is_some());
    assert!(
        back.duration_since(ended) >= Duration::from_secs(keep),
        "lent back {:?} after the chat ended, keep {keep} s",
        back.duration_since(ended)
    );
    assert!(back.duration_since(ended) <= Duration::from_secs(keep + 3));
    assert_eq!(s.kv_pool.loan_tail_usage(), (0, 0));
}

#[test]
fn keep_inf_never_evicts_history_for_the_drafter() {
    let tok = dummy_tokenizer();
    let mut s = sched(Some(None));
    let (b, _rb) = req(2, 224_000, 2);
    s.enqueue(b);
    let t0 = Instant::now();
    let mut n = 0;
    for i in 0..6_000u32 {
        if pass(&mut s, &tok, t0 + PASS * i).1.is_some() {
            n += 1;
        }
    }
    assert_eq!(
        n, 1,
        "reclaimed once, never lent back while its history is cached"
    );
    assert_eq!(s.kv_pool.loan_state(), Some(PoolLoanState::Pool));
}

#[test]
fn an_oscillating_load_hands_over_at_most_twice_per_dwell() {
    // Risks 6 and 13: long prompts come and go every 4 s for 10 minutes; hand-overs stay rare and every
    // lend-back is at least 30 s after the reclaim before it.
    let tok = dummy_tokenizer();
    let mut s = sched(Some(Some(1)));
    let t0 = Instant::now();
    let mut now = t0;
    let mut keep_rx = Vec::new();
    let mut last_reclaim: Option<Instant> = None;
    let mut handovers = 0usize;
    let mut next_id = 10u64;
    let mut next_burst = t0;
    let end = t0 + Duration::from_secs(600);
    while now < end {
        now += PASS;
        if now >= next_burst {
            let (r, rx) = req(next_id, 192_000, 2);
            next_id += 1;
            keep_rx.push(rx);
            s.enqueue(r);
            next_burst = now + Duration::from_secs(4);
        }
        let (_, done) = pass(&mut s, &tok, now);
        match done {
            Some(LoanTo::Pool) => {
                handovers += 1;
                last_reclaim = Some(now);
            }
            Some(LoanTo::Drafter) => {
                handovers += 1;
                let since = now.duration_since(last_reclaim.expect("a reclaim first"));
                assert!(since >= LOAN_DWELL, "lent back {since:?} after a reclaim");
            }
            None => {}
        }
    }
    assert!(handovers >= 1);
    assert!(
        handovers <= 2 * (600 / 30) + 1,
        "{handovers} hand-overs in 600 s"
    );
}

#[test]
fn lend_back_waits_for_room_over_the_band() {
    // Hysteresis: the reclaim line is need + margin, the lend-back line need + margin + band. While the long chat
    // runs (well past the 30 s dwell) lending 3,000 blocks would leave less than margin + band free.
    const { assert!(LOAN_BAND_BLOCKS >= LOAN_MARGIN_BLOCKS) };
    let tok = dummy_tokenizer();
    let mut s = sched(Some(Some(1)));
    // 192,000 tokens = 12,000 blocks: needs the reclaim (13,384 free < 12,001 + 2,048).
    let (b, _rb) = req(2, 192_000, 4_000);
    s.enqueue(b);
    let t0 = Instant::now();
    let mut now = t0;
    let mut dones = Vec::new();
    let mut ran = Duration::ZERO;
    for _ in 0..3_000 {
        now += 4 * PASS;
        let (_, done) = pass(&mut s, &tok, now);
        dones.extend(done);
        if s.running_count() == 0 {
            break;
        }
        ran = now.duration_since(t0);
    }
    assert!(ran > 2 * LOAN_DWELL, "the chat ran {ran:?}");
    assert_eq!(dones, [LoanTo::Pool], "{dones:?}");
}

#[test]
fn hand_over_needs_a_due_decision() {
    let mut s = sched(Some(Some(1_800)));
    assert!(s.drafter_loan_begin().unwrap().is_none());
    assert!(
        s.drafter_loan_done(1, LoanTo::Pool, Instant::now())
            .is_err()
    );
    assert!(
        sched(None)
            .drafter_loan_done(1, LoanTo::Pool, Instant::now())
            .is_err()
    );
    // The loan needs solo drafting.
    let kv = PagedKvPool::new(BLOCKS, 16, true);
    let plain = ContinuousScheduler::new(kv, 40, 5, 4_096, 262_144, false, K, 1, vec![EOS]);
    assert!(plain.with_drafter_loan(Some(loan(Some(1)))).is_err());
}
