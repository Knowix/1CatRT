// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — scheduler tests of the drafter loan (`ONECAT_DSV41_SPEC_LEND`), CPU only: an
// engine loop is simulated with a fake clock; a hand-over completes at once (the ranks' part is the lab unit's).

use std::time::{Duration, Instant};

use onecat_kv::{PagedKvPool, PoolLoanState};
use onecat_models::{AgreedLoan, LoanKeep, LoanTo};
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
        keep: LoanKeep::from_secs(keep_s),
        epoch: 0,
        to: LoanTo::Drafter,
    }
}

/// DSV41-like scheduler with solo drafting (`lean`), prefill chunk 4,096, and the loan as given.
fn sched(keep_s: Option<Option<u64>>) -> ContinuousScheduler {
    sched_with(keep_s, false)
}

/// As served: prefix reuse on, so a chat's next turn matches its cached history.
fn sched_reuse(keep_s: Option<Option<u64>>) -> ContinuousScheduler {
    sched_with(keep_s, true)
}

fn sched_with(keep_s: Option<Option<u64>>, reuse: bool) -> ContinuousScheduler {
    sched_loan(keep_s.map(loan), reuse)
}

fn sched_loan(agreed: Option<AgreedLoan>, reuse: bool) -> ContinuousScheduler {
    let conc = 5;
    let kv = PagedKvPool::new(BLOCKS, 16, true);
    ContinuousScheduler::new(
        kv,
        conc + 2 + conc * (K + 1),
        conc,
        4_096,
        262_144,
        reuse,
        K,
        1,
        vec![EOS],
    )
    .with_model_family(ModelFamily::DeepseekV41)
    .with_spec_dynamic(false)
    .with_spec_solo(lean(262_144))
    .with_drafter_loan(agreed)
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
        let (epoch, to, _moves) = s.drafter_loan_begin().unwrap().unwrap();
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
fn a_long_prompt_takes_the_memory_back_then_the_first_chat_drafts_again() {
    // Risks 1, 4 (pool side), 9: reclaim before the prompt would need the tail; plain steps while the pool holds
    // it; lend-back once the long chat's history is old (keep 1 s), then chat 1 drafts again in the same answer.
    // (CP-73 F-j: the long chat itself drafts again only in its next turn; see
    // `a_chat_on_lent_ids_drafts_its_next_turn_after_the_move`.)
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

/// A request of chat `id` with exactly `tokens` as its prompt.
fn turn_req(
    id: u64,
    tokens: Vec<i32>,
    max_tokens: usize,
) -> (
    crate::request::GenerateRequest,
    tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (mut r, rx) = req(id, 0, max_tokens);
    r.prompt_tokens = tokens;
    (r, rx)
}

fn chat_tokens(chat: u64, from: usize, n: usize) -> Vec<i32> {
    (from..from + n)
        .map(|i| ((chat as usize * 31 + i * 7 + i / 97) % 90) as i32 + 1)
        .collect()
}

/// Runs passes every `PASS` until request `id` has ended; returns its generated tokens, the labels and `now`.
fn run_until_done(
    s: &mut ContinuousScheduler,
    tok: &Tokenizer,
    mut now: Instant,
    rx: &mut tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>,
    hand: &mut Vec<(Instant, LoanTo)>,
) -> (Vec<i32>, Vec<String>, usize, Instant) {
    let (mut out, mut labels, mut cached) = (Vec::new(), Vec::new(), 0usize);
    for _ in 0..200_000 {
        now += PASS;
        let (label, done) = pass(s, tok, now);
        hand.extend(done.map(|d| (now, d)));
        labels.push(label);
        let mut fin = false;
        while let Ok(t) = rx.try_recv() {
            cached = cached.max(t.cached_tokens);
            if t.token_id >= 0 {
                out.push(t.token_id);
            }
            fin |= t.finish_reason.is_some();
        }
        if fin {
            return (out, labels, cached, now);
        }
    }
    panic!("request did not end");
}

fn idle(
    s: &mut ContinuousScheduler,
    tok: &Tokenizer,
    mut now: Instant,
    d: Duration,
    hand: &mut Vec<(Instant, LoanTo)>,
) -> Instant {
    let end = now + d;
    while now < end {
        now += PASS * 4;
        let (_, done) = pass(s, tok, now);
        hand.extend(done.map(|x| (now, x)));
    }
    now
}

/// CP-73 F-c: a second long prompt behind a running long prefill is admitted at once (need counts the running
/// prefill to its end, as admission does), not late in the first prompt's reading.
#[test]
fn a_second_long_prompt_is_admitted_without_waiting_for_the_first() {
    let tok = dummy_tokenizer();
    let mut s = sched(Some(Some(1_800)));
    let t0 = Instant::now();
    let (a, _ra) = turn_req(1, chat_tokens(1, 0, 150_000), 40);
    s.enqueue(a);
    let mut keep = Vec::new();
    let (mut admitted, mut reclaim) = (None, None);
    for i in 0..200u32 {
        if i == 2 {
            let (b, rb) = turn_req(2, chat_tokens(2, 0, 100_000), 4);
            keep.push(rb);
            s.enqueue(b);
        }
        let (_, done) = pass(&mut s, &tok, t0 + PASS * (i + 1));
        if done == Some(LoanTo::Pool) {
            reclaim.get_or_insert(i);
        }
        if admitted.is_none() && s.running.iter().any(|x| x.req.id == 2) {
            admitted = Some(i);
        }
    }
    assert!(reclaim.is_some_and(|r| r <= 3), "reclaim at {reclaim:?}");
    assert!(
        admitted.is_some_and(|a| a <= 3),
        "B admitted at pass {admitted:?} (the first head: 19)"
    );
}

/// CP-73 C-8 / F-i: one chat of twelve turns fills the pool past the lent range; idle longer than the keep time,
/// its history is old (every turn, not only the last), so the memory goes back and a short chat drafts.
#[test]
fn a_multi_turn_chat_idle_past_keep_gives_the_memory_back() {
    for reuse in [false, true] {
        multi_turn_idle_past_keep(reuse);
    }
}

fn multi_turn_idle_past_keep(reuse: bool) {
    let tok = dummy_tokenizer();
    let keep = 120u64;
    let mut s = sched_with(Some(Some(keep)), reuse);
    let mut now = Instant::now();
    let mut hand = Vec::new();
    let mut tokens = Vec::new();
    for t in 0..12u64 {
        tokens.extend(chat_tokens(1, tokens.len(), 18_000));
        let (r, mut rx) = turn_req(10 + t, tokens.clone(), 30);
        s.enqueue(r);
        let (out, _, _, n) = run_until_done(&mut s, &tok, now, &mut rx, &mut hand);
        tokens.extend(out);
        now = n;
    }
    assert!(
        hand.iter().any(|&(_, d)| d == LoanTo::Pool),
        "the chat took the memory back"
    );
    assert!(
        s.kv_pool.loan_tail_usage().1 > 0,
        "its history sits in lent ids"
    );
    now = idle(&mut s, &tok, now, Duration::from_secs(keep + 30), &mut hand);
    let (y, mut ry) = turn_req(99, chat_tokens(9, 0, 500), 300);
    s.enqueue(y);
    let (_, labels, _, _) = run_until_done(&mut s, &tok, now, &mut ry, &mut hand);
    assert_eq!(hand.last().map(|h| h.1), Some(LoanTo::Drafter), "{hand:?}");
    let rounds = labels.iter().filter(|l| l.starts_with('R')).count();
    assert!(rounds > 10, "the short chat drafts: {rounds} rounds");
}

/// CP-73 F-i / F-j: a young chat whose history sits on lent ids keeps all of it: at the lend-back its lent blocks
/// are moved down (an old chat's history makes the room), and its next turn re-reads nothing and drafts.
#[test]
fn a_chat_on_lent_ids_drafts_its_next_turn_after_the_move() {
    let tok = dummy_tokenizer();
    let keep = 60u64;
    let mut s = sched_reuse(Some(Some(keep)));
    let mut now = Instant::now();
    let mut hand = Vec::new();
    // Chat 0: 112,000 tokens (7,000 blocks), then idle 100 s: old.
    let (a, mut ra) = turn_req(1, chat_tokens(1, 0, 112_000), 2);
    s.enqueue(a);
    now = run_until_done(&mut s, &tok, now, &mut ra, &mut hand).3;
    now = idle(&mut s, &tok, now, Duration::from_secs(100), &mut hand);
    assert!(hand.is_empty());
    // Old history is room, so chat 0 is made young again by a turn that reuses it; then chat 3 does not fit.
    let (a2, mut ra2) = turn_req(2, chat_tokens(1, 0, 112_000 + 40), 2);
    s.enqueue(a2);
    now = run_until_done(&mut s, &tok, now, &mut ra2, &mut hand).3;
    let x_tokens = chat_tokens(3, 0, 112_000);
    let (x, mut rx) = turn_req(3, x_tokens.clone(), 2);
    s.enqueue(x);
    let (out, _, _, n) = run_until_done(&mut s, &tok, now, &mut rx, &mut hand);
    now = n;
    assert_eq!(
        hand.iter().filter(|h| h.1 == LoanTo::Pool).count(),
        1,
        "{hand:?}"
    );
    let on_lent = s.kv_pool.loan_tail_usage().1;
    assert!(on_lent > 500, "chat 3's history sits on {on_lent} lent ids");
    // keep 60 s: chat 0/2's history (used just before chat 3) turns old before chat 3's does.
    let before = hand.len();
    for _ in 0..2_000 {
        now = idle(&mut s, &tok, now, Duration::from_secs(1), &mut hand);
        if hand.len() > before {
            break;
        }
    }
    assert_eq!(
        hand.last().map(|h| h.1),
        Some(LoanTo::Drafter),
        "lent back: {hand:?}"
    );
    assert_eq!(s.kv_pool.loan_tail_usage(), (0, 0));
    let mut next = x_tokens;
    next.extend(out);
    next.extend(chat_tokens(3, 200_000, 50));
    let full = (next.len() - 50) / 16 * 16;
    let (x2, mut rx2) = turn_req(4, next, 200);
    s.enqueue(x2);
    let (_, labels, cached, _) = run_until_done(&mut s, &tok, now, &mut rx2, &mut hand);
    assert!(
        cached + 16 >= full.min(112_000),
        "chat 3's next turn re-reads nothing: {cached} cached of {full}"
    );
    let rounds = labels.iter().filter(|l| l.starts_with('R')).count();
    assert!(rounds > 10, "chat 3's next turn drafts: {rounds} rounds");
    assert_eq!(
        hand.last().map(|h| h.1),
        Some(LoanTo::Drafter),
        "no take-back for the next turn"
    );
}

/// A chat's next turn finds its history cached: the waiting prompt counts only its uncached part, so a turn of a
/// chat that fits beside the drafter takes nothing back.
#[test]
fn a_next_turn_counts_only_its_uncached_part() {
    let tok = dummy_tokenizer();
    let mut s = sched_reuse(Some(Some(1_800)));
    let mut now = Instant::now();
    let mut hand = Vec::new();
    // 10,625 blocks of history (170,000 tokens): with the 2,048-block margin it fits beside the drafter.
    let first = chat_tokens(1, 0, 170_000);
    let (a, mut ra) = turn_req(1, first.clone(), 30);
    s.enqueue(a);
    let (out, _, _, n) = run_until_done(&mut s, &tok, now, &mut ra, &mut hand);
    now = n;
    assert!(hand.is_empty(), "the first turn fits: {hand:?}");
    let mut next = first;
    next.extend(out);
    next.extend(chat_tokens(1, 300_000, 400));
    let (b, mut rb) = turn_req(2, next, 200);
    s.enqueue(b);
    let (_, labels, cached, _) = run_until_done(&mut s, &tok, now, &mut rb, &mut hand);
    assert!(
        hand.is_empty(),
        "no take-back for a mostly cached next turn: {hand:?}"
    );
    assert!(cached >= 169_000, "{cached}");
    assert!(labels.iter().filter(|l| l.starts_with('R')).count() > 10);
}

/// `auto`: idle wall time does not age a finished chat's history; drafting time a lone chat loses does. A
/// one-shot 224K chat (~14,000 blocks, read again in ~279 s at 803 tok/s) is given up once short chats alone
/// have lost half that (~139 s): ~14,500 plain tokens at ~0.0096 s lost per token, then the next one drafts.
#[test]
fn auto_gives_history_up_once_the_lost_drafting_time_pays_its_re_read() {
    let tok = dummy_tokenizer();
    let mut l = loan(None);
    l.keep = LoanKeep::Auto { fallback_s: 300 };
    let mut s = sched_loan(Some(l), true);
    let mut now = Instant::now();
    let mut hand = Vec::new();
    let (a, mut ra) = turn_req(1, chat_tokens(1, 0, 224_000), 20);
    s.enqueue(a);
    now = run_until_done(&mut s, &tok, now, &mut ra, &mut hand).3;
    assert_eq!(hand.last().map(|h| h.1), Some(LoanTo::Pool), "{hand:?}");
    assert!(
        s.kv_pool.loan_tail_usage().1 > 0,
        "its history sits in lent ids"
    );
    now = idle(&mut s, &tok, now, Duration::from_secs(2_000), &mut hand);
    assert_eq!(
        hand.last().map(|h| h.1),
        Some(LoanTo::Pool),
        "no wall-clock age"
    );
    let b0 = s.drafter_loan_benefit_s();
    // Short chats one after another (512 tokens each, alone): plain until the hand-over, then drafting.
    let (mut plain, mut drafted) = (0usize, 0usize);
    for c in 0..60u64 {
        let (y, mut ry) = turn_req(100 + c, chat_tokens(100 + c, 0, 500), 512);
        s.enqueue(y);
        let (_, labels, _, n) = run_until_done(&mut s, &tok, now, &mut ry, &mut hand);
        now = n;
        for l in &labels {
            match l.as_bytes().first() {
                Some(b'R') => drafted += 1,
                Some(b'D') if drafted == 0 => plain += 1,
                _ => {}
            }
        }
        if drafted > 0 {
            break;
        }
        // A second between turns: the lend-back cannot come while a chat runs on lent ids (its new blocks take
        // free lent ids first), so it waits for a gap.
        now = idle(&mut s, &tok, now, Duration::from_secs(1), &mut hand);
    }
    assert_eq!(hand.last().map(|h| h.1), Some(LoanTo::Drafter), "{hand:?}");
    assert!(
        (13_500..16_500).contains(&plain),
        "plain tokens before the lend-back: {plain}"
    );
    let b = s.drafter_loan_benefit_s() - b0;
    assert!((139.0..160.0).contains(&b), "benefit {b}");
}
