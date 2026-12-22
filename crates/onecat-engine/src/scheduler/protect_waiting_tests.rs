// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29 — tests of `ONECAT_PREFIX_PROTECT_WAITING` (protect_waiting.rs), CPU only.

use onecat_kv::PagedKvPool;
use tokio::sync::mpsc::UnboundedReceiver;

use super::super::spec_solo_tests::{dummy_tokenizer, req};
use super::super::{ContinuousScheduler, ScheduledWork};
use crate::request::TokenOutput;

const EOS: i32 = 127;

/// One row, prefix reuse on, a pool of `blocks` blocks of 16 tokens.
fn sched(blocks: usize, protect: bool) -> ContinuousScheduler {
    ContinuousScheduler::new(
        PagedKvPool::new(blocks, 16, true),
        4,
        1,
        4_096,
        65_536,
        true,
        0,
        1,
        vec![EOS],
    )
    .with_protect_waiting(protect)
}

/// Runs until `rx`'s request ended; returns its tokens and the cached tokens it reported.
fn run(s: &mut ContinuousScheduler, rx: &mut UnboundedReceiver<TokenOutput>) -> (Vec<i32>, usize) {
    let tok = dummy_tokenizer();
    let (mut out, mut cached) = (Vec::new(), 0);
    for _ in 0..100_000 {
        if let Some(ScheduledWork::Standard(st)) = s.schedule_next() {
            s.commit_step(&st, &vec![10; st.seqs.len()], &tok);
        }
        while let Ok(t) = rx.try_recv() {
            cached = cached.max(t.cached_tokens);
            if t.token_id >= 0 {
                out.push(t.token_id);
            }
            if t.finish_reason.is_some() {
                return (out, cached);
            }
        }
    }
    panic!("request did not end");
}

/// Chat A ends, then sub-agent C ends (C is the newer history). Chat B (6,000 tokens, read in two chunks of
/// the one row) starts; A's next turn arrives after B's first chunk and waits. B's second chunk and its tokens
/// need ~150 blocks more than are unused. Off: A's history is the oldest and goes first, A reads ~2,400 tokens
/// again. On: A stays, C goes.
fn queued_turn_cached(protect: bool) -> (usize, usize) {
    let mut s = sched(768, protect);
    let (a, mut ra) = req(1, 4_000, 8);
    s.enqueue(a);
    let (a_out, _) = run(&mut s, &mut ra);
    let (c, mut rc) = req(3, 4_000, 8);
    s.enqueue(c);
    run(&mut s, &mut rc);
    let (b, mut rb) = req(2, 6_000, 512);
    let (mut a2, mut ra2) = req(4, 0, 4);
    let (a1, _) = req(1, 4_000, 8);
    a2.prompt_tokens = a1.prompt_tokens;
    a2.prompt_tokens.extend(&a_out);
    a2.prompt_tokens.extend((0..64).map(|i| i % 50 + 1));
    let history = a2.prompt_tokens.len() - 64;
    s.enqueue(b);
    let tok = dummy_tokenizer();
    if let Some(ScheduledWork::Standard(st)) = s.schedule_next() {
        s.commit_step(&st, &vec![10; st.seqs.len()], &tok);
    }
    s.enqueue(a2);
    run(&mut s, &mut rb);
    let (_, cached) = run(&mut s, &mut ra2);
    (cached, history)
}

#[test]
fn a_queued_chat_keeps_its_history_when_protected() {
    let (off, history) = queued_turn_cached(false);
    let (on, _) = queued_turn_cached(true);
    assert!(
        off + 1_000 < history,
        "off: the queued chat loses history ({off} of {history} cached)"
    );
    assert!(on >= history - 16, "on: {on} of {history} cached");
}

#[test]
fn the_switch_parses_strictly() {
    use super::super::prefill_order::parse_on_off;
    let p = |v| parse_on_off(super::ENV_PROTECT_WAITING, v);
    assert_eq!(p(None), Ok(0));
    assert_eq!(p(Some("1")), Ok(1));
    assert_eq!(p(Some(" 0 ")), Ok(0));
    assert!(p(Some("on")).is_err() && p(Some("2")).is_err());
}

/// Two chats wait: X (front of the queue, the older history) and Y (back). A new sequence then needs more
/// blocks than are unused, so some cached history goes. Returns the blocks X and Y still have resident.
fn front_and_back_resident(protect: bool) -> (usize, usize) {
    let mut s = sched(768, protect);
    let chat = |s: &mut ContinuousScheduler, id| {
        let (q, mut rx) = req(id, 4_000, 8);
        let mut p = q.prompt_tokens.clone();
        s.enqueue(q);
        p.extend(run(s, &mut rx).0);
        p.extend((0..64).map(|i| i % 50 + 1));
        p
    };
    let (x, y) = (chat(&mut s, 1), chat(&mut s, 2));
    for (id, p) in [(11, &x), (12, &y)] {
        let (mut q, _) = req(id, 0, 4);
        q.prompt_tokens = p.clone();
        s.enqueue(q);
    }
    s.protect_waiting_prefixes();
    let unused = s.kv_pool.free_blocks() - s.kv_pool.radix_evictable_blocks();
    let n = (unused + 120) * 16;
    let tokens: Vec<i32> = (0..n).map(|i| (i % 97 + 1) as i32).collect();
    s.kv_pool.register_sequence(99, &tokens, false).unwrap();
    s.kv_pool.append_slots(99, n).unwrap();
    let res = |p: &Vec<i32>| s.peek_resident_hashes(p, &[], 0).len();
    (res(&x), res(&y))
}

#[test]
fn the_request_admitted_next_is_the_last_to_lose_its_history() {
    let (x_off, y_off) = front_and_back_resident(false);
    let (x_on, y_on) = front_and_back_resident(true);
    // Off: X is the older history and goes first. On: the queue's front is marked last, Y goes.
    assert!(x_off < y_off, "off: front {x_off} back {y_off}");
    assert!(x_on > y_on && x_on >= 250, "on: front {x_on} back {y_on}");
}
