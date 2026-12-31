// SPDX-License-Identifier: Apache-2.0
// Unit tests of order.rs: two synthetic hosts stand for the channels of layers 1 and 14.

use std::sync::{Arc, Condvar, Mutex};

use super::super::tests::{make_single_token_step, make_synthetic_host, read_ticket_bytes};
use super::super::{EngramPayload, EngramTicketState};
use super::*;

const LONG: Duration = Duration::from_secs(20);

fn chunk(tokens: usize, pos: i32) -> StepInput {
    let n = tokens as i32;
    let mut s = make_single_token_step(0, pos, 1);
    s.token_ids = (0..n).map(|i| (i * 7 + pos) % 16).collect();
    s.positions = (pos..pos + n).collect();
    s.slot_mapping = vec![0; tokens];
    s.seq_lens = vec![pos + n];
    s.query_start_loc = vec![0, n];
    s.num_tokens = n;
    s.max_q_len = n;
    s.max_kv_len = pos + n;
    s.is_pure_decode = false;
    s
}

fn pending() -> EngramTicket {
    Arc::new((Mutex::new(EngramTicketState::Pending), Condvar::new()))
}

fn resolve(t: &EngramTicket, st: EngramTicketState) {
    *t.0.lock().unwrap() = st;
    t.1.notify_all();
}

fn is_pending(t: &EngramTicket) -> bool {
    matches!(*t.0.lock().unwrap(), EngramTicketState::Pending)
}

fn after<'a>(
    host: &'a SharedEngramHost,
    ticket: &EngramTicket,
    max_wait: Duration,
) -> FetchAfter<'a> {
    FetchAfter {
        max_wait,
        ..FetchAfter::new(host, EngramTicket::clone(ticket))
    }
}

#[test]
fn flag_is_off_by_default_and_strict() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!parse_engram_l1_first(v).unwrap(), "{v:?}");
    }
    for v in [Some("1"), Some(" on")] {
        assert!(parse_engram_l1_first(v).unwrap(), "{v:?}");
    }
    assert!(parse_engram_l1_first(Some("yes")).is_err());
}

#[test]
fn only_prefill_chunks_are_ordered() {
    assert!(is_prefill_chunk(&chunk(512, 0)) && is_prefill_chunk(&chunk(33, 512)));
    assert!(!is_prefill_chunk(&chunk(32, 0)), "small step");
    let mut decode = chunk(64, 100);
    decode.is_pure_decode = true;
    assert!(!is_prefill_chunk(&decode));
}

/// The second fetch waits for the first one, then delivers the bytes of an unordered fetch, chunk by chunk
/// (history included), also when several ranks share the ticket.
#[test]
fn second_channel_waits_and_reads_the_same_bytes() {
    let (first, _a) = make_synthetic_host("order-first");
    let (on, _b) = make_synthetic_host("order-on");
    let (off, _c) = make_synthetic_host("order-off");
    for (n, pos) in [(100usize, 0i32), (64, 100), (33, 164)] {
        let step = chunk(n, pos);
        let gate = pending();
        let a = after(&first, &gate, LONG);
        let (t0, _) = on
            .start_fetch(0, 2, &step, n, true, false, Some(&a))
            .unwrap();
        let (t1, _) = on
            .start_fetch(1, 2, &step, n, true, false, Some(&a))
            .unwrap();
        assert!(Arc::ptr_eq(&t0, &t1), "one fetch per step");
        std::thread::sleep(Duration::from_millis(30));
        assert!(
            is_pending(&t0),
            "must not start before the first channel is done"
        );
        resolve(&gate, EngramTicketState::Ready(EngramPayload::Late));
        let want = off.start_fetch_for_step(0, 2, &step, n, false).unwrap();
        let _ = off.start_fetch_for_step(1, 2, &step, n, false).unwrap();
        assert_eq!(
            read_ticket_bytes(&t0),
            read_ticket_bytes(&want),
            "{n} rows at {pos}"
        );
    }
    assert_eq!(
        on.cache.lock().unwrap().histories,
        off.cache.lock().unwrap().histories
    );
}

#[test]
fn a_failed_first_fetch_does_not_hold_the_second() {
    let (first, _a) = make_synthetic_host("order-err-first");
    let (on, _b) = make_synthetic_host("order-err");
    let gate = pending();
    let a = after(&first, &gate, LONG);
    let step = chunk(64, 0);
    let (t, _) = on
        .start_fetch(0, 1, &step, 64, true, false, Some(&a))
        .unwrap();
    resolve(&gate, EngramTicketState::Err("read failed".into()));
    assert!(!read_ticket_bytes(&t).is_empty());
}

#[test]
fn a_stuck_first_fetch_only_costs_the_limit() {
    let (first, _a) = make_synthetic_host("order-stuck-first");
    let (on, _b) = make_synthetic_host("order-stuck");
    let gate = pending();
    let a = after(&first, &gate, Duration::from_millis(50));
    let t0 = Instant::now();
    let (t, _) = on
        .start_fetch(0, 1, &chunk(64, 0), 64, true, false, Some(&a))
        .unwrap();
    assert!(!read_ticket_bytes(&t).is_empty());
    assert!(t0.elapsed() >= Duration::from_millis(50) && is_pending(&gate));
}

/// The first channel's read-ahead starts only when the second channel's fetch is done.
#[test]
fn read_ahead_of_the_first_channel_waits_for_both_fetches() {
    use super::super::readahead::PromptLookahead;
    let (first, _a) = make_synthetic_host("order-ahead-first");
    let (on, _b) = make_synthetic_host("order-ahead");
    first.start_readahead(2).unwrap();
    let step = chunk(64, 0);
    let (done, _) = first
        .start_fetch(0, 1, &step, 64, true, false, None)
        .unwrap();
    let _ = read_ticket_bytes(&done);
    let gate = pending();
    let a = after(&first, &gate, LONG);
    let (t, _) = on
        .start_fetch(0, 1, &step, 64, true, false, Some(&a))
        .unwrap();
    first.read_ahead(&[PromptLookahead {
        before: [1, 2, 3],
        tokens: vec![4, 5, 6],
        cancel: Arc::default(),
    }]);
    let stats = || first.readahead.lock().unwrap().as_ref().unwrap().stats();
    std::thread::sleep(Duration::from_millis(30));
    assert_eq!(stats().jobs, 0, "held while the second channel waits");
    resolve(&gate, EngramTicketState::Ready(EngramPayload::Late));
    let _ = read_ticket_bytes(&t);
    let ra = first.readahead.lock().unwrap();
    let s = ra.as_ref().unwrap().wait_idle();
    assert_eq!((s.jobs, s.stopped, s.read_errors), (1, 0, 0), "{s:?}");
}
