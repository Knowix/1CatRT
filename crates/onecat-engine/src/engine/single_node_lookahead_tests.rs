// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-readahead — a request dropped in mid-prefill with the read-ahead on, through the real
// coordinator loop (CHECKPOINT-21 T6; the read-ahead thread's side is in `readahead_race_tests.rs`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use super::cancel_tests::{large_prefill_cfg, push_cancelable_req, test_tokenizer};
use super::*;
use crate::engine::EngineStats;

/// One step as the rank worker got it.
#[derive(Debug, Clone, PartialEq)]
struct Seen {
    tokens: Vec<i32>,
    positions: Vec<i32>,
    seeds: Vec<[i32; 3]>,
    /// `(before, tokens)` of the read-ahead.
    ahead: Vec<([i32; 3], Vec<i32>)>,
    aborted: bool,
    /// The read-ahead's cancel flags at the end of the step.
    dropped: Vec<bool>,
}

/// Runs `first` until its first chunk is on the "GPU", drops it there, then runs `second` to its end.
/// Returns the steps the worker saw and the last prompt token echoed for `second`.
fn run(first: Option<&[i32]>, second: &[i32]) -> (Vec<Seen>, i32) {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut cfg = large_prefill_cfg(1);
    cfg.allow_prefix_reuse_base = false;
    cfg.max_context = 8_192;
    let sched = cfg
        .build(512, 8, 0, 9, 0, 0, 0, 0)
        .with_lookahead_tokens(1_024);
    let entered = Arc::new(AtomicBool::new(false));
    let hold = Arc::new(AtomicBool::new(first.is_some()));
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
    let worker = {
        let (entered, hold) = (Arc::clone(&entered), Arc::clone(&hold));
        thread::spawn(move || {
            let mut seen = Vec::new();
            while let Ok(WorkerCmd::Step(step)) = cmd_rx.recv() {
                entered.store(true, Ordering::Release);
                let mut aborted = false;
                let mut layer = 0;
                while hold.load(Ordering::Acquire) && !aborted {
                    let gate = step.cancel_gate.as_ref().expect("a cancel gate");
                    aborted = gate.checkpoint_lockstep(0, layer);
                    layer += 1;
                    thread::sleep(Duration::from_millis(1));
                }
                hold.store(false, Ordering::Release);
                let input = &step.input;
                let next = &step.prompt_lookahead;
                seen.push(Seen {
                    tokens: input.token_ids.clone(),
                    positions: input.positions.clone(),
                    seeds: input.engram_prefix_seeds.clone(),
                    ahead: next.iter().map(|l| (l.before, l.tokens.clone())).collect(),
                    aborted,
                    dropped: next
                        .iter()
                        .map(|l| l.cancel.load(Ordering::Acquire))
                        .collect(),
                });
                let last = |&i: &i32| input.token_ids[i as usize];
                let reply = if aborted {
                    WorkerResult::Aborted
                } else {
                    WorkerResult::Tokens {
                        tokens: input.logit_token_indices.iter().map(last).collect(),
                        logprobs: None,
                        lookahead_launched: false,
                    }
                };
                if done_tx.send(Ok(reply)).is_err() {
                    break;
                }
            }
            seen
        })
    };
    let coord = {
        let (shared, txs) = (Arc::clone(&shared), vec![cmd_tx.clone()]);
        thread::spawn(move || {
            let (tok, rxs) = (test_tokenizer(), vec![done_rx]);
            coordinator_loop(
                sched,
                cfg,
                shared,
                tok,
                txs,
                rxs,
                vec![1, 2, 4],
                vec![],
                0,
                8_192,
                None,
            );
        })
    };
    let end = Instant::now() + Duration::from_secs(20);
    let wait = |what: &str, ok: &mut dyn FnMut() -> bool| {
        while !ok() {
            assert!(Instant::now() < end, "timeout: {what}");
            thread::sleep(Duration::from_millis(1));
        }
    };
    let mut gone = None;
    if let Some(p) = first {
        let (cancel, rx) = push_cancelable_req(&shared, 1, p.to_vec(), 4);
        wait("first chunk", &mut || entered.load(Ordering::Acquire));
        cancel.cancel();
        wait("abort", &mut || !hold.load(Ordering::Acquire));
        gone = Some(rx);
    }
    let (_cancel, mut rx) = push_cancelable_req(&shared, 2, second.to_vec(), 1);
    let mut token = None;
    wait("second request", &mut || {
        token = rx.try_recv().ok().map(|t| t.token_id);
        token.is_some()
    });
    assert!(gone.is_none_or(|mut rx| rx.try_recv().is_err()));
    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    coord.join().unwrap();
    (worker.join().unwrap(), token.unwrap())
}

/// The dropped request's flag is up for the read-ahead it had started, and the next request gets exactly
/// the steps, seeds and read-ahead tokens it gets on a fresh engine.
#[test]
fn a_request_dropped_in_prefill_leaves_nothing_to_the_next_one() {
    let first: Vec<i32> = (0..3_000).map(|i| (i * 7) % 60).collect();
    let mut second: Vec<i32> = (0..2_500).map(|i| (i * 11 + 5) % 60).collect();
    second[2_499] = 29;
    let (alone, token) = run(None, &second);
    assert_eq!(token, 29);
    let (after, token) = run(Some(&first), &second);
    assert_eq!(token, 29);
    let dropped = &after[0];
    assert!(dropped.aborted);
    assert_eq!(dropped.dropped, [true]);
    assert_eq!(dropped.ahead[0].1, first[640..1_664]);
    assert_eq!(after[1..], alone[..]);
    assert_eq!(alone.len(), 4);
    for (s, end) in alone.iter().zip([640, 1_280, 1_920, 2_500]) {
        assert!(!s.aborted);
        let want = &second[end..2_500.min(end + 1_024)];
        let got: Vec<i32> = s.ahead.iter().flat_map(|l| l.1.clone()).collect();
        assert_eq!(got, want);
        assert!(s.ahead.iter().all(|l| l.0[..] == second[end - 3..end]));
        assert!(s.dropped.iter().all(|d| !d));
    }
}
