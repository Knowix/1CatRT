// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22: which decode graph each step of one growing chat gets, through the real coordinator loop.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, Instant};

use onecat_models::LONG_DECODE_GRAPH_BASE;
use onecat_plan::ModelFamily;

use super::cancel_tests::{large_prefill_cfg, push_cancelable_req, test_tokenizer};
use super::*;
use crate::engine::EngineStats;

const CAP: i32 = 16_384;

/// Runs one chat of `prompt` tokens for `new` tokens; returns `(max_kv_len, graph key)` of its decode steps.
fn decode_steps(
    limits: impl Into<GraphKvLimits>,
    prompt: usize,
    new: usize,
) -> Vec<(i32, Option<usize>)> {
    let limits = limits.into();
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut cfg = large_prefill_cfg(1);
    cfg.max_context = 20_480;
    cfg.prefill_chunk = 4_096;
    cfg.model_family = ModelFamily::DeepseekV41;
    let sched = cfg.build(2_048, 8, 0, 9, 0, 0, 0, 0);
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
    let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
    let worker = thread::spawn(move || {
        let mut seen = Vec::new();
        while let Ok(WorkerCmd::Step(step)) = cmd_rx.recv() {
            if step.input.is_pure_decode {
                seen.push((step.input.max_kv_len, step.graph_bucket));
            } else {
                assert_eq!(step.graph_bucket, None, "prefill never replays a graph");
            }
            let reply = WorkerResult::Tokens {
                tokens: vec![7; step.input.logit_token_indices.len()],
                logprobs: None,
                lookahead_launched: false,
            };
            if done_tx.send(Ok(reply)).is_err() {
                break;
            }
        }
        seen
    });
    let coord = {
        let (shared, txs) = (Arc::clone(&shared), vec![cmd_tx.clone()]);
        thread::spawn(move || {
            let (tok, rxs) = (test_tokenizer(), vec![done_rx]);
            let buckets = vec![1, 2, 4];
            coordinator_loop(
                sched,
                cfg,
                shared,
                tok,
                txs,
                rxs,
                buckets,
                Vec::new(),
                0,
                limits,
                None,
            );
        })
    };
    let ids: Vec<i32> = (0..prompt as i32).map(|i| (i * 7) % 60).collect();
    let (_cancel, mut rx) = push_cancelable_req(&shared, 1, ids, new);
    let (end, mut got) = (Instant::now() + Duration::from_secs(20), 0);
    while got < new {
        assert!(Instant::now() < end, "timeout after {got} tokens");
        match rx.try_recv() {
            Ok(_) => got += 1,
            Err(_) => thread::sleep(Duration::from_millis(1)),
        }
    }
    shared.shutdown.store(true, Ordering::Release);
    shared.wake.notify_all();
    let _ = cmd_tx.send(WorkerCmd::Shutdown);
    coord.join().unwrap();
    worker.join().unwrap()
}

#[test]
fn a_chat_moves_to_the_long_graph_above_16384_tokens() {
    let long = GraphKvLimits {
        short: CAP,
        long: 20_480,
        ..Default::default()
    };
    let steps = decode_steps(long, 16_382, 6);
    let key = Some(LONG_DECODE_GRAPH_BASE + 1);
    assert_eq!(
        steps,
        [
            (16_383, Some(1)),
            (16_384, Some(1)),
            (16_385, key),
            (16_386, key),
            (16_387, key),
        ]
    );
}

#[test]
fn flag_off_runs_the_same_steps_eager_above_16384_tokens() {
    let steps = decode_steps(CAP, 16_382, 6);
    assert_eq!(
        steps,
        [
            (16_383, Some(1)),
            (16_384, Some(1)),
            (16_385, None),
            (16_386, None),
            (16_387, None),
        ]
    );
}

/// W28: with a mid tier the chat takes the mid graph up to its length, then the top long graph.
#[test]
fn a_chat_moves_through_the_mid_tier_to_the_long_graph() {
    let limits = GraphKvLimits {
        short: CAP,
        long: 20_480,
        mid: [16_386, 0],
    };
    let steps = decode_steps(limits, 16_382, 6);
    let mid = Some(onecat_models::mid_graph_key(0, 1));
    let long = Some(LONG_DECODE_GRAPH_BASE + 1);
    assert_eq!(
        steps,
        [
            (16_383, Some(1)),
            (16_384, Some(1)),
            (16_385, mid),
            (16_386, mid),
            (16_387, long),
        ]
    );
}
