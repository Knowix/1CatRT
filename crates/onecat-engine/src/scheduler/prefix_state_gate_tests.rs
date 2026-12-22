// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefix-gate — the KV cache and the state snapshots must never disagree: a request
// starts either cold (position 0, state reset) or at a snapshot that it restores.

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::{ContinuousScheduler, ScheduledStep, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const BS: usize = 16;

fn sched(slots: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(1_024, BS, true);
    ContinuousScheduler::new(kv, 8, 4, 32, 4_096, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(9, slots)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
}

fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn doc(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * 31 + seed * 7) % 59 + 1) as i32)
        .collect()
}

fn enqueue(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt: &[i32],
) -> (CancellationToken, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    s.enqueue(GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt.to_vec(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 40,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: cancel.clone(),
        tx,
    });
    (cancel, rx)
}

/// `(first position, state resets, state restores)` of a single-sequence step.
fn start_of(step: &ScheduledStep) -> (i32, usize, usize) {
    (
        step.input.positions[0],
        step.input.reset_state_slots.len(),
        step.restore_gdn_copies.len(),
    )
}

/// Runs one request to its end and returns how it started.
fn run(s: &mut ContinuousScheduler, id: u64, prompt: &[i32]) -> (i32, usize, usize) {
    let tok = tokenizer();
    let (_cancel, _rx) = enqueue(s, id, prompt);
    let mut first = None;
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        assert_eq!(step.seqs.len(), 1);
        first.get_or_insert_with(|| start_of(&step));
        s.commit_step(&step, &[7], &tok);
    }
    first.unwrap()
}

const COLD: (i32, usize, usize) = (0, 1, 0);

#[test]
fn a_hit_stops_at_the_snapshot_when_more_kv_blocks_match() {
    let mut s = sched(4);
    let long = doc(1, 90);
    assert_eq!(run(&mut s, 1, &long[..40]), COLD); // snapshot at 32
    // Two more blocks of the same text become resident without a snapshot.
    s.kv_pool.register_sequence(99, &long[..65], true).unwrap();
    let have = s.kv_pool.seq_len(99);
    s.kv_pool.append_slots(99, 64 - have).unwrap();
    s.kv_pool.commit_prefix_blocks(99, &long[..64]);
    s.kv_pool.free_sequence(99);
    assert_eq!(s.kv_pool.match_prompt_prefix_blocks(&long), 4);
    assert_eq!(run(&mut s, 2, &long), (32, 0, 1));
}

#[test]
fn a_lost_snapshot_makes_the_prompt_cold_even_while_its_kv_stays() {
    let mut s = sched(4);
    let d = doc(1, 40);
    assert_eq!(run(&mut s, 1, &d), COLD);
    let h = s.kv_pool.compute_block_hashes(&d[..32])[1];
    let hc = s.hybrid_cache.as_mut().unwrap();
    assert!(hc.invalidate_hash(h).is_some());
    assert_eq!(
        s.kv_pool.match_prompt_prefix_blocks(&d),
        2,
        "KV still there"
    );
    assert_eq!(run(&mut s, 2, &d), COLD);
    // The same through slot pressure: one slot, the second text takes it.
    let mut s = sched(1);
    assert_eq!(run(&mut s, 1, &d), COLD);
    assert_eq!(run(&mut s, 2, &d), (32, 0, 1));
    assert_eq!(run(&mut s, 3, &doc(2, 40)), COLD);
    assert_eq!(run(&mut s, 4, &d), COLD);
}

#[test]
fn a_request_cancelled_at_any_prefill_step_leaves_no_kv_without_state() {
    let d = doc(1, 100); // chunks of 32, snapshot at 96
    let tok = tokenizer();
    let mut hits = 0;
    for at in 0..4 {
        for before_commit in [true, false] {
            let mut s = sched(4);
            let free = s.kv_blocks_free();
            let (cancel, rx) = enqueue(&mut s, 1, &d);
            for i in 0..=at {
                let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
                    panic!("prefill step {i}");
                };
                if i == at && before_commit {
                    cancel.cancel();
                }
                s.commit_step(&step, &[7], &tok);
            }
            cancel.cancel();
            drop(rx);
            assert!(s.schedule_next().is_none());
            assert_eq!(s.running_count(), 0);
            assert_eq!(s.kv_blocks_free(), free, "no block stays pinned");
            let got = run(&mut s, 2, &d);
            assert!(
                got == COLD || got == (96, 0, 1),
                "cancel at step {at} (before commit: {before_commit}): repeat started {got:?}"
            );
            hits += usize::from(got != COLD);
        }
    }
    assert!(hits > 0, "a completed snapshot is still used");
}
