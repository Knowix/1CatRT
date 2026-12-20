// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-skip — scheduler tests for the long-prompt skip hint (`StepInput::prompt_skip_upper`).

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_models::deepseek_v41::DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

fn make_req(id: u64, len: usize) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: (0..len)
            .map(|i| (((i.wrapping_mul(31) ^ (id as usize)) % 59) + 1) as i32)
            .collect(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

/// One prefill step of a single sequence: `(start, end, prompt_skip_upper, saves_state)`.
type Chunk = (usize, usize, bool, bool);

fn run_prefill(sched: &mut ContinuousScheduler, id: u64, len: usize) -> Vec<Chunk> {
    let tok = dummy_tokenizer();
    let (req, _rx) = make_req(id, len);
    sched.enqueue(req);
    let mut out = Vec::new();
    while let Some(ScheduledWork::Standard(step)) = sched.schedule_next() {
        if step.input.is_pure_decode {
            break;
        }
        assert_eq!(step.input.num_seqs, 1);
        let a = step.input.positions[0] as usize;
        let b = a + step.input.num_tokens as usize;
        out.push((
            a,
            b,
            step.input.prompt_skip_upper,
            !step.save_gdn_copies.is_empty(),
        ));
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }
    out
}

fn plain_sched(keep: Option<usize>) -> ContinuousScheduler {
    let kv = PagedKvPool::new(4_096, 16, false);
    ContinuousScheduler::new(kv, 16, 4, 512, 65_536, false, 0, 0, vec![63])
        .with_prompt_skip_keep(keep)
}

#[test]
fn off_by_default_marks_nothing() {
    let mut sched = plain_sched(None);
    let chunks = run_prefill(&mut sched, 1, 7_588);
    assert!(chunks.len() > 10);
    assert!(chunks.iter().all(|c| !c.2));
}

#[test]
fn marks_exactly_the_chunks_that_end_keep_rows_before_the_prompt_end() {
    let n = 7_588;
    let mut sched = plain_sched(Some(KEEP));
    let chunks = run_prefill(&mut sched, 1, n);
    assert_eq!(chunks.last().unwrap().1, n);
    for &(a, b, skip, _) in &chunks {
        assert_eq!(skip, b + KEEP <= n, "chunk [{a}, {b})");
    }
    let skipped: usize = chunks.iter().filter(|c| c.2).map(|c| c.1 - c.0).sum();
    assert_eq!(skipped, 4_608, "9 of 15 chunks at 512");
    // The kept tail is contiguous: once a chunk runs every layer, all later ones do.
    let first_kept = chunks.iter().position(|c| !c.2).unwrap();
    assert!(chunks[first_kept..].iter().all(|c| !c.2));
}

#[test]
fn short_prompt_and_pipeline_stages_never_skip() {
    let mut sched = plain_sched(Some(KEEP));
    assert!(run_prefill(&mut sched, 1, KEEP + 511).iter().all(|c| !c.2));
    let mut pp = plain_sched(Some(KEEP)).with_pp_stages(2);
    assert!(!pp.prompt_skip_enabled());
    assert!(run_prefill(&mut pp, 2, 7_588).iter().all(|c| !c.2));
}

#[test]
fn mixed_step_with_a_finishing_sequence_is_not_marked() {
    let mut sched = plain_sched(Some(KEEP));
    let (long, _rx1) = make_req(1, 7_588);
    let (short, _rx2) = make_req(2, 100);
    sched.enqueue(short);
    sched.enqueue(long);
    let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
        panic!("expected a prefill step");
    };
    assert_eq!(step.input.num_seqs, 2, "both prompts share the first step");
    assert!(!step.input.prompt_skip_upper);
}

#[test]
fn hybrid_checkpoints_are_never_taken_inside_the_skip_guard() {
    let kv = PagedKvPool::new(8_192, 16, true);
    let mut sched = ContinuousScheduler::new(kv, 16, 4, 512, 262_144, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(16, 64)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_prompt_skip_keep(Some(KEEP));
    let n = 40_000;
    let chunks = run_prefill(&mut sched, 1, n);
    assert!(chunks.iter().any(|c| c.2), "some chunk must skip");
    let saves: Vec<usize> = chunks.iter().filter(|c| c.3).map(|c| c.1).collect();
    assert!(
        !saves.is_empty(),
        "the hybrid cache must checkpoint a 40K prompt"
    );
    for &(a, b, skip, save) in &chunks {
        if !skip {
            continue;
        }
        assert!(!save, "skip step [{a}, {b}) must not save state");
        for &t in &saves {
            assert!(
                t <= a || t >= b + KEEP,
                "checkpoint {t} inside guard of [{a}, {b})"
            );
        }
    }
}
