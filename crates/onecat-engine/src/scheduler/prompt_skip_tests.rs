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

// The D1 tests rely on the guard after 4,096 skipped rows covering the split row 4,992.
const _: () = assert!(4_096 + KEEP > 4_992);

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

fn hybrid_sched(keep: Option<usize>) -> ContinuousScheduler {
    let kv = PagedKvPool::new(8_192, 16, true);
    ContinuousScheduler::new(kv, 16, 4, 512, 262_144, true, 0, 0, vec![63])
        .with_hybrid_prefix_cache(16, 64)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_prompt_skip_keep(keep)
}

/// Runs prefill steps until `until(sched)` holds or the work runs out. Returns every marked chunk end
/// of sequence 1 and every planned state save `(seq_id, rows)`.
fn drive(
    sched: &mut ContinuousScheduler,
    until: impl Fn(&ContinuousScheduler) -> bool,
) -> (Vec<usize>, Vec<(u64, usize)>) {
    let tok = dummy_tokenizer();
    let (mut marked, mut saves) = (Vec::new(), Vec::new());
    while !until(sched) {
        let Some(ScheduledWork::Standard(step)) = sched.schedule_next() else {
            break;
        };
        if step.input.prompt_skip_upper {
            let n = step.input.num_seqs as usize;
            let q = &step.input.query_start_loc;
            for i in 0..n {
                if step.seqs[i].seq_id == 1 {
                    let len = (q[i + 1] - q[i]) as usize;
                    marked.push(step.input.positions[q[i] as usize] as usize + len);
                }
            }
        }
        saves.extend(step.pending_gdn_saves.iter().map(|s| (s.0, s.1)));
        let sampled = vec![7i32; step.seqs.len()];
        sched.commit_step(&step, &sampled, &tok);
    }
    (marked, saves)
}

/// Prompt rows processed by running sequence `id` (`None` while it waits or after it finished).
fn processed(sched: &ContinuousScheduler, id: u64) -> Option<usize> {
    sched
        .running
        .iter()
        .find(|s| s.req.id == id)
        .map(|s| s.prompt_processed)
}

/// D1 (CHECKPOINT-14 section 4): a 40K prompt has skipped rows 0..4095 when a second request sharing its
/// first 5,000 tokens arrives. The split boundary 4,992 must not become a state save of sequence 1 (its
/// Layers 21..39 rows there were never computed); the control without the skip does save it.
fn d1_scenario(keep: Option<usize>) -> (Vec<usize>, Vec<(u64, usize)>, Vec<usize>) {
    let mut sched = hybrid_sched(keep);
    let (long, _rx1) = make_req(1, 40_000);
    let (mut second, _rx2) = make_req(2, 6_000);
    second.prompt_tokens[..5_000].copy_from_slice(&long.prompt_tokens[..5_000]);
    sched.enqueue(long);
    let (mut marked, mut saves) = drive(&mut sched, |s| processed(s, 1) >= Some(4_096));
    assert_eq!(
        processed(&sched, 1),
        Some(4_096),
        "sequence 1 stops at row 4,096"
    );
    sched.enqueue(second);
    let (m2, s2) = drive(&mut sched, |s| {
        processed(s, 1) >= Some(12_288) && s.waiting.is_empty() && processed(s, 2).is_none()
    });
    marked.extend(m2);
    saves.extend(s2);
    let targets = sched
        .running
        .iter()
        .find(|s| s.req.id == 1)
        .map(|s| s.checkpoint_targets.clone())
        .unwrap_or_default();
    (marked, saves, targets)
}

#[test]
fn d1_split_after_skipped_rows_is_never_saved() {
    let (marked, saves, targets) = d1_scenario(Some(KEEP));
    assert!(
        (512..=4_096).step_by(512).all(|e| marked.contains(&e)),
        "rows 0..4095 of sequence 1 skipped: {marked:?}"
    );
    assert!(!saves.contains(&(1, 4_992)), "stale state saved: {saves:?}");
    assert!(!targets.contains(&4_992), "split target added: {targets:?}");
    // Every state save of sequence 1 lies at least `keep` rows after every skipped chunk before it.
    for &(id, rows) in saves.iter().filter(|s| s.0 == 1) {
        for &e in marked.iter().filter(|&&e| e <= rows) {
            assert!(
                e + KEEP <= rows,
                "sequence {id} saved at {rows}, skipped chunk ending at {e}"
            );
        }
    }
    assert!(
        saves.contains(&(2, 4_992)),
        "sequence 2 computed every row: {saves:?}"
    );
}

#[test]
fn d1_control_without_skip_saves_the_split() {
    let (marked, saves, _) = d1_scenario(None);
    assert!(marked.is_empty());
    assert!(
        saves.contains(&(1, 4_992)),
        "the scenario must reach the split save: {saves:?}"
    );
}

#[test]
fn d1_target_rule() {
    let map = std::collections::HashMap::from([(1u64, 7_276usize)]);
    assert!(!super::prompt_skip::prompt_skip_target_allowed(
        &map, 1, 4_992, "t"
    ));
    assert!(super::prompt_skip::prompt_skip_target_allowed(
        &map, 1, 7_276, "t"
    ));
    assert!(super::prompt_skip::prompt_skip_target_allowed(
        &map, 2, 16, "t"
    ));
}

/// The save-time check alone: a target below `exact_from` that reached `checkpoint_targets` by any other
/// path is not saved (control: the same injected target is saved without the skip).
fn injected_target_saves(keep: Option<usize>) -> Vec<(u64, usize)> {
    let mut sched = hybrid_sched(keep);
    let (long, _rx) = make_req(1, 40_000);
    sched.enqueue(long);
    drive(&mut sched, |s| processed(s, 1) >= Some(4_096));
    let seq = sched.running.iter_mut().find(|s| s.req.id == 1).unwrap();
    if let Err(at) = seq.checkpoint_targets.binary_search(&4_992) {
        seq.checkpoint_targets.insert(at, 4_992);
    }
    drive(&mut sched, |s| processed(s, 1) >= Some(8_192)).1
}

#[test]
fn d1_save_guard_refuses_an_injected_target() {
    assert!(!injected_target_saves(Some(KEEP)).contains(&(1, 4_992)));
    assert!(injected_target_saves(None).contains(&(1, 4_992)));
}
