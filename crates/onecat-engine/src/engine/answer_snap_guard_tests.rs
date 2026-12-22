// SPDX-License-Identifier: Apache-2.0
//! CP-46 ON-4: the two lookahead guards of W25 answer snapshots, tested where the engine applies them.
//! Guard 1: `plan_lookahead` refuses to run a decode step ahead when that step would carry an answer
//! save. Guard 2: `requeue_unexecuted_step_ops` drops the state copies of a step that ran ahead and
//! returns their slots. Each test fails when its guard is removed.
//!
//! DeepSeek-V4.1 (the only family allowed with the switch, ON-3) runs no decode lookahead at all
//! (`supports_decode_lookahead: false`), so the guards are a second line there. The planner itself is
//! family-agnostic apart from that flag, so guard 1 is tested with a family that does look ahead.

use std::collections::HashMap;

use onecat_kv::PagedKvPool;
use onecat_models::GraphKvLimits;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use crate::engine::single_node_control::requeue_unexecuted_step_ops;
use crate::engine::single_node_dispatch::{LookaheadCtx, plan_lookahead};
use crate::engine::types::{EngineStats, SchedulerRebuildConfig, SharedState};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledStep, ScheduledWork};

const BS: usize = 16;
const EVERY: usize = 64;

fn tok() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn cfg(family: ModelFamily) -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: BS,
        max_concurrency: 4,
        prefill_chunk: 4096,
        max_context: 262_144,
        vocab_size: 64,
        hidden_size: 4,
        allow_prefix_reuse_base: true,
        has_gdn: true,
        model_family: family,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 1,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

/// One chat of `prompt_len` tokens writing up to 300 tokens, answer snapshots every 64.
fn sched_with_chat(prompt_len: usize) -> ContinuousScheduler {
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(512, BS, true),
        8,
        4,
        4096,
        262_144,
        true,
        0,
        0,
        vec![63],
    )
    .with_hybrid_prefix_cache(8, 8)
    .with_answer_snapshots(EVERY, None);
    let (tx, rx) = mpsc::unbounded_channel();
    std::mem::forget(rx); // keep the channel open for the whole test
    s.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: (0..prompt_len as i32).map(|i| 10 + i % 40).collect(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: 300,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    s
}

fn commit(s: &mut ContinuousScheduler, step: &ScheduledStep, n: &mut usize) {
    let sampled: Vec<i32> = step
        .seqs
        .iter()
        .map(|m| {
            if m.produces_output {
                *n += 1;
                11 + (*n % 40) as i32
            } else {
                0
            }
        })
        .collect();
    s.commit_step(step, &sampled, &tok());
}

#[test]
fn guard1_plan_lookahead_refuses_the_step_before_an_answer_save() {
    let cfg = cfg(ModelFamily::Qwen35Dense);
    assert!(cfg.model_family.supports_decode_lookahead());
    let shared = SharedState::new(EngineStats::default());
    let mut s = sched_with_chat(40);
    let (mut n, mut refused_for_save, mut allowed) = (0usize, 0usize, 0usize);
    while let Some(work) = s.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("no rounds");
        };
        if step.input.is_pure_decode && step.save_gdn_copies.is_empty() {
            let seq_len = step.input.seq_lens[0] as usize;
            let generated = HashMap::from([(1u64, n)]);
            let ctx = LookaheadCtx {
                sched_cfg: &cfg,
                scheduler: &s,
                shared: &shared,
                seq_generated: &generated,
                limits: (GraphKvLimits::from(1 << 20), 0, false),
            };
            let plan = plan_lookahead(&step, Some(1), true, &ctx);
            let due = (seq_len + 1).is_multiple_of(EVERY);
            let expect = !seq_len.is_multiple_of(BS) && !due && 300 - n >= 2;
            assert_eq!(plan.is_some(), expect, "seq_len {seq_len}");
            refused_for_save += usize::from(due && !seq_len.is_multiple_of(BS));
            allowed += usize::from(plan.is_some());
        }
        commit(&mut s, &step, &mut n);
    }
    assert!(
        refused_for_save >= 4,
        "steps refused only because of a save: {refused_for_save}"
    );
    assert!(
        allowed >= 200,
        "the same planner allows other steps: {allowed}"
    );
}

#[test]
fn guard2_a_step_run_ahead_never_commits_its_state_copy() {
    let mut s = sched_with_chat(40);
    let mut n = 0usize;
    let mut checked = 0usize;
    while let Some(work) = s.schedule_next() {
        let ScheduledWork::Standard(mut step) = work else {
            panic!("no rounds");
        };
        if step.input.is_pure_decode && !step.pending_gdn_saves.is_empty() {
            let hash = step.pending_gdn_saves[0].3;
            let free_before = s.hybrid_cache.as_ref().unwrap().free_gdn_slots();
            // As `single_node.rs` does with a step the GPU already ran ahead.
            requeue_unexecuted_step_ops(&mut s, &mut step);
            assert!(step.pending_gdn_saves.is_empty() && step.save_gdn_copies.is_empty());
            let hc = s.hybrid_cache.as_ref().unwrap();
            assert_eq!(hc.free_gdn_slots(), free_before + 1, "slot returned");
            commit(&mut s, &step, &mut n);
            let hc = s.hybrid_cache.as_ref().unwrap();
            assert!(hc.get(hash).is_none(), "an uncopied state was committed");
            assert_eq!(hc.free_gdn_slots() + hc.len(), hc.gdn_slot_capacity());
            checked += 1;
            continue;
        }
        commit(&mut s, &step, &mut n);
    }
    assert!(checked >= 4, "steps with a save seen: {checked}");
}
