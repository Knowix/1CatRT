// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefix-gate — 0 snapshot slots must mean no KV prefix reuse for a model that keeps
// state besides the paged KV (window ring, compressor, SConv): a hit would start from the state the
// previous request left in the slot.

use onecat_models::deepseek_v41::DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP;
use onecat_ops::DeviceInfo;
use onecat_plan::{EngineConfig, ModelConfig, PdRole, SM70ExecutionPlan};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::pd_api::build_pp_scheduler;
use super::SchedulerRebuildConfig;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const DSV41: (&str, &str) = ("DeepseekV41ForCausalLM", "deepseek_v41");
const INKLING2: (&str, &str) = ("Inkling2ForCausalLM", "inkling2");
const STATELESS: (&str, &str) = ("Qwen3ForCausalLM", "qwen3");

fn model((arch, model_type): (&str, &str)) -> ModelConfig {
    ModelConfig::from_json_value(&serde_json::json!({
        "architectures": [arch], "model_type": model_type, "vocab_size": 65536,
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128
    }))
    .unwrap()
}

/// The scheduler `OnecatEngine::start` builds for `m` when the ranks report `slots` snapshot slots.
fn sched(m: &ModelConfig, slots: usize, skip_keep: Option<usize>) -> ContinuousScheduler {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 4,
        prefill_chunk: 512,
        max_context: 16_384,
        vocab_size: m.vocab_size,
        hidden_size: m.hidden_size,
        allow_prefix_reuse_base: true,
        has_gdn: m.has_recurrent_prefix_state(),
        model_family: m.family,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 4,
        dcp_size: 1,
        eos_token_ids: vec![63],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
    .build(4_096, 8, slots, 9, 0, 0, 0, 0)
    .with_prompt_skip_keep(skip_keep)
}

fn tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn req(id: u64, len: usize) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: (0..len).map(|i| ((i * 31) % 59 + 1) as i32).collect(),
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
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

/// How a request entered: `(first position, state reset, state restores)`.
type Start = (i32, usize, usize);

/// Runs the requests together to the end (40 generated tokens fill more KV blocks) and returns
/// how each of them started.
fn run(s: &mut ContinuousScheduler, ids: &[u64], len: usize) -> Vec<Start> {
    let tok = tokenizer();
    let rxs: Vec<_> = ids
        .iter()
        .map(|&id| {
            let (r, rx) = req(id, len);
            s.enqueue(r);
            rx
        })
        .collect();
    let mut starts = std::collections::HashMap::new();
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        for (i, meta) in step.seqs.iter().enumerate() {
            starts.entry(meta.seq_id).or_insert_with(|| {
                let slot = step.input.state_slots[i];
                (
                    step.input.positions[step.input.query_start_loc[i] as usize],
                    step.input
                        .reset_state_slots
                        .iter()
                        .filter(|&&x| x == slot)
                        .count(),
                    step.restore_gdn_copies
                        .iter()
                        .filter(|c| c.1 == slot)
                        .count(),
                )
            });
        }
        s.commit_step(&step, &vec![7; step.seqs.len()], &tok);
    }
    drop(rxs);
    ids.iter().map(|id| starts[id]).collect()
}

const COLD: Start = (0, 1, 0);

#[test]
fn zero_slots_prefill_every_repeat_cold_for_models_with_state() {
    for (m, skip, len) in [
        (DSV41, None, 85),
        (INKLING2, None, 85),
        // W16 long-prompt skip on: its skipped chunks must not come back through the KV cache either.
        (DSV41, Some(KEEP), 5_000),
    ] {
        let cfg = model(m);
        let mut s = sched(&cfg, 0, skip);
        assert!(!s.prefix_reuse_enabled(), "{m:?}");
        assert_eq!(run(&mut s, &[1], len), [COLD], "{m:?}");
        assert_eq!(run(&mut s, &[2], len), [COLD], "{m:?}: repeat");
        assert_eq!(
            run(&mut s, &[3, 4], len),
            [COLD, COLD],
            "{m:?}: two at once"
        );
        assert_eq!(s.prefix_cache_hit_tokens(), 0, "{m:?}");
    }
}

#[test]
fn one_slot_is_enough_and_a_hit_always_restores_state() {
    for m in [DSV41, INKLING2] {
        let mut s = sched(&model(m), 1, None);
        assert_eq!(run(&mut s, &[1], 85), [COLD], "{m:?}");
        assert_eq!(run(&mut s, &[2], 85), [(80, 0, 1)], "{m:?}");
    }
}

#[test]
fn models_without_state_keep_reusing_kv_at_zero_slots() {
    let mut s = sched(&model(STATELESS), 0, None);
    assert!(s.prefix_reuse_enabled());
    assert_eq!(run(&mut s, &[1], 85)[0].0, 0);
    assert_eq!(run(&mut s, &[2], 85)[0].0, 80);
}

fn pp_plan(m: &ModelConfig, role: PdRole) -> SM70ExecutionPlan {
    let hw: Vec<DeviceInfo> = (0..4)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 << 30,
            free_vram_bytes: 31 << 30,
            nvlink_peers_mask: 0b1111 & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect();
    let cfg = EngineConfig {
        tp_size: 4,
        max_concurrency: 4,
        max_context: 16_384,
        ..EngineConfig::default()
    };
    let mut plan = SM70ExecutionPlan::resolve(&cfg, &hw, m).unwrap();
    plan.scheduler.pd_role = role;
    plan.enable_prefix_cache = true;
    plan
}

#[test]
fn pp_scheduler_applies_the_same_gate() {
    let m = model(DSV41);
    let build = |role, slots| {
        let mut plan = pp_plan(&m, role);
        let s = build_pp_scheduler(&m, &mut plan, 4_096, 8, slots, &[63]);
        assert_eq!(plan.enable_prefix_cache, s.prefix_reuse_enabled());
        s
    };
    for role in [PdRole::Colocated, PdRole::Prefill] {
        let mut s = build(role, 0);
        assert!(!s.prefix_reuse_enabled(), "{role:?}");
        assert_eq!(run(&mut s, &[1], 85), [COLD], "{role:?}");
        assert_eq!(run(&mut s, &[2], 85), [COLD], "{role:?}: repeat");
        assert!(build(role, 1).prefix_reuse_enabled(), "{role:?}");
    }
    // A decode node keeps its radix cache for KV that arrives with its state, but a local
    // fallback prefill must start cold, also when it has no snapshot slot.
    let mut s = build(PdRole::Decode, 0);
    assert!(s.prefix_reuse_enabled());
    assert_eq!(run(&mut s, &[1], 85), [COLD]);
    assert_eq!(run(&mut s, &[2], 85), [COLD], "decode node, local repeat");
}
