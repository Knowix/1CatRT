// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-lookup-window — the token history behind prompt lookup must hold the running
// request's own text and nothing older, also when its prompt starts behind a cached prefix.
// Real scheduler (as started and as rebuilt by a wake), real seed step, real history.

use onecat_models::blocks::NgramLookupDrafter;
use onecat_models::deepseek_v41::spec_lookup_requested;
use onecat_plan::{AccelDecision, EngineConfig, ModelConfig, SM70ExecutionPlan};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::super::single_node_control::apply_wake_reports;
use super::super::super::types::{RankInitReport, SchedulerRebuildConfig};
use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::{ContinuousScheduler, ScheduledWork};

const FAMILY: ModelFamily = ModelFamily::DeepseekV41;
const CHILD: &str = "W20_LOOKUP_SEED_CHILD";

fn accel(policy: SpecAccelPolicy) -> AccelerationProfile {
    let m = ModelConfig::from_json_value(&serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "vocab_size": 65536,
        "hidden_size": 2048, "intermediate_size": 5632, "num_hidden_layers": 24,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 128
    }))
    .unwrap();
    let hw = [0, 1, 2, 3].map(|device_id| onecat_ops::DeviceInfo {
        device_id,
        sm_major: 7,
        sm_minor: 0,
        sm_count: 80,
        sm_clock_mhz: 1530,
        mem_clock_mhz: 877,
        total_vram_bytes: 32 << 30,
        free_vram_bytes: 31 << 30,
        nvlink_peers_mask: 0,
        ecc_uncorrected: 0,
        name: "Tesla V100-SXM2-32GB".to_string(),
    });
    let plan = SM70ExecutionPlan::resolve(&EngineConfig::default(), &hw, &m).unwrap();
    AccelerationProfile {
        spec: AccelDecision::active(policy, "test"),
        ..plan.accel
    }
}

/// The scheduler of a DSpark server with one request slot; `woken`: rebuilt from wake reports.
fn scheduler(woken: bool) -> ContinuousScheduler {
    let cfg = SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 1,
        prefill_chunk: 512,
        max_context: 16_384,
        vocab_size: 65_536,
        hidden_size: 64,
        allow_prefix_reuse_base: true,
        has_gdn: true,
        model_family: FAMILY,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: spec_lookup_requested(FAMILY), // as in `OnecatEngine::start`
        tp_size: 4,
        dcp_size: 1,
        eos_token_ids: vec![1],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    };
    let mut s = cfg.build(4_096, 32, 8, 33, 7, 1, 0, 0);
    if woken {
        let report = RankInitReport {
            accel: Some(accel(SpecAccelPolicy::DSparkMarkov)),
            rank: 0,
            timings: Default::default(),
            graph_s: 0.0,
            captured_buckets: vec![1],
            lazy_buckets: vec![1],
            mtp_steps: 7,
            mtp_max_batch: 1,
            mtp_captured_buckets: vec![1],
            mtp_lazy_buckets: vec![1],
            captured_spec_ks: vec![(1, vec![7])],
            spec_solo: None,
            drafter_loan: None,
            prompt_lookup: None,
            prompt_pair: None,
            usable_kv_blocks: 4_096,
            usable_gdn_slots: 32,
            num_gdn_prefix_slots: 8,
            gdn_prefix_slot_start: 33,
            graph_max_kv_len: Default::default(),
            kv_host_bytes_per_block: 0,
            gdn_host_bytes_per_slot: 0,
            supports_embeddings: false,
            has_vision_tower: false,
        };
        let (mut b, mut mb, mut k, mut len) = (vec![], vec![], 0, Default::default());
        apply_wake_reports(&[report], &cfg, &mut s, &mut b, &mut mb, &mut k, &mut len).unwrap();
        assert_eq!(k, 7);
    }
    s
}

fn tokenizer() -> Tokenizer {
    Tokenizer::from_bytes(
        br#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"t0":0},"unk_token":"t0"}}"#,
    )
    .unwrap()
}

#[derive(Debug, PartialEq)]
struct Seen {
    cached: usize,
    /// Steps with position 0 that reached the model: one per request.
    starts: usize,
    /// History at every round, compared with the request's own text.
    rounds: usize,
}

/// Runs one request to its end and feeds the history as `run_mtp_prefill_sync` does. Every round
/// must see exactly the prompt and the tokens of this request.
fn run(
    s: &mut ContinuousScheduler,
    h: &mut NgramLookupDrafter,
    prompt: &[i32],
    answer: &[i32],
) -> Result<Seen, String> {
    let (tx, mut rx) = mpsc::unbounded_channel();
    s.enqueue(GenerateRequest {
        lora_adapter: None,
        id: 1,
        prompt_tokens: prompt.to_vec(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: answer.len(),
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    });
    let profile = accel(SpecAccelPolicy::DSparkMarkov);
    let (tok, mut done, mut starts, mut rounds) = (tokenizer(), 0, 0, 0);
    while let Some(work) = s.schedule_next() {
        match work {
            ScheduledWork::Standard(step) => {
                let out = step.seqs[0].produces_output;
                let sampled = [if out { answer[done] } else { 0 }];
                done += usize::from(out);
                if !step.input.is_pure_decode {
                    let seed = history_seed_step(Some(&profile), FAMILY, &step.ngram_prefix_seeds);
                    for (input, toks) in seed
                        .iter()
                        .map(|x| (x, &[][..]))
                        .chain([(&step.input, &sampled[..])])
                    {
                        assert_eq!(input.num_seqs, 1);
                        starts += usize::from(input.positions[0] == 0);
                        h.observe_prefill(input, toks);
                    }
                }
                s.commit_step(&step, &sampled, &tok);
            }
            ScheduledWork::MtpRound(mtp) => {
                let own = [prompt, &answer[..done]].concat();
                let got = h.history(mtp.round.mtp_seq_slots[0]);
                if got != own {
                    return Err(format!(
                        "round {rounds}: history of {} tokens, own text {}; {starts} starts",
                        got.len(),
                        own.len()
                    ));
                }
                // Two drafts right, the rest wrong.
                let k = mtp.round.mtp_steps as usize;
                let at = |i: usize| answer[(done + i).min(answer.len() - 1)];
                let verify: Vec<i32> = (0..=k).map(at).collect();
                let mut drafts = verify[..k].to_vec();
                drafts[2..].fill(9_999);
                done = (done + 3).min(answer.len());
                rounds += 1;
                if let (_, Some(sync)) = s.commit_mtp_round(&mtp, &drafts, &verify, None, &tok) {
                    h.observe_sync(&sync);
                }
            }
        }
    }
    let mut cached = 0;
    while let Ok(o) = rx.try_recv() {
        cached = o.cached_tokens;
    }
    Ok(Seen {
        cached,
        starts,
        rounds,
    })
}

fn text(from: i32, n: usize) -> Vec<i32> {
    (0..n as i32).map(|i| from + i * 7 % 1_009).collect()
}

/// True in the child process, which runs the calling test alone with the lookup switched on.
fn with_lookup_on() -> bool {
    if std::env::var(CHILD).is_ok() {
        return true;
    }
    let name = std::thread::current().name().unwrap().to_owned();
    let out = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &name, "--test-threads=1", "--nocapture"])
        .envs([(CHILD, "1"), ("ONECAT_DSV41_SPEC", "dspark")])
        .env("ONECAT_DSV41_SPEC_LOOKUP", "7:4")
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(
        out.status.success() && text.contains("1 passed"),
        "{name}, lookup on:\n{text}"
    );
    false
}

#[test]
fn every_request_starts_with_its_own_text_only() {
    if !with_lookup_on() {
        return;
    }
    assert!(spec_lookup_requested(FAMILY));
    let mut bad = Vec::new();
    for woken in [false, true] {
        let (a, answer) = (text(2_000, 100), text(4_000, 40));
        let (long, b) = (text(6_000, 1_300), text(7_000, 52));
        let cases = [
            ("cold prompt", a.clone(), false),
            ("full repeat", a.clone(), true),
            // A snapshot exists where an earlier prompt ended, so the shared part is prompt `b`.
            ("a short prompt", b.clone(), false),
            (
                "shared beginning",
                [&b[..50], &text(8_000, 45)].concat(),
                true,
            ),
            (
                "the chat goes on",
                [&a[..], &answer, &text(9_000, 30)].concat(),
                true,
            ),
            ("cold prompt of three pieces", long.clone(), false),
            ("its repeat", long, true),
            ("another cold prompt", text(12_000, 33), false),
        ];
        // The slot's history outlives a request, as in the server; each case also runs alone behind
        // its predecessors, so one failure does not hide the next.
        let (mut s, mut h) = (scheduler(woken), NgramLookupDrafter::new(7, 1, 3));
        for (name, prompt, hit) in cases {
            match run(&mut s, &mut h, &prompt, &answer) {
                Ok(x) if x.starts == 1 && x.rounds > 5 && (x.cached > 0) == hit => {
                    println!("woken {woken}, {name}: {x:?}");
                }
                other => {
                    bad.push(format!("woken {woken}, {name}: {other:?}"));
                    s = scheduler(woken);
                    h = NgramLookupDrafter::new(7, 1, 3);
                    run(&mut s, &mut h, &a, &answer).unwrap();
                }
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn without_lookup_nothing_changes() {
    assert!(!spec_lookup_requested(FAMILY));
    let seeds = [(0, vec![5, 6, 7])];
    let step = |p, f| history_seed_step(Some(&accel(p)), f, &seeds).map(|s| s.token_ids);
    assert_eq!(step(SpecAccelPolicy::DSparkMarkov, FAMILY), None);
    assert_eq!(
        history_seed_step(None, FAMILY, &seeds).map(|s| s.num_seqs),
        None
    );
    let other = ModelFamily::Qwen35Dense;
    assert_eq!(
        step(SpecAccelPolicy::NgramLookup, other),
        Some(vec![5, 6, 7])
    );
    for woken in [false, true] {
        let mut s = scheduler(woken);
        let (p, answer) = (text(2_000, 100), text(4_000, 10));
        for _ in 0..2 {
            let (tx, _rx) = mpsc::unbounded_channel();
            s.enqueue(GenerateRequest {
                lora_adapter: None,
                id: 1,
                prompt_tokens: p.clone(),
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
            });
            while let Some(ScheduledWork::Standard(x)) = s.schedule_next() {
                assert!(x.ngram_prefix_seeds.is_empty(), "woken {woken}");
                s.commit_step(&x, &answer[..1], &tokenizer());
            }
        }
        assert!(s.prefix_cache_hit_tokens() > 0, "woken {woken}");
    }
}
