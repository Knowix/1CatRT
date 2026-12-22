// SPDX-License-Identifier: Apache-2.0
//! W25 answer snapshots: scheduler-level tests (no GPU). A decode step whose sequence length
//! reaches a multiple of the interval carries one state copy; its commit adds the answer's KV
//! blocks and a chained checkpoint; the next turn of the chat restores the deepest one.

use onecat_kv::{CheckpointTier, PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::super::vision_prefix::last_block_hash_for_prefix;
use super::super::{ContinuousScheduler, ScheduledWork};
use super::{
    ANSWER_SNAPSHOT_EVERY_ENV, AnswerParent, SeqAnswerSnap, answer_snapshot_every_at_start,
    chain_answer_snapshot, check_answer_snapshot_drafter, drafter_refusal, parse_every,
    setup_refusal,
};

#[path = "answer_snap_cp46_tests.rs"]
mod cp46;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const BS: usize = 16;
const ACTIVE_GDN_SLOTS: usize = 8;
const PREFIX_GDN_START: i32 = 8;
const EOS: i32 = 63;
const THINK_END: i32 = 9;

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

fn make_req(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
) -> (
    GenerateRequest,
    CancellationToken,
    mpsc::UnboundedReceiver<TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    let cancel = CancellationToken::new();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: prompt,
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: cancel.clone(),
            tx,
        },
        cancel,
        rx,
    )
}

fn sched(prefix_slots: usize, every: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(512, BS, true);
    ContinuousScheduler::new(
        kv,
        ACTIVE_GDN_SLOTS,
        4,
        4096,
        262_144,
        true,
        0,
        0,
        vec![EOS],
    )
    .with_hybrid_prefix_cache(PREFIX_GDN_START, prefix_slots)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    )
    .with_answer_snapshots(every, Some(THINK_END))
}

fn doc(seed: i32, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i as i32 * 7 + seed * 13) % 50) + 10)
        .collect()
}

/// Generated token `k` (0-based) of the answer: `</think>` at `think_at`, else a filler.
fn answer_tok(k: usize, think_at: Option<usize>) -> i32 {
    if think_at == Some(k) {
        THINK_END
    } else {
        ((k as i32 * 5) % 40) + 11
    }
}

#[derive(Default, Debug)]
struct Run {
    /// `(token_count of the save, dst slot)` for every answer save copied in a decode step.
    decode_saves: Vec<(usize, i32)>,
    /// Save copies seen in prefill steps.
    prefill_saves: usize,
    restores: Vec<i32>,
    cached_tokens: usize,
    all_tokens: Vec<i32>,
}

/// Runs one request to completion; the model "writes" `answer_tok(k)` for its k-th token.
fn run(
    s: &mut ContinuousScheduler,
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    think_at: Option<usize>,
) -> Run {
    let tok = dummy_tokenizer();
    let (req, _cancel, mut rx) = make_req(id, prompt, max_tokens);
    s.enqueue(req);
    let mut r = Run::default();
    let mut generated = 0usize;
    while let Some(work) = s.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("no speculative rounds in this test");
        };
        r.restores
            .extend(step.restore_gdn_copies.iter().map(|&(src, _)| src));
        if step.input.is_pure_decode {
            assert_eq!(step.save_gdn_copies.len(), step.pending_gdn_saves.len());
            for (&(_, dst), &(_, tc, dst2, _, tier)) in step
                .save_gdn_copies
                .iter()
                .zip(step.pending_gdn_saves.iter())
            {
                assert_eq!(dst, dst2);
                assert_eq!(tier, CheckpointTier::Endpoint);
                r.decode_saves.push((tc, dst));
            }
        } else {
            r.prefill_saves += step.save_gdn_copies.len();
        }
        if let Some(seq) = s.running.iter().find(|q| q.req.id == id) {
            r.all_tokens = seq.all_tokens.clone();
        }
        let sampled: Vec<i32> = step
            .seqs
            .iter()
            .map(|m| {
                if m.produces_output {
                    let t = answer_tok(generated, think_at);
                    generated += 1;
                    t
                } else {
                    0
                }
            })
            .collect();
        s.commit_step(&step, &sampled, &tok);
    }
    while let Ok(out) = rx.try_recv() {
        r.cached_tokens = r.cached_tokens.max(out.cached_tokens);
    }
    r
}

fn hash_of(tokens: &[i32]) -> u64 {
    last_block_hash_for_prefix(tokens, &[], 0, BS).unwrap()
}

#[test]
fn switch_parse_is_strict() {
    for v in [None, Some(""), Some("0")] {
        assert_eq!(parse_every(v, BS), Ok(0), "{v:?}");
    }
    assert_eq!(parse_every(Some("16"), BS), Ok(16));
    assert_eq!(parse_every(Some("64"), BS), Ok(64));
    assert_eq!(parse_every(Some("8192"), BS), Ok(8192));
    for v in [
        "24", "8", "-16", "+64", " 32 ", "32 ", "064", "00", "abc", "1e3", "64k", "true", "on",
    ] {
        let err = parse_every(Some(v), BS).expect_err(v);
        assert!(err.starts_with(ANSWER_SNAPSHOT_EVERY_ENV), "{err}");
        assert!(err.contains(&format!("{v:?}")), "{err}");
    }
    assert!(parse_every(Some("64"), 0).is_err(), "no block size: refuse");
}

#[test]
fn drafter_with_its_own_snapshot_copy_is_refused_only_when_the_switch_is_on() {
    assert_eq!(drafter_refusal(0, false), Ok(()));
    assert_eq!(
        drafter_refusal(0, true),
        Ok(()),
        "switch off: any drafter is fine"
    );
    assert_eq!(
        drafter_refusal(64, false),
        Ok(()),
        "DeepSeek-V4.1: no drafter copy"
    );
    let err = drafter_refusal(64, true).unwrap_err();
    assert!(
        err.starts_with(&format!("{ANSWER_SNAPSHOT_EVERY_ENV}=64")),
        "{err}"
    );
    assert!(err.contains("DFlash-2") && err.contains("stale"), "{err}");
}

#[test]
fn pp_mode_and_unchecked_families_are_refused_only_when_the_switch_is_on() {
    assert_eq!(setup_refusal(0, 4, false), Ok(()), "off: any setup");
    assert_eq!(
        setup_refusal(64, 1, true),
        Ok(()),
        "DeepSeek-V4.1, single node"
    );
    let pp = setup_refusal(64, 2, true).unwrap_err();
    assert!(
        pp.contains("pipeline-parallel") && pp.contains("pp_size=2"),
        "{pp}"
    );
    let fam = setup_refusal(64, 1, false).unwrap_err();
    assert!(fam.contains("DeepSeek-V4.1 only"), "{fam}");
    assert!(onecat_plan::ModelFamily::DeepseekV41.answer_snapshots_checked());
    assert!(!onecat_plan::ModelFamily::Qwen35Dense.answer_snapshots_checked());
}

/// The start checks read the real environment, so they agree with the pure rules for whatever
/// the test run sets: unset -> off, `64` -> on, a wrong value -> refused by both checks.
#[test]
fn start_checks_follow_the_strict_parse_of_the_environment() {
    let raw = std::env::var(ANSWER_SNAPSHOT_EVERY_ENV).ok();
    let expect = parse_every(raw.as_deref(), BS);
    let got = answer_snapshot_every_at_start(BS, 1, true).map_err(|e| e.to_string());
    assert_eq!(got, expect);
    let keeps = check_answer_snapshot_drafter(BS, true).map_err(|e| e.to_string());
    let free = check_answer_snapshot_drafter(BS, false).map_err(|e| e.to_string());
    match expect {
        Ok(0) => assert!(keeps.is_ok() && free.is_ok()),
        Ok(n) => {
            assert_eq!(keeps, drafter_refusal(n, true));
            assert!(free.is_ok());
        }
        Err(e) => assert!(keeps == Err(e.clone()) && free == Err(e)),
    }
}

#[test]
fn off_plans_no_decode_saves_and_commits_no_answer_blocks() {
    let mut s = sched(8, 0);
    assert_eq!(s.answer_snapshot_every(), 0);
    let prompt = doc(1, 40);
    let r = run(&mut s, 1, prompt, 60, None);
    assert!(r.decode_saves.is_empty());
    // Only the prompt's own snapshot exists, nothing beyond the prompt is in the cache.
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.len(), 1);
    assert!(!s.kv_pool.contains_prefix_hash(hash_of(&r.all_tokens[..48])));
}

#[test]
fn on_saves_at_every_multiple_inside_the_answer_and_chains_them() {
    let mut s = sched(8, 16);
    let prompt = doc(2, 40);
    let r = run(&mut s, 1, prompt.clone(), 60, None);
    // 40 prompt tokens + 60 written; the last written token is never fed: states at 48..=96.
    let tcs: Vec<usize> = r.decode_saves.iter().map(|&(tc, _)| tc).collect();
    assert_eq!(tcs, vec![48, 64, 80, 96]);
    assert_eq!(
        r.all_tokens.len(),
        99,
        "captured before the 60th token is staged"
    );
    let hc = s.hybrid_cache.as_ref().unwrap();
    for &tc in &tcs {
        let h = hash_of(&r.all_tokens[..tc]);
        let e = hc.get(h).expect("answer snapshot committed");
        assert_eq!(e.token_count, tc);
        assert!(
            s.kv_pool.contains_prefix_hash(h),
            "KV blocks up to {tc} committed"
        );
    }
    // Each one demotes the previous; the last stays an Endpoint; the prompt snapshot stays.
    let tier = |tc: usize| hc.get(hash_of(&r.all_tokens[..tc])).unwrap().tier;
    assert_eq!(tier(48), CheckpointTier::Superseded);
    assert_eq!(tier(64), CheckpointTier::Superseded);
    assert_eq!(tier(80), CheckpointTier::Superseded);
    assert_eq!(tier(96), CheckpointTier::Endpoint);
    assert_eq!(
        hc.get(hash_of(&prompt[..32])).unwrap().tier,
        CheckpointTier::Endpoint
    );
}

#[test]
fn next_turn_restores_the_deepest_answer_snapshot() {
    let mut s = sched(8, 16);
    let prompt = doc(3, 40);
    let r1 = run(&mut s, 1, prompt, 60, None);
    let mut turn2 = r1.all_tokens.clone();
    turn2.extend(doc(4, 21)); // tool result + next turn header
    let r2 = run(&mut s, 2, turn2, 4, None);
    assert_eq!(r2.cached_tokens, 96, "restored at the last answer snapshot");
    assert_eq!(r2.restores.len(), 1);
    let (_, slot96) = *r1.decode_saves.last().unwrap();
    assert_eq!(r2.restores[0], slot96);
}

#[test]
fn a_different_answer_end_falls_back_to_the_last_matching_snapshot() {
    let mut s = sched(8, 16);
    let prompt = doc(5, 40);
    let r1 = run(&mut s, 1, prompt, 60, None);
    // The client sends back a history that differs from token 70 on: snapshots at 80 and 96 do
    // not match; 64 does, but it was superseded (still restorable while it is in the cache).
    let mut turn2 = r1.all_tokens[..70].to_vec();
    turn2.extend(doc(6, 50));
    let r2 = run(&mut s, 2, turn2, 2, None);
    assert_eq!(r2.cached_tokens, 64);
}

#[test]
fn think_point_stays_an_endpoint() {
    let mut s = sched(8, 16);
    let prompt = doc(7, 40);
    // `</think>` is generated token 30 = sequence position 70; saves at 48, 64 | 80, 96.
    let r = run(&mut s, 1, prompt, 60, Some(30));
    assert_eq!(r.all_tokens[70], THINK_END);
    let hc = s.hybrid_cache.as_ref().unwrap();
    let tier = |tc: usize| hc.get(hash_of(&r.all_tokens[..tc])).unwrap().tier;
    assert_eq!(tier(48), CheckpointTier::Superseded);
    assert_eq!(tier(64), CheckpointTier::Endpoint, "think point kept");
    assert_eq!(tier(80), CheckpointTier::Superseded);
    assert_eq!(tier(96), CheckpointTier::Endpoint);

    // A client that keeps the thinking but rewrites the rest restores the think point.
    let mut turn2 = r.all_tokens[..71].to_vec();
    turn2.extend(doc(8, 40));
    let r2 = run(&mut s, 2, turn2, 2, None);
    assert_eq!(r2.cached_tokens, 64);
}

#[test]
fn answer_saves_never_evict_live_prompt_snapshots_of_other_chats() {
    // Two prefix slots: both taken by live prompt snapshots of two other chats.
    let mut s = sched(2, 16);
    let a = run(&mut s, 1, doc(10, 40), 1, None);
    let b = run(&mut s, 2, doc(11, 40), 1, None);
    assert_eq!(a.prefill_saves + b.prefill_saves, 2);
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert_eq!(hc.free_gdn_slots(), 0);
    let ha = hash_of(&doc(10, 40)[..32]);
    let hb = hash_of(&doc(11, 40)[..32]);
    assert!(hc.contains(ha) && hc.contains(hb));

    // A third chat with a short prompt (no prompt snapshot) writes 60 tokens: no slot is free,
    // nothing is superseded, so no answer snapshot is taken and the two others stay.
    let c = run(&mut s, 3, doc(12, 12), 60, None);
    assert!(c.decode_saves.is_empty());
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert!(hc.contains(ha) && hc.contains(hb));
}

#[test]
fn own_superseded_snapshots_are_reused_with_few_slots() {
    // Three slots: prompt snapshot + two answer snapshots in flight at most.
    let mut s = sched(3, 16);
    let r = run(&mut s, 1, doc(13, 40), 120, None);
    let tcs: Vec<usize> = r.decode_saves.iter().map(|&(tc, _)| tc).collect();
    assert_eq!(tcs, vec![48, 64, 80, 96, 112, 128, 144]);
    let hc = s.hybrid_cache.as_ref().unwrap();
    assert!(hc.contains(hash_of(&r.all_tokens[..144])));
    assert!(
        hc.contains(hash_of(&doc(13, 40)[..32])),
        "prompt snapshot kept"
    );
}

#[test]
fn aborted_decode_step_returns_its_answer_slot() {
    let mut s = sched(8, 16);
    let tok = dummy_tokenizer();
    let (req, cancel, _rx) = make_req(1, doc(14, 40), 60);
    s.enqueue(req);
    let mut generated = 0usize;
    loop {
        let Some(ScheduledWork::Standard(step)) = s.schedule_next() else {
            panic!("request ended before its first answer snapshot");
        };
        if step.input.is_pure_decode && !step.save_gdn_copies.is_empty() {
            let free_before = s.hybrid_cache.as_ref().unwrap().free_gdn_slots();
            cancel.cancel();
            s.commit_aborted_step(&step);
            let hc = s.hybrid_cache.as_ref().unwrap();
            assert_eq!(hc.free_gdn_slots(), free_before + 1);
            assert!(s.running.is_empty());
            return;
        }
        let sampled: Vec<i32> = step
            .seqs
            .iter()
            .map(|m| {
                if m.produces_output {
                    generated += 1;
                    answer_tok(generated, None)
                } else {
                    0
                }
            })
            .collect();
        s.commit_step(&step, &sampled, &tok);
    }
}

#[test]
fn incremental_hash_equals_the_full_prefix_hash() {
    let mut s = sched(8, 16);
    let r = run(&mut s, 1, doc(15, 40), 60, None);
    let hc = s.hybrid_cache.as_ref().unwrap();
    for (tc, _) in r.decode_saves {
        let full = last_block_hash_for_prefix(&r.all_tokens[..tc], &[], 0, BS).unwrap();
        assert!(hc.contains(full), "save at {tc} uses the radix hash");
    }
}

#[test]
fn chain_rules() {
    let tokens: Vec<i32> = (0..200)
        .map(|i| if i == 90 { THINK_END } else { 20 })
        .collect();
    let mut st = SeqAnswerSnap::default();
    let t = Some(THINK_END);
    assert_eq!(
        chain_answer_snapshot(&mut st, &tokens, 40, 64, 0xA, t),
        AnswerParent::None
    );
    assert_eq!(
        chain_answer_snapshot(&mut st, &tokens, 40, 80, 0xB, t),
        AnswerParent::Demote(0xA)
    );
    assert_eq!(
        chain_answer_snapshot(&mut st, &tokens, 40, 96, 0xC, t),
        AnswerParent::KeepThinkPoint(0xB)
    );
    assert!(st.think_kept);
    assert_eq!(
        chain_answer_snapshot(&mut st, &tokens, 40, 112, 0xD, t),
        AnswerParent::Demote(0xC)
    );
    // No think token known: plain chain.
    let mut st2 = SeqAnswerSnap::default();
    chain_answer_snapshot(&mut st2, &tokens, 40, 64, 0xA, None);
    assert_eq!(
        chain_answer_snapshot(&mut st2, &tokens, 40, 96, 0xC, None),
        AnswerParent::Demote(0xA)
    );
}

#[test]
fn two_chats_writing_together_each_get_their_own_chain() {
    let mut s = sched(8, 16);
    let tok = dummy_tokenizer();
    let (r1, _c1, _rx1) = make_req(1, doc(20, 40), 40);
    let (r2, _c2, _rx2) = make_req(2, doc(21, 56), 40);
    s.enqueue(r1);
    s.enqueue(r2);
    let mut saves: Vec<(u64, usize)> = Vec::new();
    let mut multi_row_save_steps = 0;
    let mut tokens: std::collections::HashMap<u64, Vec<i32>> = Default::default();
    let mut n = 0usize;
    while let Some(work) = s.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("no speculative rounds in this test");
        };
        if step.input.is_pure_decode {
            if step.seqs.len() > 1 && !step.pending_gdn_saves.is_empty() {
                multi_row_save_steps += 1;
            }
            saves.extend(step.pending_gdn_saves.iter().map(|&(id, tc, ..)| (id, tc)));
        }
        let sampled: Vec<i32> = step
            .seqs
            .iter()
            .map(|_| {
                n += 1;
                answer_tok(n, None)
            })
            .collect();
        s.commit_step(&step, &sampled, &tok);
        for q in &s.running {
            tokens.insert(q.req.id, q.all_tokens.clone());
        }
    }
    let of = |id: u64| -> Vec<usize> {
        saves
            .iter()
            .filter(|&&(i, _)| i == id)
            .map(|&(_, tc)| tc)
            .collect()
    };
    assert_eq!(of(1), vec![48, 64]);
    assert_eq!(of(2), vec![64, 80]);
    assert!(
        multi_row_save_steps > 0,
        "saves ride in steps with several rows"
    );
    let hc = s.hybrid_cache.as_ref().unwrap();
    for (id, tc) in saves {
        assert!(hc.contains(hash_of(&tokens[&id][..tc])));
    }
}
