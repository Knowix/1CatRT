// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — scheduler tests of solo drafting (`ONECAT_DSV41_SPEC_SOLO`).

use onecat_kv::PagedKvPool;
use onecat_models::SpecSolo;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const K: usize = 4;
const EOS: i32 = 127;

pub(super) fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..128u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

pub(super) fn req(
    id: u64,
    prompt_len: usize,
    max_tokens: usize,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let prompt = (0..prompt_len)
        .map(|i| ((id as usize * 13 + i * 7) % 100) as i32 + 1)
        .collect();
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
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

/// DSV41-like scheduler: MAX_CONC `conc`, K = 4, the runner's draft batch `draft_batch`, solo as given.
pub(super) fn sched(
    conc: usize,
    draft_batch: usize,
    max_context: usize,
    solo: Option<SpecSolo>,
) -> ContinuousScheduler {
    let kv = PagedKvPool::new(8_192, 16, true);
    let gdn = conc + 2 + conc * (K + 1);
    ContinuousScheduler::new(
        kv,
        gdn,
        conc,
        64,
        max_context,
        false,
        K,
        draft_batch,
        vec![EOS],
    )
    .with_model_family(ModelFamily::DeepseekV41)
    .with_spec_dynamic(false)
    .with_spec_solo(solo)
}

pub(super) fn lean(max_kv: usize) -> Option<SpecSolo> {
    Some(SpecSolo {
        lean: true,
        max_kv,
        multi: 1,
        widths: false,
        widths_pin: 0,
    })
}

/// One work item, committed with fixed tokens. Returns a short label: `P`, `D a,b`, `R a`.
fn step(s: &mut ContinuousScheduler, tok: &Tokenizer) -> String {
    match s.schedule_next() {
        Some(ScheduledWork::Standard(st)) => {
            let ids: Vec<String> = st.seqs.iter().map(|m| m.seq_id.to_string()).collect();
            let label = if st.input.is_pure_decode {
                format!("D {}", ids.join(","))
            } else {
                format!("P {}", ids.join(","))
            };
            s.commit_step(&st, &vec![10; st.seqs.len()], tok);
            label
        }
        Some(ScheduledWork::MtpRound(r)) => {
            let ids: Vec<String> = r.seq_ids.iter().map(u64::to_string).collect();
            let b = r.seq_ids.len();
            let drafts = vec![20; b * K];
            let verify = vec![20; b * (K + 1)];
            s.commit_mtp_round(&r, &drafts, &verify, Some(b), tok);
            format!("R {}", ids.join(","))
        }
        None => "-".to_string(),
    }
}

fn run_until(s: &mut ContinuousScheduler, tok: &Tokenizer, n: usize) -> Vec<String> {
    (0..n).map(|_| step(s, tok)).collect()
}

#[test]
fn second_writer_turns_rounds_into_shared_plain_steps_and_back() {
    let tok = dummy_tokenizer();
    let mut s = sched(5, 1, 4_096, lean(4_096));
    let (a, _ra) = req(1, 8, 400);
    s.enqueue(a);
    let t = run_until(&mut s, &tok, 4);
    assert_eq!(t, ["P 1", "R 1", "R 1", "R 1"]);
    // B joins in the middle of A's answer and writes 12 tokens.
    let (b, _rb) = req(2, 8, 12);
    s.enqueue(b);
    let t = run_until(&mut s, &tok, 16);
    let first_b = t.iter().position(|x| x == "P 2").expect("B's prompt");
    for x in &t[first_b + 1..] {
        assert!(x == "D 1,2" || x == "R 1", "{t:?}");
    }
    let shared = t.iter().filter(|x| *x == "D 1,2").count();
    assert_eq!(
        shared, 11,
        "B's 11 decode tokens in shared plain steps: {t:?}"
    );
    // B is done: A drafts again in the same answer.
    assert_eq!(t.last().unwrap(), "R 1", "{t:?}");
    assert_eq!(s.running_count(), 1);
}

#[test]
fn without_solo_the_chat_never_drafts_again_after_a_plain_step() {
    // Today's rules, kept when the switch is off. (1) Draft batch 1: the second chat gets no draft slot and the
    // two take turns, a round for A and a plain step for B.
    let tok = dummy_tokenizer();
    let mut s = sched(5, 1, 4_096, None);
    let (a, _ra) = req(1, 8, 400);
    s.enqueue(a);
    assert_eq!(run_until(&mut s, &tok, 2), ["P 1", "R 1"]);
    let (b, _rb) = req(2, 8, 6);
    s.enqueue(b);
    let t = run_until(&mut s, &tok, 8);
    assert_eq!(t[..5], ["P 2", "R 1", "D 2", "R 1", "D 2"], "{t:?}");
    // (2) Draft batch 2 but verify graphs for one chat only: two drafting writers fall back to a plain step,
    // which clears `mtp_ready`, so A stays plain for the rest of its answer after B has left.
    for (solo, again) in [(None, false), (lean(4_096), true)] {
        let mut s = sched(5, 2, 4_096, solo).with_captured_spec_ks(vec![(1, vec![K])]);
        let (a, _ra) = req(1, 8, 400);
        s.enqueue(a);
        assert_eq!(run_until(&mut s, &tok, 2), ["P 1", "R 1"]);
        let (b, _rb) = req(2, 8, 4);
        s.enqueue(b);
        let t = run_until(&mut s, &tok, 20);
        assert!(t.contains(&"D 1,2".to_string()), "{solo:?}: {t:?}");
        let after_b = t.iter().rposition(|x| x.contains('2')).unwrap();
        let tail = &t[after_b + 1..];
        let want = if again { "R 1" } else { "D 1" };
        assert!(
            !tail.is_empty() && tail.iter().all(|x| x == want),
            "{solo:?}: {t:?}"
        );
    }
}

#[test]
fn every_chat_gets_a_draft_slot_with_solo() {
    let tok = dummy_tokenizer();
    for (solo, want) in [(lean(4_096), 5usize), (None, 1)] {
        let mut s = sched(5, 1, 4_096, solo);
        let mut slots = Vec::new();
        let mut keep = Vec::new();
        for id in 1..=5u64 {
            let (r, rx) = req(id, 8, 50);
            keep.push(rx);
            s.enqueue(r);
        }
        for _ in 0..12 {
            if let Some(ScheduledWork::Standard(st)) = s.schedule_next() {
                if !st.input.is_pure_decode {
                    slots.extend(st.input.mtp_seq_slots.iter().copied().filter(|&x| x >= 0));
                }
                s.commit_step(&st, &vec![10; st.seqs.len()], &tok);
            }
        }
        slots.sort_unstable();
        slots.dedup();
        assert_eq!(slots.len(), want, "{solo:?}: {slots:?}");
        assert!(slots.iter().all(|&x| (0..5).contains(&x)));
    }
}

#[test]
fn no_round_above_max_kv() {
    let tok = dummy_tokenizer();
    // 8 prompt tokens; rounds need kv + K + 1 <= 30, so they stop near kv 25.
    let mut s = sched(5, 1, 4_096, lean(30));
    let (a, _ra) = req(1, 8, 60);
    s.enqueue(a);
    let t = run_until(&mut s, &tok, 40);
    let last_round = t.iter().rposition(|x| x == "R 1").unwrap();
    assert!(
        t[last_round + 1..].iter().all(|x| x == "D 1" || x == "-"),
        "{t:?}"
    );
    let kv = s.running.first().map_or(usize::MAX, |q| q.kv_len);
    assert!(kv > 25 || s.running.is_empty(), "kv {kv}");
}

#[test]
fn off_and_without_mtp_nothing_changes() {
    let s = sched(5, 1, 4_096, None);
    assert_eq!(s.spec_solo(), None);
    assert_eq!(s.mtp_slot_cap(), 1);
    assert_eq!(s.free_mtp_slots.len(), 1);
    let kv = PagedKvPool::new(64, 16, true);
    let s = ContinuousScheduler::new(kv, 8, 5, 64, 4_096, false, 0, 0, vec![EOS])
        .with_spec_solo(lean(9));
    assert_eq!(s.spec_solo(), None, "no MTP: solo stays off");
    let s = sched(5, 1, 4_096, lean(4_096));
    assert_eq!(s.mtp_slot_cap(), 5);
    assert_eq!(s.free_mtp_slots.len(), 5);
    assert!(s.solo_kv_fits(4_091, K) && !s.solo_kv_fits(4_092, K));
}
