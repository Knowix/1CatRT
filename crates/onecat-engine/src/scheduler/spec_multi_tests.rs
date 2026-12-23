// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-multi-draft — scheduler tests of shared draft rounds (`ONECAT_DSV41_SPEC_MULTI`).

use std::sync::Arc;

use onecat_models::SpecSolo;
use tokenizers::Tokenizer;

use super::spec_multi::{MULTI_PROBE, MULTI_START, MultiGate, multi_theta};
use super::spec_solo_tests::{dummy_tokenizer, req, sched};
use super::{ContinuousScheduler, ScheduledWork};
use crate::request::TokenMaskProvider;

const K: usize = 4;

fn multi(n: usize, max_kv: usize) -> Option<SpecSolo> {
    Some(SpecSolo {
        lean: true,
        max_kv,
        multi: n,
        widths: false,
    })
}

/// One work item, committed. Rounds accept every draft when `accept`, none otherwise. Labels: `P a`, `D a,b`, `R a,b`.
fn step(s: &mut ContinuousScheduler, tok: &Tokenizer, accept: bool) -> String {
    match s.schedule_next() {
        Some(ScheduledWork::Standard(st)) => {
            let ids: Vec<String> = st.seqs.iter().map(|m| m.seq_id.to_string()).collect();
            let kind = if st.input.is_pure_decode { "D" } else { "P" };
            s.commit_step(&st, &vec![10; st.seqs.len()], tok);
            format!("{kind} {}", ids.join(","))
        }
        Some(ScheduledWork::MtpRound(r)) => {
            let ids: Vec<String> = r.seq_ids.iter().map(u64::to_string).collect();
            let b = r.seq_ids.len();
            let drafts = vec![20; b * K];
            let verify = vec![if accept { 20 } else { 21 }; b * (K + 1)];
            s.commit_mtp_round(&r, &drafts, &verify, Some(b), tok);
            format!("R {}", ids.join(","))
        }
        None => "-".to_string(),
    }
}

fn run(s: &mut ContinuousScheduler, tok: &Tokenizer, n: usize, accept: bool) -> Vec<String> {
    (0..n).map(|_| step(s, tok, accept)).collect()
}

fn count(t: &[String], label: &str) -> usize {
    t.iter().filter(|x| *x == label).count()
}

#[test]
fn off_keeps_w27_plain_steps() {
    // Switch off (`multi` 1, draft batch 1): two or three writers always share a plain step.
    let tok = dummy_tokenizer();
    let mut s = sched(3, 1, 4_096, multi(1, 4_096));
    let mut keep = Vec::new();
    for id in 1..=3 {
        let (r, rx) = req(id, 8, 60);
        keep.push(rx);
        s.enqueue(r);
    }
    let t = run(&mut s, &tok, 40, true);
    assert!(
        t.iter().all(|x| !x.starts_with("R ") || !x.contains(',')),
        "{t:?}"
    );
    assert!(count(&t, "D 1,2,3") > 20, "{t:?}");
}

#[test]
fn two_and_three_writers_share_rounds() {
    let tok = dummy_tokenizer();
    for n in [2usize, 3] {
        let mut s = sched(3, n, 4_096, multi(n, 4_096));
        let mut keep = Vec::new();
        for id in 1..=n as u64 {
            let (r, rx) = req(id, 8, 200);
            keep.push(rx);
            s.enqueue(r);
        }
        let t = run(&mut s, &tok, 30, true);
        let all = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
        let shared = count(&t, &format!("R {all}"));
        assert!(shared >= 20, "{n} writers: {t:?}");
        assert_eq!(count(&t, &format!("D {all}")), 0, "{n} writers: {t:?}");
        assert_eq!(s.multi_gate.rounds as usize, shared);
    }
}

#[test]
fn more_writers_than_the_switch_go_plain() {
    let tok = dummy_tokenizer();
    let mut s = sched(4, 3, 4_096, multi(3, 4_096));
    let mut keep = Vec::new();
    for id in 1..=4 {
        let (r, rx) = req(id, 8, 60);
        keep.push(rx);
        s.enqueue(r);
    }
    let t = run(&mut s, &tok, 30, true);
    assert!(
        t.iter().all(|x| !x.starts_with("R ") || !x.contains(',')),
        "{t:?}"
    );
    assert!(count(&t, "D 1,2,3,4") > 15, "{t:?}");
}

#[test]
fn join_and_leave() {
    let tok = dummy_tokenizer();
    let mut s = sched(3, 3, 4_096, multi(3, 4_096));
    let (a, _ra) = req(1, 8, 400);
    let (b, _rb) = req(2, 8, 400);
    s.enqueue(a);
    s.enqueue(b);
    let t = run(&mut s, &tok, 8, true);
    assert_eq!(t.last().unwrap(), "R 1,2", "{t:?}");
    // C joins: its prompt is read on its own (C is no writer while it reads), then three chats draft together.
    let (c, _rc) = req(3, 8, 30);
    s.enqueue(c);
    let t = run(&mut s, &tok, 6, true);
    let p = t
        .iter()
        .position(|x| x.starts_with("P ") && x.contains('3'))
        .expect("C's prompt");
    assert!(t[..p].iter().all(|x| x == "R 1,2"), "{t:?}");
    assert!(
        p + 1 < t.len() && t[p + 1..].iter().all(|x| x == "R 1,2,3"),
        "{t:?}"
    );
    // C leaves (30 tokens): A and B draft together again in the same answers.
    let t = run(&mut s, &tok, 10, true);
    assert_eq!(s.running_count(), 2, "{t:?}");
    assert_eq!(t.last().unwrap(), "R 1,2", "{t:?}");
}

#[test]
fn sampled_or_logprob_writers_send_everyone_to_plain_steps() {
    let tok = dummy_tokenizer();
    for kind in ["temperature", "logprobs"] {
        let mut s = sched(3, 3, 4_096, multi(3, 4_096));
        let (a, _ra) = req(1, 8, 400);
        let (mut b, _rb) = req(2, 8, 12);
        match kind {
            "temperature" => b.sampling.temperature = 0.7,
            _ => {
                b.sampling.logprobs = true;
                b.sampling.top_logprobs = 2;
            }
        }
        s.enqueue(a);
        s.enqueue(b);
        let t = run(&mut s, &tok, 20, true);
        let last_b = t.iter().rposition(|x| x.contains('2')).unwrap();
        assert!(
            t[..=last_b].iter().all(|x| !x.contains("R 1,2")),
            "{kind}: {t:?}"
        );
        assert!(t[..=last_b].contains(&"D 1,2".to_string()), "{kind}: {t:?}");
        // B is done: A drafts alone (W27).
        assert_eq!(t.last().unwrap(), "R 1", "{kind}: {t:?}");
    }
}

struct SpecMask;
impl TokenMaskProvider for SpecMask {
    fn allowed_token_mask(&self, _prefix: &str, vocab_size: usize) -> Option<Vec<u8>> {
        Some(vec![1u8; vocab_size])
    }

    fn spec_verify_bitmasks(
        &self,
        _prefix: &str,
        draft_tokens: &[i32],
        vocab_size: usize,
    ) -> Option<Vec<Option<Vec<u32>>>> {
        Some(vec![
            Some(vec![u32::MAX; vocab_size.div_ceil(32)]);
            draft_tokens.len() + 1
        ])
    }
}

#[test]
fn tool_grammar_writers_send_everyone_to_plain_steps() {
    let tok = dummy_tokenizer();
    let mut s = sched(3, 3, 4_096, multi(3, 4_096));
    let (a, _ra) = req(1, 8, 400);
    let (mut b, _rb) = req(2, 8, 12);
    b.token_mask = Some(Arc::new(SpecMask));
    s.enqueue(a);
    s.enqueue(b);
    let t = run(&mut s, &tok, 20, true);
    let last_b = t.iter().rposition(|x| x.contains('2')).unwrap();
    assert!(t[..=last_b].iter().all(|x| !x.contains("R 1,2")), "{t:?}");
    assert_eq!(t.last().unwrap(), "R 1", "{t:?}");
}

#[test]
fn chats_past_the_verify_graphs_decode_plain() {
    // max_kv 40: a chat whose next round would pass 40 tokens is no drafter; the other writer goes plain with it.
    let tok = dummy_tokenizer();
    let mut s = sched(3, 2, 4_096, multi(2, 40));
    let (a, _ra) = req(1, 8, 200);
    let (b, _rb) = req(2, 24, 200);
    s.enqueue(a);
    s.enqueue(b);
    let t = run(&mut s, &tok, 40, true);
    assert!(t.contains(&"R 1,2".to_string()), "{t:?}");
    let first_plain = t
        .iter()
        .position(|x| x == "D 1,2")
        .expect("plain after the cap");
    assert!(t[first_plain..].iter().all(|x| x == "D 1,2"), "{t:?}");
}

#[test]
fn gate_closes_on_rejected_drafts_and_probes() {
    let tok = dummy_tokenizer();
    let mut s = sched(2, 2, 4_096, multi(2, 4_096));
    let (a, _ra) = req(1, 8, 2_000);
    let (b, _rb) = req(2, 8, 2_000);
    s.enqueue(a);
    s.enqueue(b);
    // Nothing accepted: EWMA 1.5 -> below 0.6 after 3 rounds, then plain steps and one probe every 33 steps.
    let t = run(&mut s, &tok, 3 + 3 + 2 * (MULTI_PROBE as usize + 1), false);
    let rounds: Vec<usize> = t
        .iter()
        .enumerate()
        .filter(|(_, x)| *x == "R 1,2")
        .map(|(i, _)| i)
        .collect();
    assert!(rounds.len() >= 3 + 2 && rounds.len() <= 3 + 3, "{t:?}");
    let gaps: Vec<usize> = rounds.windows(2).map(|w| w[1] - w[0]).collect();
    assert!(
        gaps.iter().any(|&g| g == MULTI_PROBE as usize + 1),
        "probe every {} plain steps: {gaps:?}",
        MULTI_PROBE
    );
    assert!(s.multi_gate.gated >= 2 * MULTI_PROBE as u64, "{t:?}");
}

#[test]
fn per_chat_widths_keep_the_gate_open() {
    // W30 B1: with `SpecSolo::widths` every shared round runs, even when nothing is accepted (the runner gives weak
    // chats width 0 instead).
    let tok = dummy_tokenizer();
    let solo = Some(SpecSolo {
        lean: true,
        max_kv: 4_096,
        multi: 2,
        widths: true,
    });
    let mut s = sched(2, 2, 4_096, solo);
    let (a, _ra) = req(1, 8, 2_000);
    let (b, _rb) = req(2, 8, 2_000);
    s.enqueue(a);
    s.enqueue(b);
    let t = run(&mut s, &tok, 3 + 3 + 40, false);
    let first = t.iter().position(|x| x == "R 1,2").expect("a shared round");
    assert!(t[first..].iter().all(|x| x == "R 1,2"), "{t:?}");
    assert_eq!(s.multi_gate.gated, 0);
}

#[test]
fn gate_math() {
    let mut g = MultiGate::default();
    assert_eq!(g.ewma_of(7), MULTI_START);
    assert!(g.open(&[1, 2]) && g.open(&[1, 2, 3]));
    g.observe(1, 0);
    assert!((g.ewma_of(1) - 1.05).abs() < 1e-6);
    for _ in 0..10 {
        g.observe(1, 0);
        g.observe(2, 0);
    }
    assert!(!g.open(&[1, 2]));
    // A third, fresh chat lifts the mean, but 3 writers need 0.75.
    let mean3 = (g.ewma_of(1) + g.ewma_of(2) + MULTI_START) / 3.0;
    assert_eq!(g.open(&[1, 2, 3]), mean3 >= multi_theta(3));
    g.retain(|id| id != 1);
    assert_eq!(g.ewma_of(1), MULTI_START);
    assert_eq!((multi_theta(2), multi_theta(3)), (0.6, 0.75));
}
