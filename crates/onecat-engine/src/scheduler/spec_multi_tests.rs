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
        widths_pin: 0,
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

/// CP-89 P-2: one work item as `step`, a shared round answering as the runner does with per-chat widths: chat `i`
/// drafts `ws[i]` tokens (pads after them), `right[i]` of them right.
fn step_widths(
    s: &mut ContinuousScheduler,
    tok: &Tokenizer,
    ws: &[usize],
    right: &[usize],
) -> String {
    match s.schedule_next() {
        Some(ScheduledWork::MtpRound(r)) if r.seq_ids.len() >= 2 => {
            let ids: Vec<String> = r.seq_ids.iter().map(u64::to_string).collect();
            let b = r.seq_ids.len();
            let (mut drafts, mut verify) = (Vec::new(), Vec::new());
            for i in 0..b {
                for j in 0..K {
                    drafts.push(if j < ws[i] { 20 } else { -1 });
                }
                for j in 0..=K {
                    verify.push(if j > ws[i] {
                        -2
                    } else if j < right[i] {
                        20
                    } else {
                        21
                    });
                }
            }
            s.commit_mtp_round(&r, &drafts, &verify, Some(b), tok);
            format!("R {}", ids.join(","))
        }
        Some(ScheduledWork::MtpRound(r)) => {
            let drafts = vec![20; K];
            s.commit_mtp_round(&r, &drafts, &[21; K + 1], Some(1), tok);
            format!("R {}", r.seq_ids[0])
        }
        Some(ScheduledWork::Standard(st)) => {
            let ids: Vec<String> = st.seqs.iter().map(|m| m.seq_id.to_string()).collect();
            let kind = if st.input.is_pure_decode { "D" } else { "P" };
            s.commit_step(&st, &vec![10; st.seqs.len()], tok);
            format!("{kind} {}", ids.join(","))
        }
        None => "-".to_string(),
    }
}

fn widths_sched(
    n: usize,
) -> (
    ContinuousScheduler,
    Vec<tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>>,
) {
    let solo = Some(SpecSolo {
        lean: true,
        max_kv: 4_096,
        multi: n,
        widths: true,
        widths_pin: 0,
    });
    let mut s = sched(n, n, 4_096, solo);
    let mut keep = Vec::new();
    for id in 1..=n as u64 {
        let (r, rx) = req(id, 8, 3_000);
        keep.push(rx);
        s.enqueue(r);
    }
    (s, keep)
}

#[test]
fn per_chat_widths_share_every_round_while_drafts_pay() {
    // W30 B1: no EWMA gate. 3 writers, 8 rows, 3 of 5 drafts right: 6 tokens in 54.6 ms beat 3 in 28.6 ms.
    let tok = dummy_tokenizer();
    let (mut s, _keep) = widths_sched(3);
    let t: Vec<String> = (0..120)
        .map(|_| step_widths(&mut s, &tok, &[3, 1, 1], &[2, 1, 0]))
        .collect();
    let first = t
        .iter()
        .position(|x| x == "R 1,2,3")
        .expect("a shared round");
    assert!(t[first..].iter().all(|x| x == "R 1,2,3"), "{t:?}");
    assert_eq!(s.multi_gate.gated, 0);
    assert!(s.multi_gate.pay_of(3) > 1.0);
}

#[test]
fn per_chat_widths_floor_goes_back_to_plain_steps_and_probes() {
    // CP-89 P-2: nothing right. The cheapest round of 3 writers (4 rows, 37.9 ms for 3 tokens) pays 0.755 of the
    // plain step: pay 1.2 falls below 1.0 after 6 rounds, then plain steps with one probe every 33 steps.
    let tok = dummy_tokenizer();
    let (mut s, _keep) = widths_sched(3);
    let mut t: Vec<String> = Vec::new();
    while !t.iter().any(|x| x == "R 1,2,3") {
        t.push(step_widths(&mut s, &tok, &[1, 0, 0], &[0, 0, 0]));
        assert!(t.len() < 20, "{t:?}");
    }
    t.clear();
    t.extend(
        (0..5 + 2 * (MULTI_PROBE as usize + 1))
            .map(|_| step_widths(&mut s, &tok, &[1, 0, 0], &[0, 0, 0])),
    );
    assert!(
        t[..5].iter().all(|x| x == "R 1,2,3"),
        "6 rounds before the floor: {t:?}"
    );
    let rest = &t[5..];
    let probes: Vec<usize> = rest
        .iter()
        .enumerate()
        .filter(|(_, x)| *x == "R 1,2,3")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(
        probes,
        vec![MULTI_PROBE as usize, 2 * MULTI_PROBE as usize + 1],
        "{rest:?}"
    );
    assert_eq!(count(rest, "D 1,2,3"), 2 * MULTI_PROBE as usize, "{rest:?}");
    assert!(
        (s.multi_gate.pay_of(3) - 28.6 / 37.9).abs() < 1e-4,
        "a probe's own ratio: {}",
        s.multi_gate.pay_of(3)
    );
    // The text turns: the next probe accepts its draft (4 tokens in 37.9 ms pay 1.006) and the rounds are back.
    let t: Vec<String> = (0..MULTI_PROBE as usize + 1 + 20)
        .map(|_| step_widths(&mut s, &tok, &[1, 0, 0], &[1, 0, 0]))
        .collect();
    assert_eq!(
        count(&t[..MULTI_PROBE as usize], "D 1,2,3"),
        MULTI_PROBE as usize,
        "{t:?}"
    );
    assert!(
        t[MULTI_PROBE as usize..].iter().all(|x| x == "R 1,2,3"),
        "{t:?}"
    );
}

#[test]
fn per_chat_widths_floor_sees_a_round_that_left_the_per_chat_path() {
    // CP-89 P-2 + P-1: a round that verified K + 1 rows per chat (no pads) with nothing right counts as 10 rows.
    let tok = dummy_tokenizer();
    let (mut s, _keep) = widths_sched(2);
    let t = run(&mut s, &tok, 3 + 3 + 40, false);
    let shared = count(&t, "R 1,2");
    assert_eq!(shared, 3 + 1, "3 rounds to the floor, one probe: {t:?}");
    assert!(s.multi_gate.gated >= MULTI_PROBE as u64);
}

#[test]
fn floor_math() {
    use super::spec_multi::{WIDTHS_ALPHA, WIDTHS_FLOOR, WIDTHS_START};
    let mut g = MultiGate::default();
    assert_eq!((g.pay_of(2), g.pay_of(3)), (WIDTHS_START, WIDTHS_START));
    assert!(g.open_widths(3));
    g.observe_round(3, 8, 5);
    let r = (8.0f32 / 54.6) / (3.0 / 28.6);
    assert!((g.pay_of(3) - ((1.0 - WIDTHS_ALPHA) * WIDTHS_START + WIDTHS_ALPHA * r)).abs() < 1e-6);
    assert_eq!(
        g.pay_of(2),
        WIDTHS_START,
        "each writer count has its own pay"
    );
    for _ in 0..40 {
        assert!(g.pay_of(3) < WIDTHS_FLOOR || g.open_widths(3));
        g.observe_round(3, 8, 0);
    }
    assert!(g.pay_of(3) < WIDTHS_FLOOR);
    let before = g.gated;
    for _ in 0..MULTI_PROBE {
        assert!(!g.open_widths(3));
    }
    assert_eq!(g.gated - before, u64::from(MULTI_PROBE));
    assert!(g.open_widths(3), "the probe");
    g.observe_round(3, 8, 5);
    assert!(
        (g.pay_of(3) - r).abs() < 1e-6,
        "a probe's ratio replaces pay"
    );
    assert!(g.open_widths(3));
    // Other chat counts have no table: nothing changes.
    g.observe_round(1, 2, 1);
    g.observe_round(4, 8, 4);
    assert!((g.pay_of(3) - r).abs() < 1e-6);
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

/// W30 B1 test pin: a scheduler of `n` writers with `widths` and `pin` (`ONECAT_DSV41_SPEC_MULTI_WIDTHS_PIN`).
fn pin_sched(
    n: usize,
    widths: bool,
    pin: u32,
) -> (
    ContinuousScheduler,
    Vec<tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>>,
) {
    let solo = Some(SpecSolo {
        lean: true,
        max_kv: 4_096,
        multi: n,
        widths,
        widths_pin: pin,
    });
    let mut s = sched(n, n, 4_096, solo);
    let mut keep = Vec::new();
    for id in 1..=n as u64 {
        let (r, rx) = req(id, 8, 3_000);
        keep.push(rx);
        s.enqueue(r);
    }
    (s, keep)
}

#[test]
fn test_pin_opens_today_s_rounds_then_hands_over_to_the_floor() {
    use super::spec_multi::WIDTHS_START;
    // Nothing right, one draft row (4 rows, 0.755 of the plain step's rate). Today's gate closes after 2 rounds and
    // probes every MULTI_PROBE plain steps; the floor would run 6 rounds first. Pinned for 4 rounds, the load must
    // decide as today's load does up to its 4th shared round, keep the floor's pay untouched, then run the floor.
    let tok = dummy_tokenizer();
    let pin = 4u32;
    let (mut a, _ka) = pin_sched(3, true, pin);
    let (mut today, _kb) = pin_sched(3, false, 0);
    let (mut free, _kc) = pin_sched(3, true, 0);
    let (ws, right) = ([1, 0, 0], [0, 0, 0]);
    let n = 3 * (MULTI_PROBE as usize + 1) + 12;
    let ta: Vec<String> = (0..n)
        .map(|_| step_widths(&mut a, &tok, &ws, &right))
        .collect();
    let tb: Vec<String> = (0..n)
        .map(|_| step_widths(&mut today, &tok, &ws, &right))
        .collect();
    let tc: Vec<String> = (0..n)
        .map(|_| step_widths(&mut free, &tok, &ws, &right))
        .collect();
    let rounds_at = |t: &[String]| -> Vec<usize> {
        t.iter()
            .enumerate()
            .filter(|(_, x)| *x == "R 1,2,3")
            .map(|(i, _)| i)
            .collect()
    };
    let (ra, rb, rc) = (rounds_at(&ta), rounds_at(&tb), rounds_at(&tc));
    let last = ra[pin as usize - 1];
    assert_eq!(
        ta[..=last],
        tb[..=last],
        "pinned part = today's decisions\n{ta:?}\n{tb:?}"
    );
    assert_eq!(&ra[..pin as usize], &rb[..pin as usize]);
    // The pin spans today's probes: 2 rounds, then probes MULTI_PROBE plain steps apart.
    assert_eq!(ra[2] - ra[1], MULTI_PROBE as usize + 1, "{ta:?}");
    // After the pin the floor decides, from its start value (pinned rounds did not feed it): 6 rounds in a row at
    // 0.755 each before it closes, while today's load stays gated.
    assert_eq!(
        &ra[pin as usize..pin as usize + 6],
        &[last + 1, last + 2, last + 3, last + 4, last + 5, last + 6],
        "{ta:?}"
    );
    assert_eq!(ta[last + 7], "D 1,2,3", "{ta:?}");
    assert!(
        tb[last + 1..last + 7].iter().all(|x| x == "D 1,2,3"),
        "{tb:?}"
    );
    // Without the pin the floor runs from the start (6 rounds in a row): the pin is what makes the first part today's.
    assert_eq!(
        &rc[..6],
        &[rc[0], rc[0] + 1, rc[0] + 2, rc[0] + 3, rc[0] + 4, rc[0] + 5],
        "{tc:?}"
    );
    assert_ne!(ta[..=last], tc[..=last]);
    // Right after the pinned part the floor's pay is still its start value.
    let (mut a2, _k2) = pin_sched(3, true, pin);
    for _ in 0..=last {
        step_widths(&mut a2, &tok, &ws, &right);
    }
    assert_eq!(
        a2.multi_gate.pay_of(3),
        WIDTHS_START,
        "pinned rounds stay out of pay"
    );
}

#[test]
fn test_pin_without_widths_or_at_zero_changes_nothing() {
    // `widths_pin` is only read with `widths`; at 0 the floor runs as in CP-89's tests.
    let tok = dummy_tokenizer();
    let (ws, right) = ([1, 0, 0], [0, 0, 0]);
    let (mut z, _kz) = pin_sched(3, true, 0);
    let (mut w, _kw) = widths_sched(3);
    let tz: Vec<String> = (0..60)
        .map(|_| step_widths(&mut z, &tok, &ws, &right))
        .collect();
    let tw: Vec<String> = (0..60)
        .map(|_| step_widths(&mut w, &tok, &ws, &right))
        .collect();
    assert_eq!(tz, tw);
    let (mut p, _kp) = pin_sched(3, false, 9);
    let (mut q, _kq) = pin_sched(3, false, 0);
    let tp: Vec<String> = (0..60)
        .map(|_| step_widths(&mut p, &tok, &ws, &right))
        .collect();
    let tq: Vec<String> = (0..60)
        .map(|_| step_widths(&mut q, &tok, &ws, &right))
        .collect();
    assert_eq!(tp, tq);
}
