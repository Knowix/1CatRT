// SPDX-License-Identifier: Apache-2.0
// Scheduler tests for the prompt tokens sent ahead with a prefill step (`prompt_lookahead.rs`).

use onecat_kv::PagedKvPool;
use tokenizers::Tokenizer;

use super::prompt_skip_tests::{dummy_tokenizer, make_req};
use super::{ContinuousScheduler, ScheduledStep, ScheduledWork};

fn sched(tokens: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(4_096, 16, false);
    ContinuousScheduler::new(kv, 16, 4, 512, 65_536, false, 0, 0, vec![63])
        .with_lookahead_tokens(tokens)
}

fn next(s: &mut ContinuousScheduler) -> Option<ScheduledStep> {
    match s.schedule_next() {
        Some(ScheduledWork::Standard(step)) => Some(step),
        _ => None,
    }
}

fn commit(s: &mut ContinuousScheduler, step: &ScheduledStep, tok: &Tokenizer) {
    s.commit_step(step, &vec![7i32; step.seqs.len()], tok);
}

/// Every step of one request, as text (input) plus its lookahead `(before, tokens)`.
type Step = (String, Vec<([i32; 3], Vec<i32>)>);

fn run(s: &mut ContinuousScheduler, len: usize) -> Vec<Step> {
    let tok = dummy_tokenizer();
    let (mut req, _rx) = make_req(1, len);
    req.sampling.max_tokens = 4;
    s.enqueue(req);
    let mut out = Vec::new();
    while let Some(step) = next(s) {
        let ahead = step
            .prompt_lookahead
            .iter()
            .map(|l| (l.before, l.tokens.clone()))
            .collect();
        out.push((format!("{:?}", step.input), ahead));
        commit(s, &step, &tok);
    }
    out
}

#[test]
fn off_by_default() {
    let kv = PagedKvPool::new(64, 16, false);
    let s = ContinuousScheduler::new(kv, 16, 4, 512, 65_536, false, 0, 0, vec![63]);
    assert_eq!(s.lookahead_tokens, 0);
}

/// Flag-off identity: the same steps, inputs and order; off carries no tokens at all.
#[test]
fn the_steps_are_the_same_with_and_without() {
    let (off, on) = (run(&mut sched(0), 3_000), run(&mut sched(1_024), 3_000));
    assert!(off.iter().all(|s| s.1.is_empty()));
    assert!(on.iter().any(|s| !s.1.is_empty()));
    let inputs = |v: &[Step]| v.iter().map(|s| s.0.clone()).collect::<Vec<_>>();
    assert_eq!(inputs(&off), inputs(&on));
}

/// Each prefill step carries exactly the next prompt tokens, capped; the last one and decode carry none.
#[test]
fn a_step_carries_the_tokens_after_its_rows() {
    let tok = dummy_tokenizer();
    let mut s = sched(1_024);
    let (req, _rx) = make_req(1, 3_000);
    let prompt = req.prompt_tokens.clone();
    s.enqueue(req);
    let mut end = 0;
    while end < prompt.len() {
        let step = next(&mut s).unwrap();
        end += step.input.num_tokens as usize;
        let to = prompt.len().min(end + 1_024);
        if end == to {
            assert!(step.prompt_lookahead.is_empty());
        } else {
            let [l] = &step.prompt_lookahead[..] else {
                panic!("one sequence");
            };
            assert_eq!(l.tokens, prompt[end..to]);
            assert_eq!(l.before[..], prompt[end - 3..end]);
        }
        commit(&mut s, &step, &tok);
    }
}

/// Another request decodes: its row reads get the drive, so prefill steps carry nothing.
#[test]
fn nothing_is_sent_while_a_request_decodes() {
    let tok = dummy_tokenizer();
    let mut s = sched(1_024);
    let (mut a, _ra) = make_req(1, 100);
    a.sampling.max_tokens = 1_000;
    s.enqueue(a);
    let first = next(&mut s).unwrap();
    assert!(first.prompt_lookahead.is_empty());
    commit(&mut s, &first, &tok);
    let (b, _rb) = make_req(2, 3_000);
    s.enqueue(b);
    let (mut prefills, mut rows) = (0, 0);
    while rows < 3_000 {
        let step = next(&mut s).unwrap();
        assert!(step.prompt_lookahead.is_empty());
        if !step.input.is_pure_decode {
            prefills += 1;
            rows += step.input.num_tokens as usize;
        }
        commit(&mut s, &step, &tok);
    }
    assert!(prefills > 1);
}

/// A short prompt that ends in this step decodes next, so the long one beside it sends nothing yet.
#[test]
fn nothing_is_sent_when_a_request_of_the_step_decodes_next() {
    let mut s = sched(1_024);
    let (a, _ra) = make_req(1, 100);
    let (b, _rb) = make_req(2, 3_000);
    s.enqueue(a);
    s.enqueue(b);
    let step = next(&mut s).unwrap();
    let ends: Vec<bool> = step.seqs.iter().map(|m| m.produces_output).collect();
    assert_eq!(
        ends,
        [true, false],
        "the short one ends, the long one goes on"
    );
    assert!(step.prompt_lookahead.is_empty());
}

/// The window is shared by the step's sequences, and a dropped request sends nothing.
#[test]
fn the_cap_covers_all_sequences_and_cancelled_ones_send_nothing() {
    let mut s = sched(1_024);
    let (a, _ra) = make_req(1, 3_000);
    let cancel = a.cancel.clone();
    s.enqueue(a);
    let step = next(&mut s).unwrap();
    assert_eq!(step.prompt_lookahead[0].tokens.len(), 1_024);
    assert!(
        !step.prompt_lookahead[0]
            .cancel
            .load(std::sync::atomic::Ordering::Acquire)
    );
    cancel.cancel();
    assert!(
        step.prompt_lookahead[0]
            .cancel
            .load(std::sync::atomic::Ordering::Acquire)
    );
    assert!(s.plan_prompt_lookahead(&step.seqs).is_empty());
    for tokens in [1, 700, 1_024] {
        let mut s = sched(tokens);
        let (a, _ra) = make_req(1, 2_000);
        let (b, _rb) = make_req(2, 2_000);
        s.enqueue(a);
        s.enqueue(b);
        let step = next(&mut s).unwrap();
        let sent: usize = step.prompt_lookahead.iter().map(|l| l.tokens.len()).sum();
        assert!(sent > 0 && sent <= tokens);
    }
}

#[test]
fn pipeline_stages_send_nothing() {
    let mut s = sched(1_024).with_pp_stages(2);
    let (a, _ra) = make_req(1, 3_000);
    s.enqueue(a);
    assert!(next(&mut s).unwrap().prompt_lookahead.is_empty());
}
