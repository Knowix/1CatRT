// SPDX-License-Identifier: Apache-2.0
// Scheduler tests for the prompt tokens sent ahead with a prefill step (`prompt_lookahead.rs`).

use onecat_kv::PagedKvPool;
use onecat_models::deepseek_v41::DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP;
use tokenizers::Tokenizer;

use super::prompt_skip_tests::{dummy_tokenizer, hybrid_sched, make_req, plain_sched};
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
    assert!(!s.lookahead_writers);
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

/// What a run of several requests did (CHECKPOINT-21 T5).
#[derive(Default)]
struct Trace {
    /// Every step's input and state saves, as text.
    steps: Vec<String>,
    skipped: usize,
    /// Prefill steps that carried tokens, and those that did while a request had started to decode.
    carried: usize,
    carried_beside_decode: usize,
    /// First prefill row of each request.
    starts: Vec<usize>,
}

/// A request: prompt, max_tokens, and when it is admitted: once the one before it has this many prompt rows
/// done (`None`: once everything before it has finished).
type Req = (Vec<i32>, usize, Option<usize>);

/// Runs `reqs` to their end. Checks every token sent ahead against the prompt.
fn trace(mut s: ContinuousScheduler, reqs: &[Req]) -> Trace {
    let tok = dummy_tokenizer();
    let mut out = Trace::default();
    let (mut done, mut rx) = (vec![0usize; reqs.len()], Vec::new());
    let mut seen = vec![false; reqs.len()];
    loop {
        let n = rx.len();
        let idle = s.running.is_empty() && s.waiting.is_empty();
        if n < reqs.len() && (idle || reqs[n].2.is_some_and(|r| done[n - 1] >= r)) {
            let (mut r, x) = make_req(n as u64 + 1, 1);
            r.prompt_tokens.clone_from(&reqs[n].0);
            r.sampling.max_tokens = reqs[n].1;
            s.enqueue(r);
            rx.push(x);
        }
        let Some(step) = next(&mut s) else {
            if rx.len() == reqs.len() {
                return out;
            }
            continue;
        };
        out.steps
            .push(format!("{:?} {:?}", step.input, step.pending_gdn_saves));
        out.skipped += usize::from(step.input.prompt_skip.cut != 0);
        let decodes = (0..rx.len()).any(|i| {
            done[i] >= reqs[i].0.len() && s.running.iter().any(|q| q.req.id == i as u64 + 1)
        });
        let q = &step.input.query_start_loc;
        for (k, m) in step.seqs.iter().enumerate() {
            let i = m.seq_id as usize - 1;
            let from = step.input.positions[q[k] as usize] as usize;
            if !seen[i] {
                seen[i] = true;
                out.starts.push(from);
            }
            done[i] = from + (q[k + 1] - q[k]) as usize;
        }
        let sent = &step.prompt_lookahead;
        out.carried += usize::from(!sent.is_empty());
        out.carried_beside_decode += usize::from(!sent.is_empty() && decodes);
        for l in sent {
            assert!(
                step.seqs.iter().any(|m| {
                    let i = m.seq_id as usize - 1;
                    let (p, end) = (&reqs[i].0, done[i]);
                    p[end..].starts_with(&l.tokens) && p[end - 3..end] == l.before
                }),
                "tokens sent ahead are not the ones after the step's rows"
            );
        }
        commit(&mut s, &step, &tok);
    }
}

fn prompt(id: u64, len: usize) -> Vec<i32> {
    make_req(id, len).0.prompt_tokens
}

/// T5: with the long-prompt skip on, the read-ahead changes no step and no skip mark.
#[test]
fn prompt_skip_steps_are_the_same_with_and_without() {
    let reqs = [(prompt(1, 7_588), 3, None)];
    let run = |tokens| trace(plain_sched(Some(KEEP)).with_lookahead_tokens(tokens), &reqs);
    let (off, on) = (run(0), run(1_024));
    assert_eq!(off.steps, on.steps);
    assert_eq!((on.skipped, off.carried, on.carried), (9, 0, 14));
}

/// T5: a request that starts at a cached prefix: its first step carries the tokens after its own rows,
/// seeded with the three before them; steps and state saves are the same as without.
#[test]
fn a_prefix_hit_sends_the_tokens_after_its_first_rows() {
    let a = prompt(1, 7_588);
    let mut b = prompt(2, 5_000);
    let mut c = prompt(3, 6_000);
    b[..3_000].copy_from_slice(&a[..3_000]);
    c[..3_000].copy_from_slice(&a[..3_000]);
    let reqs = [(a, 2, None), (b, 2, Some(1_024)), (c, 2, None)];
    let run = |tokens| {
        trace(
            hybrid_sched(Some(KEEP)).with_lookahead_tokens(tokens),
            &reqs,
        )
    };
    let (off, on) = (run(0), run(1_024));
    assert_eq!(off.steps, on.steps);
    assert_eq!(off.starts, [0, 0, 2_992]);
    assert_eq!(on.starts, off.starts);
    assert!(on.skipped > 0 && on.carried > 10);
    assert_eq!(on.carried_beside_decode, 0);
}

/// T5: `MAX_CONC=2`, one request decodes while the other one's prompt runs: the same steps, nothing is
/// sent while it decodes, and tokens are sent again once it has finished.
#[test]
fn two_requests_one_decoding() {
    let two = |tokens| {
        let kv = PagedKvPool::new(4_096, 16, false);
        ContinuousScheduler::new(kv, 16, 2, 512, 65_536, false, 0, 0, vec![63])
            .with_prompt_skip_keep(Some(KEEP))
            .with_lookahead_tokens(tokens)
    };
    let reqs = [(prompt(1, 700), 4, None), (prompt(2, 7_588), 3, Some(700))];
    let (off, on) = (trace(two(0), &reqs), trace(two(1_024), &reqs));
    assert_eq!(off.steps, on.steps);
    assert_eq!((off.carried, on.carried_beside_decode), (0, 0));
    assert!(on.carried > 5, "{} steps carried tokens", on.carried);
}

/// `ONECAT_DSV41_ENGRAM_READAHEAD_WRITERS=1`: the same steps, and prefill steps carry their tokens while the
/// other request decodes. Without the read-ahead itself the switch sends nothing. `trace` checks every token.
#[test]
fn with_writers_on_tokens_are_sent_beside_a_decoder() {
    let two = |tokens, writers| {
        let kv = PagedKvPool::new(4_096, 16, false);
        ContinuousScheduler::new(kv, 16, 2, 512, 65_536, false, 0, 0, vec![63])
            .with_prompt_skip_keep(Some(KEEP))
            .with_lookahead_tokens(tokens)
            .with_lookahead_writers(writers)
    };
    let reqs = [(prompt(1, 700), 40, None), (prompt(2, 7_588), 3, Some(700))];
    let off = trace(two(1_024, false), &reqs);
    let on = trace(two(1_024, true), &reqs);
    let alone = trace(two(0, true), &reqs);
    assert_eq!(off.steps, on.steps);
    assert_eq!(off.steps, alone.steps);
    assert_eq!((off.carried_beside_decode, alone.carried), (0, 0));
    assert!(on.carried_beside_decode > 10 && on.skipped > 0);
}

/// Five requests at once (four short ones that write, one long prompt): the same steps with and without.
#[test]
fn five_requests_have_the_same_steps_with_writers_on() {
    let five = |tokens, writers| {
        let kv = PagedKvPool::new(4_096, 16, false);
        ContinuousScheduler::new(kv, 16, 5, 512, 65_536, false, 0, 0, vec![63])
            .with_prompt_skip_keep(Some(KEEP))
            .with_lookahead_tokens(tokens)
            .with_lookahead_writers(writers)
    };
    let mut reqs: Vec<Req> = (1..5)
        .map(|i| (prompt(i, 40 + i as usize), 40, Some(0)))
        .collect();
    reqs.push((prompt(5, 7_588), 3, Some(0)));
    let (off, on) = (
        trace(five(0, false), &reqs),
        trace(five(1_024, true), &reqs),
    );
    assert_eq!(off.steps, on.steps);
    assert!(
        on.carried_beside_decode > 10,
        "{}",
        on.carried_beside_decode
    );
}
