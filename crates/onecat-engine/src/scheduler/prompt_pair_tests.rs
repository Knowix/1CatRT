// SPDX-License-Identifier: Apache-2.0
// 1CatRT — scheduler tests of the steps of two prompt chunks (prompt_pair.rs).

use onecat_models::deepseek_v41::DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP;
use onecat_models::{PromptPairCaps, StepInput};
use tokenizers::Tokenizer;

use super::super::prompt_skip_tests::{dummy_tokenizer, hybrid_sched, make_req, plain_sched};
use super::super::{ContinuousScheduler, ScheduledStep, ScheduledWork};

const CAPS: PromptPairCaps = PromptPairCaps {
    min_rows: 384,
    max_rows: 512,
    max_kv_len: 65_536,
    max_lead_cut: 36,
};

fn with(caps: Option<PromptPairCaps>, hybrid: bool) -> ContinuousScheduler {
    let s = if hybrid {
        hybrid_sched(Some(KEEP))
    } else {
        plain_sched(Some(KEEP))
    };
    s.with_prompt_skip_layered(true).with_prompt_pair(caps)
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

struct Run {
    /// The steps the model computes: a step of two chunks counts as both.
    inputs: Vec<StepInput>,
    saves: Vec<(u64, usize)>,
    pairs: usize,
    exact_from: Option<usize>,
}

fn run(s: &mut ContinuousScheduler, len: usize) -> Run {
    let tok = dummy_tokenizer();
    let (req, _rx) = make_req(1, len);
    s.enqueue(req);
    let mut r = Run {
        inputs: Vec::new(),
        saves: Vec::new(),
        pairs: 0,
        exact_from: None,
    };
    while let Some(step) = next(s).filter(|step| !step.input.is_pure_decode) {
        r.saves
            .extend(step.pending_gdn_saves.iter().map(|x| (x.0, x.1)));
        if step.input.prompt_skip.lead.is_some() {
            r.pairs += 1;
            r.inputs.extend(step.input.split_lead(16).unwrap());
        } else {
            r.inputs.push(step.input.clone());
        }
        r.exact_from = s.prompt_skip_exact_from.get(&1).copied();
        commit(s, &step, &tok);
    }
    r
}

/// Same rows, positions, blocks, cuts, seeds, resets and logits per chunk, and the same snapshots, as one chunk per step.
#[test]
fn a_prompt_computes_the_same_chunks_with_and_without_pairs() {
    for hybrid in [false, true] {
        for len in [300, 512, 900, 1_024, 2_048, 2_600, 7_596, 9_000, 16_380] {
            let one = run(&mut with(None, hybrid), len);
            let two = run(&mut with(Some(CAPS), hybrid), len);
            assert_eq!(one.pairs, 0);
            assert_eq!(one.inputs.len(), two.inputs.len(), "len {len}");
            for (i, (a, b)) in one.inputs.iter().zip(&two.inputs).enumerate() {
                let (a, b) = (format!("{a:?}"), format!("{b:?}"));
                assert_eq!(a, b, "len {len}, chunk {i}");
            }
            assert_eq!(one.saves, two.saves, "len {len}");
            assert_eq!(one.exact_from, two.exact_from, "len {len}");
            // Near the prompt end a first chunk would run too many layers.
            assert!(two.pairs > 0 || len < 2_048, "len {len}");
            assert!(two.pairs == 0 || len >= 1_024, "len {len}");
        }
    }
    let long = run(&mut with(Some(CAPS), true), 16_380);
    assert_eq!((long.pairs, long.inputs.len()), (15, 33));
}

#[test]
fn a_pair_needs_both_chunks_within_the_caps() {
    let pairs = |caps: PromptPairCaps, len| run(&mut with(Some(caps), false), len).pairs;
    assert_eq!(pairs(CAPS, 512 + 383), 0);
    assert!(pairs(CAPS, 8_192) >= 7);
    let max_kv_len = 4_096;
    assert_eq!(pairs(PromptPairCaps { max_kv_len, ..CAPS }, 8_192), 4);
    let max_rows = 480;
    assert_eq!(pairs(PromptPairCaps { max_rows, ..CAPS }, 8_192), 0);
    let max_lead_cut = 19;
    assert_eq!(
        pairs(
            PromptPairCaps {
                max_lead_cut,
                ..CAPS
            },
            8_192
        ),
        0
    );
    let no_skip = run(&mut plain_sched(None).with_prompt_pair(Some(CAPS)), 8_192);
    assert_eq!(no_skip.pairs, 0);
}

/// A chat that writes waits for one chunk at most, as without the switch.
#[test]
fn no_pair_while_another_request_writes() {
    let tok = dummy_tokenizer();
    let mut s = with(Some(CAPS), false);
    let (mut a, _ra) = make_req(1, 100);
    a.sampling.max_tokens = 1_000;
    s.enqueue(a);
    let first = next(&mut s).unwrap();
    commit(&mut s, &first, &tok);
    let (b, _rb) = make_req(2, 5_000);
    s.enqueue(b);
    let mut rows = 0;
    while rows < 5_000 {
        let step = next(&mut s).unwrap();
        assert!(step.input.prompt_skip.lead.is_none());
        if !step.input.is_pure_decode {
            rows += step.input.num_tokens as usize;
        }
        commit(&mut s, &step, &tok);
    }
}
