// SPDX-License-Identifier: Apache-2.0
// W26 port of W17 (`ONECAT_DSV41_MOE_AR16=1`): the scheduler marks prompt-reading steps (`PromptSkipHint::prompt_rows`) and
// nothing else, whatever the prompt-skip switches, so a decode row never meets an FP16 MoE sum (moe_ar16.rs, rule (a)).

use onecat_kv::PagedKvPool;
use onecat_models::deepseek_v41::DSV41_PROMPT_SKIP_KEEP_ROWS as KEEP;

use super::prompt_skip_tests::{dummy_tokenizer, make_req};
use super::{ContinuousScheduler, ScheduledWork};

/// Steps of two requests that overlap: B arrives while A decodes. Returns `(is_pure_decode, prompt_rows, max_q_len,
/// beside_chats)` per step.
fn steps(skip: Option<usize>) -> Vec<(bool, bool, i32, bool)> {
    let kv = PagedKvPool::new(4_096, 16, false);
    let mut s = ContinuousScheduler::new(kv, 4, 4, 512, 65_536, false, 0, 0, vec![63])
        .with_prompt_skip_keep(skip)
        .with_prompt_skip_layered(skip.is_some());
    let tok = dummy_tokenizer();
    let (mut a, _ra) = make_req(1, 4_100);
    a.sampling.max_tokens = 6;
    s.enqueue(a);
    let mut out = Vec::new();
    let mut b = Some(make_req(2, 3_000));
    let mut n = 0;
    while let Some(ScheduledWork::Standard(step)) = s.schedule_next() {
        let i = &step.input;
        out.push((
            i.is_pure_decode,
            i.prompt_skip.prompt_rows,
            i.max_q_len,
            i.prompt_skip.beside_chats,
        ));
        s.commit_step(&step, &vec![7i32; step.seqs.len()], &tok);
        n += 1;
        if n == 9 {
            let (mut r, rx) = b.take().unwrap();
            r.sampling.max_tokens = 4;
            std::mem::forget(rx); // keep the request alive for the whole loop
            s.enqueue(r);
        }
        assert!(n < 200, "runaway");
    }
    out
}

#[test]
fn only_prefill_steps_carry_prompt_rows() {
    for skip in [None, Some(KEEP)] {
        let st = steps(skip);
        let decode = st.iter().filter(|s| s.0).count();
        let prompt = st.iter().filter(|s| s.1).count();
        assert!(
            decode >= 6 && prompt >= 14,
            "skip {skip:?}: decode {decode}, prompt {prompt}, {st:?}"
        );
        for (pure_decode, prompt_rows, q, _) in &st {
            // a step is either a prefill step (all prompt rows) or a decode step; never both.
            assert_eq!(*prompt_rows, !*pure_decode, "skip {skip:?} q {q}");
            if *pure_decode {
                assert!(*q <= 1, "a decode step reads one row per sequence here");
            }
        }
        // the prompt ends in short tails (16 rows or fewer): those prefill steps keep the FP32 sum by rule (b).
        assert!(
            st.iter().any(|s| s.1 && s.2 <= 16),
            "skip {skip:?}: no short tail step"
        );
    }
}

/// `ONECAT_PREFILL_MICROBATCH=idle` reads this: A reads its prompt alone, B reads its prompt while A writes.
#[test]
fn prefill_steps_say_whether_a_chat_is_writing() {
    let st = steps(None);
    // A's prompt is 4,100 rows: 9 steps alone. B's steps come beside A until A has written its 6 tokens.
    assert!(st[..9].iter().all(|s| s.1 && !s.3), "{st:?}");
    assert!(st[9].1 && st[9].3, "{st:?}");
    let beside = st.iter().filter(|s| s.3).count();
    assert!(
        st.iter().skip(9).any(|s| s.1 && !s.3),
        "B ends alone: {st:?}"
    );
    assert!(
        beside >= 4 && st.iter().all(|s| !(s.0 && s.3)),
        "only prompt steps say it: {st:?}"
    );
}
