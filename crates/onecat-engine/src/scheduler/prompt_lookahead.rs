// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-readahead — the prompt tokens after a prefill step (opt-in, default OFF).
//
// `ONECAT_DSV41_ENGRAM_READAHEAD=1`: a prefill step carries up to `lookahead_tokens` prompt tokens that
// follow its rows, so DeepSeek-V4.1 can read their Engram rows from disk while the step computes. The
// step itself (rows, chunking, slots) is the same as without the flag.
//
// While another request decodes nothing is sent, unless `ONECAT_DSV41_ENGRAM_READAHEAD_WRITERS=1`. The next step is
// planned after this one has computed, so the rows are read during the chunk; the decode step's own fetch stops the rest.

use std::sync::atomic::Ordering;

use onecat_models::deepseek_v41::PromptLookahead;

use super::{ContinuousScheduler, ScheduledSeqMeta};

impl ContinuousScheduler {
    /// Overrides the env-derived window (0 = off). Used by tests.
    #[cfg(test)]
    pub(crate) fn with_lookahead_tokens(mut self, tokens: usize) -> Self {
        self.lookahead_tokens = tokens;
        self
    }

    /// Overrides the env-derived switch. Used by tests.
    #[cfg(test)]
    pub(crate) fn with_lookahead_writers(mut self, on: bool) -> Self {
        self.lookahead_writers = on;
        self
    }

    /// The tokens after the rows this step gives each of its sequences, in step order. Empty when off,
    /// on pipeline stages or a Prefill Lane, and when any running request decodes from the next step on
    /// (its row reads must not share the drive with a read-ahead) and `lookahead_writers` is off.
    pub(super) fn plan_prompt_lookahead(&self, seqs: &[ScheduledSeqMeta]) -> Vec<PromptLookahead> {
        let mut left = self.lookahead_tokens;
        // `kv_len` already counts this step's rows.
        let decodes_next = |s: &super::ActiveSequence| s.kv_len >= s.req.prompt_tokens.len();
        if left == 0
            || self.policy.pp_stages() > 1
            || self.prefill_lane_enabled()
            || (!self.lookahead_writers && self.running.iter().any(decodes_next))
        {
            return Vec::new();
        }
        let mut out = Vec::new();
        for meta in seqs {
            let Some(seq) = self.running.iter().find(|s| s.req.id == meta.seq_id) else {
                continue;
            };
            let (prompt, start) = (&seq.req.prompt_tokens, seq.kv_len);
            let end = prompt.len().min(start + left);
            let cancel = seq.req.cancel.raw_flag();
            if start >= end || cancel.load(Ordering::Acquire) {
                continue;
            }
            left -= end - start;
            out.push(PromptLookahead {
                before: std::array::from_fn(|i| {
                    (start + i).checked_sub(3).map_or(-1, |at| prompt[at])
                }),
                tokens: prompt[start..end].to_vec(),
                cancel,
            });
        }
        out
    }
}
