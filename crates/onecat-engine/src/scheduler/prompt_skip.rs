// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-skip — scheduler side of the long-prompt skip (opt-in, default OFF).
//
// Marks a prefill step `StepInput::prompt_skip_upper` when every chunk in it ends at least `keep` rows
// before its prompt end and no state checkpoint target falls in `(start, end + keep)`. The chunking is
// not changed, so the cut is always on a chunk boundary. The model makes the final call (DeepSeek-V4.1
// only; every other model ignores the hint). Switch: `ONECAT_DSV41_PROMPT_SKIP=1`, single PP stage only.

use onecat_models::deepseek_v41::prompt_chunk_skippable;

use super::ContinuousScheduler;

impl ContinuousScheduler {
    /// Overrides the env-derived keep row count (`None` = off). Used by tests and explicit configs.
    pub fn with_prompt_skip_keep(mut self, keep: Option<usize>) -> Self {
        self.prompt_skip_keep = keep;
        self
    }

    /// Whether a prefill step may be marked at all: switch on and a single pipeline stage.
    pub(super) fn prompt_skip_enabled(&self) -> bool {
        self.prompt_skip_keep.is_some() && self.policy.pp_stages() <= 1
    }

    /// Whether chunk `[start, end)` of running sequence `idx` qualifies (see `prompt_chunk_skippable`).
    pub(super) fn prompt_chunk_skips(&self, idx: usize, start: usize, end: usize) -> bool {
        let Some(keep) = self.prompt_skip_keep else {
            return false;
        };
        let seq = &self.running[idx];
        prompt_chunk_skippable(
            start,
            end,
            seq.req.prompt_tokens.len(),
            keep,
            &seq.checkpoint_targets,
        )
    }
}
