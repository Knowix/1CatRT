// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — what a runner with solo drafting tells the engine (W27, off by default).

/// W27 solo drafting (`ONECAT_DSV41_SPEC_SOLO`, DeepSeek-V4.1 only, off by default): the runner drafts for one
/// writing chat at a time and keeps every chat's drafter context over plain steps, so the scheduler may run a
/// draft round for a chat whose last steps were plain ones. Limits: greedy requests only keep the plain tokens,
/// and even they only up to rounding at near-ties (a round verifies 2-5 rows, a plain step 1); no round above
/// `max_kv` (16,384) tokens of chat length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecSolo {
    /// `true`: plain steps with 2 or more rows write no drafter context (the drafter of a chat that is alone
    /// again starts from a partly stale context: fewer accepted drafts; the draft is still verified).
    pub lean: bool,
    /// Rounds only while `kv_len + K + 1 <= max_kv` (the verify graphs' capture length); longer chats decode plain.
    pub max_kv: usize,
}

impl SpecSolo {
    /// Draft rows per round: one with solo drafting (the engine captures spec graphs for bucket 1 only), else
    /// the runner's draft batch.
    pub fn draft_batch(solo: Option<SpecSolo>, max_batch: usize) -> usize {
        if solo.is_some() {
            max_batch.min(1)
        } else {
            max_batch
        }
    }
}
