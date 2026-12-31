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
    /// W30 `ONECAT_DSV41_SPEC_MULTI`: up to this many writing chats draft in one round (1 = off: one chat only).
    pub multi: usize,
}

impl SpecSolo {
    /// W30: most verify rows of a shared round of 2+ chats (every sum stays on the audited P2P launches).
    pub const MULTI_MAX_ROWS: usize = 8;
    /// Most chats in one shared round: each verifies at least two rows (its last token and one draft).
    pub const MULTI_MAX_WRITERS: usize = Self::MULTI_MAX_ROWS / 2;

    /// Most chats per round (W30 `ONECAT_DSV41_SPEC_MULTI`); 1 when off or without solo drafting.
    pub fn multi_of(solo: Option<SpecSolo>) -> usize {
        solo.map_or(1, |s| s.multi.max(1))
    }

    /// Whether the engine captures verify width `w` of MTP bucket `bucket`: always when W30 is off; with it, for
    /// 2+ chats only the full `max_k` (the round's graph set needs it) and widths of at most 8 rows.
    pub fn keeps_verify_width(
        solo: Option<SpecSolo>,
        bucket: usize,
        w: usize,
        max_k: usize,
    ) -> bool {
        Self::multi_of(solo) < 2
            || bucket < 2
            || w == max_k
            || bucket * (w + 1) <= Self::MULTI_MAX_ROWS
    }

    /// Draft rows per round: one with solo drafting (the engine captures spec graphs for bucket 1 only), `multi`
    /// with W30's shared rounds, else the runner's draft batch.
    pub fn draft_batch(solo: Option<SpecSolo>, max_batch: usize) -> usize {
        match solo {
            Some(s) => max_batch.min(s.multi.max(1)),
            None => max_batch,
        }
    }
}
