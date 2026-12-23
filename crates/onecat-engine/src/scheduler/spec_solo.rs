// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — scheduler side of solo drafting (`ONECAT_DSV41_SPEC_SOLO`, off by default).
//
// On only when the runner reports `ModelRunner::spec_solo` (DeepSeek-V4.1 with the DSpark drafter and the switch)
// and MTP is active. Then:
//   - a draft round runs only while exactly one chat writes (decodes) and its `kv_len + K + 1 <= max_kv`;
//   - with two or more writers every writing row goes into one plain step (no turn-taking between a round and
//     the other chats);
//   - a plain step leaves `mtp_ready` as it is: the runner keeps the drafter context over plain steps (or, with
//     `lean`, accepts a partly stale one), so a chat that is alone again drafts at once, in the same answer;
//   - every chat gets a draft slot (cap = MAX_CONC), while a round holds one chat (the runner's draft batch is 1).
// Chats that are reading a prompt do not count as writers. Off: nothing here changes a decision.

use onecat_models::SpecSolo;

use super::ContinuousScheduler;

impl ContinuousScheduler {
    /// Turns solo drafting on (`Some`) for a scheduler with active MTP; `None` or no MTP leaves it off.
    pub fn with_spec_solo(mut self, solo: Option<SpecSolo>) -> Self {
        self.spec_solo = solo.filter(|_| self.mtp_steps > 0);
        if let Some(s) = self.spec_solo {
            let old_cap = self.mtp_max_batch.max(1);
            for slot in old_cap..self.mtp_slot_cap() {
                self.free_mtp_slots.push_back(slot as i32);
            }
            tracing::info!(
                lean = s.lean,
                max_kv = s.max_kv,
                multi = s.multi,
                draft_slots = self.mtp_slot_cap(),
                draft_batch = self.mtp_max_batch,
                limits = "greedy requests only; tokens can differ from plain decoding at near-ties \
                          (rounding); no drafting above max_kv tokens of chat length",
                "W27 solo drafting on: rounds only while one chat writes"
            );
        }
        self
    }

    pub fn spec_solo(&self) -> Option<SpecSolo> {
        self.spec_solo
    }

    /// Draft slots: MAX_CONC with solo drafting, else the runner's draft batch (as before).
    pub(super) fn mtp_slot_cap(&self) -> usize {
        let cap = self.mtp_max_batch.max(1);
        if self.spec_solo.is_some() {
            cap.max(self.max_concurrency)
        } else {
            cap
        }
    }

    /// Solo: a round of `width` drafts fits the verify graphs' length.
    pub(super) fn solo_kv_fits(&self, kv_len: usize, width: usize) -> bool {
        self.spec_solo
            .is_none_or(|s| kv_len.saturating_add(width + 1) <= s.max_kv)
    }

    /// Solo with two or more writers: all of them, in row order, for one plain step. `None` otherwise, and when
    /// W30's shared round runs instead (`multi_round_ok`, spec_multi.rs; never when that switch is off).
    pub(super) fn solo_plain_rows(
        &mut self,
        draft: &[usize],
        ordinary: &[usize],
    ) -> Option<Vec<usize>> {
        if self.spec_solo.is_none()
            || draft.len() + ordinary.len() < 2
            || self.multi_round_ok(draft, ordinary)
        {
            return None;
        }
        let mut rows: Vec<usize> = draft.iter().chain(ordinary).copied().collect();
        rows.sort_unstable();
        Some(rows)
    }
}
