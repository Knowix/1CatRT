// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-skip — scheduler side of the long-prompt skip (opt-in, default OFF).
//
// Marks a prefill step (`StepInput::prompt_skip` = 20) when every chunk in it ends at least `keep` rows
// before its prompt end and no state checkpoint target falls in `(start, end + keep)`. With
// `ONECAT_DSV41_PROMPT_SKIP_LAYERED=1` a chunk nearer than that stops at the first layer (21..=38) whose
// output nothing later reads (`prompt_chunk_cut_layer`); a step takes the highest cut of its chunks.
// The chunking is not changed, so the cut is always on a chunk boundary. The model makes the final call (DeepSeek-V4.1
// only; every other model ignores the hint). Switch: `ONECAT_DSV41_PROMPT_SKIP=1`, single PP stage only.
//
// D1 guard (auditor CHECKPOINT-14 section 4): a request admitted later can add a shared-prefix split
// target to a sequence that is still prefilling. A target below rows that were already skipped would
// snapshot a stale state of Layers 21..39. Every skip-qualified chunk records, per sequence,
// `exact_from = end + reach(cut)` (`keep` for cut 20; the first row at which a snapshot is exact again); split detection never adds
// a target below it and `maybe_plan_gdn_save` refuses (and logs) any save below it. Recording happens for
// every qualifying chunk, also in steps that end up unmarked, so the guard can only refuse more.
//
// Rows of a chunk (`ONECAT_DSV41_ROW_TAIL=1`): a step of one chunk also carries the distance to the next state that is read
// (`PromptSkipHint::state_gap`), planned snapshot or prompt end. The model then leaves out rows that only an earlier
// snapshot would read. So such a step raises `exact_from` to that planned state, also when it runs every layer.

use std::collections::HashMap;

use onecat_models::deepseek_v41::{
    DSV41_PROMPT_SKIP_KEEP_ROWS, prompt_chunk_cut_layer, prompt_cut_reach, prompt_state_end,
    row_owned_splits,
};

use onecat_models::PromptSkipHint;

use super::ContinuousScheduler;

/// A prefill chunk whose rows may be left out of exchanges: its sequence, its end, and the next state that is read.
pub(super) struct ChunkStateEnd {
    seq_id: u64,
    end: usize,
    state_end: usize,
}

impl ContinuousScheduler {
    /// Overrides the env-derived keep row count (`None` = off). Used by tests and explicit configs.
    /// Clamped to at least 2,668 like the env value (CHECKPOINT-16 F3; CHECKPOINT-14: keep is not tunable).
    pub fn with_prompt_skip_keep(mut self, keep: Option<usize>) -> Self {
        self.prompt_skip_keep = keep.map(|k| k.max(DSV41_PROMPT_SKIP_KEEP_ROWS));
        self
    }

    /// Overrides the env-derived layered switch (tests and explicit configs). No effect while the skip is off.
    pub fn with_prompt_skip_layered(mut self, on: bool) -> Self {
        self.prompt_skip_layered = on;
        self
    }

    /// Overrides the env-derived switch for leaving rows out (tests). No effect while the layered skip is off.
    #[cfg(test)]
    pub(super) fn with_prompt_row_tail(mut self, on: bool) -> Self {
        self.prompt_row_tail = on;
        self
    }

    /// Whether a prefill step may be marked at all: switch on, a single pipeline stage, and no Prefill
    /// Lane (its late targets and saves have no D1 guard, CHECKPOINT-16 F2).
    pub(super) fn prompt_skip_enabled(&self) -> bool {
        self.prompt_skip_keep.is_some()
            && self.policy.pp_stages() <= 1
            && !self.prefill_lane_enabled()
    }

    /// A newly admitted sequence starts without a D1 bound: a preempted request re-admitted under the
    /// same id must not inherit its old `exact_from` (CHECKPOINT-16 F1).
    pub(super) fn prompt_skip_forget(&mut self, seq_id: u64) {
        self.prompt_skip_exact_from.remove(&seq_id);
    }

    /// Folds chunk `[start, end)` of running sequence `idx` into the step's cut: `None` once any chunk must
    /// run every layer, else the highest cut so far. Each qualifying chunk raises its sequence's D1
    /// `exact_from` to `end + reach(cut)`, also in steps that end up unmarked.
    pub(super) fn prompt_chunk_cut(
        &mut self,
        step_cut: Option<u8>,
        idx: usize,
        start: usize,
        end: usize,
    ) -> Option<u8> {
        let keep = self
            .prompt_skip_keep
            .filter(|_| self.prompt_skip_enabled())?;
        let seq = &self.running[idx];
        let cut = prompt_chunk_cut_layer(
            start,
            end,
            seq.req.prompt_tokens.len(),
            keep,
            self.prompt_skip_layered,
            &seq.checkpoint_targets,
        )?;
        self.raise_exact_from(seq.req.id, end + prompt_cut_reach(cut, keep));
        Some(step_cut?.max(u8::try_from(cut).ok()?))
    }

    fn raise_exact_from(&mut self, seq_id: u64, row: usize) {
        let running = &self.running;
        let map = &mut self.prompt_skip_exact_from;
        map.retain(|id, _| running.iter().any(|s| s.req.id == *id));
        let from = map.entry(seq_id).or_insert(0);
        *from = (*from).max(row);
    }

    /// The next state read after chunk `[start, end)` of running sequence `idx`, when the model may leave rows of a step
    /// with only this chunk out. Ask before the chunk's own snapshot is planned.
    pub(super) fn prompt_chunk_state_end(
        &self,
        idx: usize,
        start: usize,
        end: usize,
    ) -> Option<ChunkStateEnd> {
        let on = self.prompt_row_tail && self.prompt_skip_layered && self.prompt_skip_enabled();
        if !on || !row_owned_splits(end - start, usize::MAX) {
            return None;
        }
        let seq = &self.running[idx];
        let len = seq.req.prompt_tokens.len();
        Some(ChunkStateEnd {
            seq_id: seq.req.id,
            end,
            state_end: prompt_state_end(start, end, len, &seq.checkpoint_targets)?,
        })
    }

    /// The step's hint. With one chunk that may leave rows out, a snapshot before its next planned state would be stale from
    /// now on: `exact_from` goes up to that state.
    pub(super) fn prompt_skip_hint(
        &mut self,
        cut: Option<u8>,
        chunks: &[Option<ChunkStateEnd>],
    ) -> PromptSkipHint {
        let state_gap = match chunks {
            [Some(c)] => u32::try_from(c.state_end - c.end).ok(),
            _ => None,
        };
        if let (Some(_), [Some(c)]) = (state_gap, chunks) {
            self.raise_exact_from(c.seq_id, c.state_end);
        }
        PromptSkipHint {
            cut: cut.unwrap_or(0),
            state_gap,
        }
    }

    /// D1 save-time guard: `false` (logged) when a state snapshot of running sequence `seq_idx` at
    /// `end_len` would lie below its `exact_from`.
    pub(super) fn prompt_skip_save_allowed(&self, seq_idx: usize, end_len: usize) -> bool {
        let seq_id = self.running[seq_idx].req.id;
        prompt_skip_target_allowed(&self.prompt_skip_exact_from, seq_id, end_len, "state save")
    }
}

/// `false` (with one warning) when `target` lies below the `exact_from` recorded for `seq_id`.
pub(super) fn prompt_skip_target_allowed(
    exact_from: &HashMap<u64, usize>,
    seq_id: u64,
    target: usize,
    what: &str,
) -> bool {
    match exact_from.get(&seq_id) {
        Some(&from) if target < from => {
            tracing::warn!(
                seq_id,
                target,
                exact_from = from,
                what,
                "W16 D1 guard: refused below the first exact row after a long-prompt skip"
            );
            false
        }
        _ => true,
    }
}

/// CHECKPOINT-20: names the sequence on every planned recurrent-state snapshot save, so a test can tell which
/// request saved the snapshot a later request restores. One line per save; no effect on scheduling.
pub(super) fn log_snapshot_save(seq_id: u64, rows: usize, slot: i32) {
    tracing::info!(seq_id, rows, slot, "W16 snapshot save planned");
}

/// CHECKPOINT-20: names the sequence and the restored row count on every admission that restores a snapshot.
pub(super) fn log_snapshot_restore(seq_id: u64, cached_tokens: usize, restore: Option<(i32, u64)>) {
    if let Some((slot, _)) = restore {
        tracing::info!(seq_id, rows = cached_tokens, slot, "W16 snapshot restore");
    }
}
