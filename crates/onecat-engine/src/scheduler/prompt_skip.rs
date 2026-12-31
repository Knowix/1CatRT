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
//
// Periodic marks (W26, `ONECAT_DSV41_PROMPT_SKIP_MARKS=turns|all`, default unset = every target guards the skip): a periodic
// snapshot mark (`periodic_checkpoints`, every 8,192 rows or more) still ends a chunk where it does today, so the chunk plan
// and every row count stay those of the switch-off run. It no longer stops the chunks before it from being cut. The cut then
// raises `exact_from` past the mark, and the D1 save check refuses its snapshot, which would hold stale rings; nothing else
// reads it. `turns` applies this only to requests that restored a prefix (a new turn of a chat, whose earlier turn already
// left a restore point at its end); `all` to every request. Split targets (shared beginnings) and the replay end always guard.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::OnceLock;

use onecat_models::deepseek_v41::{
    DSV41_PROMPT_SKIP_KEEP_ROWS, prompt_chunk_cut_layer, prompt_cut_reach, prompt_state_end,
    row_owned_splits,
};

use onecat_models::PromptSkipHint;

use super::{ActiveSequence, ContinuousScheduler};

/// Which periodic snapshot marks may lie inside a cut chunk's guard (`ONECAT_DSV41_PROMPT_SKIP_MARKS`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptSkipMarks {
    /// Every checkpoint target guards the skip (switch unset: the behaviour before W26).
    #[default]
    Keep,
    /// Periodic marks of a request that restored a prefix (a new turn) do not stop the skip.
    Turns,
    /// Periodic marks of every request do not stop the skip.
    All,
}

/// Pure parser behind [`prompt_skip_marks_from_env`]: unset, empty, `0` or `keep` = [`PromptSkipMarks::Keep`]; any other
/// value than `turns` or `all` is an error (the caller logs it and keeps the default).
pub fn parse_prompt_skip_marks(v: Option<&str>) -> Result<PromptSkipMarks, String> {
    match v.map(str::trim) {
        None | Some("" | "0" | "keep") => Ok(PromptSkipMarks::Keep),
        Some("turns") => Ok(PromptSkipMarks::Turns),
        Some("all") => Ok(PromptSkipMarks::All),
        Some(other) => Err(format!(
            "ONECAT_DSV41_PROMPT_SKIP_MARKS={other:?} is not one of keep, turns, all"
        )),
    }
}

/// `ONECAT_DSV41_PROMPT_SKIP_MARKS`, read once. A malformed value logs an error and keeps the default.
pub(super) fn prompt_skip_marks_from_env() -> PromptSkipMarks {
    static MARKS: OnceLock<PromptSkipMarks> = OnceLock::new();
    *MARKS.get_or_init(|| {
        let v = std::env::var("ONECAT_DSV41_PROMPT_SKIP_MARKS").ok();
        match parse_prompt_skip_marks(v.as_deref()) {
            Ok(PromptSkipMarks::Keep) => PromptSkipMarks::Keep,
            Ok(m) => {
                tracing::info!(
                    mode = ?m,
                    "W26 periodic snapshot marks do not stop the prompt skip (ONECAT_DSV41_PROMPT_SKIP_MARKS)"
                );
                m
            }
            Err(e) => {
                tracing::error!("{e}; periodic marks keep guarding the prompt skip");
                PromptSkipMarks::Keep
            }
        }
    })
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

    /// Overrides the env-derived periodic-mark mode (tests and explicit configs). No effect while the skip is off.
    pub fn with_prompt_skip_marks(mut self, marks: PromptSkipMarks) -> Self {
        self.prompt_skip_marks = marks;
        self
    }

    /// Whether the periodic marks of `seq` stop the skip no longer (W26): `turns` = the request restored a prefix.
    pub(super) fn prompt_marks_free(&self, seq: &ActiveSequence) -> bool {
        match self.prompt_skip_marks {
            PromptSkipMarks::Keep => false,
            PromptSkipMarks::All => true,
            PromptSkipMarks::Turns => seq.initial_uncached_tokens < seq.req.prompt_tokens.len(),
        }
    }

    /// The targets that guard a cut chunk of `seq`: all of them, or (W26) all but its periodic marks.
    pub(super) fn prompt_guard_targets<'a>(&self, seq: &'a ActiveSequence) -> Cow<'a, [usize]> {
        if !self.prompt_marks_free(seq) || seq.periodic_checkpoints.is_empty() {
            return Cow::Borrowed(&seq.checkpoint_targets);
        }
        let periodic = &seq.periodic_checkpoints;
        Cow::Owned(
            seq.checkpoint_targets
                .iter()
                .copied()
                .filter(|t| periodic.binary_search(t).is_err())
                .collect(),
        )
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
        let guard = self.prompt_guard_targets(seq);
        let cut = prompt_chunk_cut_layer(
            start,
            end,
            seq.req.prompt_tokens.len(),
            keep,
            self.prompt_skip_layered,
            &guard,
        )?;
        let seq_id = seq.req.id;
        drop(guard);
        self.raise_exact_from(seq_id, end + prompt_cut_reach(cut, keep));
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
    /// with only this chunk out.
    fn prompt_chunk_state_end(&self, idx: usize, start: usize, end: usize) -> Option<usize> {
        let on = self.prompt_row_tail && self.prompt_skip_layered && self.prompt_skip_enabled();
        if !on || !row_owned_splits(end - start, usize::MAX) {
            return None;
        }
        let seq = &self.running[idx];
        let len = seq.req.prompt_tokens.len();
        prompt_state_end(start, end, len, &seq.checkpoint_targets)
    }

    /// The hint of a step of `chunks` (`(running index, start, end)`). With one chunk that may leave rows out, a snapshot
    /// before its next planned state would be stale from now on: `exact_from` goes up to that state.
    pub(super) fn prompt_skip_hint(
        &mut self,
        cut: Option<u8>,
        chunks: &[(usize, usize, usize)],
    ) -> PromptSkipHint {
        let mut state_gap = None;
        if let [(idx, start, end)] = *chunks
            && let Some(at) = self.prompt_chunk_state_end(idx, start, end)
            && let Ok(gap) = u32::try_from(at - end)
        {
            self.raise_exact_from(self.running[idx].req.id, at);
            state_gap = Some(gap);
        }
        PromptSkipHint {
            cut: cut.unwrap_or(0),
            state_gap,
            prompt_rows: true, // only `build_prefill_step` asks for this hint
        }
    }

    /// D1 save-time guard: `false` (logged) when a state snapshot of running sequence `seq_idx` at
    /// `end_len` would lie below its `exact_from`.
    pub(super) fn prompt_skip_save_allowed(&self, seq_idx: usize, end_len: usize) -> bool {
        let seq = &self.running[seq_idx];
        let seq_id = seq.req.id;
        // W26: a periodic mark that a cut ran through is expected to be stale. Same decision as the D1 check below,
        // logged as planned instead of as a refusal.
        if self.prompt_marks_free(seq)
            && seq.periodic_checkpoints.binary_search(&end_len).is_ok()
            && let Some(&from) = self.prompt_skip_exact_from.get(&seq_id)
            && end_len < from
        {
            tracing::info!(
                seq_id,
                target = end_len,
                exact_from = from,
                "W26 periodic mark not saved: the prompt skip ran through it"
            );
            return false;
        }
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
