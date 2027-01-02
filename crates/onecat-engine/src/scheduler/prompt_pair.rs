// SPDX-License-Identifier: Apache-2.0
// 1CatRT — two prompt chunks of one request in one step (`ONECAT_PREFILL_MICROBATCH=2`, off unless the runner asks for it).
//
// The chunks are those of two steps in a row: the same boundaries, the same skip cut per chunk, no snapshot between them.
// A pair is only planned while no request writes (a writer would wait twice as long for its turn) and only where the first
// chunk is a skipped one that stops early enough for the runner. Everywhere else the step holds one chunk, as before.

use onecat_models::{LeadChunk, PromptPairCaps};

use super::ContinuousScheduler;

impl ContinuousScheduler {
    /// Which two chunks the runner takes in one step (`None` = one chunk per step).
    pub fn with_prompt_pair(mut self, caps: Option<PromptPairCaps>) -> Self {
        let chunk = self.prefill_chunk;
        self.prompt_pair = caps.filter(|c| (c.min_rows..=c.max_rows).contains(&chunk));
        if let Some(c) = self.prompt_pair {
            tracing::info!(
                chunk,
                max_kv_len = c.max_kv_len,
                "prompt steps of two chunks while no request writes (ONECAT_PREFILL_MICROBATCH=2)"
            );
        }
        self
    }

    /// Rows of running sequence `idx` in this step, and those of the first chunk when it holds two.
    pub(super) fn choose_prefill_rows(
        &self,
        idx: usize,
        left: usize,
        remaining: usize,
        budget: usize,
    ) -> (usize, Option<usize>) {
        let one = self.choose_prefill_chunk(idx, left, remaining);
        let whole = remaining == budget && budget == self.prefill_chunk && one == budget;
        match self.pair_rows(idx, left, one).filter(|_| whole) {
            Some(rows) => (rows, Some(one)),
            None => (one, None),
        }
    }

    fn pair_rows(&self, idx: usize, left: usize, one: usize) -> Option<usize> {
        let caps = self.prompt_pair?;
        let seq = &self.running[idx];
        let start = seq.prompt_processed;
        let (mid, rows) = (start + one, self.choose_prefill_chunk(idx, left, 2 * one));
        let fits = rows >= one + caps.min_rows
            && start + rows <= caps.max_kv_len
            && seq.req.vision_images.is_empty()
            && seq.req.mrope_positions.is_none()
            // A snapshot of the state after the first chunk needs a step that ends there.
            && !seq.checkpoint_targets.contains(&mid)
            && self.running.iter().all(|s| s.is_prefilling())
            && self.can_ensure_kv(seq.req.id, start, rows);
        let (cut, _) = self.prompt_cut_at(idx, start, mid).filter(|_| fits)?;
        (cut <= caps.max_lead_cut.into()).then_some(rows)
    }

    /// `prompt_chunk_cut` of the step's chunk `[start, end)`; with `lead` rows of a first chunk, of both in turn.
    pub(super) fn prompt_rows_cut(
        &mut self,
        step_cut: Option<u8>,
        idx: usize,
        start: usize,
        end: usize,
        lead: Option<usize>,
    ) -> (Option<u8>, Option<LeadChunk>) {
        let mid = start + lead.unwrap_or(0);
        let first = lead.and_then(|rows| {
            let cut = self.prompt_chunk_cut(Some(0), idx, start, mid)?;
            let rows = u32::try_from(rows).ok()?;
            Some(LeadChunk { rows, cut })
        });
        (self.prompt_chunk_cut(step_cut, idx, mid, end), first)
    }
}

#[cfg(test)]
#[path = "prompt_pair_tests.rs"]
mod tests;
