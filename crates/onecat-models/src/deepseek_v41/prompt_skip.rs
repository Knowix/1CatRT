// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-skip — long-prompt skip of Layers 21..39 (opt-in, default OFF).
//
// Layers 21..39 own no compressor and no indexer K projection (checkpoint: only `wq_a/wq_b/wkv/wo_*`,
// plus `indexer.wq_b/weights_proj` on 24/28/32/36). They read earlier positions only through
// (a) Layer 20's ratio-1 compressed KV and index keys (`dsv41_kv_source_of`, `idx_cache_slot`) and
// (b) their own 128-row sliding window (`mla_dcp_compact_keys`: `[pos-127, pos]`, ring of 144).
// So on a long prompt, a prefill chunk that ends at least `keep` rows before the prompt end only has to
// run Layers 0..19 and Layer 20's compressor (compressed KV + index keys + local-KV shadow): nothing a
// later row, the last-row logits, a decode window, a DSpark context row or a state checkpoint reads
// depends on its Layer 20..39 outputs. Exact dependency cone and the minimum keep: `prompt_skip_tests.rs`.
// Analysis and GPU plan: lab-notes/optb/w16-skip/PROPOSAL.md. Same lever as maya-volta-deepseek's
// `MAYA_DS4_PROMPT_SKIP` (`yoco_keep` = (40 - 20) x 127 + 128 = 2,668).
//
// Switch: `ONECAT_DSV41_PROMPT_SKIP=1` (read once by the scheduler and by every rank), optional
// `ONECAT_DSV41_PROMPT_SKIP_KEEP=<rows>` (clamped up to the default 2,668). Unset = no change anywhere.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};
use onecat_ops::{OnecatStream, Session};

use super::DeepseekV41Rank;
use super::types::DeepseekV41Layer;
use crate::{GraphCaptureDims, StepInput};

/// Last KV / index / candidate source layer: the cut. Rows of a skip step stop after its compressor.
pub const DSV41_PROMPT_SKIP_CUT_LAYER: usize = 20;
/// Rows at the prompt end that always run every layer (Maya's `yoco_keep`; 126 rows above the bound).
pub const DSV41_PROMPT_SKIP_KEEP_ROWS: usize = 2_668;
/// Exact lower bound from the dependency cone (`prompt_skip_tests.rs`, auditor CHECKPOINT-14 section 2):
/// last-row logits and the DSpark rows `[n-128, n)`. Not a setting: the enforced keep is 2,668.
pub const DSV41_PROMPT_SKIP_MIN_KEEP_ROWS: usize = 2_541;
const _: () = assert!(DSV41_PROMPT_SKIP_KEEP_ROWS >= DSV41_PROMPT_SKIP_MIN_KEEP_ROWS);
/// Decode (q_len 1) and verify (q_len <= 16) steps never skip.
const PROMPT_SKIP_MIN_Q_LEN: i32 = 17;

/// `Some(keep_rows)` when `ONECAT_DSV41_PROMPT_SKIP=1`, else `None` (default: feature off).
pub fn prompt_skip_keep_rows() -> Option<usize> {
    static KEEP: OnceLock<Option<usize>> = OnceLock::new();
    *KEEP.get_or_init(|| {
        let flag = std::env::var("ONECAT_DSV41_PROMPT_SKIP").ok();
        let keep = std::env::var("ONECAT_DSV41_PROMPT_SKIP_KEEP").ok();
        parse_prompt_skip(flag.as_deref(), keep.as_deref())
    })
}

/// Pure parser behind [`prompt_skip_keep_rows`]: only `"1"` arms it; keep never drops below the default.
pub fn parse_prompt_skip(flag: Option<&str>, keep: Option<&str>) -> Option<usize> {
    if flag.map(str::trim) != Some("1") {
        return None;
    }
    let keep = keep.and_then(|k| k.trim().parse::<usize>().ok());
    Some(
        keep.unwrap_or(DSV41_PROMPT_SKIP_KEEP_ROWS)
            .max(DSV41_PROMPT_SKIP_KEEP_ROWS),
    )
}

/// Whether prefill chunk `[start, end)` of a `prompt_len`-row prompt may stop after the cut layer:
/// it ends `keep` rows before the prompt end, and no state checkpoint target `t` lies in
/// `(start, end + keep)` (a snapshot there would hold stale Layer 21..39 window rings).
pub fn prompt_chunk_skippable(
    start: usize,
    end: usize,
    prompt_len: usize,
    keep: usize,
    checkpoint_targets: &[usize],
) -> bool {
    let guard_end = end.saturating_add(keep);
    start < end
        && guard_end <= prompt_len
        && !checkpoint_targets
            .iter()
            .any(|&t| t > start && t < guard_end)
}

/// Per-rank switch state: `on` from the env at load (single full-depth stage only), `step` per eager step.
#[derive(Debug, Default)]
pub(super) struct PromptSkip {
    on: bool,
    step: bool,
    /// Evidence for the per-step log line: first position, rows and sequences of the noted step.
    first_pos: i32,
    rows: i32,
    seqs: i32,
}

impl PromptSkip {
    pub(super) fn new(start_layer: usize, end_layer: usize, total_layers: usize) -> Self {
        let on = prompt_skip_keep_rows().is_some()
            && start_layer == 0
            && end_layer == total_layers
            && total_layers > DSV41_PROMPT_SKIP_CUT_LAYER + 1;
        if on {
            tracing::info!(
                keep = prompt_skip_keep_rows(),
                "DeepSeek-V4.1 long-prompt skip armed (ONECAT_DSV41_PROMPT_SKIP)"
            );
        }
        Self {
            on,
            ..Self::default()
        }
    }

    /// Re-evaluated on every eager prepare: the scheduler hint plus the model's own guards.
    pub(super) fn note_step(&mut self, input: &StepInput) {
        self.step = self.on
            && input.prompt_skip_upper
            && !input.is_pure_decode
            && input.num_tokens > 0
            && input.max_q_len >= PROMPT_SKIP_MIN_Q_LEN
            && input.logit_token_indices.is_empty();
        self.first_pos = input.positions.first().copied().unwrap_or(-1);
        self.rows = input.num_tokens;
        self.seqs = input.num_seqs;
    }

    /// Active for this forward (a graph capture has decode/verify dims, so a stale flag never cuts it).
    pub(super) fn active(&self, dims: &GraphCaptureDims) -> bool {
        self.step && dims.max_q_len >= PROMPT_SKIP_MIN_Q_LEN
    }
}

impl DeepseekV41Rank {
    /// Last step of the eager prepare: note the skip hint, then upload the step metadata.
    pub(super) fn upload_step_noting_skip(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prompt_skip.note_step(input);
        self.step_io.upload_step(input, |s| s, stream)
    }

    #[inline]
    pub(super) fn prompt_skip_active(&self, dims: &GraphCaptureDims) -> bool {
        self.prompt_skip.active(dims)
    }

    /// Layer-loop hook right after the pre-attention mHC (so `d_block_in` is Layer 20's normed input,
    /// bit-identical to the full run). On a skip step at the cut layer: compressor only (compressed KV,
    /// index keys, local-KV shadow), then `Ok(true)` = stop the loop. Otherwise `Ok(false)`, no work.
    pub(super) fn prompt_skip_kv_only(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<bool> {
        if !self.prompt_skip_active(&dims) || layer.global_id < DSV41_PROMPT_SKIP_CUT_LAYER {
            return Ok(false);
        }
        ensure!(
            layer.global_id == DSV41_PROMPT_SKIP_CUT_LAYER,
            "prompt skip: reached layer {} past the cut",
            layer.global_id
        );
        let comp = layer
            .compressor
            .as_ref()
            .ok_or_else(|| anyhow!("prompt skip: layer 20 has no compressor"))?;
        self.run_mla_compressor(
            sess,
            layer,
            comp,
            dims.num_seqs,
            dims.num_tokens,
            dims.max_blocks_per_seq,
            stream,
        )?;
        // Evidence (CP-14 sec. 6): one rank-0 line per step that took the skip, after every model guard.
        if self.rank == 0 {
            tracing::info!(
                first_pos = self.prompt_skip.first_pos,
                rows = self.prompt_skip.rows,
                seqs = self.prompt_skip.seqs,
                cut_layer = DSV41_PROMPT_SKIP_CUT_LAYER,
                "W16 prompt skip step: layer 20 KV only, layers 21-39 skipped"
            );
        }
        Ok(true)
    }
}
