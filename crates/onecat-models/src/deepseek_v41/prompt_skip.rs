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
// Layered cut (optb/w16-layered, `ONECAT_DSV41_PROMPT_SKIP_LAYERED=1` on top, default OFF): a chunk nearer to
// the prompt end than `keep` still has layers nothing reads. Every layer reaches 127 rows further back than
// the one above it, so Layer L's output is read at most `keep - 127 x (L - 19)` rows before the end
// (255 rows for Layer 38, 2,414 for Layer 21). The chunk runs the layers below its cut in full, writes the
// cut layer's window ring (same kernels, same row count) and stops. Tests: `prompt_skip_layered_tests.rs`.
//
// Rows of a chunk (optb/row-tail, `ONECAT_DSV41_ROW_TAIL=1` on top of the layered cut and `ONECAT_DSV41_ROW_OWNED`,
// default OFF): the same reach holds per row. Below its cut a chunk still ends some rows before the first state anything
// reads, so of Layer L's output only the last `reach(L) - gap` rows are read (`prompt_rows_read`). The kernels run on all rows;
// the others are left out of the exchanges between the ranks (row_owned.rs).
//
// Switch: `ONECAT_DSV41_PROMPT_SKIP=1` (read once by the scheduler and by every rank), optional
// `ONECAT_DSV41_PROMPT_SKIP_KEEP=<rows>` (clamped up to the default 2,668). Unset = no change anywhere.

use std::sync::OnceLock;

use anyhow::{Result, anyhow, ensure};
use onecat_ops::{OnecatStream, Session};

use super::DeepseekV41Rank;
use super::types::{DSV41_SLIDING_WINDOW, DeepseekV41Layer};
use crate::{GraphCaptureDims, StepInput};

/// Last KV / index / candidate source layer: the cut. Rows of a skip step stop after its compressor.
pub const DSV41_PROMPT_SKIP_CUT_LAYER: usize = 20;
/// Rows at the prompt end that always run every layer (Maya's `yoco_keep`; 126 rows above the bound).
pub const DSV41_PROMPT_SKIP_KEEP_ROWS: usize = 2_668;
/// Exact lower bound from the dependency cone (`prompt_skip_tests.rs`, auditor CHECKPOINT-14 section 2):
/// last-row logits and the DSpark rows `[n-128, n)`. Not a setting: the enforced keep is 2,668.
pub const DSV41_PROMPT_SKIP_MIN_KEEP_ROWS: usize = 2_541;
const _: () = assert!(DSV41_PROMPT_SKIP_KEEP_ROWS >= DSV41_PROMPT_SKIP_MIN_KEEP_ROWS);
/// Highest cut of the layered skip. Layers 38 and 39 (their outputs and the DSpark rows, inputs of 37..39 in
/// the last 128 rows) are never closer than 255 rows to a skipped chunk's end.
pub const DSV41_PROMPT_SKIP_TOP_CUT_LAYER: usize = 38;
/// Rows each layer looks back beyond the row itself (`mla_dcp_compact_keys`: `[pos-127, pos]`).
const LOOK_BACK: usize = DSV41_SLIDING_WINDOW as usize - 1;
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

/// `ONECAT_DSV41_PROMPT_SKIP_LAYERED=1` (only together with the skip itself).
pub fn prompt_skip_layered() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var("ONECAT_DSV41_PROMPT_SKIP_LAYERED").ok();
        prompt_skip_keep_rows().is_some() && v.as_deref().map(str::trim) == Some("1")
    })
}

/// `ONECAT_DSV41_ROW_TAIL=1` (only together with the layered skip and the row-owned residual).
pub fn prompt_row_tail() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let one = |k: &str| std::env::var(k).is_ok_and(|v| v.trim() == "1");
        prompt_skip_layered() && one("ONECAT_DSV41_ROW_OWNED") && one("ONECAT_DSV41_ROW_TAIL")
    })
}

/// Which periodic snapshot marks may lie inside a cut chunk's guard (`ONECAT_DSV41_PROMPT_SKIP_MARKS`, W26). The scheduler
/// applies it; the model load refuses a value the parser does not know (`flag_combos::check`, CP-54 F-61-3).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptSkipMarks {
    /// Every checkpoint target guards the skip (switch unset: the behaviour before W26).
    #[default]
    Keep,
    /// Periodic marks of a request that restored a turn end (a snapshot saved at the end of an earlier prompt, not a
    /// periodic mark and not a shared beginning) do not stop the skip (CP-54 F-61-1).
    Turns,
    /// Periodic marks of every request do not stop the skip.
    All,
}

/// Unset, empty, `0` or `keep` = [`PromptSkipMarks::Keep`]; `turns`, `all`; anything else is an error.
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

/// Where the first state after chunk `[start, end)` is read: the next checkpoint target or the prompt end. `None` when a
/// target lies inside the chunk.
pub fn prompt_state_end(
    start: usize,
    end: usize,
    prompt_len: usize,
    checkpoint_targets: &[usize],
) -> Option<usize> {
    let next = checkpoint_targets.iter().filter(|&&t| t > start).min();
    let at = next.map_or(prompt_len, |&t| t.min(prompt_len));
    (at >= end).then_some(at)
}

/// How many of the last rows of a chunk of `rows` rows anything reads of layer `layer`'s output, in whole groups of
/// `group` rows and at least one: all below Layer 20 (its compressed KV is read for every row), then `reach(layer) - gap`,
/// with `gap` rows from the chunk's end to [`prompt_state_end`].
pub fn prompt_rows_read(layer: usize, keep: usize, gap: usize, rows: usize, group: usize) -> usize {
    if layer < DSV41_PROMPT_SKIP_CUT_LAYER {
        return rows;
    }
    prompt_cut_reach(layer, keep)
        .saturating_sub(gap)
        .max(1)
        .next_multiple_of(group)
        .min(rows)
}

/// Rows that must lie between a chunk's end and the first state anything reads (prompt end or checkpoint
/// target) for the chunk to stop at layer `cut`: `keep` for Layer 20 (compressor only, no window ring),
/// else the reach of the cut layer's output.
pub fn prompt_cut_reach(cut: usize, keep: usize) -> usize {
    if cut <= DSV41_PROMPT_SKIP_CUT_LAYER {
        keep
    } else {
        keep.saturating_sub(LOOK_BACK * (cut + 1 - DSV41_PROMPT_SKIP_CUT_LAYER))
    }
}

/// The layer at which prefill chunk `[start, end)` may stop (that layer writes KV only), or `None` = run
/// every layer. Without `layered` this is [`prompt_chunk_skippable`] with cut 20.
pub fn prompt_chunk_cut_layer(
    start: usize,
    end: usize,
    prompt_len: usize,
    keep: usize,
    layered: bool,
    checkpoint_targets: &[usize],
) -> Option<usize> {
    if prompt_chunk_skippable(start, end, prompt_len, keep, checkpoint_targets) {
        return Some(DSV41_PROMPT_SKIP_CUT_LAYER);
    }
    if !layered {
        return None;
    }
    (DSV41_PROMPT_SKIP_CUT_LAYER + 1..=DSV41_PROMPT_SKIP_TOP_CUT_LAYER).find(|&cut| {
        let reach = prompt_cut_reach(cut, keep);
        prompt_chunk_skippable(start, end, prompt_len, reach, checkpoint_targets)
    })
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
#[derive(Clone, Debug, Default)]
pub(super) struct PromptSkip {
    on: bool,
    /// The noted step's cut layer, 0 = the step runs every layer.
    cut: usize,
    /// Evidence for the per-step log line: first position, rows and sequences of the noted step.
    first_pos: i32,
    rows: i32,
    seqs: i32,
    /// Rows from the noted step's end to the next state that is read (`ONECAT_DSV41_ROW_TAIL`), `None` = not known.
    state_gap: Option<usize>,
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
                layered = prompt_skip_layered(),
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
        let cut = usize::from(input.prompt_skip.cut);
        let top = if prompt_skip_layered() {
            DSV41_PROMPT_SKIP_TOP_CUT_LAYER
        } else {
            DSV41_PROMPT_SKIP_CUT_LAYER
        };
        let skip = self.on
            && (DSV41_PROMPT_SKIP_CUT_LAYER..=top).contains(&cut)
            && !input.is_pure_decode
            && input.num_tokens > 0
            && input.max_q_len >= PROMPT_SKIP_MIN_Q_LEN
            && input.logit_token_indices.is_empty();
        self.cut = if skip { cut } else { 0 };
        self.state_gap = input
            .prompt_skip
            .state_gap
            .filter(|_| self.on && prompt_row_tail() && !input.is_pure_decode)
            .map(|g| g as usize);
        self.first_pos = input.positions.first().copied().unwrap_or(-1);
        self.rows = input.num_tokens;
        self.seqs = input.num_seqs;
    }

    /// `(keep, gap)` for [`prompt_rows_read`] when the noted step may leave rows out of the exchanges.
    pub(super) fn row_tail(&self) -> Option<(usize, usize)> {
        prompt_skip_keep_rows().zip(self.state_gap)
    }

    /// Whether layer `id` is the last one of a skipped chunk.
    pub(super) fn is_cut(&self, id: usize) -> bool {
        self.cut == id
    }

    /// The layer at which this forward stops, `None` = it runs every layer.
    pub(super) fn cut_of(&self, dims: &GraphCaptureDims) -> Option<usize> {
        self.active(dims).then_some(self.cut)
    }

    /// Active for this forward (a graph capture has decode/verify dims, so a stale flag never cuts it).
    pub(super) fn active(&self, dims: &GraphCaptureDims) -> bool {
        self.cut != 0 && dims.max_q_len >= PROMPT_SKIP_MIN_Q_LEN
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
        self.moe_ar16.note_step(input); // W17 port: rule (a), moe_ar16.rs
        self.microbatch_note_step(input);
        self.step_io.upload_step(input, |s| s, stream)
    }

    #[inline]
    pub(super) fn prompt_skip_active(&self, dims: &GraphCaptureDims) -> bool {
        self.prompt_skip.active(dims)
    }

    /// Layer-loop hook right after the pre-attention mHC (so `d_block_in` is the cut layer's normed input,
    /// bit-identical to the full run). On a skip step at the cut layer: KV only, then `Ok(true)` = stop the
    /// loop. Layer 20: compressed KV, index keys and local-KV shadow. Layers 21..=38 (layered): the window
    /// ring, through the full run's own projection, ring-prep and commit calls. Otherwise `Ok(false)`, no work.
    pub(super) fn prompt_skip_kv_only(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        dims: GraphCaptureDims,
        stream: OnecatStream,
    ) -> Result<bool> {
        let cut = self.prompt_skip.cut;
        if !self.prompt_skip_active(&dims) || layer.global_id < cut {
            return Ok(false);
        }
        ensure!(
            layer.global_id == cut,
            "prompt skip: reached layer {} past the cut {cut}",
            layer.global_id
        );
        if cut == DSV41_PROMPT_SKIP_CUT_LAYER {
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
        } else {
            ensure!(
                layer.compressor.is_none(),
                "prompt skip: layer {cut} owns a compressor"
            );
            self.run_mla_qkv_ring_prep(sess, layer, dims.num_tokens, false, stream)?;
            self.commit_prefill_ring(layer, dims.num_seqs, stream)?;
        }
        // Evidence (CP-14 sec. 6): one rank-0 line per step that took the skip, after every model guard.
        if self.rank == 0 {
            if cut == DSV41_PROMPT_SKIP_CUT_LAYER {
                tracing::info!(
                    first_pos = self.prompt_skip.first_pos,
                    rows = self.prompt_skip.rows,
                    seqs = self.prompt_skip.seqs,
                    cut_layer = cut,
                    "W16 prompt skip step: layer 20 KV only, layers 21-39 skipped"
                );
            } else {
                tracing::info!(
                    first_pos = self.prompt_skip.first_pos,
                    rows = self.prompt_skip.rows,
                    seqs = self.prompt_skip.seqs,
                    cut_layer = cut,
                    "W16 layered skip step: cut layer window KV only, layers above it skipped"
                );
            }
        }
        Ok(true)
    }
}
