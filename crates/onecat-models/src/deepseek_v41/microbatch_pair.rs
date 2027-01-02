// SPDX-License-Identifier: Apache-2.0
// 1CatRT — two whole prompt chunks in one step, each beside the all-reduces of the other (`ONECAT_PREFILL_MICROBATCH=2`).
//
// Halves of a chunk (microbatch.rs) hide the sums behind small launches: the MoE and dense kernels cost more per row, and a
// half computes for less time than a sum travels. Here the two parts are two chunks of the normal size. Per layer:
//     attention of chunk 0 | attention of chunk 1 | MoE of chunk 0 | MoE of chunk 1
// An Engram gate, a drafter capture or the last layer of a skipped chunk needs the rows of its own chunk only, so nothing
// joins the two. Chunk 0 may stop at a lower layer than chunk 1, which then goes on alone.
//
// Bits: each chunk gets the launches of its own step. The scheduler plans the same chunks as with one chunk per step
// (`StepInput::split_lead` gives them back), and every launch takes the rows, KV length, block table and positions of its
// chunk. At each layer chunk 0 writes its KV, rings and compressor state before chunk 1 reads them, as with two steps.
// Only the order between the layers of different chunks moves. Sums are taken value by value in rank order.
//
// Memory: chunk 1 has its own copy of every buffer that carries data from one part to a later one (`side_buffers`, about
// 107 MiB at TP4). They lie at the end of the index score buffer. That one serves launches of up to 240 rows; a chunk of a
// pair has more and scores in `d_workspace` up to `kv_len_limit`. Scratch used inside one part is shared.

use std::mem;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use tracing::info;

use super::DeepseekV41Rank;
use super::engram_ahead::start_layer;
use super::engram_host::EngramTicket;
use super::microbatch::{ENV_MICROBATCH, LayerKind, MAX_ROWS, MIN_ROWS, Mode, Run, mode_from_env};
use super::prompt_skip::PromptSkip;
use super::types::{
    DSV41_CAND_TOPK_BLOCKS, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_INDEX_TOPK,
};
use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, PromptPairCaps, StepCancelContext,
    StepInput,
};

/// Chunk 0 must stop below the first layer the drafter captures (37): only one chunk of a step may fill its context.
const MAX_LEAD_CUT: u8 = 36;
const ALIGN: usize = 256;

/// What belongs to chunk 1, and the pair that is prepared.
pub(super) struct ChunkPair {
    /// Buffers of chunk 1 in the order of `side_buffers`; `swap_side` puts them in place of those of chunk 0.
    side: Vec<DeviceBuffer>,
    skip: PromptSkip,
    tickets: Vec<Option<EngramTicket>>,
    /// The index score buffer without the part that holds `side`; in place while a pair runs.
    scores: DeviceBuffer,
    caps: PromptPairCaps,
    prepared: Option<[GraphCaptureDims; 2]>,
    ran: bool,
}

/// One part of a layer, for one chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkPart {
    /// Token embedding, then the start of its sum.
    Embed,
    /// Waits for the embedding, fills the residual.
    Ingress,
    /// Starts the gather of the Engram layer with this index.
    Gather(usize),
    /// Waits for the MoE sum of the layer before and adds it to the residual.
    Settle,
    Engram,
    Capture,
    /// mHC mixes and attention input, where the layer before could not prepare them.
    Mixes,
    /// The last layer of a skipped chunk.
    KvOnly,
    /// Attention, then the start of its sum.
    Attention,
    /// Waits for the attention sum, MoE, then the start of its sum.
    Moe,
}

/// Where a gather starts: at the top of `layer`, or there behind the gate of chunk 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GatherStart {
    layer: usize,
    behind_gate: bool,
    chunk: usize,
    at: usize,
}

/// One gather at a time: each waits for the end of the one before. Chunk 1 starts half way between the start of chunk 0
/// and its gate.
fn gather_starts(kinds: &[LayerKind]) -> Vec<GatherStart> {
    let mut out = Vec::new();
    let mut previous = None;
    for (at, _) in kinds.iter().enumerate().filter(|(_, l)| l.engram) {
        let first = start_layer(at, previous);
        let middle = first + (at - first) / 2;
        let behind_gate = middle == first;
        for (chunk, layer, behind_gate) in [
            (0, first, false),
            (1, if behind_gate { at } else { middle }, behind_gate),
        ] {
            out.push(GatherStart {
                layer,
                behind_gate,
                chunk,
                at,
            });
        }
        previous = Some(at);
    }
    out
}

/// The parts of a step per layer, then those behind the last layer. `cuts`: the layer at which each chunk stops.
fn pair_parts(
    kinds: &[LayerKind],
    cuts: [Option<usize>; 2],
    ahead: bool,
) -> Vec<Vec<(usize, ChunkPart)>> {
    let gathers = if ahead {
        gather_starts(kinds)
    } else {
        Vec::new()
    };
    let mut out = Vec::with_capacity(kinds.len() + 1);
    for (li, l) in kinds.iter().enumerate() {
        let mut parts = Vec::with_capacity(16);
        let start = |behind_gate: bool| {
            let due = move |g: &&GatherStart| g.layer == li && g.behind_gate == behind_gate;
            gathers
                .iter()
                .filter(due)
                .map(|g| (g.chunk, ChunkPart::Gather(g.at)))
        };
        if l.first {
            parts.extend([(0, ChunkPart::Embed), (1, ChunkPart::Embed)]);
        }
        parts.extend(start(false));
        let runs = |k: &usize| cuts[*k].is_none_or(|cut| li <= cut);
        for k in (0..2).filter(runs) {
            let enter = if l.first {
                ChunkPart::Ingress
            } else {
                ChunkPart::Settle
            };
            parts.push((k, enter));
            if l.engram {
                parts.push((k, ChunkPart::Engram));
                if k == 0 {
                    parts.extend(start(true));
                }
            }
            if l.capture {
                parts.push((k, ChunkPart::Capture));
            }
            if l.first || l.engram {
                parts.push((k, ChunkPart::Mixes));
            }
            let last = cuts[k] == Some(li);
            parts.push((
                k,
                if last {
                    ChunkPart::KvOnly
                } else {
                    ChunkPart::Attention
                },
            ));
        }
        let full = |k: &usize| cuts[*k].is_none_or(|cut| li < cut);
        parts.extend((0..2).filter(full).map(|k| (k, ChunkPart::Moe)));
        out.push(parts);
    }
    let whole = (0..2).filter(|&k| cuts[k].is_none());
    out.push(whole.map(|k| (k, ChunkPart::Settle)).collect());
    out
}

/// Bytes `side_buffers` need at most, for the size of the index score buffer.
fn side_bytes(hidden: usize, hc: usize, tp: usize, max_blocks: usize) -> usize {
    let engram_cols = 5 * hidden / tp.max(1);
    let row = (hc * hidden * 4)                              // residual
        + 4 * 16 + 64                                        // pre-mixes, post, comb
        + hidden * (2 + 2 + 4)                               // block input and outputs
        + (DSV41_INDEX_TOPK + DSV41_CAND_TOPK_BLOCKS) as usize * 4
        + 3 * 4                                              // token ids, positions, sequence
        + engram_cols * 2 * (1 + tp)                         // own and gathered keys and values
        + 2 * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES;
    row * MAX_ROWS + max_blocks * 4 + 64 * ALIGN
}

/// FP16 elements of the index score buffer: `elems`, or more where the buffers of chunk 1 need it (mode 2).
pub(super) fn score_elems(
    elems: usize,
    stride: usize,
    hidden: usize,
    hc: usize,
    tp: usize,
    max_blocks: usize,
) -> Result<usize> {
    if mode_from_env()?.0 != Mode::Chunks {
        return Ok(elems);
    }
    Ok(elems.max(side_bytes(hidden, hc, tp, max_blocks) / 2 + 2 * stride))
}

/// What is in flight or has arrived of the Engram gathers of one step: `(chunk, layer)`.
#[derive(Default)]
struct Gathers {
    open: Option<(usize, usize)>,
    landed: Vec<(usize, usize)>,
}

impl Gathers {
    fn land(&mut self, comm: &Comm, stream: OnecatStream) -> Result<()> {
        if let Some(g) = self.open.take() {
            ops_comm::host_gather_finish(comm, stream)?;
            self.landed.push(g);
        }
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Cuts the buffers of chunk 1 out of the index score buffer. After the load: every buffer has its final size.
    pub(super) fn chunk_pair_init(
        &mut self,
        sess: &Session,
        kv_len_limit: usize,
    ) -> Result<ChunkPair> {
        ensure!(
            self.moe_ar16.is_on(),
            "{ENV_MICROBATCH}=2 needs ONECAT_DSV41_MOE_AR16=1: the FP32 sum of a whole chunk does not fit the host all-reduce"
        );
        ensure!(
            self.step_io.d_slot_mapping.is_empty() && self.layers.len() > MAX_LEAD_CUT.into(),
            "{ENV_MICROBATCH}=2: unexpected model layout"
        );
        let sizes: Vec<usize> = self.side_buffers().iter().map(|(_, n)| *n).collect();
        let total: usize = sizes.iter().map(|n| n.next_multiple_of(ALIGN)).sum();
        let whole = Arc::new(mem::replace(&mut self.d_idx_scores, sess.alloc_buffer(0)?));
        ensure!(
            whole.len() > total + ALIGN,
            "{ENV_MICROBATCH}=2: {total} B for the second chunk do not fit the index score buffer of {} B",
            whole.len()
        );
        let mut at = (whole.len() - total) / ALIGN * ALIGN;
        let scores = DeviceBuffer::carve(&whole, 0, at)?;
        let mut side = Vec::with_capacity(sizes.len());
        for n in sizes {
            side.push(DeviceBuffer::carve(&whole, at, n)?);
            at += n.next_multiple_of(ALIGN);
        }
        self.d_idx_scores = DeviceBuffer::carve(&whole, 0, whole.len())?;
        let caps = PromptPairCaps {
            min_rows: MIN_ROWS,
            max_rows: MAX_ROWS.min(self.step_io.max_step_tokens),
            max_kv_len: kv_len_limit,
            max_lead_cut: MAX_LEAD_CUT,
        };
        if self.rank == 0 {
            info!(
                min_rows = caps.min_rows,
                max_rows = caps.max_rows,
                kv_len_limit,
                second_chunk_mib = total >> 20,
                "DeepSeek-V4.1 prompt steps run two whole chunks beside their all-reduces ({ENV_MICROBATCH}=2)"
            );
        }
        Ok(ChunkPair {
            side,
            skip: self.prompt_skip.clone(),
            tickets: self.engram_channels.iter().map(|_| None).collect(),
            scores,
            caps,
            prepared: None,
            ran: false,
        })
    }

    pub(super) fn chunk_pair_caps(&self) -> Option<PromptPairCaps> {
        let pair = self.microbatch.as_ref()?.pair.as_ref()?;
        Some(pair.caps)
    }

    /// Buffers that hold something of one chunk from one part to a later one, with the bytes of one chunk.
    fn side_buffers(&mut self) -> Vec<(&mut DeviceBuffer, usize)> {
        // The first twelve are the `row_buffers` of a half (that call borrows all of `self`).
        let (h, hc) = (self.hidden_size as usize, self.hc_count as usize);
        let list_row = self.step_io.max_blocks_per_seq_cap * 4;
        let rows: [(&mut DeviceBuffer, usize); 15] = [
            (&mut self.d_hidden_fp32, hc * h * 4),
            (&mut self.d_pre_a, 4 * 4),
            (&mut self.d_pre_b, 4 * 4),
            (&mut self.d_post_fp32, 4 * 4),
            (&mut self.d_comb_fp32, 16 * 4),
            (&mut self.d_block_in, h * 2),
            (&mut self.d_block_out_fp16, h * 2),
            (&mut self.d_block_out_fp32, h * 4),
            (&mut self.d_idx_topk, self.idx_topk as usize * 4),
            (&mut self.d_cand_blocks, DSV41_CAND_TOPK_BLOCKS as usize * 4),
            (&mut self.step_io.d_positions, 4),
            (&mut self.step_io.d_token_to_seq, 4),
            (&mut self.step_io.d_token_ids, 4),
            (&mut self.d_engram_local, 5 * h / self.tp_size * 2),
            (&mut self.d_engram_gathered, 5 * h * 2),
        ];
        let mut out: Vec<(&mut DeviceBuffer, usize)> = Vec::with_capacity(rows.len() + 6);
        for (buf, row) in rows {
            let bytes = (MAX_ROWS * row).min(buf.len());
            out.push((buf, bytes));
        }
        for (buf, bytes) in [
            (&mut self.step_io.d_seq_lens, 4),
            (&mut self.step_io.d_query_start_loc, 8),
            (&mut self.d_idx_owned_lb, list_row),
            (&mut self.d_idx_owned_counts, 4),
        ] {
            let bytes = bytes.min(buf.len());
            out.push((buf, bytes));
        }
        for ch in &mut self.engram_channels {
            let row = DSV41_ENGRAM_HEADS * ch.host.codec.row_bytes();
            let bytes = (MAX_ROWS * row).min(ch.raw.len());
            out.push((&mut ch.raw, bytes));
        }
        out
    }

    fn with_pair(&mut self, f: impl FnOnce(&mut Self, &mut ChunkPair)) {
        let Some(mut pair) = self.microbatch.as_mut().and_then(|mb| mb.pair.take()) else {
            return;
        };
        f(self, &mut pair);
        if let Some(mb) = self.microbatch.as_mut() {
            mb.pair = Some(pair);
        }
    }

    /// Exchanges what belongs to chunk 0 with what belongs to chunk 1. Twice = no change.
    fn swap_side(&mut self) {
        self.with_pair(|r, pair| {
            for ((buf, _), other) in r.side_buffers().into_iter().zip(&mut pair.side) {
                mem::swap(buf, other);
            }
            mem::swap(&mut r.prompt_skip, &mut pair.skip);
            for (ch, other) in r.engram_channels.iter_mut().zip(&mut pair.tickets) {
                if let Ok(ticket) = ch.pending.get_mut() {
                    mem::swap(ticket, other);
                }
            }
        });
    }

    /// Runs `f` with the buffers and the step state of chunk `k` in place.
    fn in_chunk<T>(&mut self, k: usize, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        if k == 0 {
            return f(self);
        }
        self.swap_side();
        let out = f(self);
        self.swap_side();
        out
    }

    /// `prepare_step` of a step with `prompt_skip.lead`: each chunk as its own step.
    pub(super) fn chunk_pair_prepare(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let caps = self
            .chunk_pair_caps()
            .context("a step of two prompt chunks without ONECAT_PREFILL_MICROBATCH=2")?;
        let steps = input.split_lead(self.block_size)?;
        for s in &steps {
            let rows = s.num_tokens as usize;
            ensure!(
                (caps.min_rows..=caps.max_rows).contains(&rows)
                    && s.max_kv_len as usize <= caps.max_kv_len
                    && s.prompt_skip.prompt_rows,
                "a prompt chunk of {rows} rows at KV length {} cannot run in a pair",
                s.max_kv_len
            );
        }
        for (k, s) in steps.iter().enumerate() {
            self.in_chunk(k, |r| match r.spec {
                Some(_) => r.spec_prepare_step(s, stream),
                None => r.prepare_step_phys(s, stream),
            })?;
        }
        let lead_cut = self.prompt_skip.cut_of(&steps[0].forward_dims());
        ensure!(
            lead_cut.is_some_and(|cut| cut <= MAX_LEAD_CUT.into()),
            "the first chunk of a pair stops at {lead_cut:?}"
        );
        let dims = steps.map(|s| s.forward_dims());
        self.with_pair(|_, pair| pair.prepared = Some(dims));
        Ok(())
    }

    /// The prepared pair, if this forward is its own.
    pub(super) fn take_chunk_pair(
        &mut self,
        dims: &GraphCaptureDims,
    ) -> Option<[GraphCaptureDims; 2]> {
        let pair = self.microbatch.as_mut()?.pair.as_mut()?;
        let parts = pair.prepared.take()?;
        (parts[0].num_tokens + parts[1].num_tokens == dims.num_tokens).then_some(parts)
    }

    pub(super) fn forward_chunk_pair(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        parts: [GraphCaptureDims; 2],
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let comm = comm.context("two prompt chunks without a communicator")?;
        let mut first = false;
        self.with_pair(|r, pair| {
            mem::swap(&mut r.d_idx_scores, &mut pair.scores);
            first = !mem::replace(&mut pair.ran, true);
        });
        if first && self.rank == 0 {
            let rows = parts.map(|p| p.num_tokens);
            info!(?rows, "first prompt step of two chunks");
        }
        let out = self.run_chunk_pair(sess, comm, parts, logit_token_indices, cancel, stream);
        self.with_pair(|r, pair| mem::swap(&mut r.d_idx_scores, &mut pair.scores));
        if matches!(out, Ok(ForwardOutcome::Aborted)) {
            for k in 0..2 {
                self.in_chunk(k, |r| {
                    r.drop_engram_tickets();
                    Ok(())
                })?;
            }
        }
        out
    }

    fn run_chunk_pair(
        &mut self,
        sess: &Session,
        comm: &Comm,
        parts: [GraphCaptureDims; 2],
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let rows = parts[0].num_tokens + parts[1].num_tokens;
        let mut pacer = LayerCancelPacer::new(cancel, rows);
        let mut cuts = [None; 2];
        for (k, cut) in cuts.iter_mut().enumerate() {
            *cut = self.in_chunk(k, |r| Ok(r.prompt_skip.cut_of(&parts[k])))?;
        }
        let kinds: Vec<LayerKind> = self
            .layers
            .iter()
            .enumerate()
            .map(|(li, layer)| LayerKind {
                first: li == 0,
                engram: layer.engram.is_some(),
                capture: (37..=39).contains(&layer.global_id),
                cut: false,
            })
            .collect();
        ensure!(
            self.moe_ar16.on_for_step(parts[0].max_q_len),
            "two prompt chunks without the FP16 MoE sum"
        );
        let mut run = Run {
            sess,
            comm,
            parts,
            softmax_scale: 1.0f32 / (self.head_dim as f32).sqrt(),
            ar16: true,
            stream,
            open: [None, None],
            block_list: [0, 1],
            mode_a_compacted: [false, false],
        };
        self.engram_ahead_settle(Some(comm), stream)?;
        let mut gathers = Gathers::default();
        let plan = pair_parts(&kinds, cuts, self.engram_ahead_on());
        for (li, layer) in plan.iter().enumerate() {
            let inside = li < kinds.len() && !layer.is_empty();
            if inside && pacer.before_layer(li)? {
                run.finish_open_sums()?;
                gathers.land(comm, stream)?;
                return Ok(ForwardOutcome::Aborted);
            }
            for &(k, part) in layer {
                self.in_chunk(k, |r| r.run_chunk_part(&mut run, &mut gathers, k, li, part))?;
            }
            if inside {
                pacer.after_layer(li, stream)?;
            }
        }
        if cuts[1].is_some() {
            return Ok(ForwardOutcome::Completed(std::ptr::null())); // no row of the step has logits
        }
        if pacer.check_before_head(kinds.len()) {
            return Ok(ForwardOutcome::Aborted);
        }
        let before = parts[0].num_tokens;
        let own = logit_token_indices.map(|l| l.iter().map(|&i| i - before).collect::<Vec<i32>>());
        let logits = self.in_chunk(1, |r| {
            let n = parts[1].num_tokens;
            r.run_final_stage_lm_head(sess, Some(comm), n, None, own.as_deref(), stream)
        })?;
        Ok(ForwardOutcome::Completed(logits))
    }

    /// One part, with the buffers of chunk `k` in place.
    fn run_chunk_part(
        &mut self,
        run: &mut Run<'_>,
        gathers: &mut Gathers,
        k: usize,
        li: usize,
        part: ChunkPart,
    ) -> Result<()> {
        let (sess, comm, stream, dims) = (run.sess, run.comm, run.stream, run.parts[k]);
        let rows = dims.num_tokens;
        match part {
            ChunkPart::Embed => self.embed_chunk(run, k),
            ChunkPart::Ingress => {
                if run.open[k].is_some() {
                    run.finish_sum(k)?;
                }
                ops_mhc::hc_init_fp32(
                    DevicePtr::from_buf(&self.d_block_in),
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    rows,
                    self.hidden_size,
                    stream,
                )
            }
            ChunkPart::Gather(at) => {
                gathers.land(comm, stream)?;
                let engram = self.layers[at].engram.as_ref();
                let engram = engram.context("no Engram at this layer")?;
                if self.engram_gather_begin(sess, Some(comm), engram, rows, stream)? {
                    gathers.open = Some((k, at));
                }
                Ok(())
            }
            ChunkPart::Engram => {
                if gathers.open == Some((k, li)) {
                    gathers.land(comm, stream)?;
                }
                let layer = &self.layers[li];
                let engram = layer.engram.as_ref().context("no Engram at this layer")?;
                if gathers.landed.contains(&(k, li)) {
                    return self.engram_gathered_gate(engram, rows, stream);
                }
                let id = layer.global_id;
                self.run_engram(sess, Some(comm), engram, id, rows, None, stream)
            }
            ChunkPart::Settle => self.settle_part(run, k, li),
            ChunkPart::Capture => {
                self.capture_dspark_aux(Some(comm), self.layers[li].global_id, None, stream)
            }
            ChunkPart::Mixes => self.mixes_and_collapse(li, rows, stream),
            ChunkPart::KvOnly => {
                let done = self.prompt_skip_kv_only(sess, &self.layers[li], dims, stream)?;
                ensure!(done, "prompt skip: layer {li} is not the cut layer");
                Ok(())
            }
            ChunkPart::Attention => self.attention_part(run, k, li),
            ChunkPart::Moe => self.moe_part(run, k, li),
        }
    }

    fn embed_chunk(&self, run: &mut Run<'_>, k: usize) -> Result<()> {
        let (rows, hidden, stream) = (run.parts[k].num_tokens, self.hidden_size, run.stream);
        self.stage_rope_rows(rows, stream)?;
        let ids = DevicePtr::from_buf(&self.step_io.d_token_ids);
        let out = DeviceMutPtr::from_buf(&self.d_block_in);
        let Some(vp) = &self.embed_vp else {
            let (table, vocab) = (self.embed_tokens, self.vocab_size);
            return ops_tensor::embedding_lookup_fp16(ids, table, out, rows, hidden, vocab, stream);
        };
        vp.lookup_own(ids, out, rows, hidden, stream)?;
        let elems = rows as usize * hidden as usize;
        let fp16 = OnecatDtype::ONECAT_DTYPE_FP16;
        self.begin_sum(run, k, &self.d_block_in, elems, fp16)
    }
}

#[cfg(test)]
#[path = "microbatch_pair_tests.rs"]
mod tests;
