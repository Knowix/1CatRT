// SPDX-License-Identifier: Apache-2.0
// 1CatRT — prompt steps in two halves of rows (opt-in, default OFF): `ONECAT_PREFILL_MICROBATCH=1`, needs
// `ONECAT_HOST_REDUCE`. `=idle`: only the steps that no writing chat waits for (`PromptSkipHint::beside_chats`).
// `=2` adds steps of two whole chunks (microbatch_pair.rs); a single chunk still runs in halves. `=2-idle`: both.
//
// At TP4 without peer access every layer of a prompt step waits twice for an all-reduce that runs on the copy engines
// only, while the SMs idle. Here the rows of the step run as two halves, and the sum of one half travels beside the
// kernels of the other. Per layer, all on the compute stream:
//     attention of half 0 | attention of half 1 | MoE of half 0 | MoE of half 1
// Each part ends with the start of its all-reduce (`comm::host_reduce_begin`), and the same half's next part begins with
// the wait for it. At the layers that need all rows at once (Engram gate, drafter capture, last layer of a skipped chunk)
// both halves are finished first and the code of the unsplit step runs.
//
// The halves are views into the buffers of the step, so the existing layer functions run on them unchanged: `in_half`
// puts the views in place of the row buffers. What lives only inside one part (`d_q_full`, `d_workspace`, ...) is shared:
// the parts run one after the other.
//
// Bits: every row gets the bits of the unsplit step.
//   - The half boundary is a boundary of the attention pieces (240 rows), because the last piece of a step picks its key
//     split from its row count.
//   - The dense GEMMs pick kernel and K split from the row count of the whole step (`SelectRows`), and stay on the
//     compute stream where the whole step keeps them there (`qpn8_direct`).
//   - Both halves stay above 128 rows, where mHC, router, index scoring and top-k use the kernels of the whole step.
//   - Half 1 finds the window and KV rows of half 0 in the ring and the KV cache, where the unsplit step reads the same
//     values from its own rows. Later rows are in the cache too early or not at all, and are masked either way.
//   - Sums are taken value by value in rank order (host_reduce.cpp).

use std::mem;
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::comm::{self as ops_comm, OpenReduce};
use onecat_ops::linear::SelectRows;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatStream, Session,
};
use tracing::info;

use super::DeepseekV41Rank;
use super::microbatch_pair::ChunkPair;
use super::types::{DSV41_CAND_TOPK_BLOCKS, DSV41_DCP_CHUNK_ROWS, is_qpn8_direct};
use crate::{GraphCaptureDims, LayerCancelPacer, LinearWeight, StepInput};

pub(super) const ENV_MICROBATCH: &str = "ONECAT_PREFILL_MICROBATCH";
/// Rows of half 0: one attention piece. Half 1 takes the rest.
const FIRST_ROWS: usize = DSV41_DCP_CHUNK_ROWS;
/// Smallest half 1 (the kernels of the unsplit step need more than 128 rows).
const MIN_SECOND_ROWS: usize = 144;
/// Largest step: the fused Q + KV projection takes up to 512 rows.
pub(super) const MAX_ROWS: usize = 512;
/// Smallest step that runs in halves, and smallest chunk of a pair.
pub(super) const MIN_ROWS: usize = FIRST_ROWS + MIN_SECOND_ROWS;
const ROW_BUFFERS: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Halves,
    /// Two whole chunks where the scheduler sends two, else halves.
    Chunks,
}

/// The mode, and whether halves run only while no chat is writing.
fn parse_mode(v: Option<&str>) -> Result<(Mode, bool)> {
    Ok(match v.map(str::trim) {
        None | Some("" | "0" | "off") => (Mode::Off, false),
        Some("1" | "on") => (Mode::Halves, false),
        Some("idle") => (Mode::Halves, true),
        Some("2") => (Mode::Chunks, false),
        Some("2-idle") => (Mode::Chunks, true),
        Some(v) => bail!("{ENV_MICROBATCH}={v}: expected 0, 1, idle, 2 or 2-idle"),
    })
}

pub(super) fn mode_from_env() -> Result<(Mode, bool)> {
    parse_mode(std::env::var(ENV_MICROBATCH).ok().as_deref())
}

/// Rows of both halves, or `None` for a step that runs unsplit.
const fn halves(rows: usize) -> Option<[usize; 2]> {
    if rows < MIN_ROWS || rows > MAX_ROWS {
        return None;
    }
    Some([FIRST_ROWS, rows - FIRST_ROWS])
}

/// Longest KV length at which a whole step scores the index in one piece (2 bytes per key, 1/8 on top for the block
/// maxima), as each half does.
const fn kv_len_limit(workspace_bytes: usize) -> usize {
    workspace_bytes.saturating_sub(4096) / (MAX_ROWS * 9 / 4) / 64 * 64
}

/// Per-rank state, built once after the load.
pub(super) struct MicroBatch {
    /// Views of `row_buffers`, in that order, for each half; `in_half` swaps them in and out.
    views: [Vec<DeviceBuffer>; 2],
    kv_len_limit: usize,
    /// Rows of the whole step while the views of a half are in place, else 0.
    step_rows: i32,
    /// `=idle`: a step beside writing chats runs unsplit.
    only_idle: bool,
    /// The step being prepared runs beside writing chats.
    beside_chats: bool,
    ran: bool,
    /// `ONECAT_PREFILL_MICROBATCH=2`.
    pub(super) pair: Option<ChunkPair>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct LayerKind {
    pub(super) first: bool,
    pub(super) engram: bool,
    pub(super) capture: bool,
    /// Last layer of a skipped chunk: it writes its KV and nothing else.
    pub(super) cut: bool,
}

/// One part of a layer; the number is the half.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Part {
    /// Waits for the MoE sum of the layer before and adds it to the residual.
    Settle(usize),
    /// mHC mixes and attention input, where the layer before could not prepare them (`None` = all rows).
    Mixes(Option<usize>),
    Engram,
    Capture,
    KvOnly,
    /// Attention, then the start of its sum.
    Attention(usize),
    /// Waits for the attention sum, MoE, then the start of its sum.
    Moe(usize),
}

fn layer_parts(l: LayerKind) -> Vec<Part> {
    let joined = l.engram || l.capture || l.cut;
    // The settle of the layer before also prepares the attention of this one, unless an Engram gate sits between.
    let prepared = !l.first && !l.engram;
    let mut parts = Vec::with_capacity(10);
    if joined && !l.first {
        parts.extend([Part::Settle(0), Part::Settle(1)]);
    }
    if l.engram {
        parts.push(Part::Engram);
    }
    if l.capture {
        parts.push(Part::Capture);
    }
    if l.cut {
        if !prepared {
            parts.push(Part::Mixes(None));
        }
        parts.push(Part::KvOnly);
        return parts;
    }
    for k in 0..2 {
        if !joined && !l.first {
            parts.push(Part::Settle(k));
        }
        if !prepared {
            parts.push(Part::Mixes(Some(k)));
        }
        parts.push(Part::Attention(k));
    }
    parts.extend([Part::Moe(0), Part::Moe(1)]);
    parts
}

/// What the parts of one step share. `k` is a half, or a chunk of a pair (microbatch_pair.rs).
pub(super) struct Run<'a> {
    pub(super) sess: &'a Session,
    pub(super) comm: &'a Comm,
    pub(super) parts: [GraphCaptureDims; 2],
    pub(super) softmax_scale: f32,
    /// MoE sums on the FP16 wire (moe_ar16.rs).
    pub(super) ar16: bool,
    pub(super) stream: OnecatStream,
    /// The sum in flight of each part.
    pub(super) open: [Option<OpenReduce>; 2],
    /// Which list of owned KV blocks a part uses, and which lists are written.
    pub(super) block_list: [usize; 2],
    pub(super) mode_a_compacted: [bool; 2],
}

impl Run<'_> {
    fn elems(&self, k: usize, hidden: i32) -> usize {
        self.parts[k].num_tokens as usize * hidden as usize
    }

    /// `stream` waits for the sum of part `k`.
    pub(super) fn finish_sum(&mut self, k: usize) -> Result<()> {
        let open = self.open[k].take().context("no sum in flight")?;
        ops_comm::host_reduce_finish(self.comm, open, self.stream)?;
        Ok(())
    }

    /// For a cancelled step: the copy engines still write into the buffers.
    pub(super) fn finish_open_sums(&mut self) -> Result<()> {
        for k in 0..2 {
            if self.open[k].is_some() {
                self.finish_sum(k)?;
            }
        }
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Reads the switch and cuts the views. After the load: every buffer has its final size.
    pub(super) fn microbatch_init(&mut self, sess: &Session) -> Result<()> {
        let (mode, only_idle) = mode_from_env()?;
        if mode == Mode::Off {
            return Ok(());
        }
        ensure!(
            self.tp_size > 1 && self.dcp_size == 1 && self.is_first_stage() && self.is_last_stage(),
            "{ENV_MICROBATCH} needs TP on one pipeline stage and ONECAT_DSV41_NODCP=1"
        );
        let host_reduce = std::env::var("ONECAT_HOST_REDUCE").ok();
        ensure!(
            !matches!(host_reduce.as_deref(), None | Some("" | "0")),
            "{ENV_MICROBATCH} needs ONECAT_HOST_REDUCE"
        );
        if self.step_io.max_step_tokens < MIN_ROWS {
            info!("{ENV_MICROBATCH}: prompt steps are too short for two halves, off");
            return Ok(());
        }
        let mut views = [Vec::new(), Vec::new()];
        for (buf, row_bytes) in self.row_buffers() {
            let whole = Arc::new(mem::replace(buf, sess.alloc_buffer(0)?));
            let (len, cut) = (whole.len(), (FIRST_ROWS * row_bytes).min(whole.len()));
            *buf = DeviceBuffer::carve(&whole, 0, len)?;
            views[0].push(DeviceBuffer::carve(&whole, 0, cut)?);
            views[1].push(DeviceBuffer::carve(&whole, cut, len - cut)?);
        }
        for v in &mut views {
            v.push(sess.alloc_buffer(8)?); // the half's own `d_query_start_loc`
        }
        let kv_len_limit = kv_len_limit(self.d_workspace.len());
        if self.rank == 0 {
            info!(
                first_half = FIRST_ROWS,
                min_rows = MIN_ROWS,
                max_rows = MAX_ROWS,
                kv_len_limit,
                only_idle,
                "DeepSeek-V4.1 prompt steps run as two halves beside their all-reduces ({ENV_MICROBATCH})"
            );
        }
        let pair = match mode {
            Mode::Chunks => Some(self.chunk_pair_init(sess, kv_len_limit)?),
            _ => None,
        };
        self.microbatch = Some(MicroBatch {
            views,
            kv_len_limit,
            step_rows: 0,
            only_idle,
            beside_chats: false,
            ran: false,
            pair,
        });
        Ok(())
    }

    /// Row buffers that carry data from one part to a later one, with their bytes per row.
    fn row_buffers(&mut self) -> [(&mut DeviceBuffer, usize); ROW_BUFFERS] {
        let h = self.hidden_size as usize;
        let hc = self.hc_count as usize;
        let topk = self.idx_topk as usize;
        [
            (&mut self.d_hidden_fp32, hc * h * 4),
            (&mut self.d_pre_a, 4 * 4),
            (&mut self.d_pre_b, 4 * 4),
            (&mut self.d_post_fp32, 4 * 4),
            (&mut self.d_comb_fp32, 16 * 4),
            (&mut self.d_block_in, h * 2),
            (&mut self.d_block_out_fp16, h * 2),
            (&mut self.d_block_out_fp32, h * 4),
            (&mut self.d_idx_topk, topk * 4),
            (&mut self.d_cand_blocks, DSV41_CAND_TOPK_BLOCKS as usize * 4),
            (&mut self.step_io.d_positions, 4),
            (&mut self.step_io.d_token_to_seq, 4),
        ]
    }

    fn swap_half(&mut self, half: usize, step_rows: i32) {
        let Some(mut mb) = self.microbatch.take() else {
            return;
        };
        let (rows, start) = mb.views[half].split_at_mut(ROW_BUFFERS);
        for ((buf, _), view) in self.row_buffers().into_iter().zip(rows) {
            mem::swap(buf, view);
        }
        if let Some(view) = start.first_mut() {
            mem::swap(&mut self.step_io.d_query_start_loc, view);
        }
        mb.step_rows = step_rows;
        self.microbatch = Some(mb);
    }

    /// Runs `f` with the rows of `half` in place of the whole step.
    fn in_half<T>(
        &mut self,
        half: usize,
        step_rows: i32,
        f: impl FnOnce(&Self) -> Result<T>,
    ) -> Result<T> {
        let _select = SelectRows::new(step_rows)?;
        self.swap_half(half, step_rows);
        let out = f(self);
        self.swap_half(half, 0);
        out
    }

    /// `is_qpn8_direct` for a launch of `rows` rows. In a half it answers for the whole step, whose dense GEMMs use the
    /// shared cuBLASLt path and so must not run on a second stream.
    pub(super) fn qpn8_direct(&self, w: &LinearWeight, rows: i32) -> bool {
        let step_rows = self.microbatch.as_ref().map_or(0, |mb| mb.step_rows);
        is_qpn8_direct(w, rows.max(step_rows))
    }

    /// Notes the hint of the step being prepared (every step: a stale one would gate the next).
    pub(super) fn microbatch_note_step(&mut self, input: &StepInput) {
        if let Some(mb) = self.microbatch.as_mut() {
            mb.beside_chats = input.prompt_skip.beside_chats;
        }
    }

    /// Whether this forward runs in halves. Every input is the same on all ranks.
    pub(super) fn microbatch_step(&self, dims: &GraphCaptureDims, full_range: bool) -> bool {
        self.microbatch.as_ref().is_some_and(|mb| {
            full_range
                && !(mb.only_idle && mb.beside_chats)
                && dims.num_seqs == 1
                && dims.max_q_len == dims.num_tokens
                && halves(dims.num_tokens as usize).is_some()
                && dims.max_kv_len as usize <= mb.kv_len_limit
                && self.step_image_runs.is_empty()
                && !self.verify_save_c2
        })
    }

    /// The layers of one prompt step; the caller checked `microbatch_step`. `Ok(true)` = cancelled.
    pub(super) fn run_layers_in_halves(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        softmax_scale: f32,
        pacer: &mut LayerCancelPacer<'_>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let comm = comm.context("prompt step in halves without a communicator")?;
        let rows = halves(dims.num_tokens as usize).context("prompt step too short for halves")?;
        if let Some(mb) = self.microbatch.as_mut() {
            for (v, n) in mb.views.iter().zip(rows) {
                if let Some(start) = v.last() {
                    start.copy_from_host_slice(&[0i32, n as i32], stream)?;
                }
            }
            if self.rank == 0 && !mem::replace(&mut mb.ran, true) {
                info!(
                    half_0 = rows[0],
                    half_1 = rows[1],
                    "first prompt step in halves"
                );
            }
        }
        let mut run = Run {
            sess,
            comm,
            parts: rows.map(|n| GraphCaptureDims {
                num_tokens: n as i32,
                max_q_len: n as i32,
                ..dims
            }),
            softmax_scale,
            ar16: self.moe_ar16.on_for_step(dims.max_q_len),
            stream,
            open: [None, None],
            block_list: [0, 0],
            mode_a_compacted: [false, false],
        };
        let skip = self.prompt_skip_active(&dims);
        for li in 0..self.layers.len() {
            if pacer.before_layer(li)? {
                run.finish_open_sums()?;
                return Ok(true);
            }
            self.engram_ahead_start(sess, Some(comm), li, dims.num_tokens, stream)?;
            let layer = &self.layers[li];
            let kind = LayerKind {
                first: li == 0,
                engram: layer.engram.is_some(),
                capture: (37..=39).contains(&layer.global_id),
                cut: skip && self.prompt_skip.is_cut(layer.global_id),
            };
            for part in layer_parts(kind) {
                self.run_part(&mut run, dims, li, part)?;
            }
            if kind.cut {
                return Ok(false);
            }
            pacer.after_layer(li, stream)?;
        }
        let end = self.layers.len();
        for k in 0..2 {
            self.run_part(&mut run, dims, end, Part::Settle(k))?;
        }
        Ok(false)
    }

    /// `dims`: the whole step.
    fn run_part(
        &mut self,
        run: &mut Run<'_>,
        dims: GraphCaptureDims,
        li: usize,
        part: Part,
    ) -> Result<()> {
        let (sess, stream, all) = (run.sess, run.stream, dims.num_tokens);
        match part {
            Part::Settle(k) => self.in_half(k, all, |r| r.settle_part(run, k, li)),
            Part::Attention(k) => self.in_half(k, all, |r| r.attention_part(run, k, li)),
            Part::Moe(k) => self.in_half(k, all, |r| r.moe_part(run, k, li)),
            Part::Mixes(Some(k)) => {
                let n = run.parts[k].num_tokens;
                self.in_half(k, all, |r| r.mixes_and_collapse(li, n, stream))
            }
            Part::Mixes(None) => self.mixes_and_collapse(li, all, stream),
            Part::Engram => {
                let layer = &self.layers[li];
                let engram = layer.engram.as_ref().context("no Engram at this layer")?;
                let (comm, id) = (Some(run.comm), layer.global_id);
                self.run_engram(sess, comm, engram, id, all, None, stream)
            }
            Part::Capture => {
                self.capture_dspark_aux(Some(run.comm), self.layers[li].global_id, None, stream)
            }
            Part::KvOnly => {
                let done = self.prompt_skip_kv_only(sess, &self.layers[li], dims, stream)?;
                ensure!(done, "prompt skip: layer {li} is not the cut layer");
                Ok(())
            }
        }
    }

    pub(super) fn mixes_and_collapse(
        &self,
        li: usize,
        rows: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let layer = &self.layers[li];
        let pre = DeviceMutPtr::from_buf(&self.d_pre_b);
        self.run_mhc_mixes(&layer.hc_attn, pre, rows, stream)?;
        let (norm, out) = (layer.attn_norm, &self.d_block_in);
        self.collapse_into(None, None, li.saturating_sub(1), norm, out, rows, stream)
    }

    /// The MoE sum of layer `li - 1` into the residual, fused with the mixes of layer `li` where the unsplit step does.
    pub(super) fn settle_part(&self, run: &mut Run<'_>, k: usize, li: usize) -> Result<()> {
        let (rows, stream) = (run.parts[k].num_tokens, run.stream);
        run.finish_sum(k)?;
        if run.ar16 {
            self.moe_sum_widen(run.elems(k, self.hidden_size), stream)?;
        }
        let block_out = DevicePtr::from_buf(&self.d_block_out_fp32);
        match self.layers.get(li).filter(|next| next.engram.is_none()) {
            Some(next) => self.run_mhc_transition(
                None,
                block_out,
                DevicePtr::from_buf(&self.d_pre_a),
                next.attn_norm,
                &next.hc_attn,
                DeviceMutPtr::from_buf(&self.d_pre_b),
                DeviceMutPtr::from_buf(&self.d_block_in),
                rows,
                true,
                stream,
            ),
            None => ops_mhc::hc_expand_fp32(
                &OnecatHcCollapseExpandDesc {
                    block_out: block_out.as_ptr(),
                    hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                        .as_typed_mut_ptr::<f32>(),
                    post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                    comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                    num_tokens: rows,
                    hidden_size: self.hidden_size,
                    block_out_fp32: true,
                    ..Default::default()
                },
                stream,
            ),
        }
    }

    pub(super) fn attention_part(&self, run: &mut Run<'_>, k: usize, li: usize) -> Result<()> {
        let (dims, elems) = (run.parts[k], run.elems(k, self.hidden_size));
        self.run_layer_attention(
            run.sess,
            Some(run.comm),
            &self.layers[li],
            1,
            dims.num_tokens,
            dims.num_tokens,
            dims.max_kv_len,
            dims.max_blocks_per_seq,
            run.softmax_scale,
            elems,
            true,
            &mut run.mode_a_compacted[run.block_list[k]],
            run.stream,
        )?;
        let out = &self.d_block_out_fp16;
        self.begin_sum(run, k, out, elems, OnecatDtype::ONECAT_DTYPE_FP16)
    }

    pub(super) fn moe_part(&self, run: &mut Run<'_>, k: usize, li: usize) -> Result<()> {
        let (rows, stream) = (run.parts[k].num_tokens, run.stream);
        let elems = run.elems(k, self.hidden_size);
        run.finish_sum(k)?;
        let layer = &self.layers[li];
        self.run_mhc_transition(
            None,
            DevicePtr::from_buf(&self.d_block_out_fp16),
            DevicePtr::from_buf(&self.d_pre_b),
            layer.ffn_norm,
            &layer.hc_ffn,
            DeviceMutPtr::from_buf(&self.d_pre_a),
            DeviceMutPtr::from_buf(&self.d_block_in),
            rows,
            false,
            stream,
        )?;
        self.run_moe_block(
            run.sess,
            Some(run.comm),
            &layer.moe,
            self.num_experts,
            self.top_k,
            rows,
            elems,
            true,
            run.ar16,
            stream,
        )?;
        if run.ar16 {
            self.moe_sum_narrow(elems, stream)?;
            let out = &self.d_block_out_fp16;
            return self.begin_sum(run, k, out, elems, OnecatDtype::ONECAT_DTYPE_FP16);
        }
        let out = &self.d_block_out_fp32;
        self.begin_sum(run, k, out, elems, OnecatDtype::ONECAT_DTYPE_FP32)
    }

    pub(super) fn begin_sum(
        &self,
        run: &mut Run<'_>,
        k: usize,
        buf: &DeviceBuffer,
        elems: usize,
        dtype: OnecatDtype,
    ) -> Result<()> {
        let (send, recv) = (DevicePtr::from_buf(buf), DeviceMutPtr::from_buf(buf));
        let open = ops_comm::host_reduce_begin(run.comm, send, recv, elems, dtype, run.stream)?;
        run.open[k] = Some(open);
        Ok(())
    }
}

#[cfg(test)]
#[path = "microbatch_tests.rs"]
mod tests;
