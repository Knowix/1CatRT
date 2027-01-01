// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Dense prefill in row parts, so AllReduces overlap with compute.
//
//   compute : attn A | attn B | MLP A  | MLP B  | attn A' | ...
//   links   :        | up A   | down A | ...
//                             | up B   | down B | ...
//
// Only communicators whose AllReduce stays off the compute stream can do this
// (`prefill_ar_can_split`). The parts give the same bits as one uncut step.

use std::ops::Range;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatCommRmsNormDesc, OnecatStream, Session};

use crate::blocks::dense_ops::forward_dense_mlp_act;
use crate::blocks::step_io::{MAX_ROW_PARTS, StepRows};
use crate::blocks::{
    DenseGqaBuffers, DenseGqaDims, LayerCancelPacer, forward_dense_gqa_attn,
    forward_linear_opt_bias,
};

use super::LlamaQwenRank;

/// Rows per part, more or less. cuBLAS needs about as long for 128 rows as for 256, and computes some
/// `o_proj` shapes with another kernel, and so other rounding, for 128 rows and fewer.
const PART_ROWS: i32 = 256;
/// The prefill attention kernels work on query tiles of at most 64 rows. Cutting between tiles keeps
/// every tile, and so its output bits, as it is in the uncut step.
const ROW_ALIGN: i32 = 64;

/// The row ranges a step of `num_tokens` is cut into.
fn cut(num_tokens: i32) -> Vec<Range<i32>> {
    let n = (num_tokens / PART_ROWS).clamp(1, MAX_ROW_PARTS as i32);
    let edge = |p: i32| match p {
        _ if p == n => num_tokens,
        _ => (num_tokens * p / n + ROW_ALIGN / 2) / ROW_ALIGN * ROW_ALIGN,
    };
    (0..n).map(|p| edge(p)..edge(p + 1)).collect()
}

/// Per part: its two query offsets and the KV length after it.
fn part_meta(parts: &[Range<i32>], num_tokens: i32, kv_len: i32) -> Vec<[i32; 3]> {
    parts
        .iter()
        .map(|rows| [0, rows.end - rows.start, kv_len - num_tokens + rows.end])
        .collect()
}

impl LlamaQwenRank {
    /// Runs every layer in parts and returns `Some(completed)`, or `None`, having done nothing,
    /// when this step cannot be cut: more than one sequence, M-RoPE positions, LoRA, a layer dump,
    /// 256-wide heads (their kernels choose a path by step size), or a communicator without split
    /// AllReduces.
    /// Rows of `d_hidden` before `read_from` may be left unfinished.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_forward_layers_in_parts(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        bufs: &DenseGqaBuffers<'_>,
        dims: DenseGqaDims,
        num_seqs: i32,
        num_tokens: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        read_from: i32,
        pacer: &mut LayerCancelPacer<'_>,
        stream: OnecatStream,
    ) -> Result<Option<bool>> {
        let ar = |norm: DevicePtr| OnecatCommRmsNormDesc {
            hidden_inout: self.d_hidden.as_mut_ptr(),
            residual_inout: self.d_residual.as_mut_ptr(),
            norm_weight: norm.as_ptr(),
            num_tokens,
            hidden_size: self.hidden_size,
            eps: self.rms_eps,
            gemma_style: self.gemma_rms_norm,
            ..Default::default()
        };
        let Some(comm) = comm.filter(|comm| {
            num_seqs == 1
                && num_tokens >= 2 * PART_ROWS
                && self.head_dim <= 128
                && !self.step_io.has_active_mrope
                && !self.lora.layer(0).is_active()
                && self.layer_dump.is_none()
                && self.d_gate_up.len() >= self.d_hidden.len()
                && ops_comm::prefill_ar_can_split(comm, &ar(self.final_norm), stream)
        }) else {
            return Ok(None);
        };

        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let parts = cut(num_tokens);
        let meta = part_meta(&parts, num_tokens, max_kv_len);
        let d_meta = &self.step_io.d_part_meta;
        d_meta.copy_from_host_slice(meta.as_flattened(), stream)?;
        // Most scratch buffers are used up before the next part runs, so they need no cutting.
        let (row_bytes, mid_bytes) = (self.hidden_size as usize * 2, self.inter_local as usize * 2);
        let (mut hidden, mut mid) = (Vec::new(), Vec::new());
        for rows in &parts {
            hidden.push(self.d_hidden.tail(rows.start as usize * row_bytes)?);
            mid.push(self.d_mlp_mid.tail(rows.start as usize * mid_bytes)?);
        }
        let attn_bufs = |p: usize| {
            let row = |buf| DevicePtr::from_buf_offset(buf, parts[p].start as usize * 4);
            DenseGqaBuffers {
                d_hidden: &hidden[p],
                rows: Some(StepRows {
                    positions: row(&self.step_io.d_positions),
                    slot_mapping: row(&self.step_io.d_slot_mapping),
                    query_start_loc: DevicePtr::from_buf_offset(d_meta, p * 12),
                    seq_lens: DevicePtr::from_buf_offset(d_meta, p * 12 + 8),
                }),
                ..*bufs
            }
        };
        // The embedding wrote the residual before layer 0; after that only AllReduces do.
        let begin = |p: usize, chained: bool| {
            let desc = ar(self.final_norm);
            ops_comm::prefill_ar_begin_fp16(comm, &desc, parts[p].clone(), chained, stream)
        };
        let finish = |p: usize, norm| {
            ops_comm::prefill_ar_finish_fp16(comm, &ar(norm), parts[p].clone(), stream)
        };
        // Parts of the last layer that nobody reads only have to write their KV.
        let unread = parts.iter().filter(|rows| rows.end <= read_from).count();

        for (i, layer) in self.layers.iter().enumerate() {
            if pacer.before_layer(i)? {
                for p in 0..if i > 0 { parts.len() } else { 0 } {
                    finish(p, layer.input_layernorm)?;
                }
                return Ok(Some(false));
            }
            let first = if i + 1 == self.layers.len() {
                unread
            } else {
                0
            };
            for (p, &[_, len, kv_len]) in meta.iter().enumerate() {
                if i > 0 {
                    finish(p, layer.input_layernorm)?;
                }
                forward_dense_gqa_attn(
                    sess,
                    Default::default(),
                    &attn_bufs(p),
                    dims,
                    &layer.qkv,
                    layer.q_norm_w,
                    layer.k_norm_w,
                    &layer.o_proj,
                    layer.o_bias,
                    i,
                    1,
                    len,
                    len,
                    kv_len,
                    max_blocks_per_seq,
                    softmax_scale,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                if p >= first {
                    begin(p, i > 0)?;
                }
            }
            for p in first..parts.len() {
                finish(p, layer.post_attention_layernorm)?;
                let len = meta[p][1];
                let (down, bias) = forward_dense_mlp_act(
                    sess,
                    Default::default(),
                    &layer.mlp,
                    self.inter_local,
                    &hidden[p],
                    &self.d_gate_up,
                    &mid[p],
                    &self.d_mlp_aux,
                    len,
                    ws_ptr,
                    ws_bytes,
                    stream,
                )?;
                let bias = if self.rank == 0 {
                    bias
                } else {
                    DevicePtr::null()
                };
                let out = DeviceMutPtr::from_buf(&hidden[p]);
                // cuBLAS rounds K-sliced GGUF weights differently for different row counts. Run
                // those on all rows of the step, and keep the rows of this part.
                let whole = down.is_k_sliced();
                let (input, output, m) = if whole {
                    (
                        &self.d_mlp_mid,
                        DeviceMutPtr::from_buf(&self.d_gate_up),
                        num_tokens,
                    )
                } else {
                    (&*mid[p], out, len)
                };
                let input = DevicePtr::from_buf(input);
                forward_linear_opt_bias(
                    sess, down, bias, input, output, m, ws_ptr, ws_bytes, stream,
                )?;
                if whole {
                    let start = parts[p].start as usize * row_bytes;
                    let rows = DevicePtr::from_buf_offset(&self.d_gate_up, start);
                    ops_mem::memcpy_d2d_async(out, rows, len as usize * row_bytes, stream)?;
                }
                begin(p, true)?;
            }
            pacer.after_layer(i, stream)?;
        }
        for p in unread..parts.len() {
            finish(p, self.final_norm)?;
        }
        Ok(Some(true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parts_cover_every_row_once() {
        for t in [512, 513, 640, 768, 1000, 4096, 16384] {
            let parts = cut(t);
            assert_eq!(parts.len() as i32, (t / 256).min(4));
            assert_eq!((parts[0].start, parts[parts.len() - 1].end), (0, t));
            assert!(parts.windows(2).all(|w| w[0].end == w[1].start));
            assert!(
                parts
                    .iter()
                    .all(|r| r.start % ROW_ALIGN == 0 && r.end - r.start >= 192)
            );
        }
    }

    #[test]
    fn part_meta_places_parts_at_their_kv_positions() {
        // 600 new rows on top of 100 cached ones, cut at row 320.
        let meta = part_meta(&cut(600), 600, 700);
        assert_eq!(meta, [[0, 320, 420], [0, 280, 700]]);
    }
}
