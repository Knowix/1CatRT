// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GPU Engram weights loader, decode, FP8 wkv, TP4 AllGather, & FP32 gate.

use std::cell::RefCell;
use std::path::Path;
use std::ptr;

use anyhow::{Context, Result};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp8Desc,
    OnecatNgramGateDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::engram_dump;
use super::engram_full::{engram_full_active, engram_full_assemble, engram_full_slot};
use super::engram_host::order::FetchAfter;
use super::engram_host::{EngramTicket, wait_engram_ticket_and_upload};
use super::row_owned::RowSplit;
use super::types::{DSV41_ENGRAM_HEADS, DSV41_RMS_EPS, EngramRowCodec};
use onecat_weights::{SafetensorsSource, SourceDtype, WeightSource};

pub(super) struct EngramGpuWeights {
    pub(super) channel: usize,
    pub(super) codec: EngramRowCodec,
    pub(super) row_bias: i32,
    pub(super) q_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) k_weight_fp32: DeviceBuffer,   // [4, H] FP32
    pub(super) wkv_codes_fp8: DeviceBuffer,   // [local_cols, 6144] FP8 E4M3 (prepacked to QPN8)
    pub(super) wkv_scales_fp32: DeviceBuffer, // [local_cols/32, 192] FP32
    pub(super) local_cols: i32,               // 5*H / tp_size (TP2 12800, TP4 6400)
    pub(super) wkv_qpn8: bool,
    /// `ONECAT_DSV41_ENGRAM_FULL=1` only: every rank's wkv slice by owning rank (`None` here), else empty.
    pub(super) peers: Vec<Option<EngramGpuWeights>>,
}

/// Width of one Engram wkv input row: 24 heads x 256.
pub(super) const DSV41_ENGRAM_WKV_IN: usize = DSV41_ENGRAM_HEADS * 256;

/// One TP rank's Engram weights on the host, read from `engram_small.safetensors` before upload:
/// the `[4, H]` gate vectors widened to FP32, this rank's `wkv.weight` row slice (FP8 E4M3 codes,
/// `[local_cols, 6144]`) and its E8M0 block scales expanded to FP32 (`[local_cols/32, 192]`,
/// divided by `2^row_bias` to undo the row bias the row decode applied).
pub(super) struct EngramSmallHost {
    pub(super) q_f32: Vec<f32>,
    pub(super) k_f32: Vec<f32>,
    pub(super) wkv_codes: Vec<u8>,
    pub(super) wkv_scales: Vec<f32>,
    pub(super) local_cols: usize,
}

/// E8M0 block scale byte -> FP32 `2^(b - 127 - row_bias)` (255 = NaN), exact down to `2^-149`.
pub(super) fn engram_wkv_scale_f32(b: u8, row_bias: i32) -> f32 {
    if b == 255 {
        return f32::NAN;
    }
    let shifted = (b as i32) - row_bias;
    if shifted <= 0 {
        f32::from_bits(0x0040_0000) * 2.0f32.powi(shifted)
    } else {
        f32::from_bits((shifted as u32) << 23)
    }
}

/// Reads and checks one TP rank's share of layer `layer_id`'s Engram weights. `wkv.weight` is split
/// by output rows: rank r of tp owns rows `[r*5H/tp, (r+1)*5H/tp)` (TP2: 12,800 rows each) and the
/// matching `5H/32/tp` scale rows, so `5H/tp` must be a multiple of the 32-row scale block.
pub(super) fn read_engram_small_host(
    sf: &SafetensorsSource,
    layer_id: usize,
    row_bias: i32,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
) -> Result<EngramSmallHost> {
    let prefix = format!("layers.{layer_id}.engram");
    let total_cols = 5 * hidden_size; // 25600
    anyhow::ensure!(
        tp_size > 0 && rank < tp_size && total_cols.is_multiple_of(32 * tp_size),
        "{prefix}: wkv rows {total_cols} cannot be split in 32-row scale blocks over TP{tp_size} (rank {rank})"
    );
    let want = [
        ("q_weight", SourceDtype::Bf16, vec![4, hidden_size]),
        ("k_weight", SourceDtype::Bf16, vec![4, hidden_size]),
        (
            "wkv.weight",
            SourceDtype::Fp8E4m3,
            vec![total_cols, DSV41_ENGRAM_WKV_IN],
        ),
        (
            "wkv.scale",
            SourceDtype::Fp8E8m0,
            vec![total_cols / 32, DSV41_ENGRAM_WKV_IN / 32],
        ),
    ];
    for (name, dtype, shape) in want {
        let name = format!("{prefix}.{name}");
        let meta = sf
            .meta(&name)
            .with_context(|| format!("{name} missing from the Engram small weights"))?;
        anyhow::ensure!(
            meta.dtype == dtype && meta.shape == shape,
            "{name}: {:?} {:?}, expected {dtype:?} {shape:?}",
            meta.dtype,
            meta.shape
        );
    }

    let bf16_to_f32 = |raw: &[u8]| -> Vec<f32> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
            .collect()
    };
    let q_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.q_weight"))?);
    let k_f32 = bf16_to_f32(&sf.read_tensor_vec(&format!("{prefix}.k_weight"))?);

    let local_cols = total_cols / tp_size; // TP2: 12800, TP4: 6400
    let wkv_codes = sf.read_row_slice(
        &format!("{prefix}.wkv.weight"),
        rank * local_cols,
        local_cols,
    )?;
    anyhow::ensure!(
        wkv_codes.len() == local_cols * DSV41_ENGRAM_WKV_IN,
        "invalid {prefix} wkv weight slice"
    );
    let local_sn = local_cols / 32; // TP2: 400, TP4: 200
    let s_u8 = sf.read_row_slice(&format!("{prefix}.wkv.scale"), rank * local_sn, local_sn)?;
    anyhow::ensure!(
        s_u8.len() == local_sn * (DSV41_ENGRAM_WKV_IN / 32),
        "invalid {prefix} wkv scale slice"
    );
    let wkv_scales = s_u8
        .into_iter()
        .map(|b| engram_wkv_scale_f32(b, row_bias))
        .collect();
    Ok(EngramSmallHost {
        q_f32,
        k_f32,
        wkv_codes,
        wkv_scales,
        local_cols,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_engram_gpu_weights(
    sess: &Session,
    small_path: &Path,
    layer_id: usize,
    channel: usize,
    codec: EngramRowCodec,
    row_bias: i32,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
    stream: OnecatStream,
) -> Result<EngramGpuWeights> {
    let sf = SafetensorsSource::open(small_path)?;
    let h = read_engram_small_host(&sf, layer_id, row_bias, rank, tp_size, hidden_size)?;
    fn upload<T: Copy>(sess: &Session, data: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
        let buf = sess.alloc_buffer(std::mem::size_of_val(data))?;
        buf.copy_from_host_slice(data, stream)?;
        Ok(buf)
    }
    Ok(EngramGpuWeights {
        channel,
        codec,
        row_bias,
        q_weight_fp32: upload(sess, &h.q_f32, stream)?,
        k_weight_fp32: upload(sess, &h.k_f32, stream)?,
        wkv_codes_fp8: upload(sess, &h.wkv_codes, stream)?,
        wkv_scales_fp32: upload(sess, &h.wkv_scales, stream)?,
        local_cols: h.local_cols as i32,
        wkv_qpn8: false,
        peers: Vec::new(),
    })
}

/// QPN8 prepack of this rank's wkv codes in place (Volta TensorCore layout for `gemm_fp8`), as
/// `prepack_stage_weights` does at load. Needs `local_cols * 6144` bytes of `workspace`; returns
/// false (codes left in FP8_BLOCK32) when it does not fit or `local_cols` is not a multiple of 32.
pub(super) fn engram_prepack_wkv_qpn8(
    engram: &mut EngramGpuWeights,
    workspace: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<bool> {
    let nbytes = (engram.local_cols as usize) * DSV41_ENGRAM_WKV_IN;
    if (engram.local_cols % 32) != 0 || nbytes == 0 || nbytes > workspace.len() {
        return Ok(false);
    }
    ops_moe::moe_fp8_qpn8_prepack(
        DevicePtr::from_buf(&engram.wkv_codes_fp8),
        DeviceMutPtr::from_buf(workspace),
        1,
        engram.local_cols,
        DSV41_ENGRAM_WKV_IN as i32,
        stream,
    )?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_buf(&engram.wkv_codes_fp8),
        DevicePtr::from_buf(workspace),
        nbytes,
        stream,
    )?;
    engram.wkv_qpn8 = true;
    Ok(true)
}

/// `run_engram` step 1: `num_rows` raw table rows (`raw`, codec-sized) -> FP16 `[num_rows, 256]`.
pub(super) fn engram_decode_rows(
    engram: &EngramGpuWeights,
    raw: DevicePtr,
    emb: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    match engram.codec {
        EngramRowCodec::Fp8Rows264 => {
            ops_mhc::ngram_embed_decode_rows_fp16(raw, emb, num_rows, engram.row_bias, stream)
        }
        EngramRowCodec::Q5K176 => {
            ops_mhc::ngram_embed_decode_rows_q5k_fp16(raw, emb, num_rows, stream)
        }
    }
}

/// `run_engram` step 2: this rank's wkv slice, FP16 `emb [num_tokens, 6144]` -> FP16
/// `local [num_tokens, local_cols]` (FP8 weights, QPN8 or BLOCK32 layout).
pub(super) fn engram_wkv_gemm(
    sess: &Session,
    engram: &EngramGpuWeights,
    emb: DevicePtr,
    local: DeviceMutPtr,
    workspace: &DeviceBuffer,
    num_tokens: i32,
    stream: OnecatStream,
) -> Result<()> {
    let wkv_layout = if engram.wkv_qpn8 {
        OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8
    } else {
        OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
    };
    let wkv_desc = OnecatGemmFp8Desc {
        input: emb.as_ptr(),
        weight_codes: engram.wkv_codes_fp8.as_ptr(),
        weight_scales: engram.wkv_scales_fp32.as_ptr(),
        bias: ptr::null(),
        output: local.as_mut_ptr(),
        workspace: workspace.as_mut_ptr(),
        workspace_bytes: workspace.len(),
        m: num_tokens,
        n: engram.local_cols,
        k: DSV41_ENGRAM_WKV_IN as i32,
        block_n: 32,
        block_k: 32,
        layout: wkv_layout,
    };
    ops_linear::gemm_fp8(sess, &wkv_desc, stream)
}

/// `run_engram` step 3: gate + residual update of `rows` tokens. `gathered` is the all-gathered
/// key/value, `[tp_size][rows][local_cols]` FP16 (TP1: `[rows][5H]`); `hidden` is FP32
/// `[rows, 4, hidden_size]`, updated in place.
pub(super) fn engram_gate(
    engram: &EngramGpuWeights,
    gathered: DevicePtr,
    hidden: DeviceMutPtr,
    rows: i32,
    hidden_size: i32,
    tp_size: usize,
    stream: OnecatStream,
) -> Result<()> {
    ops_mhc::ngram_embed_gate_fp32(
        &OnecatNgramGateDesc {
            key: gathered.as_ptr(),
            q_weight_fp32: DevicePtr::from_buf(&engram.q_weight_fp32).as_typed_ptr::<f32>(),
            k_weight_fp32: DevicePtr::from_buf(&engram.k_weight_fp32).as_typed_ptr::<f32>(),
            hidden_inout_fp32: hidden.as_typed_mut_ptr::<f32>(),
            num_tokens: rows,
            hidden_size,
            tp_size: tp_size as i32,
            local_cols: engram.local_cols,
            eps: DSV41_RMS_EPS,
            ..Default::default()
        },
        stream,
    )
}

impl DeepseekV41Rank {
    pub(super) fn prepare_engram_rows(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.prepare_engram_rows_ordered(input, padded_tokens, async_bg, false, stream)
    }

    /// `in_order`: each channel's fetch starts when the one before it is done (`engram_host/order.rs`).
    pub(super) fn prepare_engram_rows_ordered(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        in_order: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        self.engram_late_check()?;
        let mut after = None;
        for channel in &self.engram_channels {
            // Reclaim finished pinned DMA buffers before acquiring the next step's pinned slot.
            channel.dma_ring.drain_ready()?;
            let (ticket, _) = channel.host.start_fetch(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                async_bg,
                false,
                after.as_ref(),
            )?;
            if in_order {
                after = Some(FetchAfter::new(&channel.host, EngramTicket::clone(&ticket)));
            }
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            if async_bg {
                *pending = Some(ticket);
            } else {
                wait_engram_ticket_and_upload(
                    &ticket,
                    &channel.raw,
                    &channel.dma_ring,
                    self.hostgap,
                    stream,
                )?;
                *pending = None;
            }
        }
        Ok(())
    }

    /// Completes any background Engram fetch queued by `prepare_*_async_engram` and enqueues
    /// the pinned H2D upload into `channel.raw` on `stream` (must run before `graph_cache.launch`).
    pub fn finish_engram_upload(&self, stream: OnecatStream) -> Result<()> {
        for channel in &self.engram_channels {
            let pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
                .take();
            if let Some(ticket) = pending {
                wait_engram_ticket_and_upload(
                    &ticket,
                    &channel.raw,
                    &channel.dma_ring,
                    self.hostgap,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    /// This rank's columns of the step's Engram keys and values -> `d_engram_local`.
    pub(super) fn engram_local_rows(
        &self,
        sess: &Session,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let channel = &self.engram_channels[engram.channel];
        let pending = channel
            .pending
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?
            .take();
        if let Some(ticket) = pending {
            wait_engram_ticket_and_upload(
                &ticket,
                &channel.raw,
                &channel.dma_ring,
                self.hostgap,
                stream,
            )?;
        }
        // ONECAT_DSV41_ENGRAM_LATE=1: graphs captured now wait for the step's late rows here.
        self.engram_late_wait(engram.channel, stream)?;
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        engram_decode_rows(
            engram,
            DevicePtr::from_buf(&channel.raw),
            DeviceMutPtr::from_buf(&self.d_engram_emb),
            num_rows,
            stream,
        )?;
        engram_wkv_gemm(
            sess,
            engram,
            DevicePtr::from_buf(&self.d_engram_emb),
            DeviceMutPtr::from_buf(&self.d_engram_local),
            &self.d_workspace,
            num_tokens,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_engram(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        layer_id: usize,
        num_tokens: i32,
        held: Option<RowSplit>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.engram_ahead_gate(comm, engram, num_tokens, stream)? {
            return Ok(()); // ONECAT_DSV41_ENGRAM_AHEAD=1
        }
        self.engram_local_rows(sess, engram, num_tokens, stream)?;
        let channel = &self.engram_channels[engram.channel];
        // ONECAT_DSV41_ENGRAM_FULL=1 (prefill-sized steps): compute the other ranks' slices here.
        let lc = engram.local_cols as usize;
        let full_on = engram_full_active(
            &engram.peers,
            &self.d_engram_full,
            self.tp_size,
            lc,
            num_tokens as usize,
        );
        if full_on {
            for (s, peer) in engram.peers.iter().enumerate() {
                if let Some(peer) = peer {
                    let out = engram_full_slot(&self.d_engram_full, s, self.tp_size, lc);
                    let emb = DevicePtr::from_buf(&self.d_engram_emb);
                    engram_wkv_gemm(sess, peer, emb, out, &self.d_workspace, num_tokens, stream)?;
                }
            }
        }
        if let Some(split) = held {
            return self.engram_gate_own_rows(comm, engram, full_on, split, stream);
        }
        // V9c-s in-situ dump (diagnostic): None unless ONECAT_DSV41_ENGRAM_DUMP_DIR is set; see engram_dump.rs.
        let dump = RefCell::new(engram_dump::try_arm(
            self.rank,
            self.tp_size,
            layer_id,
            num_tokens,
            self.step_image_runs.is_empty(),
        ));
        if let Some(d) = dump.borrow_mut().as_mut() {
            d.capture_pre(
                &channel.raw,
                engram.codec.row_bytes(),
                &self.d_engram_emb,
                &self.d_hidden_fp32,
                (self.hc_count as usize) * (self.hidden_size as usize),
                stream,
            )?;
        }

        let total = num_tokens as usize;
        let local_cols = engram.local_cols as usize;
        let hidden_stride_bytes = (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let gathered_bytes_per_row = self.tp_size * local_cols * 2;
        // Borrow `d_workspace` when prefilling, capped to a single 4 MiB/rank NVLink
        // push-write slot (16 MiB total for TP4 -> <= 320 rows) for 1-barrier AllGather!
        let max_ws_bytes = if self.tp_size > 1 {
            self.d_workspace.len().min(16 * 1024 * 1024)
        } else {
            self.d_workspace.len()
        };
        let (use_ws_gather, chunk) =
            if total > self.engram_gather_chunk_rows && max_ws_bytes >= gathered_bytes_per_row {
                let max_rows = (max_ws_bytes / gathered_bytes_per_row).max(1);
                let chunk_rows = if self.tp_size > 1 {
                    max_rows.min(320)
                } else {
                    max_rows
                };
                (true, chunk_rows)
            } else {
                (false, self.engram_gather_chunk_rows.max(1))
            };

        let run_gate_span = |range_start: usize, range_end: usize| -> Result<()> {
            let mut start = range_start;
            while start < range_end {
                let rows = (range_end - start).min(chunk);
                let local_ptr =
                    DevicePtr::from_buf_offset(&self.d_engram_local, start * local_cols * 2);
                let gathered_ptr = if self.tp_size > 1 {
                    let dst_buf = if use_ws_gather {
                        &self.d_workspace
                    } else {
                        &self.d_engram_gathered
                    };
                    if full_on {
                        let (own, full) = (&self.d_engram_local, &self.d_engram_full);
                        let (r, tp) = (self.rank, self.tp_size);
                        engram_full_assemble(
                            own, full, dst_buf, r, tp, local_cols, start, rows, stream,
                        )?;
                    } else {
                        ops_comm::all_gather(
                            require_comm(comm, "DeepSeek-V4.1 Engram all_gather")?,
                            local_ptr,
                            DeviceMutPtr::from_buf(dst_buf),
                            rows * local_cols,
                            OnecatDtype::ONECAT_DTYPE_FP16,
                            stream,
                        )?;
                    }
                    DevicePtr::from_buf(dst_buf)
                } else {
                    local_ptr
                };
                if start == 0
                    && let Some(d) = dump.borrow_mut().as_mut()
                {
                    let how = match (self.tp_size > 1, use_ws_gather, full_on) {
                        (false, _, _) => "local (TP1)",
                        (true, _, true) => "ENGRAM_FULL local GEMMs + device copies",
                        (true, true, false) => "all_gather into d_workspace",
                        (true, false, false) => "all_gather into d_engram_gathered",
                    };
                    d.capture_kv(gathered_ptr, rows, local_cols, how, stream)?;
                }

                let hidden_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_hidden_fp32, start * hidden_stride_bytes);
                engram_gate(
                    engram,
                    gathered_ptr,
                    hidden_ptr,
                    rows as i32,
                    self.hidden_size,
                    self.tp_size,
                    stream,
                )?;
                start += rows;
            }
            Ok(())
        };

        if self.step_image_runs.is_empty() {
            run_gate_span(0, total)?;
        } else {
            // DeepSeek-V4.1 vision contract: image token spans receive gate = 0 (skip gate completely).
            for &(run_start, run_len, is_img) in &self.step_image_runs {
                if is_img || run_len <= 0 || run_start >= num_tokens {
                    continue;
                }
                let rs = run_start as usize;
                let re = ((run_start + run_len).min(num_tokens)) as usize;
                run_gate_span(rs, re)?;
            }
        }
        if let Some(d) = dump.into_inner() {
            d.finish(
                &self.d_hidden_fp32,
                self.hc_count as usize,
                self.hidden_size as usize,
                local_cols,
                &format!("{:?}", engram.codec),
                stream,
            )?;
        }
        Ok(())
    }
}
