// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 GPU Engram weights loader, decode, FP8 wkv, TP4 AllGather, & FP32 gate.

use std::path::Path;
use std::ptr;

use anyhow::{Context, Result};
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatGemmFp8Desc,
    OnecatNgramGateDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::engram_host::wait_engram_ticket_and_upload;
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
    })
}

impl DeepseekV41Rank {
    pub(super) fn prepare_engram_rows(
        &self,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        for channel in &self.engram_channels {
            // Reclaim finished pinned DMA buffers before acquiring the next step's pinned slot.
            channel.dma_ring.drain_ready()?;
            let ticket = channel.host.start_fetch_for_step(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                async_bg,
            )?;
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

    pub(super) fn run_engram(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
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
        let num_rows = num_tokens * (DSV41_ENGRAM_HEADS as i32);
        match engram.codec {
            EngramRowCodec::Fp8Rows264 => ops_mhc::ngram_embed_decode_rows_fp16(
                DevicePtr::from_buf(&channel.raw),
                DeviceMutPtr::from_buf(&self.d_engram_emb),
                num_rows,
                engram.row_bias,
                stream,
            )?,
            EngramRowCodec::Q5K176 => ops_mhc::ngram_embed_decode_rows_q5k_fp16(
                DevicePtr::from_buf(&channel.raw),
                DeviceMutPtr::from_buf(&self.d_engram_emb),
                num_rows,
                stream,
            )?,
        }

        let wkv_layout = if engram.wkv_qpn8 {
            OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8
        } else {
            OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
        };
        let wkv_desc = OnecatGemmFp8Desc {
            input: self.d_engram_emb.as_ptr(),
            weight_codes: engram.wkv_codes_fp8.as_ptr(),
            weight_scales: engram.wkv_scales_fp32.as_ptr(),
            bias: ptr::null(),
            output: self.d_engram_local.as_mut_ptr(),
            workspace: self.d_workspace.as_mut_ptr(),
            workspace_bytes: self.d_workspace.len(),
            m: num_tokens,
            n: engram.local_cols,
            k: 6144,
            block_n: 32,
            block_k: 32,
            layout: wkv_layout,
        };
        ops_linear::gemm_fp8(sess, &wkv_desc, stream)?;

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
                    ops_comm::all_gather(
                        require_comm(comm, "DeepSeek-V4.1 Engram all_gather")?,
                        local_ptr,
                        DeviceMutPtr::from_buf(dst_buf),
                        rows * local_cols,
                        OnecatDtype::ONECAT_DTYPE_FP16,
                        stream,
                    )?;
                    DevicePtr::from_buf(dst_buf)
                } else {
                    local_ptr
                };

                let hidden_ptr =
                    DeviceMutPtr::from_buf_offset(&self.d_hidden_fp32, start * hidden_stride_bytes);
                ops_mhc::ngram_embed_gate_fp32(
                    &OnecatNgramGateDesc {
                        key: gathered_ptr.as_ptr(),
                        q_weight_fp32: DevicePtr::from_buf(&engram.q_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        k_weight_fp32: DevicePtr::from_buf(&engram.k_weight_fp32)
                            .as_typed_ptr::<f32>(),
                        hidden_inout_fp32: hidden_ptr.as_typed_mut_ptr::<f32>(),
                        num_tokens: rows as i32,
                        hidden_size: self.hidden_size,
                        tp_size: self.tp_size as i32,
                        local_cols: engram.local_cols,
                        eps: DSV41_RMS_EPS,
                        ..Default::default()
                    },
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
        Ok(())
    }
}
