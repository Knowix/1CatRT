// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 MLA Compressor (C2 / INT8 Group-64) & Layer Attention Driver.

use std::ptr;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatC2PoolNormDesc, OnecatDtype, OnecatGemmFp16Desc,
    OnecatMlaRingCommitDesc, OnecatMlaRingPrepDesc, OnecatPagedLatentInt8WriteDesc,
    OnecatRmsNormDesc, OnecatRopeTailDesc, OnecatStream, Session,
};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::dense_gemv::GemvLane;
use super::kv_fp4_emul;
use super::types::{
    CompressorWeights, DSV41_RMS_EPS, DSV41_SLIDING_WINDOW, DSV41_WIN_RING_LEN, DeepseekV41Layer,
    linear_forward_fast,
};

impl DeepseekV41Rank {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_mla_compressor(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        comp: &CompressorWeights,
        num_seqs: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();

        if layer.ratio == 2 {
            let wkv_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: comp.wkv_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_c2_kv_fp32.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wkv_desc, stream)?;
            let wgate_w = comp
                .wgate_weight
                .ok_or_else(|| anyhow::anyhow!("ratio-2 compressor requires wgate"))?;
            let wgate_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: wgate_w.as_ptr(),
                bias: ptr::null(),
                c: self.d_c2_score_fp32.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: true,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wgate_desc, stream)?;
            let c2_slot = comp
                .c2_state_slot
                .ok_or_else(|| anyhow::anyhow!("ratio-2 compressor requires C2 state"))?;
            if self.verify_save_c2 {
                ops_mla::attn_c2_save_verify_fp32(
                    DevicePtr::from_buf(&self.d_c2_kv_fp32),
                    DevicePtr::from_buf(&self.d_c2_score_fp32),
                    DeviceMutPtr::from_buf(&self.c2_verify_hists[c2_slot]),
                    num_tokens,
                    stream,
                )?;
            }
            ops_mla::attn_c2_pool_norm_fp16(
                &OnecatC2PoolNormDesc {
                    kv_fp32: DevicePtr::from_buf(&self.d_c2_kv_fp32).as_typed_ptr::<f32>(),
                    score_fp32: DevicePtr::from_buf(&self.d_c2_score_fp32).as_typed_ptr::<f32>(),
                    norm_w_fp16: comp.norm_weight.as_ptr(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                        .as_typed_ptr::<i32>(),
                    query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                        .as_typed_ptr::<i32>(),
                    state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots)
                        .as_typed_ptr::<i32>(),
                    partial_state_fp32: DeviceMutPtr::from_buf(&self.c2_partial_states[c2_slot])
                        .as_typed_mut_ptr::<f32>(),
                    out_fp16: self.d_comp_latent.as_mut_ptr(),
                    num_seqs,
                    num_tokens,
                    eps: DSV41_RMS_EPS,
                },
                stream,
            )?;
        } else {
            let wkv_desc = OnecatGemmFp16Desc {
                a: self.d_block_in.as_ptr(),
                b: comp.wkv_weight.as_ptr(),
                bias: ptr::null(),
                c: self.d_comp_latent.as_mut_ptr(),
                m: num_tokens,
                n: 512,
                k: self.hidden_size,
                alpha: 1.0,
                beta: 0.0,
                out_fp32: false,
                accumulate_fp32: true,
            };
            ops_linear::gemm_fp16(sess, &wkv_desc, stream)?;
            ops_norm::rms_norm_fp16(
                &OnecatRmsNormDesc {
                    input: self.d_comp_latent.as_ptr(),
                    weight: comp.norm_weight.as_ptr(),
                    output: self.d_comp_latent.as_mut_ptr(),
                    num_tokens,
                    hidden_size: 512,
                    eps: DSV41_RMS_EPS,
                    gemma_style: false,
                    ..Default::default()
                },
                stream,
            )?;
        }

        // Indexer K projection uses unrotated `d_comp_latent` -> k_norm -> RoPE(pos - (ratio-1))
        // -> DCP-filtered per-64-group symmetric INT8 write.
        let pos_off = -(layer.ratio - 1);
        if let Some(idx) = &layer.indexer
            && let Some(wk) = &idx.wk
        {
            linear_forward_fast(
                wk,
                sess,
                DevicePtr::from_buf(&self.d_comp_latent),
                DeviceMutPtr::from_buf(&self.d_idx_k),
                num_tokens,
                ws_ptr,
                ws_bytes,
                stream,
            )?;
            if !idx.k_norm.is_null() {
                ops_norm::rms_norm_fp16(
                    &OnecatRmsNormDesc {
                        input: self.d_idx_k.as_ptr(),
                        weight: idx.k_norm.as_ptr(),
                        output: self.d_idx_k.as_mut_ptr(),
                        num_tokens,
                        hidden_size: self.idx_dim,
                        eps: DSV41_RMS_EPS,
                        gemma_style: false,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            ops_mla::rope_apply_tail64_fp16(
                &OnecatRopeTailDesc {
                    x_inout: self.d_idx_k.as_mut_ptr(),
                    cos_sin_cache: self.compressed_rope_cache.ptr().as_typed_ptr::<f32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    num_heads: 1,
                    head_dim: self.idx_dim,
                    max_position: self.max_rope_pos,
                    pos_offset: pos_off,
                    inverse: false,
                },
                stream,
            )?;
            if self.kv_emul.key {
                kv_fp4_emul::round_rows(
                    DeviceMutPtr::from_buf(&self.d_idx_k),
                    num_tokens,
                    self.idx_dim,
                    32,
                    kv_fp4_emul::KIND_FP4_E8M0,
                    stream,
                )?;
            }
            ops_mla::attn_paged_latent_write_int8(
                &OnecatPagedLatentInt8WriteDesc {
                    src_fp16: self.d_idx_k.as_ptr(),
                    kv_cache_i8: self.k_idx_i8[idx.idx_cache_slot].as_mut_ptr(),
                    kv_scales_fp32: DeviceMutPtr::from_buf(&self.k_idx_scales[idx.idx_cache_slot])
                        .as_typed_mut_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(&self.step_io.d_block_table)
                        .as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    ratio: layer.ratio,
                    dim: self.idx_dim,
                    dcp_size: self.dcp_size as i32,
                    dcp_rank: self.dcp_rank as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.phys_dummy_kv_block,
                    kv_format: self.kv_fmt.key_kernel_format(),
                },
                stream,
            )?;
            self.localidx_shadow_write(
                idx.idx_cache_slot,
                layer.ratio,
                num_tokens,
                max_blocks_per_seq,
                stream,
            )?;
        }

        // Rotate compressed latent at `pos - (ratio-1)` and write per-64-group INT8 into DCP cache.
        ops_mla::rope_apply_tail64_fp16(
            &OnecatRopeTailDesc {
                x_inout: self.d_comp_latent.as_mut_ptr(),
                cos_sin_cache: self.compressed_rope_cache.ptr().as_typed_ptr::<f32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_heads: 1,
                head_dim: 512,
                max_position: self.max_rope_pos,
                pos_offset: pos_off,
                inverse: false,
            },
            stream,
        )?;
        if self.kv_emul.latent {
            kv_fp4_emul::round_rows(
                DeviceMutPtr::from_buf(&self.d_comp_latent),
                num_tokens,
                512,
                16,
                kv_fp4_emul::KIND_FP4_E4M3,
                stream,
            )?;
        }
        ops_mla::attn_paged_latent_write_int8(
            &OnecatPagedLatentInt8WriteDesc {
                src_fp16: self.d_comp_latent.as_ptr(),
                kv_cache_i8: self.comp_kv_i8[comp.comp_cache_slot].as_mut_ptr(),
                kv_scales_fp32: DeviceMutPtr::from_buf(&self.comp_kv_scales[comp.comp_cache_slot])
                    .as_typed_mut_ptr::<f32>(),
                block_table: DevicePtr::from_buf(&self.step_io.d_block_table).as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                max_blocks_per_seq,
                block_size: self.block_size,
                ratio: layer.ratio,
                dim: 512,
                dcp_size: self.dcp_size as i32,
                dcp_rank: self.dcp_rank as i32,
                virtual_dummy_block: self.dummy_kv_block,
                phys_dummy_block: self.phys_dummy_kv_block,
                kv_format: self.kv_fmt.latent_kernel_format(),
            },
            stream,
        )?;
        self.localkv_shadow_write(
            layer.global_id,
            comp.comp_cache_slot,
            layer.ratio,
            num_tokens,
            max_blocks_per_seq,
            stream,
        )?;
        self.localcopy_write(
            comp.comp_cache_slot,
            layer.ratio,
            num_tokens,
            max_blocks_per_seq,
            stream,
        )?;

        // Save exported KV/index rows if the next PP stage mirrors this source.
        if let Some((exp_layer, _)) = self.export_kv_source
            && exp_layer == layer.global_id
        {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_export_kv),
                DevicePtr::from_buf(&self.d_comp_latent),
                (num_tokens as usize) * 512 * 2,
                stream,
            )?;
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_export_idx_k),
                DevicePtr::from_buf(&self.d_idx_k),
                (num_tokens as usize) * 128 * 2,
                stream,
            )?;
        }
        Ok(())
    }

    /// MLA Q / window-KV projections and ring prep. `Ok(true)`: the indexer's Q was projected in the same launch.
    pub(super) fn run_mla_qkv_ring_prep(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        direct_ring_write: bool,
        stream: OnecatStream,
    ) -> Result<bool> {
        let rope_cache_ptr = self.layer_rope_cache(layer);
        // ---- MLA Q & Window KV Projections (fused wq_a+wkv & wq_b+idx.wq_b on QPN8) ----
        let idx_q_precomputed = self.run_mla_qkv_proj(
            sess,
            &layer.wq_a,
            layer.q_norm,
            &layer.wq_b,
            layer.indexer.as_ref().map(|idx| &idx.wq_b),
            &layer.wkv,
            num_tokens,
            stream,
        )?;

        // Fused 1-launch Window Ring Prep: Q RoPE + KV RMSNorm(512) + KV RoPE +
        // direct win_ring[slot, pos % 144] write on decode/verify (or in-place d_kv_latent on prefill).
        ops_mla::attn_mla_ring_prep_fp16(
            &OnecatMlaRingPrepDesc {
                q_inout: self.d_q_full.as_mut_ptr(),
                kv_raw_fp16: self.d_kv_latent.as_ptr(),
                kv_norm_w_fp16: layer.kv_norm.as_ptr(),
                kv_normed_out_fp16: if direct_ring_write {
                    ptr::null_mut()
                } else {
                    self.d_kv_latent.as_mut_ptr()
                },
                win_ring_fp16: if direct_ring_write {
                    self.win_ring_caches.mut_ptr(layer.win_cache_slot)
                } else {
                    ptr::null_mut()
                },
                cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                num_q_heads: self.local_q_heads,
                head_dim: self.head_dim,
                win_ring_len: DSV41_WIN_RING_LEN,
                max_position: self.max_rope_pos,
                norm_eps: DSV41_RMS_EPS,
                direct_ring_write: i32::from(direct_ring_write),
            },
            stream,
        )?;
        if self.kv_emul.ring {
            // The official window KV is FP8 (model.py `_window_kv`): round the rows the attention reads.
            if direct_ring_write {
                kv_fp4_emul::round_ring_rows(
                    DeviceMutPtr::from_raw(self.win_ring_caches.mut_ptr(layer.win_cache_slot)),
                    DevicePtr::from_buf(&self.step_io.d_token_to_seq),
                    DevicePtr::from_buf(&self.step_io.d_state_slots),
                    DevicePtr::from_buf(&self.step_io.d_positions),
                    num_tokens,
                    DSV41_WIN_RING_LEN,
                    stream,
                )?;
            } else {
                kv_fp4_emul::round_rows(
                    DeviceMutPtr::from_buf(&self.d_kv_latent),
                    num_tokens,
                    512,
                    32,
                    kv_fp4_emul::KIND_FP8_E8M0,
                    stream,
                )?;
            }
        }
        Ok(idx_q_precomputed)
    }

    fn layer_rope_cache(&self, layer: &DeepseekV41Layer) -> DevicePtr {
        if layer.ratio > 0 {
            self.compressed_rope_cache.ptr()
        } else {
            self.window_rope_cache.ptr()
        }
    }

    /// Commits the last min(q_len, 128) prefill rows of `d_kv_latent` into the 144-entry FP16 window ring.
    pub(super) fn commit_prefill_ring(
        &self,
        layer: &DeepseekV41Layer,
        num_seqs: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mla::attn_mla_ring_commit_fp16(
            &OnecatMlaRingCommitDesc {
                kv_normed_fp16: self.d_kv_latent.as_ptr(),
                win_ring_fp16: self.win_ring_caches.mut_ptr(layer.win_cache_slot),
                query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                    .as_typed_ptr::<i32>(),
                state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_seqs,
                window_size: DSV41_SLIDING_WINDOW,
                win_ring_len: DSV41_WIN_RING_LEN,
            },
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        num_seqs: i32,
        num_tokens: i32,
        max_q_len: i32,
        max_kv_len: i32,
        max_blocks_per_seq: i32,
        softmax_scale: f32,
        hidden_elems: usize,
        skip_output_ar: bool,
        mode_a_compacted: &mut bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let ws_bytes = self.d_workspace.len();
        let rope_cache_ptr = self.layer_rope_cache(layer);
        let direct_ring_write = max_q_len <= 16;

        let idx_q_precomputed =
            self.run_mla_qkv_ring_prep(sess, layer, num_tokens, direct_ring_write, stream)?;

        if let Some(comp) = &layer.compressor {
            self.run_mla_compressor(
                sess,
                layer,
                comp,
                num_seqs,
                num_tokens,
                max_blocks_per_seq,
                stream,
            )?;
        }
        if let Some(idx) = &layer.indexer {
            self.run_mla_indexer_dcp(
                sess,
                comm,
                layer,
                idx,
                num_seqs,
                num_tokens,
                max_kv_len,
                max_blocks_per_seq,
                idx_q_precomputed,
                mode_a_compacted,
                stream,
            )?;
        }

        // ---- DCP-Sharded FP16 Window Ring + INT8 Group-64 Compressed Top-512 Attention ----
        if self.localkv_attn_on(comm, layer, direct_ring_write) {
            self.run_localkv_dcp_attention(
                sess,
                comm,
                layer,
                num_tokens,
                max_blocks_per_seq,
                rope_cache_ptr,
                softmax_scale,
                stream,
            )?;
        } else {
            self.run_mla_dcp_attention(
                sess,
                comm,
                layer,
                num_tokens,
                max_blocks_per_seq,
                direct_ring_write,
                rope_cache_ptr,
                softmax_scale,
                stream,
            )?;
        }

        if !direct_ring_write {
            self.commit_prefill_ring(layer, num_seqs, stream)?;
        }

        // Grouped low-rank output projection: wo_a -> wo_b + TP4 FP16 AllReduce.
        self.run_grouped_wo_a(sess, &layer.wo_a, num_tokens, stream)?;
        self.dense_fwd(
            &layer.wo_b,
            sess,
            DevicePtr::from_buf(&self.d_o_mid),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            num_tokens,
            ws_ptr,
            ws_bytes,
            GemvLane::Main,
            stream,
        )?;
        if self.tp_size > 1 && !skip_output_ar {
            ops_comm::all_reduce(
                require_comm(comm, "MLA output all_reduce")?,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                DeviceMutPtr::from_buf(&self.d_block_out_fp16),
                hidden_elems,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(())
    }
}
