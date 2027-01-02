// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — ModelRunner implementation for DeepseekV41Rank (prepare, graph capture/replay, forward).
// onecat-loc-exempt: one trait impl; the host-tier methods only forward to host_park.rs

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::mla as ops_mla;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, Event, GraphCache, HostMutPtr, HostPtr,
    OnecatHcCollapseExpandDesc, OnecatMlaDcpInt8AttnDesc, OnecatStream, Session,
};
use onecat_plan::AccelerationProfile;

use crate::{
    ForwardOutcome, GraphCaptureDims, LayerCancelPacer, ModelRunner, MtpRoundInput, MtpSyncInput,
    StepCancelContext, StepInput,
};

use super::DeepseekV41Rank;
use super::engram_host::order::l1_first;
use super::row_owned::RowSplit;
use super::types::DSV41_IMAGE_TOKEN_ID;

impl DeepseekV41Rank {
    /// Executes a contiguous local layer slice `[start_li..end_li)` with optional stage ingress
    /// and egress, enabling split CUDA Graph capture around Layer-1 Engram without duplicating
    /// forward logic.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prepared_layer_range(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        start_li: usize,
        end_li: usize,
        run_ingress: bool,
        run_egress: bool,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let GraphCaptureDims {
            num_seqs,
            num_tokens,
            max_q_len,
            max_kv_len,
            max_blocks_per_seq,
        } = dims;
        self.localkv.begin_forward(num_seqs, num_tokens, max_q_len);
        // Cooperative abort is enabled ONLY for single-stage runs (never breaks PP stage lockstep).
        let single_stage = self.is_first_stage() && self.is_last_stage();
        let mut pacer = LayerCancelPacer::new(single_stage.then_some(cancel).flatten(), num_tokens);
        let softmax_scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let hidden_elems = (num_tokens as usize) * (self.hidden_size as usize);
        let hidden_fp32_bytes =
            (num_tokens as usize) * (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        let pre_bytes = (num_tokens as usize) * 4 * 4;

        // 1. Stage ingress: Stage 0 embeds into FP32 4-stream mHC + pre=[1,0,0,0];
        //    Stages > 0 unpack upstream PP transfer + ingest mirrored KV/index rows.
        if run_ingress {
            self.stage_rope_rows(num_tokens, stream)?;
            if self.is_first_stage() {
                if let Some(vp) = &self.embed_vp {
                    vp.lookup(
                        comm,
                        DevicePtr::from_buf(&self.step_io.d_token_ids),
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        self.hidden_size,
                        stream,
                    )?;
                } else {
                    ops_tensor::embedding_lookup_fp16(
                        DevicePtr::from_buf(&self.step_io.d_token_ids),
                        self.embed_tokens,
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        self.hidden_size,
                        self.vocab_size,
                        stream,
                    )?;
                }
                if let Some(dv) = self.dsv41_vision.as_mut() {
                    let staged = self.step_io.take_staged_vision_inputs();
                    if !staged.is_empty() {
                        let work: Vec<onecat_vision::deepseek_vit::DeepseekV41VisionWork<'_>> =
                            staged
                                .iter()
                                .map(|vi| onecat_vision::deepseek_vit::DeepseekV41VisionWork {
                                    image: &vi.image,
                                    content_hash: vi.content_hash,
                                    step_token_positions: &vi.step_token_positions,
                                })
                                .collect();
                        dv.encode_and_scatter(
                            sess,
                            &work,
                            DeviceMutPtr::from_buf(&self.d_block_in),
                            num_tokens,
                            stream,
                        )?;
                    }
                } else {
                    self.step_io.encode_and_scatter_vision(
                        sess,
                        DeviceMutPtr::from_buf(&self.d_block_in),
                        num_tokens,
                        stream,
                    )?;
                }
                ops_mhc::hc_init_fp32(
                    DevicePtr::from_buf(&self.d_block_in),
                    DeviceMutPtr::from_buf(&self.d_hidden_fp32),
                    DeviceMutPtr::from_buf(&self.d_pre_a),
                    num_tokens,
                    self.hidden_size,
                    stream,
                )?;
            } else {
                self.unpack_pp_ingress(
                    comm,
                    num_tokens,
                    max_blocks_per_seq,
                    hidden_fp32_bytes,
                    pre_bytes,
                    stream,
                )?;
            }
        }

        // `d_pre_a` holds the delayed pre-mix entering each layer (initially [1,0,0,0] or received).
        let mut attn_mhc_precomputed = false;
        // ONECAT_DSV41_ROW_OWNED: `split` = this step splits the residual update, `held` = the residual state is already
        // packed to this rank's rows (None = all rows, as in every other step). See row_owned.rs.
        let full_range =
            run_ingress && single_stage && start_li == 0 && end_li >= self.layers.len();
        let split = self.row_owned_step(comm, &dims, full_range, logit_token_indices)?;
        let mut held: Option<RowSplit> = None;
        let mut mode_a_compacted = false;
        let num_layers = self.layers.len();
        let slice_end = end_li.min(num_layers);
        let mut slice_start = start_li.min(slice_end);
        if split.is_none() && self.microbatch_step(&dims, full_range) {
            let scale = softmax_scale;
            if self.run_layers_in_halves(sess, comm, dims, scale, &mut pacer, stream)? {
                self.drop_engram_tickets();
                self.localkv.finish(false);
                return Ok(ForwardOutcome::Aborted);
            }
            slice_start = slice_end; // every layer is done
        }
        for li in slice_start..slice_end {
            let layer = &self.layers[li];
            if pacer.before_layer(li)? {
                self.drop_engram_tickets();
                self.localkv.finish(false);
                return Ok(ForwardOutcome::Aborted);
            }
            if full_range {
                self.engram_ahead_start(sess, comm, li, num_tokens, stream)?;
            }
            // ---- Optional Engram Residual Gate (layers 1 & 14, BEFORE mHC) ----
            if let Some(engram) = &layer.engram {
                debug_assert!(!attn_mhc_precomputed);
                self.run_engram(
                    sess,
                    comm,
                    engram,
                    layer.global_id,
                    num_tokens,
                    held,
                    stream,
                )?;
            }

            // ---- Optional DSpark5 Target Aux Feature Capture (BEFORE layers 37, 38, 39) ----
            if (37..=39).contains(&layer.global_id) {
                self.capture_dspark_aux(comm, layer.global_id, held, stream)?;
            }

            // ---- Pre-Attention Delayed mHC: mixes -> (d_pre_b, d_post, d_comb), collapse(d_pre_a) ----
            if !attn_mhc_precomputed {
                self.run_mhc_mixes(
                    &layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    Self::update_rows(held, num_tokens),
                    stream,
                )?;
                let out = &self.d_block_in;
                let below = li.saturating_sub(1);
                self.collapse_into(comm, held, below, layer.attn_norm, out, num_tokens, stream)?;
            }
            if self.prompt_skip_kv_only(sess, layer, dims, stream)? {
                break; // W16 skip step: the cut layer wrote its KV, the layers above are not needed
            }

            // ---- MLA Attention (Q/KV + Compressor + Indexer + Window Ring/DCP INT8 Attn + wo_a/wo_b) ----
            let fuse_ll_ar_mhc = self.can_fuse_ll_ar_mhc(comm, num_tokens);
            let fused_ar_comm = fuse_ll_ar_mhc.then_some(comm).flatten();
            self.probe_attn_in(layer, stream)?; // W18 probe, off unless ONECAT_DSV41_PROBE_DIR
            self.run_layer_attention(
                sess,
                comm,
                layer,
                num_seqs,
                num_tokens,
                max_q_len,
                max_kv_len,
                max_blocks_per_seq,
                softmax_scale,
                hidden_elems,
                fuse_ll_ar_mhc || split.is_some(),
                &mut mode_a_compacted,
                stream,
            )?;
            self.probe_attn_out(layer, fuse_ll_ar_mhc, stream)?; // W18 probe (layer_probe.rs)
            self.topk_dump_layer(sess, layer, stream)?; // W24 dump (topk_dump.rs), reads only

            if let Some(split) = split {
                self.sum_owned_rows(comm, split, li, false, stream)?;
                if held.is_none() {
                    self.pack_residual(split, stream)?;
                    held = Some(split);
                }
            }
            let update_rows = Self::update_rows(held, num_tokens);

            // ---- Fused Post-Attention 1-RTT LL AR + FP32 mHC Transition ----
            let (block_out, block_in) = self.residual_buffers(held, false);
            self.run_mhc_transition(
                fused_ar_comm,
                DevicePtr::from_buf(block_out),
                DevicePtr::from_buf(&self.d_pre_b),
                layer.ffn_norm,
                &layer.hc_ffn,
                DeviceMutPtr::from_buf(&self.d_pre_a),
                DeviceMutPtr::from_buf(block_in),
                update_rows,
                false,
                stream,
            )?;
            if let Some(split) = held {
                self.exchange_rows(comm, split, li, block_in, &self.d_block_in, stream)?;
            }

            // ---- 384-choose-6 Volta QPN MXFP4 MoE + Async-Overlapped FP8 Shared Expert ----
            let can_fuse_next_attn = li + 1 < slice_end && self.layers[li + 1].engram.is_none();
            let fuse_moe_ar = can_fuse_next_attn && fuse_ll_ar_mhc;
            self.run_moe_block(
                sess,
                comm,
                &layer.moe,
                self.num_experts,
                self.top_k,
                num_tokens,
                hidden_elems,
                fuse_moe_ar || split.is_some(),
                self.moe_ar16.on_for_step(max_q_len),
                stream,
            )?;
            if let Some(split) = split {
                self.sum_owned_rows(comm, split, li, true, stream)?;
            }
            // V9b capture (diagnostic, off unless ONECAT_DSV41_MOE_DUMP_DIR is set; see moe_dump.rs).
            self.maybe_dump_moe(layer, num_tokens, stream)?;
            self.probe_moe(layer, fuse_moe_ar, stream)?; // W18 probe (layer_probe.rs)

            // W9 router-id log (diagnostic, off unless ONECAT_DSV41_ROUTE_LOG_DIR; route_log.rs).
            self.maybe_log_routes(layer.global_id, num_tokens, stream)?;
            // ---- Post-FFN 1-RTT LL AR + FP32 mHC Transition (fused with next layer's Attn mHC + collapse!) ----
            let (block_out, block_in) = self.residual_buffers(held, true);
            if can_fuse_next_attn {
                let next_layer = &self.layers[li + 1];
                self.run_mhc_transition(
                    fuse_moe_ar.then_some(comm).flatten(),
                    DevicePtr::from_buf(block_out),
                    DevicePtr::from_buf(&self.d_pre_a),
                    next_layer.attn_norm,
                    &next_layer.hc_attn,
                    DeviceMutPtr::from_buf(&self.d_pre_b),
                    DeviceMutPtr::from_buf(block_in),
                    update_rows,
                    true,
                    stream,
                )?;
                if let Some(split) = held {
                    self.exchange_rows(comm, split, li, block_in, &self.d_block_in, stream)?;
                }
                attn_mhc_precomputed = true;
            } else {
                ops_mhc::hc_expand_fp32(
                    &OnecatHcCollapseExpandDesc {
                        block_out: block_out.as_ptr(),
                        hidden_inout_fp32: DeviceMutPtr::from_buf(&self.d_hidden_fp32)
                            .as_typed_mut_ptr::<f32>(),
                        post_fp32: DevicePtr::from_buf(&self.d_post_fp32).as_typed_ptr::<f32>(),
                        comb_fp32: DevicePtr::from_buf(&self.d_comb_fp32).as_typed_ptr::<f32>(),
                        num_tokens: update_rows,
                        hidden_size: self.hidden_size,
                        block_out_fp32: true,
                        ..Default::default()
                    },
                    stream,
                )?;
                attn_mhc_precomputed = false;
            }
            pacer.after_layer(li, stream)?;
        }
        if !run_egress {
            self.localkv.finish(true);
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }
        if pacer.check_before_head(num_layers) {
            self.drop_engram_tickets();
            self.localkv.finish(false);
            return Ok(ForwardOutcome::Aborted);
        }

        // 2. Stage egress: non-last PP stage packs boundary payload into `d_pp_send` (rank 0 sends).
        if !self.is_last_stage() {
            self.pack_pp_egress(num_tokens, hidden_fp32_bytes, pre_bytes, stream)?;
            self.localkv.finish(true);
            return Ok(ForwardOutcome::Completed(ptr::null()));
        }

        self.localkv.finish(true);
        // 3. Last PP stage: exact delayed collapse_hc(hidden, pre, norm.weight) -> lm_head.
        Ok(ForwardOutcome::Completed(self.run_final_stage_lm_head(
            sess,
            comm,
            num_tokens,
            held,
            logit_token_indices,
            stream,
        )?))
    }
}

impl DeepseekV41Rank {
    /// A cancelled step does not read the Engram rows it ordered.
    pub(super) fn drop_engram_tickets(&self) {
        for ch in &self.engram_channels {
            if let Ok(mut guard) = ch.pending.lock() {
                let _ = guard.take();
            }
        }
    }

    /// `prepare_step` on physical state slots (spec mode maps the scheduler's slots first).
    pub(super) fn prepare_step_phys(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.vram_rt.before_step(input.num_tokens);
        // Diagnostic captures record the step's first token ids / positions (no-op unless armed).
        super::diag_capture::note_step(self.rank, &input.token_ids, &input.positions);
        self.step_io.validate_step(input)?;
        // V9c-s dump (diagnostic): no-op unless ONECAT_DSV41_ENGRAM_DUMP_DIR is set.
        super::engram_dump::note_step(self.rank, input);
        self.step_image_runs.clear();
        super::route_log::note_step(self.rank, &input.token_ids, &input.positions)?;
        super::topk_dump::note_step(self.rank, input)?; // W24 dump, off unless armed
        if !input.is_pure_decode && input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID) {
            let mut run_start = 0i32;
            let mut run_img = input.token_ids[0] == DSV41_IMAGE_TOKEN_ID;
            for (i, &tid) in input.token_ids.iter().enumerate().skip(1) {
                let is_img = tid == DSV41_IMAGE_TOKEN_ID;
                if is_img != run_img {
                    self.step_image_runs
                        .push((run_start, (i as i32) - run_start, run_img));
                    run_start = i as i32;
                    run_img = is_img;
                }
            }
            self.step_image_runs.push((
                run_start,
                (input.token_ids.len() as i32) - run_start,
                run_img,
            ));
        }
        if self.is_first_stage() {
            self.step_io
                .stage_vision_inputs(input.is_pure_decode, &input.vision_inputs);
        }
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        // Overlap CPU Engram pread with Layer 0 GPU compute during eager prefill (M > 32)!
        // ONECAT_DSV41_HOSTGAP=1: every step (decode too) waits for its rows at the Engram layer instead.
        let async_engram = input.num_tokens > 32 || self.hostgap;
        let (rows, in_order) = (input.num_tokens as usize, l1_first(input));
        self.prepare_engram_rows_ordered(input, rows, async_engram, in_order, stream)?;
        self.localkv_prepare(input, stream)?;
        self.localcopy.note_step(input);
        self.upload_step_noting_skip(input, stream)
    }
}

impl ModelRunner for DeepseekV41Rank {
    fn prepare_step(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.park_note_refilled();
        self.spec_phase_no_gap();
        let mapped = self.spec_map_step(input)?;
        if input.prompt_skip.lead.is_some() {
            return self.chunk_pair_prepare(mapped.as_ref().unwrap_or(input), stream);
        }
        match mapped {
            Some(mapped) => self.spec_prepare_step(&mapped, stream),
            None => self.prepare_step_phys(input, stream),
        }
    }

    fn prepare_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.prepare_decode_capture(bucket_size, self.graph_max_kv_len, stream)
    }

    fn prepare_long_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        self.prepare_decode_capture(bucket_size, self.long_graph_max_kv_len, stream)
    }

    fn prepare_mid_graph_capture(
        &mut self,
        _sess: &Session,
        bucket_size: usize,
        kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        if kv_len <= self.graph_max_kv_len || !self.mid_graph_kv_lens.contains(&kv_len) {
            anyhow::bail!("mid long graph capture at kv_len {kv_len}: not a length of this load");
        }
        self.prepare_decode_capture(bucket_size, kv_len, stream)
    }

    fn prepare_graph_replay(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.park_note_refilled();
        self.spec_phase_no_gap();
        let mapped = self.spec_map_step(input)?;
        let input = mapped.as_ref().unwrap_or(input);
        self.spec_graph_decode_replay(input, bucket_size, stream)?;
        self.localcopy.plan_step(input, self.block_size);
        self.vram_rt.before_step(input.num_tokens);
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        if self.hostgap {
            // Both channels fetch in parallel behind the step_io uploads; both uploads are still enqueued on
            // `stream` before the caller's graph launch.
            self.engram_rows_start(input, bucket_size, stream)?;
            self.localkv_prepare(input, stream)?;
            self.step_io.prepare_decode_graph_replay(
                input,
                bucket_size,
                self.dummy_kv_block,
                self.block_size,
                self.dummy_state_slot,
                |s| s,
                stream,
            )?;
            return self.finish_engram_upload(stream);
        }
        self.prepare_engram_rows(input, bucket_size, false, stream)?;
        self.localkv_prepare(input, stream)?;
        self.step_io.prepare_decode_graph_replay(
            input,
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            |s| s,
            stream,
        )
    }

    fn forward_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        match self.forward_prepared_cancelable(
            sess,
            comm,
            dims,
            logit_token_indices,
            None,
            stream,
        )? {
            ForwardOutcome::Completed(ptr) => Ok(ptr),
            ForwardOutcome::Aborted => Ok(ptr::null()),
        }
    }

    fn forward_prepared_cancelable(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        if let Some(parts) = self.take_chunk_pair(&dims) {
            let at = logit_token_indices;
            let out = self.forward_chunk_pair(sess, comm, parts, at, cancel, stream)?;
            self.spec_after_forward(sess, comm, &out, stream)?;
            return Ok(out);
        }
        let num_layers = self.layers.len();
        let out = self.forward_prepared_layer_range(
            sess,
            comm,
            dims,
            logit_token_indices,
            0,
            num_layers,
            true,
            !self.prompt_skip_active(&dims), // W16: a skip step has no egress (no logits rows)
            cancel,
            stream,
        )?;
        self.spec_after_forward(sess, comm, &out, stream)?;
        Ok(out)
    }

    fn logits_ptr(&self) -> *const c_void {
        self.lm_head.logits_ptr()
    }

    fn local_copy(&mut self) -> Option<&mut dyn crate::LocalCopyGraphs> {
        self.localcopy.is_on().then_some(self as _)
    }

    fn lm_head_is_sharded(&self) -> bool {
        self.lm_head.is_sharded()
    }

    fn greedy_argmax_prepared(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        out_token_ids: *mut i32,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lm_head.finish_greedy_argmax(
            comm,
            num_rows,
            DeviceMutPtr::from_typed(out_token_ids),
            false,
            true,
            false,
            stream,
        )
    }

    fn gather_full_logits(
        &mut self,
        comm: Option<&Comm>,
        num_rows: i32,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        self.lm_head.gather_full_logits(comm, num_rows, stream)
    }

    fn graph_max_kv_len(&self) -> i32 {
        self.graph_max_kv_len
    }

    fn long_graph_max_kv_len(&self) -> i32 {
        self.long_graph_max_kv_len
    }

    fn mid_graph_kv_lens(&self) -> [i32; crate::MAX_MID_TIERS] {
        self.mid_graph_kv_lens
    }

    fn usable_kv_blocks(&self) -> usize {
        self.usable_kv_blocks
    }

    fn usable_gdn_slots(&self) -> usize {
        self.spec
            .as_ref()
            .map_or(self.step_io.max_batch, |s| s.slots.logical_usable())
    }

    fn num_gdn_prefix_slots(&self) -> usize {
        self.num_prefix_slots
    }

    fn gdn_prefix_slot_start(&self) -> i32 {
        self.spec
            .as_ref()
            .map_or(self.prefix_slot_start, |s| s.slots.logical_prefix_start())
    }

    fn restore_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        self.park_note_refilled();
        let copies = self.spec_map_copies(copies, true)?;
        self.copy_prefix_state_slots(&copies, stream)
    }

    fn save_gdn_states(&mut self, copies: &[(i32, i32)], stream: OnecatStream) -> Result<()> {
        let copies = self.spec_map_copies(copies, false)?;
        self.copy_prefix_state_slots(&copies, stream)
    }

    fn release_gdn_slots(&mut self, slots: &[i32]) {
        self.spec_release(slots);
        self.localcopy.release(slots);
    }

    fn prompt_pair(&self) -> Option<crate::PromptPairCaps> {
        self.chunk_pair_caps()
    }

    fn prompt_lookahead(&self, next: &[super::PromptLookahead]) {
        self.engram_read_ahead(next);
    }

    fn has_mtp(&self) -> bool {
        self.own_drafter().is_some()
    }

    fn mtp_steps(&self) -> usize {
        self.own_drafter().map_or(0, |s| s.cfg.k)
    }

    fn mtp_max_batch(&self) -> usize {
        self.own_drafter().map_or(0, |s| s.max_batch)
    }

    fn prompt_lookup(&self) -> Option<crate::LookupCaps> {
        self.host_lookup_caps()
    }

    fn spec_solo(&self) -> Option<crate::SpecSolo> {
        super::spec_solo::runner_spec_solo(self.spec.as_ref(), self.graph_max_kv_len)
    }

    fn drafter_loan(&self) -> Option<crate::DrafterLoan> {
        self.lend
            .as_ref()
            .map(super::spec_lend_vmm::LendState::loan)
    }

    fn set_drafter_loan(
        &mut self,
        s: &Session,
        e: u64,
        to: crate::LoanTo,
    ) -> Result<crate::DrafterLoan> {
        let Some(lend) = self.lend.as_mut() else {
            anyhow::bail!("drafter loan: ONECAT_DSV41_SPEC_LEND is off");
        };
        lend.set(s, e, to)
    }

    fn spec_capture_widths(&self) -> Vec<usize> {
        self.spec_graph_widths()
    }

    fn set_mtp_capture_width(&mut self, k: usize) {
        self.spec_graph_set_width(k);
    }

    fn spec_long_verify_kv_lens(&self) -> Vec<i32> {
        self.spec_long_lens()
    }

    fn set_spec_verify_capture_kv(&mut self, kv: Option<i32>) {
        self.spec_long_set_capture_kv(kv);
    }

    fn prepare_mtp_draft_capture(&mut self, _: &Session, b: usize, st: OnecatStream) -> Result<()> {
        self.spec_graph_prepare_draft(b, st)
    }

    fn forward_mtp_draft_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_forward_draft(sess, comm, b, st)
    }

    fn prepare_mtp_verify_capture(
        &mut self,
        s: &Session,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_prepare_verify(s, b, st)
    }

    fn forward_mtp_verify_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        _: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_forward_verify(sess, comm, st)
    }

    fn prepare_mtp_sync_capture(&mut self, _: &Session, b: usize, st: OnecatStream) -> Result<()> {
        self.spec_graph_prepare_sync(b, st)
    }

    fn forward_mtp_sync_prepared(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        b: usize,
        st: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_forward_sync(sess, comm, b, st)
    }

    fn mtp_prefill_sync(
        &mut self,
        _sess: &Session,
        _comm: Option<&Comm>,
        input: &StepInput,
        sampled_tokens: &[i32],
        _stream: OnecatStream,
    ) -> Result<()> {
        self.spec_prefill_sync(input, sampled_tokens);
        Ok(())
    }

    fn execute_mtp_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket_size: Option<usize>,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        self.lend_check_drafter("round")?;
        match self.spec_graph_round(sess, comm, graph_cache, round, bucket_size, stream)? {
            Some(out) => Ok(out),
            None => self.spec_execute_round(sess, comm, round, stream),
        }
    }

    fn execute_mtp_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.lend_check_drafter("sync")?;
        self.spec_execute_sync_timed(sess, comm, graph_cache, sync, stream)
    }

    fn accel_profile(&self) -> Option<&AccelerationProfile> {
        Some(&self.accel)
    }

    fn has_vision_tower(&self) -> bool {
        self.dsv41_vision.is_some() || self.step_io.vision_bridge.is_some()
    }

    fn warmup_comm(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let _ = self.ensure_lm_head_p2p_ll_ready(comm)?;
        if self.dcp_size == 4
            && let Some(tp_comm) = comm
            && tp_comm.has_nvlink_p2p()
        {
            for out_ptr in [
                self.d_dcp_o_lse_recv.as_mut_ptr(),
                self.d_workspace.as_mut_ptr(),
            ] {
                if !out_ptr.is_null() {
                    ops_mla::attn_mla_dcp_int8_p2p(
                        sess,
                        tp_comm,
                        &OnecatMlaDcpInt8AttnDesc {
                            q_fp16: self.d_q_full.as_ptr(),
                            out_local_fp16: out_ptr,
                            num_tokens: 0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    // Host tier (`--hicache-gb`, default off): host_park.rs.
    fn kv_host_bytes_per_block(&self) -> usize {
        self.park_block_bytes()
    }

    fn gdn_host_bytes_per_slot(&self) -> usize {
        self.park_state_bytes()
    }

    fn evict_kv_block_to_host_async(
        &self,
        block: usize,
        dst: HostMutPtr,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_kv_out(block, dst, dma, done)
    }

    fn prefetch_kv_block_from_host_async(
        &self,
        src: HostPtr,
        block: usize,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_kv_in(src, block, dma, done)
    }

    fn evict_gdn_slot_to_host_async(
        &self,
        slot: usize,
        dst: HostMutPtr,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_state_out(slot, dst, dma, done)
    }

    fn prefetch_gdn_slot_from_host_async(
        &self,
        src: HostPtr,
        slot: usize,
        dma: OnecatStream,
        done: &Event,
    ) -> Result<usize> {
        self.park_state_in(src, slot, dma, done)
    }
}
