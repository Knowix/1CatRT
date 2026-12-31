// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 PP stage CUDA Graph helpers (lm_head P2P-LL warm-up, fused verify
// tokens, async-Engram decode replay, verify logits, Engram split layer); moved out of forward.rs.

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use crate::StepInput;

use super::DeepseekV41Rank;

impl DeepseekV41Rank {
    /// Warms up Stage 3's 1-hop TP4 NVLink P2P-LL top1x handle before any CUDA Graph capture
    /// so both standard decode and verify graphs use the lock-free 1-hop top1x fast path.
    pub fn ensure_lm_head_p2p_ll_ready(&self, comm: Option<&Comm>) -> Result<bool> {
        if !self.is_last_stage() || !self.lm_head.is_sharded() || self.tp_size != 4 {
            return Ok(false);
        }
        Ok(self.lm_head.ensure_p2p_ll_ready(comm, false)?.is_some())
    }

    /// Returns the in-graph verify token buffer when Stage-3 Verify CUDA Graphs already fused
    /// `local_argmax_fp16 + p2p_ll_top1x_tp4` directly into `d_verify_tokens`.
    #[inline]
    pub fn verify_tokens_buf(&self) -> Option<&onecat_ops::DeviceBuffer> {
        if self.is_last_stage()
            && self.lm_head.is_sharded()
            && self.tp_size == 4
            && self.lm_head.p2p_ll_handle().is_some()
        {
            Some(&self.lm_head.d_verify_tokens)
        } else {
            None
        }
    }

    /// Same as `prepare_graph_replay` but launches CPU/IB-peer Engram row gathering asynchronously
    /// so PP stages overlap Engram fetch with `step_io` H2D and upstream IB recv; caller MUST
    /// invoke `finish_engram_upload(stream)` right before `graph_cache.launch`.
    pub fn prepare_graph_replay_async_engram(
        &mut self,
        _sess: &Session,
        input: &StepInput,
        bucket_size: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.step_image_runs.clear();
        self.reset_c2_slots(&input.reset_state_slots, stream)?;
        self.prepare_engram_rows(input, bucket_size, true, stream)?;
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

    /// Materializes exact FP16 full logits into `lm_head.d_logits` from the preserved post-norm
    /// `d_block_out_fp16` hidden states when a Verify step skipped FP16 logits via QPN4-certify
    /// but the request requires non-greedy sampling, penalties, bitmasks, or logprobs.
    pub fn materialize_verify_logits_fp16(
        &self,
        sess: &Session,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.is_last_stage()
            && (self.lm_head.is_sharded() || self.rank == 0)
            && self.lm_head.has_qpn4_certify()
            && (1..=512).contains(&num_tokens)
        {
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                num_tokens,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                4096,
                stream,
            )?;
        }
        Ok(())
    }

    /// Returns the local layer index `li > 0` of this stage's Engram layer (Stage 0: `L1` ->
    /// `Some(1)`, Stage 1: `L14` -> `Some(3)`), enabling split CUDA Graph capture `[0..li)` and
    /// `[li..end)` so Engram IB peer RTT overlaps 100% behind prior layers' GPU compute.
    #[inline]
    pub fn engram_split_layer_idx(&self) -> Option<usize> {
        self.layers
            .iter()
            .position(|l| l.engram.is_some())
            .filter(|&li| li > 0)
    }
}
