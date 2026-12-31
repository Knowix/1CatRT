// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-spec — DSpark drafter top-1 probabilities (`ONECAT_DSV41_SPEC_CONF=1`).
//
// The Markov steps run the per-step path (local argmax + online sum of exp, FP32 all_gather of
// (val, id, sum, 0) quads, global pick). The pick and its tie rule are the default path's, so the
// drafts are the same tokens; the only extra output is `conf[seq * block + step]`, the drafter's
// softmax probability of its pick. `spec_window.rs` reads it to cut the verify window.

use anyhow::{Result, anyhow};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatSpecMarkovDesc, OnecatStream, Session,
};
use tracing::info;

use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::types::DsparkDrafter;

impl DeepseekV41Rank {
    /// `ONECAT_DSV41_SPEC_CONF=1`: the probability buffer (a few KiB; `spec_window.rs`).
    pub(super) fn dspark_enable_conf(&mut self, sess: &Session) -> Result<()> {
        let bytes = DsparkDrafter::conf_bytes(self.tp_size);
        let buf = sess.alloc_zeroed(bytes, sess.compute_stream())?;
        let d = self
            .dspark
            .as_mut()
            .ok_or_else(|| anyhow!("DSpark conf: drafter not loaded"))?;
        d.conf_buf = Some(buf);
        if self.rank == 0 {
            info!(bytes, "DSV41 spec conf: drafter top-1 probabilities on");
        }
        Ok(())
    }

    /// D2H of the first `n` draft probabilities (`[b, k]` row-major); empty when conf is off.
    pub(super) fn dspark_draft_conf(&self, n: usize, stream: OnecatStream) -> Result<Vec<f32>> {
        let d = self.dspark_ref()?;
        let Some(buf) = d.conf_buf.as_ref() else {
            return Ok(Vec::new());
        };
        let (_, off) = DsparkDrafter::conf_offsets(self.tp_size);
        let mut out = vec![0f32; n];
        ops_mem::memcpy_d2h_slice_async(&mut out, DevicePtr::from_buf_offset(buf, off), stream)?;
        Ok(out)
    }

    /// The Markov steps with the probability output (see the file header).
    pub(super) fn run_dspark_markov_conf(
        &self,
        tp_comm: Option<&Comm>,
        batch_size: usize,
        steps_i32: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let dspark = self.dspark_ref()?;
        let conf_buf = dspark
            .conf_buf
            .as_ref()
            .ok_or_else(|| anyhow!("DSpark conf: buffer not allocated"))?;
        let b = batch_size as i32;
        // ONECAT_DSV41_SPEC_CONF=1 (spec_window.rs): same argmax and pick, 4-float quads with
        // the local sum of exp, and the drafter's top-1 probability per draft.
        let (off_gather, off_conf) = DsparkDrafter::conf_offsets(self.tp_size);
        let local_ptr = DeviceMutPtr::from_buf(conf_buf);
        let gather_ptr = DeviceMutPtr::from_buf_offset(conf_buf, off_gather);
        let conf_ptr = DeviceMutPtr::from_buf_offset(conf_buf, off_conf);
        for step in 0..steps_i32 {
            let (embed, prev) = dspark.stage_markov_rows(b, stream)?;
            ops_spec::spec_markov_step_local_argmax_lse_bf16(
                &OnecatSpecMarkovDesc {
                    base_logits_fp16: self.lm_head.d_logits.as_ptr(),
                    markov_embed_fp16: embed.as_ptr(),
                    markov_head_bf16: dspark.markov_head_bf16.as_ptr(),
                    prev_or_anchor_tokens: prev.as_typed_ptr::<i32>(),
                    out_pair_fp32: local_ptr.as_typed_mut_ptr::<f32>(),
                    workspace: ws_ptr.as_mut_ptr(),
                    workspace_bytes: ws_bytes,
                    num_seqs: b,
                    block_size: steps_i32,
                    step,
                    local_vocab: self.lm_head.vocab_local,
                    full_vocab: self.vocab_size,
                    vocab_start: self.lm_head.vocab_offset,
                    ..Default::default()
                },
                stream,
            )?;
            let gathered_ptr = if self.tp_size > 1 {
                ops_comm::all_gather(
                    require_comm(tp_comm, "DSpark5 markov all_gather (conf)")?,
                    local_ptr.as_const(),
                    gather_ptr,
                    batch_size * 4,
                    OnecatDtype::ONECAT_DTYPE_FP32,
                    stream,
                )?;
                gather_ptr.as_const()
            } else {
                local_ptr.as_const()
            };
            ops_spec::spec_markov_pick_global_argmax_conf(
                &OnecatSpecMarkovDesc {
                    gathered_pairs_fp32: gathered_ptr.as_typed_ptr::<f32>(),
                    prev_tokens_inout: dspark.markov_prev_mut_ptr().as_typed_mut_ptr::<i32>(),
                    draft_out: DeviceMutPtr::from_buf(&dspark.d_draft_out)
                        .as_typed_mut_ptr::<i32>(),
                    num_seqs: b,
                    tp_size: self.tp_size as i32,
                    block_size: steps_i32,
                    step,
                    ..Default::default()
                },
                conf_ptr,
                stream,
            )?;
        }
        Ok(())
    }
}
