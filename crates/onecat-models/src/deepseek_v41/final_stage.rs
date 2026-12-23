// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — final pipeline stage of DeepseekV41Rank: mHC collapse + RMSNorm -> lm_head -> local argmax
// (moved verbatim from forward.rs, CP-50 M-1; only `fn` became `pub(super) fn`).

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_ops::{Comm, DeviceMutPtr, OnecatStream, Session};

use super::DeepseekV41Rank;
use super::row_owned::RowSplit;

impl DeepseekV41Rank {
    /// Final PP stage: delayed mHC collapse + RMSNorm -> optional row gather -> `lm_head` -> local argmax.
    pub(super) fn run_final_stage_lm_head(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        num_tokens: i32,
        held: Option<RowSplit>,
        logit_token_indices: Option<&[i32]>,
        stream: OnecatStream,
    ) -> Result<*const c_void> {
        if let Some(indices) = logit_token_indices
            && indices.is_empty()
        {
            return Ok(ptr::null());
        }
        let out = &self.d_block_out_fp16;
        let last = self.layers.len() - 1;
        self.collapse_into(comm, held, last, self.final_norm, out, num_tokens, stream)?;

        if self.lm_head.is_sharded() || self.rank == 0 {
            let (lm_input, logit_rows) = self.lm_head.select_lm_input(
                &self.d_block_out_fp16,
                num_tokens,
                num_tokens,
                logit_token_indices,
                false,
                stream,
            )?;
            let used_qpn4 = self.verify_save_c2
                && self
                    .lm_head
                    .project_qpn4_certify_local_argmax(lm_input, logit_rows, stream)?;
            if !used_qpn4 {
                self.lm_head.project_and_local_argmax(
                    sess,
                    lm_input,
                    logit_rows,
                    DeviceMutPtr::from_buf(&self.d_workspace),
                    self.d_workspace.len(),
                    0,
                    4096,
                    stream,
                )?;
            }
            if self.verify_save_c2 {
                let _ = self
                    .lm_head
                    .try_fuse_p2p_ll_verify_top1x(logit_rows, stream)?;
            }
            Ok(self.lm_head.logits_ptr())
        } else {
            Ok(ptr::null())
        }
    }
}
