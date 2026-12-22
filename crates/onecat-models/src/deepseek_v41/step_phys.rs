// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — `prepare_step` on physical state slots for DeepseekV41Rank (moved from forward.rs, CP-50 M-1).

use anyhow::Result;
use onecat_ops::OnecatStream;

use crate::StepInput;

use super::DeepseekV41Rank;
use super::engram_host::order::l1_first;
use super::types::DSV41_IMAGE_TOKEN_ID;

impl DeepseekV41Rank {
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
