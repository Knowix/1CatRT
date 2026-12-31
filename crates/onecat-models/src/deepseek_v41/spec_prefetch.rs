// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec-prefetch — Engram rows of the DSpark graph verify off the critical path.
//
// Off by default. `ONECAT_DSV41_SPEC_ENGRAM_PREFETCH=1` (read once when spec decoding is built)
// changes two host steps of a graph round (`spec_graph_round`); eager rounds are unchanged:
//
// - A: the verify step's Engram fetch takes the async ticket, so both channels (layers 1 and 14)
//      fetch in parallel on the pread pool while this thread does the VRAM trace sample, the c2
//      slot resets and the step_io uploads; `finish_engram_upload` enqueues both H2D copies on the
//      stream right before the verify graph launch. That is the decode replay's
//      `ONECAT_DSV41_HOSTGAP=1` order: same rows, same bytes, uploaded before the same launch.
// - B: at round start, rank 0 warms the shared RAM row cache with the rows of verify row 0 (the
//      last accepted token after the committed history) on the pread pool, while the drafter runs.
//      Only cache contents change; the verify fetch still reads every row itself.
//
// Without the flag the round calls `prepare_verify_replay` exactly as before.

use anyhow::{Result, bail};
use onecat_ops::{OnecatStream, Session};

use crate::StepInput;

use super::DeepseekV41Rank;

pub const ENV_SPEC_ENGRAM_PREFETCH: &str = "ONECAT_DSV41_SPEC_ENGRAM_PREFETCH";

/// `None`, empty, `0` or `off` = off; `1` or `on` = on.
pub fn parse_engram_prefetch(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{ENV_SPEC_ENGRAM_PREFETCH}={v}: expected 0 or 1"),
    }
}

impl DeepseekV41Rank {
    #[inline]
    fn spec_engram_prefetch_on(&self) -> bool {
        self.spec.as_ref().is_some_and(|s| s.engram_prefetch)
    }

    /// B: rank 0 starts warming the RAM cache with the rows of `tokens[s]` on `phys[s]` (no-op off).
    pub(super) fn spec_engram_prewarm(&self, tokens: &[i32], phys: &[i32]) {
        if self.rank != 0 || !self.spec_engram_prefetch_on() {
            return;
        }
        for channel in &self.engram_channels {
            channel.host.prewarm_first_rows(phys, tokens);
        }
    }

    /// The verify step's host side before its graph launch: the VRAM trace sample plus
    /// `prepare_verify_replay` (off), or the same work around an async Engram fetch (A, on).
    pub(super) fn spec_verify_upload(
        &mut self,
        sess: &Session,
        step: &StepInput,
        bucket: usize,
        k1: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.spec_engram_prefetch_on() && self.engram_late.is_none() {
            self.vram_rt.before_step(step.num_tokens);
            return self.prepare_verify_replay(sess, step, bucket, k1, stream);
        }
        // ONECAT_DSV41_ENGRAM_LATE=1: the verify graph waits for its rows at layer 1 (engram_late.rs).
        self.engram_rows_start(step, bucket * k1, stream)?;
        self.vram_rt.before_step(step.num_tokens);
        self.step_image_runs.clear();
        self.reset_c2_slots(&step.reset_state_slots, stream)?;
        self.step_io.prepare_verify_step_replay(
            step,
            bucket,
            k1,
            self.dummy_kv_block,
            self.dummy_state_slot,
            stream,
        )?;
        self.finish_engram_upload(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_is_off_by_default_and_strict() {
        for v in [None, Some(""), Some("0"), Some(" off ")] {
            assert!(!parse_engram_prefetch(v).unwrap(), "{v:?}");
        }
        for v in [Some("1"), Some(" on")] {
            assert!(parse_engram_prefetch(v).unwrap(), "{v:?}");
        }
        assert!(parse_engram_prefetch(Some("yes")).is_err());
    }
}
