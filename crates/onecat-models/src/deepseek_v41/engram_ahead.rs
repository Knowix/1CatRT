// SPDX-License-Identifier: Apache-2.0
// 1CatRT — Engram gather ahead of its layer (opt-in, default OFF): `ONECAT_DSV41_ENGRAM_AHEAD=1`, needs
// `ONECAT_HOST_REDUCE`.
//
// On a prompt step Engram layers 1 and 14 each gather 12,800 bytes per row from every rank (512 rows over shared x4
// links: about 16 ms) while every other kernel waits. Nothing of it depends on the layers before: the table rows come from
// the host. So the rows are decoded and multiplied some layers earlier and the gather runs on the copy engines
// (`comm::host_gather_begin`) beside those layers; the Engram layer only waits for its end and runs the gate.
//
// Bits: same kernels on the same rows, and the gate reads each row by itself, so its result does not depend on how many
// rows one launch takes.
//
// Every rank must start the same gathers in the same order, so the start layer is fixed and not "once the rows are here".

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::DeepseekV41Rank;
use super::engram::{EngramGpuWeights, engram_gate};
use super::moe_ar16::parse_switch;
use crate::blocks::require_comm;

pub(super) const ENV_ENGRAM_AHEAD: &str = "ONECAT_DSV41_ENGRAM_AHEAD";
/// Layers between the start of a gather and the gate that reads it (fewer for the first Engram layer).
const LEAD_LAYERS: usize = 6;
/// Smaller steps (decode, verify, captured graphs) keep the gather inside the layer.
const MIN_ROWS: usize = 64;

/// Per-rank state. `open` = Engram channel + 1 of the gather in flight, 0 = none.
pub(super) struct EngramAhead {
    on: bool,
    open: AtomicUsize,
}

impl EngramAhead {
    pub(super) fn requested(tp_size: usize) -> Result<bool> {
        let v = std::env::var(ENV_ENGRAM_AHEAD).ok();
        Ok(parse_switch(ENV_ENGRAM_AHEAD, v.as_deref())? && tp_size > 1)
    }

    pub(super) fn init(rank: usize, tp_size: usize) -> Result<Self> {
        let on = Self::requested(tp_size)?;
        if on && rank == 0 {
            tracing::info!(
                lead_layers = LEAD_LAYERS,
                min_rows = MIN_ROWS,
                "DeepSeek-V4.1 Engram gathers of prompt steps start ahead of their layer ({ENV_ENGRAM_AHEAD})"
            );
        }
        Ok(Self {
            on,
            open: AtomicUsize::new(0),
        })
    }
}

/// The layer whose start also starts the gather of Engram layer `at`; `previous` = the Engram layer before it. Never before
/// that one is done: both use the same buffers.
pub(super) fn start_layer(at: usize, previous: Option<usize>) -> usize {
    at.saturating_sub(LEAD_LAYERS)
        .max(previous.map_or(0, |p| p + 1))
}

impl DeepseekV41Rank {
    /// Before layer `li` of a whole-model forward: starts the gather that is due here, if any.
    pub(super) fn engram_ahead_start(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        li: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let ahead = &self.engram_ahead;
        if !ahead.on || (num_tokens as usize) < MIN_ROWS {
            return Ok(());
        }
        if li == 0 {
            self.engram_ahead_settle(comm, stream)?;
        }
        if !self.step_image_runs.is_empty() {
            return Ok(()); // image rows skip the gate: run_engram cuts the step at them
        }
        let mut previous = None;
        for (at, layer) in self.layers.iter().enumerate() {
            let Some(engram) = &layer.engram else {
                continue;
            };
            if start_layer(at, previous) == li {
                if self.engram_gather_begin(sess, comm, engram, num_tokens, stream)? {
                    ahead.open.store(engram.channel + 1, Ordering::Relaxed);
                }
                return Ok(());
            }
            previous = Some(at);
        }
        Ok(())
    }

    pub(super) fn engram_ahead_on(&self) -> bool {
        self.engram_ahead.on && !self.engram_channels.is_empty()
    }

    /// Waits for a gather whose step was cancelled between the start and the gate.
    pub(super) fn engram_ahead_settle(
        &self,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.engram_ahead.open.swap(0, Ordering::Relaxed) != 0 {
            ops_comm::host_gather_finish(require_comm(comm, "Engram ahead")?, stream)?;
        }
        Ok(())
    }

    /// Starts the gather of one Engram layer's keys and values; `false` = too many rows for it, nothing started.
    pub(super) fn engram_gather_begin(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let comm = require_comm(comm, "Engram ahead")?;
        let slice = num_tokens as usize * engram.local_cols as usize * 2;
        let max = ops_comm::host_gather_max_bytes(comm)?;
        ensure!(
            max > 0,
            "{ENV_ENGRAM_AHEAD}=1 needs ONECAT_HOST_REDUCE on a host-mapped group of 2 or 4 cards"
        );
        if slice > max || slice * self.tp_size > self.d_engram_gathered.len() {
            return Ok(false);
        }
        self.engram_local_rows(sess, engram, num_tokens, stream)?;
        ops_comm::host_gather_begin(
            comm,
            DevicePtr::from_buf(&self.d_engram_local),
            DeviceMutPtr::from_buf(&self.d_engram_gathered),
            slice,
            stream,
        )?;
        Ok(true)
    }

    /// The gate of an Engram layer on the rows a finished gather brought.
    pub(super) fn engram_gathered_gate(
        &self,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        engram_gate(
            engram,
            DevicePtr::from_buf(&self.d_engram_gathered),
            DeviceMutPtr::from_buf(&self.d_hidden_fp32),
            num_tokens,
            self.hidden_size,
            self.tp_size,
            stream,
        )
    }

    /// At the Engram layer: `true` = its gather was started ahead; waits for it and runs the gate on all rows.
    pub(super) fn engram_ahead_gate(
        &self,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<bool> {
        let open = self.engram_ahead.open.load(Ordering::Relaxed);
        // A small step after a cancelled one leaves that one's gather to the next prompt step.
        if open != engram.channel + 1 || (num_tokens as usize) < MIN_ROWS {
            return Ok(false);
        }
        self.engram_ahead.open.store(0, Ordering::Relaxed);
        ops_comm::host_gather_finish(require_comm(comm, "Engram ahead")?, stream)?;
        self.engram_gathered_gate(engram, num_tokens, stream)?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gathers_start_early_but_never_overlap() {
        assert_eq!(start_layer(1, None), 0);
        assert_eq!(start_layer(14, Some(1)), 8);
        assert_eq!(start_layer(4, Some(1)), 2);
        for (at, previous) in [(1, None), (14, Some(1)), (3, Some(2))] {
            let start = start_layer(at, previous);
            assert!(start <= at && previous.is_none_or(|p| start > p));
        }
    }
}
