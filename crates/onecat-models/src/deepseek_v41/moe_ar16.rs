// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w17-fp16sum — opt-in FP16 wire for the MoE output all-reduce of PREFILL steps, with the
// numerics of maya-volta-deepseek's DS4_AR_F16. Off by default: with the flag unset every existing
// configuration runs the unchanged FP32 all-reduce. ROUNDING-CHANGING when on (never "lossless").
//
// `ONECAT_DSV41_MOE_AR16=1`. A step uses it when max_q_len > 16 (a prefill chunk; the same rule lever 3
// uses in localkv.rs). Decode, MTP and DSpark verify steps (max_q_len <= 5) keep the FP32 sum. The rule
// depends only on the step dims, which all TP ranks share, so all ranks call the same all-reduce.
// Rounding points per MoE block of such a step (TP4, after routed + shared are added in FP32):
//   R1  each rank's FP32 partial `d_block_out_fp32` -> clamp to +-65,504 -> FP16, round to nearest even,
//       written to `d_block_out_fp16` (free here: the post-attention transition has consumed it and the
//       next layer's attention rewrites it).
//   R2  the flat FP16 all-reduce (nvlink_allreduce.cu one-shot / RS+AG; the pair bulk mode writes the
//       same bytes) widens the four FP16 partials, sums them in FP32 in rank order 0,1,2,3 and rounds the
//       sum to FP16 (nearest even).
//   W   FP16 sum -> FP32 into `d_block_out_fp32`: exact; +-inf from R2 -> +-65,504 (= Maya's saturated sum).
// After W nothing changes: the mHC transition / expand adds `d_block_out_fp32` into the FP32 residual
// `d_hidden_fp32` in FP32, as before. NaN is not clamped (stays visible); Maya clamps it.
// `ONECAT_DSV41_MOE_AR16=all` (DIAGNOSTIC, quality upper bound only): every step, decode / verify included
// (small decode sums then take the hier / one-shot FP16 paths, whose sum order is not Maya's rank order).
// `ONECAT_DSV41_MOE_AR16_SATLOG=1` (diagnostic only: one stream sync per MoE block; prefill mode only, as a
// sync cannot be captured into a decode graph) logs saturation counts.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use tracing::info;

use super::DeepseekV41Rank;

pub(super) const ENV_MOE_AR16: &str = "ONECAT_DSV41_MOE_AR16";
pub(super) const ENV_MOE_AR16_SATLOG: &str = "ONECAT_DSV41_MOE_AR16_SATLOG";
/// A step whose longest query is longer than this is a prefill step (lever 3's rule, localkv.rs).
pub(super) const MOE_AR16_MIN_Q_LEN: i32 = 16;
/// SATLOG prints a running total once per this many all-reduces (one 40-layer chunk).
const SATLOG_EVERY: u64 = 40;

/// Which steps use the FP16 wire.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ar16Mode {
    Off,
    /// max_q_len > 16 (the default meaning of `=1`).
    Prefill,
    /// Every step (diagnostic quality bound).
    All,
}

/// `None`, empty, `0`, `off` -> Off; `1`, `on`, `prefill` -> Prefill; `all` -> All; else a start-up error.
pub(super) fn parse_mode(v: Option<&str>) -> Result<Ar16Mode> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(Ar16Mode::Off),
        Some("1" | "on" | "prefill") => Ok(Ar16Mode::Prefill),
        Some("all") => Ok(Ar16Mode::All),
        Some(v) => bail!("{ENV_MOE_AR16}={v}: expected 0, 1 (prefill) or all"),
    }
}

/// `None`, empty, `0`, `off` -> false; `1`, `on` -> true; anything else is a start-up error.
pub(super) fn parse_switch(name: &str, v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{name}={v}: expected 0 or 1"),
    }
}

/// True for a prefill step (see the file header).
#[inline]
pub(super) const fn step_is_prefill(max_q_len: i32) -> bool {
    max_q_len > MOE_AR16_MIN_Q_LEN
}

struct SatLog {
    rank: usize,
    dev: DeviceBuffer, // [partials saturated, sums saturated] (u32 each), zeroed after each read
    calls: AtomicU64,
    partials: AtomicU64,
    sums: AtomicU64,
}

/// Per-rank switch state, read once at load.
pub(super) struct MoeAr16 {
    mode: Ar16Mode,
    sat: Option<SatLog>,
}

impl MoeAr16 {
    pub(super) fn init(sess: &Session, rank: usize, tp_size: usize) -> Result<Self> {
        let mode = parse_mode(std::env::var(ENV_MOE_AR16).ok().as_deref())?;
        let satlog = parse_switch(
            ENV_MOE_AR16_SATLOG,
            std::env::var(ENV_MOE_AR16_SATLOG).ok().as_deref(),
        )?;
        ensure!(
            !satlog || mode == Ar16Mode::Prefill,
            "{ENV_MOE_AR16_SATLOG}=1 needs {ENV_MOE_AR16}=1 (prefill mode)"
        );
        info!(
            rank,
            mode = ?mode,
            satlog,
            min_q_len = MOE_AR16_MIN_Q_LEN + 1,
            "DeepSeek-V4.1 MoE all-reduce FP16 wire ({ENV_MOE_AR16}; rounding-changing when not Off)"
        );
        let sat = if satlog {
            Some(SatLog {
                rank,
                dev: sess.alloc_zeroed(8, sess.compute_stream())?,
                calls: AtomicU64::new(0),
                partials: AtomicU64::new(0),
                sums: AtomicU64::new(0),
            })
        } else {
            None
        };
        Ok(Self::from_mode(mode, tp_size, sat))
    }

    fn from_mode(mode: Ar16Mode, tp_size: usize, sat: Option<SatLog>) -> Self {
        let mode = if tp_size > 1 { mode } else { Ar16Mode::Off };
        Self { mode, sat }
    }

    /// CPU tests.
    #[cfg(test)]
    pub(super) fn for_test(mode: Ar16Mode, tp_size: usize) -> Self {
        Self::from_mode(mode, tp_size, None)
    }

    /// Whether this step's MoE sums go over the FP16 wire.
    #[inline]
    pub(super) fn on_for_step(&self, max_q_len: i32) -> bool {
        match self.mode {
            Ar16Mode::Off => false,
            Ar16Mode::Prefill => step_is_prefill(max_q_len),
            Ar16Mode::All => true,
        }
    }

    fn counters(&self) -> (DeviceMutPtr, DeviceMutPtr) {
        match &self.sat {
            Some(s) => (
                DeviceMutPtr::from_buf(&s.dev),
                DeviceMutPtr::from_buf_offset(&s.dev, 4),
            ),
            None => (DeviceMutPtr::null(), DeviceMutPtr::null()),
        }
    }

    fn after_call(&self, rows: usize, stream: OnecatStream) -> Result<()> {
        let Some(s) = &self.sat else {
            return Ok(());
        };
        let mut host = [0u32; 2];
        ops_mem::memcpy_d2h_slice_async(&mut host, DevicePtr::from_buf(&s.dev), stream)?;
        ops_mem::stream_sync(stream)?;
        ops_mem::memset_async(DeviceMutPtr::from_buf(&s.dev), 0, 8, stream)?;
        let calls = s.calls.fetch_add(1, Ordering::Relaxed) + 1;
        let partials =
            s.partials.fetch_add(u64::from(host[0]), Ordering::Relaxed) + u64::from(host[0]);
        let sums = s.sums.fetch_add(u64::from(host[1]), Ordering::Relaxed) + u64::from(host[1]);
        if host[0] != 0 || host[1] != 0 || calls % SATLOG_EVERY == 0 {
            info!(
                rank = s.rank,
                rows,
                partial_sat = host[0],
                sum_sat = host[1],
                calls,
                partial_sat_total = partials,
                sum_sat_total = sums,
                "W17 MoE AR16 saturation"
            );
        }
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// R1 -> R2 -> W of the file header on `d_block_out_fp32` (`hidden_elems` values).
    pub(super) fn moe_all_reduce_fp16(
        &self,
        comm: &Comm,
        hidden_elems: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (sat_partials, sat_sums) = self.moe_ar16.counters();
        ops_tensor::tensor_fp32_to_fp16_sat(
            DevicePtr::from_buf(&self.d_block_out_fp32),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            hidden_elems,
            sat_partials,
            stream,
        )?;
        ops_comm::all_reduce(
            comm,
            DevicePtr::from_buf(&self.d_block_out_fp16),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            hidden_elems,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        ops_tensor::tensor_fp16_to_fp32_sat(
            DevicePtr::from_buf(&self.d_block_out_fp16),
            DeviceMutPtr::from_buf(&self.d_block_out_fp32),
            hidden_elems,
            sat_sums,
            stream,
        )?;
        let rows = hidden_elems / (self.hidden_size.max(1) as usize);
        self.moe_ar16.after_call(rows, stream)
    }
}
