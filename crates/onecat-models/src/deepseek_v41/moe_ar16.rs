// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w17-fp16sum (W17, PR #14), ported by W26 onto stack-fast13 — opt-in FP16 wire for the MoE output
// all-reduce of PROMPT-READING steps, with the numerics of maya-volta-deepseek's DS4_AR_F16. Off by default: with the flag
// unset every configuration runs the unchanged FP32 all-reduce. ROUNDING-CHANGING when on (never "lossless").
//
// `ONECAT_DSV41_MOE_AR16=1` (only `1`/`on`; W17's diagnostic `all` is not part of this port and is refused). A step uses the
// FP16 wire when BOTH hold (W26 port rule):
//   (a) every row of the step is a prompt row: the scheduler built it with `build_prefill_step` and set
//       `PromptSkipHint::prompt_rows` (decode, MTP / DSpark verify, jump-forward, Prefill Lane and PP steps never set it);
//   (b) max_q_len > 16 (W17's rule, the one lever 3 uses in localkv.rs): a step whose prompt chunks are all 16 rows or
//       shorter keeps the FP32 sum.
// So a decode or verify row never meets an FP16 sum, whatever runs beside it; a prompt row meets one only in a step with a
// chunk of 17 rows or more. The rule depends only on the step input, which all TP ranks share, so all ranks call the same
// all-reduce. A graph capture or replay has decode / verify dims (max_q_len <= 5), so (b) keeps it FP32 even if the noted
// flag is stale.
// Which all-reduce path such a sum takes (H = 5,120, FP16 = 10,240 B per row; a step has >= 17 rows = >= 174,080 B):
//   hierarchical single (<= 40,960 B) and HIER_MULTIROW (<= 163,840 B): never (checked against the C source in the tests);
//   LL all-reduce (full-mesh P2P only, <= 1,920 KiB): 17..192 rows when `all_p2p`; host-mapped TP4 (the lab): never;
//   one-shot (count <= 131,072 values): 17..25 rows; RS+AG (and its write-once form, ONECAT_FLAT_ONCE): 26 rows and more.
//   On full-mesh P2P, steps of 17..64 rows fuse the MoE sum into the next LL all-reduce + mHC at most layers (FP32, as
//   before); the FP16 wire then only runs where that fusion is impossible.
// Refused at start (flag_combos.rs): ROW_OWNED and ROW_TAIL (their reduce-scatter of rows replaces this all-reduce, FP32
// only), PREFILL_COMM (pair prefill, on hold; its FP16 path was never run with this switch).
// Rounding points per MoE block of such a step (TP4, after routed + shared are added in FP32):
//   R1  each rank's FP32 partial `d_block_out_fp32` -> clamp to +-65,504 -> FP16, round to nearest even,
//       written to `d_block_out_fp16` (free here: the post-attention transition has consumed it and the
//       next layer's attention rewrites it).
//   R2  the flat FP16 all-reduce (nvlink_allreduce.cu one-shot / RS+AG) widens the four FP16 partials, sums them in FP32
//       in rank order 0,1,2,3 and rounds the sum to FP16 (nearest even).
//   W   FP16 sum -> FP32 into `d_block_out_fp32`: exact; +-inf from R2 -> +-65,504 (= Maya's saturated sum).
// After W nothing changes: the mHC transition / expand adds `d_block_out_fp32` into the FP32 residual
// `d_hidden_fp32` in FP32, as before. NaN is not clamped (stays visible); Maya clamps it.
// `ONECAT_DSV41_MOE_AR16_SATLOG=1` (diagnostic only: one stream sync per MoE block) logs saturation counts.

use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};
use tracing::info;

use super::DeepseekV41Rank;
use crate::StepInput;

pub(super) const ENV_MOE_AR16: &str = "ONECAT_DSV41_MOE_AR16";
pub(super) const ENV_MOE_AR16_SATLOG: &str = "ONECAT_DSV41_MOE_AR16_SATLOG";
/// A step whose longest query is longer than this is a prefill step (lever 3's rule, localkv.rs).
pub(super) const MOE_AR16_MIN_Q_LEN: i32 = 16;
/// SATLOG prints a running total once per this many all-reduces (one 40-layer chunk).
const SATLOG_EVERY: u64 = 40;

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
    rank: usize,
    on: bool,
    /// The noted eager step reads prompt rows only (rule (a) of the file header).
    prompt_rows: bool,
    sat: Option<SatLog>,
}

impl MoeAr16 {
    pub(super) fn init(sess: &Session, rank: usize, tp_size: usize) -> Result<Self> {
        let on = parse_switch(ENV_MOE_AR16, std::env::var(ENV_MOE_AR16).ok().as_deref())?;
        let satlog = parse_switch(
            ENV_MOE_AR16_SATLOG,
            std::env::var(ENV_MOE_AR16_SATLOG).ok().as_deref(),
        )?;
        ensure!(
            !satlog || on,
            "{ENV_MOE_AR16_SATLOG}=1 needs {ENV_MOE_AR16}=1"
        );
        info!(
            rank,
            on,
            satlog,
            min_q_len = MOE_AR16_MIN_Q_LEN + 1,
            "DeepSeek-V4.1 MoE all-reduce FP16 wire on prompt-reading steps of 17+ rows ({ENV_MOE_AR16}; rounding-changing)"
        );
        let sat = if on && satlog {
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
        Ok(Self::from_flags(rank, on, tp_size, sat))
    }

    fn from_flags(rank: usize, on: bool, tp_size: usize, sat: Option<SatLog>) -> Self {
        Self {
            rank,
            on: on && tp_size > 1,
            prompt_rows: false,
            sat,
        }
    }

    /// The flag-off state (CPU tests).
    #[cfg(test)]
    pub(super) fn for_test(on: bool, tp_size: usize) -> Self {
        Self::from_flags(1, on, tp_size, None)
    }

    pub(super) fn is_on(&self) -> bool {
        self.on
    }

    /// Notes rule (a) for the eager step being prepared (called from `upload_step_noting_skip`).
    pub(super) fn note_step(&mut self, input: &StepInput) {
        self.note(input.prompt_skip.prompt_rows, input.is_pure_decode);
        // Evidence (like the W16 skip lines): one rank-0 line per eager step whose MoE sums take the FP16 wire.
        if self.rank == 0 && self.on_for_step(input.max_q_len) {
            info!(
                first_pos = input.positions.first().copied().unwrap_or(-1),
                rows = input.num_tokens,
                seqs = input.num_seqs,
                max_q_len = input.max_q_len,
                "W17 MoE AR16 step: FP16 MoE sums"
            );
        }
    }

    pub(super) fn note(&mut self, prompt_rows: bool, is_pure_decode: bool) {
        self.prompt_rows = prompt_rows && !is_pure_decode;
    }

    /// Whether this step's MoE sums go over the FP16 wire: rules (a) and (b) of the file header.
    #[inline]
    pub(super) fn on_for_step(&self, max_q_len: i32) -> bool {
        self.on && self.prompt_rows && step_is_prefill(max_q_len)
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
        self.moe_sum_narrow(hidden_elems, stream)?;
        ops_comm::all_reduce(
            comm,
            DevicePtr::from_buf(&self.d_block_out_fp16),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            hidden_elems,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        self.moe_sum_widen(hidden_elems, stream)
    }

    /// R1: this rank's partial, FP32 -> FP16.
    pub(super) fn moe_sum_narrow(&self, hidden_elems: usize, stream: OnecatStream) -> Result<()> {
        ops_tensor::tensor_fp32_to_fp16_sat(
            DevicePtr::from_buf(&self.d_block_out_fp32),
            DeviceMutPtr::from_buf(&self.d_block_out_fp16),
            hidden_elems,
            self.moe_ar16.counters().0,
            stream,
        )
    }

    /// W: the sum, FP16 -> FP32.
    pub(super) fn moe_sum_widen(&self, hidden_elems: usize, stream: OnecatStream) -> Result<()> {
        ops_tensor::tensor_fp16_to_fp32_sat(
            DevicePtr::from_buf(&self.d_block_out_fp16),
            DeviceMutPtr::from_buf(&self.d_block_out_fp32),
            hidden_elems,
            self.moe_ar16.counters().1,
            stream,
        )?;
        let rows = hidden_elems / (self.hidden_size.max(1) as usize);
        self.moe_ar16.after_call(rows, stream)
    }
}
