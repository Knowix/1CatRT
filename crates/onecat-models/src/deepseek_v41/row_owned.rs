// SPDX-License-Identifier: Apache-2.0
// 1CatRT — row-owned residual (opt-in, default OFF): `ONECAT_DSV41_ROW_OWNED=1`.
//
// Without it every rank all-reduces each block output and then runs the same mHC update on all rows. With it, on a
// prefill step of 385 to 512 rows over TP4, rank p owns rows [128p, 128p + 128): it alone sums their block outputs
// (same add order as the all-reduce), runs the mHC update on them, and the ranks then exchange the FP16 `d_block_in`
// that the update wrote. `d_hidden_fp32`, pre, post and comb are valid only for the own rows until the next step
// writes them again from the embedding.
//
// Why the bits stay the same:
// - an element's sum never reads another element, and the rank order 0..3 is kept (nvlink_row_owned.cuh);
// - every rank runs the update on 128 rows, so on the same kernel path as a full step (128 rows or more);
// - those kernels work in groups of 16, 8 or 1 rows. Own rows start at a multiple of 128 and the step's row count is a
//   multiple of 16, so a real row never shares a group with a row past the step's end;
// - a rank always updates 128 rows, also when its last ones lie past the end (496 rows: rank 3). Nobody reads those.
//
// Anything new that reads the residual state must handle `held` (see `forward_prepared_layer_range`).

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatStream,
};

use super::DeepseekV41Rank;
use super::engram::{EngramGpuWeights, engram_gate};
use super::engram_full::engram_full_assemble;
use super::types::DSV41_RMS_EPS;
use crate::GraphCaptureDims;
use crate::blocks::require_comm;

const RANKS: usize = 4;
/// Rows a rank owns.
const SLICE: usize = 128;
/// Rows per launch group of the mHC kernels (`hc_transition_fp32`, `hc_mixes_split80_fp32`).
const ROW_GROUP: usize = 16;
/// Bytes per row of `d_pre_a` / `d_pre_b` / `d_post_fp32` and of `d_comb_fp32`.
pub(super) const PRE_ROW_BYTES: usize = 4 * 4;
pub(super) const COMB_ROW_BYTES: usize = 16 * 4;
/// First and last layer whose input the drafter capture reads.
const AUX_FIRST: usize = 37;
const AUX_LAST: usize = 39;

/// Consecutive rows of the step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowSpan {
    pub(super) first: usize,
    pub(super) rows: i32,
}

impl RowSpan {
    #[inline]
    pub(super) const fn all(rows: i32) -> Self {
        Self { first: 0, rows }
    }

    #[inline]
    pub(super) fn at(self, buf: &DeviceBuffer, row_bytes: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(buf, self.first * row_bytes)
    }

    #[inline]
    pub(super) fn at_mut(self, buf: &DeviceBuffer, row_bytes: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(buf, self.first * row_bytes)
    }
}

/// Switch state of one rank.
#[derive(Debug, Default)]
pub(super) struct RowOwned {
    on: bool,
    /// The communicator was checked and the kernels are loaded.
    armed: bool,
}

fn parse(v: Option<&str>) -> bool {
    v.map(str::trim) == Some("1")
}

impl RowOwned {
    pub(super) fn from_env() -> Self {
        let on = parse(std::env::var("ONECAT_DSV41_ROW_OWNED").ok().as_deref());
        Self { on, armed: false }
    }
}

/// Whether a step of `rows` rows splits the residual. The same on every rank.
fn splits(rows: usize, max_step_rows: usize) -> bool {
    rows > (RANKS - 1) * SLICE
        && rows <= RANKS * SLICE
        && rows.is_multiple_of(ROW_GROUP)
        && max_step_rows >= RANKS * SLICE
}

/// The rows rank `rank` updates: always a full slice.
fn own_span(rank: usize) -> RowSpan {
    RowSpan {
        first: rank * SLICE,
        rows: SLICE as i32,
    }
}

/// Byte offsets of the ranks' rows in a buffer of `rows` rows.
fn row_offsets(rows: usize, row_bytes: usize) -> [i64; RANKS + 1] {
    std::array::from_fn(|p| ((p * SLICE).min(rows) * row_bytes) as i64)
}

/// First entry of each rank in the rising list `src` of captured rows, plus its length.
fn capture_splits(src: &[i32]) -> [usize; RANKS + 1] {
    std::array::from_fn(|p| src.partition_point(|&r| (r as usize) < p * SLICE))
}

impl DeepseekV41Rank {
    /// Bytes per row of `d_hidden_fp32`.
    #[inline]
    pub(super) fn hidden_row_bytes(&self) -> usize {
        (self.hc_count as usize) * (self.hidden_size as usize) * 4
    }

    /// This rank's rows when the step splits the residual, else `None`. The first call checks the communicator and
    /// loads the kernels, before any collective of the run is in flight.
    pub(super) fn row_owned_step(
        &mut self,
        comm: Option<&Comm>,
        dims: &GraphCaptureDims,
        full_range: bool,
    ) -> Result<Option<RowSpan>> {
        if !self.row_owned.on {
            return Ok(None);
        }
        if !self.row_owned.armed {
            let ready = match comm {
                Some(c) => c.world_size() == RANKS as i32 && ops_comm::row_owned_ready(c)?,
                None => false,
            };
            ensure!(
                ready && self.tp_size == RANKS && self.hc_count == 4,
                "ONECAT_DSV41_ROW_OWNED=1 needs one TP4 group over host-mapped memory (flat path)"
            );
            self.row_owned.armed = true;
            if self.rank == 0 {
                tracing::info!(
                    slice = SLICE,
                    max_step_rows = self.step_io.max_step_tokens,
                    "DeepSeek-V4.1 row-owned residual armed (ONECAT_DSV41_ROW_OWNED)"
                );
            }
        }
        let rows = dims.num_tokens as usize;
        let direct_capture = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.aux_capture_count > 0 && d.aux_capture_direct);
        if !full_range
            || !splits(rows, self.step_io.max_step_tokens)
            || !self.step_image_runs.is_empty()
            || direct_capture
        {
            return Ok(None);
        }
        // Evidence: one rank-0 line per step that takes the path.
        if self.rank == 0 {
            tracing::info!(rows, slice = SLICE, "row-owned residual step");
        }
        Ok(Some(own_span(self.rank)))
    }

    /// Sums this rank's rows of the block output (attention FP16, or MoE FP32) over the ranks, in place.
    pub(super) fn sum_owned_rows(
        &self,
        comm: Option<&Comm>,
        moe: bool,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (buf, dtype) = if moe {
            (&self.d_block_out_fp32, OnecatDtype::ONECAT_DTYPE_FP32)
        } else {
            (&self.d_block_out_fp16, OnecatDtype::ONECAT_DTYPE_FP16)
        };
        ops_comm::reduce_scatter_rows(
            require_comm(comm, "row-owned block sum")?,
            DeviceMutPtr::from_buf(buf),
            num_tokens as usize,
            SLICE,
            self.hidden_size as usize,
            dtype,
            stream,
        )
    }

    /// Exchanges the FP16 rows `[num_tokens, H]` of `buf` when each rank wrote only its own. No-op with `held` None.
    pub(super) fn gather_held_rows(
        &self,
        comm: Option<&Comm>,
        buf: &DeviceBuffer,
        held: Option<RowSpan>,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if held.is_none() {
            return Ok(());
        }
        let off = row_offsets(num_tokens as usize, (self.hidden_size as usize) * 2);
        let comm = require_comm(comm, "row-owned exchange")?;
        ops_comm::all_gather_ranges(comm, DeviceMutPtr::from_buf(buf), &off, stream)
    }

    /// Delayed collapse of `span` with `d_pre_a`, then RMSNorm, into the same rows of `out` (FP16).
    pub(super) fn collapse_rows(
        &self,
        norm_w: DevicePtr,
        out: &DeviceBuffer,
        span: RowSpan,
        stream: OnecatStream,
    ) -> Result<()> {
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: span
                    .at(&self.d_hidden_fp32, self.hidden_row_bytes())
                    .as_typed_ptr::<f32>(),
                pre_fp32: span.at(&self.d_pre_a, PRE_ROW_BYTES).as_typed_ptr::<f32>(),
                norm_w_fp16: norm_w.as_ptr(),
                out_fp16: span
                    .at_mut(out, (self.hidden_size as usize) * 2)
                    .as_mut_ptr(),
                num_tokens: span.rows,
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )
    }

    /// Expands the MoE output of `span` into the four-stream state.
    pub(super) fn expand_rows(&self, span: RowSpan, stream: OnecatStream) -> Result<()> {
        ops_mhc::hc_expand_fp32(
            &OnecatHcCollapseExpandDesc {
                block_out: span
                    .at(&self.d_block_out_fp32, (self.hidden_size as usize) * 4)
                    .as_ptr(),
                hidden_inout_fp32: span
                    .at_mut(&self.d_hidden_fp32, self.hidden_row_bytes())
                    .as_typed_mut_ptr::<f32>(),
                post_fp32: span
                    .at(&self.d_post_fp32, PRE_ROW_BYTES)
                    .as_typed_ptr::<f32>(),
                comb_fp32: span
                    .at(&self.d_comb_fp32, COMB_ROW_BYTES)
                    .as_typed_ptr::<f32>(),
                num_tokens: span.rows,
                hidden_size: self.hidden_size,
                block_out_fp32: true,
                ..Default::default()
            },
            stream,
        )
    }

    /// Engram gate on this rank's rows: the four column parts of those rows come from an all-to-all (or, with
    /// `ONECAT_DSV41_ENGRAM_FULL`, from this card), then the usual gate kernel.
    pub(super) fn engram_gate_own_rows(
        &self,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        full_on: bool,
        own: RowSpan,
        stream: OnecatStream,
    ) -> Result<()> {
        let cols = engram.local_cols as usize;
        let rows = own.rows as usize;
        let dst = &self.d_engram_gathered;
        ensure!(
            dst.len() >= self.tp_size * rows * cols * 2,
            "row-owned Engram: gather buffer {} bytes is too small",
            dst.len()
        );
        if full_on {
            let (local, full) = (&self.d_engram_local, &self.d_engram_full);
            let (r, tp) = (self.rank, self.tp_size);
            engram_full_assemble(local, full, dst, r, tp, cols, own.first, rows, stream)?;
        } else {
            ops_comm::all_to_all(
                require_comm(comm, "row-owned Engram exchange")?,
                DevicePtr::from_buf(&self.d_engram_local),
                DeviceMutPtr::from_buf(dst),
                rows * cols,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        engram_gate(
            engram,
            DevicePtr::from_buf(dst),
            own.at_mut(&self.d_hidden_fp32, self.hidden_row_bytes()),
            own.rows,
            self.hidden_size,
            self.tp_size,
            stream,
        )
    }

    /// Drafter capture of layer `layer_id`'s input (layers 37, 38, 39). With `held`, each rank captures the listed rows
    /// it owns, and the ranks exchange the finished buffer after the last of the three. A step that stops at 37 or 38
    /// leaves it partly written, as without the switch; nobody reads it then.
    pub(super) fn capture_dspark_aux(
        &self,
        comm: Option<&Comm>,
        layer_id: usize,
        held: Option<RowSpan>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let count = dspark.aux_capture_count;
        if count <= 0 {
            return Ok(());
        }
        let cat_row_bytes = (AUX_LAST - AUX_FIRST + 1) * (self.hidden_size as usize) * 2;
        let cuts = held.map(|_| capture_splits(&dspark.h_aux_src_idx[..count as usize]));
        let (lo, hi) = cuts.map_or((0, count as usize), |c| (c[self.rank], c[self.rank + 1]));
        if hi > lo {
            let src_idx = if dspark.aux_capture_direct {
                DevicePtr::null()
            } else {
                DevicePtr::from_buf_offset(&dspark.d_aux_src_idx, lo * 4)
            };
            ops_spec::tensor_aux_capture_fp16(
                DevicePtr::from_buf(&self.d_hidden_fp32),
                src_idx,
                DeviceMutPtr::from_buf_offset(&dspark.d_aux_cat, lo * cat_row_bytes),
                (hi - lo) as i32,
                (layer_id - AUX_FIRST) as i32,
                self.hidden_size,
                stream,
            )?;
        }
        if let Some(c) = cuts
            && layer_id == AUX_LAST
        {
            let comm = require_comm(comm, "row-owned capture exchange")?;
            let off = c.map(|i| (i * cat_row_bytes) as i64);
            ops_comm::all_gather_ranges(
                comm,
                DeviceMutPtr::from_buf(&dspark.d_aux_cat),
                &off,
                stream,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_value_one_turns_it_on() {
        assert!(parse(Some("1")) && parse(Some(" 1 ")));
        for v in [None, Some(""), Some("0"), Some("on"), Some("2")] {
            assert!(!parse(v));
        }
    }

    #[test]
    fn splits_only_full_groups_that_reach_the_last_rank() {
        let hit: Vec<usize> = (0..=2048).filter(|&r| splits(r, 512)).collect();
        assert_eq!(hit, [400, 416, 432, 448, 464, 480, 496, 512]);
        assert!(
            !splits(512, 511),
            "the last rank's slice must fit the step buffers"
        );
        assert!(splits(512, 2048));
    }

    #[test]
    fn a_real_row_never_shares_a_kernel_group_with_a_leftover_row() {
        for rows in (0..=512).filter(|&r| splits(r, 512)) {
            for rank in 0..RANKS {
                let s = own_span(rank);
                assert_eq!(s.first % ROW_GROUP, 0);
                assert!(
                    s.rows >= 128,
                    "below 128 rows the mHC kernels take another path"
                );
                for g in (s.first..s.first + s.rows as usize).step_by(ROW_GROUP) {
                    assert_eq!(g < rows, g + ROW_GROUP <= rows, "rows {rows} group {g}");
                }
            }
        }
    }

    #[test]
    fn offsets_cover_every_row_once_and_match_the_spans() {
        for rows in (0..=512).filter(|&r| splits(r, 512)) {
            let off = row_offsets(rows, 10_240);
            assert_eq!((off[0], off[RANKS]), (0, (rows * 10_240) as i64));
            for p in 0..RANKS {
                assert_eq!(off[p], (own_span(p).first * 10_240) as i64);
                assert!(off[p] < off[p + 1]);
            }
        }
    }

    #[test]
    fn capture_goes_to_the_owner_of_each_row() {
        // One sequence: its last 128 rows. Three packed sequences: a few rows each. None on some ranks.
        let one: Vec<i32> = (368..496).collect();
        let many: Vec<i32> = (100..130).chain(250..256).chain(500..512).collect();
        for src in [one, many, vec![5], Vec::new()] {
            let c = capture_splits(&src);
            assert_eq!((c[0], c[RANKS]), (0, src.len()));
            for p in 0..RANKS {
                assert!(src[c[p]..c[p + 1]].iter().all(|&r| r as usize / SLICE == p));
            }
        }
    }
}
