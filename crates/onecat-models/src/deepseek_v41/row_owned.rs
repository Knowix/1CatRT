// SPDX-License-Identifier: Apache-2.0
// 1CatRT — row-owned residual (opt-in, default OFF): `ONECAT_DSV41_ROW_OWNED=1`.
//
// Without it every rank all-reduces each block output and then runs the same mHC update on all rows. With it, on a
// prefill step of 400 to 512 rows of one sequence over TP4, the rows are dealt out in groups of 16: group g belongs to
// rank g % 4. A rank sums only its own rows (same add order as the all-reduce), runs the mHC update on them, and the ranks
// then exchange the FP16 `d_block_in` that the update wrote.
//
// Where the rows are. Attention and the experts read and write rows in step order, as always. The rank's own rows lie packed
// at the start of a buffer, group g as group g / 4. That holds from the first sum of a step on for `d_hidden_fp32`, pre,
// post and comb. The packed block output and the packed new `d_block_in` use the two block-output buffers in turn
// (`residual_buffers`): one is always free, because the attention output has been summed before the experts write theirs.
//
// Why the bits stay the same:
// - an element's sum never reads another element, and the rank order 0..3 is kept (nvlink_row_owned.cuh);
// - every rank runs the update on 128 rows, so on the same kernel path as a full step (128 rows or more);
// - those kernels work in groups of 16, 8 or 1 rows, and a group of 16 stays together at a multiple of 16;
// - a rank always updates 128 rows, also when it owns fewer (400 rows: 112 or 96). Nobody reads the rest.
//
// `ONECAT_DSV41_ROW_TAIL=1` (default OFF): of layer L's output only the last rows of the step are read again near a prompt's
// end (`prompt_rows_read`), so both sums and both exchanges of the layer take only those (`RowSplit::read_of`). The groups
// before them keep the last `d_block_in` that was exchanged. It is a normal value and the same on every rank, so the experts
// pick the same rows everywhere. Only an exchange writes `d_block_in`; the rank's packed rows before the range hold leftovers.
//
// The drafter capture lists the last 128 rows of a step. More than 127 rows before the next state some of them are stale, and
// none is read there: the drafter reads the 128 positions before its anchor (`mla_dspark_engram.cu`, `mla_dspark_generic.cuh`),
// and it drafts only from the prompt end on. Such a step captures and commits nothing (`RowSplit::capture_is_exact`).
//
// Not with decode context parallelism (DCP): no test covers it, so the switch refuses to arm.
//
// Anything new that reads the residual state must handle `held` (see `forward_prepared_layer_range`).

use std::ops::Range;

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::spec as ops_spec;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatHcCollapseExpandDesc,
    OnecatStream,
};

use super::DeepseekV41Rank;
use super::engram::{EngramGpuWeights, engram_gate};
use super::engram_full::engram_full_slot;
use super::prompt_skip::{prompt_cut_reach, prompt_row_tail, prompt_rows_read};
use super::types::DSV41_RMS_EPS;
use crate::GraphCaptureDims;
use crate::blocks::require_comm;

const RANKS: usize = 4;
/// Rows a rank updates.
const SLICE: usize = 128;
/// Rows dealt out together: the launch group of the mHC kernels (`hc_transition_fp32`, `hc_mixes_split80_fp32`) and of
/// the transports (`kRoGroupRows`).
const GROUP: usize = 16;
/// First and last layer whose input the drafter capture reads.
const AUX_FIRST: usize = 37;
const AUX_LAST: usize = 39;

/// A step whose residual update is split, as one rank sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct RowSplit {
    rank: usize,
    /// Rows of the step.
    rows: usize,
    /// `(keep, gap)` of [`prompt_rows_read`] when the step leaves rows out (`ONECAT_DSV41_ROW_TAIL`).
    tail: Option<(usize, usize)>,
}

impl RowSplit {
    /// The rows of layer `layer`'s output that anything reads.
    fn read_of(self, layer: usize) -> Range<usize> {
        let n = self.tail.map_or(self.rows, |(keep, gap)| {
            prompt_rows_read(layer, keep, gap, self.rows, GROUP)
        });
        self.rows - n..self.rows
    }

    /// Whether the last `count` rows of the step are exact at the input of every layer the drafter capture reads. Rows that
    /// `read_of` adds to fill a group do not count.
    fn capture_is_exact(self, count: usize) -> bool {
        self.tail.is_none_or(|(keep, gap)| {
            count.saturating_add(gap) <= prompt_cut_reach(AUX_LAST - 1, keep)
        })
    }
}

/// Why this rank cannot run the switch, `None` = it can. `ready`: one TP4 group over host-mapped memory.
fn refusal(ready: bool, tp_size: usize, hc_count: i32, dcp_size: usize) -> Option<&'static str> {
    if !ready || tp_size != RANKS || hc_count != 4 {
        return Some("needs one TP4 group over host-mapped memory (flat path)");
    }
    (dcp_size != 1).then_some(
        "does not run with decode context parallelism: set ONECAT_DSV41_NODCP=1 or leave it off",
    )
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
pub fn splits(rows: usize, max_step_rows: usize) -> bool {
    rows > (RANKS - 1) * SLICE
        && rows <= RANKS * SLICE
        && rows.is_multiple_of(GROUP)
        && max_step_rows >= RANKS * SLICE
}

/// Step group of a rank's packed group `i`.
fn step_group(rank: usize, i: usize) -> usize {
    RANKS * i + rank
}

/// The rows a drafter capture lists, when they are whole groups in a row.
fn capture_rows(src: &[i32]) -> Option<Range<usize>> {
    let first = usize::try_from(*src.first()?).ok()?;
    let whole = first.is_multiple_of(GROUP) && src.len().is_multiple_of(GROUP);
    let rising = src
        .iter()
        .enumerate()
        .all(|(i, &r)| r as usize == first + i);
    (whole && rising).then_some(first..first + src.len())
}

/// Copies the rows of `owner` from step order in `src` to packed in `dst`, 128 rows. `src` may be `dst`: packed group i
/// comes from group 4 i + owner, so rising copies never overwrite a group that is still to be read.
fn pack_rows(
    src: DevicePtr,
    dst: DeviceMutPtr,
    row_bytes: usize,
    owner: usize,
    stream: OnecatStream,
) -> Result<()> {
    let bytes = GROUP * row_bytes;
    for i in 0..SLICE / GROUP {
        let (from, to) = (
            src.byte_add(step_group(owner, i) * bytes),
            dst.byte_add(i * bytes),
        );
        if from.as_u64() != to.as_u64() {
            ops_mem::memcpy_d2d_async(to, from, bytes, stream)?;
        }
    }
    Ok(())
}

impl DeepseekV41Rank {
    /// The split when this step has one, else `None`. The first call checks the communicator and loads the kernels,
    /// before any collective of the run is in flight.
    pub(super) fn row_owned_step(
        &mut self,
        comm: Option<&Comm>,
        dims: &GraphCaptureDims,
        full_range: bool,
        logit_token_indices: Option<&[i32]>,
    ) -> Result<Option<RowSplit>> {
        if !self.row_owned.on {
            return Ok(None);
        }
        if !self.row_owned.armed {
            let ready = match comm {
                Some(c) => c.world_size() == RANKS as i32 && ops_comm::row_owned_ready(c)?,
                None => false,
            };
            if let Some(why) = refusal(ready, self.tp_size, self.hc_count, self.dcp_size) {
                bail!("ONECAT_DSV41_ROW_OWNED=1 {why}");
            }
            self.row_owned.armed = true;
            if self.rank == 0 {
                tracing::info!(
                    slice = SLICE,
                    max_step_rows = self.step_io.max_step_tokens,
                    row_tail = prompt_row_tail(),
                    "DeepSeek-V4.1 row-owned residual armed (ONECAT_DSV41_ROW_OWNED)"
                );
            }
        }
        let rows = dims.num_tokens as usize;
        let capture_fits = self.dspark.as_ref().is_none_or(|d| {
            let n = d.aux_capture_count.max(0) as usize;
            n == 0 || (!d.aux_capture_direct && capture_rows(&d.h_aux_src_idx[..n]).is_some())
        });
        if !full_range
            || dims.num_seqs != 1
            || !splits(rows, self.step_io.max_step_tokens)
            || !self.step_image_runs.is_empty()
            || !capture_fits
        {
            return Ok(None);
        }
        let mut split = RowSplit {
            rank: self.rank,
            rows,
            tail: self.prompt_skip.row_tail(),
        };
        // Logits of any other row than the last ones: exchange everything.
        let read = split.read_of(self.layers.len() - 1);
        let logits_read =
            logit_token_indices.is_some_and(|l| l.iter().all(|&r| read.contains(&(r as usize))));
        if !logits_read {
            split.tail = None;
        }
        let captured = self.dspark.as_ref().map_or(0, |d| d.aux_capture_count);
        let captured = usize::try_from(captured).unwrap_or(0);
        let drop_capture = captured > 0 && !split.capture_is_exact(captured);
        if drop_capture {
            self.spec_drop_prefill_capture();
        }
        // Evidence: one rank-0 line per step that takes the path. `left_out`: rows not exchanged, summed over all layers.
        if self.rank == 0 {
            let left_out: usize = (0..self.layers.len()).map(|l| split.read_of(l).start).sum();
            let gap = split.tail.map(|t| t.1);
            tracing::info!(
                rows,
                slice = SLICE,
                ?gap,
                left_out,
                drop_capture,
                "row-owned residual step"
            );
        }
        Ok(Some(split))
    }

    /// Rows the mHC update runs on.
    #[inline]
    pub(super) fn update_rows(held: Option<RowSplit>, num_tokens: i32) -> i32 {
        held.map_or(num_tokens, |_| SLICE as i32)
    }

    /// `(block output, new block input)` of the residual update after attention (`moe` false) or the experts. On a
    /// split step both are packed and lie in the block-output buffers; the second then goes through
    /// [`Self::exchange_rows`] into `d_block_in`.
    pub(super) fn residual_buffers(
        &self,
        held: Option<RowSplit>,
        moe: bool,
    ) -> (&DeviceBuffer, &DeviceBuffer) {
        let (attn, experts) = (&self.d_block_out_fp16, &self.d_block_out_fp32);
        match (held.is_some(), moe) {
            (false, false) => (attn, &self.d_block_in),
            (false, true) => (experts, &self.d_block_in),
            (true, false) => (experts, attn),
            (true, true) => (attn, experts),
        }
    }

    /// Sums this rank's rows of layer `layer`'s block output (attention FP16, or experts FP32) over the ranks, packed, into
    /// the first of [`Self::residual_buffers`].
    pub(super) fn sum_owned_rows(
        &self,
        comm: Option<&Comm>,
        split: RowSplit,
        layer: usize,
        moe: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let (rows, elem, dtype) = if moe {
            (&self.d_block_out_fp32, 4, OnecatDtype::ONECAT_DTYPE_FP32)
        } else {
            (&self.d_block_out_fp16, 2, OnecatDtype::ONECAT_DTYPE_FP16)
        };
        let (read, h) = (split.read_of(layer), self.hidden_size as usize);
        ops_comm::reduce_scatter_rows(
            require_comm(comm, "row-owned block sum")?,
            DevicePtr::from_buf_offset(rows, read.start * h * elem),
            DeviceMutPtr::from_buf(self.residual_buffers(Some(split), moe).0),
            &read,
            h,
            dtype,
            stream,
        )
    }

    /// Packs this rank's rows of the residual state, once per step after the first sum. `d_pre_a` is not read before
    /// the next update writes it.
    pub(super) fn pack_residual(&self, split: RowSplit, stream: OnecatStream) -> Result<()> {
        let hidden_row = (self.hc_count as usize) * (self.hidden_size as usize) * 4;
        for (buf, row_bytes) in [
            (&self.d_hidden_fp32, hidden_row),
            (&self.d_pre_b, 4 * 4),
            (&self.d_post_fp32, 4 * 4),
            (&self.d_comb_fp32, 16 * 4),
        ] {
            let (src, dst) = (DevicePtr::from_buf(buf), DeviceMutPtr::from_buf(buf));
            pack_rows(src, dst, row_bytes, split.rank, stream)?;
        }
        Ok(())
    }

    /// Fills the FP16 rows `rows` of every rank from the packed rows each of them wrote after layer `layer`'s block sum.
    pub(super) fn exchange_rows(
        &self,
        comm: Option<&Comm>,
        split: RowSplit,
        layer: usize,
        packed: &DeviceBuffer,
        rows: &DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        let (read, row_bytes) = (split.read_of(layer), (self.hidden_size as usize) * 2);
        ops_comm::all_gather_rows(
            require_comm(comm, "row-owned exchange")?,
            DevicePtr::from_buf(packed),
            DeviceMutPtr::from_buf_offset(rows, read.start * row_bytes),
            &read,
            row_bytes,
            stream,
        )
    }

    /// Delayed collapse of layer `layer`'s output with `d_pre_a` and RMSNorm into the FP16 rows `out`; on a split step
    /// packed first, then exchanged.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn collapse_into(
        &self,
        comm: Option<&Comm>,
        held: Option<RowSplit>,
        layer: usize,
        norm_w: DevicePtr,
        out: &DeviceBuffer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let to = held.map_or(out, |_| &self.d_block_out_fp32);
        ops_mhc::hc_collapse_norm_fp16(
            &OnecatHcCollapseExpandDesc {
                hidden_fp32: DevicePtr::from_buf(&self.d_hidden_fp32).as_typed_ptr::<f32>(),
                pre_fp32: DevicePtr::from_buf(&self.d_pre_a).as_typed_ptr::<f32>(),
                norm_w_fp16: norm_w.as_ptr(),
                out_fp16: to.as_mut_ptr(),
                num_tokens: Self::update_rows(held, num_tokens),
                hidden_size: self.hidden_size,
                eps: DSV41_RMS_EPS,
                ..Default::default()
            },
            stream,
        )?;
        match held {
            Some(split) => self.exchange_rows(comm, split, layer, to, out, stream),
            None => Ok(()),
        }
    }

    /// Engram gate on this rank's rows: the four column parts of those rows come from an all-to-all (or, with
    /// `ONECAT_DSV41_ENGRAM_FULL`, from this card), then the usual gate kernel.
    pub(super) fn engram_gate_own_rows(
        &self,
        comm: Option<&Comm>,
        engram: &EngramGpuWeights,
        full_on: bool,
        split: RowSplit,
        stream: OnecatStream,
    ) -> Result<()> {
        let cols = engram.local_cols as usize;
        let (row_bytes, part) = (cols * 2, SLICE * cols * 2);
        // Free here: the update has consumed the block output of the layer below.
        let send = &self.d_block_out_fp32;
        let gathered = &self.d_engram_gathered;
        ensure!(
            gathered.len() >= RANKS * part && send.len() >= RANKS * part,
            "row-owned Engram: gather buffer {} or send buffer {} bytes is too small",
            gathered.len(),
            send.len()
        );
        let local = DevicePtr::from_buf(&self.d_engram_local);
        for p in 0..RANKS {
            if full_on {
                let src = if p == split.rank {
                    local
                } else {
                    engram_full_slot(&self.d_engram_full, p, RANKS, cols).as_const()
                };
                let dst = DeviceMutPtr::from_buf_offset(gathered, p * part);
                pack_rows(src, dst, row_bytes, split.rank, stream)?;
            } else {
                let dst = DeviceMutPtr::from_buf_offset(send, p * part);
                pack_rows(local, dst, row_bytes, p, stream)?;
            }
        }
        if !full_on {
            ops_comm::all_to_all(
                require_comm(comm, "row-owned Engram exchange")?,
                DevicePtr::from_buf(send),
                DeviceMutPtr::from_buf(gathered),
                SLICE * cols,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        engram_gate(
            engram,
            DevicePtr::from_buf(gathered),
            DeviceMutPtr::from_buf(&self.d_hidden_fp32),
            SLICE as i32,
            self.hidden_size,
            self.tp_size,
            stream,
        )
    }

    /// Drafter capture of layer `layer_id`'s input (layers 37, 38, 39). With `held`, each rank captures the listed groups
    /// it owns into their place, and the ranks exchange them after the last of the three. A step that stops at 37 or 38
    /// leaves the buffer partly written, as without the switch; nobody reads it then.
    pub(super) fn capture_dspark_aux(
        &self,
        comm: Option<&Comm>,
        layer_id: usize,
        held: Option<RowSplit>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(dspark) = &self.dspark else {
            return Ok(());
        };
        let count = dspark.aux_capture_count;
        if count <= 0 {
            return Ok(());
        }
        let slot = (layer_id - AUX_FIRST) as i32;
        let hidden = DevicePtr::from_buf(&self.d_hidden_fp32);
        let cat = DeviceMutPtr::from_buf(&dspark.d_aux_cat);
        let Some(split) = held else {
            let src_idx = if dspark.aux_capture_direct {
                DevicePtr::null()
            } else {
                DevicePtr::from_buf(&dspark.d_aux_src_idx)
            };
            let h = self.hidden_size;
            return ops_spec::tensor_aux_capture_fp16(hidden, src_idx, cat, count, slot, h, stream);
        };
        let rows = capture_rows(&dspark.h_aux_src_idx[..count as usize]);
        let rows = rows.ok_or_else(|| anyhow::anyhow!("row-owned capture: list changed"))?;
        let h = self.hidden_size as usize;
        let hidden_group = GROUP * (self.hc_count as usize) * h * 4;
        let cat_row = (AUX_LAST - AUX_FIRST + 1) * h * 2;
        let packed = &self.d_block_out_fp32; // free here, as for the Engram gate
        for i in 0..SLICE / GROUP {
            let first = step_group(split.rank, i) * GROUP;
            if !rows.contains(&first) {
                continue;
            }
            let place = cat.byte_add((first - rows.start) * cat_row);
            ops_spec::tensor_aux_capture_fp16(
                hidden.byte_add(i * hidden_group),
                DevicePtr::null(),
                place,
                GROUP as i32,
                slot,
                self.hidden_size,
                stream,
            )?;
            if layer_id == AUX_LAST {
                let to = DeviceMutPtr::from_buf_offset(packed, i * GROUP * cat_row);
                ops_mem::memcpy_d2d_async(to, place.as_const(), GROUP * cat_row, stream)?;
            }
        }
        if layer_id == AUX_LAST {
            let comm = require_comm(comm, "row-owned capture exchange")?;
            let from = DevicePtr::from_buf(packed);
            ops_comm::all_gather_rows(comm, from, cat, &rows, cat_row, stream)?;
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
    fn splits_only_steps_that_give_every_rank_most_of_a_slice() {
        let hit: Vec<usize> = (0..=2048).filter(|&r| splits(r, 512)).collect();
        assert_eq!(hit, [400, 416, 432, 448, 464, 480, 496, 512]);
        assert!(!splits(512, 511), "all slices must fit the step buffers");
        assert!(splits(512, 2048));
    }

    #[test]
    fn groups_are_dealt_out_once_and_packing_in_place_keeps_them() {
        let mut seen = [0; RANKS * SLICE / GROUP];
        for rank in 0..RANKS {
            let mut buf: Vec<usize> = (0..RANKS * SLICE / GROUP).collect();
            for i in 0..SLICE / GROUP {
                seen[step_group(rank, i)] += 1;
                buf[i] = buf[step_group(rank, i)];
            }
            for (i, &g) in buf[..SLICE / GROUP].iter().enumerate() {
                assert_eq!(g, step_group(rank, i), "rank {rank}");
            }
        }
        assert!(seen.iter().all(|&n| n == 1));
    }

    #[test]
    fn a_split_without_a_gap_takes_all_rows_and_with_one_the_last_groups() {
        let mut s = RowSplit {
            rank: 1,
            rows: 496,
            tail: None,
        };
        assert!((0..40).all(|l| s.read_of(l) == (0..496)));
        s.tail = Some((2_668, 0));
        assert!((0..=36).all(|l| s.read_of(l) == (0..496)));
        assert_eq!([37, 38, 39].map(|l| s.read_of(l).len()), [384, 256, 128]);
        // The first chunk of 2,048 tokens: 1,520 rows before the snapshot at 2,032, stops at layer 29.
        s = RowSplit {
            rank: 0,
            rows: 512,
            tail: Some((2_668, 1_520)),
        };
        let n = [24, 25, 26, 27, 28].map(|l| s.read_of(l).len());
        assert_eq!(n, [512, 400, 272, 144, 16]);
        assert_eq!(s.read_of(39).len(), GROUP, "never empty");
    }

    #[test]
    fn decode_context_parallelism_is_refused() {
        assert_eq!(refusal(true, 4, 4, 1), None);
        for dcp in [0, 2, 4] {
            let why = refusal(true, 4, 4, dcp).expect("DCP must be refused");
            assert!(why.contains("decode context parallelism"), "{why}");
        }
        for (ready, tp, hc) in [(false, 4, 4), (true, 2, 4), (true, 8, 4), (true, 4, 1)] {
            assert!(refusal(ready, tp, hc, 1).is_some_and(|w| w.contains("TP4")));
        }
    }

    /// CHECKPOINT-34 G-1. Rows are named by their distance to the next state S: the step's last row lies `gap + 1` before it.
    /// Layer L's output is exact for the last `reach(L)` rows before S, the drafter reads the last 128 before its anchor.
    #[test]
    fn a_capture_is_kept_only_when_all_its_rows_are_exact() {
        let (keep, window) = (2_668, SLICE);
        let exact = 255; // at layer 39's input: the row before S and the two times 127 rows below it
        let mut dropped = 0;
        for gap in 0..=2 * exact {
            for count in [16, 64, window] {
                let s = RowSplit {
                    rank: 0,
                    rows: 512,
                    tail: Some((keep, gap)),
                };
                let farthest = gap + count;
                assert_eq!(s.capture_is_exact(count), farthest <= exact);
                if s.capture_is_exact(count) {
                    let read = s.read_of(AUX_LAST - 1);
                    assert!(read.start <= 512 - count, "captured row not exchanged");
                } else {
                    dropped += 1;
                    assert!(
                        gap >= window,
                        "gap {gap}: a row the drafter reads was dropped"
                    );
                }
            }
        }
        assert!(dropped > 0);
        let all = RowSplit {
            rank: 0,
            rows: 512,
            tail: None,
        };
        assert!(
            all.capture_is_exact(window),
            "without a gap every row is exact"
        );
    }

    #[test]
    fn only_whole_groups_in_a_row_are_captured() {
        let list = |r: std::ops::Range<i32>| r.collect::<Vec<i32>>();
        assert_eq!(capture_rows(&list(368..496)), Some(368..496));
        assert_eq!(capture_rows(&list(0..16)), Some(0..16));
        for bad in [list(367..495), list(368..495), Vec::new(), vec![-1; 16]] {
            assert_eq!(capture_rows(&bad), None);
        }
        let mut two_runs = list(0..16);
        two_runs.extend(32..48);
        assert_eq!(capture_rows(&two_runs), None);
    }
}
