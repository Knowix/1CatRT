// SPDX-License-Identifier: Apache-2.0
// 1CatRT — `ONECAT_DSV41_LOCALCOPY=1` (default off), device side: local whole-KV copies of the conversations
// being decoded, on top of the DCP pool. Planning rules: `localcopy_plan.rs`.
//
// Per decode bucket a second CUDA graph is captured (`LOCAL_COPY_GRAPH_BASE`). It differs from the DCP graph
// in two places: each compressed-KV row is also written to the copy (every rank computes every row), and
// the attention reads the copy with dcp_size 1 (this rank's 16 heads over the whole KV) instead of
// exchanging Q and O/LSE. The indexer keeps its DCP collectives. All allocations exist before the KV pool
// is sized, and the pool also leaves room for the second graph set, so the peak VRAM does not rise.
//
// The result is NOT bit-identical to the DCP attention: one softmax over all shards rounds differently from
// four partial ones merged by LSE (the same difference as `ONECAT_DSV41_NODCP`).

use anyhow::{Result, bail, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatKvBlockTransferDesc,
    OnecatPagedLatentInt8WriteDesc, OnecatStream, Session,
};
use onecat_plan::SM70ExecutionPlan;
use tracing::info;

use crate::blocks::require_comm;
use crate::{LOCAL_COPY_GRAPH_BASE, LocalCopyGraphs, StepInput};

use super::DeepseekV41Rank;
use super::localcopy_plan::{
    CopyTable, Decision, FETCH_MAX_BLOCKS, FetchRound, LOCALCOPY_DEFAULT_MIB, LOCALCOPY_ENV,
    LOCALCOPY_MIB_ENV, LOCALCOPY_VERIFY_ENV, Planner, Row, fetch_rounds, graph_reserve,
    parse_switch,
};
use super::localkv_plan::{shadow_cap_blocks, shadow_slot_bytes};

struct Pending {
    fetch: Vec<(i32, i32)>,
    /// `(state slot, position)` per row.
    rows: Vec<(i32, i32)>,
}

/// Where the attention of a copy graph reads the compressed KV.
pub(super) struct CopyView {
    pub kv_i8: DevicePtr,
    pub scales: DevicePtr,
    pub block_table: DevicePtr,
    pub phys_dummy: i32,
}

struct Active {
    planner: Planner,
    table: CopyTable,
    stride: usize,
    cap_blocks: usize,
    /// Per compressed cache: `[cap_blocks + 1, comp_bs, 512]` INT8 and `[.., 8]` FP32.
    copy_i8: Vec<DeviceBuffer>,
    copy_sc: Vec<DeviceBuffer>,
    d_table: DeviceBuffer, // [max_batch, stride] INT32
    d_list: DeviceBuffer,  // [1 + dcp, FETCH_MAX_BLOCKS] INT32 block lists of one fetch round
    slot_bytes: usize,
    graph_reserve: u64,
    capturing: bool,
    pending: Option<Pending>,
    verify_every: u64,
    last_reason: Option<&'static str>,
    copy_steps: u64,
    dcp_steps: u64,
    fetched_blocks: u64,
    rank: usize,
}

/// `None` (the default) allocates nothing and changes nothing.
#[derive(Default)]
pub(super) struct LocalCopy(Option<Box<Active>>);

fn env_number(name: &str, default: u64) -> Result<u64> {
    match std::env::var(name) {
        Ok(v) => match v.trim().parse::<u64>() {
            Ok(n) => Ok(n),
            Err(_) => bail!("{name}={v:?}: expected a number"),
        },
        Err(_) => Ok(default),
    }
}

impl LocalCopy {
    /// Reads the switch and allocates the copy buffers (call before the prefix-ring and KV sizing).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init(
        sess: &Session,
        rank: usize,
        plan: &SM70ExecutionPlan,
        comp_cache_ratios: &[i32],
        dcp_size: usize,
        pp_size: usize,
        max_batch: usize,
        stride: usize,
        long_sets: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let raw = std::env::var(LOCALCOPY_ENV).ok();
        let Some(requested) = parse_switch(raw.as_deref()) else {
            bail!("{LOCALCOPY_ENV}={raw:?}: expected 0/off or 1/on");
        };
        if !super::nodcp::shadow_wanted(requested, dcp_size, rank, LOCALCOPY_ENV) {
            return Ok(Self(None));
        }
        let drafting = super::spec::SpecConfig::from_env()?.mode != super::spec::SpecMode::Off;
        if dcp_size != 4 || pp_size != 1 || comp_cache_ratios.is_empty() || drafting {
            bail!(
                "{LOCALCOPY_ENV}=1 needs dcp_size 4, one pipeline stage and drafting off \
                 (dcp_size {dcp_size}, pp_size {pp_size}, drafting {drafting})"
            );
        }
        ensure!(
            plan.enable_cudagraph,
            "{LOCALCOPY_ENV}=1 needs CUDA graphs: the copies are used by captured decode steps only"
        );
        let mib = env_number(LOCALCOPY_MIB_ENV, LOCALCOPY_DEFAULT_MIB as u64)? as usize;
        let slot_bytes =
            shadow_slot_bytes(comp_cache_ratios, plan.block_size as i32, plan.dsv41_kv);
        let cap_blocks = shadow_cap_blocks(mib, slot_bytes);
        ensure!(
            cap_blocks > 0,
            "{LOCALCOPY_MIB_ENV}={mib} holds no copy block ({slot_bytes} B per block)"
        );
        let [code_b, scale_b, ..] = plan.dsv41_kv.row_bytes();
        let (mut copy_i8, mut copy_sc) = (Vec::new(), Vec::new());
        for &r in comp_cache_ratios {
            let rows = (cap_blocks + 1) * comp_rows(plan.block_size as i32, r);
            copy_i8.push(sess.alloc_zeroed(rows * code_b, stream)?);
            copy_sc.push(sess.alloc_zeroed(rows * scale_b, stream)?);
        }
        let buckets = plan.graph_buckets.iter().filter(|&&b| b <= max_batch);
        Ok(Self(Some(Box::new(Active {
            // The virtual dummy id is known after the pool is sized (`finish_init`).
            planner: Planner::new(plan.block_size as i32, -1, cap_blocks),
            table: CopyTable::new(0, 0, -1),
            stride,
            cap_blocks,
            copy_i8,
            copy_sc,
            d_table: sess.alloc_zeroed(max_batch * stride * 4, stream)?,
            d_list: sess.alloc_zeroed((1 + dcp_size) * FETCH_MAX_BLOCKS * 4, stream)?,
            slot_bytes,
            graph_reserve: graph_reserve(buckets.count(), long_sets),
            capturing: false,
            pending: None,
            verify_every: env_number(LOCALCOPY_VERIFY_ENV, 0)?,
            last_reason: None,
            copy_steps: 0,
            dcp_steps: 0,
            fetched_blocks: 0,
            rank,
        }))))
    }

    /// Bytes the KV sizing must leave free for the second graph set.
    pub(super) fn graph_reserve_bytes(&self) -> u64 {
        self.0.as_ref().map_or(0, |a| a.graph_reserve)
    }

    /// After the KV sizing: the pool's dummy id, the empty table, and the pool line.
    pub(super) fn finish_init(
        &mut self,
        block_size: i32,
        virtual_dummy: i32,
        max_batch: usize,
        usable_kv_blocks: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(a) = self.0.as_deref_mut() else {
            return Ok(());
        };
        ensure!(
            a.cap_blocks as i64 <= i64::from(virtual_dummy),
            "{LOCALCOPY_ENV}=1: {} copy blocks reach the virtual dummy block id {virtual_dummy}",
            a.cap_blocks
        );
        a.planner = Planner::new(block_size, virtual_dummy, a.cap_blocks);
        a.table = CopyTable::new(max_batch, a.stride, virtual_dummy);
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&a.d_table), &a.table.h, stream)?;
        info!(
            rank = a.rank,
            copy_blocks = a.cap_blocks,
            copy_tokens = a.cap_blocks * block_size.max(1) as usize,
            copy_mib = ((a.cap_blocks + 1) * a.slot_bytes) >> 20,
            graph_reserve_mib = a.graph_reserve >> 20,
            kv_tokens = usable_kv_blocks * block_size.max(1) as usize,
            verify_every = a.verify_every,
            "DeepSeek-V4.1 local KV copies for active decode requests ({LOCALCOPY_ENV}); not bit-identical to DCP"
        );
        Ok(())
    }

    pub(super) fn is_on(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn release(&mut self, slots: &[i32]) {
        if let Some(a) = self.0.as_deref_mut() {
            a.planner.release(slots);
        }
    }

    /// Pool blocks were refilled from host RAM (`host_park.rs`) under ids that a copy may still track for
    /// another conversation: every copy is dropped and fetched again from the pool.
    pub(super) fn pool_refilled(&mut self) {
        if let Some(a) = self.0.as_deref_mut() {
            a.pending = None;
            a.planner.reset();
        }
    }

    /// A step that runs without the copies (prefill, eager decode): its positions leave the copies.
    pub(super) fn note_step(&mut self, input: &StepInput) {
        let Some(a) = self.0.as_deref_mut() else {
            return;
        };
        a.forget_unlaunched();
        let stride = input.max_blocks_per_seq.max(0) as usize;
        for i in 0..input.num_seqs.max(0) as usize {
            let (Some(&q0), Some(&q1)) = (
                input.query_start_loc.get(i),
                input.query_start_loc.get(i + 1),
            ) else {
                continue;
            };
            let (Some(pos), Some(row)) = (
                input.positions.get(q0.max(0) as usize..q1.max(0) as usize),
                input.block_table.get(i * stride..(i + 1) * stride),
            ) else {
                continue;
            };
            if let (Some(&lo), Some(&hi)) = (pos.iter().min(), pos.iter().max()) {
                a.planner.note_write(row, lo, hi - lo + 1);
            }
        }
    }

    /// Host-side plan of a decode-graph step (called by every `prepare_graph_replay`).
    pub(super) fn plan_step(&mut self, input: &StepInput, block_size: i32) {
        let Some(a) = self.0.as_deref_mut() else {
            return;
        };
        let stride = input.max_blocks_per_seq.max(0) as usize;
        let rows: Vec<Row<'_>> = (0..input.num_seqs.max(0) as usize)
            .filter_map(|i| {
                let pos = *input.positions.get(i)?;
                let row = input.block_table.get(i * stride..(i + 1) * stride)?;
                Some(Row {
                    state_slot: *input.state_slots.get(i)?,
                    pos,
                    blocks: row.get(..(pos.max(0) / block_size.max(1)) as usize + 1)?,
                })
            })
            .collect();
        if rows.len() != input.num_seqs.max(0) as usize {
            // Cannot happen with the scheduler's tables; if it does, the DCP step must still be noted.
            self.note_step(input);
            return;
        }
        a.forget_unlaunched();
        let reason = match a.planner.plan(&rows) {
            Decision::Copy { fetch } => {
                a.copy_steps += 1;
                a.fetched_blocks += fetch.len() as u64;
                if a.rank == 0 && !fetch.is_empty() {
                    info!(
                        blocks = fetch.len(),
                        rows = rows.len(),
                        copy_steps = a.copy_steps,
                        "local KV copy: fetch from the pool"
                    );
                }
                let rows = rows.iter().map(|r| (r.state_slot, r.pos)).collect();
                a.pending = Some(Pending { fetch, rows });
                None
            }
            Decision::Dcp { reason } => {
                a.dcp_steps += 1;
                Some(reason)
            }
        };
        if a.rank == 0 && reason != a.last_reason {
            info!(
                on = reason.is_none(),
                reason = reason.unwrap_or("-"),
                rows = input.num_seqs,
                copy_steps = a.copy_steps,
                dcp_steps = a.dcp_steps,
                "local KV copy: decode path changed"
            );
        }
        a.last_reason = reason;
    }

    /// The copy the attention reads, while a copy graph is being captured; `None` = today's path.
    pub(super) fn view(&self, cache_slot: Option<usize>) -> Option<CopyView> {
        let a = self.0.as_deref().filter(|a| a.capturing)?;
        let cs = cache_slot?;
        Some(CopyView {
            kv_i8: DevicePtr::from_buf(a.copy_i8.get(cs)?),
            scales: DevicePtr::from_buf(a.copy_sc.get(cs)?),
            block_table: DevicePtr::from_buf(&a.d_table),
            phys_dummy: a.cap_blocks as i32,
        })
    }

    /// Before a capture: the first `rows` table rows point at the dummy block, so that the warm-up forward
    /// cannot write into the copy of a live conversation.
    pub(super) fn prepare_capture(&mut self, rows: usize, stream: OnecatStream) -> Result<()> {
        match self.0.as_deref_mut().filter(|a| a.capturing) {
            Some(a) => a.upload_rows((0..rows).map(|i| (i, Vec::new())), stream),
            None => Ok(()),
        }
    }
}

impl Active {
    /// A planned step that never reached its launch (an error in between) left the copies without its
    /// rows: start over from the pool.
    fn forget_unlaunched(&mut self) {
        if self.pending.take().is_some() {
            self.planner.reset();
        }
    }

    fn upload_rows(
        &mut self,
        rows: impl Iterator<Item = (usize, Vec<i32>)>,
        stream: OnecatStream,
    ) -> Result<()> {
        for (i, copy) in rows {
            if let Some(r) = self.table.set_row(i, &copy) {
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf_offset(&self.d_table, r.start * 4),
                    &self.table.h[r],
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        if self.rank == 0 {
            info!(
                copy_steps = self.copy_steps,
                dcp_steps = self.dcp_steps,
                fetched_blocks = self.fetched_blocks,
                "local KV copy: totals"
            );
        }
    }
}

fn comp_rows(block_size: i32, ratio: i32) -> usize {
    (block_size / ratio.max(1)).max(1) as usize
}

impl LocalCopyGraphs for DeepseekV41Rank {
    fn set_capturing(&mut self, on: bool) {
        if let Some(a) = self.localcopy.0.as_deref_mut() {
            a.capturing = on;
        }
    }

    fn capturing(&self) -> bool {
        self.localcopy.0.as_deref().is_some_and(|a| a.capturing)
    }

    /// The step was planned in `prepare_graph_replay`: bring the copies and the table up to date and
    /// launch the copy graph, or launch today's graph.
    fn launch_key(
        &mut self,
        comm: Option<&Comm>,
        key: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let Some(a) = self.localcopy.0.as_deref_mut() else {
            return Ok(key);
        };
        let Some(p) = a.pending.take() else {
            return Ok(key);
        };
        let live = p.rows.iter().enumerate().map(|(i, &(slot, _))| {
            let t = a.planner.track(slot);
            (i, t.map_or_else(Vec::new, |t| t.copy.clone()))
        });
        // Rows of the bucket without a request keep the dummy block.
        let bucket = key % LOCAL_COPY_BUCKET_MOD;
        let rows: Vec<(usize, Vec<i32>)> = live
            .chain((p.rows.len()..bucket).map(|i| (i, Vec::new())))
            .collect();
        a.upload_rows(rows.into_iter(), stream)?;
        let check = (a.verify_every > 0 && a.copy_steps.is_multiple_of(a.verify_every))
            .then(|| (a.copy_steps, a.planner.settled_pairs(&p.rows)));
        for round in fetch_rounds(&p.fetch, self.dcp_size) {
            self.localcopy_round(comm, &round, None, stream)?;
        }
        if let Some((step, pairs)) = check {
            let mut bad = 0usize;
            for round in fetch_rounds(&pairs, self.dcp_size) {
                self.localcopy_round(comm, &round, Some(&mut bad), stream)?;
            }
            info!(
                rank = self.rank,
                copy_step = step,
                blocks = pairs.len(),
                blocks_wrong = bad,
                "local KV copy verify"
            );
        }
        Ok(LOCAL_COPY_GRAPH_BASE | key)
    }
}

/// Decode-graph keys keep the batch bucket in their low 16 bits (every other decode set uses a base).
const LOCAL_COPY_BUCKET_MOD: usize = 0x10000;

impl DeepseekV41Rank {
    /// One all_gather over the flat path: every rank packs its pool blocks of the round, then all four
    /// slices are written into the copy (`wrong == None`) or compared with it.
    fn localcopy_round(
        &self,
        comm: Option<&Comm>,
        round: &FetchRound,
        wrong: Option<&mut usize>,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(a) = self.localcopy.0.as_deref() else {
            return Ok(());
        };
        let dcp = round.per_rank.len();
        let slice = round.slice_blocks * a.slot_bytes;
        // Workspace layout: [own slice][dcp received slices][dcp slices read back from the copy].
        let ws = DeviceMutPtr::from_buf(&self.d_workspace);
        let need = slice * (1 + 2 * dcp);
        ensure!(
            need <= self.d_workspace.len() && dcp == self.dcp_size,
            "local KV copy: a fetch round needs {need} B, the workspace has {} B",
            self.d_workspace.len()
        );
        let own: Vec<i32> = round.per_rank[self.dcp_rank].iter().map(|p| p.0).collect();
        let pool = (&self.comp_kv_i8[..], &self.comp_kv_scales[..]);
        let copies = (&a.copy_i8[..], &a.copy_sc[..]);
        self.localcopy_blocks(pool, &own, 0, ws, false, stream)?;
        ops_comm::all_gather(
            require_comm(comm, "local KV copy: fetch all_gather")?,
            DevicePtr::from_buf(&self.d_workspace),
            ws.byte_add(slice),
            slice,
            OnecatDtype::ONECAT_DTYPE_UINT8,
            stream,
        )?;
        let verify = wrong.is_some();
        for (r, pairs) in round.per_rank.iter().enumerate() {
            let list: Vec<i32> = pairs.iter().map(|p| p.1).collect();
            let at = if verify { 1 + dcp + r } else { 1 + r };
            self.localcopy_blocks(
                copies,
                &list,
                1 + r,
                ws.byte_add(slice * at),
                !verify,
                stream,
            )?;
        }
        if let Some(wrong) = wrong {
            let mut got = vec![0u8; 2 * dcp * slice];
            let src = DevicePtr::from_buf_offset(&self.d_workspace, slice);
            ops_mem::memcpy_d2h_slice_async(&mut got, src, stream)?;
            ops_mem::stream_sync(stream)?;
            for (r, pairs) in round.per_rank.iter().enumerate() {
                let n = pairs.len() * a.slot_bytes;
                let (x, y) = (r * slice, (dcp + r) * slice);
                if got[x..x + n] != got[y..y + n] {
                    *wrong += pairs.len();
                }
            }
        }
        Ok(())
    }

    /// Copies the listed blocks of every compressed cache between their paged buffers and one packed slice.
    fn localcopy_blocks(
        &self,
        (kv, scales): (&[DeviceBuffer], &[DeviceBuffer]),
        list: &[i32],
        list_row: usize,
        packed: DeviceMutPtr,
        scatter: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(a) = self.localcopy.0.as_deref().filter(|_| !list.is_empty()) else {
            return Ok(());
        };
        let list_off = list_row * FETCH_MAX_BLOCKS * 4;
        ops_mem::memcpy_h2d_slice_async(
            DeviceMutPtr::from_buf_offset(&a.d_list, list_off),
            list,
            stream,
        )?;
        let [code_b, scale_b, ..] = self.kv_fmt.row_bytes();
        let mut off = 0usize;
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let rows = comp_rows(self.block_size, ratio);
            for (buf, row_bytes) in [(&kv[i], code_b), (&scales[i], scale_b)] {
                ops_mla::kv_block_transfer_bytes(
                    &OnecatKvBlockTransferDesc {
                        cache_bytes: buf.as_mut_ptr(),
                        linear_bytes: packed.byte_add(off).as_mut_ptr(),
                        phys_blocks: DevicePtr::from_buf_offset(&a.d_list, list_off)
                            .as_typed_ptr::<i32>(),
                        num_blocks: list.len() as i32,
                        bytes_per_block: (rows * row_bytes) as i32,
                        is_scatter: i32::from(scatter),
                    },
                    stream,
                )?;
                off += list.len() * rows * row_bytes;
            }
        }
        Ok(())
    }

    /// Copy graph, source layers: the whole row set of the step also goes into the copy (dcp_size 1).
    pub(super) fn localcopy_write(
        &self,
        cache_slot: usize,
        ratio: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(v), Some(a)) = (
            self.localcopy.view(Some(cache_slot)),
            self.localcopy.0.as_deref(),
        ) else {
            return Ok(());
        };
        ensure!(
            max_blocks_per_seq as usize == a.stride,
            "local KV copy: table stride {} in the graph, {} in the buffer",
            max_blocks_per_seq,
            a.stride
        );
        ops_mla::attn_paged_latent_write_int8(
            &OnecatPagedLatentInt8WriteDesc {
                src_fp16: self.d_comp_latent.as_ptr(),
                kv_cache_i8: a.copy_i8[cache_slot].as_mut_ptr(),
                kv_scales_fp32: DeviceMutPtr::from_buf(&a.copy_sc[cache_slot])
                    .as_typed_mut_ptr::<f32>(),
                block_table: v.block_table.as_typed_ptr::<i32>(),
                token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                    .as_typed_ptr::<i32>(),
                positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                num_tokens,
                max_blocks_per_seq,
                block_size: self.block_size,
                ratio,
                dim: 512,
                dcp_size: 1,
                dcp_rank: 0,
                virtual_dummy_block: self.dummy_kv_block,
                phys_dummy_block: v.phys_dummy,
                kv_format: self.kv_fmt.latent_kernel_format(),
            },
            stream,
        )
    }
}
