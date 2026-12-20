// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 prefill "local KV" (W13 lever 3): shadow buffers, step bookkeeping,
// shadow writes and the DCP attention over four emulated shards. Planning rules: `localkv_plan.rs`.
//
// Bit identity by construction: every launch below is today's launch with the same shapes (rows per
// piece, 4 head groups, dcp_size 4, workspace) on byte-identical inputs. Only the compressed-cache
// pointer, the block-table entries of foreign blocks (owner bits kept) and the Q bytes of the three
// head groups this rank does not keep differ. The O/LSE slots reach the unchanged combine by copy
// instead of all_to_all.

use anyhow::{Result, bail};
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatMlaDcpCombineDesc,
    OnecatMlaDcpInt8AttnDesc, OnecatPagedLatentInt8WriteDesc, OnecatStream, Session,
};
use tracing::info;

use crate::StepInput;
use crate::blocks::require_comm;

use super::DeepseekV41Rank;
use super::localkv_plan::{
    Geometry, LOCALKV_DEFAULT_MIB, LOCALKV_ENV, LOCALKV_GROUP_ENV, LOCALKV_MIB_ENV,
    LOCALKV_VERIFY_ENV, Plan, StepView, Track, fnv1a, kv_full_ctx_slots, parse_layer_list,
    plan_step, remap_fits_below_dummy, shadow_cap_blocks, shadow_slot_bytes, slot_diffs,
};
use super::types::{
    DSV41_DCP_CHUNK_ROWS, DSV41_SLIDING_WINDOW, DSV41_WIN_RING_LEN, DeepseekV41Layer,
};

pub(super) struct StepPlan {
    next: Track,
    num_tokens: i32,
    max_q_len: i32,
}

/// Per-rank lever-3 state. `on == false` (the default) allocates nothing and changes nothing.
pub(super) struct LocalKv {
    pub(super) on: bool,
    group: bool, // ONECAT_PREFILL_LOCALKV_GROUP (lever 3.1, default off)
    rank: usize,
    mib: usize,
    pub(super) cap_blocks: usize,
    shadow_i8: Vec<DeviceBuffer>, // per comp cache slot: [cap_blocks + 1, comp_bs, 512] INT8
    shadow_sc: Vec<DeviceBuffer>, // per comp cache slot: [cap_blocks + 1, comp_bs, 8] FP32
    pub(super) d_table: Option<DeviceBuffer>, // [max_blocks_per_seq_cap] INT32 remapped row
    h_table: Vec<i32>,
    track: Option<Track>,
    pending: Option<StepPlan>,
    pub(super) active: Option<StepPlan>,
    last_fallback: Option<&'static str>,
    used_steps: u64,
    fallback_steps: u64,
    verify_layers: Vec<usize>, // ONECAT_DSV41_L3_VERIFY_LAYERS (diagnostic, default none)
}

impl LocalKv {
    /// Reads `ONECAT_PREFILL_LOCALKV` / `_MIB` and allocates the shadow (call before KV sizing, so the
    /// buffer comes out of the KV pool). Refuses unsupported topologies when switched on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init(
        sess: &Session,
        rank: usize,
        comp_cache_ratios: &[i32],
        block_size: i32,
        dcp_size: usize,
        pp_size: usize,
        max_blocks_per_seq_cap: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let requested = std::env::var(LOCALKV_ENV).is_ok_and(|v| v.trim() == "1");
        // DCP 1 (W18 ONECAT_DSV41_NODCP=1, or TP 1): every rank already holds the whole KV and the
        // prefill attention has no DCP collective, so there is nothing to shadow: logged, not refused.
        if requested && dcp_size == 1 {
            info!(
                rank,
                "{LOCALKV_ENV}=1 ignored with dcp_size 1 (whole KV on every rank, no shadow)"
            );
        }
        let on = requested && dcp_size != 1;
        let mib = match std::env::var(LOCALKV_MIB_ENV) {
            Ok(v) => match v.trim().parse::<usize>() {
                Ok(m) if m > 0 => m,
                _ => bail!("{LOCALKV_MIB_ENV}={v:?}: expected a positive number of MiB"),
            },
            Err(_) => LOCALKV_DEFAULT_MIB,
        };
        let group = on && std::env::var(LOCALKV_GROUP_ENV).is_ok_and(|v| v.trim() == "1");
        let mut s = Self {
            on,
            group,
            rank,
            mib,
            cap_blocks: 0,
            shadow_i8: Vec::new(),
            shadow_sc: Vec::new(),
            d_table: None,
            h_table: Vec::new(),
            track: None,
            pending: None,
            active: None,
            last_fallback: None,
            used_steps: 0,
            fallback_steps: 0,
            verify_layers: Vec::new(),
        };
        if !on {
            return Ok(s);
        }
        if let Ok(v) = std::env::var(LOCALKV_VERIFY_ENV) {
            let Some(layers) = parse_layer_list(&v) else {
                bail!("{LOCALKV_VERIFY_ENV}={v:?}: expected comma-separated layer ids");
            };
            info!(
                rank,
                ?layers,
                "prefill local KV: verify mode (diagnostic, host syncs; both paths run)"
            );
            s.verify_layers = layers;
        }
        if group {
            info!(
                rank,
                "prefill local KV: one-group launches for pieces of >= 16 rows (lever 3.1)"
            );
        }
        if dcp_size != 4 || pp_size != 1 || comp_cache_ratios.is_empty() {
            bail!(
                "{LOCALKV_ENV}=1 needs dcp_size 4, one pipeline stage and compressed caches \
                 (dcp_size {dcp_size}, pp_size {pp_size}, {} caches)",
                comp_cache_ratios.len()
            );
        }
        let slot_bytes = shadow_slot_bytes(comp_cache_ratios, block_size);
        s.cap_blocks = shadow_cap_blocks(mib, slot_bytes);
        if s.cap_blocks == 0 {
            bail!("{LOCALKV_MIB_ENV}={mib} holds no shadow block ({slot_bytes} B per block)");
        }
        for &r in comp_cache_ratios {
            let rows = (s.cap_blocks + 1) * ((block_size / r.max(1)).max(1) as usize);
            s.shadow_i8.push(sess.alloc_zeroed(rows * 512, stream)?);
            s.shadow_sc.push(sess.alloc_zeroed(rows * 8 * 4, stream)?);
        }
        s.d_table = Some(sess.alloc_zeroed(max_blocks_per_seq_cap.max(1) * 4, stream)?);
        Ok(s)
    }

    /// Logs the KV pool after sizing; refuses to start when the lever leaves no full-length sequence
    /// or when remapped block ids could reach the virtual dummy block id.
    pub(super) fn check_pool(
        &self,
        usable_kv_blocks: usize,
        block_size: usize,
        max_context: usize,
        virtual_dummy_block: i32,
    ) -> Result<()> {
        let full = kv_full_ctx_slots(usable_kv_blocks, block_size, max_context);
        let cap_tokens_balanced = self.cap_blocks * 4 / 3 * block_size;
        info!(
            rank = self.rank,
            localkv_on = self.on,
            localkv_mib = if self.on { self.mib } else { 0 },
            localkv_cap_blocks = self.cap_blocks,
            localkv_cap_tokens_balanced = cap_tokens_balanced,
            usable_kv_blocks,
            kv_full_ctx_slots = full,
            max_context,
            "DeepSeek-V4.1 prefill local KV (ONECAT_PREFILL_LOCALKV) and KV pool"
        );
        if self.on && full < 1 {
            bail!(
                "{LOCALKV_ENV}=1: the KV pool ({usable_kv_blocks} blocks) holds no {max_context}-token \
                 sequence after the {} MiB shadow; lower {LOCALKV_MIB_ENV} or MAX_CONTEXT",
                self.mib
            );
        }
        if self.on && !remap_fits_below_dummy(self.cap_blocks, 2, virtual_dummy_block) {
            bail!(
                "{LOCALKV_ENV}=1: shadow capacity {} blocks exceeds the virtual block range",
                self.cap_blocks
            );
        }
        Ok(())
    }

    /// Graph capture: no plan may survive into a captured step.
    pub(super) fn reset_step(&mut self) {
        self.pending = None;
        self.active = None;
    }

    /// Start of a forward: the pending plan applies only to the step it was prepared for.
    pub(super) fn begin_forward(&mut self, num_seqs: i32, num_tokens: i32, max_q_len: i32) {
        self.active = self
            .pending
            .take()
            .filter(|p| num_seqs == 1 && p.num_tokens == num_tokens && p.max_q_len == max_q_len);
        if self.on && self.active.is_none() && num_seqs == 1 && max_q_len > 16 {
            // A prefill forward without a matching plan advances the KV without the shadow.
            self.track = None;
        }
    }

    /// End of a forward: commit the track on completion, drop it on abort.
    pub(super) fn finish(&mut self, completed: bool) {
        if let Some(a) = self.active.take() {
            self.track = completed.then_some(a.next);
        }
    }

    fn note(&mut self, reason: Option<&'static str>, input: &StepInput) {
        match reason {
            None => {
                self.used_steps += 1;
                if self.rank == 0 && input.positions.first() == Some(&0) {
                    info!(
                        seq_len = input.seq_lens.first().copied().unwrap_or(0),
                        "prefill local KV: on"
                    );
                }
                self.last_fallback = None;
            }
            Some(r) => {
                self.fallback_steps += 1;
                let repeat = self.last_fallback == Some(r) && r == "no-shadow-for-prefix";
                if self.rank == 0 && !repeat {
                    info!(
                        reason = r,
                        first_pos = input.positions.first().copied().unwrap_or(-1),
                        seq_len = input.seq_lens.first().copied().unwrap_or(-1),
                        used_steps = self.used_steps,
                        fallback_steps = self.fallback_steps,
                        "prefill local KV: fallback to the Q all_gather + O/LSE all_to_all path"
                    );
                }
                self.last_fallback = Some(r);
            }
        }
    }
}

impl DeepseekV41Rank {
    /// Host-side plan for one step (prepare_step / prepare_graph_replay). Uploads the remapped row.
    pub(super) fn localkv_prepare(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.localkv.on {
            return Ok(());
        }
        self.localkv.pending = None;
        let g = Geometry {
            block_size: self.block_size,
            dcp_size: self.dcp_size as i32,
            dcp_rank: self.dcp_rank as i32,
            virtual_dummy_block: self.dummy_kv_block,
            cap_blocks: self.localkv.cap_blocks,
        };
        let view = StepView {
            num_seqs: input.num_seqs,
            num_tokens: input.num_tokens,
            max_q_len: input.max_q_len,
            is_pure_decode: input.is_pure_decode,
            positions: &input.positions,
            seq_lens: &input.seq_lens,
            state_slots: &input.state_slots,
            block_table: &input.block_table,
            max_blocks_per_seq: input.max_blocks_per_seq,
        };
        match plan_step(&view, &g, self.localkv.track.as_ref()) {
            Plan::NotPrefill { invalidate } => {
                if invalidate {
                    self.localkv.track = None;
                }
            }
            Plan::Fallback { reason } => {
                self.localkv.track = None;
                self.localkv.note(Some(reason), input);
            }
            Plan::Use { table, next, .. } => {
                let Some(d_table) = self.localkv.d_table.as_ref() else {
                    bail!("prefill local KV: table buffer missing");
                };
                if table.len() * 4 > d_table.len() {
                    self.localkv.track = None;
                    self.localkv
                        .note(Some("block-table-longer-than-buffer"), input);
                    return Ok(());
                }
                self.localkv.h_table = table;
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf(d_table),
                    &self.localkv.h_table,
                    stream,
                )?;
                self.localkv.note(None, input);
                self.localkv.pending = Some(StepPlan {
                    next,
                    num_tokens: input.num_tokens,
                    max_q_len: input.max_q_len,
                });
            }
        }
        Ok(())
    }

    /// The attention of this layer runs on the shadow (step planned, prefill path, DCP layer, flat comm).
    pub(super) fn localkv_attn_on(
        &self,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        direct_ring_write: bool,
    ) -> bool {
        self.localkv.active.is_some()
            && !direct_ring_write
            && layer.ratio > 0
            && layer.comp_cache_slot.is_some()
            && self.dcp_size == 4
            && !comm.is_some_and(|c| c.has_nvlink_p2p())
    }

    /// After the main compressed-KV write of a source layer: the same write for the three foreign shards
    /// into the shadow (remapped table, dcp_rank = shard). No-op unless the step is planned.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn localkv_shadow_write(
        &self,
        layer_id: usize,
        cslot: usize,
        ratio: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(_), Some(d_table)) =
            (self.localkv.active.as_ref(), self.localkv.d_table.as_ref())
        else {
            return Ok(());
        };
        let (Some(sh_i8), Some(sh_sc)) = (
            self.localkv.shadow_i8.get(cslot),
            self.localkv.shadow_sc.get(cslot),
        ) else {
            bail!("prefill local KV: no shadow for compressed cache slot {cslot}");
        };
        for s in (0..self.dcp_size).filter(|&s| s != self.dcp_rank) {
            ops_mla::attn_paged_latent_write_int8(
                &OnecatPagedLatentInt8WriteDesc {
                    src_fp16: self.d_comp_latent.as_ptr(),
                    kv_cache_i8: sh_i8.as_mut_ptr(),
                    kv_scales_fp32: DeviceMutPtr::from_buf(sh_sc).as_typed_mut_ptr::<f32>(),
                    block_table: DevicePtr::from_buf(d_table).as_typed_ptr::<i32>(),
                    token_to_seq: DevicePtr::from_buf(&self.step_io.d_token_to_seq)
                        .as_typed_ptr::<i32>(),
                    positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
                    num_tokens,
                    max_blocks_per_seq,
                    block_size: self.block_size,
                    ratio,
                    dim: 512,
                    dcp_size: self.dcp_size as i32,
                    dcp_rank: s as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.localkv.cap_blocks as i32,
                },
                stream,
            )?;
        }
        if self.localkv.verify_layers.contains(&layer_id) {
            self.localkv_kv_hash(layer_id, cslot, ratio, stream)?;
        }
        Ok(())
    }

    /// Verify mode, source layers: hash of each shard's compressed rows of the sequence in logical order,
    /// own shard from the main cache, foreign shards from the shadow. The checker requires rank s's own
    /// hash to equal every other rank's shadow hash of shard s.
    fn localkv_kv_hash(
        &self,
        layer_id: usize,
        cslot: usize,
        ratio: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(a) = self.localkv.active.as_ref() else {
            return Ok(());
        };
        let (Some(sh_i8), Some(sh_sc)) = (
            self.localkv.shadow_i8.get(cslot),
            self.localkv.shadow_sc.get(cslot),
        ) else {
            return Ok(());
        };
        let comp_bs = (self.block_size / ratio.max(1)).max(1) as usize;
        let total_rows = (a.next.covered / ratio.max(1)).max(0) as usize;
        let rank = self.dcp_rank as i32;
        for s in 0..4i32 {
            let (mut h_i8, mut h_sc, mut rows) = (Vec::new(), Vec::new(), 0usize);
            for (lb, &vb) in a.next.prefix.iter().enumerate() {
                if (vb & 3) != s || lb * comp_bs >= total_rows {
                    continue;
                }
                let n = comp_bs.min(total_rows - lb * comp_bs);
                let (blk, i8_buf, sc_buf) = if s == rank {
                    (
                        (vb >> 2) as usize,
                        &self.comp_kv_i8[cslot],
                        &self.comp_kv_scales[cslot],
                    )
                } else {
                    ((self.localkv.h_table[lb] >> 2) as usize, sh_i8, sh_sc)
                };
                h_i8.extend(self.d2h_bytes(
                    DevicePtr::from_buf_offset(i8_buf, blk * comp_bs * 512),
                    n * 512,
                    stream,
                )?);
                h_sc.extend(self.d2h_bytes(
                    DevicePtr::from_buf_offset(sc_buf, blk * comp_bs * 32),
                    n * 32,
                    stream,
                )?);
                rows += n;
            }
            info!(
                capture = "l3-kvhash",
                layer = layer_id,
                rank,
                shard = s,
                source = if s == rank { "main" } else { "shadow" },
                rows,
                kv_hash = format!("{:016x}", fnv1a(&h_i8)),
                scale_hash = format!("{:016x}", fnv1a(&h_sc)),
                "prefill local KV verify"
            );
        }
        Ok(())
    }

    /// DCP attention of one layer over four emulated shards (replaces `run_mla_dcp_attention`'s flat loop
    /// when `localkv_attn_on`). Same pieces (`DSV41_DCP_CHUNK_ROWS`), same descriptors, same combine.
    /// In verify mode (diagnostic) the listed layers first run today's path on the same piece and the two
    /// recv layouts and merged outputs are compared byte for byte; the emulated result is kept.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_localkv_dcp_attention(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        rope_cache_ptr: DevicePtr,
        softmax_scale: f32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (Some(cslot), Some(d_table)) = (layer.comp_cache_slot, self.localkv.d_table.as_ref())
        else {
            bail!(
                "prefill local KV: layer {} has no compressed cache or table",
                layer.global_id
            );
        };
        let (Some(sh_i8), Some(sh_sc)) = (
            self.localkv.shadow_i8.get(cslot),
            self.localkv.shadow_sc.get(cslot),
        ) else {
            bail!("prefill local KV: no shadow for compressed cache slot {cslot}");
        };
        let rank = self.dcp_rank;
        let verify = self.localkv.verify_layers.contains(&layer.global_id);
        let q_row_bytes = (self.local_q_heads as usize) * (self.head_dim as usize) * 2;
        let lse_row_bytes = (self.local_q_heads as usize) * 4;
        let total = num_tokens as usize;
        let mut row_start = 0usize;
        while row_start < total {
            let rows = (total - row_start).min(DSV41_DCP_CHUNK_ROWS);
            let o_slice_bytes = rows * q_row_bytes;
            let lse_slice_bytes = rows * lse_row_bytes;
            let slot_bytes = (o_slice_bytes + lse_slice_bytes).next_multiple_of(16);
            let piece = Piece {
                rows,
                row_start,
                num_tokens,
                max_blocks_per_seq,
                slot_bytes,
                o_slice_bytes,
                softmax_scale,
            };
            let q_chunk = DevicePtr::from_buf_offset(&self.d_q_full, row_start * q_row_bytes);
            let mut today = None;
            if verify {
                // Today's path on the same piece: Q all_gather, own shard, O+LSE all_to_all, combine.
                let tp_comm = require_comm(comm, "local KV verify: Q all_gather")?;
                ops_comm::all_gather(
                    tp_comm,
                    q_chunk,
                    DeviceMutPtr::from_buf(&self.d_dcp_q_ag),
                    rows * (self.local_q_heads as usize) * (self.head_dim as usize),
                    OnecatDtype::ONECAT_DTYPE_FP16,
                    stream,
                )?;
                let own = (
                    DevicePtr::from_buf(&self.comp_kv_i8[cslot]),
                    DevicePtr::from_buf(&self.comp_kv_scales[cslot]),
                );
                self.localkv_attend(
                    sess,
                    layer,
                    own,
                    DevicePtr::from_buf(&self.step_io.d_block_table),
                    self.phys_dummy_kv_block,
                    rank,
                    &piece,
                    None,
                    stream,
                )?;
                ops_comm::all_to_all(
                    tp_comm,
                    DevicePtr::from_buf(&self.d_dcp_o_lse_send),
                    DeviceMutPtr::from_buf(&self.d_dcp_o_lse_recv),
                    slot_bytes,
                    OnecatDtype::ONECAT_DTYPE_UINT8,
                    stream,
                )?;
                let recv = self.d2h_bytes(
                    DevicePtr::from_buf(&self.d_dcp_o_lse_recv),
                    4 * slot_bytes,
                    stream,
                )?;
                self.localkv_combine(layer, rope_cache_ptr, &piece, stream)?;
                today = Some((
                    recv,
                    self.d2h_bytes(
                        DevicePtr::from_buf(&self.d_attn_out),
                        total * q_row_bytes,
                        stream,
                    )?,
                ));
            }

            // Lever 3.1: one 16-head launch per shard writes recv slot s directly (rows >= 16 only).
            // Otherwise Q goes in the all_gather layout [4 groups][rows][16][512] (own group real, others
            // zero) and slot `rank` of shard s's output is copied to recv slot s, as the all_to_all would.
            let one_group = self.localkv.group && rows >= 16;
            if !one_group {
                ops_mem::memset_async(
                    DeviceMutPtr::from_buf(&self.d_dcp_q_ag),
                    0,
                    4 * o_slice_bytes,
                    stream,
                )?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf_offset(&self.d_dcp_q_ag, rank * o_slice_bytes),
                    q_chunk,
                    o_slice_bytes,
                    stream,
                )?;
            }
            for s in 0..4usize {
                let (cache, table, dummy) = if s == rank {
                    (
                        (
                            DevicePtr::from_buf(&self.comp_kv_i8[cslot]),
                            DevicePtr::from_buf(&self.comp_kv_scales[cslot]),
                        ),
                        DevicePtr::from_buf(&self.step_io.d_block_table),
                        self.phys_dummy_kv_block,
                    )
                } else {
                    (
                        (DevicePtr::from_buf(sh_i8), DevicePtr::from_buf(sh_sc)),
                        DevicePtr::from_buf(d_table),
                        self.localkv.cap_blocks as i32,
                    )
                };
                let group_q = one_group.then_some(q_chunk);
                self.localkv_attend(sess, layer, cache, table, dummy, s, &piece, group_q, stream)?;
                if !one_group {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(&self.d_dcp_o_lse_recv, s * slot_bytes),
                        DevicePtr::from_buf_offset(&self.d_dcp_o_lse_send, rank * slot_bytes),
                        slot_bytes,
                        stream,
                    )?;
                }
            }
            if let Some((recv_today, out_today)) = today {
                let recv = self.d2h_bytes(
                    DevicePtr::from_buf(&self.d_dcp_o_lse_recv),
                    4 * slot_bytes,
                    stream,
                )?;
                self.localkv_combine(layer, rope_cache_ptr, &piece, stream)?;
                let out = self.d2h_bytes(
                    DevicePtr::from_buf(&self.d_attn_out),
                    total * q_row_bytes,
                    stream,
                )?;
                self.localkv_verify_log(
                    layer,
                    &piece,
                    &recv_today,
                    &recv,
                    &out_today,
                    &out,
                    lse_slice_bytes,
                    stream,
                )?;
            } else {
                self.localkv_combine(layer, rope_cache_ptr, &piece, stream)?;
            }
            row_start += rows;
        }
        Ok(())
    }

    /// Today's `attn_mla_dcp_int8` descriptor for one piece, with the cache, table and shard given.
    /// With `group_q` (this rank's Q rows, lever 3.1) the one-group launch writes recv slot `shard`.
    #[allow(clippy::too_many_arguments)]
    fn localkv_attend(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        cache: (DevicePtr, DevicePtr),
        table: DevicePtr,
        phys_dummy: i32,
        shard: usize,
        p: &Piece,
        group_q: Option<DevicePtr>,
        stream: OnecatStream,
    ) -> Result<()> {
        let (q, out) = match group_q {
            Some(q) => (
                q,
                DeviceMutPtr::from_buf_offset(&self.d_dcp_o_lse_recv, shard * p.slot_bytes),
            ),
            None => (
                DevicePtr::from_buf(&self.d_dcp_q_ag),
                DeviceMutPtr::from_buf(&self.d_dcp_o_lse_send),
            ),
        };
        let ws_ptr = DeviceMutPtr::from_buf(&self.d_workspace);
        let t2s_chunk = DevicePtr::from_buf_offset(&self.step_io.d_token_to_seq, p.row_start * 4);
        let topk_chunk = DevicePtr::from_buf_offset(
            &self.d_idx_topk,
            p.row_start * (self.idx_topk as usize) * 4,
        );
        let desc = OnecatMlaDcpInt8AttnDesc {
            q_fp16: q.as_ptr(),
            win_ring_fp16: self.win_ring_caches.ptr(layer.win_cache_slot),
            kv_normed_fp16: self.d_kv_latent.as_ptr(),
            comp_cache_i8: cache.0.as_ptr(),
            comp_scales_fp32: cache.1.as_typed_ptr::<f32>(),
            block_table: table.as_typed_ptr::<i32>(),
            token_to_seq: t2s_chunk.as_typed_ptr::<i32>(),
            query_start_loc: DevicePtr::from_buf(&self.step_io.d_query_start_loc)
                .as_typed_ptr::<i32>(),
            state_slots: DevicePtr::from_buf(&self.step_io.d_state_slots).as_typed_ptr::<i32>(),
            positions: DevicePtr::from_buf(&self.step_io.d_positions).as_typed_ptr::<i32>(),
            topk_indices: topk_chunk.as_typed_ptr::<i32>(),
            out_local_fp16: out.as_mut_ptr(),
            lse_local_fp32: out.byte_add(p.o_slice_bytes).as_typed_mut_ptr::<f32>(),
            workspace: ws_ptr.as_mut_ptr(),
            workspace_bytes: self.d_workspace.len(),
            peer_stride_bytes: p.slot_bytes as i64,
            num_tokens: p.rows as i32,
            token_offset: p.row_start as i32,
            local_q_heads: self.local_q_heads,
            head_dim: self.head_dim,
            max_blocks_per_seq: p.max_blocks_per_seq,
            block_size: self.block_size,
            ratio: layer.ratio,
            window_size: DSV41_SLIDING_WINDOW,
            win_ring_len: DSV41_WIN_RING_LEN,
            topk: self.idx_topk,
            dcp_size: 4,
            dcp_rank: shard as i32,
            virtual_dummy_block: self.dummy_kv_block,
            phys_dummy_block: phys_dummy,
            softmax_scale: p.softmax_scale,
        };
        match group_q {
            Some(_) => ops_mla::attn_mla_dcp_int8_one_group(sess, &desc, stream),
            None => ops_mla::attn_mla_dcp_int8(sess, &desc, stream),
        }
    }

    /// Today's combine of the four recv slots into `d_attn_out` (unchanged call).
    fn localkv_combine(
        &self,
        layer: &DeepseekV41Layer,
        rope_cache_ptr: DevicePtr,
        p: &Piece,
        stream: OnecatStream,
    ) -> Result<()> {
        let group2_layout = i32::from(
            self.local_o_groups == 2 && self.local_q_heads == 16 && (self.o_lora_rank & 7) == 0,
        );
        let pos_chunk = DevicePtr::from_buf_offset(&self.step_io.d_positions, p.row_start * 4);
        ops_mla::attn_mla_dcp_combine_invrope(
            &OnecatMlaDcpCombineDesc {
                out_partials_fp16: DevicePtr::from_buf(&self.d_dcp_o_lse_recv).as_ptr(),
                lse_partials_fp32: DevicePtr::from_buf_offset(
                    &self.d_dcp_o_lse_recv,
                    p.o_slice_bytes,
                )
                .as_typed_ptr::<f32>(),
                attn_sink_fp32: layer.attn_sink.as_typed_ptr::<f32>(),
                cos_sin_cache: rope_cache_ptr.as_typed_ptr::<f32>(),
                positions: pos_chunk.as_typed_ptr::<i32>(),
                out_fp16: self.d_attn_out.as_mut_ptr(),
                peer_stride_bytes: p.slot_bytes as i64,
                num_tokens: p.rows as i32,
                num_q_heads: self.local_q_heads,
                head_dim: self.head_dim,
                num_shards: 4,
                max_position: self.max_rope_pos,
                group2_layout,
                out_group_stride_tokens: p.num_tokens,
                out_token_offset: p.row_start as i32,
            },
            stream,
        )?;
        Ok(())
    }

    fn d2h_bytes(&self, src: DevicePtr, n: usize, stream: OnecatStream) -> Result<Vec<u8>> {
        let mut h = vec![0u8; n];
        ops_mem::memcpy_d2h_slice_async(&mut h, src, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(h)
    }

    /// Verify mode: one log line per piece (per-shard O / LSE byte differences before the merge, merged
    /// output differences, and hashes of the replicated inputs that the checker compares across ranks).
    #[allow(clippy::too_many_arguments)]
    fn localkv_verify_log(
        &self,
        layer: &DeepseekV41Layer,
        p: &Piece,
        recv_today: &[u8],
        recv: &[u8],
        out_today: &[u8],
        out: &[u8],
        lse_slice_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let d: Vec<(usize, usize)> = (0..4)
            .map(|s| {
                slot_diffs(
                    recv_today,
                    recv,
                    p.slot_bytes,
                    p.o_slice_bytes,
                    lse_slice_bytes,
                    s,
                )
            })
            .collect();
        let o_diff: Vec<usize> = d.iter().map(|x| x.0).collect();
        let lse_diff: Vec<usize> = d.iter().map(|x| x.1).collect();
        let merged_diff = out_today.iter().zip(out).filter(|(a, b)| a != b).count();
        let topk = self.d2h_bytes(
            DevicePtr::from_buf_offset(
                &self.d_idx_topk,
                p.row_start * (self.idx_topk as usize) * 4,
            ),
            p.rows * (self.idx_topk as usize) * 4,
            stream,
        )?;
        let kvn = self.d2h_bytes(
            DevicePtr::from_buf(&self.d_kv_latent),
            (p.num_tokens as usize) * 512 * 2,
            stream,
        )?;
        let pos0 = self.d2h_bytes(DevicePtr::from_buf(&self.step_io.d_positions), 4, stream)?;
        info!(
            capture = "l3-verify",
            layer = layer.global_id,
            rank = self.dcp_rank,
            pos0 = i32::from_le_bytes([pos0[0], pos0[1], pos0[2], pos0[3]]),
            num_tokens = p.num_tokens,
            row_start = p.row_start,
            rows = p.rows,
            o_diff = ?o_diff,
            lse_diff = ?lse_diff,
            merged_diff,
            topk_hash = format!("{:016x}", fnv1a(&topk)),
            kvn_hash = format!("{:016x}", fnv1a(&kvn)),
            "prefill local KV verify"
        );
        Ok(())
    }
}

/// One DCP piece of a step.
struct Piece {
    rows: usize,
    row_start: usize,
    num_tokens: i32,
    max_blocks_per_seq: i32,
    slot_bytes: usize,
    o_slice_bytes: usize,
    softmax_scale: f32,
}
