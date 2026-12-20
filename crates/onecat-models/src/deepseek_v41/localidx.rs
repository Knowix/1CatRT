// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 prefill "local indexer" (W13 #5, opt-in `ONECAT_PREFILL_LOCALIDX=1`,
// needs `ONECAT_PREFILL_LOCALKV=1`; `=2` also on steps with Layer-20 candidate pruning, i.e. compressed
// KV > 16,384, not covered by the <= 7,588-token identity run): a shadow of the other three DCP shards' INT8 index keys, written
// next to lever 3's compressed-KV shadow with the same remapped table, so each rank scores all four
// shards itself and the indexer top-k pair all_gathers (token pass and the Layer-20 candidate pass)
// become local launches.
//
// Bit identity by construction (as lever 3): for a foreign shard s every launch is the launch rank s
// runs, with the same descriptor except the index-key cache pointer (shadow), the block table (lever
// 3's remapped row: own entries unchanged, foreign entries point into the shadow with the owner bits
// kept), the physical dummy block (shadow dummy) and the compaction buffers (one set per shard). The
// pairs land in the slot of the gathered buffer the all_gather would have written; the merge is
// unchanged. Token pass: rank s also writes its block maxima, so the candidate pass re-scores every
// shard (own included) right before its block top-k.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMlaIndexInt8Desc, OnecatMlaTopkLocalDesc,
    OnecatPagedLatentInt8WriteDesc, OnecatStream, Session,
};
use tracing::info;

use super::DeepseekV41Rank;
use super::localkv::LocalKv;
use super::types::DeepseekV41Layer;

pub(super) const LOCALIDX_ENV: &str = "ONECAT_PREFILL_LOCALIDX";
/// Index key width (INT8 bytes per compressed row) and FP32 scales per row of the index-key cache.
const IDX_DIM: usize = 128;
const IDX_SCALES: usize = 2;

/// Per-rank state. `on == false` (the default) allocates nothing and changes nothing.
pub(super) struct LocalIdx {
    on: bool,
    long: bool, // `=2`: also with candidate pruning (Mode B / Layer-20 candidate pass)
    shadow_i8: Vec<DeviceBuffer>, // per comp cache slot: [cap_blocks + 1, comp_bs, 128] INT8
    shadow_sc: Vec<DeviceBuffer>, // per comp cache slot: [cap_blocks + 1, comp_bs, 2] FP32
    owned_lb: Vec<DeviceBuffer>, // per shard (empty at own): copy of d_idx_owned_lb's shape
    owned_counts: Vec<DeviceBuffer>, // per shard (empty at own): copy of d_idx_owned_counts' shape
}

impl LocalIdx {
    /// Reads `ONECAT_PREFILL_LOCALIDX` and allocates the shadow right after lever 3's (before KV
    /// sizing, so it comes out of the KV pool).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init(
        sess: &Session,
        localkv: &LocalKv,
        comp_cache_ratios: &[i32],
        block_size: i32,
        dcp_size: usize,
        dcp_rank: usize,
        owned_lb_bytes: usize,
        owned_counts_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let v = std::env::var(LOCALIDX_ENV).unwrap_or_default();
        let (on, long) = (matches!(v.trim(), "1" | "2"), v.trim() == "2");
        let mut s = Self {
            on,
            long,
            shadow_i8: Vec::new(),
            shadow_sc: Vec::new(),
            owned_lb: Vec::new(),
            owned_counts: Vec::new(),
        };
        if !on {
            return Ok(s);
        }
        // DCP 1 (W18 ONECAT_DSV41_NODCP=1, or TP 1): every rank holds the whole index-key cache, so there
        // are no other shards to mirror and lever 3 is off too (localkv.rs): logged, not refused.
        if dcp_size == 1 {
            info!(
                dcp_rank,
                "{LOCALIDX_ENV}={} ignored with dcp_size 1 (whole indexer on every rank)",
                v.trim()
            );
            s.on = false;
            s.long = false;
            return Ok(s);
        }
        if !localkv.on || localkv.cap_blocks == 0 || dcp_size != 4 {
            bail!("{LOCALIDX_ENV}=1 needs ONECAT_PREFILL_LOCALKV=1 (dcp_size 4, a shadow)");
        }
        if owned_lb_bytes == 0 || owned_counts_bytes == 0 {
            bail!("{LOCALIDX_ENV}=1: this stage has no indexer compaction buffers");
        }
        let mut bytes = 0usize;
        for &r in comp_cache_ratios {
            let rows = (localkv.cap_blocks + 1) * ((block_size / r.max(1)).max(1) as usize);
            s.shadow_i8.push(sess.alloc_zeroed(rows * IDX_DIM, stream)?);
            s.shadow_sc
                .push(sess.alloc_zeroed(rows * IDX_SCALES * 4, stream)?);
            bytes += rows * (IDX_DIM + IDX_SCALES * 4);
        }
        for shard in 0..dcp_size {
            let (lb, cnt) = if shard == dcp_rank {
                (0, 0)
            } else {
                (owned_lb_bytes, owned_counts_bytes)
            };
            s.owned_lb.push(sess.alloc_zeroed(lb, stream)?);
            s.owned_counts.push(sess.alloc_zeroed(cnt, stream)?);
            bytes += lb + cnt;
        }
        info!(
            dcp_rank,
            cap_blocks = localkv.cap_blocks,
            localidx_mib = bytes.div_ceil(1 << 20),
            long,
            "prefill local indexer (ONECAT_PREFILL_LOCALIDX): index-key shadow of the 3 other shards"
        );
        Ok(s)
    }
}

impl DeepseekV41Rank {
    /// The indexer of this layer runs its pair exchange locally (lever 3 planned this step, same rule;
    /// with candidate pruning only under `=2`).
    pub(super) fn localidx_on(
        &self,
        comm: Option<&Comm>,
        layer: &DeepseekV41Layer,
        cand_prune_active: bool,
    ) -> bool {
        self.localidx.on
            && (self.localidx.long || !cand_prune_active)
            && self.localkv_attn_on(comm, layer, false)
    }

    /// After the main index-key write of a source layer: the same write for the three foreign shards
    /// into the shadow (remapped table, dcp_rank = shard). No-op unless the step is planned.
    pub(super) fn localidx_shadow_write(
        &self,
        cslot: usize,
        ratio: i32,
        num_tokens: i32,
        max_blocks_per_seq: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let (true, Some(_), Some(d_table)) = (
            self.localidx.on,
            self.localkv.active.as_ref(),
            self.localkv.d_table.as_ref(),
        ) else {
            return Ok(());
        };
        let (Some(sh_i8), Some(sh_sc)) = (
            self.localidx.shadow_i8.get(cslot),
            self.localidx.shadow_sc.get(cslot),
        ) else {
            bail!("prefill local indexer: no shadow for index cache slot {cslot}");
        };
        if self.idx_dim as usize != IDX_DIM {
            bail!(
                "prefill local indexer: idx_dim {} != {IDX_DIM}",
                self.idx_dim
            );
        }
        for s in (0..self.dcp_size).filter(|&s| s != self.dcp_rank) {
            ops_mla::attn_paged_latent_write_int8(
                &OnecatPagedLatentInt8WriteDesc {
                    src_fp16: self.d_idx_k.as_ptr(),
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
                    dim: self.idx_dim,
                    dcp_size: self.dcp_size as i32,
                    dcp_rank: s as i32,
                    virtual_dummy_block: self.dummy_kv_block,
                    phys_dummy_block: self.localkv.cap_blocks as i32,
                },
                stream,
            )?;
        }
        Ok(())
    }

    /// Rank `shard`'s score descriptor: `own` (this rank's, as launched) with the shadow cache,
    /// remapped table, shadow dummy and the shard's compaction buffers. `own` itself for this rank.
    fn localidx_score_desc(
        &self,
        own: &OnecatMlaIndexInt8Desc,
        cslot: usize,
        shard: usize,
    ) -> Result<OnecatMlaIndexInt8Desc> {
        if shard == self.dcp_rank {
            return Ok(*own);
        }
        let (Some(d_table), Some(sh_i8), Some(sh_sc)) = (
            self.localkv.d_table.as_ref(),
            self.localidx.shadow_i8.get(cslot),
            self.localidx.shadow_sc.get(cslot),
        ) else {
            bail!("prefill local indexer: shadow or table missing (slot {cslot})");
        };
        let mut d = *own;
        d.k_idx_cache_i8 = sh_i8.as_ptr();
        d.k_idx_scales_fp32 = DevicePtr::from_buf(sh_sc).as_typed_ptr::<f32>();
        d.block_table = DevicePtr::from_buf(d_table).as_typed_ptr::<i32>();
        d.dcp_rank = shard as i32;
        d.phys_dummy_block = self.localkv.cap_blocks as i32;
        if !d.out_owned_lb.is_null() {
            d.out_owned_lb =
                DeviceMutPtr::from_buf(&self.localidx.owned_lb[shard]).as_typed_mut_ptr::<i32>();
            d.out_owned_counts = DeviceMutPtr::from_buf(&self.localidx.owned_counts[shard])
                .as_typed_mut_ptr::<i32>();
        }
        Ok(d)
    }

    /// Rank `shard`'s top-k descriptor writing its pairs into slot `shard` of `pa` (`[dcp][rows][k]`).
    fn localidx_topk_desc(
        &self,
        own: &OnecatMlaTopkLocalDesc,
        shard: usize,
        pa: DeviceMutPtr,
        rows: usize,
    ) -> OnecatMlaTopkLocalDesc {
        let mut d = *own;
        let slot = shard * rows * (own.topk as usize) * 8;
        d.out_pairs_u64 = pa.byte_add(slot).as_typed_mut_ptr::<u64>();
        if shard != self.dcp_rank && !d.owned_lb.is_null() {
            d.owned_lb = DevicePtr::from_buf(&self.localidx.owned_lb[shard]).as_typed_ptr::<i32>();
            d.owned_counts =
                DevicePtr::from_buf(&self.localidx.owned_counts[shard]).as_typed_ptr::<i32>();
        }
        d
    }

    /// Token pass, replaces the pairs all_gather: this rank's pairs (already in `pl`) are copied to
    /// slot `dcp_rank` of `pa`; the three foreign shards are scored and selected here into theirs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn localidx_token_pairs(
        &self,
        sess: &Session,
        score: &OnecatMlaIndexInt8Desc,
        topk: &OnecatMlaTopkLocalDesc,
        cslot: usize,
        pl: DevicePtr,
        pa: DeviceMutPtr,
        rows: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let bytes = rows * (topk.topk as usize) * 8;
        ops_mem::memcpy_d2d_async(pa.byte_add(self.dcp_rank * bytes), pl, bytes, stream)?;
        for s in (0..self.dcp_size).filter(|&s| s != self.dcp_rank) {
            let sd = self.localidx_score_desc(score, cslot, s)?;
            ops_mla::attn_mla_index_score_int8_dcp(sess, &sd, stream)?;
            ops_mla::attn_mla_index_topk_local(
                &self.localidx_topk_desc(topk, s, pa, rows),
                stream,
            )?;
        }
        Ok(())
    }

    /// Layer-20 candidate pass, replaces block top-k + all_gather: every shard (own included, its
    /// block maxima were overwritten by the token pass) is re-scored, then block-selected into its slot.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn localidx_cand_pairs(
        &self,
        sess: &Session,
        score: &OnecatMlaIndexInt8Desc,
        block_topk: &OnecatMlaTopkLocalDesc,
        cslot: usize,
        pa: DeviceMutPtr,
        rows: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if score.out_blk_max_fp16.is_null() {
            bail!("prefill local indexer: candidate pass without block maxima");
        }
        for s in 0..self.dcp_size {
            let sd = self.localidx_score_desc(score, cslot, s)?;
            ops_mla::attn_mla_index_score_int8_dcp(sess, &sd, stream)?;
            let bd = self.localidx_topk_desc(block_topk, s, pa, rows);
            ops_mla::attn_mla_index_topk_local(&bd, stream)?;
        }
        Ok(())
    }
}
