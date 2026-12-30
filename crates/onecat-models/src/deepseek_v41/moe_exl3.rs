// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1 routed experts read straight from an EXL3 safetensors checkpoint
// (Mia-AiLab DeepSeek-V4.1-Flash-1214 1.55 bpw: mixed K = 1 / 1.5 / 2 / 2.5 per expert).
//
// Modeled on PR #1939's moe_gguf.rs: `MoeWeights.exl3` carries the rank's experts; when set,
// `run_moe_block` routes through `run_exl3_routed` instead of the MXFP4 paths, and the block's
// existing FP32 all-reduce sums the partial outputs. Two splits:
// - "Inter" (TP2): every rank holds a 1/tp slice of every expert's intermediate;
// - "EP" (TP4, inter 576 is not whole had128 blocks): every rank holds whole experts (LPT by
//   bytes, ~96 per layer). The router's global ids are copied into the head of the workspace and
//   remapped in place to local ids (-1 = other rank, the kernel skips the slot) with the existing
//   `onecat_remap_ids_i32`; non-local slots contribute 0 and the all-reduce adds the other ranks.
//
// No repack on disk: experts are `pread` from the shards; each rank keeps its tile window of every
// expert in exllamav3's own tile order (what optb/m2's `onecat_moe_exl3_forward` reads), uploaded
// one expert linear at a time through a bounded staging buffer (default 64 MiB).
//
// The routed MoE runs in token chunks sized to the rank's existing `d_workspace` (m2's workspace
// is ~52 KB per (token, expert) slot at ksplit 1, i.e. ~0.6 GB for a 2048-token step otherwise).
// Opt-in prefill (`ONECAT_EXL3_PREFILL_GROUPED=1`): one grouped call per step; its rows are only
// the rank's local slots, so the same workspace holds ~4x the tokens.

use std::collections::BTreeMap;
use std::sync::Once;

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::exl3::Exl3Linear;
use onecat_exl3::expert_pack::{
    ExpertLayerTables, LayerSources, PACK_PARTS, PackPart, PackSink, RankSlice, pack_layer_sourced,
    plan_layer_prefixed, plan_layer_sourced,
};
use onecat_exl3::placement::{PlacementMap, SourcePack, Sources};
use onecat_exl3::plan::ExpertSplit;
use onecat_exl3::st::ShardedSafetensors;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMoeExl3Desc, OnecatStream, Session};

use super::DeepseekV41Rank;
use super::types::DSV41_SWIGLU_LIMIT;
use super::weight_block::{FNV_START, WeightBlocks, fnv1a};

/// Host staging bound for the expert upload (pageable; flushed with a stream sync).
pub(super) const EXL3_STAGING_BYTES: usize = 64 * 1024 * 1024;
/// exllamav3 codebook id of `mul1` (the only codebook in Mia's checkpoint).
pub(super) const EXL3_CODEBOOK_MUL1: i32 = 2;

/// `ONECAT_EXL3_KSPLIT` (1..8, default 1): split-K factor of m2's gemv.
fn exl3_ksplit() -> i32 {
    std::env::var("ONECAT_EXL3_KSPLIT")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|v| (1..=8).contains(v))
        .unwrap_or(1)
}

/// `ONECAT_MOE_EXL3_F2_GROUP` (ops_moe.h): decode each expert once for up to 8 of its slots.
const EXL3_F2_GROUP: i32 = 1;

/// `ONECAT_EXL3_DECODE2` (bits, default 0 = off = m2 path unchanged): 1 = decode2 kernels
/// (`onecat_moe_exl3_forward2`, same output bits), 2 = + GROUP (each expert decoded once for up to
/// 8 of its slots, 1 < slots <= 256), 4 = + EP global->local ids in-kernel (no copy + remap).
/// Bits 2 and 4 need bit 1; other values mean off.
fn exl3_decode2() -> i32 {
    std::env::var("ONECAT_EXL3_DECODE2")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|v| (1..=7).contains(v) && *v & 1 == 1)
        .unwrap_or(0)
}

/// `ONECAT_EXL3_DECODE3=1` (default off; any other value = off): steps of at most 256 slots (decode
/// and verify) go through `onecat_moe_exl3_forward3` (compact groups on the device, same output bits
/// as decode2). Larger steps, shapes decode3 does not take and workspaces too small for it keep the
/// path `ONECAT_EXL3_DECODE2` selects.
fn decode3_switch(v: Option<&str>) -> bool {
    v == Some("1")
}

/// decode3 reads word pairs (8 bytes) at K2 = 4 and its interface asks for whole 4-word units, as
/// ExLlamaV3 tiles are: every expert must start at a multiple of 4 words.
fn offsets_fit_decode3(offs13_words: &[i64], offs2_words: &[i64]) -> bool {
    offs13_words.iter().chain(offs2_words).all(|o| o % 4 == 0)
}

/// `ONECAT_EXL3_MOE_TOKEN_CHUNK` (default 256): max tokens per routed MoE launch.
fn exl3_token_chunk() -> i32 {
    std::env::var("ONECAT_EXL3_MOE_TOKEN_CHUNK")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(256)
}

/// `ONECAT_EXL3_PREFILL_GROUPED=1` (default off) routes steps of at least
/// `ONECAT_EXL3_PREFILL_MIN_TOKENS` tokens (default 64) through m2's grouped prefill path
/// (`onecat_moe_exl3_forward_grouped`: one tile decode per expert for all its tokens; syncs the
/// stream, so never for graph-captured decode steps). 0 = off.
fn exl3_prefill_min_tokens() -> i32 {
    if std::env::var("ONECAT_EXL3_PREFILL_GROUPED").as_deref() != Ok("1") {
        return 0;
    }
    std::env::var("ONECAT_EXL3_PREFILL_MIN_TOKENS")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
        .filter(|v| *v >= 1)
        .unwrap_or(64)
}

/// One layer's rank-local routed experts on the device.
pub(super) struct Exl3MoeExperts {
    /// Bulk parts (`W1`, `W3`, `W2` trellis words; `Suh*`/`Svh*` FP16 scales).
    pub(super) parts: BTreeMap<PackPart, DeviceBuffer>,
    /// `[E_local] i64` word offsets of w1/w3 (shared) and w2; `[E_local] i32` 2*K.
    pub(super) offs13: DeviceBuffer,
    pub(super) kx2_13: DeviceBuffer,
    pub(super) offs2: DeviceBuffer,
    pub(super) kx2_2: DeviceBuffer,
    pub(super) tables: ExpertLayerTables,
    pub(super) ksplit: i32,
    /// `ONECAT_EXL3_DECODE2` bits (0 = m2 kernels).
    pub(super) decode2: i32,
    /// `ONECAT_EXL3_DECODE3`, and this layer's tables and buffers fit it.
    pub(super) decode3: bool,
    /// Grouped prefill path from this many tokens per step (0 = off; read once at load).
    pub(super) prefill_min_tokens: i32,
    /// EP only: `[num_experts] i32` global -> local id (-1 = owned by another rank).
    pub(super) g2l: Option<DeviceBuffer>,
}

impl Exl3MoeExperts {
    fn part(&self, p: PackPart) -> DevicePtr {
        DevicePtr::from_buf(&self.parts[&p])
    }
    pub(super) fn device_bytes(&self) -> usize {
        self.parts.values().map(DeviceBuffer::len).sum::<usize>()
            + self.offs13.len()
            + self.kx2_13.len()
            + self.offs2.len()
            + self.kx2_2.len()
            + self.g2l.as_ref().map_or(0, DeviceBuffer::len)
    }

    /// Descriptor for `num_tokens` tokens starting at token `t0` (pointers into the block buffers).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn desc(
        &self,
        hidden: DevicePtr,
        ids: DevicePtr,
        weights: DevicePtr,
        out: DeviceMutPtr,
        ws: DeviceMutPtr,
        ws_bytes: usize,
        t0: usize,
        num_tokens: i32,
        top_k: i32,
    ) -> OnecatMoeExl3Desc {
        let h = self.tables.hidden;
        let k = top_k as usize;
        OnecatMoeExl3Desc {
            hidden_states: hidden.byte_add(t0 * h * 2).as_ptr(),
            expert_ids: ids.byte_add(t0 * k * 4).as_typed_ptr::<i32>(),
            expert_weights: weights.byte_add(t0 * k * 4).as_typed_ptr::<f32>(),
            w1_trellis: self.part(PackPart::W1).as_ptr(),
            w3_trellis: self.part(PackPart::W3).as_ptr(),
            w2_trellis: self.part(PackPart::W2).as_ptr(),
            w13_offsets: DevicePtr::from_buf(&self.offs13).as_typed_ptr::<i64>(),
            w13_k2: DevicePtr::from_buf(&self.kx2_13).as_typed_ptr::<i32>(),
            w2_offsets: DevicePtr::from_buf(&self.offs2).as_typed_ptr::<i64>(),
            w2_k2: DevicePtr::from_buf(&self.kx2_2).as_typed_ptr::<i32>(),
            w1_suh: self.part(PackPart::Suh1).as_ptr(),
            w1_svh: self.part(PackPart::Svh1).as_ptr(),
            w3_suh: self.part(PackPart::Suh3).as_ptr(),
            w3_svh: self.part(PackPart::Svh3).as_ptr(),
            w2_suh: self.part(PackPart::Suh2).as_ptr(),
            w2_svh: self.part(PackPart::Svh2).as_ptr(),
            output: out.byte_add(t0 * h * 4).as_typed_mut_ptr::<f32>(),
            workspace: ws.as_mut_ptr(),
            workspace_bytes: ws_bytes,
            num_tokens,
            // Local experts: the ids the kernel sees are local (EP remaps them first).
            num_experts: self.tables.local_experts.len() as i32,
            top_k,
            hidden_size: h as i32,
            intermediate_size: self.tables.inter_local as i32,
            ksplit: self.ksplit,
            uniform_k2: 0,
            codebook: EXL3_CODEBOOK_MUL1,
            swiglu_limit: DSV41_SWIGLU_LIMIT,
        }
    }
}

/// Uploads packed parts through a bounded host staging buffer.
struct DeviceSink<'a> {
    bufs: &'a BTreeMap<PackPart, DeviceBuffer>,
    cursor: BTreeMap<PackPart, usize>,
    staged: Vec<(PackPart, Vec<u8>)>,
    staged_bytes: usize,
    limit: usize,
    stream: OnecatStream,
    /// Checksum of what went into each part (`ONECAT_DSV41_WEIGHT_BLOCK=check` only).
    sums: Option<BTreeMap<PackPart, u64>>,
}

impl DeviceSink<'_> {
    fn flush(&mut self) -> Result<()> {
        for (p, bytes) in self.staged.drain(..) {
            let off = self.cursor.entry(p).or_default();
            let buf = &self.bufs[&p];
            if *off + bytes.len() > buf.len() {
                bail!(
                    "EXL3 pack overflow in {p:?}: {} + {} > {}",
                    off,
                    bytes.len(),
                    buf.len()
                );
            }
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(buf, *off),
                &bytes,
                self.stream,
            )?;
            *off += bytes.len();
            if let Some(sums) = self.sums.as_mut() {
                let sum = sums.entry(p).or_insert(FNV_START);
                *sum = fnv1a(*sum, &bytes);
            }
        }
        // The staging vectors are dropped after this sync, so pageable copies are complete.
        ops_mem::stream_sync(self.stream)?;
        self.staged_bytes = 0;
        Ok(())
    }
}

impl PackSink for DeviceSink<'_> {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()> {
        match self.staged.last_mut() {
            Some((p, v)) if *p == part => v.extend_from_slice(bytes),
            _ => self.staged.push((part, bytes.to_vec())),
        }
        self.staged_bytes += bytes.len();
        if self.staged_bytes >= self.limit {
            self.flush()?;
        }
        Ok(())
    }
}

fn upload<T: Copy>(sess: &Session, v: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(v))?;
    buf.copy_from_host_slice(v, stream)?;
    Ok(buf)
}

/// Loads layer `layer`'s experts for `slice` from the EXL3 checkpoint onto the device
/// (EP: the default LPT placement by bytes).
#[cfg(test)]
pub(super) fn load_exl3_layer_experts(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
    stream: OnecatStream,
) -> Result<Exl3MoeExperts> {
    load_exl3_layer_experts_placed(
        sess,
        st,
        lins,
        layer,
        num_experts,
        slice,
        None,
        None,
        stream,
    )
}

/// Loads layer `layer`'s experts for `slice` from the EXL3 checkpoint onto the device. With a
/// placement map (`ONECAT_EXL3_PLACEMENT`): this layer's expert -> rank (W9, EP) and each expert's
/// source checkpoint (W10; `packs` = the map's sources 1..). `None` = LPT, every expert from `st`.
/// `blocks`: put the bulk parts of the layer in one allocation (`ONECAT_DSV41_WEIGHT_BLOCK`).
#[allow(clippy::too_many_arguments)]
pub(super) fn load_exl3_layer_experts_placed(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
    placement: Option<(&PlacementMap, &[SourcePack])>,
    blocks: Option<&mut WeightBlocks>,
    stream: OnecatStream,
) -> Result<Exl3MoeExperts> {
    let (src, owner) = match placement {
        Some((map, packs)) => (
            Sources {
                main_st: st,
                main_lins: lins,
                packs,
            }
            .layer(Some(map), layer, num_experts),
            Some(map.layer(layer)?),
        ),
        None => (LayerSources::single(st, lins, num_experts), None),
    };
    let (tables, local) = plan_layer_sourced(&src, layer, num_experts, slice, owner)
        .with_context(|| format!("EXL3 experts of layer {layer}"))?;
    upload_exl3_experts(sess, &src.sts, tables, local, layer, slice, blocks, stream)
}

/// [`load_exl3_layer_experts_placed`] for experts named `{prefix}.ffn.experts.{e}.*` (the DSpark drafter
/// layers `mtp.{l}`); `layer` only labels the tables and messages. LPT, one checkpoint.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_exl3_experts_prefixed(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    prefix: &str,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
    stream: OnecatStream,
) -> Result<Exl3MoeExperts> {
    let (tables, local) = plan_layer_prefixed(st, lins, prefix, layer, num_experts, slice)
        .with_context(|| format!("EXL3 experts of {prefix}"))?;
    upload_exl3_experts(sess, &[st], tables, local, layer, slice, None, stream)
}

/// Allocates, packs (each local expert from its own checkpoint `sts[tables.local_source[j]]`)
/// and uploads one planned layer of routed experts.
#[allow(clippy::too_many_arguments)]
fn upload_exl3_experts(
    sess: &Session,
    sts: &[&ShardedSafetensors],
    tables: ExpertLayerTables,
    local: Vec<[Exl3Linear; 3]>,
    layer: usize,
    slice: RankSlice,
    mut blocks: Option<&mut WeightBlocks>,
    stream: OnecatStream,
) -> Result<Exl3MoeExperts> {
    let sizes = PACK_PARTS.map(|p| tables.part_bytes[&p] as usize);
    let bufs = match blocks.as_deref_mut() {
        Some(b) => b.carve(sess, &sizes)?,
        None => sizes
            .iter()
            .map(|&n| sess.alloc_buffer(n))
            .collect::<Result<_, _>>()?,
    };
    let parts: BTreeMap<PackPart, DeviceBuffer> = PACK_PARTS.into_iter().zip(bufs).collect();
    let mut sink = DeviceSink {
        bufs: &parts,
        cursor: BTreeMap::new(),
        staged: Vec::new(),
        staged_bytes: 0,
        limit: EXL3_STAGING_BYTES,
        stream,
        sums: blocks
            .as_ref()
            .is_some_and(|b| b.checks())
            .then(BTreeMap::new),
    };
    pack_layer_sourced(sts, &tables, &local, &mut sink)?;
    sink.flush()?;
    for p in PACK_PARTS {
        let got = sink.cursor.get(&p).copied().unwrap_or(0);
        if got as u64 != tables.part_bytes[&p] {
            bail!(
                "layer {layer} {p:?}: uploaded {got} B, planned {}",
                tables.part_bytes[&p]
            );
        }
        if let (Some(b), Some(sums)) = (blocks.as_deref_mut(), sink.sums.as_ref()) {
            let sum = sums.get(&p).copied().unwrap_or(FNV_START);
            b.expect_sum(format!("layers.{layer} experts {p:?}"), &parts[&p], sum);
        }
    }
    // The kernel indexes its tables with the ids it is given: with whole experts on each rank
    // (EP) the router's global ids are remapped to local ones first.
    let g2l = if tables.local_experts.len() < tables.num_experts {
        ensure!(
            slice.split == ExpertSplit::ExpertParallel,
            "layer {layer}: {} of {} experts local without EP",
            tables.local_experts.len(),
            tables.num_experts
        );
        Some(upload(sess, &tables.global_to_local, stream)?)
    } else {
        None
    };
    let decode3 = decode3_switch(std::env::var("ONECAT_EXL3_DECODE3").ok().as_deref()) && {
        let fits = offsets_fit_decode3(&tables.offs13_words, &tables.offs2_words)
            && [PackPart::W1, PackPart::W3, PackPart::W2]
                .iter()
                .all(|p| (DevicePtr::from_buf(&parts[p]).as_ptr() as usize).is_multiple_of(16));
        if !fits {
            tracing::warn!(
                layer,
                "ONECAT_EXL3_DECODE3=1: trellis not 16-byte aligned, layer stays on decode2"
            );
        }
        fits
    };
    let ex = Exl3MoeExperts {
        g2l,
        offs13: upload(sess, &tables.offs13_words, stream)?,
        kx2_13: upload(sess, &tables.kx2_13, stream)?,
        offs2: upload(sess, &tables.offs2_words, stream)?,
        kx2_2: upload(sess, &tables.kx2_2, stream)?,
        parts,
        tables,
        ksplit: exl3_ksplit(),
        decode2: exl3_decode2(),
        decode3,
        prefill_min_tokens: exl3_prefill_min_tokens(),
    };
    ops_mem::stream_sync(stream)?;
    if ex.decode3 {
        static ACTIVE: Once = Once::new();
        ACTIVE.call_once(|| {
            tracing::info!(
                ksplit = ex.ksplit,
                decode2_fallback = ex.decode2,
                "ONECAT_EXL3_DECODE3=1: EXL3 decode3 active for steps of up to 256 slots"
            );
        });
    }
    tracing::info!(
        layer,
        rank = slice.rank,
        tp = slice.tp,
        local_experts = ex.tables.local_experts.len(),
        from_other_sources = ex.tables.local_source.iter().filter(|&&s| s > 0).count(),
        device_mib = ex.device_bytes() as f64 / (1024.0 * 1024.0),
        "loaded EXL3 routed experts"
    );
    Ok(ex)
}

impl DeepseekV41Rank {
    /// Routed experts of an EXL3 checkpoint into `d_moe_out_fp32` (partial; the block
    /// all-reduce after the shared-expert add sums the ranks). Runs in token chunks that fit
    /// `ws` (the block's routed-expert workspace); every launch is shape-static and graph-safe.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_exl3_routed(
        &self,
        sess: &Session,
        ex: &Exl3MoeExperts,
        top_k: i32,
        num_tokens: i32,
        ws: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        exl3_routed_forward(
            sess,
            ex,
            DevicePtr::from_buf(&self.d_block_in),
            DevicePtr::from_buf(&self.d_expert_ids),
            DevicePtr::from_buf(&self.d_expert_weights),
            DeviceMutPtr::from_buf(&self.d_moe_out_fp32),
            top_k,
            num_tokens,
            ws,
            ws_bytes,
            stream,
        )
    }
}

/// decode3 for the whole step (global ids, mapped in-kernel). `false` = not launched: the step has
/// more than 256 slots, a shape decode3 does not take, or needs more workspace than there is. The
/// choice depends on shapes only, so a captured graph and its replays agree.
fn try_forward3(
    sess: &Session,
    ex: &Exl3MoeExperts,
    desc: &OnecatMoeExl3Desc,
    stream: OnecatStream,
) -> Result<bool> {
    let Some(need) = ops_moe::moe_exl3_workspace_size3(desc)? else {
        return Ok(false);
    };
    if need > desc.workspace_bytes {
        static SMALL: Once = Once::new();
        SMALL.call_once(|| {
            tracing::warn!(
                need,
                have = desc.workspace_bytes,
                tokens = desc.num_tokens,
                "EXL3 decode3: workspace too small for this step, using decode2"
            );
        });
        return Ok(false);
    }
    let map = ex.g2l.as_ref().map(DevicePtr::from_buf);
    ops_moe::moe_exl3_forward3(sess, desc, map, 0, stream)?;
    static RAN: Once = Once::new();
    RAN.call_once(|| {
        tracing::info!(
            tokens = desc.num_tokens,
            workspace = need,
            "EXL3 decode3: first onecat_moe_exl3_forward3 launch"
        );
    });
    Ok(true)
}

/// The routed EXL3 MoE of one layer: `hidden` FP16 `[T, H]`, router `ids` (global, `[T, top_k]`
/// i32) and `weights` (`[T, top_k]` f32) -> `out` FP32 `[T, H]` (overwritten; partial over the
/// rank's experts). EP: the ids are copied into the head of `ws` and remapped to local ids there.
#[allow(clippy::too_many_arguments)]
pub(super) fn exl3_routed_forward(
    sess: &Session,
    ex: &Exl3MoeExperts,
    hidden: DevicePtr,
    ids: DevicePtr,
    weights: DevicePtr,
    out: DeviceMutPtr,
    top_k: i32,
    num_tokens: i32,
    ws: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    let mut ids = ids;
    let (mut ws, mut ws_bytes) = (ws, ws_bytes);
    let decode2 = ex.decode2 & 1 == 1;
    let flags = if ex.decode2 & 2 != 0 {
        EXL3_F2_GROUP
    } else {
        0
    };
    // Grouped prefill (W6) takes the whole step and reads local ids only.
    let grouped = ex.prefill_min_tokens > 0 && num_tokens >= ex.prefill_min_tokens;
    if ex.decode3
        && !grouped
        && try_forward3(
            sess,
            ex,
            &ex.desc(
                hidden, ids, weights, out, ws, ws_bytes, 0, num_tokens, top_k,
            ),
            stream,
        )?
    {
        return Ok(());
    }
    // decode2 bit 4: the kernels map the router's global ids themselves (not on the grouped path,
    // which keeps the D2D copy + remap below).
    let map = match &ex.g2l {
        Some(g2l) if decode2 && ex.decode2 & 4 != 0 && !grouped => Some(DevicePtr::from_buf(g2l)),
        _ => None,
    };
    if let (Some(g2l), None) = (&ex.g2l, map) {
        // EP: local ids in the first bytes of the workspace (graph-safe: D2D copy + remap).
        let count = num_tokens as usize * top_k as usize;
        let ids_bytes = (count * 4).div_ceil(256) * 256;
        ensure!(
            ws_bytes > ids_bytes,
            "EXL3 MoE (EP): workspace {ws_bytes} B < local ids {ids_bytes} B"
        );
        ops_mem::memcpy_d2d_async(ws, ids, count * 4, stream)?;
        ops_lm_head::remap_ids_i32(ws, DevicePtr::from_buf(g2l), count as i32, stream)?;
        ids = ws.as_const();
        ws = ws.byte_add(ids_bytes);
        ws_bytes -= ids_bytes;
    }
    if grouped {
        // Prefill: the whole step in one call (the op halves token ranges that do not fit).
        let d = ex.desc(
            hidden, ids, weights, out, ws, ws_bytes, 0, num_tokens, top_k,
        );
        return ops_moe::moe_exl3_forward_grouped(sess, &d, stream);
    }
    // Bytes of one token's slots (host-only size query, no CUDA call).
    let per_tok =
        ops_moe::moe_exl3_workspace_size(&ex.desc(hidden, ids, weights, out, ws, 0, 0, 1, top_k))?;
    let fit = (ws_bytes / per_tok.max(1)) as i32;
    ensure!(
        fit >= 1,
        "EXL3 MoE: workspace {ws_bytes} B < one token ({per_tok} B)"
    );
    let chunk = fit.min(exl3_token_chunk()).max(1);
    let mut t0 = 0i32;
    while t0 < num_tokens {
        let nt = chunk.min(num_tokens - t0);
        let d = ex.desc(
            hidden,
            ids,
            weights,
            out,
            ws,
            ws_bytes,
            t0 as usize,
            nt,
            top_k,
        );
        if decode2 {
            ops_moe::moe_exl3_forward2(sess, &d, map, flags, stream)?;
        } else {
            ops_moe::moe_exl3_forward(sess, &d, stream)?;
        }
        t0 += nt;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode3_is_off_unless_one() {
        assert!(decode3_switch(Some("1")));
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("2"),
            Some("true"),
            Some(" 1"),
        ] {
            assert!(!decode3_switch(v), "{v:?}");
        }
    }

    #[test]
    fn decode3_needs_16_byte_offsets() {
        // One expert is (k / 16) (n / 16) tiles of 4 * K2 words: dense packing always fits.
        let words = |k2: i64| (5120 / 16) * (2304 / 16) * 4 * k2;
        let mut offs = vec![0i64];
        for k2 in [2, 3, 4, 5, 3] {
            offs.push(offs[offs.len() - 1] + words(k2));
        }
        assert!(offsets_fit_decode3(&offs, &offs));
        assert!(!offsets_fit_decode3(&offs, &[0, 6]));
        assert!(!offsets_fit_decode3(&[2], &offs));
    }
}
