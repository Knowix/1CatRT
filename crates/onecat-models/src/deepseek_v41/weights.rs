// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 per-stage layer weight binding and SM70 QPN / QPN8 prepacking.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatMoeMxfp4PrepackDesc, OnecatQuantLayout,
    OnecatStream, Session,
};
use onecat_weights::{
    SafetensorsSource, SourceDtype, WeightArena, WeightSource, bf16_to_f32, f16_to_f32,
};

use onecat_exl3::exl3::{Exl3Linear, collect_linears};
use onecat_exl3::expert_pack::RankSlice;
use onecat_exl3::placement::{
    PlacementMap, SourcePack, Sources, fnv64, open_sources, placement_bytes,
};
use onecat_exl3::plan::ExpertSplit;
use onecat_exl3::st::ShardedSafetensors;

use super::EngramChannel;
use super::dense_fmt::DenseStore;
use super::engram::{engram_prepack_wkv_qpn8, load_engram_gpu_weights};
use super::engram_full::load_engram_peers;
use super::moe_exl3::load_exl3_layer_experts_placed;
use super::types::{
    CompressorWeights, DSV41_CAND_SOURCE_LAYER, DeepseekV41Layer, MhcWeights, MlaIndexerWeights,
    MoeWeights, dsv41_compress_ratio, dsv41_is_index_source, dsv41_is_kv_source,
    dsv41_kv_source_of, dsv41_uses_cand_pruning, prepack_fp8_qpn8_in_place,
};
use super::weight_block::WeightBlocks;

/// `ONECAT_EXL3_DIR`: an EXL3 checkpoint (index + shards) to read routed experts from.
/// `ONECAT_EXL3_EXPERT_SPLIT=ep` selects whole-expert placement (required for TP4).
/// `ONECAT_EXL3_PLACEMENT=<map>` (EP only): expert -> rank per layer instead of the LPT default
/// (W9) and, optionally, other EXL3 checkpoints for some experts (W10, e.g. higher-K copies of
/// hot experts; `onecat_exl3::placement`). Refused when a rank would hold more routed bytes than
/// it does under LPT; with `ONECAT_EXL3_PLACEMENT_SLACK_MIB` set, than the fullest LPT rank plus
/// that slack. Maps for the shortest barrier wait: `dsv41_ep_place --objective barrier` (#90).
pub(super) type Exl3Source = (
    ShardedSafetensors,
    BTreeMap<String, Exl3Linear>,
    ExpertSplit,
    Option<(PlacementMap, Vec<SourcePack>)>,
);

fn open_placement(
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    split: ExpertSplit,
    tp_size: usize,
) -> Result<Option<(PlacementMap, Vec<SourcePack>)>> {
    let Some(path) = std::env::var_os("ONECAT_EXL3_PLACEMENT").filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    anyhow::ensure!(
        split == ExpertSplit::ExpertParallel,
        "ONECAT_EXL3_PLACEMENT needs ONECAT_EXL3_EXPERT_SPLIT=ep"
    );
    let text = std::fs::read_to_string(&path).map_err(|e| {
        anyhow::anyhow!("ONECAT_EXL3_PLACEMENT {}: {e}", Path::new(&path).display())
    })?;
    let map = PlacementMap::parse(&text)?;
    anyhow::ensure!(
        map.tp == tp_size,
        "placement map is for tp {}, the engine runs tp {tp_size}",
        map.tp
    );
    let base = Path::new(&path).parent().unwrap_or(Path::new("."));
    let packs = open_sources(&map, base)?;
    let src = Sources {
        main_st: st,
        main_lins: lins,
        packs: &packs,
    };
    let pb = placement_bytes(&src, &map, 0..map.num_layers())?;
    let slack_mib: Option<u64> = match std::env::var("ONECAT_EXL3_PLACEMENT_SLACK_MIB") {
        Ok(v) => Some(
            v.parse()
                .map_err(|e| anyhow::anyhow!("ONECAT_EXL3_PLACEMENT_SLACK_MIB={v}: {e}"))?,
        ),
        Err(_) => None,
    };
    pb.check_budget(slack_mib)?;
    let mib = |b: &[u64]| -> Vec<f64> { b.iter().map(|&x| x as f64 / 1048576.0).collect() };
    if pb.moved == 0 {
        tracing::warn!("EXL3 placement map equals the LPT default: it changes nothing");
    }
    tracing::info!(
        path = %Path::new(&path).display(),
        fnv64 = format!("{:016x}", fnv64(text.as_bytes())),
        tp = map.tp,
        layers = map.num_layers(),
        moved_experts = pb.moved,
        total_experts = map.num_layers() * map.num_experts,
        sources = ?packs.iter().map(|p| p.dir.display().to_string()).collect::<Vec<_>>(),
        upgraded_experts = map.upgrades.len(),
        map_mib = ?mib(&pb.map),
        lpt_mib = ?mib(&pb.lpt),
        "EXL3 routed experts: placement map loaded"
    );
    Ok(Some((map, packs)))
}

pub(super) fn open_exl3_source(tp_size: usize) -> Result<Option<Exl3Source>> {
    let Some(dir) = std::env::var_os("ONECAT_EXL3_DIR").filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    // Text serving: a missing vision-only shard (Mia's vision.safetensors) is allowed.
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&dir))?;
    let lins = collect_linears(&st)?;
    let split = match std::env::var("ONECAT_EXL3_EXPERT_SPLIT").as_deref() {
        Ok("ep") => ExpertSplit::ExpertParallel,
        // An explicit "inter" at TP4 fails in check_inter_split with a clear message.
        Ok("inter") => ExpertSplit::Inter,
        Err(_) if tp_size <= 2 => ExpertSplit::Inter,
        Err(_) => ExpertSplit::ExpertParallel,
        Ok(other) => anyhow::bail!("ONECAT_EXL3_EXPERT_SPLIT={other}: expected 'inter' or 'ep'"),
    };
    let placement = open_placement(&st, &lins, split, tp_size)?;
    Ok(Some((st, lins, split, placement)))
}

pub(super) struct StageKvTopology {
    pub(super) comp_cache_ratios: Vec<i32>,
    pub(super) kv_source_to_slot: Vec<(usize, usize)>,
    pub(super) import_kv_source: Option<(usize, i32, usize, usize)>,
    pub(super) import_topk: bool,
    pub(super) export_kv_source: Option<(usize, i32)>,
    pub(super) export_topk: bool,
    pub(super) has_cand_source_stage: bool,
    pub(super) has_cand_consumer_stage: bool,
    pub(super) export_cand_blocks: bool,
    pub(super) import_cand_blocks: bool,
}

impl StageKvTopology {
    pub(super) fn resolve(start_layer: usize, end_layer: usize, total_layers: usize) -> Self {
        let mut comp_cache_ratios = Vec::new();
        let mut kv_source_to_slot = Vec::new();
        let import_kv_source = if start_layer > 0
            && dsv41_compress_ratio(start_layer) > 0
            && !dsv41_is_kv_source(start_layer)
        {
            dsv41_kv_source_of(start_layer).map(|src_l| {
                let r = dsv41_compress_ratio(src_l);
                let slot = comp_cache_ratios.len();
                comp_cache_ratios.push(r);
                kv_source_to_slot.push((src_l, slot));
                (src_l, r, slot, slot)
            })
        } else {
            None
        };
        let import_topk = start_layer > 0
            && dsv41_compress_ratio(start_layer) > 0
            && !dsv41_is_index_source(start_layer);
        let export_kv_source = if end_layer < total_layers
            && dsv41_compress_ratio(end_layer) > 0
            && !dsv41_is_kv_source(end_layer)
        {
            dsv41_kv_source_of(end_layer).map(|src_l| (src_l, dsv41_compress_ratio(src_l)))
        } else {
            None
        };
        let export_topk = end_layer < total_layers
            && dsv41_compress_ratio(end_layer) > 0
            && !dsv41_is_index_source(end_layer);
        let has_cand_source_stage =
            start_layer <= DSV41_CAND_SOURCE_LAYER && DSV41_CAND_SOURCE_LAYER < end_layer;
        let has_cand_consumer_stage = (start_layer..end_layer).any(dsv41_uses_cand_pruning);
        let export_cand_blocks = end_layer < total_layers
            && end_layer > DSV41_CAND_SOURCE_LAYER
            && (end_layer..total_layers).any(dsv41_uses_cand_pruning);
        let import_cand_blocks = start_layer > DSV41_CAND_SOURCE_LAYER
            && (has_cand_consumer_stage || export_cand_blocks);
        Self {
            comp_cache_ratios,
            kv_source_to_slot,
            import_kv_source,
            import_topk,
            export_kv_source,
            export_topk,
            has_cand_source_stage,
            has_cand_consumer_stage,
            export_cand_blocks,
            import_cand_blocks,
        }
    }
}

pub(super) struct BoundStageLayers {
    pub(super) layers: Vec<DeepseekV41Layer>,
    pub(super) owned_bias_vl: Vec<DeviceBuffer>,
    pub(super) num_c2_states: usize,
    pub(super) local_idx_heads: i32,
    pub(super) idx_dim: i32,
}

fn load_bias_vl_from_safetensors(
    sess: &Session,
    sf: &SafetensorsSource,
    name: &str,
    stream: OnecatStream,
) -> Result<Option<DeviceBuffer>> {
    let Some(meta) = sf.meta(name) else {
        return Ok(None);
    };
    let raw = sf.read_tensor_vec(name)?;
    let vals: Vec<f32> = match meta.dtype {
        SourceDtype::F32 => raw
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect(),
        SourceDtype::Bf16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| bf16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        SourceDtype::F16 => raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(|c| f16_to_f32(u16::from_le_bytes(c)))
            .collect(),
        _ => return Ok(None),
    };
    let buf = sess.alloc_buffer(vals.len() * 4)?;
    buf.copy_from_host_slice(&vals, stream)?;
    Ok(Some(buf))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_stage_layers(
    sess: &Session,
    arena: &WeightArena,
    dense: &DenseStore,
    model_dir: &Path,
    start_layer: usize,
    end_layer: usize,
    rank: usize,
    tp_size: usize,
    hidden_size: i32,
    num_experts: i32,
    moe_inter_local: i32,
    engram_channels: &[EngramChannel],
    exl3_src: Option<&Exl3Source>,
    nodcp_pack_dir: Option<&Path>,
    mut blocks: Option<&mut WeightBlocks>,
    comp_cache_ratios: &mut Vec<i32>,
    kv_source_to_slot: &mut Vec<(usize, usize)>,
    stream: OnecatStream,
) -> Result<BoundStageLayers> {
    let mut layers = Vec::with_capacity(end_layer - start_layer);
    let mut owned_bias_vl: Vec<DeviceBuffer> = Vec::new();
    let mut nodcp_key_width = 0usize; // W18: index-key width of the last layer with its own `wk`
    let sf_fallback = if !model_dir.as_os_str().is_empty() && model_dir.is_dir() {
        SafetensorsSource::open(model_dir).ok()
    } else {
        None
    };
    let mut num_c2_states = 0usize;
    let mut local_idx_heads: i32 = 8;
    let mut idx_dim: i32 = 128;

    for (local_i, l) in (start_layer..end_layer).enumerate() {
        let lp = format!("layers.{l}");
        let ratio = dsv41_compress_ratio(l);
        let attn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn_norm.weight"))?.1);
        let ffn_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn_norm.weight"))?.1);
        let q_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.q_norm.weight"))?.1);
        let kv_norm = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.kv_norm.weight"))?.1);
        let attn_sink = DevicePtr::from_raw(arena.get(&format!("{lp}.attn.attn_sink"))?.1);

        let hc_attn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_attn_scale"))?.1),
        };
        let hc_ffn = MhcWeights {
            fn_weight: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_fn.weight"))?.1),
            base: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_base"))?.1),
            scale: DevicePtr::from_raw(arena.get(&format!("{lp}.hc_ffn_scale"))?.1),
        };

        let engram = if let Some((ch, channel)) = engram_channels
            .iter()
            .enumerate()
            .find(|(_, c)| c.layer == l)
        {
            let host = &channel.host;
            let (path, codec, bias, hs) =
                (&host.small_path, host.codec, host.row_bias, hidden_size);
            let mut w = load_engram_gpu_weights(
                sess,
                path,
                l,
                ch,
                codec,
                bias,
                rank,
                tp_size,
                hs as usize,
                stream,
            )?;
            w.peers = load_engram_peers(
                sess,
                path,
                l,
                ch,
                codec,
                bias,
                rank,
                tp_size,
                hs as usize,
                stream,
            )?;
            Some(w)
        } else {
            None
        };

        let compressor = if dsv41_is_kv_source(l) {
            let wkv_w = dense.raw_fp16(arena, &format!("{lp}.attn.compressor.wkv"))?;
            let norm_w =
                DevicePtr::from_raw(arena.get(&format!("{lp}.attn.compressor.norm.weight"))?.1);
            let wgate_w = dense.raw_fp16_opt(arena, &format!("{lp}.attn.compressor.wgate"))?;
            let c2_slot = if ratio == 2 {
                let s = num_c2_states;
                num_c2_states += 1;
                Some(s)
            } else {
                None
            };
            let slot = comp_cache_ratios.len();
            comp_cache_ratios.push(ratio);
            kv_source_to_slot.push((l, slot));
            Some(CompressorWeights {
                wkv_weight: wkv_w,
                wgate_weight: wgate_w,
                norm_weight: norm_w,
                c2_state_slot: c2_slot,
                comp_cache_slot: slot,
            })
        } else {
            None
        };

        let comp_cache_slot = dsv41_kv_source_of(l).and_then(|src_l| {
            kv_source_to_slot
                .iter()
                .find(|&&(k, _)| k == src_l)
                .map(|&(_, slot)| slot)
        });

        let indexer = if dsv41_is_index_source(l) {
            if let Some(idx_wqb) = dense.resolve_opt(arena, &format!("{lp}.attn.indexer.wq_b")) {
                let wp_name = format!("{lp}.attn.indexer.weights_proj.weight");
                let (wp_meta, wp_ptr) = arena.get(&wp_name)?;
                let arena_heads = wp_meta.shape.first().copied().unwrap_or(8) as usize;
                let wk = dense.resolve_opt(arena, &format!("{lp}.attn.indexer.wk"));
                // W18 (ONECAT_DSV41_NODCP=1, DCP 1 at TP > 1): all index heads on every rank.
                let weights_proj = if let Some(pack_dir) = nodcp_pack_dir {
                    let full = super::nodcp::read_full_rows_from_pack(pack_dir, &wp_name, tp_size)?;
                    anyhow::ensure!(
                        full.cols == hidden_size as usize,
                        "{wp_name}: {} columns, hidden size {hidden_size}",
                        full.cols
                    );
                    // Layers 24/28/32/36 reuse an earlier layer's index keys and carry no `wk`.
                    nodcp_key_width = super::nodcp::indexer_key_width(
                        wk.as_ref().map(|w| w.out_features() as usize),
                        nodcp_key_width,
                    );
                    super::nodcp::check_full_indexer(
                        l,
                        full.rows,
                        arena_heads * tp_size,
                        idx_wqb.out_features() as usize,
                        nodcp_key_width,
                    )?;
                    let buf = sess.alloc_buffer(full.bytes.len())?;
                    buf.copy_from_host_slice(&full.bytes, stream)?;
                    let p = DevicePtr::from_buf(&buf);
                    owned_bias_vl.push(buf);
                    local_idx_heads = full.rows as i32;
                    p
                } else {
                    local_idx_heads = arena_heads as i32;
                    DevicePtr::from_raw(wp_ptr)
                };
                idx_dim = (idx_wqb.out_features() / local_idx_heads.max(1)).max(1);
                let k_norm = arena
                    .get_opt(&format!("{lp}.attn.indexer.k_norm.weight"))
                    .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
                let idx_slot = comp_cache_slot.unwrap_or(0);
                Some(MlaIndexerWeights {
                    wq_b: idx_wqb,
                    weights_proj,
                    wk,
                    k_norm,
                    idx_cache_slot: idx_slot,
                })
            } else {
                None
            }
        } else {
            None
        };

        let gate_weight = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.weight"))?.1);
        let gate_bias = DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.gate.bias"))?.1);
        let bias_vl_name = format!("{lp}.ffn.gate.bias_vl");
        let gate_bias_vl = if let Some((_, ptr)) = arena.get_opt(&bias_vl_name) {
            Some(DevicePtr::from_raw(ptr))
        } else if let Some(sf) = sf_fallback.as_ref()
            && let Some(buf) = load_bias_vl_from_safetensors(sess, sf, &bias_vl_name, stream)?
        {
            let ptr = DevicePtr::from_buf(&buf);
            owned_bias_vl.push(buf);
            Some(ptr)
        } else {
            None
        };
        // EXL3 checkpoint: routed experts come straight from the safetensors shards.
        let exl3 = match exl3_src {
            Some((st, lins, split, placement)) => {
                let slice = RankSlice {
                    tp: tp_size,
                    rank,
                    split: *split,
                };
                // W9/W10: an explicit map (`ONECAT_EXL3_PLACEMENT`): owners and sources.
                let map = placement.as_ref().map(|(m, packs)| (m, packs.as_slice()));
                Some(load_exl3_layer_experts_placed(
                    sess,
                    st,
                    lins,
                    l,
                    num_experts as usize,
                    slice,
                    map,
                    blocks.as_deref_mut(),
                    stream,
                )?)
            }
            None => None,
        };
        let (w13_layout, w13_codes, w13_scales, w2_codes, w2_scales) = if exl3.is_some() {
            (
                OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41,
                DevicePtr::null(),
                DevicePtr::null(),
                DevicePtr::null(),
                DevicePtr::null(),
            )
        } else {
            let (w13_meta, w13_codes_raw) = arena.get(&format!("{lp}.ffn.experts.w13.weight"))?;
            (
                w13_meta.layout,
                DevicePtr::from_raw(w13_codes_raw),
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w13.scale"))?.1),
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.weight"))?.1),
                DevicePtr::from_raw(arena.get(&format!("{lp}.ffn.experts.w2.scale"))?.1),
            )
        };
        let can_qpn = exl3.is_none()
            && w13_layout == OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41
            && (hidden_size % 64) == 0
            && (moe_inter_local % 64) == 0;
        let w13_gscales = if can_qpn {
            sess.alloc_buffer((num_experts as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let w2_gscales = if can_qpn {
            sess.alloc_buffer((num_experts as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };

        let moe = MoeWeights {
            gate_weight,
            gate_bias,
            gate_bias_vl,
            w13_codes,
            w13_scales,
            w13_gscales,
            w2_codes,
            w2_scales,
            w2_gscales,
            qpn_prepacked: can_qpn,
            moe_layout: w13_layout,
            shared_gate_up: dense
                .resolve(arena, &format!("{lp}.ffn.shared_experts.gate_up_proj"))?,
            shared_down: dense.resolve(arena, &format!("{lp}.ffn.shared_experts.down_proj"))?,
            exl3,
        };

        layers.push(DeepseekV41Layer {
            global_id: l,
            ratio,
            attn_norm,
            ffn_norm,
            hc_attn,
            hc_ffn,
            engram,
            wq_a: dense.resolve(arena, &format!("{lp}.attn.wq_a"))?,
            q_norm,
            wq_b: dense.resolve(arena, &format!("{lp}.attn.wq_b"))?,
            wkv: dense.resolve(arena, &format!("{lp}.attn.wkv"))?,
            kv_norm,
            wo_a: dense.resolve(arena, &format!("{lp}.attn.wo_a"))?,
            wo_b: dense.resolve(arena, &format!("{lp}.attn.wo_b"))?,
            attn_sink,
            compressor,
            indexer,
            win_cache_slot: local_i,
            comp_cache_slot,
            moe,
        });
    }

    Ok(BoundStageLayers {
        layers,
        owned_bias_vl,
        num_c2_states,
        local_idx_heads,
        idx_dim,
    })
}

/// In-place GPU MXFP4 -> QPN + Dense FP8_BLOCK32 -> QPN8 Volta TensorCore prepack
/// (zero extra persistent VRAM; ~3x faster HMMA884 for decode/verify M<=48).
#[allow(clippy::too_many_arguments)]
pub(super) fn prepack_stage_weights(
    sess: &Session,
    layers: &mut [DeepseekV41Layer],
    d_workspace: &DeviceBuffer,
    local_o_groups: i32,
    o_lora_rank: i32,
    num_experts: i32,
    hidden_size: i32,
    moe_inter_local: i32,
    stream: OnecatStream,
) -> Result<usize> {
    let can_qpn8_wo_a = local_o_groups <= 1 || (o_lora_rank % 32) == 0;
    let mut qpn8_prepacked_count = 0usize;

    for layer in layers {
        if prepack_fp8_qpn8_in_place(&mut layer.wq_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wq_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wkv, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if can_qpn8_wo_a && prepack_fp8_qpn8_in_place(&mut layer.wo_a, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.wo_b, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_gate_up, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if prepack_fp8_qpn8_in_place(&mut layer.moe.shared_down, d_workspace, stream)? {
            qpn8_prepacked_count += 1;
        }
        if let Some(idx) = &mut layer.indexer {
            if prepack_fp8_qpn8_in_place(&mut idx.wq_b, d_workspace, stream)? {
                qpn8_prepacked_count += 1;
            }
            if let Some(wk) = &mut idx.wk
                && prepack_fp8_qpn8_in_place(wk, d_workspace, stream)?
            {
                qpn8_prepacked_count += 1;
            }
        }
        if let Some(engram) = &mut layer.engram {
            qpn8_prepacked_count +=
                usize::from(engram_prepack_wkv_qpn8(engram, d_workspace, stream)?);
            for peer in engram.peers.iter_mut().flatten() {
                qpn8_prepacked_count +=
                    usize::from(engram_prepack_wkv_qpn8(peer, d_workspace, stream)?);
            }
        }
        if layer.moe.qpn_prepacked {
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: DeviceMutPtr::from_raw_u64(layer.moe.w13_codes.as_u64())
                        .as_mut_ptr(),
                    scales_inout: DeviceMutPtr::from_raw_u64(layer.moe.w13_scales.as_u64())
                        .as_mut_ptr(),
                    gscales_out: DeviceMutPtr::from_buf(&layer.moe.w13_gscales)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: d_workspace.as_mut_ptr(),
                    workspace_bytes: d_workspace.len(),
                    num_experts,
                    n_rows: 2 * moe_inter_local,
                    k_cols: hidden_size,
                },
                stream,
            )?;
            ops_moe::moe_mxfp4_qpn_prepack(
                sess,
                &OnecatMoeMxfp4PrepackDesc {
                    codes_inout: DeviceMutPtr::from_raw_u64(layer.moe.w2_codes.as_u64())
                        .as_mut_ptr(),
                    scales_inout: DeviceMutPtr::from_raw_u64(layer.moe.w2_scales.as_u64())
                        .as_mut_ptr(),
                    gscales_out: DeviceMutPtr::from_buf(&layer.moe.w2_gscales)
                        .as_typed_mut_ptr::<f32>(),
                    workspace: d_workspace.as_mut_ptr(),
                    workspace_bytes: d_workspace.len(),
                    num_experts,
                    n_rows: hidden_size,
                    k_cols: moe_inter_local,
                },
                stream,
            )?;
        }
    }

    Ok(qpn8_prepacked_count)
}
