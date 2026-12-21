// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepseekV41Rank initialization, topology resolution, and VRAM buffer allocation.
// onecat-loc-exempt: one load-order constructor (topology, per-rank switches, VRAM buffers); see tools/v2/loc_allowlist.txt

use std::sync::Mutex;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, PinnedBuf, Session, Stream, device_query};
use onecat_plan::{AccelDecision, ModelConfig, SM70ExecutionPlan, SpecAccelPolicy};
use onecat_weights::WeightArena;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::{
    LmHeadConfig, LmHeadWeight, StepDeviceStaging, StepStagingConfig, UnifiedLmHead,
    resolve_max_batch,
};

use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};
use super::dspark_reserve::dspark_kv_reserve;
use super::engram_full::alloc_engram_full;
use super::engram_host::{EngramDmaRing, load_shared_engram_host};
use super::engram_late::EngramLateRank;
use super::exl3_dense::for_each_exl3_dense_fp16;
use super::localidx::LocalIdx;
use super::types::{
    DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_VERIFY_K, DSV41_CAND_TOPK_BLOCKS,
    DSV41_DCP_CHUNK_ROWS, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, DSV41_INDEX_TOPK,
    DSV41_PREFIX_SNAPSHOT_SLOTS_MAX, DSV41_TOPK_FLAG_DETERMINISTIC, DSV41_WIN_RING_LEN,
    PP_ASYNC_MAX_TOKENS, PipelineStageConfig, SPEC_HIST_ROWS, dsv41_engram_channel,
    resolve_dsv41_prefix_snapshot_slots,
};
use super::weights::{BoundStageLayers, StageKvTopology, bind_stage_layers, prepack_stage_weights};
use super::win_rings::{
    WinRings, kv_bytes_per_phys_block, kv_floor_for, ring_charged_bytes, usable_kv_blocks_for,
};
use super::{DeepseekV41Rank, EngramChannel};
use onecat_weights::official_dense::{Dsv41DenseSource, OfficialDenseSource};

impl DeepseekV41Rank {
    pub fn new(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
    ) -> Result<Self> {
        Self::new_with_pp(sess, arena, model_cfg, plan, rank, None)
    }

    pub fn new_with_pp(
        sess: &Session,
        arena: WeightArena,
        model_cfg: &ModelConfig,
        plan: &SM70ExecutionPlan,
        rank: usize,
        pp_cfg: Option<PipelineStageConfig>,
    ) -> Result<Self> {
        let tp_size = plan.tp_size.max(1);
        // Diagnostic captures (ONECAT_DSV41_*_DUMP_*) are eager only: refuse the load if one is armed
        // with CUDA graphs on, or if a value does not parse (auditor CHECKPOINT-6 1.1).
        super::diag_capture::check_at_load(plan.enable_cudagraph, rank)?;
        super::layer_probe::check_at_load(plan.enable_cudagraph, rank)?; // W18 probe: eager only
        super::engram_peer::maybe_start_engram_peer_server();
        super::route_log::check_at_load(plan.enable_cudagraph, rank, tp_size)?; // W9: eager only
        let dcp_size = plan.dcp_size.max(1).min(tp_size);
        let dcp_rank = plan.dcp_rank(rank);
        let mut vt = super::vram_trace::VramTrace::new(sess, rank);
        let (pp_recv_comm, pp_send_comm, pp_recv_peer, pp_send_peer, pp_stage, pp_size) =
            match pp_cfg {
                Some(cfg) => (
                    cfg.pp_recv_comm,
                    cfg.pp_send_comm,
                    cfg.pp_recv_peer,
                    cfg.pp_send_peer,
                    cfg.pp_stage,
                    cfg.pp_size.max(1),
                ),
                None => {
                    let st = arena.header.reserved as usize;
                    (
                        None,
                        None,
                        st.saturating_sub(1) as i32,
                        (st + 1) as i32,
                        st,
                        plan.pp_size.max(1),
                    )
                }
            };

        let cfg_total_layers = model_cfg.num_hidden_layers.max(1);
        let scan_limit = cfg_total_layers.max(40);
        let mut present_layers = Vec::new();
        for i in 0..scan_limit {
            if arena.has(&format!("layers.{i}.attn_norm.weight")) {
                present_layers.push(i);
            }
        }
        let Some(&start_layer) = present_layers.first() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let Some(&last_layer) = present_layers.last() else {
            bail!("DeepseekV41Rank: no `layers.*.attn_norm.weight` tensors found in WeightArena");
        };
        let end_layer = last_layer + 1;
        let total_layers = cfg_total_layers.max(end_layer);
        if end_layer - start_layer != present_layers.len() {
            bail!(
                "DeepseekV41Rank: non-contiguous stage layers {:?} in WeightArena",
                present_layers
            );
        }

        // Dense projection store: empty for the official FP8 `.1cw` (everything resolves from the arena).
        // EXL3 checkpoints (`ONECAT_EXL3_DIR`): the EXL3 loader dequantises every dense linear of this rank to
        // FP16 and hands it to `DenseStore::insert_fp16` here, BEFORE the routed experts are loaded (VRAM peak);
        // the store converts it to `ONECAT_DSV41_DENSE_FORMAT` (fp16 | fp8 (default) | int8).
        // Option X (`ONECAT_DSV41_DENSE_SOURCE=official`, `ONECAT_DSV41_OFFICIAL_DENSE_DIR`): the official FP8
        // dense tensors of this rank are inserted first, unchanged; the EXL3 loader then skips every prefix
        // already in the store (`DenseStore::contains`).
        let dense_format = Dsv41DenseFormat::from_env()?;
        // W20 `ONECAT_DSV41_LMHEAD_MAIN` (lm_head_main.rs): checked here, before any weight is read.
        let head_main = super::lm_head_main::from_env(
            super::spec::SpecConfig::from_env()?.mode == super::spec::SpecMode::Off,
        )?;
        let head_int8 = head_main == super::lm_head_main::HeadMain::Int8;
        let mut dense_store =
            DenseStore::new(dense_format, DSV41_WO_A_GROUP_ROWS).with_head_int8(head_int8);
        let mut blocks = super::weight_block::WeightBlocks::from_env()?;
        if let Dsv41DenseSource::Official(dir) = Dsv41DenseSource::from_env()? {
            if arena.has(&format!("layers.{start_layer}.attn.wq_a.weight")) {
                bail!(
                    "ONECAT_DSV41_DENSE_SOURCE=official: the arena already holds the official dense \
                     tensors (official `.1cw`); option X is for EXL3 checkpoints"
                );
            }
            let src = OfficialDenseSource::open(&dir)?;
            let load_stream = sess.compute_stream();
            let tp_rank = rank % tp_size;
            let mut n = 0;
            for l in start_layer..end_layer {
                n += dense_store.load_official_layer(
                    sess,
                    &src,
                    l,
                    tp_size,
                    tp_rank,
                    load_stream,
                )?;
                dense_store.move_to_block(sess, blocks.as_mut(), false, load_stream)?;
            }
            info!(
                rank,
                tp_rank,
                tp_size,
                tensors = n,
                dir = %dir.display(),
                "DeepSeek-V4.1 option X: official dense tensors loaded"
            );
        }
        let (exl3_src, nodcp) = super::nodcp::open_source(rank, tp_size, dcp_size)?; // W18 switch
        if let Some((st, lins, ..)) = exl3_src.as_ref() {
            // One FP16 tensor at a time -> `insert_fp16` converts and frees it (VRAM peak).
            // Skipped: `layers.{1,14}.engram.*` (Engram sidecar, optb/engram) and every prefix option X
            // already inserted (skip and sink never run at the same time, hence the RefCell).
            let has_head = pp_size <= 1 || pp_stage + 1 >= pp_size;
            let load_stream = sess.compute_stream();
            let store = std::cell::RefCell::new(&mut dense_store);
            for_each_exl3_dense_fp16(
                sess,
                st,
                lins,
                start_layer..end_layer,
                has_head,
                tp_size,
                rank,
                load_stream,
                |canonical| nodcp && onecat_exl3::plan::dsv41_nodcp_replicated(canonical),
                |canonical| canonical.contains(".engram.") || store.borrow().contains(canonical),
                |prefix, rows, cols, buf| {
                    let mut store = store.borrow_mut();
                    store.insert_fp16(sess, prefix, rows, cols, buf, load_stream)?;
                    store.move_to_block(sess, blocks.as_mut(), false, load_stream)
                },
            )?;
        }
        dense_store.move_to_block(sess, blocks.as_mut(), true, sess.compute_stream())?;
        dense_store.finish(rank);
        vt.mark("dense store (EXL3 -> dense format, incl. lm_head FP16 shard)");
        let dense = &dense_store;

        // Derive runtime dimensions directly from loaded arena weights.
        let first_lp = format!("layers.{start_layer}");
        let wq_a_0 = dense.resolve(&arena, &format!("{first_lp}.attn.wq_a"))?;
        let wq_b_0 = dense.resolve(&arena, &format!("{first_lp}.attn.wq_b"))?;
        let wkv_0 = dense.resolve(&arena, &format!("{first_lp}.attn.wkv"))?;
        let wo_a_0 = dense.resolve(&arena, &format!("{first_lp}.attn.wo_a"))?;
        let hc_fn_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.hc_attn_fn"))?;
        let gate_0 = LinearWeight::resolve(&arena, &format!("{first_lp}.ffn.gate"))?;
        let sh_down_0 =
            dense.resolve(&arena, &format!("{first_lp}.ffn.shared_experts.down_proj"))?;
        // EXL3 checkpoints (`ONECAT_EXL3_DIR`) keep routed experts out of the .1cw arena.
        let w13_shape_0: Vec<i64> = arena
            .get_opt(&format!("{first_lp}.ffn.experts.w13.weight"))
            .map(|(m, _)| m.shape.clone())
            .unwrap_or_default();

        let hidden_size = wq_a_0.in_features();
        let q_lora_rank = wq_a_0.out_features();
        let kv_lora_rank = wkv_0.out_features();
        let head_dim = kv_lora_rank; // 512
        let local_q_heads = (wq_b_0.out_features() / head_dim).max(1);
        let hc_count = (hc_fn_0.in_features() / hidden_size).max(1);
        let wo_a_in_dim = wo_a_0.in_features();
        let wo_a_out_dim = wo_a_0.out_features();
        let q_flat_dim = local_q_heads * head_dim;
        let local_o_groups = if wo_a_in_dim > 0 && q_flat_dim % wo_a_in_dim == 0 {
            (q_flat_dim / wo_a_in_dim).max(1)
        } else {
            1
        };
        let o_lora_rank = (wo_a_out_dim / local_o_groups).max(1);
        if let LinearWeight::Int8Qpn8 { block_rows, n, .. } = wo_a_0
            && local_o_groups > 1
            && block_rows != o_lora_rank
        {
            bail!(
                "DeepseekV41Rank: INT8-QPN8 wo_a has scale blocks of {block_rows} rows (n={n}); grouped \
                 wo_a needs one block per group of o_lora_rank={o_lora_rank} rows"
            );
        }

        let num_experts = gate_0.out_features();
        let top_k = if model_cfg.num_experts_per_tok > 0 {
            model_cfg.num_experts_per_tok as i32
        } else {
            6
        };
        let exl3_inter_split = std::env::var_os("ONECAT_EXL3_DIR").is_some_and(|v| !v.is_empty())
            && std::env::var("ONECAT_EXL3_EXPERT_SPLIT").as_deref() != Ok("ep")
            && tp_size <= 2;
        let moe_inter_local = if w13_shape_0.len() >= 2 {
            (w13_shape_0[1] / 2) as i32
        } else if exl3_inter_split || std::env::var_os("ONECAT_EXL3_DIR").is_none() {
            (model_cfg.moe_intermediate_size / tp_size).max(1) as i32
        } else {
            // Expert-parallel EXL3: every local expert is whole.
            model_cfg.moe_intermediate_size.max(1) as i32
        };
        let shared_inter_local = sh_down_0.in_features();
        let vocab_size = model_cfg.vocab_size as i32;
        let block_size = plan.block_size as i32;

        // Stage boundary weights
        let embed_vp_src = arena.get_opt("embed_tokens.vp.weight").map(|(m, p)| {
            (
                DevicePtr::from_raw(p),
                m.shape.first().copied().unwrap_or(0) as usize,
            )
        });
        let embed_tokens = match embed_vp_src {
            Some((p, _)) => p,
            None => arena
                .get_opt("embed_tokens.weight")
                .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p)),
        };
        let final_norm = arena
            .get_opt("norm.weight")
            .map_or(DevicePtr::null(), |(_, p)| DevicePtr::from_raw(p));
        // EXL3 checkpoints: the FP16 head shard comes from the dense store, not the arena.
        // `ONECAT_DSV41_LMHEAD_MAIN=int8`: the store holds it as INT8-QPN8 and kept no FP16 copy.
        let head_src = match (arena.get_opt("lm_head.weight"), dense.get("lm_head")) {
            (Some(_), _) if head_int8 => bail!(
                "{}=int8: this checkpoint's lm_head lies in the .1cw arena; only the EXL3 dense store converts it",
                super::lm_head_main::ENV
            ),
            (Some((meta, p)), _) => Some((
                LmHeadWeight::RawFp16(DevicePtr::from_raw(p)),
                meta.shape.first().copied().unwrap_or(vocab_size as i64) as i32,
            )),
            (None, Some(LinearWeight::Fp16 { weight, n, .. })) if !head_int8 => {
                Some((LmHeadWeight::RawFp16(*weight), *n))
            }
            (
                None,
                Some(
                    w @ LinearWeight::Int8Qpn8 {
                        n, k, block_rows, ..
                    },
                ),
            ) if head_int8 => {
                if *block_rows != *n || *k != hidden_size {
                    bail!(
                        "lm_head INT8-QPN8: expected one scale block of [{n}, {hidden_size}], got {w:?}"
                    );
                }
                let (f16, codes, scales) =
                    super::lm_head_main::head_bytes(*n as usize, *k as usize);
                info!(
                    rank,
                    rows = *n,
                    cols = *k,
                    int8_mib = format!("{:.1}", (codes + scales) as f64 / 1048576.0),
                    fp16_mib_not_kept = format!("{:.1}", f16 as f64 / 1048576.0),
                    "W20 lm_head main int8: the INT8-QPN8 head computes every logit, the FP16 shard was freed"
                );
                Some((LmHeadWeight::Linear(*w), *n))
            }
            (None, Some(other)) => bail!(
                "lm_head from the EXL3 dense store must be {}, got {other:?}",
                if head_int8 { "INT8-QPN8" } else { "FP16" }
            ),
            (None, None) => None,
        };
        let (lm_head_weight, lm_head_vocab_local, lm_head_vocab_offset, lm_head_sharded) =
            match head_src {
                Some((w, n)) => {
                    if n == vocab_size {
                        (w, vocab_size, 0, false)
                    } else if n > 0 && n * (tp_size as i32) == vocab_size {
                        (w, n, (rank as i32) * n, true)
                    } else {
                        bail!(
                            "unexpected lm_head.weight dim0={n} for vocab_size={vocab_size} tp={tp_size}"
                        );
                    }
                }
                None => (LmHeadWeight::Inactive, 0, 0, false),
            };

        let max_batch = resolve_max_batch(plan);
        let dummy_state_slot = max_batch as i32;
        let active_state_slots = max_batch + 1;
        let prefix_slot_start = dummy_state_slot + 1;
        let max_engram_host_slots =
            if plan.enable_prefix_cache && plan.scheduler.pd_role != onecat_plan::PdRole::Decode {
                active_state_slots + DSV41_PREFIX_SNAPSHOT_SLOTS_MAX
            } else {
                active_state_slots
            };
        let max_step_tokens = plan.prefill_chunk.max(max_batch).max(256);
        let max_blocks_per_seq_cap = plan.max_context.div_ceil(plan.block_size) + 1;
        super::flag_combos::check(plan.hicache_cpu_gb, |k| std::env::var(k).ok())?;
        let (graph_max_kv_len, long_graph_max_kv_len) =
            super::long_graph::resolve_capture_lens(rank, plan.max_context)?;
        let max_comp_cap = plan.max_context.max(32768);
        let idx_score_stride = ((max_comp_cap / dcp_size) + (max_comp_cap / 4) + 2048)
            .min(max_comp_cap)
            .max((DSV41_CAND_TOPK_BLOCKS as usize) * 8)
            .next_multiple_of(64);
        // Size Q/W/Pairs AllGather buffers for up to 192 rows (<= 12 MiB < 16 MiB NVLink P2P
        // limit, covers C=32xK=6 verify in 1 chunk and cuts 4096-tok prefill chunks by 2.6x!).
        // `d_idx_scores` is dynamically strided by `active_score_stride` per step.
        let idx_score_chunk_rows = DSV41_DCP_CHUNK_ROWS.min(max_step_tokens.max(16));
        let idx_score_buf_elems = super::vram_fit::idx_score_elems_from_env(
            idx_score_stride,
            idx_score_chunk_rows,
            plan.max_context,
        )?;
        let engram_gather_chunk_rows = max_batch.max(256).min(max_step_tokens);
        let idx_topk = DSV41_INDEX_TOPK;

        let StageKvTopology {
            mut comp_cache_ratios,
            mut kv_source_to_slot,
            import_kv_source,
            import_topk,
            export_kv_source,
            export_topk,
            has_cand_source_stage,
            has_cand_consumer_stage,
            export_cand_blocks,
            import_cand_blocks,
        } = StageKvTopology::resolve(start_layer, end_layer, total_layers);

        let stream = sess.compute_stream();
        let mut engram_channels = Vec::new();
        for layer in start_layer..end_layer {
            if let Some(ch) = dsv41_engram_channel(layer) {
                engram_channels.push(EngramChannel {
                    layer,
                    host: load_shared_engram_host(&model_cfg.sources, ch, max_engram_host_slots)?,
                    raw: sess.alloc_zeroed(
                        max_step_tokens * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                        stream,
                    )?,
                    pending: Mutex::new(None),
                    dma_ring: EngramDmaRing::new(sess)?,
                });
            }
        }
        vt.mark("engram channels");

        let BoundStageLayers {
            mut layers,
            owned_bias_vl,
            num_c2_states,
            local_idx_heads,
            idx_dim,
        } = bind_stage_layers(
            sess,
            &arena,
            dense,
            &model_cfg.sources.model_dir,
            start_layer,
            end_layer,
            rank,
            tp_size,
            hidden_size,
            num_experts,
            moe_inter_local,
            &engram_channels,
            exl3_src.as_ref(),
            nodcp.then_some(model_cfg.sources.pack_dir.as_path()),
            blocks.as_mut(),
            &mut comp_cache_ratios,
            &mut kv_source_to_slot,
            stream,
        )?;
        vt.mark("bind_stage_layers (routed EXL3 experts, indexer, compressor, hc)");

        // Dual RoPE caches: window (base=10k) and compressed (base=160k YaRN).
        let max_rope_pos = plan.max_context.max(16384) as i32;
        let window_rope_cache = sess.alloc_buffer((max_rope_pos as usize) * 64 * 4)?;
        let compressed_rope_cache = sess.alloc_buffer((max_rope_pos as usize) * 64 * 4)?;
        ops_mla::rope_init_cache(
            DeviceMutPtr::from_buf(&window_rope_cache),
            max_rope_pos,
            false,
            stream,
        )?;
        ops_mla::rope_init_cache(
            DeviceMutPtr::from_buf(&compressed_rope_cache),
            max_rope_pos,
            true,
            stream,
        )?;

        // Allocate scratch buffers BEFORE KV caches so we can size KV caches to actual free VRAM!
        let d_hidden_fp32 =
            sess.alloc_buffer(max_step_tokens * (hc_count as usize) * (hidden_size as usize) * 4)?;
        let d_pre_a = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_pre_b = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_post_fp32 = sess.alloc_buffer(max_step_tokens * 4 * 4)?;
        let d_comb_fp32 = sess.alloc_buffer(max_step_tokens * 16 * 4)?;
        let hc_ws_floats = (max_step_tokens * 160).max(max_step_tokens + 64 * 80 * 26);
        let d_hc_mixes_ws = sess.alloc_buffer(hc_ws_floats * 4)?;

        let d_block_in = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;
        let d_block_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_q_latent = sess.alloc_buffer(max_step_tokens * (q_lora_rank as usize) * 2)?;
        let d_q_full = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_kv_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_comp_latent = sess.alloc_buffer(max_step_tokens * (kv_lora_rank as usize) * 2)?;
        let d_c2_kv_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_c2_score_fp32 = if num_c2_states > 0 {
            sess.alloc_buffer(max_step_tokens * 512 * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let max_verify_tokens =
            (max_batch * DSPARK_VERIFY_K).max(DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE);
        let mut c2_verify_hists = Vec::with_capacity(num_c2_states);
        let mut c2_slot_hists = Vec::with_capacity(num_c2_states);
        for _ in 0..num_c2_states {
            c2_verify_hists.push(sess.alloc_zeroed(max_verify_tokens * 2 * 512 * 4, stream)?);
            // Only active sequence slots `[0..=dummy_state_slot]` use verify rollback history.
            c2_slot_hists.push(
                sess.alloc_zeroed(active_state_slots * SPEC_HIST_ROWS * 2 * 512 * 4, stream)?,
            );
        }
        let max_kv_copy_pairs = (max_batch * 2).max(16);
        let d_kv_copy_src = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;
        let d_kv_copy_dst = sess.alloc_zeroed(max_kv_copy_pairs * 4, stream)?;
        let h_kv_copy_src = PinnedBuf::zeroed(max_kv_copy_pairs)?;
        let h_kv_copy_dst = PinnedBuf::zeroed(max_kv_copy_pairs)?;

        let d_attn_out = sess.alloc_buffer(max_step_tokens * (q_flat_dim as usize) * 2)?;
        let d_o_mid = sess.alloc_buffer(max_step_tokens * (wo_a_out_dim as usize) * 2)?;
        let has_any_indexer = layers.iter().any(|l| l.indexer.is_some());
        let idx_q_row = (local_idx_heads as usize) * (idx_dim as usize) * 2;
        let idx_qw_row = idx_q_row + (local_idx_heads as usize) * 4;
        let d_idx_q = if has_any_indexer {
            sess.alloc_buffer(max_step_tokens * idx_qw_row)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_k = sess.alloc_buffer(max_step_tokens * (idx_dim as usize) * 2)?;
        let d_idx_q_weights = if has_any_indexer {
            sess.alloc_buffer(max_step_tokens * (local_idx_heads as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_q_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * idx_qw_row)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_w_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * (local_idx_heads as usize) * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_scores = if has_any_indexer {
            sess.alloc_buffer(idx_score_buf_elems * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_blk_max = if has_cand_source_stage {
            sess.alloc_buffer((idx_score_buf_elems / 8) * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_owned_lb = if has_any_indexer {
            sess.alloc_buffer(max_batch * max_blocks_per_seq_cap * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_owned_counts = if has_any_indexer {
            sess.alloc_buffer(max_batch * 4)?
        } else {
            sess.alloc_buffer(0)?
        };
        let max_topk_pairs = (DSV41_CAND_TOPK_BLOCKS as usize).max(idx_topk as usize);
        let d_idx_pairs_local = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(idx_score_chunk_rows * max_topk_pairs * 8)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_pairs_ag = if has_any_indexer && dcp_size > 1 {
            sess.alloc_buffer(dcp_size * idx_score_chunk_rows * max_topk_pairs * 8)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_idx_topk = sess.alloc_zeroed(max_step_tokens * (idx_topk as usize) * 4, stream)?;
        let d_cand_blocks = if has_cand_source_stage
            || has_cand_consumer_stage
            || export_cand_blocks
            || import_cand_blocks
        {
            sess.alloc_zeroed(
                max_step_tokens * (DSV41_CAND_TOPK_BLOCKS as usize) * 4,
                stream,
            )?
        } else {
            sess.alloc_buffer(0)?
        };

        // Pre-allocated DCP attention scratch buffers (192-tok chunk covers C=32xK=6 in 1 chunk!).
        let dcp_chunk = DSV41_DCP_CHUNK_ROWS.min(max_step_tokens).max(1);
        let dcp_o_slice = dcp_chunk * (local_q_heads as usize) * (head_dim as usize) * 2;
        let dcp_slot_bytes =
            (dcp_o_slice + dcp_chunk * (local_q_heads as usize) * 4).next_multiple_of(16);
        let d_dcp_q_ag = if dcp_size > 1 {
            sess.alloc_buffer(dcp_size * dcp_o_slice)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_dcp_o_lse_send = sess.alloc_buffer(dcp_size * dcp_slot_bytes)?;
        let d_dcp_o_lse_recv = if dcp_size > 1 {
            sess.alloc_buffer(dcp_size * dcp_slot_bytes)?
        } else {
            sess.alloc_buffer(0)?
        };

        let d_router_logits =
            sess.alloc_buffer((max_step_tokens * 4).max(64 * 8) * (num_experts as usize))?;
        let d_expert_ids = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_expert_weights = sess.alloc_buffer(max_step_tokens * (top_k as usize) * 4)?;
        let d_moe_out_fp32 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 4)?;
        let d_shared_gate_up =
            sess.alloc_buffer(max_step_tokens * 2 * (shared_inter_local as usize) * 2)?;
        let d_shared_mid =
            sess.alloc_buffer(max_step_tokens * (shared_inter_local as usize) * 2)?;
        let d_shared_out_fp16 = sess.alloc_buffer(max_step_tokens * (hidden_size as usize) * 2)?;

        let has_stage_engram = layers.iter().any(|l| l.engram.is_some());
        let engram_local_cols = (5 * (hidden_size as usize)) / tp_size;
        let d_engram_emb = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * 6144 * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_engram_local = if has_stage_engram {
            sess.alloc_buffer(max_step_tokens * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };
        let any_peers = layers
            .iter()
            .any(|l| l.engram.as_ref().is_some_and(|e| !e.peers.is_empty()));
        let d_engram_full =
            alloc_engram_full(sess, any_peers, tp_size, max_step_tokens, engram_local_cols)?;
        let d_engram_gathered = if has_stage_engram && tp_size > 1 {
            sess.alloc_buffer(tp_size * engram_gather_chunk_rows * engram_local_cols * 2)?
        } else {
            sess.alloc_buffer(0)?
        };

        let has_recv = start_layer > 0;
        let has_send = end_layer < total_layers;
        let recv_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            import_kv_source.is_some(),
            import_topk,
            idx_topk as usize,
            import_cand_blocks,
        );
        let send_per_tok = Self::pp_bytes_per_token(
            hidden_size as usize,
            hc_count as usize,
            export_kv_source.is_some(),
            export_topk,
            idx_topk as usize,
            export_cand_blocks,
        );
        let d_pp_recv = if has_recv && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * recv_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_pp_send = if has_send && pp_size > 1 {
            sess.alloc_zeroed(max_step_tokens * send_per_tok, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let async_pp_tokens = PP_ASYNC_MAX_TOKENS.min(max_step_tokens);
        let d_pp_recv_ring = if has_recv && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * recv_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_pp_send_ring = if has_send && pp_size > 1 && rank == 0 {
            [
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
                sess.alloc_zeroed(async_pp_tokens * send_per_tok, stream)?,
            ]
        } else {
            [sess.alloc_buffer(0)?, sess.alloc_buffer(0)?]
        };
        let d_export_kv = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 512 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };
        let d_export_idx_k = if export_kv_source.is_some() {
            sess.alloc_zeroed(max_step_tokens * 128 * 2, stream)?
        } else {
            sess.alloc_buffer(0)?
        };

        vt.mark("step activations (attention, indexer, DCP, MoE, Engram, PP)");
        let embed_vp = match embed_vp_src {
            Some((table, rows)) => {
                if plan.mtp_steps > 0 {
                    bail!(
                        "vocab-parallel embedding (embed_tokens.vp.weight) is not wired for MTP / DSpark"
                    );
                }
                let vp = super::embed_vp::EmbedVocabParallel::new(
                    sess,
                    table,
                    rows,
                    vocab_size as usize,
                    tp_size,
                    rank % tp_size,
                    max_step_tokens,
                    stream,
                )?;
                info!(
                    rank,
                    rows, "DeepSeek-V4.1 vocab-parallel embedding (TP rows + zero row)"
                );
                Some(vp)
            }
            None => None,
        };
        let has_lm_head = lm_head_weight.is_active();
        let mut lm_head = UnifiedLmHead::new(
            sess,
            LmHeadConfig {
                rank,
                tp_size,
                vocab_size,
                hidden_size,
                vocab_local: lm_head_vocab_local,
                vocab_offset: lm_head_vocab_offset,
                sharded: lm_head_sharded,
                max_logit_rows: max_verify_tokens,
                max_full_logit_rows: max_batch,
                max_last_hidden_rows: max_verify_tokens,
                alloc_packed_argmax: false,
                alloc_verify_tokens: if has_lm_head {
                    max_verify_tokens.max(64)
                } else {
                    0
                },
                lm_head_policy: plan.accel.lm_head.policy,
                top1_policy: plan.accel.lm_head_top1.policy,
                weight: lm_head_weight,
            },
            stream,
        )?;
        vt.mark("lm_head buffers");
        // `ONECAT_DSV41_LMHEAD_COPIES=all (default) | int8 | none`: the INT8 (QPN8) and INT4 (QPN4)
        // packed copies of the FP16 head shard are read only by the speculative candidate selector
        // (`blocks/spec_selector.rs`; QPN4 only at hidden 2048/2560, never at 5120). With MTP / DSpark
        // off, `none` saves ~245 MiB per rank at TP4 (32,320 x 5,120); `int8` drops the INT4 copy.
        if has_lm_head {
            match std::env::var("ONECAT_DSV41_LMHEAD_COPIES").as_deref() {
                Ok("none") => info!(rank, "DeepSeek-V4.1 lm_head QPN8/QPN4 copies skipped"),
                Ok("int8") => lm_head.init_qpn8_qpn4_heads(sess, false, stream)?,
                Ok("all") | Err(_) => lm_head.init_qpn8_qpn4_heads(sess, true, stream)?,
                Ok(other) => {
                    bail!("ONECAT_DSV41_LMHEAD_COPIES={other}: expected all | int8 | none")
                }
            }
        }
        vt.mark("lm_head QPN8/QPN4 copies");
        let moe_ws_need = max_step_tokens
            * (top_k as usize)
            * ((moe_inter_local as usize)
                + (hidden_size as usize).max(2 * moe_inter_local as usize))
            * 2
            + 8 * 1024 * 1024;
        let ws_default = (160 * 1024 * 1024).max(moe_ws_need.min(320 * 1024 * 1024));
        let ws_alloc_bytes = super::vram_fit::workspace_bytes_from_env(ws_default)?;
        super::vram_fit::check_and_log(
            rank,
            embed_vp.is_some(),
            idx_score_buf_elems,
            ws_alloc_bytes,
        )?;
        let d_workspace = sess.alloc_buffer(ws_alloc_bytes)?;
        let d_shared_workspace = sess.alloc_buffer(16 * 1024 * 1024)?;
        let shared_stream = Stream::new(sess, false)?;
        let ev_shared_start = Event::new(sess, false)?;
        let ev_shared_done = Event::new(sess, false)?;
        vt.mark("MoE workspace + shared workspace");
        // `ONECAT_DSV41_DENSE_GEMV=x`: opt-in M <= 8 FP8-QPN8 GEMV (dense_gemv.rs). Default: off, nothing allocated.
        let dense_gemv_x = super::dense_gemv::DenseGemvX::from_env(sess, stream)?;
        vt.mark("dense GEMV m8x partials + counters");

        let qpn8_prepacked_count = prepack_stage_weights(
            sess,
            &mut layers,
            &d_workspace,
            local_o_groups,
            o_lora_rank,
            num_experts,
            hidden_size,
            moe_inter_local,
            stream,
        )?;
        vt.mark("prepack (in place)");

        // Size prefix snapshot slots dynamically from post-load free VRAM before INT8 KV.
        // `ONECAT_DSV41_KV_HEADROOM_MIB` overrides the KV-sizing reserve: the 5 GiB / 2 GiB defaults
        // leave no KV blocks when ~28-29 GiB of an EXL3 checkpoint sits on a 32 GB V100.
        let headroom_bytes: u64 = std::env::var("ONECAT_DSV41_KV_HEADROOM_MIB")
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|mib| mib << 20)
            .unwrap_or(if has_lm_head {
                5_368_709_120
            } else {
                2_147_483_648
            });
        // Spec dspark: the drafter loads after this sizing, so its planned bytes stay out of the
        // ring/KV budget here and the headroom keeps its meaning (`dspark_reserve.rs`).
        let drafter_reserve =
            dspark_kv_reserve(rank, tp_size, hidden_size as usize, active_state_slots)?;
        let headroom_bytes = headroom_bytes + drafter_reserve.total();
        // `ONECAT_DSV41_DETERMINISTIC_TOPK=1`: the indexer's local top-k never takes the multi-CTA path (rows <= 32,
        // score stride > 4096), whose above-pivot output order depends on CTA scheduling. Default: off.
        let idx_topk_flags: i32 =
            if std::env::var("ONECAT_DSV41_DETERMINISTIC_TOPK").is_ok_and(|v| v.trim() == "1") {
                DSV41_TOPK_FLAG_DETERMINISTIC
            } else {
                0
            };
        info!(
            rank,
            idx_topk_flags, "DeepSeek-V4.1 indexer top-k flags (ONECAT_DSV41_DETERMINISTIC_TOPK)"
        );
        // `ONECAT_DSV41_HOSTGAP=1` (perf, optb/decode-hostgap): overlap the host Engram row fetch with GPU work.
        // Eager steps fetch in the background and wait at the Engram layer (as prefill above 32 tokens already does);
        // graph replay fetches both channels in parallel behind the step_io uploads; ranks copy a ready payload
        // without holding the shared ticket lock. Same rows, same stream order, GPU math unchanged. Default: off.
        let hostgap = std::env::var("ONECAT_DSV41_HOSTGAP").is_ok_and(|v| v.trim() == "1");
        info!(
            rank,
            hostgap, "DeepSeek-V4.1 host-gap overlap (ONECAT_DSV41_HOSTGAP)"
        );
        // W13 lever 3 (ONECAT_PREFILL_LOCALKV, default off: allocates nothing): the shadow is allocated
        // before the prefix-ring and KV sizing, so both (and the DSpark KV floor) see it as used VRAM.
        let localkv = super::localkv::LocalKv::init(
            sess,
            rank,
            &comp_cache_ratios,
            block_size,
            dcp_size,
            pp_size,
            max_blocks_per_seq_cap,
            stream,
        )?;
        let (lb_b, cnt_b) = (d_idx_owned_lb.len(), d_idx_owned_counts.len());
        let localidx = LocalIdx::init(
            sess,
            &localkv,
            &comp_cache_ratios,
            block_size,
            dcp_size,
            dcp_rank,
            lb_b,
            cnt_b,
            stream,
        )?;
        let mut localcopy = super::localcopy::LocalCopy::init(
            sess,
            rank,
            plan,
            &comp_cache_ratios,
            dcp_size,
            pp_size,
            max_batch,
            max_blocks_per_seq_cap,
            long_graph_max_kv_len > 0,
            stream,
        )?;
        let headroom_bytes = headroom_bytes + localcopy.graph_reserve_bytes();
        let pre_ring_info = device_query(sess.device_id())?;
        // `ONECAT_DSV41_PREFIX_SNAPSHOTS=0`: no prefix-snapshot state rings (the scheduler then runs
        // without any prefix reuse, `ModelConfig::allows_kv_prefix_reuse`). Default: on.
        let prefix_snapshots_on =
            std::env::var("ONECAT_DSV41_PREFIX_SNAPSHOTS").map_or(true, |v| v.trim() != "0");
        // DSpark reserve active: prefix slots leave one full context of KV, rings pooled (win_rings.rs).
        let ring_pooled = drafter_reserve.total() > 0;
        let bytes_per_phys_block = kv_bytes_per_phys_block(&comp_cache_ratios, block_size as usize);
        let kv_floor = kv_floor_for(ring_pooled || nodcp, plan, dcp_size, bytes_per_phys_block);
        let num_prefix_slots = prefix_snapshots_on as usize
            * resolve_dsv41_prefix_snapshot_slots(
                plan.enable_prefix_cache && plan.scheduler.pd_role != onecat_plan::PdRole::Decode,
                pre_ring_info.free_vram_bytes,
                headroom_bytes + kv_floor,
                active_state_slots,
                layers.len(),
                num_c2_states,
                plan.scheduler.prefix_state_vram_ratio,
            );
        let total_state_slots = active_state_slots + num_prefix_slots;
        let mut c2_partial_states = Vec::with_capacity(num_c2_states);
        for _ in 0..num_c2_states {
            c2_partial_states.push(sess.alloc_zeroed(total_state_slots * 2 * 512 * 4, stream)?);
        }
        let win_ring_bytes_per_layer = total_state_slots * (DSV41_WIN_RING_LEN as usize) * 512 * 2;
        let ring_layers = layers.len();
        let win_ring_caches = WinRings::alloc(
            sess,
            ring_layers,
            win_ring_bytes_per_layer,
            ring_pooled,
            stream,
        )?;
        vt.mark("prefix snapshot rings + c2 states");

        // Size INT8+DCP KV directly to actual post-load free VRAM (up to 2.25M blocks = 36M tokens),
        // aligned to a multiple of `dcp_size` so all shards are balanced (`usable_kv_blocks_for`).
        let dev_info = device_query(sess.device_id())?;
        let avail_for_kv = dev_info.free_vram_bytes.saturating_sub(headroom_bytes);
        let usable_kv_blocks = usable_kv_blocks_for(avail_for_kv, bytes_per_phys_block, dcp_size);
        info!(
            rank,
            free_mib = dev_info.free_vram_bytes >> 20,
            headroom_mib = headroom_bytes >> 20,
            avail_for_kv_mib = avail_for_kv >> 20,
            bytes_per_phys_block,
            num_prefix_slots,
            active_state_slots,
            ring_mib_per_layer = win_ring_bytes_per_layer >> 20,
            ring_charged_mib =
                ring_charged_bytes(total_state_slots, ring_layers, ring_pooled) >> 20,
            kv_floor_mib = kv_floor >> 20,
            usable_kv_blocks,
            "DeepSeek-V4.1 KV sizing (free after load - ONECAT_DSV41_KV_HEADROOM_MIB)"
        );
        localkv.check_pool(
            usable_kv_blocks,
            block_size as usize,
            plan.max_context,
            usable_kv_blocks as i32,
        )?;
        super::nodcp::check_pool(rank, nodcp, usable_kv_blocks, block_size, plan.max_context)?;
        onecat_plan::VramBudget::require_blocks(usable_kv_blocks + 1, 16)?;
        let dummy_kv_block = usable_kv_blocks as i32;
        localcopy.finish_init(
            block_size,
            dummy_kv_block,
            max_batch,
            usable_kv_blocks,
            stream,
        )?;
        let phys_usable_blocks = usable_kv_blocks / dcp_size;
        let phys_dummy_kv_block = phys_usable_blocks as i32;
        let total_phys_blocks = phys_usable_blocks + 1;

        let mut step_io = StepDeviceStaging::alloc(
            sess,
            &StepStagingConfig {
                max_step_tokens,
                max_batch,
                max_pad_tokens: max_verify_tokens.max(max_batch),
                max_blocks_per_seq_cap,
                dummy_kv_block,
                dummy_state_slot,
                has_slot_mapping: false,
                has_state_slots: true,
                has_token_to_seq: true,
                has_mrope_positions: false,
            },
            stream,
        )?;
        vt.mark("step staging");
        let (has_vision, dsv41_vision) = if start_layer == 0 {
            let mut hv = step_io.attach_vision_from_arena(sess, &arena, hidden_size, stream)?;
            let dv = onecat_vision::deepseek_vit::DeepseekV41VisionTower::try_load_from_model_dir(
                sess,
                &model_cfg.sources.model_dir,
                hidden_size,
                stream,
            )?
            .map(Box::new);
            hv |= dv.is_some();
            (hv, dv)
        } else {
            (false, None)
        };

        let mut comp_kv_i8 = Vec::with_capacity(comp_cache_ratios.len());
        let mut comp_kv_scales = Vec::with_capacity(comp_cache_ratios.len());
        let mut k_idx_i8 = Vec::with_capacity(comp_cache_ratios.len());
        let mut k_idx_scales = Vec::with_capacity(comp_cache_ratios.len());
        for &r in &comp_cache_ratios {
            let comp_bs = (block_size / r.max(1)) as usize;
            comp_kv_i8.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 512, stream)?);
            comp_kv_scales.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 8 * 4, stream)?);
            k_idx_i8.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 128, stream)?);
            k_idx_scales.push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 2 * 4, stream)?);
        }

        ops_mem::stream_sync(stream)?;
        vt.mark("vision + KV pool");
        super::weight_block::WeightBlocks::finish(blocks.as_ref(), rank, stream)?;
        info!(
            rank,
            pp_stage,
            pp_size,
            dcp_size,
            start_layer,
            end_layer,
            local_q_heads,
            usable_kv_blocks,
            phys_kv_blocks = total_phys_blocks,
            kv_tokens = usable_kv_blocks * (block_size as usize),
            num_prefix_slots,
            has_stage_engram,
            has_vision,
            import_kv = import_kv_source.is_some(),
            import_topk,
            import_cand_blocks,
            export_kv = export_kv_source.is_some(),
            export_topk,
            export_cand_blocks,
            qpn8_prepacked_count,
            "initialized exact DeepseekV41Rank (INT8+DCP+Ring+L20Prune)"
        );

        let spec = super::spec::Dsv41Spec::build(
            super::spec::SpecConfig::from_env()?,
            rank,
            max_batch,
            num_prefix_slots,
            pp_size <= 1,
            plan.enable_cudagraph,
        )?;

        let mut accel = plan.accel.clone();
        if accel.spec.policy == SpecAccelPolicy::DSparkMarkov {
            // Downgrade until DSpark sidecar weights are actually loaded via `load_dspark`.
            accel.spec =
                AccelDecision::fallback(SpecAccelPolicy::None, "DSpark5 drafter pack not loaded");
            accel.spec_draft_steps = 0;
        }

        let mut rank_state = Self {
            _arena: arena,
            _dense_store: dense_store,
            rank,
            tp_size,
            dcp_size,
            dcp_rank,
            pp_stage,
            pp_size,
            start_layer,
            end_layer,
            pp_recv_comm,
            pp_send_comm,
            pp_recv_peer,
            pp_send_peer,
            pp_external_io: false,
            accel,
            import_kv_source,
            import_topk,
            import_cand_blocks,
            export_kv_source,
            export_topk,
            export_cand_blocks,
            vocab_size,
            hidden_size,
            hc_count,
            q_lora_rank,
            local_q_heads,
            head_dim,
            o_lora_rank,
            local_o_groups,
            wo_a_in_dim,
            wo_a_out_dim,
            local_idx_heads,
            idx_dim,
            idx_topk,
            num_experts,
            top_k,
            moe_inter_local,
            shared_inter_local,
            block_size,
            max_rope_pos,
            dummy_state_slot,
            prefix_slot_start,
            num_prefix_slots,
            graph_max_kv_len,
            long_graph_max_kv_len,
            idx_score_chunk_rows,
            idx_score_stride,
            engram_gather_chunk_rows,
            usable_kv_blocks,
            dummy_kv_block,
            phys_dummy_kv_block,
            embed_tokens,
            embed_vp,
            vram_rt: super::vram_trace::VramRuntime::new(sess, rank),
            final_norm,
            lm_head,
            step_io,
            layers,
            engram_late: EngramLateRank::init(sess, rank, tp_size, hostgap, &engram_channels)?,
            engram_channels,
            window_rope_cache,
            compressed_rope_cache,
            win_ring_caches,
            comp_kv_i8,
            comp_kv_scales,
            k_idx_i8,
            k_idx_scales,
            comp_cache_ratios,
            c2_partial_states,
            c2_verify_hists,
            c2_slot_hists,
            d_kv_copy_src,
            d_kv_copy_dst,
            h_kv_copy_src,
            h_kv_copy_dst,
            verify_save_c2: false,
            dspark: None,
            spec,
            d_hidden_fp32,
            d_pre_a,
            d_pre_b,
            d_post_fp32,
            d_comb_fp32,
            d_hc_mixes_ws,
            d_block_in,
            d_block_out_fp16,
            d_block_out_fp32,
            d_q_latent,
            d_q_full,
            d_kv_latent,
            d_comp_latent,
            d_c2_kv_fp32,
            d_c2_score_fp32,
            d_attn_out,
            d_o_mid,
            d_idx_q,
            d_idx_k,
            d_idx_q_weights,
            d_idx_q_ag,
            d_idx_w_ag,
            d_idx_scores,
            d_idx_blk_max,
            d_idx_owned_lb,
            d_idx_owned_counts,
            idx_topk_flags,
            hostgap,
            prompt_skip: super::prompt_skip::PromptSkip::new(start_layer, end_layer, total_layers),
            row_owned: super::row_owned::RowOwned::from_env(),
            d_idx_pairs_local,
            d_idx_pairs_ag,
            d_idx_topk,
            d_cand_blocks,
            d_dcp_q_ag,
            d_dcp_o_lse_send,
            d_dcp_o_lse_recv,
            localcopy,
            localkv,
            localidx,
            d_router_logits,
            d_expert_ids,
            d_expert_weights,
            d_moe_out_fp32,
            d_shared_gate_up,
            d_shared_mid,
            d_shared_out_fp16,
            d_engram_emb,
            d_engram_local,
            d_engram_gathered,
            d_engram_full,
            d_pp_recv,
            d_pp_send,
            d_pp_recv_ring,
            d_pp_send_ring,
            d_export_kv,
            d_export_idx_k,
            d_workspace,
            d_shared_workspace,
            shared_stream,
            ev_shared_start,
            ev_shared_done,
            dense_gemv_x,
            _owned_bias_vl: owned_bias_vl,
            step_image_runs: Vec::new(),
            dsv41_vision,
        };
        rank_state.spec_load_drafter_reserved(sess, drafter_reserve)?;
        Ok(rank_state)
    }
}
