// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1-Flash-1017 Exact Architecture Recipe & PP4 x TP4 Runner.
//
// Exact numerical parity with DeepSeek-V4.1-Flash-1017:
//   - Delayed-pre-mix FP32 4-stream mHC Hyper-Connections (20-iter Sinkhorn, eps=1e-20/1e-6)
//   - Dual-table interleaved tail-64 RoPE (window base=10k on layers 0..1; YaRN base=160k on 2..39)
//     + inverse RoPE prior to grouped wo_a -> wo_b output projection
//   - Multi-Head Latent Attention (head_dim=512, K==V, sliding_window=128 + ratio-2/ratio-1
//     compressed KV + TP4-AllReduced causal MLA Indexer top-512 + per-head FP32 attn_sink)
//   - 384-choose-6 MXFP4 UE8M0 MoE (FP32 router logits, sqrtsoftplus + e_score_bias, scale=1.5,
//     swiglu_limit=10.0, FP32 routed sum) + async-overlapped FP8 Shared Expert + TP4 FP32 AllReduce
//   - Node-shared CPU Engram 264B-row pread + GPU FP8 wkv + TP4 AllGather + FP32 4-stream gate
//     on layers 1 (Stage 0) and 14 (Stage 1)
//   - Rank-0 IB NCCL PP4 boundary transfer + local NVLink P2P broadcast (supports both 8,12,12,8
//     KV-boundary-aligned and 10,10,10,10 packs) and per-stage CUDA Graph decode/verify capture.

mod dcp_o_exchange;
pub mod dense_fmt;
mod dense_gemv;
mod diag_capture;
mod dspark;
mod dspark_conf;
mod dspark_exl3;
mod dspark_load;
mod dspark_reserve;
mod embed_vp;
mod engram;
mod engram_ahead;
mod engram_dump;
mod engram_full;
mod engram_host;
mod engram_io;
mod engram_late;
mod engram_peer;
mod exl3_dense;
mod final_stage;
mod flag_combos;
mod forward;
mod host_park;
mod init;
mod kv_fp4_emul;
mod layer_probe;
mod lm_head_main;
mod localcopy;
mod localcopy_plan;
mod localidx;
mod localkv;
mod localkv_plan;
mod localkv_rows;
mod long_graph;
mod microbatch;
mod microbatch_pair;
mod mla;
mod mla_dcp;
mod mla_proj;
mod moe;
mod moe_ar16;
mod moe_dump;
mod moe_exl3;
mod nodcp;
mod pd_kv;
mod pp_io;
mod prompt_lookup;
pub mod prompt_skip;
mod rope_host;
mod route_log;
mod row_owned;
mod spec;
mod spec_graph;
mod spec_lend;
mod spec_lend_vmm;
mod spec_long;
mod spec_lookup;
pub mod spec_multi;
mod spec_phase;
mod spec_prefetch;
pub mod spec_solo;
mod spec_stats;
mod spec_window;
mod stage_graph;
mod topk_dump; // W24 diagnostic: indexer top-512 per decode step, off unless ONECAT_DSV41_TOPK_DUMP_DIR
mod types;
mod verify;
mod vram_fit;
mod vram_trace;
mod weight_block;
mod weights;
mod win_rings;

#[cfg(test)]
mod cand_merge_gpu_check;
#[cfg(test)]
mod cand_order_tests;
#[cfg(test)]
mod dense_gemv_gpu_check;
#[cfg(test)]
mod dense_gpu_check;
#[cfg(test)]
mod dense_official_gpu_check;
#[cfg(test)]
mod engram_tests;
#[cfg(test)]
mod engram_v9c_check;
#[cfg(test)]
mod engram_wkv_tests;
#[cfg(test)]
mod exl3_gpu_check;
#[cfg(test)]
mod lm_head_main_gpu_check;
#[cfg(test)]
mod localcopy_tests;
#[cfg(test)]
mod localkv_tests;
#[cfg(test)]
mod moe_ar16_tests;
#[cfg(test)]
mod prompt_skip_layered_tests;
#[cfg(test)]
mod prompt_skip_marks_tests;
#[cfg(test)]
mod prompt_skip_tests;
#[cfg(test)]
mod tests;

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::{Comm, DeviceBuffer, DevicePtr, Event, PinnedBuf, Stream};
use onecat_plan::AccelerationProfile;
use onecat_weights::WeightArena;

use crate::blocks::{StepDeviceStaging, UnifiedLmHead};

pub use engram_host::readahead::{
    DSV41_ENGRAM_READAHEAD_TOKENS, ENV_ENGRAM_READAHEAD, ENV_ENGRAM_READAHEAD_WRITERS,
    PromptLookahead, engram_readahead_tokens, engram_readahead_writers,
};
pub use localkv_rows::prefill_localkv_rows;
pub use pd_kv::{PdCompCacheView, PdStageKvView};
pub use prompt_skip::{
    DSV41_PROMPT_SKIP_CUT_LAYER, DSV41_PROMPT_SKIP_KEEP_ROWS, DSV41_PROMPT_SKIP_TOP_CUT_LAYER,
    PromptSkipMarks, parse_prompt_skip_marks, prompt_chunk_cut_layer, prompt_chunk_skippable,
    prompt_cut_reach, prompt_row_tail, prompt_skip_keep_rows, prompt_skip_layered,
    prompt_state_end,
};
pub use row_owned::splits as row_owned_splits;
pub use spec_lookup::spec_lookup_requested;
pub use types::{
    DSPARK_BLOCK_SIZE, DSPARK_VERIFY_K, DsparkDraftTicket, PP_ASYNC_MAX_TOKENS, PP_RING_SLOTS,
    PipelineStageConfig,
};

use engram_host::{EngramDmaRing, EngramTicket, SharedEngramHost};
use types::{DeepseekV41Layer, DsparkDrafter};
use win_rings::WinRings;

/// Each Engram layer owns its input and outstanding transfer, even when
/// a single pipeline stage spans both layers. Scratch tensors are reused.
struct EngramChannel {
    layer: usize,
    host: Arc<SharedEngramHost>,
    raw: DeviceBuffer,
    pending: Mutex<Option<EngramTicket>>,
    dma_ring: EngramDmaRing,
}

pub struct DeepseekV41Rank {
    /// First field: dropped first, so its end-of-run VRAM sample sees every buffer still alive.
    vram_rt: vram_trace::VramRuntime,
    _arena: WeightArena,
    /// Converted dense projections of non-FP8 checkpoints (kept alive; empty on the official path).
    _dense_store: dense_fmt::DenseStore,
    rank: usize,
    tp_size: usize,
    dcp_size: usize,
    dcp_rank: usize,
    pp_stage: usize,
    pp_size: usize,
    start_layer: usize,
    end_layer: usize,
    pp_recv_comm: Option<Comm>,
    pp_send_comm: Option<Comm>,
    pp_recv_peer: i32,
    pp_send_peer: i32,
    pp_external_io: bool,
    accel: AccelerationProfile,

    // Cross-stage KV mirror, topk, & Layer-20 candidate-block handoff descriptors
    import_kv_source: Option<(usize, i32, usize, usize)>, // (src_layer, ratio, comp_slot, idx_slot)
    import_topk: bool,
    import_cand_blocks: bool,
    export_kv_source: Option<(usize, i32)>, // (src_layer, ratio)
    export_topk: bool,
    export_cand_blocks: bool,

    vocab_size: i32,
    hidden_size: i32,
    hc_count: i32,
    q_lora_rank: i32,
    local_q_heads: i32,
    head_dim: i32,
    o_lora_rank: i32,
    local_o_groups: i32,
    wo_a_in_dim: i32,
    wo_a_out_dim: i32,
    local_idx_heads: i32,
    idx_dim: i32,
    idx_topk: i32,

    num_experts: i32,
    top_k: i32,
    moe_inter_local: i32,
    shared_inter_local: i32,
    block_size: i32,
    max_rope_pos: i32,

    dummy_state_slot: i32,
    prefix_slot_start: i32,
    num_prefix_slots: usize,
    graph_max_kv_len: i32,
    long_graph_max_kv_len: i32,
    /// W28 (`ONECAT_DSV41_LONG_GRAPH_LENS`): capture lengths of the mid long sets; 0 = none.
    mid_graph_kv_lens: [i32; crate::MAX_MID_TIERS],
    idx_score_chunk_rows: usize,
    idx_score_stride: usize,
    engram_gather_chunk_rows: usize,
    usable_kv_blocks: usize,
    dummy_kv_block: i32,
    phys_dummy_kv_block: i32,

    // Stage boundary weights & shared runtime blocks
    embed_tokens: DevicePtr,
    /// Vocab-parallel embedding (pack has `embed_tokens.vp.weight`); `embed_tokens` then points at
    /// the local table so `is_first_stage` still holds.
    embed_vp: Option<embed_vp::EmbedVocabParallel>,
    final_norm: DevicePtr,
    lm_head: UnifiedLmHead,
    step_io: StepDeviceStaging,
    layers: Vec<DeepseekV41Layer>,

    // Shared host Engram reader (layers 1 & 14)
    engram_channels: Vec<EngramChannel>,

    // Persistent RoPE caches & KV/Index/C2 caches (FP16 Window Ring + INT8 DCP Compressed KV)
    window_rope_cache: rope_host::RopeTable, // [max_pos, 64] FP32 (base=10k); VRAM or host (ONECAT_DSV41_ROPE_HOST)
    compressed_rope_cache: rope_host::RopeTable, // [max_pos, 64] FP32 (base=160k YaRN)
    win_ring_caches: WinRings, // per layer: [total_slots, 144, 512] FP16 (win_rings.rs)
    comp_kv_i8: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 512] INT8
    comp_kv_scales: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 8] FP32
    k_idx_i8: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 128] INT8
    k_idx_scales: Vec<DeviceBuffer>, // per KV source/mirror: [phys_blocks, comp_bs, 2] FP32
    comp_cache_ratios: Vec<i32>,
    c2_partial_states: Vec<DeviceBuffer>, // per ratio-2 compressor: [total_slots, 2, 512] FP32
    c2_verify_hists: Vec<DeviceBuffer>, // per ratio-2 compressor: [max_verify_tokens, 2, 512] FP32
    c2_slot_hists: Vec<DeviceBuffer>, // per ratio-2 compressor: [total_slots * SPEC_HIST_ROWS, 2, 512] FP32
    d_kv_copy_src: DeviceBuffer,      // [max_batch * 2] i32
    d_kv_copy_dst: DeviceBuffer,      // [max_batch * 2] i32
    h_kv_copy_src: PinnedBuf<i32>,    // [max_batch * 2] pinned i32
    h_kv_copy_dst: PinnedBuf<i32>,    // [max_batch * 2] pinned i32
    verify_save_c2: bool,
    kv_emul: kv_fp4_emul::KvEmul, // ONECAT_DSV41_KV_FP4_EMUL (T1, default off)
    dspark: Option<DsparkDrafter>,
    /// Single-node speculative decoding (`ONECAT_DSV41_SPEC`, off by default).
    spec: Option<spec::Dsv41Spec>,

    // FP32 4-stream mHC state & coefficients
    d_hidden_fp32: DeviceBuffer, // [max_tokens, 4, H] FP32 (in-place expanded!)
    d_pre_a: DeviceBuffer,       // [max_tokens, 4] FP32
    d_pre_b: DeviceBuffer,       // [max_tokens, 4] FP32
    d_post_fp32: DeviceBuffer,   // [max_tokens, 4] FP32
    d_comb_fp32: DeviceBuffer,   // [max_tokens, 16] FP32
    d_hc_mixes_ws: DeviceBuffer, // [max_tokens, 24] FP32

    // Attention & MoE scratch buffers
    d_block_in: DeviceBuffer,                         // [max_tokens, H] FP16
    d_block_out_fp16: DeviceBuffer,                   // [max_tokens, H] FP16
    d_block_out_fp32: DeviceBuffer,                   // [max_tokens, H] FP32
    d_q_latent: DeviceBuffer,                         // [max_tokens, q_lora_rank] FP16
    d_q_full: DeviceBuffer,                           // [max_tokens, local_q_heads * 512] FP16
    d_kv_latent: DeviceBuffer,                        // [max_tokens, 512] FP16
    d_comp_latent: DeviceBuffer,                      // [max_tokens, 512] FP16
    d_c2_kv_fp32: DeviceBuffer,                       // [max_tokens, 512] FP32
    d_c2_score_fp32: DeviceBuffer,                    // [max_tokens, 512] FP32
    d_attn_out: DeviceBuffer,                         // [max_tokens, local_q_heads * 512] FP16
    d_o_mid: DeviceBuffer,                            // [max_tokens, wo_a_out_dim] FP16
    d_idx_q: DeviceBuffer,                            // [max_tokens, local_idx_heads * 128] FP16
    d_idx_k: DeviceBuffer,                            // [max_tokens, 128] FP16
    d_idx_q_weights: DeviceBuffer,                    // [max_tokens, local_idx_heads] FP32
    d_idx_q_ag: DeviceBuffer, // [dcp_size, idx_score_chunk_rows, local_idx_heads * 128] FP16
    d_idx_w_ag: DeviceBuffer, // [dcp_size, idx_score_chunk_rows, local_idx_heads] FP32
    d_idx_scores: DeviceBuffer, // [idx_score_chunk_rows, idx_score_stride] FP16
    d_idx_blk_max: DeviceBuffer, // [idx_score_chunk_rows, idx_score_stride / 8] FP16
    d_idx_owned_lb: DeviceBuffer, // [max_batch, max_blocks_per_seq_cap] INT32
    d_idx_owned_counts: DeviceBuffer, // [max_batch] INT32
    idx_topk_flags: i32, // OnecatMlaTopkLocalDesc::flags (ONECAT_DSV41_DETERMINISTIC_TOPK=1 -> DETERMINISTIC)
    engram_late: Option<engram_late::EngramLateRank>, // ONECAT_DSV41_ENGRAM_LATE=1
    engram_ahead: engram_ahead::EngramAhead, // ONECAT_DSV41_ENGRAM_AHEAD=1 (off by default)
    moe_ar16: moe_ar16::MoeAr16, // ONECAT_DSV41_MOE_AR16=1 (W17, prefill MoE sum on the FP16 wire)
    hostgap: bool, // ONECAT_DSV41_HOSTGAP=1: Engram fetch hidden behind GPU work (same rows, same stream order)
    prompt_skip: prompt_skip::PromptSkip, // ONECAT_DSV41_PROMPT_SKIP=1: W16 long-prompt skip (off by default)
    microbatch: Option<microbatch::MicroBatch>, // ONECAT_PREFILL_MICROBATCH: prompt steps in two halves or of two chunks (off by default)
    row_owned: row_owned::RowOwned, // ONECAT_DSV41_ROW_OWNED=1: residual update split by rows (off by default)
    d_idx_pairs_local: DeviceBuffer, // [idx_score_chunk_rows, 2048] UINT64
    d_idx_pairs_ag: DeviceBuffer,   // [dcp_size, idx_score_chunk_rows, 2048] UINT64
    d_idx_topk: DeviceBuffer,       // [max_tokens, 512] INT32
    d_cand_blocks: DeviceBuffer,    // [max_tokens, 2048] INT32 (Stage 2/3 Layer-20 pruning)
    d_dcp_q_ag: DeviceBuffer,       // [dcp_size, dcp_chunk_rows, local_q_heads * 512] FP16
    d_dcp_o_lse_send: DeviceBuffer, // [dcp_size * dcp_slot_bytes]
    d_dcp_o_lse_recv: DeviceBuffer, // [dcp_size * dcp_size * dcp_slot_bytes]
    localcopy: localcopy::LocalCopy, // KV copies of active requests (ONECAT_DSV41_LOCALCOPY, default off)
    localkv: localkv::LocalKv, // W13 lever 3 prefill shadow (ONECAT_PREFILL_LOCALKV, default off)
    localidx: localidx::LocalIdx, // W13 #5 index-key shadow (ONECAT_PREFILL_LOCALIDX, default off)
    d_router_logits: DeviceBuffer, // [max_tokens, 384] FP32
    d_expert_ids: DeviceBuffer, // [max_tokens, 6] INT32
    d_expert_weights: DeviceBuffer, // [max_tokens, 6] FP32
    d_moe_out_fp32: DeviceBuffer, // [max_tokens, H] FP32
    d_shared_gate_up: DeviceBuffer, // [max_tokens, 2 * shared_inter_local] FP16
    d_shared_mid: DeviceBuffer, // [max_tokens, shared_inter_local] FP16
    d_shared_out_fp16: DeviceBuffer, // [max_tokens, H] FP16

    // Engram scratch buffers (allocated only on Stage 0 / Stage 1 when Engram active)
    d_engram_emb: DeviceBuffer,      // [max_tokens, 6144] FP16
    d_engram_local: DeviceBuffer,    // [max_tokens, 6400] FP16
    d_engram_gathered: DeviceBuffer, // [tp_size, engram_gather_chunk_rows, 6400] FP16
    d_engram_full: DeviceBuffer,     // ENGRAM_FULL: [tp_size, max_step_tokens, 6400] FP16 or empty

    // PP4 contiguous send/recv, double-buffered [2] async IB ring, & export staging buffers
    d_pp_recv: DeviceBuffer,
    d_pp_send: DeviceBuffer,
    d_pp_recv_ring: [DeviceBuffer; PP_RING_SLOTS],
    d_pp_send_ring: [DeviceBuffer; PP_RING_SLOTS],
    d_export_kv: DeviceBuffer,    // [max_tokens, 512] FP16
    d_export_idx_k: DeviceBuffer, // [max_tokens, 128] FP16

    // General & shared-expert disjoint workspaces + async stream/events
    d_workspace: DeviceBuffer,
    d_shared_workspace: DeviceBuffer,
    shared_stream: Stream,
    ev_shared_start: Event,
    ev_shared_done: Event,
    /// `ONECAT_DSV41_DENSE_GEMV=x` state (partials + tile counters per lane); `None` = default kernels.
    dense_gemv_x: Option<dense_gemv::DenseGemvX>,
    _owned_bias_vl: Vec<DeviceBuffer>,
    step_image_runs: Vec<(i32, i32, bool)>,
    dsv41_vision: Option<Box<onecat_vision::deepseek_vit::DeepseekV41VisionTower>>,
    /// W29 drafter loan (`ONECAT_DSV41_SPEC_LEND`, off by default; spec_lend_vmm.rs). Last field: dropped last.
    lend: Option<spec_lend_vmm::LendState>,
}

impl DeepseekV41Rank {
    #[inline]
    fn dspark_ref(&self) -> Result<&DsparkDrafter> {
        self.dspark
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))
    }

    #[inline]
    fn dspark_mut(&mut self) -> Result<&mut DsparkDrafter> {
        self.dspark
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("DSpark5 drafter not loaded"))
    }
}
