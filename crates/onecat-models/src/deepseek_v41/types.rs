// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 constants, layer schedule, weight descriptors, and FP8 QPN8 helpers.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatQuantLayout, OnecatStream, PinnedBuf,
    Session,
};
use onecat_weights::WeightArena;

use crate::LinearWeight;
use crate::blocks::BucketedGraphRunner;

use super::engram::EngramGpuWeights;

pub(super) const DSV41_SWIGLU_LIMIT: f32 = 10.0;
pub(super) const DSV41_ROUTED_SCALING_FACTOR: f32 = 1.5;
pub(super) const DSV41_INDEX_TOPK: i32 = 512;
pub(super) const DSV41_SLIDING_WINDOW: i32 = 128;
pub(super) const DSV41_WIN_RING_LEN: i32 = 144;
pub(super) const DSV41_CAND_SOURCE_LAYER: usize = 20;
pub(super) const DSV41_CAND_TOPK_BLOCKS: i32 = 2048;
/// Candidate-block pruning (Layer 20 -> Layers 24/28/32/36, indexer "Mode B") is on for a layer whose compressed KV
/// length (`dsv41_max_comp_len`) exceeds this. Shared with the decode-graph capture cap so the two cannot drift.
pub(super) const DSV41_CAND_PRUNE_MIN_COMP: i32 = 16_384;
/// Decode/verify CUDA-graph capture KV length cap. The graph is captured with `max_kv_len` = this (not MAX_CONTEXT),
/// so a captured step runs indexer Mode A exactly as eager does at <= 16,384 tokens; a longer step fails the engine's
/// `kv_len <= graph_max_kv_len` bucket check and runs eager (Mode B there, as eager always did). Equal to the prune
/// threshold because the pruning layers and the candidate source compress 1:1 (`cand_order_tests`).
pub(super) const DSV41_GRAPH_MAX_KV_LEN: usize = DSV41_CAND_PRUNE_MIN_COMP as usize;
/// `ONECAT_MLA_TOPK_FLAG_DETERMINISTIC` (`csrc/sm70/include/onecat/ops_attention_mla.h`), set by
/// `ONECAT_DSV41_DETERMINISTIC_TOPK=1`.
pub(super) const DSV41_TOPK_FLAG_DETERMINISTIC: i32 = 1;
/// Dynamic VRAM-proportional prefix-snapshot bounds for DeepSeek-V4.1 (SGLang
/// `--swa-full-tokens-ratio` style). Scales up to the balanced 2,048-slot tier on PP4 V100-32GB
/// so heavy multi-turn Agent workloads retain hundreds of active endpoints + forks without
/// premature state-slot thrashing while leaving ~12M-19M INT8 KV tokens free.
pub(super) const DSV41_PREFIX_SNAPSHOT_SLOTS_MIN: usize = 64;
pub(super) const DSV41_PREFIX_SNAPSHOT_SLOTS_MAX: usize = 2048;
/// Default share of post-headroom free VRAM allocated to prefix snapshot rings (50%, capped at
/// `DSV41_PREFIX_SNAPSHOT_SLOTS_MAX = 2048`). On PP4 V100-32GB (~1.41-1.55 MiB/slot), 2,048 slots
/// consume ~2.86-3.15 GiB while leaving ~12M-19M INT8+DCP KV tokens (~11-18x 1M context).
pub(super) const DSV41_PREFIX_SNAPSHOT_VRAM_NUM: usize = 50;
pub(super) const DSV41_PREFIX_SNAPSHOT_VRAM_DEN: usize = 100;
/// Hard ceiling on prefix-snapshot VRAM share even when explicitly overridden via env var or CLI.
const DSV41_PREFIX_SNAPSHOT_MAX_VRAM_PCT: usize = 55;

/// Computes dedicated DeepSeek-V4.1 prefix-snapshot slot count from post-load free VRAM
/// (after reserving active sequence slots and stage headroom) using the default 25% VRAM ratio.
#[cfg(test)]
pub(super) fn compute_dsv41_prefix_snapshot_slots(
    enable_prefix_cache: bool,
    avail_vram_bytes: usize,
    num_layers: usize,
    num_c2_states: usize,
    env_override: Option<usize>,
) -> usize {
    let default_ratio =
        DSV41_PREFIX_SNAPSHOT_VRAM_NUM as f32 / DSV41_PREFIX_SNAPSHOT_VRAM_DEN as f32;
    compute_dsv41_prefix_snapshot_slots_with_ratio(
        enable_prefix_cache,
        avail_vram_bytes,
        num_layers,
        num_c2_states,
        default_ratio,
        env_override,
    )
}

/// Computes dedicated DeepSeek-V4.1 prefix-snapshot slot count from post-load free VRAM
/// using an explicit `--prefix-state-vram-ratio` (`[0.05, 0.55]`).
pub(super) fn compute_dsv41_prefix_snapshot_slots_with_ratio(
    enable_prefix_cache: bool,
    avail_vram_bytes: usize,
    num_layers: usize,
    num_c2_states: usize,
    vram_ratio: f32,
    env_override: Option<usize>,
) -> usize {
    if !enable_prefix_cache || num_layers == 0 || avail_vram_bytes == 0 {
        return 0;
    }
    let per_slot_bytes = num_layers
        .saturating_mul((DSV41_WIN_RING_LEN as usize) * 512 * 2)
        .saturating_add(num_c2_states.saturating_mul(2 * 512 * 4));
    if per_slot_bytes == 0 {
        return 0;
    }
    let hard_max_slots = (avail_vram_bytes / 100)
        .saturating_mul(DSV41_PREFIX_SNAPSHOT_MAX_VRAM_PCT)
        / per_slot_bytes;
    if hard_max_slots == 0 {
        return 0;
    }
    if let Some(requested) = env_override {
        return requested
            .min(hard_max_slots)
            .min(DSV41_PREFIX_SNAPSHOT_SLOTS_MAX);
    }
    let eff_ratio = if vram_ratio.is_finite() {
        vram_ratio.clamp(0.05, (DSV41_PREFIX_SNAPSHOT_MAX_VRAM_PCT as f32) / 100.0) as f64
    } else {
        DSV41_PREFIX_SNAPSHOT_VRAM_NUM as f64 / DSV41_PREFIX_SNAPSHOT_VRAM_DEN as f64
    };
    let target_bytes = ((avail_vram_bytes as f64) * eff_ratio) as usize;
    let proportional = target_bytes / per_slot_bytes;
    let safe_floor = DSV41_PREFIX_SNAPSHOT_SLOTS_MIN.min(hard_max_slots);
    proportional.clamp(
        safe_floor,
        DSV41_PREFIX_SNAPSHOT_SLOTS_MAX.min(hard_max_slots),
    )
}

/// Resolves prefix snapshot slot count from post-load `free_vram_bytes`, active slot reserve,
/// configured `--prefix-state-vram-ratio`, and optional `ONECAT_PREFIX_SNAPSHOT_SLOTS` override.
pub(super) fn resolve_dsv41_prefix_snapshot_slots(
    enable_prefix_cache: bool,
    free_vram_bytes: u64,
    headroom_bytes: u64,
    active_state_slots: usize,
    num_layers: usize,
    num_c2_states: usize,
    vram_ratio: f32,
) -> usize {
    let active_bytes = active_state_slots
        .saturating_mul(num_layers * (DSV41_WIN_RING_LEN as usize) * 512 * 2)
        .saturating_add(active_state_slots.saturating_mul(num_c2_states * 2 * 512 * 4));
    let avail =
        (free_vram_bytes.saturating_sub(headroom_bytes) as usize).saturating_sub(active_bytes);
    let env_override = std::env::var("ONECAT_PREFIX_SNAPSHOT_SLOTS")
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok());
    compute_dsv41_prefix_snapshot_slots_with_ratio(
        enable_prefix_cache,
        avail,
        num_layers,
        num_c2_states,
        vram_ratio,
        env_override,
    )
}
pub(super) const DSV41_DCP_CHUNK_ROWS: usize = 240;
pub(super) const DSV41_RMS_EPS: f32 = 1e-20;
pub(super) const DSV41_HC_EPS: f32 = 1e-6;
pub(super) const DSV41_HC_SINKHORN_ITERS: i32 = 20;
pub(super) const DSV41_ENGRAM_HEADS: usize = 24;
/// Bytes of one FP8 sidecar row, the widest codec: per-step upload buffers are sized
/// with it, so every [`EngramRowCodec`] fits them.
pub(super) const DSV41_ENGRAM_ROW_BYTES: usize = 264;
pub(super) const DSV41_ENGRAM_PAD_TOKEN_ID: usize = 2;
pub(super) const DSV41_IMAGE_TOKEN_ID: i32 = 129_264;
pub(super) const DSV41_ENGRAM_PREAD_THREADS: usize = 32;

/// How one 256-wide Engram head row is stored on disk, in the RAM cache and in the
/// per-step upload (after the `EngramRowCodec` of open PR #1939).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum EngramRowCodec {
    /// `onecat engram` sidecar rows: 256 E4M3 codes + 8 E8M0 scales, biased by `row_bias`.
    Fp8Rows264,
    /// GGML `block_q5_K` rows read in place from an Engram `.gguf` (unsloth's 1214 GGUFs):
    /// fp16 d, fp16 dmin, 12 B scales/mins, 32 B high bits, 128 B low nibbles.
    Q5K176,
}

impl EngramRowCodec {
    #[inline]
    pub(super) const fn row_bytes(self) -> usize {
        match self {
            Self::Fp8Rows264 => 264,
            Self::Q5K176 => 176,
        }
    }

    /// `codec` of an `engram-XX.json`; files written before it existed are FP8 rows.
    pub(super) fn from_meta(codec: Option<&str>) -> Result<Self> {
        match codec {
            None | Some("fp8") => Ok(Self::Fp8Rows264),
            Some("q5_k") => Ok(Self::Q5K176),
            Some(other) => anyhow::bail!("unknown Engram row codec '{other}'"),
        }
    }

    /// Decodes whole rows on the host into the FP16 `[rows, 256]` values the GPU decode
    /// kernel writes (the tests' reference). FP8 rows are decoded on the GPU only.
    #[cfg(test)]
    pub(super) fn decode_rows_f16(self, raw: &[u8], out_f16: &mut [u16]) -> Result<()> {
        match self {
            Self::Q5K176 => onecat_weights::dequant_q5_k_to_f16(raw, out_f16),
            Self::Fp8Rows264 => anyhow::bail!("FP8 Engram rows have no host decoder"),
        }
    }
}

pub const DSPARK_BLOCK_SIZE: usize = 5;
pub const DSPARK_VERIFY_K: usize = 6;
/// Verify rows per slot the c2 rollback history holds (`c2_slot_hists`): 8 for the rounds of
/// `ONECAT_DSV41_SPEC_LOOKUP`, else at most `DSPARK_VERIFY_K` are used.
pub const SPEC_HIST_ROWS: usize = 8;
pub const PP_RING_SLOTS: usize = 2;
pub const PP_ASYNC_MAX_TOKENS: usize = 4096;
pub(super) const DSPARK_NOISE_TOKEN_ID: i32 = 128799;
pub(super) const DSPARK_RING_LEN: i32 = 256;
pub(super) const DSPARK_NUM_LAYERS: usize = 3;
pub(super) const DSPARK_NUM_EXPERTS: i32 = 128;
pub(super) const DSPARK_TOP_K: i32 = 3;
pub(super) const DSPARK_AUX_MAX_TOKS: usize = 512;
pub(super) const DSPARK_MAX_DRAFT_BATCH: usize = 16;
pub(super) const DSPARK_CTX_GRAPH_KEY_BASE: u64 = 1_000;
pub(super) const DSPARK_CTX_TOKEN_BUCKETS: [usize; 10] = [5, 6, 8, 12, 16, 24, 32, 48, 64, 96];
pub(super) const V41_QPN8_DIRECT_MAX_M: i32 = 256;

// Coalesced DSpark5 draft metadata layout (all offsets multiples of 16 i32 = 64B aligned;
// total = 208 i32 = 832 B -> uploaded in ONE single async H2D instead of 5 small copies!).
pub(super) const DSPARK_META_MAX_DT: usize = DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE; // 80
pub(super) const DSPARK_META_OFF_TOKENS: usize = 0;
pub(super) const DSPARK_META_OFF_POSITIONS: usize = DSPARK_META_MAX_DT; // 80
pub(super) const DSPARK_META_OFF_SLOTS: usize = 2 * DSPARK_META_MAX_DT; // 160
pub(super) const DSPARK_META_OFF_ANCHORS: usize = 2 * DSPARK_META_MAX_DT + DSPARK_MAX_DRAFT_BATCH; // 176
pub(super) const DSPARK_META_OFF_MARKOV_PREV: usize =
    2 * DSPARK_META_MAX_DT + 2 * DSPARK_MAX_DRAFT_BATCH; // 192
pub(super) const DSPARK_META_I32_LEN: usize = 2 * DSPARK_META_MAX_DT + 3 * DSPARK_MAX_DRAFT_BATCH; // 208

// ============================================================================
// DeepSeek-V4.1 Layer Schedule Constants (40-layer checkpoint contract)
// ============================================================================

#[inline]
pub(super) fn dsv41_compress_ratio(layer: usize) -> i32 {
    if layer < 2 {
        0
    } else if layer < 20 {
        2
    } else if layer < 40 {
        1
    } else {
        0
    }
}

#[inline]
pub(super) fn dsv41_is_kv_source(layer: usize) -> bool {
    matches!(layer, 2 | 8 | 14 | 20)
}

#[inline]
pub(super) fn dsv41_kv_source_of(layer: usize) -> Option<usize> {
    if layer < 2 {
        None
    } else if layer < 8 {
        Some(2)
    } else if layer < 14 {
        Some(8)
    } else if layer < 20 {
        Some(14)
    } else if layer < 40 {
        Some(20)
    } else {
        None
    }
}

#[inline]
pub(super) fn dsv41_is_index_source(layer: usize) -> bool {
    matches!(layer, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
}

#[inline]
pub(super) fn dsv41_uses_cand_pruning(layer: usize) -> bool {
    matches!(layer, 24 | 28 | 32 | 36)
}

/// Compressed KV length the indexer sizes a step for (`run_mla_indexer_dcp`).
#[inline]
pub(super) fn dsv41_max_comp_len(max_kv_len: i32, ratio: i32, max_pages_cap: i32) -> i32 {
    ((max_kv_len + ratio - 1) / ratio).min(max_pages_cap).max(1)
}

/// Whether the indexer runs candidate-block pruning (Mode B) for a step of this compressed length.
#[inline]
pub(super) fn dsv41_cand_prune_active(max_comp_len: i32) -> bool {
    max_comp_len > DSV41_CAND_PRUNE_MIN_COMP
}

/// KV length the decode/verify graphs are captured at (`DSV41_GRAPH_MAX_KV_LEN`, at most MAX_CONTEXT).
#[inline]
pub(super) fn dsv41_graph_max_kv_len(max_context: usize) -> usize {
    max_context.min(DSV41_GRAPH_MAX_KV_LEN)
}

/// `sort_ascending` of the Layer-20 candidate-block merge. The unsorted merge (decode and other rows <= 80) hands out
/// output slots by warp `atomicAdd`, so the candidate ORDER follows warp timing; Layers 24/28/32/36 break fp16 score
/// ties by candidate column, so that order reaches the top-512. With the deterministic top-k flag the merge sorts the
/// candidates ascending (same set, fixed order). Flag off: 0, unchanged.
#[inline]
pub(super) fn dsv41_cand_merge_sort_ascending(idx_topk_flags: i32) -> i32 {
    i32::from(idx_topk_flags & DSV41_TOPK_FLAG_DETERMINISTIC != 0)
}

#[inline]
pub(super) fn dsv41_engram_channel(layer: usize) -> Option<usize> {
    match layer {
        1 => Some(0),
        14 => Some(1),
        _ => None,
    }
}

// ============================================================================
// FP8 QPN8 Prepack & Fast Dispatch Helpers
// ============================================================================

/// In-place converts an FP8_BLOCK32 linear weight (`block_n=32, block_k=32, N%32==0, K%16==0`)
/// into Volta QPN8 TensorCore fragment order (`ONECAT_LAYOUT_FP8_QPN8`) using `ws` as scratch
/// (zero extra persistent VRAM; ~3x faster HMMA884 on M<=48 with exact M=1==M=6 parity).
pub(super) fn prepack_fp8_qpn8_in_place(
    w: &mut LinearWeight,
    ws: &DeviceBuffer,
    stream: OnecatStream,
) -> Result<bool> {
    let LinearWeight::Fp8 {
        codes,
        layout,
        block_n,
        block_k,
        n,
        k,
        ..
    } = w
    else {
        return Ok(false);
    };
    if *layout != OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32
        || *block_n != 32
        || *block_k != 32
        || (*n % 32) != 0
        || (*k % 16) != 0
    {
        return Ok(false);
    }
    let nbytes = (*n as usize) * (*k as usize);
    if nbytes == 0 || nbytes > ws.len() {
        return Ok(false);
    }
    ops_moe::moe_fp8_qpn8_prepack(*codes, DeviceMutPtr::from_buf(ws), 1, *n, *k, stream)?;
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_raw_u64(codes.as_u64()),
        DevicePtr::from_buf(ws),
        nbytes,
        stream,
    )?;
    *layout = OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8;
    Ok(true)
}

/// Returns `true` when `w` is guaranteed to execute on custom Volta HMMA884 QPN8 kernels
/// without touching `cublasHandle_t` (`m <= 256`, `n % 32 == 0`, `k % 64 == 0`), making it
/// safe to overlap concurrently on `shared_stream` with disjoint `d_shared_workspace`.
#[inline]
pub(super) fn is_qpn8_direct(w: &LinearWeight, m: i32) -> bool {
    m <= V41_QPN8_DIRECT_MAX_M
        && (matches!(
            w,
            LinearWeight::Fp8 {
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                n,
                k,
                block_n,
                block_k,
                ..
            } if (*n % 32) == 0 && (*k % 64) == 0 && (*block_n % 32) == 0 && (*block_k % 16) == 0
        ) || matches!(
            // INT8-QPN8 (`onecat_gemm_int8_qpn8_sm70`) is custom HMMA for every M: no cuBLAS, no workspace.
            w,
            LinearWeight::Int8Qpn8 { n, k, .. } if (*n % 32) == 0 && (*k % 128) == 0
        ))
}

/// Executes a `LinearWeight`, always forwarding the caller's scratch workspace so SOTA
/// FP8-QPN8 K16-packed (`M = 9..40`) and tiled Split-K HMMA884 (`M = 41..256`) kernels
/// run at full speed before falling back to workspace-chunked cuBLAS on prefill (`M > 256`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn linear_forward_fast(
    w: &LinearWeight,
    sess: &Session,
    input: DevicePtr,
    output: DeviceMutPtr,
    m: i32,
    ws_ptr: DeviceMutPtr,
    ws_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    w.forward(
        sess,
        input.as_ptr(),
        output.as_mut_ptr(),
        m,
        ws_ptr.as_mut_ptr(),
        ws_bytes,
        stream,
    )
}

// ============================================================================
// Layer, MoE, DSpark5, and Pipeline Topology Structs (Automatically Send!)
// ============================================================================

/// Optional pipeline-parallel communicators and stage topology for multi-node PP4 x TP4.
/// Separate `pp_recv_comm` and `pp_send_comm` allow full-duplex overlap on dedicated
/// `pp_recv_stream` and `pp_send_stream` with zero NCCL stream-switch serialization.
pub struct PipelineStageConfig {
    pub pp_recv_comm: Option<Comm>,
    pub pp_send_comm: Option<Comm>,
    pub pp_recv_peer: i32,
    pub pp_send_peer: i32,
    pub pp_stage: usize,
    pub pp_size: usize,
}

pub(super) struct MhcWeights {
    pub(super) fn_weight: DevicePtr, // [24, 4*H] FP16
    pub(super) base: DevicePtr,      // [24] FP32
    pub(super) scale: DevicePtr,     // [3] FP32
}

pub(super) struct CompressorWeights {
    pub(super) wkv_weight: DevicePtr,           // [512, H] FP16
    pub(super) wgate_weight: Option<DevicePtr>, // [512, H] FP16 (ratio == 2 only)
    pub(super) norm_weight: DevicePtr,          // [512] FP16
    pub(super) c2_state_slot: Option<usize>,    // index into c2_partial_states (ratio == 2)
    pub(super) comp_cache_slot: usize,          // index into comp_kv_caches
}

pub(super) struct MlaIndexerWeights {
    pub(super) wq_b: LinearWeight,      // [local_idx_heads * 128, 1280] FP8
    pub(super) weights_proj: DevicePtr, // [local_idx_heads, H] FP16
    pub(super) wk: Option<LinearWeight>, // [128, 512] FP16 (present on KV source layers 2,8,14,20)
    pub(super) k_norm: DevicePtr,       // [128] FP16 (or null)
    pub(super) idx_cache_slot: usize,   // index into k_idx_caches
}

pub(super) struct MoeWeights {
    pub(super) gate_weight: DevicePtr, // [num_experts, H] FP16 (GEMM with out_fp32=true)
    pub(super) gate_bias: DevicePtr,   // [num_experts] FP32
    pub(super) gate_bias_vl: Option<DevicePtr>, // Optional [num_experts] FP32 vision routing bias
    pub(super) w13_codes: DevicePtr,
    pub(super) w13_scales: DevicePtr,
    pub(super) w13_gscales: DeviceBuffer, // [num_experts] FP32 (populated when QPN-prepacked)
    pub(super) w2_codes: DevicePtr,
    pub(super) w2_scales: DevicePtr,
    pub(super) w2_gscales: DeviceBuffer, // [num_experts] FP32 (populated when QPN-prepacked)
    pub(super) qpn_prepacked: bool,
    pub(super) moe_layout: OnecatQuantLayout,
    pub(super) shared_gate_up: LinearWeight,
    pub(super) shared_down: LinearWeight,
    /// Routed experts read from an EXL3 checkpoint (`ONECAT_EXL3_DIR`); the MXFP4 fields are
    /// then null and unused.
    pub(super) exl3: Option<super::moe_exl3::Exl3MoeExperts>,
}

pub(super) struct DeepseekV41Layer {
    pub(super) global_id: usize,
    pub(super) ratio: i32,
    pub(super) attn_norm: DevicePtr,
    pub(super) ffn_norm: DevicePtr,
    pub(super) hc_attn: MhcWeights,
    pub(super) hc_ffn: MhcWeights,
    pub(super) engram: Option<EngramGpuWeights>,

    // MLA Attention
    pub(super) wq_a: LinearWeight,
    pub(super) q_norm: DevicePtr,
    pub(super) wq_b: LinearWeight,
    pub(super) wkv: LinearWeight,
    pub(super) kv_norm: DevicePtr,
    pub(super) wo_a: LinearWeight,
    pub(super) wo_b: LinearWeight,
    pub(super) attn_sink: DevicePtr, // [local_q_heads] FP32
    pub(super) compressor: Option<CompressorWeights>,
    pub(super) indexer: Option<MlaIndexerWeights>,
    pub(super) win_cache_slot: usize,
    pub(super) comp_cache_slot: Option<usize>,

    // 384-choose-6 MXFP4 MoE (QPN-prepacked at load time) + FP8 Shared Expert
    pub(super) moe: MoeWeights,
}

pub(super) struct DsparkLayer {
    pub(super) attn_norm: DevicePtr,
    pub(super) ffn_norm: DevicePtr,
    pub(super) hc_attn: MhcWeights,
    pub(super) hc_ffn: MhcWeights,
    pub(super) wq_a: LinearWeight,
    pub(super) q_norm: DevicePtr,
    pub(super) wq_b: LinearWeight,
    pub(super) wkv: LinearWeight,
    pub(super) kv_norm: DevicePtr,
    pub(super) wo_a: LinearWeight,
    pub(super) wo_b: LinearWeight,
    pub(super) attn_sink: DevicePtr,
    pub(super) moe: MoeWeights,
}

pub(super) struct DraftD2hSlot {
    pub(super) ev_d2h_done: Event,
    pub(super) h_buf: PinnedBuf<i32>,
    pub(super) h_vtoks: PinnedBuf<i32>,
}

pub(super) struct DraftD2hRing {
    pub(super) slots: [Mutex<DraftD2hSlot>; PP_RING_SLOTS],
}

/// Async rank-0 handle returned by `dspark_enqueue_draft_5` / `dspark_enqueue_draft_5_gpu_greedy`
/// so Stage 3's reply thread waits for `copy_stream` D2H while Rank 0 immediately submits the
/// next micro-batch onto `compute_stream`.
pub struct DsparkDraftTicket {
    pub(super) slot: usize,
    pub(super) actual_b: usize,
    pub(super) eff_steps: usize,
    pub(super) vtoks_len: usize,
    pub(super) ring: Arc<DraftD2hRing>,
}

impl DsparkDraftTicket {
    /// Blocks until the queued `copy_stream` D2H completes and returns `(vtoks, [actual_b * 5] drafts)`.
    pub fn finish_with_vtoks(self) -> Result<(Vec<i32>, Vec<i32>)> {
        if self.actual_b == 0 || self.eff_steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let guard = self.ring.slots[self.slot & 1]
            .lock()
            .map_err(|_| anyhow::anyhow!("DsparkDraftTicket slot mutex poisoned"))?;
        guard.ev_d2h_done.sync()?;
        let vtoks = if self.vtoks_len > 0 {
            guard.h_vtoks[..self.vtoks_len].to_vec()
        } else {
            Vec::new()
        };
        let h = &guard.h_buf;
        let drafts = if self.eff_steps >= DSPARK_BLOCK_SIZE {
            h[..self.actual_b * DSPARK_BLOCK_SIZE].to_vec()
        } else {
            let mut out = vec![0i32; self.actual_b * DSPARK_BLOCK_SIZE];
            for s in 0..self.actual_b {
                out[s * DSPARK_BLOCK_SIZE..s * DSPARK_BLOCK_SIZE + self.eff_steps]
                    .copy_from_slice(&h[s * self.eff_steps..(s + 1) * self.eff_steps]);
            }
            out
        };
        Ok((vtoks, drafts))
    }

    /// Blocks until the queued `copy_stream` D2H completes and returns `[actual_b * 5]` draft IDs.
    pub fn finish(self) -> Result<Vec<i32>> {
        Ok(self.finish_with_vtoks()?.1)
    }
}

pub(super) struct DsparkDrafter {
    /// Weight owner: the PP4 `.1cw` sidecar arena, or the EXL3 drafter's buffers (`dspark_exl3`).
    pub(super) _arena: Option<WeightArena>,
    pub(super) _exl3_keep: Option<super::dspark_exl3::DsparkExl3Keep>,
    pub(super) embed_tokens: DevicePtr,
    pub(super) main_proj: LinearWeight,
    /// main_proj split by output features over TP: `[DSPARK_AUX_MAX_TOKS, hidden / tp]` FP16 local
    /// rows, all-gathered row by row into `d_block_in` before `main_norm`. `None` = replicated.
    pub(super) main_proj_col: Option<DeviceBuffer>,
    /// Use the per-step Markov `all_gather` even when the lm_head has a P2P-LL handle (PCIe TP4).
    pub(super) markov_force_gather: bool,
    pub(super) main_norm: DevicePtr,
    pub(super) final_norm: DevicePtr,
    /// Null when the table is in host RAM (`markov_host`).
    pub(super) markov_embed: DevicePtr,
    pub(super) markov_host: Option<super::vram_fit::MarkovHost>,
    pub(super) markov_head_bf16: DevicePtr,
    pub(super) layers: Vec<DsparkLayer>,
    pub(super) ctx_rings: Vec<DeviceBuffer>, // [3] each [total_state_slots, 256, 512] FP16
    pub(super) d_aux_cat: DeviceBuffer,      // [DSPARK_AUX_MAX_TOKS, 3 * 5120] FP16
    pub(super) d_aux_src_idx: DeviceBuffer,  // [DSPARK_AUX_MAX_TOKS] i32
    pub(super) d_ctx_slots: DeviceBuffer,    // [DSPARK_AUX_MAX_TOKS] i32
    pub(super) d_ctx_positions: DeviceBuffer, // [DSPARK_AUX_MAX_TOKS] i32
    /// Coalesced 832B device staging buffer holding `[tokens, positions, slots, anchors, markov_prev]`.
    pub(super) d_draft_meta: DeviceBuffer,
    pub(super) d_draft_query_kv: DeviceBuffer, // [DSPARK_MAX_DRAFT_BATCH * 5, 512] FP16
    pub(super) d_markov_local_pair: DeviceBuffer, // [DSPARK_MAX_DRAFT_BATCH, 2] FP32
    pub(super) d_markov_gather_pair: DeviceBuffer, // [tp_size, DSPARK_MAX_DRAFT_BATCH, 2] FP32
    pub(super) d_markov_state_ws: DeviceBuffer, // Persistent 80-CTA Markov ctrl + workspace (16 KiB)
    pub(super) d_draft_out: DeviceBuffer,       // [DSPARK_MAX_DRAFT_BATCH * 5] i32
    /// `ONECAT_DSV41_SPEC_CONF=1` (`spec_window.rs`): one buffer = local Markov quads
    /// `[DSPARK_MAX_DRAFT_BATCH, 4]` FP32, gathered quads `[tp, DSPARK_MAX_DRAFT_BATCH, 4]` FP32,
    /// draft top-1 probabilities `[DSPARK_MAX_DRAFT_BATCH * 5]` FP32. `None` when off.
    pub(super) conf_buf: Option<DeviceBuffer>,
    pub(super) h_aux_src_idx: PinnedBuf<i32>,
    pub(super) h_ctx_slots: PinnedBuf<i32>,
    pub(super) h_ctx_positions: PinnedBuf<i32>,
    /// Coalesced 832B pinned host staging buffer uploaded in one H2D transfer per draft step.
    pub(super) h_draft_meta: PinnedBuf<i32>,
    pub(super) draft_d2h_ring: Arc<DraftD2hRing>,
    pub(super) ev_verify_done: [Event; PP_RING_SLOTS],
    pub(super) ev_draft_compute: [Event; PP_RING_SLOTS],
    pub(super) ev_prev_vtoks_d2h: Event,
    pub(super) ev_prev_draft_d2h: Event,
    pub(super) next_draft_slot: usize,
    pub(super) has_prev_vtoks_d2h: bool,
    pub(super) has_prev_draft_d2h: bool,
    pub(super) draft_runner: BucketedGraphRunner,
    pub(super) ctx_runner: BucketedGraphRunner,
    pub(super) aux_capture_count: i32,
    pub(super) aux_capture_direct: bool,
}

impl DsparkDrafter {
    /// Byte offsets in `conf_buf` of the gathered quads and of the probabilities (`tp` ranks).
    #[inline]
    pub(super) fn conf_offsets(tp: usize) -> (usize, usize) {
        let local = DSPARK_MAX_DRAFT_BATCH * 4 * 4;
        let gather = tp.max(1) * DSPARK_MAX_DRAFT_BATCH * 4 * 4;
        (local, local + gather)
    }

    /// Bytes of `conf_buf` for `tp` ranks.
    #[inline]
    pub(super) fn conf_bytes(tp: usize) -> usize {
        Self::conf_offsets(tp).1 + DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE * 4
    }

    #[inline]
    pub(super) fn draft_tokens_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_TOKENS * 4)
    }

    #[inline]
    pub(super) fn draft_positions_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_POSITIONS * 4)
    }

    #[inline]
    pub(super) fn draft_slots_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_SLOTS * 4)
    }

    #[inline]
    pub(super) fn draft_anchors_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_ANCHORS * 4)
    }

    #[inline]
    pub(super) fn markov_prev_ptr(&self) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_MARKOV_PREV * 4)
    }

    #[inline]
    pub(super) fn markov_prev_mut_ptr(&self) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.d_draft_meta, DSPARK_META_OFF_MARKOV_PREV * 4)
    }
}

#[cfg(test)]
mod snapshot_slot_tests {
    use super::*;

    const GIB: usize = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;

    #[test]
    fn dynamic_dsv41_prefix_slots_scale_proportionally_on_pp4_v100() {
        // Disabled prefix caching -> 0 slots.
        assert_eq!(
            compute_dsv41_prefix_snapshot_slots(false, 16 * GIB, 10, 3, None),
            0
        );

        // Typical V100-32GB PP4 Stage-0 (~6.6 GiB avail after 2 GiB headroom, 11 layers, 2 C2):
        // 50% budget (~3.3 GiB) / ~1.55 MiB per slot -> capped cleanly at 2,048 slots!
        let stage0_v100 = compute_dsv41_prefix_snapshot_slots(true, 6_750 * MIB, 11, 2, None);
        assert_eq!(
            stage0_v100, 2048,
            "PP4 Stage-0 V100-32GB must reach full 2048-slot balanced pool (got {stage0_v100})"
        );

        // Typical V100-32GB PP4 Stage-3 (~5.83 GiB avail after 5 GiB headroom, 10 layers, 0 C2):
        // 50% budget (~2.92 GiB) / ~1.41 MiB per slot -> 2,048 slots (~2.81 GiB), leaving ~19M KV tokens.
        let stage3_v100 = compute_dsv41_prefix_snapshot_slots(true, 5_970 * MIB, 10, 0, None);
        assert_eq!(
            stage3_v100, 2048,
            "PP4 Stage-3 V100-32GB must reach full 2048-slot balanced pool (got {stage3_v100})"
        );

        // Tighter VRAM (~2 GiB avail): scales proportionally (~720 slots, keeping 50% for KV).
        let mid = compute_dsv41_prefix_snapshot_slots(true, 2 * GIB, 10, 3, None);
        assert!(
            (650..=780).contains(&mid),
            "2 GiB VRAM must scale proportionally (~720 slots, got {mid})"
        );

        // Very tight VRAM (~150 MiB avail): degrades gracefully under 55% VRAM ceiling.
        let tiny = compute_dsv41_prefix_snapshot_slots(true, 150 * MIB, 10, 3, None);
        assert!(tiny > 0 && tiny < 64);

        // Not even one slot (40 rings + 3 compressor states) fits: 0 slots, also when slots are asked
        // for. The scheduler then allows no prefix reuse (`ModelConfig::allows_kv_prefix_reuse`).
        assert_eq!(
            compute_dsv41_prefix_snapshot_slots(true, 5 * MIB, 40, 3, None),
            0
        );
        assert_eq!(
            compute_dsv41_prefix_snapshot_slots(true, 5 * MIB, 40, 3, Some(4)),
            0
        );

        // Explicit env override is respected and safely clamped to hard VRAM ceiling & 2048 max.
        assert_eq!(
            compute_dsv41_prefix_snapshot_slots(true, 16 * GIB, 10, 3, Some(512)),
            512
        );
        assert_eq!(
            compute_dsv41_prefix_snapshot_slots(true, 16 * GIB, 10, 3, Some(9999)),
            2048
        );

        // Explicit --prefix-state-vram-ratio scales proportionally on 2 GiB VRAM.
        let low_ratio =
            compute_dsv41_prefix_snapshot_slots_with_ratio(true, 2 * GIB, 10, 3, 0.25, None);
        let high_ratio =
            compute_dsv41_prefix_snapshot_slots_with_ratio(true, 2 * GIB, 10, 3, 0.55, None);
        assert!(
            low_ratio < mid && mid < high_ratio,
            "vram_ratio must scale snapshot slots monotonically (low={low_ratio}, mid={mid}, high={high_ratio})"
        );
    }
}
