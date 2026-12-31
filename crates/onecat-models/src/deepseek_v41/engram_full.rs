// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 Engram "full" prefill path (opt-in `ONECAT_DSV41_ENGRAM_FULL=1`).
//
// Every TP rank already holds all Engram table rows for the step (the host fetch is shared), so the
// only cross-rank data in `run_engram` is the wkv GEMM output, split by output column: rank r owns
// columns `[r*local_cols, (r+1)*local_cols)`. With this flag each rank also loads the other ranks'
// wkv slices and runs their GEMMs itself (same kernel, same input, same weights, same m/n/k as the
// owning rank), then lays the slices out with device copies in the exact `[tp][rows][local_cols]`
// shape the all_gather produced. The gate sees the same bytes, so the result is bit-identical.
//
// Cost: (tp-1) extra wkv slices per Engram layer in VRAM (TP4: 3 x ~39.3 MB codes) and (tp-1) extra
// GEMMs per Engram layer per step. Steps below `ENGRAM_FULL_MIN_ROWS` tokens (decode, verify, the
// captured graphs) keep the all_gather, so decode is unchanged.

use std::path::Path;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::engram::{EngramGpuWeights, load_engram_gpu_weights};
use super::types::EngramRowCodec;

pub(super) const ENGRAM_FULL_ENV: &str = "ONECAT_DSV41_ENGRAM_FULL";
/// Steps with fewer tokens keep the all_gather path (decode/verify/graph capture stay untouched).
pub(super) const ENGRAM_FULL_MIN_ROWS: usize = 64;

pub(super) fn engram_full_requested() -> bool {
    std::env::var(ENGRAM_FULL_ENV).is_ok_and(|v| v == "1")
}

/// Loads the wkv slices of every rank except `rank` (index = owning rank, `None` at `rank`).
/// Empty when the flag is off or TP1.
#[allow(clippy::too_many_arguments)]
pub(super) fn load_engram_peers(
    sess: &Session,
    small_path: &Path,
    layer_id: usize,
    channel: usize,
    codec: EngramRowCodec,
    row_bias: i32,
    rank: usize,
    tp_size: usize,
    hidden_size: usize,
    stream: OnecatStream,
) -> Result<Vec<Option<EngramGpuWeights>>> {
    if tp_size <= 1 || !engram_full_requested() {
        return Ok(Vec::new());
    }
    (0..tp_size)
        .map(|s| {
            if s == rank {
                Ok(None)
            } else {
                load_engram_gpu_weights(
                    sess,
                    small_path,
                    layer_id,
                    channel,
                    codec,
                    row_bias,
                    s,
                    tp_size,
                    hidden_size,
                    stream,
                )
                .map(Some)
            }
        })
        .collect()
}

/// `[tp][max_step_tokens][local_cols]` FP16 peer GEMM outputs (slot `rank` unused), or empty.
pub(super) fn alloc_engram_full(
    sess: &Session,
    any_peers: bool,
    tp_size: usize,
    max_step_tokens: usize,
    local_cols: usize,
) -> Result<DeviceBuffer> {
    if any_peers && tp_size > 1 {
        Ok(sess.alloc_buffer(tp_size * max_step_tokens * local_cols * 2)?)
    } else {
        Ok(sess.alloc_buffer(0)?)
    }
}

/// Whether this step uses the full path: peers loaded, buffer large enough, enough rows.
pub(super) fn engram_full_active(
    peers: &[Option<EngramGpuWeights>],
    full: &DeviceBuffer,
    tp_size: usize,
    local_cols: usize,
    total_rows: usize,
) -> bool {
    tp_size > 1
        && peers.len() == tp_size
        && total_rows >= ENGRAM_FULL_MIN_ROWS
        && total_rows <= engram_full_stride_rows(full, tp_size, local_cols)
}

/// Row capacity of one slot of the full buffer.
pub(super) fn engram_full_stride_rows(
    full: &DeviceBuffer,
    tp_size: usize,
    local_cols: usize,
) -> usize {
    full.len()
        .checked_div(tp_size * local_cols * 2)
        .unwrap_or(0)
}

/// Copies rows `[start, start+rows)` of every rank's slice into `dst` as `[tp][rows][local_cols]`
/// FP16, the layout `all_gather(local + start, dst, rows*local_cols)` writes.
#[allow(clippy::too_many_arguments)]
pub(super) fn engram_full_assemble(
    own: &DeviceBuffer,
    full: &DeviceBuffer,
    dst: &DeviceBuffer,
    rank: usize,
    tp_size: usize,
    local_cols: usize,
    start: usize,
    rows: usize,
    stream: OnecatStream,
) -> Result<()> {
    let row_bytes = local_cols * 2;
    let slot_bytes = engram_full_stride_rows(full, tp_size, local_cols) * row_bytes;
    let bytes = rows * row_bytes;
    anyhow::ensure!(
        dst.len() >= tp_size * bytes,
        "Engram full: destination {} bytes < {} needed",
        dst.len(),
        tp_size * bytes
    );
    for s in 0..tp_size {
        let src = if s == rank {
            DevicePtr::from_buf_offset(own, start * row_bytes)
        } else {
            DevicePtr::from_buf_offset(full, s * slot_bytes + start * row_bytes)
        };
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf_offset(dst, s * bytes),
            src,
            bytes,
            stream,
        )?;
    }
    Ok(())
}

/// Output pointer of peer `s`'s GEMM in the full buffer.
pub(super) fn engram_full_slot(
    full: &DeviceBuffer,
    s: usize,
    tp_size: usize,
    local_cols: usize,
) -> DeviceMutPtr {
    let slot_bytes = engram_full_stride_rows(full, tp_size, local_cols) * local_cols * 2;
    DeviceMutPtr::from_buf_offset(full, s * slot_bytes)
}
