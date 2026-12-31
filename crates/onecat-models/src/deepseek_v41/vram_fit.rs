// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/m11-vram — smaller fixed VRAM of the DeepSeek-V4.1 rank. Every switch is off by default
// and keeps the output bits: a buffer is sized to what the steps use, or a table is read from host RAM.
//
//   ONECAT_DSV41_IDX_SCORE_FIT=1    index score buffers for 240 rows of this MAX_CONTEXT, not a fixed
//                                   72 MiB (~63 MiB saved at 16K context; nothing at long DCP contexts)
//   ONECAT_DSV41_WORKSPACE_MIB=N    `d_workspace` of N MiB, 96 <= N <= default (160): 64 MiB saved at 96.
//                                   Steps whose expert rows exceed N run in halves (same tokens per row)
//   ONECAT_DSV41_EMBED_HOST=1       token embedding shard in pinned host RAM (315.6 MiB; `loader_host.rs`)
//   ONECAT_DSV41_SPEC_MARKOV_HOST=1 the drafter's Markov table in pinned host RAM (63.1 MiB); the rows of
//                                   a draft step are copied to VRAM first (`stage_markov_rows`)

use anyhow::{Context, Result, ensure};
use onecat_ops::engram_late::HostMapped;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_weights::loader_host::{embed_host_on, parse_switch};
use tracing::info;

use super::types::{DSPARK_MAX_DRAFT_BATCH, DsparkDrafter};

const ENV_IDX_FIT: &str = "ONECAT_DSV41_IDX_SCORE_FIT";
const ENV_WS_MIB: &str = "ONECAT_DSV41_WORKSPACE_MIB";
const ENV_MARKOV_HOST: &str = "ONECAT_DSV41_SPEC_MARKOV_HOST";

/// Fixed FP16 elements of `d_idx_scores` before this file (64 MiB; `d_idx_blk_max` adds 1/8).
pub(super) const IDX_SCORE_DEFAULT_ELEMS: usize = 32 * 1024 * 1024;
/// Smallest `d_workspace`: above the largest dense need (Engram wkv 6,400 x 6,144 dequantised, 75 MiB).
const WS_MIN_MIB: usize = 96;

fn switch(name: &str) -> Result<bool> {
    parse_switch(name, std::env::var(name).ok().as_deref())
}

/// FP16 elements of `d_idx_scores`. `fit`: `rows` (the 240-row chunk) of the widest step this
/// context can score, so the chunk of every step is the default one; never above the default size.
pub(super) fn idx_score_elems(fit: bool, stride: usize, rows: usize, max_context: usize) -> usize {
    let default = IDX_SCORE_DEFAULT_ELEMS.max(stride * 96);
    if !fit {
        return default;
    }
    let widest = max_context.next_multiple_of(64).min(stride);
    (rows * widest).clamp(1, default)
}

pub(super) fn idx_score_elems_from_env(
    stride: usize,
    rows: usize,
    max_context: usize,
) -> Result<usize> {
    let fit = switch(ENV_IDX_FIT)?;
    Ok(idx_score_elems(fit, stride, rows, max_context))
}

/// `d_workspace` bytes: the default, or `ONECAT_DSV41_WORKSPACE_MIB` when set.
fn workspace_bytes(default: usize, v: Option<&str>) -> Result<usize> {
    let Some(v) = v.filter(|v| !v.is_empty()) else {
        return Ok(default);
    };
    let mib: usize = v
        .parse()
        .with_context(|| format!("{ENV_WS_MIB}={v}: expected MiB"))?;
    ensure!(
        (WS_MIN_MIB..=default >> 20).contains(&mib),
        "{ENV_WS_MIB}={mib}: expected {WS_MIN_MIB}..={} (dense layers need up to 75 MiB)",
        default >> 20
    );
    Ok(mib << 20)
}

pub(super) fn workspace_bytes_from_env(default: usize) -> Result<usize> {
    workspace_bytes(default, std::env::var(ENV_WS_MIB).ok().as_deref())
}

/// Rows the vocab-parallel lookup may read. With the table in host RAM the zero row (always the
/// last) is left out: the lookup writes zeros for an id outside the table, so other ranks' tokens
/// cost no PCIe read and the result is the same.
pub(super) fn embed_lookup_rows(table_rows: usize) -> Result<usize> {
    let host = embed_host_on()?;
    Ok(if host { table_rows - 1 } else { table_rows })
}

/// Logs the switches of this rank (init) and refuses `EMBED_HOST` without a vocab-parallel pack.
pub(super) fn check_and_log(rank: usize, has_vp: bool, scores: usize, ws: usize) -> Result<()> {
    let host = embed_host_on()?;
    ensure!(
        has_vp || !host,
        "ONECAT_DSV41_EMBED_HOST=1 needs a pack with embed_tokens.vp.weight (VP_EMBED=1)"
    );
    info!(
        rank,
        idx_scores_mib = (scores * 2 + scores / 8 * 2) >> 20,
        workspace_mib = ws >> 20,
        embed_host = host,
        markov_host = markov_host_on()?,
        "DeepSeek-V4.1 fixed buffers"
    );
    Ok(())
}

pub(super) fn markov_host_on() -> Result<bool> {
    switch(ENV_MARKOV_HOST)
}

/// The drafter's Markov embedding `[vocab, 256]` FP16 in host RAM, with VRAM room for the rows of
/// one draft step.
pub(super) struct MarkovHost {
    table: HostMapped,
    rows: DeviceBuffer,
    ident: DeviceBuffer,
    vocab: i32,
}

pub(super) const MARKOV_RANK: usize = 256;
/// Canonical name of the table in the drafter's raw jobs.
pub(super) const MARKOV_EMBED: &str = "markov_embed.weight";

impl MarkovHost {
    pub(super) fn new(sess: &Session, table: &[u8], stream: OnecatStream) -> Result<Self> {
        let row = MARKOV_RANK * 2;
        ensure!(
            !table.is_empty() && table.len().is_multiple_of(row),
            "markov_embed: {} bytes is not [vocab, {MARKOV_RANK}] FP16",
            table.len()
        );
        let rows = sess.alloc_buffer(DSPARK_MAX_DRAFT_BATCH * row)?;
        let ident = sess.alloc_buffer(DSPARK_MAX_DRAFT_BATCH * 4)?;
        let ids: Vec<i32> = (0..DSPARK_MAX_DRAFT_BATCH as i32).collect();
        ident.copy_from_host_slice(&ids, stream)?;
        ops_mem::stream_sync(stream)?; // `ids` is pageable
        Ok(Self {
            vocab: (table.len() / row) as i32,
            table: HostMapped::from_bytes(table)?,
            rows,
            ident,
        })
    }
}

impl DsparkDrafter {
    /// `(markov_embed, prev_tokens)` of the next Markov step of `b` sequences. Table in VRAM: the
    /// table and the previous tokens. Table in host RAM: the kernel's CTAs all read the row, so it is
    /// copied to VRAM once (row s = table[prev[s]]) and the kernel gets the row numbers 0..b instead
    /// of ids: same values, same drafts. Only an id outside the vocabulary differs (a pick over all-NaN
    /// logits): the step kernel would use row 0 of the table, here the row is zeros.
    pub(super) fn stage_markov_rows(
        &self,
        b: i32,
        stream: OnecatStream,
    ) -> Result<(DevicePtr, DevicePtr)> {
        let Some(h) = &self.markov_host else {
            return Ok((self.markov_embed, self.markov_prev_ptr()));
        };
        ops_tensor::embedding_lookup_fp16(
            self.markov_prev_ptr(),
            DevicePtr::from_raw(h.table.dev_ptr().cast()),
            DeviceMutPtr::from_buf(&h.rows),
            b,
            MARKOV_RANK as i32,
            h.vocab,
            stream,
        )?;
        Ok((DevicePtr::from_buf(&h.rows), DevicePtr::from_buf(&h.ident)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn idx_scores_keep_the_240_row_chunk() {
        // MAX_CONTEXT 16,384, no DCP: init's stride is 32,768 (it plans for at least 32K).
        let (stride, rows) = (32_768usize, 240usize);
        assert_eq!(
            idx_score_elems(false, stride, rows, 16_384),
            IDX_SCORE_DEFAULT_ELEMS
        );
        let e = idx_score_elems(true, stride, rows, 16_384);
        assert_eq!(e * 2, 7_864_320); // 7.5 MiB instead of 64
        // mla_dcp.rs: rows per chunk = min(240, elems / step stride), for every compressed length.
        for comp in [1usize, 63, 64, 4_096, 16_383, 16_384] {
            let step = comp.next_multiple_of(64).min(stride);
            assert_eq!(rows.min(e / step), rows, "comp {comp}");
        }
        // A context whose need is above the default keeps the default size.
        let long = idx_score_elems(true, 262_144, rows, 262_144);
        assert_eq!(long, idx_score_elems(false, 262_144, rows, 262_144));
    }

    #[test]
    fn workspace_only_shrinks_and_never_below_the_dense_need() {
        let d = 160 << 20;
        for v in [None, Some("")] {
            assert_eq!(workspace_bytes(d, v).unwrap(), d);
        }
        assert_eq!(workspace_bytes(d, Some("96")).unwrap(), 96 << 20);
        assert_eq!(workspace_bytes(d, Some("160")).unwrap(), d);
        for v in ["95", "161", "0", "-1", "x", "96.5"] {
            assert!(workspace_bytes(d, Some(v)).is_err(), "{v}");
        }
    }
}
