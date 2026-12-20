// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W18 (`ONECAT_DSV41_NODCP=1`, default off): DeepSeek-V4.1 at TP > 1 with DCP 1.
//
// With DCP 1 every rank attends with its own 16 query heads over the WHOLE compressed KV, so it must
// also hold the whole compressed KV / index-key cache (the plan sizes the pool with dcp_size 1, so
// physical block = virtual block on every rank and the INT8 writes keep every row) and score the
// sparse indexer with ALL index heads (`mla_dcp.rs` uses `total_idx_heads = local_idx_heads * dcp`).
// The EXL3 loader keeps `attn.indexer.wq_b` whole (`onecat_exl3::plan::dsv41_nodcp_replicated`); the
// raw `attn.indexer.weights_proj.weight` is TP-split in the aux pack, so this file rebuilds the whole
// tensor from the per-rank `.1cw` files: the exact packed FP16 bytes of every rank (FNV-checked by
// `OnecwFile`), concatenated in rank order, which is how `pack_dsv41_exl3::row_split` cut them.
// A load at TP > 1 with DCP 1 whose indexer is not whole is refused (`check_full_indexer`): scoring
// with 8 of 32 heads would silently give wrong top-k sets.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use onecat_weights::{OnecwFile, WeightArena};

/// Prefill shadows of the other DCP shards (lever 3 `ONECAT_PREFILL_LOCALKV`, W13 #5 `ONECAT_PREFILL_LOCALIDX`):
/// with DCP 1 (this switch, or TP 1) every rank already holds the whole KV and index keys and the prefill
/// attention has no DCP collective, so there is nothing to shadow: logged, not refused.
pub(super) fn shadow_wanted(requested: bool, dcp_size: usize, rank: usize, env: &str) -> bool {
    if requested && dcp_size == 1 {
        tracing::info!(
            rank,
            "{env}=1 ignored with dcp_size 1 (whole KV on every rank, no shadow)"
        );
    }
    requested && dcp_size != 1
}

/// Opens the EXL3 source (`weights::open_exl3_source`) and returns it with the W18 switch state
/// (`dcp_size` 1 at TP > 1), after the switch line and topology check (`check_load`).
pub(super) fn open_source(
    rank: usize,
    tp_size: usize,
    dcp_size: usize,
) -> Result<(Option<super::weights::Exl3Source>, bool)> {
    let nodcp = onecat_plan::dsv41_nodcp::needs_replicated_attention_state(tp_size, dcp_size);
    let src = super::weights::open_exl3_source(tp_size)?;
    check_load(rank, tp_size, nodcp, src.is_some())?;
    Ok((src, nodcp))
}

/// Load-time switch line and topology check: the replicated indexer query projection comes from
/// the EXL3 dense loader, so DCP 1 at TP > 1 needs an EXL3 checkpoint.
pub(super) fn check_load(rank: usize, tp_size: usize, nodcp: bool, has_exl3: bool) -> Result<()> {
    if !nodcp {
        return Ok(());
    }
    tracing::info!(
        rank,
        tp_size,
        "DeepSeek-V4.1 no-DCP (ONECAT_DSV41_NODCP): heads-only attention split, whole indexer \
         (wq_b + weights_proj) and whole compressed KV / index keys on every rank"
    );
    ensure!(
        has_exl3,
        "ONECAT_DSV41_NODCP=1 at TP {tp_size} needs an EXL3 checkpoint (ONECAT_EXL3_DIR): the \
         replicated indexer query projection is built by the EXL3 dense loader"
    );
    Ok(())
}

/// Full MAX_CONTEXT slots of a whole-KV pool of `usable_kv_blocks` blocks.
pub(super) fn full_ctx_slots(
    usable_kv_blocks: usize,
    block_size: usize,
    max_context: usize,
) -> usize {
    (usable_kv_blocks * block_size) / max_context.max(1)
}

/// KV-pool line and refusal when the replicated pool cannot hold one MAX_CONTEXT (`init.rs`).
pub(super) fn check_pool(
    rank: usize,
    nodcp: bool,
    usable_kv_blocks: usize,
    block_size: i32,
    max_context: usize,
) -> Result<()> {
    if !nodcp {
        return Ok(());
    }
    let bs = block_size.max(1) as usize;
    let slots = full_ctx_slots(usable_kv_blocks, bs, max_context);
    tracing::info!(
        rank,
        usable_kv_blocks,
        kv_tokens = usable_kv_blocks * bs,
        max_context,
        full_ctx_slots = slots,
        "DeepSeek-V4.1 no-DCP KV pool (whole KV per rank)"
    );
    ensure!(
        slots >= 1,
        "ONECAT_DSV41_NODCP=1: the replicated KV pool holds {} tokens per rank, less than one \
         MAX_CONTEXT ({max_context}); lower MAX_CONTEXT (or the headroom / prefix-snapshot slots)",
        usable_kv_blocks * bs
    );
    Ok(())
}

/// One whole per-head tensor rebuilt from the TP shards: row-major `[rows, cols]` FP16 bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct FullRows {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) bytes: Vec<u8>,
}

/// Concatenates per-rank row shards (rank order). Every shard must be FP16 `[rows_r, cols]` with
/// the same `rows_r` and `cols`, and hold exactly `rows_r * cols * 2` bytes.
pub(super) fn concat_rank_rows(
    name: &str,
    shards: &[(String, Vec<i64>, Vec<u8>)],
) -> Result<FullRows> {
    ensure!(!shards.is_empty(), "{name}: no shards");
    let (dtype0, shape0, _) = &shards[0];
    ensure!(
        shape0.len() == 2 && shape0[0] > 0 && shape0[1] > 0,
        "{name}: shard shape {shape0:?} is not [rows, cols]"
    );
    let (rows_r, cols) = (shape0[0] as usize, shape0[1] as usize);
    let mut bytes = Vec::with_capacity(shards.len() * rows_r * cols * 2);
    for (r, (dtype, shape, b)) in shards.iter().enumerate() {
        if dtype != dtype0 || dtype != "fp16" {
            bail!("{name}: rank {r} shard dtype {dtype} (rank 0: {dtype0}), expected fp16");
        }
        ensure!(
            shape == shape0,
            "{name}: rank {r} shard shape {shape:?} differs from rank 0's {shape0:?}"
        );
        ensure!(
            b.len() == rows_r * cols * 2,
            "{name}: rank {r} shard holds {} bytes, expected {}",
            b.len(),
            rows_r * cols * 2
        );
        bytes.extend_from_slice(b);
    }
    Ok(FullRows {
        rows: rows_r * shards.len(),
        cols,
        bytes,
    })
}

/// Reads `name` from `rank{0..tp}.1cw` in `pack_dir` and returns the whole tensor.
pub(super) fn read_full_rows_from_pack(pack_dir: &Path, name: &str, tp: usize) -> Result<FullRows> {
    let mut shards = Vec::with_capacity(tp);
    for r in 0..tp {
        let path = WeightArena::rank_file_path(pack_dir, r);
        let f = OnecwFile::open(&path)?;
        let Some(meta) = f.tensor(name) else {
            bail!("{name} not found in {}", path.display());
        };
        ensure!(
            !meta.replicated,
            "{name} is replicated in {}: nothing to rebuild",
            path.display()
        );
        let (dtype, shape) = (meta.dtype.clone(), meta.shape.clone());
        let Some(bytes) = f.read_tensor_bytes(name)? else {
            bail!("{name}: no payload in {}", path.display());
        };
        shards.push((dtype, shape, bytes));
    }
    concat_rank_rows(name, &shards)
}

/// Index-key width for the whole-indexer guard: the layer's own `wk` output rows, else the width of
/// the last layer that had a `wk` (layers 24/28/32/36 reuse earlier index keys and carry none; 0
/// when no earlier layer had one, which `check_full_indexer` refuses).
pub(super) fn indexer_key_width(own_wk_rows: Option<usize>, last_seen: usize) -> usize {
    own_wk_rows.unwrap_or(last_seen)
}

/// Load-time guard: under DCP 1 at TP > 1 the indexer must be whole on this rank, i.e. the
/// `weights_proj` rows equal the index heads (`expect_heads`) and `wq_b` has `heads * idx_dim`
/// output rows, `idx_dim` being the index-key width (`wk` output rows).
pub(super) fn check_full_indexer(
    layer: usize,
    heads: usize,
    expect_heads: usize,
    wq_b_out: usize,
    idx_dim: usize,
) -> Result<()> {
    if heads != expect_heads || idx_dim == 0 || wq_b_out != heads * idx_dim {
        bail!(
            "ONECAT_DSV41_NODCP=1: layer {layer} indexer is not whole on this rank (weights_proj rows \
             {heads}, expected {expect_heads}; wq_b rows {wq_b_out}, expected {} = heads x {idx_dim}). \
             DCP 1 at TP > 1 needs the replicated indexer (EXL3 checkpoint + aux pack); refusing to \
             load rather than score with a subset of the index heads",
            expect_heads * idx_dim
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_width_carries_over_to_layers_without_wk() {
        // layers 2..20 have wk (128 rows); 24/28/32/36 reuse earlier keys (no wk): 32 heads x 128 = 4096
        let mut w = 0;
        for own in [Some(128), Some(128), None, None] {
            w = indexer_key_width(own, w);
            assert!(check_full_indexer(24, 32, 32, 4096, w).is_ok());
        }
        // first indexer layer without wk: refused, never a silent 0-width guard pass
        assert_eq!(indexer_key_width(None, 0), 0);
        assert!(check_full_indexer(24, 32, 32, 4096, 0).is_err());
    }

    fn shard(rows: i64, cols: i64, fill: u8) -> (String, Vec<i64>, Vec<u8>) {
        (
            "fp16".to_string(),
            vec![rows, cols],
            vec![fill; (rows * cols * 2) as usize],
        )
    }

    #[test]
    fn concat_keeps_rank_order_and_bytes() {
        let shards: Vec<_> = (0..4u8).map(|r| shard(8, 3, r + 1)).collect();
        let full = concat_rank_rows("w", &shards).unwrap();
        assert_eq!((full.rows, full.cols), (32, 3));
        assert_eq!(full.bytes.len(), 32 * 3 * 2);
        for r in 0..4usize {
            let sl = &full.bytes[r * 8 * 3 * 2..(r + 1) * 8 * 3 * 2];
            assert!(sl.iter().all(|&b| b == r as u8 + 1), "rank {r} slice");
        }
    }

    #[test]
    fn concat_refuses_mismatches() {
        let mut s = vec![shard(8, 3, 0), shard(8, 3, 0)];
        s[1].1 = vec![4, 3];
        assert!(concat_rank_rows("w", &s).is_err());
        let mut s = vec![shard(8, 3, 0), shard(8, 3, 0)];
        s[1].0 = "bf16".into();
        assert!(concat_rank_rows("w", &s).is_err());
        let mut s = vec![shard(8, 3, 0)];
        s[0].2.pop();
        assert!(concat_rank_rows("w", &s).is_err());
        assert!(concat_rank_rows("w", &[]).is_err());
        assert!(concat_rank_rows("w", &[("fp16".into(), vec![24], vec![0; 48])]).is_err());
    }

    #[test]
    fn load_and_pool_checks_are_noops_when_off() {
        assert!(check_load(0, 4, false, false).is_ok());
        assert!(check_load(0, 4, true, false).is_err());
        assert!(check_load(0, 4, true, true).is_ok());
        assert!(check_pool(0, false, 0, 16, 262_144).is_ok());
        // Today's pool on the limiting rank, whole KV: 14,966 blocks = 239,456 tokens.
        assert_eq!(full_ctx_slots(14_966, 16, 262_144), 0);
        assert!(check_pool(0, true, 14_966, 16, 262_144).is_err());
        assert!(check_pool(0, true, 16_384, 16, 262_144).is_ok());
        assert_eq!(full_ctx_slots(14_966, 16, 16_384), 14);
    }

    #[test]
    fn guard_accepts_only_the_whole_indexer() {
        assert!(check_full_indexer(2, 32, 32, 4096, 128).is_ok());
        // Plain DCP 1 load today: 8 of 32 heads on the rank.
        assert!(check_full_indexer(2, 8, 32, 1024, 128).is_err());
        // Whole weights_proj but a TP-sliced wq_b.
        assert!(check_full_indexer(2, 32, 32, 1024, 128).is_err());
        assert!(check_full_indexer(2, 32, 32, 4096, 0).is_err());
    }
}
