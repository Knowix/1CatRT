// SPDX-License-Identifier: Apache-2.0
// 1CatRT — start-up rules of the packed 4-bit compressed KV (issue #89, `ONECAT_DSV41_KV_FP4`,
// `ONECAT_DSV41_KV_FP4_MIXED` and `ONECAT_DSV41_KV_FP4_INDEXER`, all off by default). Format, row sizes and switches: `onecat_plan::Dsv41KvFormat`.
//
// The rank keeps the same buffers, block tables and block ids as with INT8; only the bytes per row change. This
// file holds what is decided once at load: which combinations are refused, which part of the format emulation is
// dropped, how many prefix-snapshot slots are taken before the pool, and whether the pool holds a full context.

use anyhow::{Result, ensure};
use onecat_plan::Dsv41KvFormat;
use onecat_plan::dsv41_kv_format::{KV_FP4_ENV, KV_FP4_INDEXER_ENV, KV_FP4_MIXED_ENV};
use tracing::info;

use super::kv_fp4_emul::{KV_FP4_EMUL_ENV, KvEmul};

/// Index heads the 4-bit index-key kernels are built for (all heads of the model, over every DCP shard).
const FP4_INDEX_HEADS: usize = 32;

/// Query heads per card the DeepSeek-V4.1 attention kernels take, in every KV format.
const ATTN_LOCAL_Q_HEADS: i32 = 16;

/// Refuses a packed run on a TP split the attention kernels do not have, instead of a failure at graph capture.
/// INT8 is left as it was. Drop this check when the kernels accept other head counts: nothing in the packed
/// format depends on the TP size.
pub(super) fn check_query_heads(fmt: Dsv41KvFormat, local_q_heads: i32) -> Result<()> {
    ensure!(
        fmt.is_int8() || local_q_heads == ATTN_LOCAL_Q_HEADS,
        "{KV_FP4_ENV} / {KV_FP4_MIXED_ENV} / {KV_FP4_INDEXER_ENV}: this TP split leaves {local_q_heads} query heads per card, and the \
         DeepSeek-V4.1 attention kernels take {ATTN_LOCAL_Q_HEADS} (with any KV format); use a TP size that \
         gives {ATTN_LOCAL_Q_HEADS}"
    );
    Ok(())
}

/// Refuses a stage the 4-bit index kernels cannot score. `total_idx_heads` is `None` on a stage without indexer.
pub(super) fn check_index_heads(fmt: Dsv41KvFormat, total_idx_heads: Option<usize>) -> Result<()> {
    if let (true, Some(h)) = (fmt.key_fp4, total_idx_heads) {
        ensure!(
            h == FP4_INDEX_HEADS,
            "{KV_FP4_INDEXER_ENV}=1 needs {FP4_INDEX_HEADS} index heads in total, this checkpoint has {h}; \
             unset it ({KV_FP4_ENV}=1 and {KV_FP4_MIXED_ENV}=1 work without it)"
        );
    }
    Ok(())
}

/// The emulation left to run. A part that is stored in 4 bits is encoded from the unrounded FP16 values: rounding
/// it first would round twice (the two roundings can differ when a group's scale is tiny). In the mixed format it would
/// also put the INT8 RoPE values on the 4-bit grid. The window ring and the index query are never packed, so their
/// emulation stays available.
pub(super) fn effective_emul(emul: KvEmul, fmt: Dsv41KvFormat) -> KvEmul {
    KvEmul {
        latent: emul.latent && fmt.latent.is_int8(),
        key: emul.key && !fmt.key_fp4,
        ..emul
    }
}

/// Load-time check and log line; returns the emulation this rank runs.
pub(super) fn init(
    rank: usize,
    fmt: Dsv41KvFormat,
    emul: KvEmul,
    (local_q_heads, total_idx_heads): (i32, Option<usize>),
) -> Result<KvEmul> {
    check_query_heads(fmt, local_q_heads)?;
    check_index_heads(fmt, total_idx_heads)?;
    let run = effective_emul(emul, fmt);
    if fmt.is_packed() {
        info!(
            rank,
            format = fmt.as_str(),
            row_bytes = ?fmt.row_bytes(),
            emulation_dropped = run != emul,
            "DeepSeek-V4.1 packed 4-bit KV ({KV_FP4_ENV}, {KV_FP4_MIXED_ENV}, {KV_FP4_INDEXER_ENV}); emulation \
             {KV_FP4_EMUL_ENV} is dropped for packed parts"
        );
    }
    Ok(run)
}

/// Prefix-snapshot slots, taken before the pool. `resolve(floor)` is the ordinary rule with `floor` bytes kept for
/// the pool. Packed: the slots INT8 would get with one full context kept, so the bytes the format saves go to the
/// pool and not to more snapshots; when INT8 leaves none, what the packed context leaves.
pub(super) fn prefix_slots(
    fmt: Dsv41KvFormat,
    floor: impl Fn(Dsv41KvFormat) -> u64,
    resolve: impl Fn(u64) -> usize,
) -> usize {
    if fmt.is_int8() {
        return resolve(floor(fmt));
    }
    match resolve(floor(Dsv41KvFormat::INT8)) {
        0 => resolve(floor(fmt)),
        n => n,
    }
}

/// What a sized pool holds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct PoolCapacity {
    /// KV bytes one token costs on this card.
    pub bytes_per_token: f64,
    pub tokens: usize,
    /// Chats of `max_context` tokens that fit at the same time.
    pub full_chats: usize,
}

impl PoolCapacity {
    pub(super) fn new(
        bytes_per_phys_block: usize,
        block_size: usize,
        dcp_size: usize,
        usable_kv_blocks: usize,
        max_context: usize,
    ) -> Self {
        let tokens = usable_kv_blocks * block_size;
        Self {
            bytes_per_token: bytes_per_phys_block as f64
                / (block_size.max(1) * dcp_size.max(1)) as f64,
            tokens,
            full_chats: tokens / max_context.max(1),
        }
    }
}

/// Logs the pool. With a packed format, refuses a pool that cannot hold one chat of `max_context` tokens. The
/// `max_concurrency` chats share the pool; how many may run at once is the scheduler's block accounting, not a
/// number fixed here.
pub(super) fn check_pool(
    rank: usize,
    fmt: Dsv41KvFormat,
    cap: PoolCapacity,
    max_context: usize,
    max_concurrency: usize,
) -> Result<()> {
    info!(
        rank,
        format = fmt.as_str(),
        bytes_per_token_per_card = cap.bytes_per_token,
        pool_tokens = cap.tokens,
        max_context,
        full_context_chats = cap.full_chats,
        max_concurrency,
        "DeepSeek-V4.1 KV pool capacity"
    );
    ensure!(
        fmt.is_int8() || cap.full_chats >= 1,
        "the KV pool holds {} tokens, less than one chat of --max-context {max_context} ({:.1} B per token and \
         card, {} chat slots share the pool). Lower --max-context, or free VRAM (KV headroom, prefix-snapshot \
         slots, drafter)",
        cap.tokens,
        cap.bytes_per_token,
        max_concurrency
    );
    Ok(())
}

#[cfg(test)]
#[path = "kv_fp4_store_tests.rs"]
mod tests;
