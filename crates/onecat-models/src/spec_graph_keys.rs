// SPDX-License-Identifier: Apache-2.0
// 1CatRT — CUDA Graph key bases of the MTP phases and the two-dimensional spec key (moved from lib.rs unchanged,
// stack-fast17, so lib.rs stays under the 800-line gate after #66 + #67 + #68).

/// CUDA Graph bucket key bases for MTP draft, target verify, and MTP post-verify sync.
pub const MTP_DRAFT_GRAPH_BASE: u64 = 0x10000;
pub const MTP_VERIFY_GRAPH_BASE: u64 = 0x20000;
pub const MTP_SYNC_GRAPH_BASE: u64 = 0x30000;

/// Two-dimensional CUDA Graph cache key for `(bucket_size, k)` speculative tiers.
/// Keeps `base + bucket_size` for `k == max_k` and separates secondary tiers `k < max_k`
/// inside each phase's `0x10000`-key range (`k <= 7`, `bucket_size <= 255`).
#[inline]
pub const fn spec_graph_key(base: u64, bucket_size: usize, k: usize, max_k: usize) -> u64 {
    if k == max_k {
        base + bucket_size as u64
    } else {
        base + ((k as u64) << 8) + bucket_size as u64
    }
}

/// W30 B1 (`ONECAT_DSV41_SPEC_MULTI_WIDTHS`): `set_mtp_capture_width(RAGGED_CAPTURE_WIDTH_BASE + rows)` arms the capture
/// of a verify graph with `rows` rows split unevenly over the bucket's chats (no real width reaches this value).
pub const RAGGED_CAPTURE_WIDTH_BASE: usize = 0x100;

/// Key of the ragged verify graph of `rows` (<= 15) rows over `bucket_size` (<= 15) chats: inside the verify range at
/// `0x800..0x900`, above every `spec_graph_key` (`< 0x800`), so a long tier (`long_verify_graph_key`) stays below the
/// sync base as well.
#[inline]
pub const fn ragged_verify_graph_key(bucket_size: usize, rows: usize) -> u64 {
    MTP_VERIFY_GRAPH_BASE + 0x800 + (((rows & 0xF) as u64) << 4) + (bucket_size & 0xF) as u64
}
