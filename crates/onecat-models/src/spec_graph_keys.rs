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
