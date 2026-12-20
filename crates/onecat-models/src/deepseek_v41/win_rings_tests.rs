// SPDX-License-Identifier: Apache-2.0
// State/KV sizing replayed on the G5 failure (step g1219200901-E-p01, 2026-12-19, rank 1):
// free before the rings 3,036.2 MiB, headroom 2,048 MiB + DSpark reserve 904.72 MiB, 40 layers,
// MAX_CONTEXT 16,384, block 16, dcp 4, 27,200 B per physical block (log: free_mib=2956 after
// "+80.0" MiB of rings, num_prefix_slots=7, usable_kv_blocks=540).

use super::super::types::resolve_dsv41_prefix_snapshot_slots;
use super::*;

const MIB: f64 = 1_048_576.0;
const LAYERS: usize = 40;
// No ratio-2 layers in V4.1 Flash (27,200 B/block = 680 B x 40 rows: ratio-4 sources only).
const C2_STATES: usize = 0;
const ACTIVE: usize = 2;
const BPB: usize = 27_200;
const DCP: usize = 4;
const BLOCK: usize = 16;

fn mib(x: f64) -> u64 {
    (x * MIB) as u64
}

struct Sized {
    prefix_slots: usize,
    ring_bytes: usize,
    usable_kv_blocks: usize,
}

/// The order of `init.rs`: KV floor (reserve active only), prefix-slot resolver, rings, c2 states,
/// then the KV pool from what is left above the headroom.
fn size(pre_ring_free: u64, headroom: u64, fixed: bool, max_context: usize) -> Sized {
    let kv_floor = fixed as u64 * kv_floor_bytes(max_context, BLOCK, DCP, BPB);
    let prefix_slots = resolve_dsv41_prefix_snapshot_slots(
        true,
        pre_ring_free,
        headroom + kv_floor,
        ACTIVE,
        LAYERS,
        C2_STATES,
        0.5,
    );
    let total = ACTIVE + prefix_slots;
    let ring_bytes = ring_charged_bytes(total, LAYERS, fixed);
    let c2_bytes = C2_STATES * charged_bytes(total * 2 * 512 * 4);
    let free_at_kv = pre_ring_free.saturating_sub((ring_bytes + c2_bytes) as u64);
    let usable_kv_blocks = usable_kv_blocks_for(free_at_kv.saturating_sub(headroom), BPB, DCP);
    Sized {
        prefix_slots,
        ring_bytes,
        usable_kv_blocks,
    }
}

fn g5_rank1_headroom() -> u64 {
    mib(2048.0) + mib(854.868_965_148_925_8 + 17.851_318_359_375 + 32.0)
}

#[test]
fn bytes_per_phys_block_matches_the_g5_log() {
    // 27,200 B in the KV sizing log line; mirrors the loop it replaced in init.rs.
    let mut by_loop = 0usize;
    let ratios = [4, 4, 4, 4, 4, 4, 4, 4, 4, 4];
    for &r in &ratios {
        by_loop += (16 / r as usize) * 680;
    }
    assert_eq!(kv_bytes_per_phys_block(&ratios, 16), by_loop);
    assert_eq!(by_loop, BPB);
}

#[test]
fn ring_rounding_explains_the_80_mib() {
    // 9 total slots x 147,456 B = 1.27 MiB per layer -> 2 MiB each -> 80 MiB (log "+80.0").
    assert_eq!(ring_charged_bytes(9, LAYERS, false), 80 << 20);
    assert_eq!(ring_charged_bytes(11, LAYERS, false), 80 << 20);
    // Pooled: 9 x 147,456 x 40 = 50.6 MiB -> 52 MiB.
    assert_eq!(ring_charged_bytes(9, LAYERS, true), 52 << 20);
    // At the 262K slot counts (77 slots, 10.8 MiB per layer): 480 MiB per layer vs 434 MiB pooled.
    assert_eq!(ring_charged_bytes(77, LAYERS, false), 480 << 20);
    assert_eq!(ring_charged_bytes(77, LAYERS, true), 434 << 20);
}

#[test]
fn kv_floor_covers_one_context() {
    let floor = kv_floor_bytes(16_384, BLOCK, DCP, BPB);
    assert_eq!(floor, (256 + 1) * BPB as u64);
    // The floor is exactly enough: usable blocks cover 16,384 / 16 = 1,024 blocks.
    assert!(usable_kv_blocks_for(floor, BPB, DCP) >= 1_024);
    assert!(usable_kv_blocks_for(floor - BPB as u64, BPB, DCP) < 1_024);
}

#[test]
fn g5_rank1_failure_reproduced_by_the_old_sizing() {
    let old = size(mib(3036.2), g5_rank1_headroom(), false, 16_384);
    assert_eq!(old.prefix_slots, 7, "log: num_prefix_slots=7");
    assert_eq!(old.ring_bytes, 80 << 20, "log: d_used_mib=+80.0");
    assert!(
        old.usable_kv_blocks < 1_024,
        "16K does not fit: {}",
        old.usable_kv_blocks
    );
}

#[test]
fn g5_all_ranks_fit_16k_with_the_fix() {
    // (free before rings, reserve MiB) per rank from the same step log.
    let ranks = [
        (3052.2, 906.126_533_508_300_8),
        (3036.2, 904.720_283_508_300_8),
        (3050.2, 904.720_283_508_300_8),
        (3058.2, 903.314_033_508_300_8),
    ];
    for (r, &(free, reserve)) in ranks.iter().enumerate() {
        let new = size(mib(free), mib(2048.0) + mib(reserve), true, 16_384);
        assert!(
            new.usable_kv_blocks >= 1_024,
            "rank {r}: {} blocks, {} prefix slots",
            new.usable_kv_blocks,
            new.prefix_slots
        );
    }
}

#[test]
fn default_path_unchanged_without_the_reserve() {
    // No reserve (s3 FULL config, headroom 2,048): same slots and ring bytes as before the fix,
    // because `fixed` is false there (no KV floor, per-layer rings).
    let a = size(mib(2900.0), mib(2048.0), false, 262_144);
    assert_eq!(
        a.ring_bytes,
        ring_charged_bytes(ACTIVE + a.prefix_slots, LAYERS, false)
    );
    assert!(a.prefix_slots >= 64);
}
