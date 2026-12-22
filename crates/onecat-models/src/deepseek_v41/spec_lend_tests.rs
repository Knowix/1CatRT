// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — switch and loan layout tests (CPU only).

use super::*;

const MIB: usize = 1 << 20;
const G: usize = 2 * MIB;

/// DeepSeek-V4.1 KV tensors per block: 10 sources of ratio 4 at block size 16 (4 rows each), four tensors each
/// (`comp_kv_i8`, `comp_kv_scales`, `k_idx_i8`, `k_idx_scales`): 27,200 bytes per block in all.
fn dsv41_blocks() -> Vec<usize> {
    let mut v = Vec::new();
    for _ in 0..10 {
        v.extend([4 * 512, 4 * 32, 4 * 128, 4 * 8]);
    }
    v
}

fn needs() -> LendNeeds {
    LendNeeds {
        dspark: true,
        solo_lean: true,
        dcp_size: 1,
        pp_size: 1,
    }
}

#[test]
fn parse_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some(" off ")] {
        assert_eq!(parse_spec_lend(off).unwrap(), None);
    }
    let keep = |v: &str| parse_spec_lend(Some(v)).unwrap().unwrap().keep;
    assert_eq!(keep("on"), LoanKeep::Secs(1800));
    assert_eq!(keep("keep:60"), LoanKeep::Secs(60));
    assert_eq!(keep("keep:inf"), LoanKeep::Inf);
    assert_eq!(keep(" auto "), LoanKeep::Auto { fallback_s: 300 });
    for bad in [
        "1", "yes", "keep:", "keep:0", "keep:-5", "keep:1.5", "keep:INF", "lend", "auto:", "AUTO",
    ] {
        assert!(parse_spec_lend(Some(bad)).is_err(), "{bad}");
    }
}

#[test]
fn refused_without_its_needs() {
    assert_eq!(
        spec_lend_for(
            None,
            LendNeeds {
                dspark: false,
                ..needs()
            }
        )
        .unwrap(),
        None
    );
    assert!(spec_lend_for(Some("on"), needs()).unwrap().is_some());
    assert!(
        spec_lend_for(
            Some("on"),
            LendNeeds {
                dspark: false,
                ..needs()
            }
        )
        .is_err()
    );
    assert!(
        spec_lend_for(
            Some("on"),
            LendNeeds {
                solo_lean: false,
                ..needs()
            }
        )
        .is_err()
    );
    assert!(
        spec_lend_for(
            Some("on"),
            LendNeeds {
                dcp_size: 4,
                ..needs()
            }
        )
        .is_err()
    );
    assert!(
        spec_lend_for(
            Some("on"),
            LendNeeds {
                pp_size: 2,
                ..needs()
            }
        )
        .is_err()
    );
}

fn check_invariants(p: &LendPlan, need: usize) {
    assert!(p.region_bytes >= need);
    let lo = p.lent_lo();
    let mut region = 0;
    for t in &p.tensors {
        let s = t.block_bytes;
        assert_eq!(t.va_bytes % p.gran, 0);
        assert_eq!(t.head_end % p.gran, 0);
        assert_eq!(t.tail_start % p.gran, 0);
        assert!(t.va_bytes >= (p.pool_blocks + 1) * s);
        assert!(t.head_end <= t.tail_start && t.tail_start <= t.va_bytes);
        assert_eq!(t.movable * p.gran, t.tail_start - t.head_end);
        if t.movable > 0 {
            // Every block below the lent range and the dummy block stay backed; movable chunks hold lent
            // blocks only.
            assert!(t.head_end >= lo * s);
            assert!(t.tail_start <= p.pool_blocks * s);
        } else {
            assert_eq!(t.head_end, t.va_bytes);
        }
        assert_eq!(t.region_offset, region);
        region += t.movable * p.gran;
    }
    assert_eq!(region, p.region_bytes);
    let va: usize = p.tensors.iter().map(|t| t.va_bytes / p.gran).sum();
    assert_eq!(p.fixed_chunks() + p.movable_chunks(), va);
}

#[test]
fn fewest_blocks_for_the_drafter() {
    let blocks = dsv41_blocks();
    // A9-sized pool (1,375,616 tokens = 85,976 blocks), drafter 855 MiB + 32 MiB slack.
    let need = 887 * MIB;
    let p = LendPlan::new(&blocks, 85_976, G, need).unwrap();
    check_invariants(&p, need);
    // One block fewer would not hold the drafter.
    let fewer = LendPlan::layout(&blocks, 85_976, G, p.lent_blocks - 1).1;
    assert!(fewer < need);
    // Per block 27,200 bytes: at least need / 27,200 blocks, and the 2 MiB rounding of 40 tensors costs at most
    // 2 chunks per tensor.
    let floor = need / 27_200;
    assert!(p.lent_blocks >= floor);
    assert!(
        p.lent_blocks <= floor + (40 * 2 * G) / 27_200 + 1,
        "{}",
        p.lent_blocks
    );
    // The small scale tensors are never split.
    assert!(
        p.tensors
            .iter()
            .filter(|t| t.block_bytes == 32)
            .all(|t| t.movable == 0)
    );
}

#[test]
fn random_layouts_hold() {
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..300 {
        let n = 1 + (next() % 12) as usize;
        let blocks: Vec<usize> = (0..n).map(|_| 8 * (1 + (next() % 600) as usize)).collect();
        let pool = 2 + (next() % 200_000) as usize;
        let total: usize = blocks.iter().map(|s| s * pool).sum();
        let need = (next() as usize) % (total / 2 + 1);
        match LendPlan::new(&blocks, pool, G, need) {
            Ok(p) => {
                check_invariants(&p, need);
                if p.lent_blocks > 0 {
                    assert!(LendPlan::layout(&blocks, pool, G, p.lent_blocks - 1).1 < need);
                }
            }
            Err(_) => assert!(LendPlan::layout(&blocks, pool, G, pool - 1).1 < need),
        }
    }
}

#[test]
fn too_small_a_pool_is_refused() {
    assert!(LendPlan::new(&[2048], 100, G, 887 * MIB).is_err());
    assert!(LendPlan::new(&[2048], 1, G, 1).is_err());
    assert!(LendPlan::new(&[2048], 100, 3, 1).is_err());
    assert!(LendPlan::new(&[], 100, G, 1).is_err());
}

#[test]
fn no_decode_graph_commits_with_the_loan() {
    // Risks 1 and 10: decode graphs replay in either state, so with the loan none holds a drafter kernel; rounds
    // (spec graphs) are unchanged and run only while the drafter is mapped.
    for base in [false, true] {
        assert!(!decode_graph_commits_with_lend(true, base));
        assert_eq!(decode_graph_commits_with_lend(false, base), base);
    }
}

#[test]
fn only_the_weights_leave_the_fixed_reserve() {
    // Risk 7: the drafter's rings and scratch stay ordinary memory (never unmapped); only the weights go to the
    // region, with the region slack on top.
    use super::super::dspark_reserve::DsparkReserve;
    use super::super::spec_lend_vmm::{LEND_REGION_SLACK_BYTES, split_reserve};
    let r = DsparkReserve::from_parts(855 * MIB as u64, 21 * MIB as u64);
    let (off, need) = split_reserve(None, r);
    assert_eq!((off, need), (r, 0));
    let (on, need) = split_reserve(
        Some(LendMode {
            keep: LoanKeep::Secs(1800),
        }),
        r,
    );
    assert_eq!(on.weights, 0);
    assert_eq!((on.scratch, on.slack), (r.scratch, r.slack));
    assert_eq!(need, r.weights + LEND_REGION_SLACK_BYTES);
}
