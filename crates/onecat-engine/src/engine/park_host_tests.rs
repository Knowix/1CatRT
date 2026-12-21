// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — layout arithmetic and copy plan. Whole conversations: `park_chat_tests.rs`.

use super::*;

const BLOCK: usize = 27_200;
const STATE: usize = 40 * 147_456 + 3 * 4_096;

#[test]
fn layout_splits_the_budget_and_never_exceeds_it() {
    let per_rank = 2usize << 30; // --hicache-gb 8 on four ranks
    for (dcp, snapshots) in [(1, 108), (4, 228)] {
        let l = park_layout(ModelFamily::DeepseekV41, per_rank, BLOCK, STATE, 16, dcp).unwrap();
        assert_eq!(l.state_slots, snapshots, "dcp {dcp}");
        let used = l.kv_slots_per_shard * BLOCK + l.state_slots * STATE;
        assert!(used <= per_rank && per_rank - used < BLOCK);
        assert!(l.total_kv_slots() * 16 >= snapshots * 8_192);
    }
    let one = 512 * BLOCK + STATE;
    let f = |bytes, state| park_layout(ModelFamily::DeepseekV41, bytes, BLOCK, state, 16, 1);
    assert_eq!(f(one, STATE).unwrap().state_slots, 1);
    assert!(f(one - 1, STATE).is_none(), "no room for one snapshot");
    assert!(f(per_rank, 0).is_none(), "no snapshot slots on the GPU");
    assert!(park_layout(ModelFamily::Qwen35Dense, per_rank, BLOCK, STATE, 16, 1).is_none());
}

#[test]
fn a_rank_refuses_to_pin_the_last_host_ram() {
    let avail = parse_mem_available("MemTotal: 65733976 kB\nMemAvailable:   63611540 kB\n");
    assert_eq!(avail, Some(63_611_540 * 1024));
    assert_eq!(parse_mem_available("MemFree: 1 kB\n"), None);
    assert!(check_host_ram(2 << 30, avail).is_ok());
    assert!(check_host_ram(2 << 30, Some(10 << 30)).is_ok());
    assert!(check_host_ram(2 << 30, Some((10 << 30) - 1)).is_err());
    assert!(
        check_host_ram(2 << 30, None).is_ok(),
        "unknown: do not block"
    );
}

fn evict(l1: usize, l2: usize, state: Option<usize>) -> HiCacheEvictOp {
    HiCacheEvictOp {
        block_hash: 0,
        l1_block_id: l1,
        l2_slot_id: l2,
        gdn_snapshot_slot: state,
    }
}

fn restore(l2: usize, l1: usize, state: Option<usize>) -> HiCachePrefetchOp {
    HiCachePrefetchOp {
        block_hash: 0,
        l2_slot_id: l2,
        dst_l1_block_id: l1,
        dst_gdn_snapshot_slot: state,
    }
}

#[test]
fn plan_orders_parks_before_restores_and_reports_broken_ops() {
    const SKIP: usize = HICACHE_SKIP_KV_EVICT_L1_BLOCK;
    let layout = ParkLayout {
        kv_slots_per_shard: 2,
        state_slots: 1,
        shards: 4,
    };
    let mut p = ParkSlots::new(layout);
    let got = p
        .plan(
            &[
                evict(5, 1, None),
                evict(SKIP, 1, Some(9)),
                evict(1, 5, None),
            ],
            &[restore(1, 9, Some(10))],
        )
        .unwrap();
    assert_eq!(
        got,
        vec![
            ParkCopy::KvOut { block: 5, kv: 0 },
            ParkCopy::StateOut { slot: 9, buf: 0 },
            ParkCopy::KvOut { block: 1, kv: 1 },
            ParkCopy::KvIn { kv: 0, block: 9 },
            ParkCopy::StateIn { buf: 0, slot: 10 },
        ]
    );
    assert!(
        p.plan(&[evict(SKIP, 5, Some(9))], &[]).is_err(),
        "buffers full"
    );
    // The release returns the buffer; the next snapshot takes it.
    let ops = [evict(SKIP, 1, None), evict(SKIP, 5, Some(9))];
    assert_eq!(
        p.plan(&ops, &[]).unwrap(),
        vec![ParkCopy::StateOut { slot: 9, buf: 0 }]
    );
    assert!(p.plan(&[], &[restore(1, 9, Some(10))]).is_err(), "released");
    assert!(p.plan(&[evict(4, 1, None)], &[]).is_err(), "wrong shard");
    assert!(p.plan(&[evict(0, 8, None)], &[]).is_err(), "slot too large");
}
