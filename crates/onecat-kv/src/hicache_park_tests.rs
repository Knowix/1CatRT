// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — index side of the exact park layout.

use super::*;

const BPB: usize = 100;

fn index(kv_slots_per_shard: usize, state_slots: usize, shards: usize) -> L2HostHiCache {
    let layout = ParkLayout {
        kv_slots_per_shard,
        state_slots,
        shards,
    };
    L2HostHiCache::new(layout.total_kv_slots() * BPB, BPB)
        .with_dcp_size(shards)
        .with_park_layout(layout)
}

fn put(l2: &mut L2HostHiCache, hash: u64, block: usize) -> Option<usize> {
    l2.record_evict(hash, block, None, None)
        .map(|op| op.l2_slot_id)
}

#[test]
fn a_block_goes_to_a_slot_of_its_own_shard_and_every_rank_gets_the_full_budget() {
    let mut l2 = index(3, 2, 4);
    for vb in 0..12usize {
        let slot = put(&mut l2, 100 + vb as u64, vb).unwrap();
        assert_eq!(
            slot % 4,
            vb % 4,
            "slot belongs to the rank that owns the block"
        );
        assert!(slot / 4 < 3);
    }
    assert_eq!(l2.l2_blocks_stored(), 12);
    // Shard 2 is full: a new shard-2 block evicts oldest entries until a shard-2 slot is free.
    let slot = put(&mut l2, 999, 2).unwrap();
    assert_eq!(slot % 4, 2);
    assert!(!l2.contains(102), "the oldest shard-2 block left");
    assert!(l2.contains(103), "newer blocks stay");
    assert_eq!(l2.dcp_shard_of(999), Some(2));
}

#[test]
fn snapshots_never_exceed_their_buffers_and_the_least_recent_one_leaves() {
    let mut l2 = index(16, 2, 1);
    for h in 1..=3u64 {
        put(&mut l2, h, h as usize).unwrap();
    }
    assert!(l2.attach_gdn_snapshot(1, 9, None));
    assert!(l2.attach_gdn_snapshot(2, 10, None));
    assert!(l2.take_released_states().is_empty());
    l2.touch(1);
    assert!(l2.attach_gdn_snapshot(3, 9, None));
    assert_eq!(l2.parked_states(), 2);
    assert!(!l2.has_gdn_snapshot(2), "2 was the least recent snapshot");
    assert!(l2.contains(2), "its KV block stays");
    assert_eq!(l2.take_released_states(), vec![l2.slot_of(2).unwrap()]);
    // A second attach of the same snapshot takes no second buffer.
    assert!(l2.attach_gdn_snapshot(3, 11, None));
    assert!(l2.take_released_states().is_empty());
    // A block evicted from RAM returns its buffer too.
    let slot = l2.remove(1).unwrap();
    assert_eq!(l2.take_released_states(), vec![slot]);
    assert_eq!(l2.parked_states(), 1);
    // No block, no snapshot.
    assert!(!l2.attach_gdn_snapshot(77, 9, None));
    assert_eq!(l2.parked_states(), 1);
}

#[test]
fn a_restore_that_needs_a_lost_snapshot_is_refused_and_pins_protect_a_running_one() {
    let mut l2 = index(8, 1, 1);
    put(&mut l2, 1, 0).unwrap();
    put(&mut l2, 2, 1).unwrap();
    assert!(l2.attach_gdn_snapshot(1, 9, None));
    let op = l2.plan_prefetch(1, 5, Some(9)).unwrap();
    assert!(
        !l2.attach_gdn_snapshot(2, 10, None),
        "the only buffer is being read by a restore"
    );
    l2.unpin_prefetch_ops(&[op]);
    assert!(l2.attach_gdn_snapshot(2, 10, None));
    assert!(l2.plan_prefetch(1, 5, Some(9)).is_none(), "snapshot gone");
    assert!(l2.plan_prefetch(1, 5, None).is_some(), "KV still there");
}

#[test]
fn releases_are_queued_before_the_op_that_reuses_the_buffer() {
    let mut pool = PagedKvPool::new(8, 16, true);
    pool.enable_park(
        ParkLayout {
            kv_slots_per_shard: 2,
            state_slots: 1,
            shards: 1,
        },
        BPB,
    );
    assert!(pool.is_parked_layout());
    pool.offload_block(1, 0);
    assert!(pool.attach_evicted_gdn_snapshot(1, 9, None));
    pool.offload_block(2, 1);
    assert!(pool.attach_evicted_gdn_snapshot(2, 10, None));
    let ops = pool.take_evict_ops();
    let kinds: Vec<(bool, Option<usize>)> = ops
        .iter()
        .map(|o| (is_state_release(o), o.gdn_snapshot_slot))
        .collect();
    assert_eq!(
        kinds,
        vec![
            (false, None),
            (false, Some(9)),
            (false, None),
            (true, None),
            (false, Some(10))
        ]
    );
    // The third block evicts block 1 from RAM (no snapshot any more: no second release).
    pool.offload_block(3, 2);
    assert_eq!(pool.take_evict_ops().len(), 1);
    // The fourth evicts block 2 and returns its buffer first.
    pool.offload_block(4, 3);
    let ops = pool.take_evict_ops();
    assert!(is_state_release(&ops[0]) && ops[0].l2_slot_id == ops[1].l2_slot_id);
}

#[test]
fn an_empty_layout_stays_off() {
    let mut pool = PagedKvPool::new(8, 16, true);
    pool.enable_park(
        ParkLayout {
            kv_slots_per_shard: 4,
            state_slots: 0,
            shards: 1,
        },
        BPB,
    );
    assert!(!pool.has_hicache());
}

#[test]
fn parking_the_leaving_chat_does_not_drop_the_returning_one() {
    let mut pool = PagedKvPool::new(8, 16, true);
    pool.enable_park(
        ParkLayout {
            kv_slots_per_shard: 2,
            state_slots: 2,
            shards: 1,
        },
        BPB,
    );
    pool.offload_block(1, 0);
    pool.offload_block(2, 1);
    pool.touch_parked(&[1, 555]);
    pool.offload_block(3, 2);
    let l2 = pool.hicache.as_ref().unwrap();
    assert!(l2.contains(1) && !l2.contains(2) && l2.contains(3));
}
