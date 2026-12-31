// SPDX-License-Identifier: Apache-2.0
// 1CatRT — CPU tests of the local KV copy planner (`localcopy_plan.rs`).

use std::collections::HashMap;

use super::localcopy_plan::{
    CopyTable, Decision, EVICT_IDLE_STEPS, FETCH_MAX_BLOCKS, FETCH_MIN_BLOCKS, Planner, Row,
    fetch_rounds, graph_reserve, parse_switch,
};
use super::localkv_plan::{shadow_cap_blocks, shadow_slot_bytes};

const BS: i32 = 16;
const DUMMY: i32 = 60_000;

/// Table row of a conversation whose block `i` is `first + i`.
fn blocks(first: i32, pos: i32) -> Vec<i32> {
    (0..=pos / BS).map(|i| first + i).collect()
}

fn one(p: &mut Planner, slot: i32, first: i32, pos: i32) -> Decision {
    let b = blocks(first, pos);
    let d = p.plan(&[Row {
        state_slot: slot,
        pos,
        blocks: &b,
    }]);
    p.check();
    d
}

fn fetched(d: Decision) -> usize {
    match d {
        Decision::Copy { fetch } => fetch.len(),
        Decision::Dcp { reason } => panic!("DCP step: {reason}"),
    }
}

#[test]
fn switch_is_off_by_default_and_refuses_other_words() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert_eq!(parse_switch(v), Some(false), "{v:?}");
    }
    assert_eq!(parse_switch(Some("1")), Some(true));
    assert_eq!(parse_switch(Some(" on")), Some(true));
    for v in ["2", "true", "ON"] {
        assert_eq!(parse_switch(Some(v)), None, "{v}");
    }
}

#[test]
fn switched_off_it_reserves_nothing_and_leaves_the_attention_alone() {
    let lc = super::localcopy::LocalCopy::default();
    assert!(!lc.is_on() && lc.view(Some(0)).is_none());
    assert_eq!(lc.graph_reserve_bytes(), 0);
}

/// A parked conversation comes back from host RAM (`host_park.rs`) into pool blocks that a copy still
/// tracks, for the same state slot. No step wrote those blocks, so the plan alone would keep the stale copy;
/// `pool_refilled` drops every copy (`Planner::reset`), and the next step fetches all of them.
#[test]
fn blocks_refilled_from_host_ram_are_fetched_again() {
    let mut p = Planner::new(BS, DUMMY, 64);
    assert_eq!(fetched(one(&mut p, 1, 100, 160)), 10);
    p.release(&[1]);
    assert_eq!(fetched(one(&mut p, 1, 100, 161)), 0, "unseen by the plan");
    p.reset();
    p.check();
    assert_eq!(fetched(one(&mut p, 1, 100, 161)), 11);
}

#[test]
fn long_graphs_reserve_their_own_set_and_twin() {
    assert_eq!(graph_reserve(4, 0), 48 << 20);
    assert_eq!(graph_reserve(4, 1), 144 << 20);
    assert_eq!(graph_reserve(0, 1), 0);
    // W28: each mid long set adds its own set and twin.
    assert_eq!(graph_reserve(4, 2), 240 << 20);
}

#[test]
fn copy_graph_keys_collide_with_no_other_graph() {
    use crate::{LOCAL_COPY_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, spec_graph_key};
    let top_spec = spec_graph_key(MTP_SYNC_GRAPH_BASE, 255, 7, 8);
    assert!(top_spec < LOCAL_COPY_GRAPH_BASE as u64);
    // Another decode set may use a base below: the or-ed key still names one graph.
    for base in [0usize, 0x40000] {
        for bucket in [1, 2, 4, 8, 128] {
            let key = LOCAL_COPY_GRAPH_BASE | (base + bucket);
            assert_eq!(key - LOCAL_COPY_GRAPH_BASE, base + bucket);
            assert_eq!(key % 0x10000, bucket);
        }
    }
}

#[test]
fn default_buffer_holds_four_full_conversations() {
    // Compressed caches of the model: two at ratio 1, one at ratio 2 = 40 rows of 544 B per 16 tokens.
    let slot = shadow_slot_bytes(&[1, 1, 2], BS, onecat_plan::Dsv41KvFormat::INT8);
    assert_eq!(slot, 21_760);
    let cap = shadow_cap_blocks(super::localcopy_plan::LOCALCOPY_DEFAULT_MIB, slot);
    assert!(cap >= 4 * 1_024, "{cap}");
    assert!(
        FETCH_MIN_BLOCKS * slot > 131_584,
        "fetch must stay above the P2P ceilings"
    );
}

#[test]
fn first_step_fetches_the_prompt_then_nothing() {
    let mut p = Planner::new(BS, DUMMY, 100);
    // 100 prompt tokens: positions 0..=99 live in 7 blocks, the last one partly filled.
    assert_eq!(fetched(one(&mut p, 3, 40, 100)), 7);
    for pos in 101..200 {
        assert_eq!(fetched(one(&mut p, 3, 40, pos)), 0, "pos {pos}");
    }
    assert_eq!(p.track(3).unwrap().covered, 200);
}

#[test]
fn a_block_boundary_prompt_does_not_fetch_the_empty_new_block() {
    let mut p = Planner::new(BS, DUMMY, 100);
    assert_eq!(fetched(one(&mut p, 0, 8, 32)), 2);
    assert_eq!(p.track(0).unwrap().blocks, [8, 9, 10]);
}

#[test]
fn a_paused_request_keeps_its_copy() {
    let mut p = Planner::new(BS, DUMMY, 100);
    assert_eq!(fetched(one(&mut p, 0, 0, 160)), 10);
    // Another request decodes for a long time; there is room for both.
    for pos in 320..320 + 5 * EVICT_IDLE_STEPS as i32 {
        one(&mut p, 1, 500, pos);
    }
    assert_eq!(fetched(one(&mut p, 0, 0, 161)), 0);
}

#[test]
fn steps_without_the_copy_are_fetched_later_and_only_they() {
    let mut p = Planner::new(BS, DUMMY, 200);
    one(&mut p, 0, 0, 160);
    // 40 tokens go through the DCP path (positions 161..=200).
    let row = blocks(0, 200);
    for pos in 161..=200 {
        p.note_write(&row, pos, 1);
    }
    assert_eq!(p.track(0).unwrap().covered, 161);
    // Blocks 10, 11, 12 hold positions 161..=200.
    let Decision::Copy { fetch } = one(&mut p, 0, 0, 201) else {
        panic!("copy step expected");
    };
    let pool: Vec<i32> = fetch.iter().map(|f| f.0).collect();
    assert_eq!(pool, [10, 11, 12]);
}

#[test]
fn an_idle_copy_is_taken_and_the_returning_request_fetches_again() {
    let mut p = Planner::new(BS, DUMMY, 20);
    one(&mut p, 0, 0, 160); // 11 blocks
    // Not idle long enough: the newcomer runs on the DCP path, the first copy is untouched.
    let d = one(&mut p, 1, 100, 160);
    assert_eq!(
        d,
        Decision::Dcp {
            reason: "no-free-copy-space"
        }
    );
    assert_eq!(p.track(0).unwrap().covered, 161);
    assert!(p.track(1).is_none());
    for _ in 1..EVICT_IDLE_STEPS {
        assert!(matches!(one(&mut p, 1, 100, 160), Decision::Dcp { .. }));
    }
    assert_eq!(fetched(one(&mut p, 1, 100, 160)), 10);
    assert!(p.track(0).is_none(), "evicted");
    // The first one comes back: it waits its turn, then fetches everything.
    for _ in 0..EVICT_IDLE_STEPS {
        assert!(matches!(one(&mut p, 0, 0, 161), Decision::Dcp { .. }));
    }
    assert_eq!(fetched(one(&mut p, 0, 0, 161)), 11);
}

#[test]
fn a_released_copy_goes_at_once() {
    let mut p = Planner::new(BS, DUMMY, 20);
    one(&mut p, 0, 0, 160);
    p.release(&[7, 0]);
    assert_eq!(fetched(one(&mut p, 1, 100, 160)), 10);
}

#[test]
fn reset_frees_every_copy() {
    let mut p = Planner::new(BS, DUMMY, 20);
    one(&mut p, 0, 0, 160);
    p.reset();
    p.check();
    assert_eq!(fetched(one(&mut p, 0, 0, 160)), 10);
}

#[test]
fn too_many_active_requests_run_as_today_without_losing_copies() {
    let mut p = Planner::new(BS, DUMMY, 20);
    one(&mut p, 0, 0, 160);
    let (a, b) = (blocks(0, 161), blocks(100, 170));
    let rows = [(0, 161, &a), (1, 170, &b)].map(|(state_slot, pos, blocks)| Row {
        state_slot,
        pos,
        blocks,
    });
    assert_eq!(
        p.plan(&rows),
        Decision::Dcp {
            reason: "active-requests-larger-than-copy-space"
        }
    );
    p.check();
    // Position 161 went to the pool only, so the next copy step fetches its block.
    assert_eq!(fetched(one(&mut p, 0, 0, 162)), 1);
}

#[test]
fn a_new_conversation_on_the_same_state_slot_never_reads_the_old_copy() {
    let mut p = Planner::new(BS, DUMMY, 100);
    one(&mut p, 0, 0, 160);
    assert_eq!(fetched(one(&mut p, 0, 300, 160)), 10, "other blocks");
    // Same pool blocks again, new content: the prompt write clears the copy before decode.
    p.note_write(&blocks(300, 63), 0, 64);
    assert_eq!(p.track(0).unwrap().covered, 0);
    assert_eq!(fetched(one(&mut p, 0, 300, 64)), 4);
}

#[test]
fn a_shared_prefix_survives_but_reused_blocks_do_not() {
    let mut p = Planner::new(BS, DUMMY, 100);
    one(&mut p, 0, 0, 160);
    // Next turn of the same chat from its prefix snapshot (blocks 0..8 kept), 40 new tokens at 128.
    let mut row = blocks(0, 127);
    row.extend([700, 701, 702]);
    p.note_write(&row, 128, 40);
    assert_eq!(
        p.track(0).unwrap().covered,
        161,
        "other blocks were written"
    );
    let d = p.plan(&[Row {
        state_slot: 0,
        pos: 168,
        blocks: &row,
    }]);
    p.check();
    assert_eq!(fetched(d), 3, "only the new tail");
    // Block 5 now belongs to somebody else, at another place of their conversation.
    p.note_write(&[900, 5], 16, 16);
    assert_eq!(p.track(0).unwrap().covered, 5 * BS);
}

#[test]
fn odd_steps_fall_back() {
    let mut p = Planner::new(BS, DUMMY, 100);
    let b = blocks(0, 20);
    let row = |state_slot, pos, blocks| Row {
        state_slot,
        pos,
        blocks,
    };
    let reason = |d| match d {
        Decision::Dcp { reason } => reason,
        Decision::Copy { .. } => "copy",
    };
    assert_eq!(reason(p.plan(&[])), "no-rows");
    assert_eq!(reason(p.plan(&[row(0, 40, &b)])), "step-shape");
    assert_eq!(
        reason(p.plan(&[row(0, 20, &[0, DUMMY])])),
        "dummy-or-unset-block"
    );
    let twice = [row(0, 20, &b), row(0, 20, &b)];
    assert_eq!(reason(p.plan(&twice)), "state-slot-twice");
    p.check();
}

#[test]
fn fetch_rounds_split_by_owner_with_equal_slices() {
    // Unbalanced: owner 1 has most blocks.
    let mut pairs: Vec<(i32, i32)> = (0..300).map(|i| (i * 4 + 1, i)).collect();
    pairs.push((8, 1_000));
    pairs.push((3, 1_001));
    let r = fetch_rounds(&pairs, 4);
    assert_eq!(r.len(), 2);
    assert_eq!(r[0].slice_blocks, FETCH_MAX_BLOCKS);
    assert_eq!(r[0].per_rank[0], [(2, 1_000)]);
    assert_eq!(r[0].per_rank[3], [(0, 1_001)]);
    assert!(r[0].per_rank[2].is_empty());
    assert_eq!(r[1].per_rank[1].len(), 300 - FETCH_MAX_BLOCKS);
    assert_eq!(r[1].per_rank[1][0], (256, 256));
    assert_eq!(fetch_rounds(&[(5, 0)], 4)[0].slice_blocks, FETCH_MIN_BLOCKS);
    assert!(fetch_rounds(&[], 4).is_empty());
}

#[test]
fn table_uploads_only_what_changed() {
    let mut t = CopyTable::new(2, 8, DUMMY);
    assert_eq!(t.set_row(1, &[5, 6]), Some(8..10));
    assert_eq!(t.set_row(1, &[5, 6]), None);
    assert_eq!(t.set_row(1, &[5, 6, 7]), Some(10..11));
    assert_eq!(
        t.set_row(1, &[9]),
        Some(8..11),
        "stale entries become the dummy"
    );
    assert_eq!(t.h[8..12], [9, DUMMY, DUMMY, DUMMY]);
    assert_eq!(t.set_row(1, &[]), Some(8..9));
    assert!(t.h.iter().all(|&v| v == DUMMY));
}

/// Random traffic against a model of the pool: every value a copy step reads must be the pool's value.
#[test]
fn random_traffic_never_reads_a_stale_copy() {
    const POOL: usize = 96;
    const SLOTS: usize = 4;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let mut p = Planner::new(BS, DUMMY, 40);
    let mut pool: HashMap<(i32, i32), u64> = HashMap::new(); // (block, offset) -> value
    let mut copy: HashMap<(i32, i32), u64> = HashMap::new();
    let mut free: Vec<i32> = (0..POOL as i32).collect();
    let mut seqs: Vec<Option<(Vec<i32>, i32)>> = vec![None; SLOTS]; // blocks, length
    let (mut stamp, mut copies, mut dcps, mut fetches) = (0u64, 0u32, 0u32, 0u32);
    for _ in 0..20_000 {
        let s = rnd(SLOTS);
        match rnd(20) {
            0 => {
                // The conversation ends; its blocks return to the pool in any order.
                if let Some((b, _)) = seqs[s].take() {
                    for x in b {
                        free.insert(rnd(free.len() + 1), x);
                    }
                    if rnd(2) == 0 {
                        p.release(&[s as i32]);
                    }
                }
            }
            1 | 2 => {
                // A prompt chunk (new conversation or new turn), written to the pool only.
                let n = 1 + rnd(60) as i32;
                let (b, len) = seqs[s].get_or_insert_with(|| (Vec::new(), 0));
                let want = ((*len + n) as usize).div_ceil(BS as usize);
                if want - b.len() > free.len() {
                    continue;
                }
                while b.len() < want {
                    b.push(free.pop().unwrap());
                }
                for q in *len..*len + n {
                    stamp += 1;
                    pool.insert((b[(q / BS) as usize], q % BS), stamp);
                }
                p.note_write(b, *len, n);
                *len += n;
            }
            _ => {
                // A decode step of a random subset.
                let mask = 1 + rnd((1 << SLOTS) - 1);
                let mut step: Vec<(i32, i32, Vec<i32>)> = Vec::new();
                for (i, q) in seqs.iter_mut().enumerate() {
                    let Some((b, len)) = q.as_mut().filter(|_| mask >> i & 1 == 1) else {
                        continue;
                    };
                    if *len == 0 || (*len % BS == 0 && free.is_empty()) {
                        continue;
                    }
                    if *len % BS == 0 {
                        b.push(free.pop().unwrap());
                    }
                    step.push((i as i32, *len, b.clone()));
                    *len += 1;
                }
                if step.is_empty() {
                    continue;
                }
                let rows: Vec<Row<'_>> = step
                    .iter()
                    .map(|(state_slot, pos, blocks)| Row {
                        state_slot: *state_slot,
                        pos: *pos,
                        blocks,
                    })
                    .collect();
                let d = p.plan(&rows);
                p.check();
                if let Decision::Copy { fetch } = &d {
                    copies += 1;
                    fetches += u32::from(!fetch.is_empty());
                    for &(vb, cb) in fetch {
                        for o in 0..BS {
                            let v = pool.get(&(vb, o)).copied().unwrap_or(0);
                            copy.insert((cb, o), v);
                        }
                    }
                } else {
                    dcps += 1;
                }
                for r in &rows {
                    stamp += 1;
                    let at = |v: &[i32], q: i32| (v[(q / BS) as usize], q % BS);
                    pool.insert(at(r.blocks, r.pos), stamp);
                    if matches!(d, Decision::Copy { .. }) {
                        let t = p.track(r.state_slot).unwrap();
                        copy.insert(at(&t.copy, r.pos), stamp);
                        for q in 0..=r.pos {
                            let (want, got) =
                                (pool.get(&at(r.blocks, q)), copy.get(&at(&t.copy, q)));
                            assert_eq!(got, want, "slot {} position {q}", r.state_slot);
                        }
                    }
                }
            }
        }
    }
    assert!(
        copies > 1_000 && dcps > 100 && fetches > 100,
        "{copies} {dcps} {fetches}"
    );
}
