// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — tests of the drafter loan in `PagedKvPool` (block_pool_loan.rs).

use std::collections::{BTreeSet, HashMap};
use std::time::{Duration, Instant};

use super::*;

const BS: usize = 4;

fn lent_ids_untouched(pool: &PagedKvPool) {
    let lo = pool.loan_first_block();
    if pool.loan_state() != Some(PoolLoanState::Drafter) {
        return;
    }
    for (sid, s) in &pool.seqs {
        for &b in &s.block_table {
            assert!((b as usize) < lo, "seq {sid} holds lent block {b}");
        }
    }
    for b in &pool.blocks[lo..] {
        assert!(
            b.ref_count == 0 && !b.in_radix,
            "lent block in use or cached"
        );
    }
    assert!(
        pool.free_unhashed_shards[0]
            .iter()
            .all(|&b| (b as usize) < lo)
    );
}

fn counts_consistent(pool: &PagedKvPool) {
    let tail = pool.loan.as_ref().map_or(0, |l| l.tail_free.len());
    let shard: usize = pool.free_unhashed_shards.iter().map(|q| q.len()).sum();
    assert_eq!(pool.free_unhashed_count, shard + tail);
    // Every free (ref 0, uncached) block is in exactly one list, except withheld lent ids.
    let mut listed: BTreeSet<i32> = pool.free_unhashed_shards[0].iter().copied().collect();
    if let Some(l) = pool.loan.as_ref() {
        listed.extend(l.tail_free.iter().copied());
    }
    assert_eq!(listed.len(), shard + tail, "an id is listed twice");
    let lo = pool.loan_first_block();
    let withheld = pool.loan_state() == Some(PoolLoanState::Drafter);
    for (id, b) in pool.blocks.iter().enumerate() {
        let free = b.ref_count == 0 && !b.in_radix;
        let expect = free && !(withheld && id >= lo);
        assert_eq!(listed.contains(&(id as i32)), expect, "block {id}");
    }
}

#[test]
fn off_pool_has_no_loan_and_old_lists() {
    let mut pool = PagedKvPool::new(8, BS, true);
    assert_eq!(pool.loan_state(), None);
    assert_eq!(pool.loan_blocks(), 0);
    assert_eq!(pool.loan_first_block(), 8);
    pool.register_sequence(1, &[1, 2, 3, 4, 5], true).unwrap();
    assert_eq!(pool.append_slots(1, 5).unwrap(), vec![0, 1, 2, 3, 4]);
    pool.free_sequence(1);
    assert!(pool.loan_reclaim().is_err() && pool.loan_lend().is_err());
    counts_consistent(&pool);
}

#[test]
fn enable_withholds_the_top_ids_and_refuses_misuse() {
    let mut pool = PagedKvPool::new(10, BS, true);
    pool.loan_enable(4).unwrap();
    assert_eq!(pool.loan_state(), Some(PoolLoanState::Drafter));
    assert_eq!((pool.loan_blocks(), pool.loan_first_block()), (4, 6));
    assert_eq!(pool.free_blocks(), 6);
    assert_eq!(pool.total_blocks(), 10);
    assert!(pool.loan_enable(2).is_err(), "twice");
    assert!(pool.loan_lend().is_err(), "lend while lent");
    let mut dcp = PagedKvPool::new(10, BS, true).with_dcp_size(2);
    assert!(dcp.loan_enable(2).is_err(), "DCP");
    let mut busy = PagedKvPool::new(10, BS, true);
    busy.register_sequence(1, &[1, 2], true).unwrap();
    assert!(busy.loan_enable(2).is_err(), "not fresh");
    assert!(PagedKvPool::new(10, BS, true).loan_enable(10).is_err());
    assert!(PagedKvPool::new(10, BS, true).loan_enable(0).is_err());
    counts_consistent(&pool);
}

#[test]
fn lent_ids_are_never_handed_out_and_exhaustion_is_clean() {
    let mut pool = PagedKvPool::new(10, BS, true);
    pool.loan_enable(4).unwrap();
    let prompt: Vec<i32> = (0..24).collect();
    pool.register_sequence(1, &prompt, false).unwrap();
    let slots = pool.append_slots(1, 24).unwrap();
    assert!(slots.iter().all(|&s| (s as usize) < 6 * BS));
    assert_eq!(pool.free_blocks(), 0);
    assert!(!pool.can_append(1, 1));
    assert!(pool.append_slots(1, 1).is_err(), "no lent id as a fallback");
    lent_ids_untouched(&pool);
    counts_consistent(&pool);
}

#[test]
fn reclaimed_tail_is_used_last_and_lend_needs_it_clear() {
    let mut pool = PagedKvPool::new(10, BS, true);
    pool.loan_enable(4).unwrap();
    pool.loan_reclaim().unwrap();
    assert_eq!(pool.free_blocks(), 10);
    assert!(pool.loan_reclaim().is_err(), "twice");
    pool.register_sequence(1, &(0..8).collect::<Vec<_>>(), false)
        .unwrap();
    let low = pool.append_slots(1, 8).unwrap();
    assert!(low.iter().all(|&s| (s as usize) < 6 * BS), "low ids first");
    pool.register_sequence(2, &(100..120).collect::<Vec<_>>(), false)
        .unwrap();
    pool.append_slots(2, 20).unwrap();
    let t2 = pool.block_table(2).unwrap().to_vec();
    assert_eq!(&t2[..4], &[2, 3, 4, 5]);
    assert_eq!(t2[4], 6, "then the tail, in order");
    assert_eq!(pool.loan_tail_usage(), (1, 0));
    assert!(!pool.loan_tail_clear() && pool.loan_lend().is_err());
    pool.free_sequence(2);
    assert!(pool.loan_tail_clear());
    pool.loan_lend().unwrap();
    assert_eq!(pool.free_blocks(), 6 - 2);
    lent_ids_untouched(&pool);
    counts_consistent(&pool);
}

#[test]
fn cached_tail_blocks_block_the_lend_until_old_and_evicted() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(8, BS, true);
    pool.loan_enable(4).unwrap();
    pool.loan_reclaim().unwrap();
    pool.loan_note_time(t0, keep);
    let prompt: Vec<i32> = (0..32).collect();
    pool.register_sequence(1, &prompt, true).unwrap();
    pool.append_slots(1, 32).unwrap();
    pool.commit_prefix_blocks(1, &prompt);
    pool.free_sequence(1);
    let (used, cached) = pool.loan_tail_usage();
    assert_eq!((used, cached), (0, 4));
    assert!(!pool.loan_tail_clear());
    // Young history wins: nothing evicted.
    pool.loan_note_time(t0 + Duration::from_secs(2), keep);
    assert_eq!(
        pool.loan_evict_old_for_tail(t0 + Duration::from_secs(30), keep),
        0
    );
    assert_eq!(pool.loan_tail_usage(), (0, 4));
    // Old: evicted leaf-first (the newest end of the chat = the tail ids) until the tail is clear.
    let late = t0 + Duration::from_secs(120);
    pool.loan_note_time(late, keep);
    let n = pool.loan_evict_old_for_tail(late, keep);
    assert_eq!(n, 4, "only the tail's blocks go: they are the leaf end");
    assert!(pool.loan_tail_clear());
    assert_eq!(pool.radix_cached_blocks(), 4, "the low half stays cached");
    pool.loan_lend().unwrap();
    counts_consistent(&pool);
    // `None`: history always wins.
    let mut keep_all = PagedKvPool::new(8, BS, true);
    keep_all.loan_enable(4).unwrap();
    keep_all.loan_reclaim().unwrap();
    keep_all.register_sequence(1, &prompt, true).unwrap();
    keep_all.append_slots(1, 32).unwrap();
    keep_all.commit_prefix_blocks(1, &prompt);
    keep_all.free_sequence(1);
    keep_all.loan_note_time(t0, None);
    assert_eq!(
        keep_all.loan_evict_old_for_tail(late + Duration::from_secs(1 << 20), None),
        0
    );
}

#[test]
fn age_clock_is_conservative() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(10));
    let mut c = LoanAgeClock::default();
    c.note(5, t0, keep);
    c.note(9, t0 + Duration::from_millis(500), keep); // inside one clock step: not sampled
    assert_eq!(c.len(), 1);
    c.note(9, t0 + Duration::from_secs(3), keep);
    assert!(c.older_than(5, t0 + Duration::from_secs(10), keep));
    assert!(!c.older_than(5, t0 + Duration::from_secs(9), keep));
    assert!(
        !c.older_than(7, t0 + Duration::from_secs(12), keep),
        "ticks 6..9 count from 3 s"
    );
    assert!(c.older_than(7, t0 + Duration::from_secs(13), keep));
    assert!(
        !c.older_than(10, t0 + Duration::from_secs(1000), keep),
        "newer than every sample"
    );
    assert!(!c.older_than(1, t0 + Duration::from_secs(1000), None));
    for s in 0..100u64 {
        c.note(10 + s, t0 + Duration::from_secs(4 + s), keep);
    }
    assert!(c.len() <= 12, "pruned to keep + 2: {}", c.len());
    // Pruned at 103 s: tick 50 now counts from the oldest kept sample (93 s).
    assert!(c.older_than(50, t0 + Duration::from_secs(103), keep));
    assert!(!c.older_than(50, t0 + Duration::from_secs(102), keep));
    c.note(200, t0 + Duration::from_secs(500), None);
    assert_eq!(c.len(), 1);
}

/// Random sequences, prefix caching, frees, rollbacks and loan switches: lent ids never reach a sequence or
/// the radix while lent, every free id is listed once, and a reclaim/lend never loses or duplicates a block.
#[test]
fn randomised_allocator_and_lending() {
    let cases: u64 = std::env::var("ONECAT_W29_LOAN_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let mut switches = 0usize;
    let mut tail_hand_outs = 0usize;
    for case in 0..cases {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ case.wrapping_mul(0x2545_f491_4f6c_dd1d);
        let mut next = move |m: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % m.max(1)
        };
        let n = 12 + next(40) as usize;
        let lent = 1 + next(n as u64 - 2) as usize;
        let mut pool = PagedKvPool::new(n, BS, true);
        pool.loan_enable(lent).unwrap();
        let t0 = Instant::now();
        let keep = match next(3) {
            0 => None,
            1 => Some(Duration::ZERO),
            _ => Some(Duration::from_secs(5)),
        };
        let mut live: HashMap<u64, Vec<i32>> = HashMap::new();
        let mut next_id = 1u64;
        for step in 0..300u64 {
            let now = t0 + Duration::from_secs(step);
            pool.loan_note_time(now, keep);
            match next(10) {
                0..=2 => {
                    // New sequence: a shared or own prompt.
                    let base = if next(2) == 0 {
                        0
                    } else {
                        1000 * next_id as i32
                    };
                    let len = 1 + next(6 * BS as u64) as usize;
                    let prompt: Vec<i32> = (base..base + len as i32).collect();
                    let id = next_id;
                    next_id += 1;
                    if pool.register_sequence(id, &prompt, true).is_ok() {
                        let have = pool.seq_len(id);
                        if pool.append_slots(id, len - have).is_ok() {
                            live.insert(id, prompt);
                        } else {
                            pool.free_sequence(id);
                        }
                    }
                }
                3..=4 => {
                    // Grow a sequence.
                    if let Some(&id) = live.keys().nth(next(live.len() as u64 + 1) as usize) {
                        let add = 1 + next(2 * BS as u64) as usize;
                        if pool.can_append(id, add) {
                            pool.append_slots(id, add).unwrap();
                            let p = live.get_mut(&id).unwrap();
                            let l = p.len() as i32;
                            p.extend(l..l + add as i32);
                        }
                    }
                }
                5 => {
                    if let Some(&id) = live.keys().next() {
                        let len = pool.seq_len(id);
                        pool.rollback_seq_len(id, len.saturating_sub(next(BS as u64 + 2) as usize));
                    }
                }
                6..=7 => {
                    // Finish a sequence; cache its prompt.
                    if let Some(&id) = live.keys().nth(next(live.len() as u64 + 1) as usize) {
                        let p = live.remove(&id).unwrap();
                        let len = pool.seq_len(id).min(p.len());
                        pool.commit_prefix_blocks(id, &p[..len]);
                        pool.free_sequence(id);
                    }
                }
                _ => match pool.loan_state() {
                    Some(PoolLoanState::Drafter) => {
                        pool.loan_reclaim().unwrap();
                        switches += 1;
                    }
                    _ => {
                        pool.loan_evict_old_for_tail(now, keep);
                        if pool.loan_tail_clear() {
                            pool.loan_lend().unwrap();
                            switches += 1;
                        } else {
                            assert!(pool.loan_lend().is_err());
                        }
                    }
                },
            }
            if pool.loan_state() == Some(PoolLoanState::Pool) {
                tail_hand_outs += pool.loan_tail_usage().0;
            }
            lent_ids_untouched(&pool);
            counts_consistent(&pool);
            pool.radix.assert_invariants();
        }
    }
    assert!(switches > cases as usize, "{switches} switches");
    assert!(tail_hand_outs > 0, "the tail was never used in Pool");
}
