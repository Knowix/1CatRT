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

/// One turn of a chat: `tokens` (the earlier turns' tokens are its prefix) are read, cached and released.
fn turn(pool: &mut PagedKvPool, id: u64, tokens: &[i32]) {
    pool.register_sequence(id, tokens, true).unwrap();
    let have = pool.seq_len(id);
    pool.append_slots(id, tokens.len() - have).unwrap();
    pool.commit_prefix_blocks(id, tokens);
    pool.free_sequence(id);
}

/// Every cached block id holds the KV of its hash: `content[id]` is the hash last written to `id`, and a move
/// copies it (what the ranks do with the moves list).
fn content_follows_radix(pool: &PagedKvPool, content: &HashMap<i32, u64>) {
    for n in pool.radix.nodes.iter().flatten() {
        for (k, b) in n.keys.iter().zip(&n.blocks) {
            assert_eq!(
                content.get(b),
                Some(k),
                "block {b} does not hold its history"
            );
        }
    }
}

fn write_content(pool: &PagedKvPool, content: &mut HashMap<i32, u64>) {
    for n in pool.radix.nodes.iter().flatten() {
        for (k, b) in n.keys.iter().zip(&n.blocks) {
            content.entry(*b).or_insert(*k);
        }
    }
}

fn apply_moves(moves: &[(i32, i32)], content: &mut HashMap<i32, u64>) {
    for &(src, dst) in moves {
        let v = content.remove(&src).expect("a move reads history");
        content.insert(dst, v);
    }
}

#[test]
fn young_cached_lent_blocks_are_moved_down_not_evicted() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(16, BS, true);
    pool.loan_enable(6).unwrap();
    pool.loan_reclaim().unwrap();
    pool.loan_note_time(t0, keep);
    // One chat of 13 blocks: ids 0..10 then the lent ids 10..13.
    let chat: Vec<i32> = (0..13 * BS as i32).collect();
    turn(&mut pool, 1, &chat);
    let mut content = HashMap::new();
    write_content(&pool, &mut content);
    assert_eq!(pool.loan_tail_usage(), (0, 3));
    // Young: 3 moves need 3 free low ids, none free.
    let now = t0 + Duration::from_secs(1);
    pool.loan_note_time(now, keep);
    let c = pool.loan_lend_check(now, keep, 0).unwrap();
    assert_eq!((c.tail_young, c.free_low, c.old_low), (3, 0, 0));
    assert!(!c.ok());
    assert_eq!(
        pool.loan_lend_moving(now, keep, 0).unwrap(),
        None,
        "no room: nothing changes"
    );
    assert_eq!(pool.radix_cached_blocks(), 13);
    // A short chat ends and frees low ids: now there is room for the moves.
    let mut small = PagedKvPool::new(16, BS, true);
    small.loan_enable(6).unwrap();
    small.loan_reclaim().unwrap();
    small.loan_note_time(t0, keep);
    let chat2: Vec<i32> = (0..8 * BS as i32).collect();
    small
        .register_sequence(9, &(5000..5000 + 4 * BS as i32).collect::<Vec<_>>(), false)
        .unwrap();
    small.append_slots(9, 4 * BS).unwrap();
    turn(&mut small, 1, &chat2);
    small.free_sequence(9);
    let mut content = HashMap::new();
    write_content(&small, &mut content);
    assert_eq!(
        small.loan_tail_usage(),
        (0, 2),
        "ids 4..10 low, 10..12 lent"
    );
    let c = small.loan_lend_check(now, keep, 2).unwrap();
    assert_eq!((c.tail_young, c.free_low), (2, 4));
    assert!(c.ok());
    let moves = small
        .loan_lend_moving(now, keep, 2)
        .unwrap()
        .expect("lend-back with moves");
    assert_eq!(moves.len(), 2);
    assert!(moves.iter().all(|&(s, d)| s >= 10 && d < 10));
    assert_eq!(small.loan_state(), Some(PoolLoanState::Drafter));
    assert_eq!(small.radix_cached_blocks(), 8, "nothing evicted");
    apply_moves(&moves, &mut content);
    content_follows_radix(&small, &content);
    // The next turn finds its whole history, on low ids only.
    let next: Vec<i32> = (0..9 * BS as i32).collect();
    let m = small.register_sequence(2, &next, true).unwrap();
    assert_eq!(m.cached_blocks, 8);
    assert!(small.block_table(2).unwrap().iter().all(|&b| b < 10));
    lent_ids_untouched(&small);
    counts_consistent(&small);
    small.radix.assert_invariants();
}

/// CP-73 F-i: twelve turns of one chat are twelve nodes of one chain; once the chat is old every node counts,
/// not only the last.
#[test]
fn a_multi_turn_chain_counts_whole_once_old() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(200, BS, true);
    pool.loan_enable(50).unwrap();
    pool.loan_note_time(t0, keep);
    let mut tokens = Vec::new();
    for t in 0..12u64 {
        tokens.extend((0..10 * BS as i32).map(|i| i + 1000 * t as i32));
        turn(&mut pool, 1 + t, &tokens);
        // A restore point at the end of each turn (as W28's #70 or a sub-agent fork makes): the turn's node gets
        // a child, so the next turn starts a node of its own.
        let mut fork = tokens.clone();
        fork.extend((0..BS as i32).map(|i| -1 - i - 100 * t as i32));
        turn(&mut pool, 100 + t, &fork);
    }
    pool.loan_note_time(t0 + Duration::from_secs(1), keep);
    assert_eq!(pool.radix_cached_blocks(), 132);
    assert!(
        pool.radix_node_count() >= 23,
        "a chain of 12 turns with forks: {}",
        pool.radix_node_count()
    );
    let young = t0 + Duration::from_secs(30);
    pool.loan_note_time(young, keep);
    assert_eq!(pool.loan_old_history(young, keep), (0, 0));
    let late = t0 + Duration::from_secs(100);
    pool.loan_note_time(late, keep);
    assert_eq!(
        pool.loan_old_history(late, keep),
        (132, 0),
        "the whole chain"
    );
    assert_eq!(
        pool.loan_old_history(late, None),
        (0, 0),
        "keep:inf: nothing is old"
    );
    // A chat that comes back pins its path: the later turns below the pin stay countable, the path does not.
    pool.register_sequence(99, &tokens[..5 * 10 * BS], true)
        .unwrap();
    let (low, _) = pool.loan_old_history(late, keep);
    assert_eq!(
        low,
        pool.radix_evictable_blocks(),
        "exactly the unpinned old blocks"
    );
    assert!(low < 132 - 40, "the pinned path is not counted: {low}");
    pool.free_sequence(99);
    pool.loan_note_time(late + Duration::from_secs(1), keep);
    let later = late + Duration::from_secs(100);
    pool.loan_note_time(later, keep);
    assert_eq!(pool.loan_old_history(later, keep), (132, 0));
    assert_eq!(pool.loan_evict_old(later, keep, usize::MAX), 132);
    counts_consistent(&pool);
    pool.radix.assert_invariants();
}

/// CP-73 F-b: no history is evicted for a lend-back that cannot happen; old history goes only as far as the
/// moves need room, young history never.
#[test]
fn lend_back_evicts_old_history_only_for_room() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(24, BS, true);
    pool.loan_enable(8).unwrap();
    pool.loan_reclaim().unwrap();
    pool.loan_note_time(t0, keep);
    // Old chat A: 10 low blocks. Then (later) young chat B: 6 low + 4 lent... ids 0..16 low, 16..24 lent.
    let a: Vec<i32> = (0..10 * BS as i32).collect();
    turn(&mut pool, 1, &a);
    pool.loan_note_time(t0 + Duration::from_secs(1), keep);
    let t1 = t0 + Duration::from_secs(120);
    pool.loan_note_time(t1, keep);
    let b: Vec<i32> = (10_000..10_000 + 10 * BS as i32).collect();
    turn(&mut pool, 2, &b);
    assert_eq!(pool.loan_tail_usage(), (0, 4));
    let mut content = HashMap::new();
    write_content(&pool, &mut content);
    let now = t1 + Duration::from_secs(1);
    pool.loan_note_time(now, keep);
    let c = pool.loan_lend_check(now, keep, 3).unwrap();
    assert_eq!((c.tail_young, c.free_low, c.old_low), (4, 0, 10));
    // `want` too large: refused, A stays cached.
    assert_eq!(pool.loan_lend_moving(now, keep, 7).unwrap(), None);
    assert_eq!(
        pool.radix_cached_blocks(),
        20,
        "F-b: nothing evicted for a lend-back that does not come"
    );
    // Room for 4 moves + 3: the newest 7 blocks of old A go, B is moved whole.
    let moves = pool.loan_lend_moving(now, keep, 3).unwrap().unwrap();
    assert_eq!(moves.len(), 4);
    assert_eq!(
        pool.radix_cached_blocks(),
        13,
        "7 of old A evicted (4 moves + 3 to spare), young B kept"
    );
    apply_moves(&moves, &mut content);
    content_follows_radix(&pool, &content);
    let mut b2 = b.clone();
    b2.extend(1..=3);
    let m = pool.register_sequence(3, &b2, true).unwrap();
    assert_eq!(m.cached_blocks, 10, "B's next turn re-reads nothing");
    pool.free_sequence(3);
    lent_ids_untouched(&pool);
    counts_consistent(&pool);
    pool.radix.assert_invariants();
}

#[test]
fn a_running_chat_on_lent_ids_blocks_the_lend_back() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(16, BS, true);
    pool.loan_enable(6).unwrap();
    pool.loan_reclaim().unwrap();
    pool.loan_note_time(t0, keep);
    pool.register_sequence(1, &(0..12 * BS as i32).collect::<Vec<_>>(), true)
        .unwrap();
    pool.append_slots(1, 12 * BS).unwrap();
    let c = pool.loan_lend_check(t0, keep, 0).unwrap();
    assert_eq!(c.tail_used, 2);
    assert!(!c.ok());
    assert_eq!(pool.loan_lend_moving(t0, keep, 0).unwrap(), None);
    pool.free_sequence(1);
    assert!(
        pool.loan_lend_moving(t0, keep, 0)
            .unwrap()
            .unwrap()
            .is_empty(),
        "uncached: nothing to move"
    );
    counts_consistent(&pool);
}

/// Young orphan leaves sort before old live ones in the pool's eviction order; old eviction skips them.
#[test]
fn old_eviction_skips_young_orphans() {
    let t0 = Instant::now();
    let keep = Some(Duration::from_secs(60));
    let mut pool = PagedKvPool::new(32, BS, true);
    pool.enable_state_unit_eviction();
    pool.loan_enable(8).unwrap();
    pool.loan_note_time(t0, keep);
    let a: Vec<i32> = (0..4 * BS as i32).collect();
    turn(&mut pool, 1, &a);
    let h = pool.compute_block_hashes(&a);
    assert!(
        pool.attach_state_anchor(*h.last().unwrap()),
        "A is a live leaf"
    );
    pool.loan_note_time(t0 + Duration::from_secs(1), keep);
    let t1 = t0 + Duration::from_secs(120);
    pool.loan_note_time(t1, keep);
    let b: Vec<i32> = (5000..5000 + 4 * BS as i32).collect();
    turn(&mut pool, 2, &b); // young orphan: first in the eviction order
    let now = t1 + Duration::from_secs(1);
    pool.loan_note_time(now, keep);
    assert_eq!(pool.loan_old_history(now, keep), (4, 0));
    assert_eq!(pool.loan_evict_old(now, keep, usize::MAX), 4);
    assert_eq!(pool.radix_cached_blocks(), 4, "the young orphan stays");
    assert_eq!(pool.match_prompt_prefix_blocks(&a), 0);
    counts_consistent(&pool);
    pool.radix.assert_invariants();
}

/// CP-73 F-a: the loan is refused with the host tier (host cache or chat parking) on.
#[test]
fn loan_refused_with_the_host_tier() {
    let mut pool = PagedKvPool::new(16, BS, true);
    pool.enable_hicache(1 << 20, 1024);
    assert!(pool.has_hicache());
    let e = pool.loan_enable(4).unwrap_err().to_string();
    assert!(e.contains("host cache"), "{e}");
    assert_eq!(pool.loan_state(), None);
}

/// CP-73 F-g: the shard allocator stops evicting once a free lent id can serve it.
#[test]
fn shard_allocation_takes_a_freed_lent_id_without_more_eviction() {
    let mut pool = PagedKvPool::new(8, BS, true);
    pool.loan_enable(4).unwrap();
    pool.loan_reclaim().unwrap();
    let a: Vec<i32> = (0..8 * BS as i32).collect();
    turn(&mut pool, 1, &a);
    assert_eq!(pool.radix_cached_blocks(), 8);
    assert!(pool.alloc_block_for_dcp_shard(0).is_some());
    assert_eq!(
        pool.radix_cached_blocks(),
        7,
        "one block evicted, one handed out"
    );
    counts_consistent(&pool);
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
    let mut moved = 0usize;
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
        let mut content: HashMap<i32, u64> = HashMap::new();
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
                        let want = next(4) as usize;
                        let check = pool.loan_lend_check(now, keep, want).unwrap();
                        let cached = pool.radix_cached_blocks();
                        match pool.loan_lend_moving(now, keep, want).unwrap() {
                            Some(moves) => {
                                assert!(check.ok());
                                apply_moves(&moves, &mut content);
                                moved += moves.len();
                                switches += 1;
                            }
                            None => {
                                assert!(!check.ok());
                                assert_eq!(
                                    pool.radix_cached_blocks(),
                                    cached,
                                    "refused: nothing evicted"
                                );
                            }
                        }
                    }
                },
            }
            if pool.loan_state() == Some(PoolLoanState::Pool) {
                tail_hand_outs += pool.loan_tail_usage().0;
            }
            // Newly cached blocks hold their own history; evicted ones are forgotten.
            content.retain(|b, _| pool.blocks[*b as usize].in_radix);
            write_content(&pool, &mut content);
            content_follows_radix(&pool, &content);
            lent_ids_untouched(&pool);
            counts_consistent(&pool);
            pool.radix.assert_invariants();
        }
    }
    assert!(switches > cases as usize, "{switches} switches");
    assert!(tail_hand_outs > 0, "the tail was never used in Pool");
    assert!(moved > 0, "no lend-back ever moved history");
}
