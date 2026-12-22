// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — tests of the `auto` loan age (loan_age.rs) and its use by the pool.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use super::*;
use crate::PagedKvPool;

const BS: usize = 4;

fn auto(benefit_s: f64, returned: &HashSet<u64>) -> LoanAge<'_> {
    LoanAge::Auto(AutoAge {
        benefit_s,
        reread_s_per_block: 1.0,
        one_shot_weight: 0.5,
        returned,
        fallback: Duration::from_secs(300),
    })
}

fn turn(pool: &mut PagedKvPool, id: u64, tokens: &[i32]) {
    pool.register_sequence(id, tokens, true).unwrap();
    let have = pool.seq_len(id);
    pool.append_slots(id, tokens.len() - have).unwrap();
    pool.commit_prefix_blocks(id, tokens);
    pool.free_sequence(id);
}

#[test]
fn benefit_not_wall_time_makes_history_old() {
    let none = HashSet::new();
    let t0 = Instant::now();
    let mut c = LoanAgeClock::default();
    c.note(1, t0, auto(0.0, &none));
    c.note(5, t0 + Duration::from_secs(2), auto(2.0, &none));
    let late = t0 + Duration::from_secs(100_000);
    // Tick 3 counts from the sample at benefit 2.0: 10 blocks need 10 s (came back) or 5 s (one-shot).
    assert!(
        !c.is_old(3, late, &auto(6.9, &none), 10, false),
        "no wall-clock age"
    );
    assert!(c.is_old(3, late, &auto(7.0, &none), 10, false));
    assert!(!c.is_old(3, late, &auto(11.9, &none), 10, true));
    assert!(c.is_old(3, late, &auto(12.0, &none), 10, true));
    assert!(
        !c.is_old(6, late, &auto(1e9, &none), 1, false),
        "newer than every sample"
    );
    // A small benefit step samples even inside one wall second; a step without a new tick does not.
    c.note(5, t0 + Duration::from_secs(3), auto(9.0, &none));
    assert_eq!(c.len(), 2);
    c.note(8, t0 + Duration::from_millis(3_100), auto(9.25, &none));
    assert_eq!(c.len(), 3);
}

#[test]
fn history_past_the_clock_cap_falls_back_to_the_keep() {
    let none = HashSet::new();
    let t0 = Instant::now();
    let mut c = LoanAgeClock::default();
    let n = super::AUTO_SAMPLES as u64 + 10;
    for i in 0..n {
        c.note(i + 1, t0 + Duration::from_secs(i), auto(0.0, &none));
    }
    assert_eq!(c.len(), super::AUTO_SAMPLES);
    let first = t0 + Duration::from_secs(10);
    // Tick 2 predates the first kept sample: only the fallback keep (from that sample) can age it.
    assert!(!c.is_old(
        2,
        first + Duration::from_secs(299),
        &auto(1e9, &none),
        1,
        false
    ));
    assert!(c.is_old(
        2,
        first + Duration::from_secs(300),
        &auto(0.0, &none),
        1,
        false
    ));
    // A kept tick is still judged by the benefit.
    assert!(!c.is_old(
        n - 5,
        t0 + Duration::from_secs(1_000_000),
        &auto(0.0, &none),
        1,
        false
    ));
}

#[test]
fn one_shot_history_goes_before_a_chat_that_came_back() {
    let t0 = Instant::now();
    let mut pool = PagedKvPool::new(64, BS, true);
    pool.loan_enable(16).unwrap();
    let a: Vec<i32> = (0..8 * BS as i32).collect();
    let b: Vec<i32> = (5_000..5_000 + 8 * BS as i32).collect();
    let mut back = HashSet::new();
    pool.loan_note_time(t0, auto(0.0, &back));
    turn(&mut pool, 1, &a); // A first: the least recently used
    turn(&mut pool, 2, &b);
    back.insert(*pool.compute_block_hashes(&a).last().unwrap());
    let now = t0 + Duration::from_secs(1);
    pool.loan_note_time(now, auto(0.0, &back));
    assert_eq!(pool.loan_old_history(now, auto(3.9, &back)), (0, 0));
    assert_eq!(
        pool.loan_old_history(now, auto(4.0, &back)),
        (8, 0),
        "one-shot B at half its re-read time"
    );
    assert_eq!(pool.loan_old_history(now, auto(8.0, &back)), (16, 0));
    assert_eq!(pool.loan_evict_old(now, auto(8.0, &back), 8), 8);
    assert_eq!(pool.match_prompt_prefix_blocks(&b), 0, "B went first");
    assert_eq!(
        pool.match_prompt_prefix_blocks(&a),
        7,
        "A (came back) stays"
    );
    // `Keep` gives up the least recently used first.
    let mut keep = PagedKvPool::new(64, BS, true);
    keep.loan_enable(16).unwrap();
    let k = Some(Duration::from_secs(10));
    keep.loan_note_time(t0, k);
    turn(&mut keep, 1, &a);
    turn(&mut keep, 2, &b);
    keep.loan_note_time(now, k);
    let late = t0 + Duration::from_secs(60);
    keep.loan_note_time(late, k);
    assert_eq!(keep.loan_evict_old(late, k, 8), 8);
    assert_eq!(keep.match_prompt_prefix_blocks(&a), 0);
}

#[test]
fn a_chain_is_judged_by_what_a_return_would_read() {
    let t0 = Instant::now();
    let none = HashSet::new();
    let mut pool = PagedKvPool::new(64, BS, true);
    pool.loan_enable(16).unwrap();
    pool.loan_note_time(t0, auto(0.0, &none));
    let mut tokens = Vec::new();
    for t in 0..3 {
        tokens.extend((0..4 * BS as i32).map(|i| i + 1000 * t));
        turn(&mut pool, 1 + t as u64, &tokens);
        let mut fork = tokens.clone();
        fork.extend((0..BS as i32).map(|i| -1 - i - 100 * t));
        turn(&mut pool, 10 + t as u64, &fork);
    }
    let now = t0 + Duration::from_secs(1);
    pool.loan_note_time(now, auto(0.0, &none));
    assert_eq!(pool.radix_cached_blocks(), 15);
    // The root of the chain counts only once the whole chain (15 blocks, one-shot: 7.5 s) is old.
    assert!(pool.loan_old_history(now, auto(7.4, &none)).0 < 15);
    assert_eq!(pool.loan_old_history(now, auto(7.5, &none)), (15, 0));
    assert_eq!(pool.loan_evict_old(now, auto(7.5, &none), usize::MAX), 15);
    pool.radix.assert_invariants();
}
