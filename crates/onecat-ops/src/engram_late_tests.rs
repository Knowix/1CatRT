// SPDX-License-Identifier: Apache-2.0
// Unit tests of the late-row slot ring (CPU: heap memory, the kernel played by `host_consume`).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use super::*;

const ROW: usize = 24 * 176; // one token of Q5_K Engram rows
const SLOTS: usize = 8;

fn ring(tp: usize) -> LateRing {
    LateRing::new(64 * ROW, SLOTS, tp, Duration::from_secs(5), false).unwrap()
}

#[test]
fn slots_go_round_robin_and_remember_their_previous_seq() {
    let r = ring(4);
    let sb = r.slot_bytes();
    assert_eq!(sb, 64 * ROW);
    assert!(r.assign(0, 16).is_none(), "seq 0 is the no-op record");
    assert!(r.assign(1, 0).is_none());
    assert!(r.assign(1, 24).is_none(), "not a multiple of 16");
    assert!(r.assign(1, sb + 16).is_none());
    for seq in 1..=20u64 {
        let a = r.assign(seq, sb).unwrap();
        let slot = (seq as usize - 1) % SLOTS;
        let prev = if seq as usize > SLOTS {
            seq - SLOTS as u64
        } else {
            0
        };
        assert_eq!((a.seq, a.slot, a.bytes, a.prev), (seq, slot, sb, prev));
        assert_eq!(a.record(), [seq as i64, slot as i64, sb as i64, 0]);
    }
}

#[test]
fn fill_publishes_seq_or_the_error_bit() {
    let r = ring(2);
    let a = r.assign(7, ROW).unwrap();
    assert_eq!(r.ready_word(a.slot), 0);
    assert!(r.host_consume(0, a).is_none(), "not published yet");
    r.fill(a, |dst| {
        dst.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        Ok(())
    })
    .unwrap();
    assert_eq!(r.ready_word(a.slot), 7);
    let got = r.host_consume(0, a).unwrap();
    assert_eq!(got.len(), ROW);
    assert!(got.iter().enumerate().all(|(i, &b)| b == i as u8));

    let b = r.assign(8, ROW).unwrap();
    assert!(r.fill(b, |_| bail!("EIO")).is_err());
    assert_eq!(r.ready_word(b.slot), 8 | LATE_ERR_BIT);
    assert!(
        r.host_consume(0, b).is_none(),
        "an error is never consumed as rows"
    );
}

#[test]
fn refill_waits_until_every_rank_consumed_the_slot() {
    let tp = 3;
    let r = Arc::new(ring(tp));
    let mut first = None;
    for seq in 1..=SLOTS as u64 {
        let a = r.assign(seq, ROW).unwrap();
        r.fill(a, |dst| {
            dst.fill(seq as u8);
            Ok(())
        })
        .unwrap();
        first.get_or_insert(a);
    }
    let first = first.unwrap();
    // Ranks 0 and 1 read slot 0; rank 2 is late.
    for rank in 0..2 {
        assert!(r.host_consume(rank, first).is_some());
    }
    let again = r.assign(SLOTS as u64 + 1, ROW).unwrap();
    assert_eq!((again.slot, again.prev), (first.slot, first.seq));
    let done = Arc::new(AtomicBool::new(false));
    let (r2, done2) = (Arc::clone(&r), Arc::clone(&done));
    let h = std::thread::spawn(move || {
        r2.fill(again, |dst| {
            dst.fill(0xEE);
            Ok(())
        })
        .unwrap();
        done2.store(true, Ordering::Release);
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(
        !done.load(Ordering::Acquire),
        "slot refilled before rank 2 read it"
    );
    assert_eq!(r.host_consume(2, first).unwrap(), vec![1u8; ROW]);
    h.join().unwrap();
    assert!(done.load(Ordering::Acquire));
    for rank in 0..tp {
        assert_eq!(r.host_consume(rank, again).unwrap(), vec![0xEEu8; ROW]);
    }
}

#[test]
fn refill_gives_up_after_the_timeout_and_publishes_the_error() {
    let r = LateRing::new(ROW, 1, 2, Duration::from_millis(50), false).unwrap();
    let a = r.assign(1, ROW).unwrap();
    r.fill(a, |_| Ok(())).unwrap();
    let b = r.assign(2, ROW).unwrap();
    assert_eq!(b.prev, 1);
    let t0 = Instant::now();
    assert!(r.fill(b, |_| Ok(())).is_err(), "nobody consumed seq 1");
    assert!(t0.elapsed() >= Duration::from_millis(50));
    assert_eq!(r.ready_word(0), 2 | LATE_ERR_BIT);
}

#[test]
fn kernel_pointers_follow_the_word_layout_and_errors_clear_once_read() {
    let r = ring(4);
    let base = r.words.ptr() as usize;
    for rank in 0..4 {
        let a = r.wait_args(rank, DeviceMutPtr::null(), 123);
        assert_eq!(a.ready as usize, base);
        assert_eq!(a.consumed as usize, base + 8 * (SLOTS + rank * SLOTS));
        assert_eq!(
            a.err as usize,
            base + 8 * (SLOTS * (1 + LATE_MAX_RANKS) + rank)
        );
        assert_eq!(a.ring, r.slots.ptr().cast_const());
        assert_eq!(
            (a.slot_bytes, a.num_slots, a.timeout_ns),
            (64 * ROW as i64, 8, 123)
        );
        assert_eq!(r.take_err(rank), 0);
        unsafe { a.err.write_volatile(2) };
        assert_eq!(r.take_err(rank), 2);
        assert_eq!(r.take_err(rank), 0);
    }
}
