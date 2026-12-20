// SPDX-License-Identifier: Apache-2.0
// Unit tests of engram_late.rs (CPU: the ring on heap memory, the kernel played by `gpu_consume`).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use super::*;

#[test]
fn flag_is_off_by_default_and_strict() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!parse_engram_late(v).unwrap(), "{v:?}");
    }
    for v in [Some("1"), Some(" on")] {
        assert!(parse_engram_late(v).unwrap(), "{v:?}");
    }
    assert!(parse_engram_late(Some("yes")).is_err());
}

#[test]
fn slots_go_round_robin_and_remember_their_previous_seq() {
    let ring = LateRing::new(176, 4, false).unwrap();
    let slot_bytes = (LATE_MAX_TOKENS * DSV41_ENGRAM_HEADS * 176).next_multiple_of(16);
    assert!(ring.assign(0, 16).is_none(), "seq 0 is the no-op record");
    assert!(ring.assign(1, 0).is_none());
    assert!(ring.assign(1, 24).is_none(), "not a multiple of 16");
    assert!(ring.assign(1, slot_bytes + 16).is_none());
    for seq in 1..=20u64 {
        let a = ring.assign(seq, slot_bytes).unwrap();
        let slot = (seq as usize - 1) % LATE_SLOTS;
        let prev = if seq as usize > LATE_SLOTS { seq - LATE_SLOTS as u64 } else { 0 };
        assert_eq!((a.seq, a.slot, a.bytes, a.prev), (seq, slot, slot_bytes, prev));
    }
}

#[test]
fn fill_publishes_seq_or_the_error_bit() {
    let ring = LateRing::new(176, 2, false).unwrap();
    let a = ring.assign(7, 4224).unwrap();
    assert_eq!(ring.ready_word(a.slot), 0);
    assert!(ring.gpu_consume(0, a).is_none(), "not published yet");
    ring.fill(a, |dst| {
        dst.iter_mut().enumerate().for_each(|(i, b)| *b = i as u8);
        Ok(())
    })
    .unwrap();
    assert_eq!(ring.ready_word(a.slot), 7);
    let got = ring.gpu_consume(0, a).unwrap();
    assert_eq!(got.len(), 4224);
    assert!(got.iter().enumerate().all(|(i, &b)| b == i as u8));

    let b = ring.assign(8, 4224).unwrap();
    assert!(ring.fill(b, |_| anyhow::bail!("EIO")).is_err());
    assert_eq!(ring.ready_word(b.slot), 8 | LATE_ERR_BIT);
    assert!(ring.gpu_consume(0, b).is_none(), "an error is never consumed as rows");
}

#[test]
fn refill_waits_until_every_rank_consumed_the_slot() {
    let tp = 3;
    let ring = Arc::new(LateRing::new(176, tp, false).unwrap());
    let mut first = None;
    for seq in 1..=LATE_SLOTS as u64 {
        let a = ring.assign(seq, 4224).unwrap();
        ring.fill(a, |dst| {
            dst.fill(seq as u8);
            Ok(())
        })
        .unwrap();
        first.get_or_insert(a);
    }
    let first = first.unwrap();
    // Ranks 0 and 1 read slot 0; rank 2 is late.
    for r in 0..2 {
        assert!(ring.gpu_consume(r, first).is_some());
    }
    let again = ring.assign(LATE_SLOTS as u64 + 1, 4224).unwrap();
    assert_eq!((again.slot, again.prev), (first.slot, first.seq));
    let done = Arc::new(AtomicBool::new(false));
    let (ring2, done2) = (Arc::clone(&ring), Arc::clone(&done));
    let h = std::thread::spawn(move || {
        ring2
            .fill(again, |dst| {
                dst.fill(0xEE);
                Ok(())
            })
            .unwrap();
        done2.store(true, Ordering::Release);
    });
    std::thread::sleep(Duration::from_millis(100));
    assert!(!done.load(Ordering::Acquire), "slot refilled before rank 2 read it");
    assert_eq!(ring.gpu_consume(2, first).unwrap(), vec![1u8; 4224]);
    h.join().unwrap();
    assert!(done.load(Ordering::Acquire));
    for r in 0..tp {
        assert_eq!(ring.gpu_consume(r, again).unwrap(), vec![0xEEu8; 4224]);
    }
}

#[test]
fn kernel_pointers_follow_the_word_layout_and_errors_clear_once_read() {
    let ring = LateRing::new(176, 4, false).unwrap();
    let base = ring.words.ptr() as usize;
    for rank in 0..4 {
        let a = ring.wait_args(rank, DeviceMutPtr::null());
        assert_eq!(a.ready as usize, base);
        assert_eq!(a.consumed as usize, base + 8 * (LATE_SLOTS + rank * LATE_SLOTS));
        assert_eq!(
            a.err as usize,
            base + 8 * (LATE_SLOTS * (1 + LATE_MAX_RANKS) + rank)
        );
        assert_eq!(a.ring, ring.slots.ptr().cast_const());
        assert!(a.slot_bytes % 16 == 0 && a.timeout_ns == 5_000_000_000);
        assert_eq!(ring.take_err(rank), 0);
        unsafe { a.err.write_volatile(2) };
        assert_eq!(ring.take_err(rank), 2);
        assert_eq!(ring.take_err(rank), 0);
    }
}
