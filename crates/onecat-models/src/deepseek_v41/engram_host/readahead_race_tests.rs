// SPDX-License-Identifier: Apache-2.0
// CPU tests of the Engram read-ahead under races (CHECKPOINT-21 A4, T1-T4, T6, T7): slot collisions, rank order, the
// late ring, spec rounds, cancelled requests, a panic of the read pool.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use super::super::super::engram_late::new_late_ring;
use super::super::super::types::EngramRowCodec;
use super::super::order::FetchAfter;
use super::super::tests::{TempFileGuard, read_ticket_bytes, verify_step};
use super::super::{EngramTicket, EngramTicketState, SharedEngramHost};
use super::readahead_tests::{ROWS, ahead, cached_rows, chunk, host, prompt, wait_idle};
use super::*;
use crate::StepInput;

/// xorshift64: the schedules are random but the same in every run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }

    fn pause(&mut self) {
        match self.below(4) {
            0 => std::thread::sleep(Duration::from_micros(self.below(200) as u64)),
            1 => std::thread::yield_now(),
            _ => {}
        }
    }
}

fn set_cache(h: &SharedEngramHost, bits: usize) {
    *h.ram_cache.lock().unwrap() = EngramRowRamCache::new(h.codec.row_bytes(), bits);
}

fn ahead_host(tag: &str, bits: usize) -> (SharedEngramHost, TempFileGuard) {
    let (h, g) = host(tag);
    set_cache(&h, bits);
    h.start_readahead(4).unwrap();
    (h, g)
}

/// The whole prompt's rows without read-ahead; tokens `[a, b)` are its bytes `[a * w, b * w)`.
fn truth(tag: &str, p: &[i32]) -> (Vec<u8>, usize) {
    let (h, _g) = host(tag);
    let t = h
        .start_fetch_for_step(0, 1, &chunk(p, 0, p.len()), p.len(), false)
        .unwrap();
    let w = DSV41_ENGRAM_HEADS * h.codec.row_bytes();
    (read_ticket_bytes(&t), w)
}

/// Every cached row holds the bytes of the table's row with that id.
fn cache_is_exact(h: &SharedEngramHost, g: &TempFileGuard) {
    let raw = std::fs::read(&g.0).unwrap();
    let rb = h.codec.row_bytes();
    let cache = h.ram_cache.lock().unwrap();
    for r in 0..ROWS {
        if let Some(row) = cache.get(r as u64) {
            assert_eq!(row, &raw[r * rb..(r + 1) * rb], "cached row {r}");
        }
    }
}

/// Waits until no step fetch runs (a fetch drops its guard just after its ticket is ready).
fn fetches_end(h: &SharedEngramHost) {
    let end = Instant::now() + Duration::from_secs(20);
    let running = || {
        let slot = h.readahead.lock().unwrap();
        slot.as_ref().unwrap().shared.lock().fetches
    };
    while running() != 0 {
        assert!(Instant::now() < end, "{} step fetches left", running());
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// Runs `f` on its own thread; a hang fails the test instead of blocking the suite.
fn within(secs: u64, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = mpsc::channel();
    let t = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    if rx.recv_timeout(Duration::from_secs(secs)) == Err(mpsc::RecvTimeoutError::Timeout) {
        panic!("no end after {secs} s");
    }
    if let Err(p) = t.join() {
        std::panic::resume_unwind(p);
    }
}

/// T1: 16 to 64 slots for thousands of rows. Read-ahead rows evict step rows all the time, also while
/// a step's fetch runs (a second reader works without the guard that normally holds it back).
#[test]
fn slot_collisions_do_not_change_the_bytes() {
    let p = prompt(1_500);
    let (want, w) = truth("t1_truth", &p);
    for bits in [4, 5, 6] {
        let (h, g) = ahead_host(&format!("t1_{bits}"), bits);
        let reader = h.reader(4).unwrap();
        let end = AtomicBool::new(false);
        let evicting = AtomicUsize::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut scratch = Vec::new();
                while !end.load(Ordering::Acquire) {
                    let job = Job {
                        spans: h.spans(&[ahead(&p, 0, p.len())]),
                        stop: AtomicBool::new(false),
                    };
                    let done = reader.run(&job, &mut scratch);
                    assert_eq!(done.read_errors, 0);
                    evicting.fetch_add(done.rows as usize, Ordering::Relaxed);
                }
            });
            let mut a = 0;
            while a < p.len() {
                let b = p.len().min(a + 100);
                let t = h
                    .start_fetch_for_step(0, 1, &chunk(&p, a, b), b - a, true)
                    .unwrap();
                h.read_ahead(&[ahead(&p, b, p.len())]);
                let got = read_ticket_bytes(&t);
                if got != want[a * w..b * w] {
                    end.store(true, Ordering::Release);
                    panic!("{bits} bits: rows [{a}, {b}) differ");
                }
                a = b;
            }
            end.store(true, Ordering::Release);
        });
        wait_idle(&h);
        assert!(evicting.load(Ordering::Relaxed) > 10 << bits);
        assert!(cached_rows(&h) <= 1 << bits);
        cache_is_exact(&h, &g);
    }
}

/// T2: 1,200 random schedules of 4 rank threads on 2 channels. Ranks arrive in any order, run ahead of
/// each other by whole steps and do not wait for fetches; rank 0 posts its jobs late, some for a request
/// that is dropped meanwhile. Same bytes for every rank, no fetch left over, no hang.
#[test]
fn random_schedules_of_four_ranks_and_two_channels() {
    within(300, || {
        let p = prompt(1_300);
        let (want, w) = truth("t2_truth", &p);
        let hosts = [ahead_host("t2_a", 8), ahead_host("t2_b", 8)];
        let (mut rng, others_first) = (Rng(0x9E37_79B9_7F4A_7C15), AtomicUsize::new(0));
        for schedule in 0..1_200u64 {
            for (h, _) in &hosts {
                set_cache(h, 4 + rng.below(9));
            }
            let mut at = rng.below(200);
            let steps: Vec<(usize, usize, StepInput)> = (0..2 + rng.below(4))
                .map(|_| {
                    let (a, b) = (at, at + 1 + rng.below(200));
                    at = b;
                    (a, b, chunk(&p, a, b))
                })
                .collect();
            let first: Vec<AtomicBool> = steps.iter().map(|_| AtomicBool::new(false)).collect();
            std::thread::scope(|s| {
                for rank in 0..4usize {
                    let mut rng = Rng(schedule * 4 + rank as u64 + 1);
                    let (hosts, steps, first) = (&hosts, &steps, &first);
                    let (p, want, others_first) = (&p, &want, &others_first);
                    s.spawn(move || {
                        rng.below(2);
                        let mut tickets: Vec<(usize, usize, EngramTicket)> = Vec::new();
                        for (k, (a, b, step)) in steps.iter().enumerate() {
                            rng.pause();
                            if !first[k].swap(true, Ordering::AcqRel) && rank != 0 {
                                others_first.fetch_add(1, Ordering::Relaxed);
                            }
                            // Every second schedule: channel 1 after channel 0 (ONECAT_DSV41_ENGRAM_L1_FIRST).
                            let mut after = None;
                            for (h, _) in hosts {
                                let bg = rng.below(8) != 0;
                                let (t, _) = h
                                    .start_fetch(rank, 4, step, b - a, bg, false, after.as_ref())
                                    .unwrap();
                                if schedule % 2 == 1 {
                                    after = Some(FetchAfter::new(h, EngramTicket::clone(&t)));
                                }
                                tickets.push((*a, *b, t));
                            }
                            if rank == 0 {
                                rng.pause();
                                let next = ahead(p, *b, p.len().min(b + 1 + rng.below(500)));
                                for (h, _) in hosts {
                                    let none = rng.below(8) == 0;
                                    h.read_ahead(if none {
                                        &[]
                                    } else {
                                        std::slice::from_ref(&next)
                                    });
                                }
                                if rng.below(4) == 0 {
                                    rng.pause();
                                    next.cancel.store(true, Ordering::Release);
                                }
                            }
                        }
                        for (a, b, t) in tickets {
                            assert!(
                                read_ticket_bytes(&t) == want[a * w..b * w],
                                "schedule {schedule} rank {rank}: rows [{a}, {b}) differ"
                            );
                        }
                    });
                }
            });
            if schedule % 100 == 99 {
                for (h, g) in &hosts {
                    cache_is_exact(h, g);
                }
            }
        }
        let first = others_first.load(Ordering::Relaxed);
        assert!(first > 1_000, "ranks 1-3 came first {first} times");
        for (h, _) in &hosts {
            fetches_end(h);
            let done = wait_idle(h);
            assert_eq!(done.read_errors, 0);
            assert!(done.rows > 1_000 && done.stopped > 100, "{done:?}");
            let st = h.cache.lock().unwrap();
            assert!(st.pending.is_empty());
            assert!(st.rank_seq[..4].iter().all(|&s| s == st.base_seq));
        }
    });
}

/// T3: `ONECAT_DSV41_ENGRAM_LATE=1`: decode and verify rows go to the late ring while a read-ahead of
/// another request runs. Every rank finds the bytes of the step's own payload there.
#[test]
fn the_late_ring_holds_the_same_bytes() {
    let tp = 4;
    let p = prompt(1_200);
    let (off, _g0) = host("t3_off");
    let (on, _g1) = ahead_host("t3_on", 6);
    let ring = Arc::new(new_late_ring(on.codec.row_bytes(), tp, false).unwrap());
    *on.late.lock().unwrap() = Some(Arc::clone(&ring));
    let mut rng = Rng(7);
    let mut pos = 0;
    for i in 0..300 {
        let toks: Vec<i32> = (0..1 + rng.below(5))
            .map(|_| rng.below(199) as i32)
            .collect();
        let step = verify_step(&toks, pos, 1);
        pos += toks.len() as i32;
        let pad = toks.len() + rng.below(4);
        let want = read_ticket_bytes(&off.start_fetch_for_step(0, 1, &step, pad, false).unwrap());
        let (a, r0) = (rng.below(600), rng.below(tp));
        on.read_ahead(&[ahead(&p, a, a + 600)]);
        rng.pause();
        let got: Vec<_> = (0..tp)
            .map(|r| {
                let r = (r0 + r) % tp;
                let (t, arm) = on.start_fetch(r, tp, &step, pad, true, true, None).unwrap();
                (r, t, arm.expect("late arm"))
            })
            .collect();
        on.read_ahead(&[ahead(&p, a, a + 600)]);
        for (r, t, arm) in got {
            assert!(!matches!(&*t.0.lock().unwrap(), EngramTicketState::Err(_)));
            let end = Instant::now() + Duration::from_secs(20);
            let row = loop {
                if let Some(x) = ring.host_consume(r, arm) {
                    break x;
                }
                assert!(Instant::now() < end, "step {i}: no rows for rank {r}");
                std::thread::yield_now();
            };
            assert!(row[..] == want[..], "step {i} rank {r}");
        }
    }
    assert!(wait_idle(&on).rows > 1_000);
    fetches_end(&on);
    let (c0, c1) = (off.cache.lock().unwrap(), on.cache.lock().unwrap());
    assert_eq!(c0.histories, c1.histories);
}

/// T4: spec rounds (prefetch of row 0, verify fetch, rollback to the accepted length) with a read-ahead
/// before, between and after: same bytes and histories as without.
#[test]
fn spec_rounds_and_rollbacks_are_the_same() {
    let p = prompt(1_200);
    let (off, _g0) = host("t4_off");
    let (on, g1) = ahead_host("t4_on", 6);
    let mut rng = Rng(11);
    let (mut pos, mut tok) = (1, 5);
    let mut rolled_back = 0;
    for round in 0..400 {
        let mut toks = vec![tok];
        toks.extend((0..rng.below(5)).map(|_| rng.below(199) as i32));
        let step = verify_step(&toks, pos, 2);
        let a = rng.below(600);
        on.read_ahead(&[ahead(&p, a, a + 600)]);
        rng.pause();
        on.prewarm_first_rows(&[2], &[tok]);
        rng.pause();
        for r in 0..2 {
            let t0 = off
                .start_fetch_for_step(r, 2, &step, toks.len(), false)
                .unwrap();
            let t1 = on
                .start_fetch_for_step(r, 2, &step, toks.len(), true)
                .unwrap();
            on.read_ahead(&[ahead(&p, a, a + 600)]);
            assert!(
                read_ticket_bytes(&t0) == read_ticket_bytes(&t1),
                "round {round}"
            );
        }
        let accepted = 1 + rng.below(toks.len());
        rolled_back += usize::from(accepted < toks.len());
        for r in 0..2 {
            off.commit_verify_accept(r, &[2], &[accepted]);
            on.commit_verify_accept(r, &[2], &[accepted]);
        }
        let (c0, c1) = (off.cache.lock().unwrap(), on.cache.lock().unwrap());
        assert_eq!(c0.histories, c1.histories, "round {round}");
        assert_eq!(c0.verify_len, c1.verify_len);
        pos += accepted as i32;
        tok = rng.below(199) as i32;
    }
    assert!(rolled_back > 100);
    assert!(wait_idle(&on).rows > 1_000);
    cache_is_exact(&on, &g1);
}

/// True in the child: the calling test runs again alone in its own process, which must pass within 60 s; `check` gets
/// its output.
fn in_child(var: &str, check: impl FnOnce(&str)) -> bool {
    if std::env::var(var).is_ok() {
        return true;
    }
    let mut run = std::process::Command::new(std::env::current_exe().unwrap());
    let name = std::thread::current().name().unwrap().to_owned();
    run.args(["--exact", &name, "--test-threads=1", "--nocapture"])
        .env(var, "1");
    let (tx, rx) = mpsc::channel();
    within(60, move || tx.send(run.output().unwrap()).unwrap());
    let out = rx.recv().unwrap();
    let text = String::from_utf8_lossy(&[out.stdout, out.stderr].concat()).into_owned();
    assert!(out.status.success() && text.contains("1 passed"), "{text}");
    check(&text);
    false
}

fn ahead_threads() -> usize {
    std::fs::read_dir("/proc/self/task")
        .unwrap()
        .filter_map(|t| std::fs::read_to_string(t.ok()?.path().join("comm")).ok())
        .filter(|n| n.starts_with("engram-ahead"))
        .count()
}

/// T6 (host side; the scheduler side is in the engine's `single_node_lookahead_tests.rs`): 30 requests
/// dropped in mid-prefill. The next request's rows are right and no thread is added. Runs in a child
/// process, so the count is not mixed with other tests' threads.
#[test]
fn dropped_requests_leave_no_thread_and_no_wrong_row() {
    if !in_child("RA_T6_CHILD", |_| {}) {
        return;
    }
    let p = prompt(1_300);
    let (want, w) = truth("t6_truth", &p);
    let (h, g) = ahead_host("t6", 12);
    let mut rng = Rng(3);
    // A thread is counted by its name, which it sets itself shortly after it was started.
    let threads = 5; // one thread and its pool of 4
    let end = Instant::now() + Duration::from_secs(20);
    while ahead_threads() != threads {
        assert!(Instant::now() < end, "{} threads", ahead_threads());
        std::thread::sleep(Duration::from_millis(1));
    }
    for _ in 0..30 {
        let a = rng.below(300);
        let t = h
            .start_fetch_for_step(0, 1, &chunk(&p, a, a + 100), 100, true)
            .unwrap();
        let next = ahead(&p, a + 100, a + 900);
        h.read_ahead(std::slice::from_ref(&next));
        rng.pause();
        next.cancel.store(true, Ordering::Release);
        drop(t);
        // The next request starts at row 0 and runs to its end.
        for (a, b) in [(0, 200), (200, 500)] {
            let t = h
                .start_fetch_for_step(0, 1, &chunk(&p, a, b), b - a, true)
                .unwrap();
            h.read_ahead(&[ahead(&p, b, 500.max(b + 1))]);
            assert!(read_ticket_bytes(&t) == want[a * w..b * w], "[{a}, {b})");
        }
        assert_eq!(ahead_threads(), threads);
    }
    wait_idle(&h);
    cache_is_exact(&h, &g);
    drop(h);
    // The thread is joined; its pool's threads end on their own shortly after.
    let end = Instant::now() + Duration::from_secs(20);
    while ahead_threads() != 0 {
        assert!(Instant::now() < end, "{} threads left", ahead_threads());
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// T7: a panic inside the read pool is never silent: the panic message with the thread's name goes to stderr. The
/// release profile then aborts the engine (`panic = "abort"`); a build that unwinds, as this one, only loses the
/// read-ahead, and later steps read their rows. The rows' scale tensor is empty here, so every row read panics.
#[test]
fn a_panic_in_the_read_pool_is_reported() {
    if !in_child("RA_T7_CHILD", |text| {
        assert!(text.contains("'engram-ahead-"), "{text}");
        assert!(text.contains("out of range"), "{text}");
    }) {
        return;
    }
    let p = prompt(300);
    let (want, w) = truth("t7_truth", &p);
    let (mut h, _g) = host("t7");
    let good = Arc::clone(&h.rows);
    h.rows = Arc::new(EngramRows {
        file: Arc::clone(&good.file),
        path: good.path.clone(),
        base: 0,
        codec: EngramRowCodec::Fp8Rows264,
        row_bias: 0,
        scale_base: Some(0),
        scales_ram: Some(Arc::new(Vec::new())),
    });
    h.start_readahead(2).unwrap();
    h.rows = good;
    h.read_ahead(&[ahead(&p, 0, 300)]);
    let ended = || {
        let slot = h.readahead.lock().unwrap();
        slot.as_ref()
            .unwrap()
            .thread
            .as_ref()
            .unwrap()
            .is_finished()
    };
    while !ended() {
        std::thread::sleep(Duration::from_millis(1));
    }
    for (a, b) in [(0, 100), (100, 300)] {
        let t = h
            .start_fetch_for_step(0, 1, &chunk(&p, a, b), b - a, true)
            .unwrap();
        h.read_ahead(&[ahead(&p, a, b)]);
        assert!(read_ticket_bytes(&t) == want[a * w..b * w]);
    }
    fetches_end(&h);
}
