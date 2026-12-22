// SPDX-License-Identifier: Apache-2.0
// CPU tests of the Engram read-ahead (`readahead.rs`): same bytes, off = nothing changes, steps first,
// cancellation, read errors.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use super::super::tests::{
    TempFileGuard, make_single_token_step, make_synthetic_host, read_ticket_bytes,
};
use super::super::{EngramTicketState, SharedEngramHost};
use super::*;
use crate::StepInput;

/// Table rows of the test hosts: 24 heads x 600 (each head has its own prime below that).
pub(super) const ROWS: usize = 24 * 600;
const PRIMES: [i64; 24] = [
    401, 409, 419, 421, 431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509,
    521, 523, 541, 547, 557,
];

pub(super) fn host(tag: &str) -> (SharedEngramHost, TempFileGuard) {
    let (mut h, guard) = make_synthetic_host(&format!("ahead_{tag}"));
    let rb = h.codec.row_bytes();
    let raw: Vec<u8> = (0..ROWS * rb)
        .map(|i| ((i / rb).wrapping_mul(2_654_435_761) >> ((i % rb) % 24)) as u8 ^ (i % rb) as u8)
        .collect();
    std::fs::write(&guard.0, &raw).unwrap();
    h.primes = PRIMES;
    h.offsets = std::array::from_fn(|i| 600 * i as i64);
    h.multipliers = [7_919, 104_729, 1_299_709, 15_485_863];
    h.token_map = (0..256).collect();
    h.token_map[200] = -1; // an image token
    h.ram_cache = Arc::new(Mutex::new(EngramRowRamCache::new(rb, 18)));
    (h, guard)
}

/// Token 300 is outside the token map (hashes as the pad id), 200 is the image token.
pub(super) fn prompt(n: usize) -> Vec<i32> {
    (0..n)
        .map(|i| match i % 97 {
            13 => 300,
            41 | 42 => 200,
            _ => ((i * i + 31 * i + 7) % 199) as i32,
        })
        .collect()
}

fn before(p: &[i32], start: usize) -> [i32; 3] {
    std::array::from_fn(|i| (start + i).checked_sub(3).map_or(-1, |at| p[at]))
}

/// The prefill step of rows `[a, b)` on slot 3, with the scheduler's prefix seed.
pub(super) fn chunk(p: &[i32], a: usize, b: usize) -> StepInput {
    let mut s = make_single_token_step(p[a], a as i32, 3);
    s.token_ids = p[a..b].to_vec();
    s.positions = (a as i32..b as i32).collect();
    s.query_start_loc = vec![0, (b - a) as i32];
    s.seq_lens = vec![b as i32];
    s.num_tokens = (b - a) as i32;
    s.max_q_len = s.num_tokens;
    s.max_kv_len = b as i32;
    s.is_pure_decode = false;
    if a > 0 {
        s.engram_prefix_seeds = vec![before(p, a)];
    }
    s
}

pub(super) fn ahead(p: &[i32], a: usize, b: usize) -> PromptLookahead {
    PromptLookahead {
        before: before(p, a),
        tokens: p[a..b].to_vec(),
        cancel: Arc::new(AtomicBool::new(false)),
    }
}

fn step_bytes(h: &SharedEngramHost, s: &StepInput) -> Vec<u8> {
    let t = h
        .start_fetch_for_step(0, 1, s, s.num_tokens as usize, true)
        .unwrap();
    read_ticket_bytes(&t)
}

pub(super) fn wait_idle(h: &SharedEngramHost) -> ReadaheadStats {
    h.readahead.lock().unwrap().as_ref().unwrap().wait_idle()
}

fn stats(h: &SharedEngramHost) -> ReadaheadStats {
    h.readahead.lock().unwrap().as_ref().unwrap().stats()
}

fn hold(h: &SharedEngramHost) -> StepFetchGuard {
    h.readahead_step_fetch().unwrap()
}

pub(super) fn cached_rows(h: &SharedEngramHost) -> usize {
    let cache = h.ram_cache.lock().unwrap();
    (0..ROWS as u64).filter(|&r| cache.get(r).is_some()).count()
}

#[test]
fn flag_is_off_by_default_and_strict() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!parse_engram_readahead(v).unwrap(), "{v:?}");
    }
    for v in [Some("1"), Some(" on")] {
        assert!(parse_engram_readahead(v).unwrap(), "{v:?}");
    }
    assert!(parse_engram_readahead(Some("2")).is_err());
    let e = parse_switch(ENV_ENGRAM_READAHEAD_WRITERS, Some("yes")).unwrap_err();
    assert!(e.to_string().starts_with(ENV_ENGRAM_READAHEAD_WRITERS));
}

/// Off: no thread, no guard, and tokens handed to the host change nothing.
#[test]
fn off_does_nothing() {
    let (h, _g) = host("off");
    let p = prompt(600);
    assert!(h.readahead.lock().unwrap().is_none());
    assert!(h.readahead_step_fetch().is_none());
    h.read_ahead(&[ahead(&p, 0, 600)]);
    assert_eq!(cached_rows(&h), 0);
    let st = h.cache.lock().unwrap();
    assert!(st.pending.is_empty());
    assert_eq!(st.histories, vec![[-1i64; 3]; 16]);
}

/// A whole prompt in uneven chunks, on against off: every step has the same bytes, histories and queue
/// state, and every row both caches hold is the same (a read-ahead can only add rows).
#[test]
fn a_prompt_reads_the_same_bytes_with_and_without() {
    let (off, _g0) = host("same_off");
    let (on, _g1) = host("same_on");
    on.start_readahead(4).unwrap();
    let p = prompt(2_300);
    for wait in [true, false] {
        let mut a = 0;
        for len in [1usize, 2, 130, 512, 512, 700, 443] {
            let b = a + len;
            let step = chunk(&p, a, b);
            let want = step_bytes(&off, &step);
            let ticket = on.start_fetch_for_step(0, 1, &step, len, true).unwrap();
            on.read_ahead(&[ahead(&p, b, p.len().min(b + 1_024))]);
            assert_eq!(read_ticket_bytes(&ticket), want, "rows [{a}, {b})");
            if wait {
                wait_idle(&on);
            }
            a = b;
        }
        assert_eq!(a, p.len());
    }
    let done = wait_idle(&on);
    assert!(done.rows > 1_000 && done.read_errors == 0, "{done:?}");
    let (c0, c1) = (off.cache.lock().unwrap(), on.cache.lock().unwrap());
    assert_eq!(c0.histories, c1.histories);
    assert_eq!(c0.rank_seq, c1.rank_seq);
    assert!(c0.pending.is_empty() && c1.pending.is_empty());
    let (r0, r1) = (off.ram_cache.lock().unwrap(), on.ram_cache.lock().unwrap());
    for r in 0..ROWS as u64 {
        if let (Some(x), Some(y)) = (r0.get(r), r1.get(r)) {
            assert_eq!(x, y, "row {r}");
        }
    }
}

/// The next chunk finds all its rows in the cache: its fetch works with the table file emptied.
#[test]
fn the_next_chunk_needs_no_disk() {
    let (h, g) = host("nodisk");
    h.start_readahead(4).unwrap();
    let p = prompt(1_000);
    let (off, _g0) = host("nodisk_off");
    step_bytes(&off, &chunk(&p, 0, 300));
    let want = step_bytes(&off, &chunk(&p, 300, 800));
    step_bytes(&h, &chunk(&p, 0, 300));
    h.read_ahead(&[ahead(&p, 300, 800)]);
    let done = wait_idle(&h);
    assert_eq!((done.jobs, done.stopped, done.read_errors), (1, 0, 0));
    std::fs::File::create(&g.0).unwrap();
    assert_eq!(step_bytes(&h, &chunk(&p, 300, 800)), want);
}

/// Blocks of 64 tokens ask for exactly the rows of the whole window, at any length and start.
#[test]
fn block_rows_are_the_window_rows() {
    let (h, _g) = host("blocks");
    let reader = h.reader(2).unwrap();
    let p = prompt(400);
    for (a, b) in [(0, 1), (0, 64), (0, 200), (1, 66), (2, 131), (97, 400)] {
        let span = h.spans(&[ahead(&p, a, b)]).pop().unwrap();
        let mut want = vec![0u64; (b - a) * DSV41_ENGRAM_HEADS];
        let pad = h.pad_compressed;
        engram_row_ids(
            &span.comp,
            span.hist,
            pad,
            &h.multipliers,
            &h.primes,
            &h.offsets,
            &mut want,
        );
        let mut got: Vec<u64> = (0..b - a)
            .step_by(BLOCK_TOKENS)
            .flat_map(|at| reader.block_ids(&span, at))
            .collect();
        for ids in [&mut want, &mut got] {
            ids.sort_unstable();
            ids.dedup();
        }
        assert_eq!(got, want, "[{a}, {b})");
    }
}

/// While a step's fetch runs, nothing is read ahead; it starts once the last fetch is done.
#[test]
fn waits_for_every_running_step_fetch() {
    let (h, _g) = host("waits");
    h.start_readahead(4).unwrap();
    let p = prompt(300);
    let (f1, f2) = (hold(&h), hold(&h));
    h.read_ahead(&[ahead(&p, 0, 300)]);
    drop(f1);
    std::thread::sleep(std::time::Duration::from_millis(50));
    assert_eq!((stats(&h).jobs, cached_rows(&h)), (0, 0));
    drop(f2);
    let done = wait_idle(&h);
    assert_eq!(done.jobs, 1);
    assert_eq!(done.rows as usize, cached_rows(&h));
    assert!(done.rows > 0);
}

/// A later step fetch (a decode step carries no tokens) drops the job that did not start yet.
#[test]
fn a_step_fetch_cancels_the_job() {
    let (h, _g) = host("cancels");
    h.start_readahead(4).unwrap();
    let p = prompt(300);
    let f = hold(&h);
    h.read_ahead(&[ahead(&p, 0, 300)]);
    drop(hold(&h));
    drop(f);
    assert_eq!(wait_idle(&h).jobs, 0);
    // So does a prefill step without tokens to read ahead.
    let f = hold(&h);
    h.read_ahead(&[ahead(&p, 0, 300)]);
    h.read_ahead(&[]);
    drop(f);
    assert_eq!((wait_idle(&h).jobs, cached_rows(&h)), (0, 0));
}

/// The running job: once stopped, no further row is read.
#[test]
fn a_stopped_job_reads_nothing_more() {
    let (h, _g) = host("stopped");
    let reader = h.reader(4).unwrap();
    let p = prompt(300);
    let job = Job {
        spans: h.spans(&[ahead(&p, 0, 300)]),
        stop: AtomicBool::new(false),
    };
    let ids = reader.block_ids(&job.spans[0], 0);
    job.stop.store(true, Ordering::Release);
    let mut scratch = Vec::new();
    assert_eq!(
        reader.read_block(&job, &job.spans[0], &ids, &mut scratch),
        (0, 0)
    );
    let done = reader.run(&job, &mut scratch);
    assert_eq!((done.stopped, done.rows, cached_rows(&h)), (1, 0, 0));
}

/// A dropped request stops its own rows, before and after the job was handed over; others go on.
#[test]
fn a_cancelled_request_stops_only_its_rows() {
    let (h, _g) = host("dropped");
    h.start_readahead(4).unwrap();
    let p = prompt(300);
    let (gone, alive) = (ahead(&p, 0, 128), ahead(&p, 128, 300));
    let f = hold(&h);
    h.read_ahead(&[gone.clone(), alive.clone()]);
    gone.cancel.store(true, Ordering::Release);
    drop(f);
    let done = wait_idle(&h);
    let (only, _g1) = host("dropped_only");
    only.start_readahead(4).unwrap();
    only.read_ahead(&[alive]);
    assert_eq!(done.rows, wait_idle(&only).rows);
    h.read_ahead(&[gone]);
    assert_eq!(wait_idle(&h).jobs, 1);
}

/// A failed read-ahead caches nothing and is not an error of the step; the step reports its own.
#[test]
fn read_errors_stay_with_the_step() {
    let (h, g) = host("errors");
    h.start_readahead(4).unwrap();
    let p = prompt(100);
    std::fs::File::create(&g.0).unwrap();
    h.read_ahead(&[ahead(&p, 0, 100)]);
    let done = wait_idle(&h);
    assert!(done.read_errors > 0);
    assert_eq!((done.rows, cached_rows(&h)), (0, 0));
    let t = h
        .start_fetch_for_step(0, 1, &chunk(&p, 0, 100), 100, false)
        .unwrap();
    assert!(matches!(&*t.0.lock().unwrap(), EngramTicketState::Err(_)));
    // The failed fetch released its guard: a later job runs.
    h.read_ahead(&[ahead(&p, 0, 100)]);
    assert_eq!(wait_idle(&h).jobs, 2);
}

/// Dropping the host with a queued job joins the thread and returns.
#[test]
fn dropping_the_host_ends_the_thread() {
    let (h, _g) = host("drop");
    h.start_readahead(4).unwrap();
    h.start_readahead(4).unwrap(); // the other ranks: no second thread
    let f = hold(&h);
    h.read_ahead(&[ahead(&prompt(300), 0, 300)]);
    drop(h);
    drop(f);
}
