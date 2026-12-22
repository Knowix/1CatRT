// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22: CPU tests of the load-time decode-graph rules, four ranks as threads with the real barrier and flag.

use std::sync::Arc;

use super::super::local_copy::twin_in_lockstep;
use super::*;
use onecat_models::{LONG_DECODE_GRAPH_BASE, boot_graph_keys};

const BUCKETS: [usize; 4] = [1, 2, 4, 8];
const L: usize = LONG_DECODE_GRAPH_BASE;
const LONG_KV: i32 = 262_144;
/// Key of a local-copy twin in these tests.
const C: usize = onecat_models::LOCAL_COPY_GRAPH_BASE;

fn opts(soft: &str, rows: &str) -> Result<GraphBootOpts> {
    GraphBootOpts::parse(Some(soft), Some(rows))
}

/// The loop in `rank_worker_init` before this change, on one rank, as the reference for "both switches off".
fn old_boot(long_kv: i32, fails: &[usize]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let eager = GraphBucketPolicy::priority_eager_with_lazy(8).select_eager_buckets(&BUCKETS);
    let (mut short, mut captured, mut failed) = (Vec::new(), Vec::new(), Vec::new());
    for key in boot_graph_keys(eager, long_kv) {
        if fails.contains(&key) {
            failed.push(key);
            break;
        }
        short.extend((!is_long_graph_key(key)).then_some(key));
        captured.push(key);
    }
    captured.sort_unstable();
    (short, captured, failed)
}

struct RankEnd {
    short: Vec<usize>,
    captured: Vec<usize>,
    failed: HashSet<usize>,
    /// Every key this rank tried, at load and later.
    tried: Vec<usize>,
}

/// Runs load, then the steps `later` (keys chosen by the coordinator), on four ranks. `fails` = (rank, key) captures
/// that fail on that one rank. The capture stand-in has the two barriers and the shared flag of
/// `capture_decode_bucket_lockstep`, and reads the flag after the last barrier, as that function does. On a GPU a whole
/// forward lies between a rank's look at the flag and its next failure; here it fails at once, so `Lockstep::meet`
/// alone must keep the ranks together, with the soft switch and without it.
fn run(
    long_kv: i32,
    soft: bool,
    boot_rows: usize,
    fails: &[(usize, usize)],
    later: &[usize],
) -> (Vec<RankEnd>, bool) {
    run_with(long_kv, soft, boot_rows, fails, later, false)
}

/// `run`; with `twins` each captured graph gets its local-copy twin (key `C | key`), as `capture_copy_graph` does.
fn run_with(
    long_kv: i32,
    soft: bool,
    boot_rows: usize,
    fails: &[(usize, usize)],
    later: &[usize],
    twins: bool,
) -> (Vec<RankEnd>, bool) {
    let barrier = Arc::new(Barrier::new(4));
    let abort = Arc::new(AtomicBool::new(false));
    let ends = std::thread::scope(|s| {
        let hs: Vec<_> = (0..4)
            .map(|rank| {
                let (barrier, abort) = (Arc::clone(&barrier), Arc::clone(&abort));
                s.spawn(move || {
                    let ls = Lockstep {
                        rank,
                        barrier: &barrier,
                        abort: &abort,
                        graph_buckets: &BUCKETS,
                        soft,
                    };
                    let mut tried = Vec::new();
                    let mut lockstep = |key: usize| -> Result<bool> {
                        tried.push(key);
                        if fails.contains(&(rank, key)) {
                            abort.store(true, Ordering::Release);
                        }
                        barrier.wait();
                        barrier.wait();
                        if rank == 3 {
                            std::thread::yield_now(); // often the last rank to read the flag
                            if twins {
                                std::thread::sleep(std::time::Duration::from_micros(50));
                            }
                        }
                        Ok(!abort.load(Ordering::Acquire))
                    };
                    let mut capture = |key: usize| -> Result<bool> {
                        let ok = lockstep(key)?;
                        if ok && twins {
                            return twin_in_lockstep(&barrier, || lockstep(C | key));
                        }
                        Ok(ok)
                    };
                    let keys = boot_keys(&BUCKETS, 8, long_kv, boot_rows);
                    let mut g = ls.at_load(keys, &mut capture).unwrap();
                    for &key in later {
                        ls.first_use(key, &mut g.captured, &mut g.failed, || capture(key))
                            .unwrap();
                    }
                    let mut captured: Vec<_> = g.captured.into_iter().collect();
                    captured.sort_unstable();
                    RankEnd {
                        short: g.short,
                        captured,
                        failed: g.failed,
                        tried,
                    }
                })
            })
            .collect();
        hs.into_iter()
            .map(|h| h.join().unwrap())
            .collect::<Vec<_>>()
    });
    for e in &ends[1..] {
        assert_eq!(
            (&e.short, &e.captured, &e.failed, &e.tried),
            (
                &ends[0].short,
                &ends[0].captured,
                &ends[0].failed,
                &ends[0].tried
            ),
            "ranks differ"
        );
    }
    (ends, abort.load(Ordering::Acquire))
}

#[test]
fn switches_parse_and_default_to_off() {
    assert_eq!(
        GraphBootOpts::parse(None, None).unwrap(),
        GraphBootOpts::default()
    );
    for off in ["", "0", "off", " 0 "] {
        assert_eq!(opts(off, off).unwrap(), GraphBootOpts::default());
    }
    let on = opts("1", "8").unwrap();
    assert!(on.long_fail_soft && on.boot_rows == 8);
    assert!(opts("on", "0").unwrap().long_fail_soft);
    for bad in ["2", "yes", "-1"] {
        assert!(opts(bad, "0").is_err(), "{bad}");
    }
    for bad in ["1", "4", "65", "on", "-8", "8.0"] {
        assert!(opts("0", bad).is_err(), "{bad}");
    }
}

#[test]
fn vram_floor_refuses_a_tight_start_only_when_set() {
    let mib = |n: u64| n << 20;
    for off in [None, Some(""), Some("0"), Some("off")] {
        assert!(vram_floor(off, 0, 0).is_ok());
    }
    assert!(vram_floor(Some("400"), 0, mib(400)).is_ok());
    let err = vram_floor(Some(" 400 "), 3, mib(400) - 1)
        .unwrap_err()
        .to_string();
    assert!(err.contains("rank 3 has 399 MiB"), "{err}");
    for bad in ["-1", "4e2", "32769", "yes"] {
        assert!(vram_floor(Some(bad), 0, mib(32_000)).is_err(), "{bad}");
    }
}

#[test]
fn both_off_is_the_old_loop() {
    for long_kv in [0, LONG_KV] {
        for fail in [
            None,
            Some(1),
            Some(2),
            Some(4),
            Some(L + 1),
            Some(L + 2),
            Some(L + 4),
        ] {
            let fails: Vec<_> = fail.into_iter().map(|k| (2, k)).collect();
            let (ends, abort) = run(long_kv, false, 0, &fails, &[]);
            let hit: Vec<usize> = fail.into_iter().collect();
            let (short, captured, failed) = old_boot(long_kv, &hit);
            assert_eq!(
                (&ends[0].short, &ends[0].captured),
                (&short, &captured),
                "{fail:?}"
            );
            assert_eq!(ends[0].failed, failed.iter().copied().collect(), "{fail:?}");
            assert_eq!(abort, !failed.is_empty(), "{fail:?}");
        }
    }
}

#[test]
fn off_a_failed_long_capture_blocks_the_8_row_short_graph() {
    let (ends, abort) = run(LONG_KV, false, 0, &[(2, L + 1)], &[8, 8]);
    assert!(abort);
    assert_eq!(ends[0].captured, [1, 2, 4]);
    assert_eq!(ends[0].tried, [1, 2, 4, L + 1], "8 is never tried");
    assert!(
        ends[0].failed.contains(&8),
        "and is given up at its first step"
    );
}

/// The default path (all switches unset), many times: a capture that fails at once, at load and on first use. Before
/// `Lockstep::meet` always waited, these runs hung (`long-graphs/ISSUE-capture-race.md`).
#[test]
fn default_path_ranks_never_part_after_a_failed_capture() {
    for i in 0..300 {
        let rank = i % 4;
        for bad in [1, 2, 4] {
            let (ends, abort) = run(0, false, 0, &[(rank, bad)], &[8, 8]);
            assert!(abort && !ends[0].captured.contains(&bad));
        }
        let (ends, abort) = run(0, false, 0, &[(rank, 8)], &[8, 8, 1]);
        assert!(abort);
        assert_eq!(ends[0].captured, [1, 2, 4]);
        assert_eq!(ends[0].tried, [1, 2, 4, 8], "tried once");
    }
}

/// Local copies on, 500 times: a twin that fails at once, at load and on first use, while rank 3 is still about to read
/// the flag of the base graph. Without the barrier in `twin_in_lockstep` the first of these runs hangs.
#[test]
fn ranks_never_part_when_a_local_copy_twin_fails_at_once() {
    let (ends, abort) = run_with(0, false, 0, &[], &[8, 8], true);
    assert!(!abort);
    assert_eq!(ends[0].tried, [1, C | 1, 2, C | 2, 4, C | 4, 8, C | 8]);
    for i in 0..500 {
        let rank = i % 4;
        let (ends, abort) = run_with(0, false, 0, &[(rank, C | 2)], &[8, 8], true);
        assert!(abort);
        assert_eq!(ends[0].captured, [1], "2 counts only with its twin");
        assert_eq!(ends[0].tried, [1, C | 1, 2, C | 2]);
        let (ends, abort) = run_with(0, false, 0, &[(rank, C | 8)], &[8, 8, 1], true);
        assert!(abort);
        assert_eq!(ends[0].captured, [1, 2, 4]);
        assert_eq!(ends[0].tried[6..], [8, C | 8], "tried once");
    }
}

#[test]
fn soft_a_failed_long_capture_costs_the_long_set_only() {
    for (rank, bad) in [(0, L + 1), (3, L + 2), (1, L + 4)] {
        // Long steps come first and again later: none of them may be tried once the set is given up.
        let (ends, abort) = run(
            LONG_KV,
            true,
            0,
            &[(rank, bad)],
            &[L + 8, L + 1, 8, L + 4, 8],
        );
        assert!(!abort);
        for k in [1, 2, 4, 8] {
            assert!(ends[0].captured.contains(&k), "key {k} after {bad:#x}");
        }
        assert_eq!(ends[0].tried.last(), Some(&8));
        assert_eq!(ends[0].tried.iter().filter(|k| **k == 8).count(), 1);
        assert!(BUCKETS.iter().all(|b| ends[0].failed.contains(&(L + b))));
        assert!(!ends[0].captured.contains(&bad));
    }
}

#[test]
fn soft_covers_a_long_capture_that_fails_on_first_use() {
    let (ends, abort) = run(LONG_KV, true, 0, &[(1, L + 8)], &[L + 8, 8, L + 8]);
    assert!(!abort);
    // Long graphs of the load stay usable, the 8-row long one is tried once.
    assert_eq!(ends[0].captured, [1, 2, 4, 8, L + 1, L + 2, L + 4]);
    assert_eq!(ends[0].tried, [1, 2, 4, L + 1, L + 2, L + 4, L + 8, 8]);
    let (ends, abort) = run(LONG_KV, false, 0, &[(1, L + 8)], &[L + 8, 8]);
    assert!(
        abort && !ends[0].captured.contains(&8),
        "off: blocked as before"
    );
}

#[test]
fn soft_a_failed_short_capture_still_blocks_everything() {
    let (ends, abort) = run(LONG_KV, true, 0, &[(0, 2)], &[8, L + 1]);
    assert!(abort);
    assert_eq!(ends[0].captured, [1]);
    assert_eq!(ends[0].tried, [1, 2]);
}

#[test]
fn boot_rows_adds_the_larger_graphs_last() {
    let all = [1, 2, 4, 8, 16, 32, 64];
    assert_eq!(boot_keys(&all, 64, 0, 0), [1, 2, 4]);
    assert_eq!(
        boot_keys(&all, 64, LONG_KV, 0),
        boot_graph_keys(vec![1, 2, 4], LONG_KV)
    );
    assert_eq!(boot_keys(&all, 64, 0, 8), [1, 2, 4, 8]);
    assert_eq!(
        boot_keys(&all, 64, 0, 7),
        [1, 2, 4],
        "a size-8 graph needs 8"
    );
    assert_eq!(
        boot_keys(&all, 64, LONG_KV, 16),
        [1, 2, 4, L + 1, L + 2, L + 4, 8, 16, L + 8, L + 16]
    );
    assert_eq!(
        boot_keys(&BUCKETS, 4, LONG_KV, 64),
        boot_graph_keys(vec![1, 2, 4], LONG_KV),
        "never above the batch limit"
    );
    assert!(boot_keys(&[], 8, LONG_KV, 8).is_empty());
}

#[test]
fn boot_rows_leaves_nothing_for_the_first_step() {
    let (ends, abort) = run(LONG_KV, false, 8, &[], &[8, L + 8, 1, L + 4]);
    assert!(!abort);
    assert_eq!(
        ends[0].tried,
        [1, 2, 4, L + 1, L + 2, L + 4, 8, L + 8],
        "no capture after the load"
    );
    assert_eq!(ends[0].short, [1, 2, 4, 8]);
}

#[test]
fn boot_rows_failure_keeps_the_graphs_of_today() {
    let (ends, _) = run(LONG_KV, false, 8, &[(3, 8)], &[8, L + 8]);
    assert_eq!(ends[0].captured, [1, 2, 4, L + 1, L + 2, L + 4]);
    assert_eq!(ends[0].tried.last(), Some(&8), "no second try");
    // Both switches: a long failure does not stop the 8-row short graph at load.
    let (ends, abort) = run(LONG_KV, true, 8, &[(3, L + 1)], &[8, L + 8]);
    assert!(!abort);
    assert_eq!(ends[0].short, [1, 2, 4, 8]);
    assert_eq!(ends[0].tried, [1, 2, 4, L + 1, 8]);
}

#[test]
fn exact_sizes_are_captured_at_load_without_boot_rows() {
    let with5 = [1, 2, 4, 5, 8];
    assert_eq!(boot_keys(&with5, 8, 0, 0), [1, 2, 4, 5]);
    assert_eq!(
        boot_keys(&with5, 8, LONG_KV, 0),
        [1, 2, 4, L + 1, L + 2, L + 4, 5, L + 5],
        "a failure at 5 rows costs none of the graphs captured today"
    );
    assert_eq!(boot_keys(&with5, 8, 0, 8), [1, 2, 4, 5, 8]);
    assert_eq!(boot_keys(&[1, 2, 3, 4, 5], 5, 0, 0), [1, 2, 4, 3, 5]);
}

#[test]
fn five_chats_use_the_five_row_graph() {
    let sizes = [1, 2, 4, 5, 8];
    let kv = onecat_models::GraphKvLimits {
        short: 16_384,
        long: LONG_KV,
        ..Default::default()
    };
    for (chats, rows) in [(1, 1), (2, 2), (3, 4), (4, 4), (5, 5), (6, 8), (8, 8)] {
        assert_eq!(kv.pick(&sizes, chats, 16_384), Some(rows));
        assert_eq!(kv.pick(&sizes, chats, 16_385), Some(L + rows));
    }
    // Every set names its row count: the engine reads it from the plain key, the local copies from the low 16 bits.
    for key in [5, L + 5] {
        assert_eq!(onecat_models::key_bucket(key), 5);
        assert_eq!((C | key) % 0x10000, 5);
    }
}

/// W28: the mid tiers come after W22's short and long set in each group of row counts; none = `boot_keys`.
#[test]
fn boot_keys_with_mid_tiers_keep_w22s_order_first() {
    use onecat_models::{GraphKvLimits, mid_graph_key};
    let all = [1, 2, 4, 8, 16];
    let no_mid = GraphKvLimits {
        short: 16_384,
        long: 1_048_576,
        ..Default::default()
    };
    for rows in [0, 8, 16] {
        assert_eq!(
            boot_keys_tiers(&all, 64, no_mid, rows),
            boot_keys(&all, 64, 1_048_576, rows)
        );
    }
    let two = GraphKvLimits {
        mid: [65_536, 262_144],
        ..no_mid
    };
    let (m0, m1) = (|b| mid_graph_key(0, b), |b| mid_graph_key(1, b));
    assert_eq!(
        boot_keys_tiers(&all, 64, two, 0),
        [
            1,
            2,
            4,
            L + 1,
            L + 2,
            L + 4,
            m0(1),
            m0(2),
            m0(4),
            m1(1),
            m1(2),
            m1(4)
        ]
    );
    assert_eq!(
        boot_keys_tiers(&all, 64, two, 8)[12..],
        [8, L + 8, m0(8), m1(8)]
    );
    // A mid length at or above the long one, or at or below the short one, is no tier.
    for bad in [[1_048_576, 0], [16_384, 0], [0, 2_000_000]] {
        let lim = GraphKvLimits { mid: bad, ..no_mid };
        assert_eq!(
            boot_keys_tiers(&all, 64, lim, 0),
            boot_keys(&all, 64, 1_048_576, 0),
            "{bad:?}"
        );
    }
    // No long set: no mid set either.
    let off = GraphKvLimits { long: 0, ..two };
    assert_eq!(boot_keys_tiers(&all, 64, off, 0), [1, 2, 4]);
}
