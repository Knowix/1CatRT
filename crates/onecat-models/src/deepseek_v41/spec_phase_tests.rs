use std::time::{Duration, Instant};

use super::*;

const ROUND: [Phase; ROUND_PHASES] = [
    Phase::HostPre,
    Phase::Draft,
    Phase::HostMid,
    Phase::VerifyFwd,
    Phase::Finish,
];

#[test]
fn parse_is_off_by_default_and_strict() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!PhaseTimer::parse(v).unwrap().on(), "{v:?}");
    }
    for v in [Some("1"), Some("on")] {
        assert!(PhaseTimer::parse(v).unwrap().on(), "{v:?}");
    }
    assert!(PhaseTimer::parse(Some("2")).is_err());
}

#[test]
fn off_timer_records_nothing() {
    let mut t = PhaseTimer::parse(None).unwrap();
    t.start();
    t.mark(Phase::Draft, true);
    t.end_round(true);
    t.sync_start();
    t.sync_end();
    t.no_gap();
    t.start();
    assert_eq!(t, PhaseTimer::default());
    assert_eq!(t.summary(), "no timed rounds");
}

#[test]
fn on_timer_counts_rounds_per_kind() {
    let mut t = PhaseTimer::parse(Some("1")).unwrap();
    for graph in [true, true, false] {
        t.start();
        for p in ROUND {
            t.mark(p, graph);
        }
        t.end_round(graph);
    }
    assert_eq!((t.rounds(true), t.rounds(false)), (2, 1));
    // A mark without a start (failed round) adds nothing and is not counted.
    t.mark(Phase::Draft, true);
    t.end_round(true);
    assert_eq!(t.rounds(true), 2);
}

#[test]
fn means_and_summary_match_the_sums() {
    let mut t = PhaseTimer::parse(Some("1")).unwrap();
    let spans = [1.0, 4.6, 1.5, 64.0, 0.9];
    for _ in 0..2 {
        t.start();
        for (p, ms) in ROUND.into_iter().zip(spans) {
            t.add_ms(p, true, ms);
        }
        t.end_round(true);
    }
    let means = t.means_ms(true);
    assert_eq!(means[..ROUND_PHASES], spans);
    assert_eq!(t.means_ms(false), [0.0; NUM_PHASES]);
    // Two back-to-back rounds leave one (tiny) gap behind the first.
    assert_eq!(t.count(Phase::Gap, true), 1);
    let s = t.summary();
    assert!(
        s.starts_with(
            "graph rounds=2 host_pre=1.000 draft=4.600 host_mid=1.500 verify_fwd=64.000 \
             finish=0.900 total=72.000 sync=0.000 gap="
        ),
        "{s}"
    );
    assert!(s.ends_with(" syncs=0 gaps=1"), "{s}");
}

#[test]
fn gap_is_the_time_between_rounds_minus_the_sync() {
    let mut t = PhaseTimer::parse(Some("1")).unwrap();
    let t0 = Instant::now();
    t.start_at(t0);
    t.end_round(true);
    // A 3 ms sync, then the next round starts 10 ms after the first one ended.
    t.add_ms(Phase::Sync, true, 3.0);
    t.sync_since_ms = 3.0;
    t.start_at(t0 + Duration::from_millis(10));
    let m = t.means_ms(true);
    assert!((m[Phase::Gap as usize] - 7.0).abs() < 1e-9, "{m:?}");
    assert_eq!(m[Phase::Sync as usize], 3.0);
    assert_eq!(
        (t.count(Phase::Sync, true), t.count(Phase::Gap, true)),
        (1, 1)
    );
}

#[test]
fn a_normal_step_drops_the_gap() {
    let mut t = PhaseTimer::parse(Some("1")).unwrap();
    let t0 = Instant::now();
    t.start_at(t0);
    t.end_round(false);
    t.no_gap();
    t.start_at(t0 + Duration::from_secs(2));
    assert_eq!(t.count(Phase::Gap, false), 0);
}

#[test]
fn sync_spans_follow_their_round_and_need_one() {
    let mut t = PhaseTimer::parse(Some("1")).unwrap();
    // Before any round: dropped.
    t.sync_start();
    t.sync_end();
    assert_eq!(t.count(Phase::Sync, true) + t.count(Phase::Sync, false), 0);
    t.start();
    t.end_round(false);
    t.sync_start();
    t.sync_end();
    assert_eq!(t.count(Phase::Sync, false), 1);
    assert!(t.sync_since_ms >= 0.0);
    t.start();
    assert_eq!(t.count(Phase::Gap, false), 1);
    assert_eq!(t.sync_since_ms, 0.0);
}
