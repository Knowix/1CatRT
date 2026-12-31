// SPDX-License-Identifier: Apache-2.0
// W28: `ONECAT_PREFIX_POINTS_DYNAMIC` (prefix.rs `checkpoint_docs`). CPU only.

use onecat_kv::SparseCheckpointPolicy;

use super::prefill_order::parse_on_off;
use super::prefix::{
    DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, checkpoint_docs,
    plan_multiscale_boundaries_with_roles,
};

/// The rule of 8dcf42fa4, copied verbatim, as the reference for the switch's off state.
fn docs_8dcf42fa4(cap: usize, max_concurrency: usize, observed_docs: usize) -> usize {
    let floor_docs = max_concurrency.max(4);
    if cap >= floor_docs.saturating_mul(2) && max_concurrency <= 8 {
        floor_docs
    } else if cap >= 8 {
        observed_docs.clamp(4, floor_docs)
    } else {
        observed_docs.clamp(1, cap.max(1))
    }
}

fn policy() -> SparseCheckpointPolicy {
    SparseCheckpointPolicy::sparse_default()
        .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS)
}

/// Periodic restore points of one fresh prompt (nothing cached), as the scheduler plans them.
fn periodic(prompt: usize, cap: usize, docs: usize) -> Vec<usize> {
    plan_multiscale_boundaries_with_roles(prompt, 16, 0, &[], policy(), cap, docs).1
}

#[test]
fn off_is_the_rule_of_8dcf42fa4_everywhere() {
    for cap in [0, 1, 2, 7, 8, 9, 16, 19, 32, 42, 64, 128] {
        for conc in [1, 2, 4, 5, 8, 9, 16] {
            for seen in 0..40 {
                assert_eq!(
                    checkpoint_docs(cap, conc, seen, false),
                    docs_8dcf42fa4(cap, conc, seen),
                    "cap {cap} conc {conc} seen {seen}"
                );
            }
        }
    }
}

#[test]
fn on_never_shares_by_more_chats_than_today_and_counts_at_least_one() {
    for cap in [8, 9, 16, 19, 32, 42, 64, 128] {
        for conc in [1, 2, 4, 5, 8, 9, 16] {
            for seen in 0..40 {
                let on = checkpoint_docs(cap, conc, seen, true);
                assert!(
                    on >= 1 && on <= docs_8dcf42fa4(cap, conc, seen),
                    "cap {cap} conc {conc} seen {seen}: {on}"
                );
            }
        }
    }
    // Fewer than 8 slots: the switch changes nothing (today's rule already counts the chats there).
    for cap in 0..8 {
        for seen in 0..12 {
            assert_eq!(
                checkpoint_docs(cap, 5, seen, true),
                docs_8dcf42fa4(cap, 5, seen)
            );
        }
    }
}

#[test]
fn env_t_five_chats_keep_six_points_one_or_two_chats_get_more() {
    // env-T: 32 slots, MAX_CONC 5.
    assert_eq!(checkpoint_docs(32, 5, 5, false), 5);
    assert_eq!(
        checkpoint_docs(32, 5, 1, false),
        5,
        "today a lone chat is planned as one of five"
    );
    for seen in 5..12 {
        assert_eq!(
            checkpoint_docs(32, 5, seen, true),
            5,
            "five or more chats: today's rule"
        );
    }
    assert_eq!(checkpoint_docs(32, 5, 1, true), 1);
    assert_eq!(checkpoint_docs(32, 5, 2, true), 2);
    assert_eq!(checkpoint_docs(32, 5, 3, true), 3);
}

#[test]
fn one_chat_of_1m_gets_points_65k_apart_instead_of_262k() {
    let today = periodic(1_040_385, 32, 5);
    assert_eq!(today.len(), 5);
    assert_eq!(&today[..3], &[262_144, 524_288, 786_432]);
    let alone = periodic(1_040_385, 32, 1);
    assert_eq!(
        alone.len(),
        15,
        "16 slots per prompt at most (MAX_CHECKPOINT_SLOTS_PER_PROMPT), one is the end"
    );
    assert_eq!(alone[0], 65_536);
    assert!(alone.windows(2).all(|w| w[1] - w[0] <= 65_536), "{alone:?}");
    // Every point of today's plan that a 1M chat would restore from first is still a point.
    for p in [262_144, 524_288, 786_432] {
        assert!(alone.contains(&p));
    }
}

#[test]
fn two_chats_of_850k_keep_a_point_at_655k() {
    // c9 of sim/ctx1m_sim.rs: two 850K chats above the pool; a chat's tail is cut to ~708K.
    let today = periodic(850_001, 32, 5);
    let best_today = today
        .iter()
        .copied()
        .filter(|&p| p <= 708_000)
        .max()
        .unwrap();
    assert_eq!(best_today, 524_288);
    for seen in [2, 3] {
        let on = periodic(850_001, 32, checkpoint_docs(32, 5, seen, true));
        let best = on.iter().copied().filter(|&p| p <= 708_000).max().unwrap();
        assert_eq!(best, 655_360, "{seen} chats: {on:?}");
    }
}

#[test]
fn points_stay_on_the_8192_grid() {
    for docs in 1..=5 {
        for prompt in [20_001, 131_073, 262_145, 524_289, 850_001, 1_040_385] {
            for p in periodic(prompt, 32, docs) {
                assert_eq!(p % 8_192, 0, "prompt {prompt} docs {docs}: {p}");
            }
        }
    }
}

#[test]
fn switch_parses_like_the_other_prefill_switches() {
    let n = "ONECAT_PREFIX_POINTS_DYNAMIC";
    assert_eq!(parse_on_off(n, None), Ok(0));
    assert_eq!(parse_on_off(n, Some("")), Ok(0));
    assert_eq!(parse_on_off(n, Some("0")), Ok(0));
    assert_eq!(parse_on_off(n, Some(" 1 ")), Ok(1));
    assert!(parse_on_off(n, Some("2")).is_err());
    assert!(parse_on_off(n, Some("on")).is_err());
}
