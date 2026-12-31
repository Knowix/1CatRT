// SPDX-License-Identifier: Apache-2.0
// W30 `ONECAT_DSV41_SPEC_MULTI`: CPU tests of spec_multi.rs and the pieces it touches.

use super::*;
use crate::deepseek_v41::spec::{Dsv41Spec, ENV_SPEC_DSPARK_ALLOW};
use crate::deepseek_v41::spec_solo::{ENV_SPEC_SOLO, step_commits_ctx, step_commits_ctx_multi};
use crate::deepseek_v41::spec_window::{SpecWindow, WindowConfig, WindowPolicy};

fn cfg(mode: &str) -> SpecConfig {
    SpecConfig::parse(|k| match k {
        "ONECAT_DSV41_SPEC" => Some(mode.to_string()),
        "ONECAT_DSV41_SPEC_K" => Some("4".to_string()),
        _ => None,
    })
    .unwrap()
}

const WIN: WindowConfig = WindowConfig {
    conf: true,
    policy: WindowPolicy::Prob(0.8),
    min_w: 1,
};

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
fn parse_values() {
    for off in [None, Some(""), Some("0"), Some("off"), Some(" 1 ")] {
        assert_eq!(parse_spec_multi(off).unwrap(), 1, "{off:?}");
    }
    assert_eq!(parse_spec_multi(Some("2")).unwrap(), 2);
    assert_eq!(parse_spec_multi(Some(" 3")).unwrap(), 3);
    assert_eq!(parse_spec_multi(Some("4")).unwrap(), 4);
    assert_eq!(MULTI_MAX_WRITERS * 2, MULTI_MAX_ROWS);
    for bad in ["5", "8", "on", "two", "-1", "2.0"] {
        assert!(parse_spec_multi(Some(bad)).is_err(), "{bad}");
    }
}

#[test]
fn switch_needs_and_refusals() {
    let lean = Some(SoloMode::Lean);
    let on = env(&[(ENV_SPEC_MULTI, "3")]);
    let off = env(&[]);
    let d = cfg("dspark");
    assert_eq!(
        spec_multi_for(&d, lean, &WIN, true, 3, &off).unwrap(),
        SpecMulti::OFF
    );
    // Off never asks for anything.
    assert_eq!(
        spec_multi_for(&cfg("ngram"), None, &WindowConfig::OFF, false, 1, &off).unwrap(),
        SpecMulti::OFF
    );
    assert_eq!(
        spec_multi_for(&d, lean, &WIN, true, 3, &on).unwrap(),
        SpecMulti { writers: 3 }
    );
    assert_eq!(
        spec_multi_for(&d, Some(SoloMode::Ring), &WIN, true, 5, &on)
            .unwrap()
            .writers,
        3
    );
    assert!(spec_multi_for(&cfg("ngram"), lean, &WIN, true, 3, &on).is_err());
    assert!(
        spec_multi_for(&d, None, &WIN, true, 3, &on).is_err(),
        "solo"
    );
    assert!(
        spec_multi_for(&d, lean, &WIN, false, 3, &on).is_err(),
        "graphs"
    );
    assert!(
        spec_multi_for(&d, lean, &WindowConfig::OFF, true, 3, &on).is_err(),
        "window"
    );
    assert!(
        spec_multi_for(&d, lean, &WIN, true, 2, &on).is_err(),
        "slots"
    );
    let lend = env(&[(ENV_SPEC_MULTI, "2"), ("ONECAT_DSV41_SPEC_LEND", "on")]);
    assert!(
        spec_multi_for(&d, lean, &WIN, true, 3, &lend).is_err(),
        "loan"
    );
    let lend_off = env(&[(ENV_SPEC_MULTI, "2"), ("ONECAT_DSV41_SPEC_LEND", "off")]);
    assert_eq!(
        spec_multi_for(&d, lean, &WIN, true, 3, &lend_off)
            .unwrap()
            .writers,
        2
    );
    assert!(spec_multi_for(&d, lean, &WIN, true, 3, env(&[(ENV_SPEC_MULTI, "9")])).is_err());
}

/// CP-81 F-1: the window minimum must leave a width that fits 8 verify rows for every shared round size.
#[test]
fn window_minimum_must_fit_eight_rows() {
    let lean = Some(SoloMode::Lean);
    let d = cfg("dspark");
    let two = env(&[(ENV_SPEC_MULTI, "2")]);
    let three = env(&[(ENV_SPEC_MULTI, "3")]);
    for (min_w, ok2, ok3) in [
        (1, true, true),
        (2, true, false),
        (3, true, false),
        (4, false, false),
    ] {
        let w = WindowConfig { min_w, ..WIN };
        assert_eq!(
            spec_multi_for(&d, lean, &w, true, 3, &two).is_ok(),
            ok2,
            "2 writers, min {min_w}"
        );
        let r = spec_multi_for(&d, lean, &w, true, 3, &three);
        assert_eq!(r.is_ok(), ok3, "3 writers, min {min_w}");
        if let Err(e) = r {
            assert!(
                e.to_string().contains("ONECAT_DSV41_SPEC_WINDOW_MIN"),
                "{e}"
            );
        }
    }
}

#[test]
fn drafting_off_refuses_a_set_switch() {
    let off = cfg("off");
    assert!(multi_set_without_spec(&off, env(&[(ENV_SPEC_MULTI, "2")])).is_err());
    assert!(multi_set_without_spec(&off, env(&[(ENV_SPEC_MULTI, "x")])).is_err());
    assert!(multi_set_without_spec(&off, env(&[(ENV_SPEC_MULTI, "off")])).is_ok());
    assert!(multi_set_without_spec(&off, env(&[])).is_ok());
    assert!(multi_set_without_spec(&cfg("dspark"), env(&[(ENV_SPEC_MULTI, "3")])).is_ok());
    let build = |e| Dsv41Spec::build_with(off.clone(), 0, 3, 32, true, false, e);
    assert!(build(env(&[(ENV_SPEC_MULTI, "2")])).is_err());
    assert!(build(env(&[(ENV_SPEC_MULTI, "1")])).unwrap().is_none());
}

#[test]
fn spec_state_carries_the_switch() {
    const BASE: [(&str, &str); 4] = [
        (ENV_SPEC_DSPARK_ALLOW, "1"),
        (ENV_SPEC_SOLO, "lean"),
        ("ONECAT_DSV41_SPEC_GRAPHS", "1"),
        ("ONECAT_DSV41_SPEC_WINDOW", "p:0.8"),
    ];
    let build = |multi: &'static str, max_batch: usize| {
        let get = move |k: &str| {
            if k == ENV_SPEC_MULTI {
                return Some(multi.to_string());
            }
            BASE.iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        };
        Dsv41Spec::build_with(cfg("dspark"), 0, max_batch, 32, true, true, get).map(|s| s.unwrap())
    };
    let off = build("off", 3).unwrap();
    assert_eq!(
        (off.multi, off.window.multi, off.cut_w1),
        (SpecMulti::OFF, 1, None)
    );
    let on = build("3", 3).unwrap();
    assert_eq!((on.multi.writers, on.window.multi), (3, 3));
    assert!(build("3", 2).is_err(), "MAX_CONC 2 < 3 writers");
    assert_eq!(build("4", 5).unwrap().window.multi, 4);
    assert!(build("4", 3).is_err(), "MAX_CONC 3 < 4 writers");
    assert!(build("5", 5).is_err(), "5 chats need 10 rows");
}

#[test]
fn right_share_bins() {
    assert_eq!(right_share(0.0, true), 0.125);
    assert_eq!(right_share(0.29, false), 0.125);
    assert_eq!(right_share(0.3, true), 0.25);
    assert_eq!(right_share(0.85, true), 0.627);
    assert_eq!(right_share(0.85, false), 0.612);
    assert_eq!(right_share(0.9995, true), 0.999);
    assert_eq!(right_share(1.0, false), 0.999);
    assert_eq!(right_share(f32::NAN, true), 0.125);
    // Monotone enough: the top bins are the best.
    assert!(right_share(0.996, true) > right_share(0.95, true));
}

#[test]
fn common_width_prefers_wide_rounds_on_sure_drafts() {
    let all = |_| true;
    let sure = vec![1.0f32; 3 * 4];
    // 2 chats: w = 3 is 8 rows, the widest that fits.
    assert_eq!(common_width(&sure[..8], 2, 4, 1, all), Some(3));
    // 3 chats: only w = 1 fits in 8 rows (w = 2 would be 9).
    assert_eq!(common_width(&sure, 3, 4, 1, all), Some(1));
    // 4 chats: one draft each fills the 8 rows.
    assert_eq!(common_width(&[1.0f32; 16], 4, 4, 1, all), Some(1));
    // No round size allowed by the switch can leave the budget, whatever the drafts look like.
    for b in 2..=MULTI_MAX_WRITERS {
        for p in [0.1f32, 0.6, 1.0] {
            let w = common_width(&vec![p; b * 4], b, 4, 1, all).unwrap();
            assert!(b * (w + 1) <= MULTI_MAX_ROWS, "{b} chats, width {w}");
        }
    }
    // A width without a graph is never picked.
    assert_eq!(common_width(&sure[..8], 2, 4, 1, |w| w != 3), Some(2));
    assert_eq!(common_width(&sure[..8], 2, 4, 1, |_| false), None);
}

#[test]
fn common_width_stays_narrow_on_weak_drafts() {
    let weak = vec![0.1f32; 8];
    assert_eq!(common_width(&weak, 2, 4, 1, |_| true), Some(1));
    // WINDOW_MIN is respected.
    assert_eq!(common_width(&weak, 2, 4, 2, |_| true), Some(2));
    // One sure chat and one weak chat: the sure chat's tokens pay for the wide round (expected tokens per ms).
    let mut mixed = vec![1.0f32; 4];
    mixed.extend([0.1f32; 4]);
    assert_eq!(common_width(&mixed, 2, 4, 1, |_| true), Some(3));
    // Two middling chats: narrower.
    assert_eq!(common_width(&[0.6f32; 8], 2, 4, 1, |_| true), Some(1));
    assert_eq!(common_width(&[], 0, 4, 1, |_| true), None);
    assert_eq!(common_width(&weak, 2, 0, 1, |_| true), None);
    // Too few probabilities count as the lowest bin, never a panic.
    assert_eq!(common_width(&weak[..3], 2, 4, 1, |_| true), Some(1));
}

/// The ctx-commit rows of a sync before W30 (`dspark_commit_rows` at stride `k1`).
fn old_rows(phys: &[i32], acc: &[i32], base: &[i32], k1: usize) -> (Vec<i32>, Vec<i32>) {
    let (mut slots, mut pos) = (Vec::new(), Vec::new());
    for (i, &ph) in phys.iter().enumerate() {
        let a = acc.get(i).copied().unwrap_or(0);
        for j in 0..k1 as i32 {
            slots.push(if ph >= 0 && j <= a { ph } else { -1 });
            pos.push(base.get(i).copied().unwrap_or(0) + j);
        }
    }
    (slots, pos)
}

#[test]
fn commit_rows_at_k1_are_the_old_rows() {
    let phys = [4, -1, 0, 2];
    let acc = [0, 3, 4, 2];
    let base = [100, 7, 16_383, 0];
    for k1 in 1..=6 {
        assert_eq!(
            commit_rows(&phys, &acc, &base, k1),
            old_rows(&phys, &acc, &base, k1)
        );
    }
}

#[test]
fn commit_rows_follow_the_cut_verify_rows() {
    // 3 chats, cut to w = 1 (2 rows each): chat i's rows are verify rows 2i, 2i + 1.
    let (slots, pos) = commit_rows(&[5, -1, 7], &[1, 0, 0], &[10, 20, 30], 2);
    assert_eq!(slots, vec![5, 5, -1, -1, 7, -1]);
    assert_eq!(pos, vec![10, 11, 20, 21, 30, 31]);
    // At stride K + 1 = 5 the third chat's anchor would be row 10, past the 6 verified rows.
    let (old, _) = commit_rows(&[5, -1, 7], &[1, 0, 0], &[10, 20, 30], 5);
    assert_eq!(old.iter().position(|&s| s == 7), Some(10));
}

#[test]
fn window_pick_shares_a_width_only_when_on() {
    let sure = vec![1.0f32; 3 * 4];
    let mut off = SpecWindow::new(WIN, 0);
    // Off (today): rounds of 2+ chats verify all K drafts, whatever the window would cut.
    let weak = vec![0.5f32; 3 * 4];
    assert_eq!(off.pick(&weak[..8], 2, 4, true, |_| true), 4);
    assert_eq!(off.pick(&weak, 3, 4, true, |_| true), 4);
    assert_eq!(
        off.pick(&weak[..4], 1, 4, true, |_| true),
        1,
        "one chat cuts"
    );
    let mut on = SpecWindow::new(WIN, 0);
    on.multi = 3;
    assert_eq!(on.pick(&sure[..8], 2, 4, true, |_| true), 3);
    assert_eq!(on.pick(&sure, 3, 4, true, |_| true), 1);
    // Not greedy, or more chats than the switch: all K.
    assert_eq!(on.pick(&sure[..8], 2, 4, false, |_| true), 4);
    let five = vec![1.0f32; 4 * 4];
    assert_eq!(on.pick(&five, 4, 4, true, |_| true), 4);
    // No graph for the chosen width: all K.
    assert_eq!(on.pick(&sure[..8], 2, 4, true, |w| w == 4), 4);
    // One chat: W27's window rule, as before.
    let mut solo = SpecWindow::new(WIN, 0);
    let low = [1.0, 0.5, 1.0, 1.0];
    assert_eq!(
        on.pick(&low, 1, 4, true, |_| true),
        solo.pick(&low, 1, 4, true, |_| true)
    );
}

#[test]
fn lean_plain_steps_of_writers_keep_their_ctx() {
    let lean = Some(SoloMode::Lean);
    for rows in 0..=6 {
        for pure in [false, true] {
            for mode in [None, Some(SoloMode::Ring), lean] {
                assert_eq!(
                    step_commits_ctx(mode, pure, rows),
                    step_commits_ctx_multi(mode, pure, rows, 1),
                    "off = W27 ({mode:?}, {pure}, {rows})"
                );
            }
            assert!(step_commits_ctx_multi(None, pure, rows, 3));
        }
        assert_eq!(
            step_commits_ctx_multi(lean, true, rows, 3),
            rows <= 4,
            "3 rows ride bucket 4"
        );
        assert_eq!(step_commits_ctx_multi(lean, true, rows, 4), rows <= 4);
        assert_eq!(step_commits_ctx_multi(lean, true, rows, 2), rows <= 2);
        assert!(
            step_commits_ctx_multi(lean, false, rows, 3),
            "prompt steps always"
        );
    }
}

#[test]
fn engine_side_helpers() {
    let s = |multi| {
        Some(crate::SpecSolo {
            lean: true,
            max_kv: 16_384,
            multi,
        })
    };
    assert_eq!(crate::SpecSolo::draft_batch(None, 5), 5);
    assert_eq!(crate::SpecSolo::draft_batch(s(1), 5), 1);
    assert_eq!(crate::SpecSolo::draft_batch(s(3), 5), 3);
    assert_eq!(crate::SpecSolo::draft_batch(s(3), 2), 2);
    assert_eq!(crate::SpecSolo::multi_of(None), 1);
    assert_eq!(crate::SpecSolo::multi_of(s(0)), 1);
    let keep = crate::SpecSolo::keeps_verify_width;
    for b in 1..=5 {
        for w in 1..=4 {
            assert!(keep(None, b, w, 4) && keep(s(1), b, w, 4), "off keeps all");
        }
    }
    assert!(keep(s(3), 1, 3, 4), "solo rounds keep every width");
    assert!(keep(s(3), 2, 3, 4) && keep(s(3), 3, 1, 4));
    assert!(!keep(s(3), 3, 2, 4) && !keep(s(3), 3, 3, 4));
    assert!(keep(s(4), 4, 1, 4) && !keep(s(4), 4, 2, 4));
    assert!(
        keep(s(3), 3, 4, 4),
        "full K stays (the round's graph set needs it)"
    );
}
