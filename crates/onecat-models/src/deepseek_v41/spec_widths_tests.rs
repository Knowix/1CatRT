// SPDX-License-Identifier: Apache-2.0
// W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS`: CPU tests of spec_widths.rs and the pieces it touches.

use super::*;
use crate::deepseek_v41::spec::{SpecConfig, SpecMode};
use crate::deepseek_v41::spec_multi::{
    ENV_SPEC_MULTI, SpecMulti, commit_rows, multi_set_without_spec, spec_multi_for,
};
use crate::deepseek_v41::spec_solo::SoloMode;
use crate::deepseek_v41::spec_window::{
    WindowConfig, WindowPolicy, cut_drafts, cut_round, widen_outputs,
};
use crate::{
    LONG_VERIFY_MAX_TIERS, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, MtpRoundInput, SpecSolo,
    long_verify_graph_key, spec_graph_key,
};

fn round(b: usize, k: usize) -> MtpRoundInput {
    let k1 = k + 1;
    MtpRoundInput {
        num_seqs: b as i32,
        mtp_steps: k as i32,
        last_accepted_tokens: (0..b as i32).map(|s| 100 + s).collect(),
        base_kv_lens: (0..b as i32).map(|s| 40 + 10 * s).collect(),
        verify_slot_mapping: (0..(b * k1) as i32).map(|x| 500 + x).collect(),
        block_table: (0..(b * 4) as i32).collect(),
        max_blocks_per_seq: 4,
        max_kv_len: 64,
        state_slots: (0..b as i32).collect(),
        out_state_slots: (0..(b * k1) as i32).map(|x| 10 + x).collect(),
        mtp_seq_slots: (0..b as i32).collect(),
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
    }
}

fn drafts(b: usize, k: usize) -> Vec<i32> {
    (0..(b * k) as i32).map(|x| 1000 + x).collect()
}

fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
    move |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

#[test]
fn parse_is_off_by_default_and_strict() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!parse_spec_widths(v).unwrap(), "{v:?}");
    }
    assert!(parse_spec_widths(Some(" 1")).unwrap());
    for bad in ["2", "on", "yes", "-1"] {
        assert!(parse_spec_widths(Some(bad)).is_err(), "{bad}");
    }
}

#[test]
fn switch_needs_shared_rounds() {
    let cfg = SpecConfig::parse(|k| match k {
        "ONECAT_DSV41_SPEC" => Some("dspark".to_string()),
        "ONECAT_DSV41_SPEC_K" => Some("4".to_string()),
        _ => None,
    })
    .unwrap();
    assert_eq!(cfg.mode, SpecMode::Dspark);
    let win = WindowConfig {
        conf: true,
        policy: WindowPolicy::Prob(0.8),
        min_w: 1,
    };
    let lean = Some(SoloMode::Lean);
    let alone = env(&[(ENV_SPEC_MULTI_WIDTHS, "1")]);
    assert!(spec_multi_for(&cfg, lean, &win, true, 3, &alone).is_err());
    assert!(multi_set_without_spec(&cfg, &alone).is_err());
    let bad = env(&[(ENV_SPEC_MULTI, "3"), (ENV_SPEC_MULTI_WIDTHS, "yes")]);
    assert!(spec_multi_for(&cfg, lean, &win, true, 3, &bad).is_err());
    let on = env(&[(ENV_SPEC_MULTI, "3"), (ENV_SPEC_MULTI_WIDTHS, "1")]);
    assert_eq!(
        spec_multi_for(&cfg, lean, &win, true, 3, &on).unwrap(),
        SpecMulti {
            writers: 3,
            widths: true,
            pin: 0,
        }
    );
    let common = env(&[(ENV_SPEC_MULTI, "2")]);
    assert!(
        !spec_multi_for(&cfg, lean, &win, true, 3, &common)
            .unwrap()
            .widths
    );
    const { assert!(!SpecMulti::OFF.widths) };
}

#[test]
fn chooser_respects_the_row_limits() {
    let all = |_| true;
    for b in [0, 1, 4] {
        assert_eq!(chat_widths(&[0.99; 16], b, 4, all), None, "b {b}");
    }
    assert_eq!(chat_widths(&[0.99; 12], 3, 0, all), None);
    // Sure drafts everywhere: the widest round, 8 rows.
    for b in [2, 3] {
        let ws = chat_widths(&vec![0.9999; b * 4], b, 4, all).unwrap();
        assert_eq!(ws.iter().map(|w| w + 1).sum::<usize>(), 8, "{ws:?}");
        assert!(ws.iter().all(|&w| w <= 4));
    }
    // Hopeless drafts: the narrowest round there is, one draft in all (b + 1 rows).
    let ws = chat_widths(&[0.05; 12], 3, 4, all).unwrap();
    assert_eq!(ws.iter().sum::<usize>(), 1, "{ws:?}");
    // Only the 6-row graph exists.
    let ws = chat_widths(&[0.9999; 12], 3, 4, |r| r == 6).unwrap();
    assert_eq!(ws.iter().map(|w| w + 1).sum::<usize>(), 6);
    assert_eq!(chat_widths(&[0.9999; 12], 3, 4, |_| false), None);
}

#[test]
fn chooser_gives_the_drafts_to_the_sure_chat() {
    let mut conf = vec![0.05f32; 12];
    conf[4..8].fill(0.9999); // chat 1 sure, chats 0 and 2 hopeless
    let ws = chat_widths(&conf, 3, 4, |_| true).unwrap();
    assert_eq!((ws[0], ws[2]), (0, 0), "{ws:?}");
    assert!(ws[1] >= 3, "{ws:?}");
    // NaN probabilities count as the lowest bin, never panic.
    let ws = chat_widths(&[f32::NAN; 8], 2, 4, |_| true).unwrap();
    assert_eq!(ws.iter().sum::<usize>(), 1);
}

#[test]
fn chooser_maximises_the_modelled_rate() {
    // Brute force over every layout with the same model: the chooser's pick has the best rate.
    let conf = [
        0.95, 0.9, 0.6, 0.3, 0.999, 0.99, 0.98, 0.97, 0.7, 0.5, 0.2, 0.1,
    ];
    let ws = chat_widths(&conf, 3, 4, |_| true).unwrap();
    let rate = |ws: &[usize]| {
        let rows: usize = ws.iter().map(|w| w + 1).sum();
        let tok = 3.0
            + ws.iter()
                .enumerate()
                .map(|(s, &w)| expect_accepted(&conf[s * 4..s * 4 + 4], w))
                .sum::<f32>();
        tok / round_ms(3, rows).unwrap()
    };
    let best = rate(&ws);
    for a in 0..=4 {
        for b in 0..=4 {
            for c in 0..=4 {
                let rows = a + b + c + 3;
                if rows > 3 && rows <= 8 {
                    assert!(
                        rate(&[a, b, c]) <= best + 1e-6,
                        "{:?} beats {ws:?}",
                        [a, b, c]
                    );
                }
            }
        }
    }
    assert_eq!(round_ms(2, 2), None);
    assert_eq!(round_ms(3, 9), None);
    assert_eq!(round_ms(4, 6), None);
}

#[test]
fn ragged_step_with_equal_widths_is_the_cut_step() {
    let (b, k) = (3, 4);
    let r = round(b, k);
    let d = drafts(b, k);
    let phys = [7, 8, 9];
    for w in 1..=k {
        let cut = cut_round(&r, w).unwrap();
        let want = build_verify_step(&cut, &cut_drafts(&d, b, k, w), &phys).unwrap();
        let got = build_verify_step_ragged(&r, &d, &phys, &[w; 3]).unwrap();
        assert_eq!(got.token_ids, want.token_ids, "w {w}");
        assert_eq!(got.positions, want.positions);
        assert_eq!(got.slot_mapping, want.slot_mapping);
        assert_eq!(got.seq_lens, want.seq_lens);
        assert_eq!(got.query_start_loc, want.query_start_loc);
        assert_eq!(
            (got.num_tokens, got.max_q_len, got.num_seqs),
            (want.num_tokens, want.max_q_len, want.num_seqs)
        );
        assert_eq!(got.max_kv_len, want.max_kv_len);
        assert_eq!(got.logit_token_indices, want.logit_token_indices);
        assert_eq!(got.state_slots, want.state_slots);
        assert_eq!(got.block_table, want.block_table);
    }
}

#[test]
fn ragged_step_packs_each_chat_s_own_rows() {
    let (b, k) = (3, 4);
    let r = round(b, k);
    let d = drafts(b, k);
    let st = build_verify_step_ragged(&r, &d, &[7, 8, 9], &[2, 0, 3]).unwrap();
    assert_eq!(st.query_start_loc, vec![0, 3, 4, 8]);
    assert_eq!(
        st.token_ids,
        vec![100, 1000, 1001, 101, 102, 1008, 1009, 1010]
    );
    assert_eq!(st.positions, vec![40, 41, 42, 50, 60, 61, 62, 63]);
    assert_eq!(st.seq_lens, vec![43, 51, 64]);
    assert_eq!(
        st.slot_mapping,
        vec![500, 501, 502, 505, 510, 511, 512, 513]
    );
    assert_eq!((st.num_tokens, st.max_q_len), (8, 4));
    assert_eq!(st.logit_token_indices, (0..8).collect::<Vec<i32>>());
    crate::blocks::step_io_ragged::check_row_starts(&st.query_start_loc, 3, 8).unwrap();
    assert!(build_verify_step_ragged(&r, &d, &[7, 8, 9], &[2, 0]).is_err());
    assert!(build_verify_step_ragged(&r, &d, &[7, 8, 9], &[5, 0, 0]).is_err());
}

#[test]
fn ragged_widen_matches_the_cut_widen_and_pads_each_chat() {
    let (b, k) = (2, 4);
    let d = drafts(b, k);
    for w in 1..=k {
        let verify: Vec<i32> = (0..(b * (w + 1)) as i32).collect();
        assert_eq!(
            widen_outputs_ragged(&d, &verify, &[w, w], k).unwrap(),
            widen_outputs(&d, &verify, b, w, k).unwrap(),
            "w {w}"
        );
    }
    let (dd, vv) = widen_outputs_ragged(&d, &[1, 2, 3, 4], &[0, 2], k).unwrap();
    let p = DRAFT_PAD;
    assert_eq!(dd, vec![p, p, p, p, 1004, 1005, p, p]);
    let q = VERIFY_PAD;
    assert_eq!(vv, vec![1, q, q, q, q, 2, 3, 4, q, q]);
    assert!(widen_outputs_ragged(&d, &[1, 2, 3], &[0, 2], k).is_err());
}

#[test]
fn ragged_commit_rows_match_the_stride_rows() {
    let phys = [3, -1, 5];
    let acc = [1, 0, 2];
    let base = [100, 50, 70];
    for w1 in 1..=5 {
        assert_eq!(
            commit_rows_ragged(&phys, &acc, &base, &[w1; 3]),
            commit_rows(&phys, &acc, &base, w1)
        );
    }
    let (s, p) = commit_rows_ragged(&phys, &acc, &base, &[2, 1, 4]);
    assert_eq!(s, vec![3, 3, -1, 5, 5, 5, -1]);
    assert_eq!(p, vec![100, 101, 50, 70, 71, 72, 73]);
}

#[test]
fn cut_sets_the_sync_layout() {
    let mut c = SpecCommit {
        phys: vec![1, 2],
        accept_idx: vec![0, 1],
        base_pos: vec![10, 20],
        k1: 5,
        row_stride: 9,
        chat_rows: vec![9],
    };
    apply_cut(&mut c, None).unwrap();
    assert_eq!((c.row_stride, c.chat_rows.clone()), (5, vec![]));
    apply_cut(&mut c, Some(CutRows::Stride(3))).unwrap();
    assert_eq!((c.row_stride, c.chat_rows.clone()), (3, vec![]));
    apply_cut(&mut c, Some(CutRows::PerChat(vec![1, 4]))).unwrap();
    assert_eq!((c.row_stride, c.chat_rows.clone()), (5, vec![1, 4]));
    // CP-89 P-1: a layout of another round size, or with an impossible row count, stops the sync.
    let e = apply_cut(&mut c, Some(CutRows::PerChat(vec![1, 4, 2]))).unwrap_err();
    assert!(e.to_string().contains("of another round"), "{e}");
    assert!(apply_cut(&mut c, Some(CutRows::PerChat(vec![0, 4]))).is_err());
    assert!(apply_cut(&mut c, Some(CutRows::PerChat(vec![6, 4]))).is_err());
    assert!(apply_cut(&mut c, Some(CutRows::Stride(0))).is_err());
    assert!(apply_cut(&mut c, Some(CutRows::Stride(6))).is_err());
}

#[test]
fn round_pay_is_the_table_s_rate_over_the_plain_step_s() {
    // CP-89 P-2: 3 chats, 8 rows, 5 drafts right: 8 tokens in 54.6 ms against 3 in 28.6 ms.
    let p = round_pay(3, 8, 5).unwrap();
    assert!((p - (8.0 / 54.6) / (3.0 / 28.6)).abs() < 1e-6, "{p}");
    // Break-even needs more right drafts the wider the round is.
    assert!(round_pay(3, 4, 0).unwrap() < 1.0 && round_pay(3, 4, 1).unwrap() > 1.0);
    assert!(round_pay(3, 8, 2).unwrap() < 1.0 && round_pay(3, 8, 3).unwrap() > 1.0);
    assert!(round_pay(2, 3, 0).unwrap() < 1.0 && round_pay(2, 3, 1).unwrap() > 1.0);
    assert!(round_pay(2, 8, 2).unwrap() < 1.0 && round_pay(2, 8, 3).unwrap() > 1.0);
    // Past the tables (a round that left the per-chat path): 15 rows of 3 chats cost 7 more rows.
    let wide = round_pay(3, 15, 0).unwrap();
    assert!(
        (wide - (3.0 / (54.6 + 7.0 * 4.175)) / (3.0 / 28.6)).abs() < 1e-6,
        "{wide}"
    );
    assert!(
        round_pay(3, 3, 0).is_some()
            && round_pay(1, 2, 1).is_none()
            && round_pay(4, 8, 1).is_none()
    );
}

#[test]
fn ragged_keys_and_capture_widths_collide_with_nothing() {
    assert_eq!(ragged_capture_rows(4), None);
    assert_eq!(ragged_capture_rows(crate::RAGGED_CAPTURE_WIDTH_BASE), None);
    assert_eq!(
        ragged_capture_rows(crate::RAGGED_CAPTURE_WIDTH_BASE + 7),
        Some(7)
    );
    let mut keys = std::collections::HashSet::new();
    for bucket in 1..=3 {
        for k in 1..=MAX_ROUND_K {
            for max_k in 1..=MAX_ROUND_K {
                keys.insert(spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, k, max_k));
            }
        }
    }
    let plain: Vec<u64> = keys.iter().copied().collect();
    for &key in &plain {
        for t in 0..LONG_VERIFY_MAX_TIERS {
            keys.insert(long_verify_graph_key(t, key));
        }
    }
    let before = keys.len();
    let mut n = 0;
    for bucket in 2..=3 {
        for rows in bucket + 1..=8 {
            let key = ragged_verify_graph_key(bucket, rows);
            assert!(keys.insert(key), "B={bucket} rows={rows}");
            for t in 0..LONG_VERIFY_MAX_TIERS {
                let long = long_verify_graph_key(t, key);
                assert!(long < MTP_SYNC_GRAPH_BASE);
                assert!(keys.insert(long), "B={bucket} rows={rows} tier {t}");
                assert_eq!(tier_key(Some(t), key), long);
            }
            n += 1 + LONG_VERIFY_MAX_TIERS;
        }
    }
    assert_eq!(keys.len(), before + n);
}

#[test]
fn engine_capture_lists_follow_the_switch() {
    let solo = |multi, widths| {
        Some(SpecSolo {
            lean: true,
            max_kv: 16_384,
            multi,
            widths,
            widths_pin: 0,
        })
    };
    assert!(SpecSolo::ragged_verify_rows(None, 2, 4).is_empty());
    assert!(SpecSolo::ragged_verify_rows(solo(3, false), 3, 4).is_empty());
    assert!(SpecSolo::ragged_verify_rows(solo(3, true), 1, 4).is_empty());
    assert_eq!(
        SpecSolo::ragged_verify_rows(solo(3, true), 2, 4),
        vec![3, 4, 5, 6, 7, 8]
    );
    assert_eq!(
        SpecSolo::ragged_verify_rows(solo(3, true), 3, 4),
        vec![4, 5, 6, 7, 8]
    );
    assert_eq!(
        SpecSolo::ragged_verify_rows(solo(3, true), 3, 1),
        vec![4, 5, 6]
    );
    assert!(SpecSolo::ragged_verify_rows(solo(2, true), 3, 4).is_empty());
    // Per-chat widths: buckets of 2+ chats keep only the full K of the uniform verify widths.
    for w in 1..=4 {
        assert_eq!(SpecSolo::keeps_verify_width(solo(3, true), 2, w, 4), w == 4);
        assert!(SpecSolo::keeps_verify_width(solo(3, true), 1, w, 4));
        assert_eq!(
            SpecSolo::keeps_verify_width(solo(3, false), 2, w, 4),
            w == 4 || 2 * (w + 1) <= 8
        );
    }
}

#[test]
fn stats_count_rows_and_chat_widths() {
    let mut s = WidthStats::default();
    assert_eq!(s.summary(), "");
    s.note(&[2, 0, 3], 8);
    s.note(&[1, 1], 4);
    assert_eq!(s.rounds, 2);
    assert_eq!((s.rows_hist[8], s.rows_hist[4]), (1, 1));
    assert_eq!(&s.chat_hist[..4], &[1, 2, 1, 1]);
    assert!(s.summary().contains("widths_rounds=2"));
    assert!(s.summary().contains("widths_fallback=0"));
    // CP-89 P-1: fall-backs show even when no per-chat round ran.
    let f = WidthStats {
        fallback: 3,
        ..WidthStats::default()
    };
    assert!(f.summary().contains("widths_rounds=0") && f.summary().contains("widths_fallback=3"));
}

fn dspark_cfg() -> (SpecConfig, WindowConfig) {
    let cfg = SpecConfig::parse(|k| match k {
        "ONECAT_DSV41_SPEC" => Some("dspark".to_string()),
        "ONECAT_DSV41_SPEC_K" => Some("4".to_string()),
        _ => None,
    })
    .unwrap();
    let win = WindowConfig {
        conf: true,
        policy: WindowPolicy::Prob(0.8),
        min_w: 1,
    };
    (cfg, win)
}

#[test]
fn test_pin_parses_strictly_and_needs_the_widths_switch() {
    for v in [None, Some(""), Some("0"), Some("off")] {
        assert_eq!(parse_widths_pin(v).unwrap(), 0, "{v:?}");
    }
    assert_eq!(parse_widths_pin(Some("today:1")).unwrap(), 1);
    assert_eq!(parse_widths_pin(Some("today:250")).unwrap(), 250);
    assert_eq!(
        parse_widths_pin(Some("today:100000")).unwrap(),
        WIDTHS_PIN_MAX
    );
    for v in [
        "1",
        "on",
        "today",
        "today:",
        "today:0",
        "today:00",
        "today:07",
        "today:100001",
        "today:1000000",
        "today: 5",
        " today:5",
        "today:5 ",
        "today:+5",
        "today:-5",
        "today:5x",
        "Today:5",
        "today=5",
        "today:5:5",
        "today:\u{ff11}",
        "pin:5",
    ] {
        let e = parse_widths_pin(Some(v)).unwrap_err();
        assert!(e.to_string().contains("test only"), "{v:?}: {e}");
    }
    let (cfg, win) = dspark_cfg();
    let lean = Some(SoloMode::Lean);
    // Without the widths switch the load stops, also with shared rounds off or drafting off.
    let alone = env(&[
        (ENV_SPEC_MULTI, "3"),
        (ENV_SPEC_MULTI_WIDTHS_PIN, "today:40"),
    ]);
    let e = spec_multi_for(&cfg, lean, &win, true, 3, &alone).unwrap_err();
    assert!(
        e.to_string()
            .contains("needs ONECAT_DSV41_SPEC_MULTI_WIDTHS=1"),
        "{e}"
    );
    assert!(multi_set_without_spec(&cfg, &alone).is_err());
    let only = env(&[(ENV_SPEC_MULTI_WIDTHS_PIN, "today:40")]);
    let off = SpecConfig::parse(|_| None).unwrap();
    assert!(multi_set_without_spec(&off, &only).is_err());
    assert!(spec_multi_for(&cfg, lean, &win, true, 3, &only).is_err());
    let bad = env(&[
        (ENV_SPEC_MULTI, "3"),
        (ENV_SPEC_MULTI_WIDTHS, "1"),
        (ENV_SPEC_MULTI_WIDTHS_PIN, "today:0"),
    ]);
    assert!(spec_multi_for(&cfg, lean, &win, true, 3, &bad).is_err());
    let on = env(&[
        (ENV_SPEC_MULTI, "3"),
        (ENV_SPEC_MULTI_WIDTHS, "1"),
        (ENV_SPEC_MULTI_WIDTHS_PIN, "today:40"),
    ]);
    assert_eq!(
        spec_multi_for(&cfg, lean, &win, true, 3, &on).unwrap(),
        SpecMulti {
            writers: 3,
            widths: true,
            pin: 40,
        }
    );
    // Unset: 0, as before.
    let free = env(&[(ENV_SPEC_MULTI, "3"), (ENV_SPEC_MULTI_WIDTHS, "1")]);
    assert_eq!(
        spec_multi_for(&cfg, lean, &win, true, 3, &free)
            .unwrap()
            .pin,
        0
    );
    const { assert!(SpecMulti::OFF.pin == 0) };
}

#[test]
fn pinned_width_is_today_s_common_width() {
    // Today's load (widths unset) has, for 2+ chats, the full K and the window's narrower widths of at most 8 rows;
    // the pin must pick what today's common width picks, from the per-chat graphs of the same row counts.
    let k = 4;
    let today = [1usize, 2, 3];
    let solo = |widths| {
        Some(SpecSolo {
            lean: true,
            max_kv: 16_384,
            multi: 3,
            widths,
            widths_pin: 0,
        })
    };
    let mut x: u64 = 0x2545_f491_4f6c_dd1d;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 40) as f32 / (1u64 << 24) as f32
    };
    let mut seen = [[0u32; 5]; 4];
    for case in 0..20_000 {
        let b = 2 + case % 2;
        let conf: Vec<f32> = (0..b * k).map(|_| next()).collect();
        for missing in [None, Some(8usize), Some(6)] {
            let rows: Vec<usize> = SpecSolo::ragged_verify_rows(solo(true), b, k)
                .into_iter()
                .filter(|&r| Some(r) != missing)
                .collect();
            let uniform = |w: usize| {
                w == k
                    || (today.contains(&w)
                        && SpecSolo::keeps_verify_width(solo(false), b, w, k)
                        && Some(b * (w + 1)) != missing)
            };
            let want = crate::deepseek_v41::spec_multi::common_width(&conf, b, k, 1, uniform);
            let got = pinned_today_width(&conf, b, k, 1, &today, |r| rows.contains(&r));
            assert_eq!(got, want, "b {b} conf {conf:?} missing {missing:?}");
            if let Some(w) = got {
                assert!(b * (w + 1) <= 8 && rows.contains(&(b * (w + 1))));
                seen[b][w] += 1;
            }
        }
    }
    // Both chat counts and every narrow width of 2 chats were reached.
    assert!(
        seen[2][1] > 0 && seen[2][2] > 0 && seen[2][3] > 0 && seen[3][1] > 0,
        "{seen:?}"
    );
    // No narrower width today: today's round is the full K one.
    assert_eq!(pinned_today_width(&[0.9; 12], 3, 4, 1, &[], |_| true), None);
    assert_eq!(
        pinned_today_width(&[0.9; 8], 2, 4, 1, &[1, 2, 3], |_| false),
        None
    );
}

#[test]
fn stats_show_the_test_pin() {
    let mut s = WidthStats {
        pin: 40,
        pinned: 37,
        pin_full: 1,
        ..WidthStats::default()
    };
    let t = s.summary();
    assert!(
        t.contains("widths_rounds=0")
            && t.contains("widths_fallback=0")
            && t.ends_with(" widths_pin=40 widths_pinned=37 widths_pin_full=1"),
        "{t}"
    );
    s.pin = 0;
    s.pinned = 0;
    s.pin_full = 0;
    assert_eq!(s.summary(), "");
}
