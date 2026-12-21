use super::*;

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

fn round(b: usize, k: usize) -> MtpRoundInput {
    let k1 = k + 1;
    MtpRoundInput {
        num_seqs: b as i32,
        mtp_steps: k as i32,
        last_accepted_tokens: (0..b as i32).map(|s| 100 + s).collect(),
        base_kv_lens: (0..b as i32).map(|s| 40 + s).collect(),
        verify_slot_mapping: (0..(b * k1) as i32).collect(),
        block_table: vec![0; b * 4],
        max_blocks_per_seq: 4,
        max_kv_len: 64,
        state_slots: (0..b as i32).collect(),
        out_state_slots: (0..(b * k1) as i32).map(|x| 10 + x).collect(),
        mtp_seq_slots: (0..b as i32).collect(),
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
    }
}

/// The engine's greedy accept (`commit_mtp_round_fast_with_counts`).
fn engine_accept(drafts: &[i32], verify: &[i32], k: usize) -> usize {
    let mut m = 0;
    while m < k && drafts[m] == verify[m] {
        m += 1;
    }
    m
}

#[test]
fn flags_are_off_by_default_and_strict() {
    let c = WindowConfig::parse(env(&[]), 2).unwrap();
    assert_eq!(c, WindowConfig::OFF);
    assert!(c.extra_widths(4).is_empty());
    let c = WindowConfig::parse(env(&[(ENV_SPEC_CONF, "1")]), 2).unwrap();
    assert!(c.conf && !c.on());
    assert!(WindowConfig::parse(env(&[(ENV_SPEC_CONF, "yes")]), 2).is_err());
    for bad in [
        "0.5", "p:", "p:x", "p:0", "p:1", "p:1.5", "q:0.5", "cum:-1", "p:nan",
    ] {
        assert!(
            WindowConfig::parse(env(&[(ENV_SPEC_WINDOW, bad)]), 3).is_err(),
            "{bad}"
        );
    }
    // The window needs K >= 2 and min_w < K.
    assert!(WindowConfig::parse(env(&[(ENV_SPEC_WINDOW, "p:0.5")]), 1).is_err());
    assert!(
        WindowConfig::parse(
            env(&[(ENV_SPEC_WINDOW, "p:0.5"), (ENV_SPEC_WINDOW_MIN, "3")]),
            3
        )
        .is_err()
    );
    assert!(
        WindowConfig::parse(
            env(&[(ENV_SPEC_WINDOW, "p:0.5"), (ENV_SPEC_WINDOW_MIN, "0")]),
            3
        )
        .is_err()
    );
}

/// The 1-row verify graph: only with the debug script, never picked by the window, own graph key.
#[test]
fn width_zero_is_for_scripted_rounds_only() {
    let on = [
        (ENV_SPEC_WINDOW, "p:0.5"),
        (ENV_SPEC_WINDOW_MIN, "0"),
        (super::super::spec_forced::ENV_SPEC_FORCED, "s.json"),
    ];
    assert!(WindowConfig::parse(env(&on[..2]), 4).is_err());
    let c = WindowConfig::parse(env(&on), 4).unwrap();
    assert_eq!(c.extra_widths(4), vec![3, 2, 1, 0]);
    assert_eq!(cut_width(&[0.0; 4], c.policy, c.min_w, 4), 1);
    let keys: Vec<u64> = (0..=4)
        .map(|w| crate::spec_graph_key(crate::MTP_VERIFY_GRAPH_BASE, 1, w, 4))
        .collect();
    for (i, a) in keys.iter().enumerate() {
        assert!((0x20000..0x30000).contains(a));
        assert!(
            keys[i + 1..].iter().all(|b| a != b),
            "width {i} shares a graph key"
        );
    }
}

#[test]
fn window_turns_conf_on_and_lists_widths() {
    let c = WindowConfig::parse(env(&[(ENV_SPEC_WINDOW, " p:0.6 ")]), 4).unwrap();
    assert!(c.conf && c.on());
    assert_eq!(c.policy, WindowPolicy::Prob(0.6));
    assert_eq!(c.extra_widths(4), vec![3, 2, 1]);
    let c = WindowConfig::parse(
        env(&[(ENV_SPEC_WINDOW, "cum:0.35"), (ENV_SPEC_WINDOW_MIN, "2")]),
        4,
    )
    .unwrap();
    assert_eq!(c.policy, WindowPolicy::Cum(0.35));
    assert_eq!(c.extra_widths(4), vec![3, 2]);
}

#[test]
fn cut_width_policies() {
    let p = WindowPolicy::Prob(0.5);
    assert_eq!(cut_width(&[0.9, 0.8, 0.7, 0.6], p, 1, 4), 4);
    assert_eq!(cut_width(&[0.9, 0.4, 0.7, 0.6], p, 1, 4), 1);
    assert_eq!(cut_width(&[0.1, 0.9, 0.9, 0.9], p, 1, 4), 1, "min width 1");
    assert_eq!(cut_width(&[0.1, 0.9, 0.9, 0.9], p, 2, 4), 2, "min width 2");
    assert_eq!(
        cut_width(&[0.9, 0.9, f32::NAN, 0.9], p, 1, 4),
        2,
        "NaN counts as low"
    );
    assert_eq!(cut_width(&[0.9], p, 1, 3), 1, "missing counts as low");
    let c = WindowPolicy::Cum(0.35);
    // 0.9, 0.72, 0.432, 0.302 -> cut before draft 3.
    assert_eq!(cut_width(&[0.9, 0.8, 0.6, 0.7], c, 1, 4), 3);
    assert_eq!(cut_width(&[0.99, 0.99, 0.99, 0.99], c, 1, 4), 4);
    assert_eq!(cut_width(&[0.2, 0.99], c, 1, 2), 1);
    assert_eq!(cut_width(&[0.1, 0.2], WindowPolicy::Off, 1, 2), 2);
}

#[test]
fn cut_round_keeps_the_first_rows_of_each_sequence() {
    let r = round(2, 3);
    let c = cut_round(&r, 1).unwrap();
    assert_eq!(c.mtp_steps, 1);
    assert_eq!(c.verify_slot_mapping, vec![0, 1, 4, 5]);
    assert_eq!(c.out_state_slots, vec![10, 11, 14, 15]);
    assert_eq!(c.last_accepted_tokens, r.last_accepted_tokens);
    assert_eq!(c.base_kv_lens, r.base_kv_lens);
    let one = cut_round(&r, 0).unwrap();
    assert_eq!((one.mtp_steps, one.verify_slot_mapping), (0, vec![0, 4]));
    assert!(cut_drafts(&[1, 2, 3, 4, 5, 6], 2, 3, 0).is_empty());
    assert!(cut_round(&r, 4).is_err());
    assert_eq!(cut_drafts(&[1, 2, 3, 4, 5, 6], 2, 3, 2), vec![1, 2, 4, 5]);
}

#[test]
fn cut_verify_step_is_the_prefix_of_the_full_step() {
    use super::super::spec::build_verify_step;
    let r = round(1, 4);
    let drafts = [7, 8, 9, 10];
    let full = build_verify_step(&r, &drafts, &[3]).unwrap();
    for w in 1..=4 {
        let c = cut_round(&r, w).unwrap();
        let step = build_verify_step(&c, &cut_drafts(&drafts, 1, 4, w), &[3]).unwrap();
        let n = w + 1;
        assert_eq!(step.num_tokens as usize, n);
        assert_eq!(step.token_ids[..], full.token_ids[..n]);
        assert_eq!(step.positions[..], full.positions[..n]);
        assert_eq!(step.slot_mapping[..], full.slot_mapping[..n]);
        assert_eq!(step.seq_lens, vec![40 + n as i32]);
    }
}

/// For every accept outcome of the full window, the cut window commits a prefix of the same
/// tokens: the target's greedy tokens, never a padded value.
#[test]
fn widened_outputs_commit_the_same_tokens_as_the_full_window() {
    let k = 4;
    let drafts = [11, 12, 13, 14];
    for full_acc in 0..=k {
        // Target greedy tokens of the full round: row j equals draft j while j < full_acc.
        let verify_full: Vec<i32> = (0..=k)
            .map(|j| {
                if j < full_acc {
                    drafts[j]
                } else {
                    50 + j as i32
                }
            })
            .collect();
        let a_full = engine_accept(&drafts, &verify_full, k);
        assert_eq!(a_full, full_acc);
        for w in 1..=k {
            // A cut round verifies rows 0..=w: the same tokens as the full round's first rows.
            let (d, v) = widen_outputs(&drafts, &verify_full[..=w], 1, w, k).unwrap();
            assert_eq!(d.len(), k);
            assert_eq!(v.len(), k + 1);
            let a = engine_accept(&d, &v, k);
            assert_eq!(a, full_acc.min(w), "full_acc {full_acc} w {w}");
            // Emitted tokens verify[0..=a] are the full round's tokens.
            assert_eq!(v[..=a], verify_full[..=a]);
            assert!(v[..=a].iter().all(|&t| t >= 0));
        }
    }
    assert!(widen_outputs(&drafts, &[1, 2], 1, 2, 4).is_err());
}

#[test]
fn widen_handles_several_sequences() {
    let (d, v) = widen_outputs(&[1, 2, 3, 4, 5, 6], &[9, 8, 7, 6], 2, 1, 3).unwrap();
    assert_eq!(d, vec![1, DRAFT_PAD, DRAFT_PAD, 4, DRAFT_PAD, DRAFT_PAD]);
    assert_eq!(
        v,
        vec![9, 8, VERIFY_PAD, VERIFY_PAD, 7, 6, VERIFY_PAD, VERIFY_PAD]
    );
}

fn sync(acc: i32, k: usize, alive: bool) -> MtpSyncInput {
    MtpSyncInput {
        num_seqs: 1,
        mtp_steps: k as i32,
        sync_tokens: vec![0; k + 1],
        accept_indices: vec![acc],
        mtp_seq_slots: vec![if alive { 0 } else { -1 }],
        bucket_size: Some(1),
    }
}

#[test]
fn pick_falls_back_to_full_width() {
    let cfg = WindowConfig::parse(env(&[(ENV_SPEC_WINDOW, "p:0.5")]), 3).unwrap();
    let mut w = SpecWindow::new(cfg, 1);
    let low = [0.9, 0.2, 0.9];
    let all = |_: usize| true;
    assert_eq!(w.pick(&low, 1, 3, true, |_| false), 3, "width not captured");
    assert_eq!(w.pick(&low, 1, 3, true, all), 1);
    assert_eq!(w.pick(&low, 2, 3, true, all), 3, "two sequences");
    assert_eq!(w.pick(&low, 1, 3, false, all), 3, "sampled round");
    assert_eq!(
        w.pick(&[0.9, 0.9, 0.9], 1, 3, true, all),
        3,
        "no cut needed"
    );
    assert_eq!(
        w.pick(&low, 1, 3, true, |x| x != 1),
        3,
        "only other widths captured"
    );
    assert_eq!(w.stats.rounds, 6);
    assert_eq!(w.stats.cut_rounds, 1);
    assert_eq!(w.stats.skipped, 4);
    assert_eq!(w.stats.width_hist[1], 1);
    assert_eq!(w.stats.width_hist[3], 5);
    // Off: no decision, no counters.
    let mut off = SpecWindow::new(WindowConfig::OFF, 1);
    assert_eq!(off.pick(&low, 1, 3, true, all), 3);
    assert_eq!(off.stats, WindowStats::default());
}

#[test]
fn build_checks_drafter_and_graphs() {
    let w = |pairs: &[(&str, &str)], dspark: bool, graphs| {
        let mode = if dspark {
            SpecMode::Dspark
        } else {
            SpecMode::Ngram
        };
        let spec = SpecConfig {
            mode,
            k: 3,
            log_every: 0,
        };
        SpecWindow::build(env(pairs), &spec, graphs, 1).map(|s| s.cfg)
    };
    assert_eq!(w(&[], false, false).unwrap(), WindowConfig::OFF);
    assert!(
        w(&[(ENV_SPEC_CONF, "1")], false, true).is_err(),
        "conf needs dspark"
    );
    assert!(
        w(&[(ENV_SPEC_CONF, "1")], true, false).unwrap().conf,
        "conf works eager"
    );
    assert!(
        w(&[(ENV_SPEC_WINDOW, "p:0.5")], true, false).is_err(),
        "window needs graphs"
    );
    assert!(w(&[(ENV_SPEC_WINDOW, "p:0.5")], true, true).unwrap().on());
}

#[test]
fn sync_counts_the_verified_width_of_its_own_round() {
    let cfg = WindowConfig::parse(env(&[(ENV_SPEC_WINDOW, "p:0.5")]), 3).unwrap();
    let mut w = SpecWindow::new(cfg, 1);
    w.note_round(1, &[0.9, 0.2, 0.9], 1, 3);
    w.observe(&sync(1, 3, true), 1, 0);
    w.note_round(2, &[0.9, 0.9, 0.9], 3, 3);
    w.observe(&sync(2, 3, true), 2, 0);
    w.observe(&sync(2, 3, true), 3, 0); // no pending round: ignored
    w.note_round(4, &[0.9, 0.9, 0.9], 3, 3);
    w.observe(&sync(3, 3, true), 5, 0); // another round ran in between: dropped
    w.note_round(6, &[0.9, 0.9, 0.9], 3, 3);
    w.observe(&sync(3, 3, false), 6, 0); // finished sequence: not counted
    assert_eq!((w.stats.offered, w.stats.accepted), (4, 3));
    assert!(w.summary().contains("acceptance_offered=0.7500"));
}

/// Toy target: the greedy next token of a context.
fn toy_target(ctx: &[i32]) -> i32 {
    let n = ctx.len();
    let a = ctx[n - 1] as i64;
    let b = if n > 1 { ctx[n - 2] as i64 } else { 7 };
    ((a * 31 + b * 17 + (n as i64 % 5)) % 97) as i32
}

/// Cut windows on a toy target emit exactly the plain greedy stream, for every K, policy and
/// minimum width, with a drafter that is right only part of the time and random probabilities.
#[test]
fn cut_windows_emit_the_plain_greedy_stream_on_a_toy_target() {
    let prompt = vec![5, 3, 8, 1];
    let total = 300usize;
    let mut plain = prompt.clone();
    while plain.len() < prompt.len() + total {
        plain.push(toy_target(&plain));
    }
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    for k in 2..=MAX_SPEC_K {
        for (policy, min_w) in [
            ("p:0.5", 1usize),
            ("p:0.8", 1),
            ("cum:0.35", 1),
            ("p:0.5", k - 1),
        ] {
            let min_s = min_w.to_string();
            let cfg = WindowConfig::parse(
                env(&[(ENV_SPEC_WINDOW, policy), (ENV_SPEC_WINDOW_MIN, &min_s)]),
                k,
            )
            .unwrap();
            let mut win = SpecWindow::new(cfg, 1);
            let mut out = prompt.clone();
            let (mut rounds, mut cut_rounds) = (0, 0);
            while out.len() < prompt.len() + total {
                // Drafter: the target's token with probability 0.7, else a wrong one.
                let mut ctx = out.clone();
                let mut drafts = Vec::with_capacity(k);
                let mut conf = Vec::with_capacity(k);
                for _ in 0..k {
                    let t = toy_target(&ctx);
                    let d = if rnd() < 0.7 { t } else { (t + 1) % 97 };
                    drafts.push(d);
                    conf.push(rnd() as f32);
                    ctx.push(d);
                }
                let w = win.pick(&conf, 1, k, true, |_| true);
                cut_rounds += usize::from(w < k);
                // Verify rows 0..=w only (what the cut verify graph computes).
                let mut vctx = out.clone();
                let mut verify = Vec::with_capacity(w + 1);
                for &d in &drafts[..w] {
                    verify.push(toy_target(&vctx));
                    vctx.push(d);
                }
                verify.push(toy_target(&vctx));
                let (d, v) = widen_outputs(&drafts, &verify, 1, w, k).unwrap();
                let j = engine_accept(&d, &v, k);
                assert!(j <= w);
                out.extend_from_slice(&v[..=j]);
                rounds += 1;
            }
            out.truncate(prompt.len() + total);
            assert_eq!(out, plain, "K={k} {policy} min_w={min_w}");
            assert!(rounds > 0);
            if min_w < k - 1 {
                assert!(cut_rounds > 0, "K={k} {policy}: the window never cut");
            }
        }
    }
}
