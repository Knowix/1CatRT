use super::*;
use crate::deepseek_v41::spec_window::{DRAFT_PAD, VERIFY_PAD, widen_outputs};

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    pub(super) fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// CPU reference of `onecat_spec_relax_stats_fp16` for one shard row (`logits` already FP16 values).
pub(super) fn ref_shard(logits: &[f32], offset: i32, draft: i32) -> [f32; RELAX_STATS] {
    let (mut v1, mut i1, mut v2, mut i2) = (f32::NEG_INFINITY, -1i32, f32::NEG_INFINITY, -1i32);
    for (j, &l) in logits.iter().enumerate() {
        let j = j as i32;
        if better(l, j, v1, i1) {
            (v2, i2, v1, i1) = (v1, i1, l, j);
        } else if better(l, j, v2, i2) {
            (v2, i2) = (l, j);
        }
    }
    let (mut a, mut b) = (0f64, 0f64);
    if i1 >= 0 {
        for &l in logits {
            if !l.is_nan() && l > f32::NEG_INFINITY {
                let d = f64::from(l - v1);
                a += d.exp();
                b += d.exp() * d;
            }
        }
    }
    let n = logits.len() as i32;
    let dl = if draft >= offset && draft < offset + n {
        let l = logits[(draft - offset) as usize];
        if l.is_nan() { f32::NEG_INFINITY } else { l }
    } else {
        f32::NEG_INFINITY
    };
    [
        if i1 >= 0 { v1 } else { f32::NEG_INFINITY },
        f32::from_bits((if i1 >= 0 { offset + i1 } else { -1 }) as u32),
        if i2 >= 0 { v2 } else { f32::NEG_INFINITY },
        f32::from_bits((if i2 >= 0 { offset + i2 } else { -1 }) as u32),
        a as f32,
        b as f32,
        dl,
        0.0,
    ]
}

/// The whole-vocabulary statistics of one row (f64), the ground truth of the merge.
fn full_row(logits: &[f32], draft: i32) -> RowStats {
    let s = ref_shard(logits, 0, draft);
    let m = f64::from(s[0]);
    let z: f64 = logits.iter().map(|&l| (f64::from(l) - m).exp()).sum();
    let lse = m + z.ln();
    let h = -logits
        .iter()
        .map(|&l| {
            let lp = f64::from(l) - lse;
            lp.exp() * lp
        })
        .sum::<f64>();
    RowStats {
        top1: (s[0], s[1].to_bits() as i32),
        top2: (s[2], s[3].to_bits() as i32),
        lse,
        entropy: h,
        draft_logit: s[6],
    }
}

/// Gathered `[tp][rows][8]` stats of `rows` full rows split in `tp` contiguous shards.
fn shard_and_gather(rows: &[Vec<f32>], drafts: &[i32], tp: usize) -> Vec<f32> {
    let v = rows[0].len();
    let local = v / tp;
    let mut out = Vec::new();
    for rank in 0..tp {
        for (r, row) in rows.iter().enumerate() {
            let off = rank * local;
            out.extend_from_slice(&ref_shard(&row[off..off + local], off as i32, drafts[r]));
        }
    }
    out
}

pub(super) fn fp16(x: f32) -> f32 {
    use onecat_weights::gguf_dequant::{f16_to_f32, f32_to_f16};
    f16_to_f32(f32_to_f16(x))
}

pub(super) fn random_row(rng: &mut Rng, v: usize, peaked: bool) -> Vec<f32> {
    (0..v)
        .map(|j| {
            let base = rng.unit() * 8.0 - 12.0;
            let bump = if peaked && j % 997 == 3 {
                rng.unit() * 14.0
            } else {
                0.0
            };
            fp16(base + bump)
        })
        .collect()
}

#[test]
fn rule_flag_is_off_by_default_and_strict() {
    assert_eq!(RelaxRule::parse(None).unwrap(), RelaxRule::Off);
    for off in ["", "0", "off", " off "] {
        assert_eq!(RelaxRule::parse(Some(off)).unwrap(), RelaxRule::Off);
    }
    assert_eq!(RelaxRule::parse(Some("exact:0")).unwrap(), RelaxRule::Exact);
    assert_eq!(
        RelaxRule::parse(Some(" mars:0.7 ")).unwrap(),
        RelaxRule::Mars(0.7)
    );
    assert_eq!(
        RelaxRule::parse(Some("ratio:0.2")).unwrap(),
        RelaxRule::Ratio(0.2)
    );
    assert_eq!(
        RelaxRule::parse(Some("typ:0.09")).unwrap(),
        RelaxRule::Typical(0.09)
    );
    assert_eq!(
        RelaxRule::parse(Some("mars:1")).unwrap(),
        RelaxRule::Mars(1.0)
    );
    for bad in [
        "mars",
        "mars:",
        "mars:x",
        "mars:0",
        "mars:1.5",
        "mars:-0.1",
        "ratio:nan",
        "typ:inf",
        "foo:0.5",
        "0.7",
    ] {
        assert!(RelaxRule::parse(Some(bad)).is_err(), "{bad}");
    }
    assert!(!RelaxRule::Off.on() && RelaxRule::Exact.on());
}

#[test]
fn relax_needs_dspark() {
    let ngram = SpecConfig {
        mode: SpecMode::Ngram,
        k: 2,
        log_every: 0,
    };
    let dspark = SpecConfig {
        mode: SpecMode::Dspark,
        ..ngram
    };
    assert!(SpecRelax::build(env(&[(ENV_SPEC_RELAX, "mars:0.7")]), &ngram, 1).is_err());
    assert!(SpecRelax::build(env(&[]), &ngram, 1).unwrap().rule == RelaxRule::Off);
    let r = SpecRelax::build(env(&[(ENV_SPEC_RELAX, "mars:0.7")]), &dspark, 1).unwrap();
    assert_eq!(r.rule, RelaxRule::Mars(0.7));
}

#[test]
fn merge_of_four_shards_equals_the_whole_vocabulary() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for &(v, tp) in &[(32_320usize * 4, 4usize), (4096, 4), (4096, 2), (4096, 1)] {
        for peaked in [false, true] {
            let rows: Vec<Vec<f32>> = (0..5).map(|_| random_row(&mut rng, v, peaked)).collect();
            let drafts: Vec<i32> = (0..5)
                .map(|r| match r {
                    0 => -1,
                    1 => (v - 1) as i32,
                    _ => (rng.next() % v as u64) as i32,
                })
                .collect();
            let g = shard_and_gather(&rows, &drafts, tp);
            let merged = merge_rows(&g, tp, rows.len()).unwrap();
            for (r, row) in rows.iter().enumerate() {
                let want = full_row(row, drafts[r]);
                let got = merged[r];
                assert_eq!(got.top1, want.top1, "v={v} tp={tp} row {r}");
                assert_eq!(got.top2, want.top2, "v={v} tp={tp} row {r}");
                assert_eq!(got.draft_logit, want.draft_logit, "row {r}");
                assert!(
                    (got.lse - want.lse).abs() < 1e-5,
                    "lse {} vs {}",
                    got.lse,
                    want.lse
                );
                assert!(
                    (got.entropy - want.entropy).abs() < 1e-4 * want.entropy.max(1.0),
                    "H {} vs {}",
                    got.entropy,
                    want.entropy
                );
            }
        }
    }
}

#[test]
fn ties_go_to_the_lower_id_across_ranks() {
    // Equal maxima on rank 0 (id 5) and rank 1 (id 8 + 2 = 10): id 5 wins, the other is second.
    let mut row = vec![0.0f32; 16];
    row[5] = 3.0;
    row[10] = 3.0;
    row[12] = 2.0;
    let g = shard_and_gather(&[row], &[10], 2);
    let m = merge_rows(&g, 2, 1).unwrap()[0];
    assert_eq!(m.top1, (3.0, 5));
    assert_eq!(m.top2, (3.0, 10));
    assert_eq!(m.second_for(5), (3.0, 10));
    assert_eq!(m.second_for(10), (3.0, 5));
    // A tie at the top is p2 / p1 = 1: Maya's rule keeps it at any threshold.
    assert!(RelaxRule::Mars(1.0).keeps(&m, 5, 10));
}

fn stats_row(top1: (f32, i32), top2: (f32, i32), draft_logit: f32, lse: f64, h: f64) -> RowStats {
    RowStats {
        top1,
        top2,
        lse,
        entropy: h,
        draft_logit,
    }
}

#[test]
fn the_rules_keep_what_they_say() {
    let ln = |x: f64| x.ln() as f32;
    // p1 = 0.5, p2 = 0.4 (ratio 0.8), the draft 7 = top-2.
    let r = stats_row((0.0, 1), (ln(0.8), 7), ln(0.8), -(0.5f64).ln(), 1.0);
    assert!(RelaxRule::Mars(0.7).keeps(&r, 1, 7));
    assert!(RelaxRule::Mars(0.8).keeps(&r, 1, 7));
    assert!(!RelaxRule::Mars(0.81).keeps(&r, 1, 7));
    assert!(!RelaxRule::Exact.keeps(&r, 1, 7));
    assert!(!RelaxRule::Off.keeps(&r, 1, 7));
    // The draft is rank 3 (ratio 0.75 < top-2's 0.8): Maya never keeps it, ratio does.
    let r3 = stats_row((0.0, 1), (ln(0.8), 7), ln(0.75), -(0.5f64).ln(), 1.0);
    assert!(!RelaxRule::Mars(0.5).keeps(&r3, 1, 9));
    assert!(RelaxRule::Ratio(0.7).keeps(&r3, 1, 9));
    assert!(!RelaxRule::Ratio(0.76).keeps(&r3, 1, 9));
    // No rank owns the draft (or no draft): never kept.
    let none = stats_row((0.0, 1), (ln(0.8), 7), f32::NEG_INFINITY, 1.0, 1.0);
    for rule in [
        RelaxRule::Mars(0.1),
        RelaxRule::Ratio(0.01),
        RelaxRule::Typical(0.5),
    ] {
        assert!(!rule.keeps(&none, 1, 7));
        assert!(!rule.keeps(&r, 1, -1));
        assert!(
            !rule.keeps(&r, 1, 1),
            "the argmax itself is not a relaxation"
        );
    }
    // Typical: p(d) = 0.05; threshold min(0.09, 0.3 * exp(-H)).
    let p = 0.05f64;
    let t = stats_row((0.0, 1), (ln(0.5), 7), (p.ln()) as f32, 0.0, 3.0); // lse 0 => lp = logit
    assert!(RelaxRule::Typical(0.09).keeps(&t, 1, 7)); // 0.3 * e^-3 = 0.0149 <= 0.05
    let t_low_h = RowStats { entropy: 0.5, ..t }; // min(0.09, 0.182) = 0.09 > 0.05
    assert!(!RelaxRule::Typical(0.09).keeps(&t_low_h, 1, 7));
}

/// The engine's greedy accept (`commit_mtp_round_fast_with_counts`).
fn engine_accept(drafts: &[i32], verify: &[i32], k: usize) -> usize {
    let mut m = 0;
    while m < k && drafts[m] == verify[m] {
        m += 1;
    }
    m
}

fn row(top1: i32, second: i32, ratio: f64, draft: i32) -> RowStats {
    let l2 = ratio.ln() as f32;
    let dl = if draft == top1 {
        0.0
    } else if draft == second {
        l2
    } else if draft >= 0 {
        l2 - 1.0
    } else {
        f32::NEG_INFINITY
    };
    let lse = (1.0 + ratio).ln();
    stats_row((0.0, top1), (l2, second), dl, lse, 1.0)
}

#[test]
fn walk_keeps_rows_until_the_first_failure_and_the_engine_takes_them() {
    // K = 4: drafts 10 11 12 13; verify argmax 10 90 12 93 94.
    // Row 1: draft 11 is top-2 at 0.8 (kept by mars:0.7); row 2: exact; row 3: draft 13 is top-2
    // at 0.5 (fails mars:0.7) -> m = 3, the round's last token is row 3's argmax 93.
    let drafts = vec![10, 11, 12, 13];
    let verify0 = vec![10, 90, 12, 93, 94];
    let stats = vec![
        row(10, 50, 0.3, 10),
        row(90, 11, 0.8, 11),
        row(12, 51, 0.3, 12),
        row(93, 13, 0.5, 13),
        row(94, 52, 0.3, -1),
    ];
    let mut v = verify0.clone();
    let o = apply(RelaxRule::Exact, &drafts, &mut v, &stats, 1, 4).unwrap();
    assert_eq!(v, verify0, "exact:0 never rewrites");
    assert_eq!((o[0].exact_m, o[0].m, o[0].kept()), (1, 1, 0));
    assert_eq!(o[0].toks, vec![10, 90]);

    let mut v = verify0.clone();
    let o = apply(RelaxRule::Mars(0.7), &drafts, &mut v, &stats, 1, 4).unwrap();
    assert_eq!(v, vec![10, 11, 12, 93, 94]);
    assert_eq!((o[0].exact_m, o[0].m, o[0].kept()), (1, 3, 1));
    assert_eq!(engine_accept(&drafts, &v, 4), 3);
    assert_eq!(o[0].toks, vec![10, 11, 12, 93]);
    assert_eq!(o[0].alt, vec![false, true, false, false]);
    assert!((o[0].lp[1] - (0.8f64.ln() - stats[1].lse)).abs() < 1e-6);
    assert!((o[0].top1_lp[1] - (-stats[1].lse)).abs() < 1e-12);
    assert!(o[0].lp[1] < o[0].top1_lp[1]);

    // mars:0.49 also keeps row 3 (ratio 0.5); every draft kept -> the bonus row 4 ends the round.
    let mut v = verify0.clone();
    let o = apply(RelaxRule::Mars(0.49), &drafts, &mut v, &stats, 1, 4).unwrap();
    assert_eq!(o[0].m, 4);
    assert_eq!(engine_accept(&drafts, &v, 4), 4);
    assert_eq!(o[0].toks, vec![10, 11, 12, 13, 94]);
}

#[test]
fn a_cut_window_is_relaxed_only_inside_the_cut() {
    // K = 4 cut to w = 2: rows 0..=2 verified. Drafts 10 11 | 12 13 (not verified).
    let drafts_k = vec![10, 11, 12, 13];
    let cut = vec![10, 11];
    let mut v = vec![10, 90, 95]; // verify rows of the cut round
    let stats = vec![
        row(10, 50, 0.3, 10),
        row(90, 11, 0.9, 11),
        row(95, 12, 0.99, -1),
    ];
    let o = apply(RelaxRule::Ratio(0.05), &cut, &mut v, &stats, 1, 2).unwrap();
    assert_eq!(o[0].m, 2);
    let (d, vw) = widen_outputs(&drafts_k, &v, 1, 2, 4).unwrap();
    assert_eq!(d, vec![10, 11, DRAFT_PAD, DRAFT_PAD]);
    assert_eq!(vw, vec![10, 11, 95, VERIFY_PAD, VERIFY_PAD]);
    assert_eq!(
        engine_accept(&d, &vw, 4),
        2,
        "the pads stop the engine at the cut"
    );
}

#[test]
fn batch_rows_are_independent() {
    let drafts = vec![1, 2, 3, 4]; // b = 2, w = 2
    let mut v = vec![1, 7, 8, 9, 4, 5];
    let stats = vec![
        row(1, 0, 0.1, 1),
        row(7, 2, 0.75, 2),
        row(8, 0, 0.1, -1),
        row(9, 3, 0.6, 3),
        row(4, 0, 0.1, 4),
        row(5, 0, 0.1, -1),
    ];
    let o = apply(RelaxRule::Mars(0.7), &drafts, &mut v, &stats, 2, 2).unwrap();
    assert_eq!(v, vec![1, 2, 8, 9, 4, 5]);
    assert_eq!((o[0].m, o[1].m), (2, 0));
    assert_eq!(o[1].toks, vec![9]);
    assert!(apply(RelaxRule::Mars(0.7), &drafts, &mut v, &stats[..5], 2, 2).is_err());
}

#[test]
fn row_draft_ids_mark_the_bonus_rows() {
    assert_eq!(row_draft_ids(&[1, 2, 3, 4], 2, 2), vec![1, 2, -1, 3, 4, -1]);
    assert_eq!(row_draft_ids(&[], 1, 0), vec![-1]);
}

/// A toy target: logits of the next token are a fixed function of the last two tokens.
fn toy_logits(prev: &[i32], v: usize) -> Vec<f32> {
    let a = prev.last().copied().unwrap_or(0) as u64;
    let b = prev.len().checked_sub(2).map_or(0, |i| prev[i]) as u64;
    let mut rng = Rng(0xA5A5_0000 ^ (a * 1_000_003 + b * 97 + 1));
    (0..v).map(|_| fp16(rng.unit() * 4.0)).collect()
}

/// Spec decoding of `n` tokens over the toy target with a drafter that proposes the target's
/// second choice at every third position (else the argmax); returns the emitted stream.
fn toy_decode(rule: RelaxRule, n: usize, k: usize) -> (Vec<i32>, RelaxStats) {
    let v = 512;
    let mut toks = vec![3i32, 4];
    let mut st = RelaxStats::default();
    while toks.len() < n + 2 {
        // Drafts along the drafter's own chain.
        let mut chain = toks.clone();
        let mut drafts = Vec::new();
        for _ in 0..k {
            let lg = toy_logits(&chain, v);
            let f = full_row(&lg, -1);
            let d = if chain.len() % 3 == 0 {
                f.top2.1
            } else {
                f.top1.1
            };
            drafts.push(d);
            chain.push(d);
        }
        // Verify rows: row t sees toks + drafts[..t].
        let mut verify = Vec::new();
        let mut rows = Vec::new();
        for t in 0..=k {
            let mut pre = toks.clone();
            pre.extend_from_slice(&drafts[..t]);
            let lg = toy_logits(&pre, v);
            let d = drafts.get(t).copied().unwrap_or(-1);
            let g = shard_and_gather(&[lg], &[d], 4);
            let r = merge_rows(&g, 4, 1).unwrap()[0];
            verify.push(r.top1.1);
            rows.push(r);
        }
        let o = apply(rule, &drafts, &mut verify, &rows, 1, k).unwrap();
        let m = engine_accept(&drafts, &verify, k);
        assert_eq!(m, o[0].m);
        assert_eq!(&verify[..=m], o[0].toks.as_slice());
        st.observe(&o[0]);
        toks.extend_from_slice(&verify[..=m]);
    }
    toks.truncate(n + 2);
    (toks[2..].to_vec(), st)
}

#[test]
fn toy_target_exact_equals_plain_greedy_and_relaxed_is_deterministic() {
    let n = 120;
    let mut plain = vec![3i32, 4];
    for _ in 0..n {
        let lg = toy_logits(&plain, 512);
        plain.push(full_row(&lg, -1).top1.1);
    }
    for k in [2, 4, 5] {
        let (ex, st) = toy_decode(RelaxRule::Exact, n, k);
        assert_eq!(ex, plain[2..], "exact:0 at K={k} is the greedy stream");
        assert_eq!(st.kept, 0);
        assert!((st.nll_sum - st.nll_top1_sum).abs() < 1e-9);
        let (a, sa) = toy_decode(RelaxRule::Ratio(0.5), n, k);
        let (b, _) = toy_decode(RelaxRule::Ratio(0.5), n, k);
        assert_eq!(a, b, "deterministic");
        assert!(
            sa.kept > 0,
            "the toy drafter's second choices get kept at ratio 0.5"
        );
        assert!(
            sa.nll_sum > sa.nll_top1_sum,
            "relaxed tokens are less likely than the argmax"
        );
        let rate = |s: &RelaxStats| s.accepted as f64 / s.offered as f64;
        assert!(rate(&sa) > rate(&st), "{} vs {}", rate(&sa), rate(&st));
        // Every emitted token of the relaxed stream is the argmax or a kept draft within ratio.
        let mut pre = vec![3i32, 4];
        for &t in &a {
            let lg = toy_logits(&pre, 512);
            let f = full_row(&lg, t);
            assert!(t == f.top1.1 || (f64::from(f.draft_logit - f.top1.0)).exp() >= 0.5);
            pre.push(t);
        }
    }
}

#[test]
fn summary_counts() {
    let mut s = RelaxStats::default();
    s.observe(&SeqRelax {
        w: 4,
        exact_m: 1,
        m: 2,
        toks: vec![5, 6, 7],
        alt: vec![false, true, false],
        lp: vec![-0.1, -0.7, -0.2],
        top1_lp: vec![-0.1, -0.3, -0.2],
    });
    assert_eq!(
        (s.offered, s.exact_accepted, s.accepted, s.kept, s.emitted),
        (4, 1, 2, 1, 3)
    );
    assert!((s.nll_sum - 1.0).abs() < 1e-12);
    assert!((s.gap_sum - 0.4).abs() < 1e-12);
    let line = s.summary(RelaxRule::Mars(0.7));
    assert!(
        line.contains("kept=1") && line.contains("emitted=3"),
        "{line}"
    );
}
