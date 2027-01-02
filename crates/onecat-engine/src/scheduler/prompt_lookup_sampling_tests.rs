// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — a copied draft never changes what a sampled answer looks like.
//
// The rule the issue asks for, for a fixed draft token d at a row with target distribution p (after temperature, top_k
// and top_p): keep d with chance p(d), else draw from p without d, renormalized. Any token x then comes out with
//   x = d:  p(d)            x != d:  (1 - p(d)) * p(x) / (1 - p(d)) = p(x),
// which is p. The engine reaches the same with one draw y ~ p per row (`match_spec_samples`): keep d when y = d, else
// emit y. P(y = d) = p(d), and y given y != d is p without d, renormalized. It has one more property: the draw at
// output position i uses the seed of position i, as plain decoding does, so the same seed gives the same text.
// Both are checked here on a small model with exact probabilities, through the real index, seeds and acceptance.

use onecat_plan::PromptLookupConfig;

use super::lookup_index::ChatLookup;
use crate::engine::sampler::{derive_seq_seed, expand_spec_row_seeds, match_spec_samples};
use crate::request::SamplingParams;

const VOCAB: usize = 12;
const DRAFT: usize = 7;
/// The model likes to count, so the end of the prompt (.. 3 4 5) is a repeat that often, not always, goes on.
const PROMPT: [i32; 20] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 7, 0, 1, 2, 3, 4, 5, 6];

fn uniform(seed: u64) -> f64 {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

/// The target after temperature, then top_k, then top_p over what top_k left (the order of `sampler.cu`).
fn target(text: &[i32], s: &SamplingParams) -> Vec<f64> {
    let (a, b) = (text[text.len() - 2] as u64, text[text.len() - 1]);
    let logit = |t: usize| {
        let noise = 2.0 * uniform(a * 1_000 + b as u64 * 40 + t as u64);
        noise
            + if t as i32 == (b + 1) % VOCAB as i32 {
                2.2
            } else {
                0.0
            }
    };
    let mut p: Vec<f64> = (0..VOCAB)
        .map(|t| (logit(t) / f64::from(s.temperature)).exp())
        .collect();
    let mut order: Vec<usize> = (0..VOCAB).collect();
    order.sort_by(|&x, &y| p[y].total_cmp(&p[x]));
    if s.top_k > 0 {
        order
            .split_off(s.top_k as usize)
            .iter()
            .for_each(|&t| p[t] = 0.0);
    }
    let sum: f64 = p.iter().sum();
    let mut mass = 0.0;
    for &t in &order {
        if mass >= f64::from(s.top_p) * sum {
            p[t] = 0.0;
        }
        mass += p[t];
    }
    let sum: f64 = p.iter().sum();
    p.iter().map(|x| x / sum).collect()
}

fn draw(p: &[f64], u: f64) -> i32 {
    let mut left = u;
    for (t, &x) in p.iter().enumerate() {
        if left < x {
            return t as i32;
        }
        left -= x;
    }
    p.iter().rposition(|&x| x > 0.0).unwrap() as i32
}

#[derive(Clone, Copy, PartialEq)]
enum Rule {
    /// The engine's.
    OneDraw,
    /// Keep with p(d), else the residual.
    Residual,
    /// Wrong on purpose: draws from the whole of p after a rejection.
    NoResidual,
}

#[derive(Default)]
struct Rounds {
    n: usize,
    proposed: usize,
    accepted: usize,
}

fn plain(s: &SamplingParams, len: usize) -> Vec<i32> {
    let mut text = PROMPT.to_vec();
    for i in 0..len {
        let u = uniform(derive_seq_seed(s.seed, i as u64));
        text.push(draw(&target(&text, s), u));
    }
    text.split_off(PROMPT.len())
}

/// Decodes with a lookup round wherever the chat's text repeats.
fn looked_up(s: &SamplingParams, len: usize, rule: Rule, rounds: &mut Rounds) -> Vec<i32> {
    let cfg = PromptLookupConfig::default();
    let mut chat = ChatLookup::new(&cfg, PROMPT.len() + len);
    let mut text = PROMPT.to_vec();
    while text.len() < PROMPT.len() + len {
        let at = text.len() - PROMPT.len();
        let seed = derive_seq_seed(s.seed, at as u64);
        let paused = chat.paused();
        assert!(chat.extend(&text, &mut usize::MAX.clone()));
        let repeat = chat.find(&text, cfg.min_match).filter(|_| !paused);
        let Some(repeat) = repeat else {
            text.push(draw(&target(&text, s), uniform(seed)));
            continue;
        };
        let mut drafts = Vec::new();
        chat.draft(&text, repeat, DRAFT, &mut drafts);
        // What the verify step computes: the target after the text and the first j drafts, for every j.
        let rows: Vec<Vec<f64>> = (0..=DRAFT)
            .map(|j| target(&[&text[..], &drafts[..j]].concat(), s))
            .collect();
        let out: Vec<i32> = if rule == Rule::OneDraw {
            let seeds = expand_spec_row_seeds(std::slice::from_ref(s), &[seed], DRAFT + 1);
            let drawn: Vec<i32> = rows
                .iter()
                .zip(&seeds)
                .map(|(p, &seed)| draw(p, uniform(seed)))
                .collect();
            let (counts, out) = match_spec_samples(&drafts, &drawn, 1, DRAFT + 1);
            out[..counts[0] as usize].to_vec()
        } else {
            let mut out = Vec::new();
            for (j, p) in rows.iter().enumerate() {
                let row = derive_seq_seed(s.seed, (at + j) as u64);
                let d = drafts.get(j).map(|&d| d as usize);
                if let Some(d) = d
                    && uniform(row ^ 0xACCE) < p[d]
                {
                    out.push(d as i32);
                    continue;
                }
                let mut q = p.clone();
                if let Some(d) = d.filter(|_| rule == Rule::Residual) {
                    q[d] = 0.0;
                    q.iter_mut().for_each(|x| *x /= 1.0 - p[d]);
                }
                out.push(draw(&q, uniform(row)));
                break;
            }
            out
        };
        chat.observe(&cfg, out.len() - 1, DRAFT);
        rounds.n += 1;
        rounds.proposed += DRAFT;
        rounds.accepted += out.len() - 1;
        text.extend(out);
    }
    text.truncate(PROMPT.len() + len);
    text.split_off(PROMPT.len())
}

fn sampling(temperature: f32, top_p: f32, top_k: i32) -> SamplingParams {
    SamplingParams {
        temperature,
        top_p,
        top_k,
        ..SamplingParams::default()
    }
}

fn settings() -> [SamplingParams; 6] {
    [
        sampling(1.0, 1.0, 0),
        sampling(1.0, 0.9, 0),
        sampling(1.0, 1.0, 4),
        sampling(0.7, 0.95, 6),
        sampling(0.3, 1.0, 0),
        sampling(1.5, 0.8, 0),
    ]
}

/// Exact chance of every text of three tokens.
fn exact(s: &SamplingParams) -> Vec<f64> {
    let mut out = vec![0.0; VOCAB.pow(3)];
    let mut text = PROMPT.to_vec();
    for (a, pa) in target(&text, s).into_iter().enumerate() {
        text.push(a as i32);
        for (b, pb) in target(&text, s).into_iter().enumerate() {
            text.push(b as i32);
            for (c, pc) in target(&text, s).into_iter().enumerate() {
                out[(a * VOCAB + b) * VOCAB + c] = pa * pb * pc;
            }
            text.pop();
        }
        text.pop();
    }
    out
}

/// `(chi-squared in standard deviations above its mean, total variation distance)` of `n` texts against `exact`. Cells
/// expected fewer than 8 times are taken together; a text that cannot occur is an error.
fn distance(n: usize, exact: &[f64], text: impl Fn(u64) -> Vec<i32>) -> (f64, f64) {
    let mut seen = vec![0.0; exact.len()];
    for seed in 0..n as u64 {
        let t = text(seed);
        seen[(t[0] as usize * VOCAB + t[1] as usize) * VOCAB + t[2] as usize] += 1.0;
    }
    let (mut chi, mut cells, mut rest, mut tv) = (0.0, 0.0, (0.0, 0.0), 0.0);
    for (&o, &p) in seen.iter().zip(exact) {
        assert!(p > 0.0 || o == 0.0, "a filtered token came out");
        let e = p * n as f64;
        tv += (o - e).abs() / (2.0 * n as f64);
        if e >= 8.0 {
            chi += (o - e) * (o - e) / e;
            cells += 1.0;
        } else {
            rest = (rest.0 + o, rest.1 + e);
        }
    }
    if rest.1 > 0.0 {
        chi += (rest.0 - rest.1) * (rest.0 - rest.1) / rest.1;
        cells += 1.0;
    }
    let df: f64 = cells - 1.0;
    ((chi - df) / (2.0 * df).sqrt(), tv)
}

#[test]
fn the_same_seed_gives_the_same_text() {
    for s in settings() {
        let mut rounds = Rounds::default();
        for seed in 0..600 {
            let s = SamplingParams { seed, ..s.clone() };
            let with = looked_up(&s, 40, Rule::OneDraw, &mut rounds);
            assert_eq!(with, plain(&s, 40), "seed {seed} {s:?}");
        }
        // It did run, at temperature 1 and top_p 1 too, and both outcomes happened.
        assert!(rounds.n > 600, "{} rounds", rounds.n);
        assert!(rounds.accepted > 300 && rounds.accepted < rounds.proposed);
    }
}

#[test]
fn sampled_texts_follow_the_target_distribution() {
    const N: usize = 15_000;
    for s in settings() {
        let exact = exact(&s);
        let mut worst_plain: f64 = 0.0;
        for (rule, salt) in [
            (None, 1u64),
            (Some(Rule::OneDraw), 2),
            (Some(Rule::Residual), 3),
        ] {
            let (z, tv) = distance(N, &exact, |seed| {
                let seed = derive_seq_seed(salt << 40, seed);
                let s = SamplingParams { seed, ..s.clone() };
                match rule {
                    None => plain(&s, 3),
                    Some(rule) => looked_up(&s, 3, rule, &mut Rounds::default()),
                }
            });
            assert!(z < 4.0, "chi-squared {z:.1} sd above its mean, {s:?}");
            if rule.is_none() {
                worst_plain = tv;
            } else {
                assert!(
                    tv < 1.25 * worst_plain + 0.002,
                    "{tv} vs {worst_plain}, {s:?}"
                );
            }
        }
        // The check has teeth: forgetting the residual is far off.
        let (z, _) = distance(N, &exact, |seed| {
            let seed = derive_seq_seed(4 << 40, seed);
            let s = SamplingParams { seed, ..s.clone() };
            looked_up(&s, 3, Rule::NoResidual, &mut Rounds::default())
        });
        assert!(z > 20.0, "the wrong rule passed: {z:.1}, {s:?}");
    }
}

#[test]
fn keep_or_residual_is_the_target_for_every_draft() {
    for s in settings() {
        for from in 2..PROMPT.len() {
            let p = target(&PROMPT[..from], &s);
            for d in 0..VOCAB {
                for (x, &px) in p.iter().enumerate() {
                    let out = if x == d {
                        p[d]
                    } else if p[d] < 1.0 {
                        (1.0 - p[d]) * (px / (1.0 - p[d]))
                    } else {
                        0.0
                    };
                    assert!((out - px).abs() < 1e-12, "draft {d}, token {x}");
                }
            }
        }
    }
}
