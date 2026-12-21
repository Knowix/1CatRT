use super::super::spec::{ENV_SPEC_LOG, SpecConfig};
use super::super::spec_window::{cut_drafts, widen_outputs};
use super::*;

fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |k| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    }
}

const CFG: LookupConfig = LookupConfig {
    draft_k: 4,
    width: 7,
    min_match: 4,
};

#[test]
fn flag_is_off_by_default_and_strict() {
    let base = [
        (ENV_SPEC, "dspark"),
        (ENV_SPEC_K, "4"),
        (ENV_SPEC_LOG, "1"),
        (ENV_SPEC_WINDOW, "p:0.80"),
    ];
    let parse = |v: Option<&str>| {
        let mut e = base.to_vec();
        if let Some(v) = v {
            e.push((ENV_SPEC_LOOKUP, v));
        }
        SpecConfig::parse(env(&e))
    };
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        let c = parse(v).unwrap();
        assert_eq!(
            (c.k, c.draft_k(), c.lookup, c.uses_history()),
            (4, 4, None, false)
        );
    }
    let c = parse(Some(" 7:4 ")).unwrap();
    assert_eq!((c.k, c.draft_k(), c.lookup), (7, 4, Some(CFG)));
    assert!(c.uses_history());
    for bad in [
        "7", "4:4", "3:4", "8:4", "7:1", "7:33", "7:", ":4", "x:4", "7:4:1", "-7:4",
    ] {
        assert!(parse(Some(bad)).is_err(), "{bad}");
    }
    // Needs dspark and the window; not read while spec is off.
    let on = (ENV_SPEC_LOOKUP, "7:4");
    assert!(SpecConfig::parse(env(&[(ENV_SPEC, "dspark"), on])).is_err());
    assert!(
        SpecConfig::parse(env(&[(ENV_SPEC, "ngram"), (ENV_SPEC_WINDOW, "p:0.8"), on])).is_err()
    );
    assert!(SpecConfig::parse(env(&[on])).unwrap().lookup.is_none());
}

#[test]
fn needs_graphs_and_one_sequence() {
    assert!(CFG.check(1, true, 1).is_ok());
    assert!(CFG.check(1, false, 1).is_err());
    assert!(CFG.check(2, true, 1).is_err());
}

#[test]
fn continuation_takes_the_longest_match_then_the_most_recent() {
    // Suffix 1 2 3: the long match (9 1 2 3) is older than the short one (8 1 2 3).
    let h = [9, 1, 2, 3, 40, 41, 42, 8, 1, 2, 3, 50, 51, 52, 9, 1, 2, 3];
    assert_eq!(continuation(&h, 3, 2), Some(h[4..7].to_vec()));
    // Equal lengths: the most recent one.
    let h = [1, 2, 3, 40, 41, 42, 1, 2, 3, 50, 51, 52, 1, 2, 3];
    assert_eq!(continuation(&h, 3, 3), Some(h[9..12].to_vec()));
    assert_eq!(continuation(&h, 3, 4), None, "match of 3 is too short");
    // A copy that reaches the end goes on into its own output.
    let want = [50, 51, 52, 1, 2, 3, 50];
    assert_eq!(continuation(&h, 7, 3), Some(want.to_vec()));
    for empty in [&[][..], &[1], &[1, 2, 3, 4, 5]] {
        assert_eq!(continuation(empty, 2, 2), None);
    }
    assert_eq!(continuation(&[5; 12], 7, 2), Some(vec![5; 7]));
}

/// The same lookup written the slow, obvious way.
fn brute(h: &[i32], n: usize, min: usize) -> Option<Vec<i32>> {
    let at = (min..=MAX_MATCH.min(h.len().saturating_sub(1)))
        .rev()
        .find_map(|len| {
            let needle = &h[h.len() - len..];
            (0..h.len() - len)
                .rev()
                .find(|&s| &h[s..s + len] == needle)
                .map(|s| s + len)
        })?;
    let mut all = h.to_vec();
    for i in at..at + n {
        all.push(all[i]);
    }
    Some(all[h.len()..].to_vec())
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

#[test]
fn continuation_matches_the_brute_force_lookup() {
    let mut r = Rng(7);
    let mut found = 0;
    for _ in 0..4_000 {
        let (len, vocab) = (r.below(90) as usize, 1 + r.below(4));
        let h: Vec<i32> = (0..len).map(|_| r.below(vocab) as i32).collect();
        let (n, min) = (1 + r.below(7) as usize, 2 + r.below(6) as usize);
        let got = continuation(&h, n, min);
        assert_eq!(got, brute(&h, n, min), "{h:?} n={n} min={min}");
        found += usize::from(got.is_some());
    }
    assert!(found > 1_000, "{found}");
}

#[test]
fn only_a_full_window_that_agrees_grows() {
    let h = [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 1, 2, 3, 4];
    let d = vec![10, 11, 12, 13];
    let p = DRAFT_PAD;
    assert_eq!(
        CFG.widen(&h, d.clone(), 4),
        (vec![10, 11, 12, 13, 14, 15, 16], 7)
    );
    // The window was cut: unchanged width, pads after DSpark's drafts.
    for w in 1..4 {
        assert_eq!(
            CFG.widen(&h, d.clone(), w),
            (vec![10, 11, 12, 13, p, p, p], w)
        );
    }
    // DSpark disagrees with the text, or there is no history.
    let other = vec![10, 11, 99, 13];
    assert_eq!(CFG.widen(&h, other, 4), (vec![10, 11, 99, 13, p, p, p], 4));
    assert_eq!(CFG.widen(&[], d.clone(), 4).1, 4);
    // Rounds that verify every row get real tokens everywhere, never a pad.
    assert_eq!(CFG.fill(&h, &d, 7), [10, 11, 12, 13, 14, 15, 16]);
    assert_eq!(CFG.fill(&[], &d, 7), [10, 11, 12, 13, 13, 13, 13]);
    assert_eq!(CFG.fill(&h, &d, 5), [10, 11, 12, 13, 14]);
    assert_eq!(CFG.fill(&h, &d[..3], 3), [10, 11, 12]);
}

/// Whole rounds on a target that copies: wrong and right DSpark drafts, any cut, the engine's
/// accept. The emitted stream must be the target's greedy stream, in fewer rounds.
#[test]
fn rounds_emit_the_greedy_stream_with_and_without_lookup() {
    let mut r = Rng(11);
    let (mut plain, mut wide, mut grown) = (0u32, 0u32, 0u32);
    for case in 0..200 {
        let prompt: Vec<i32> = (0..60).map(|_| 100 + r.below(500) as i32).collect();
        // Greedy stream: copied spans of the prompt between fresh tokens.
        let mut stream = vec![7];
        while stream.len() < 120 {
            let a = r.below(40) as usize;
            stream.extend_from_slice(&prompt[a..a + 20]);
            stream.push(900 + r.below(50) as i32);
        }
        for on in [false, true] {
            let mut hist = prompt.clone();
            hist.push(stream[0]);
            let mut out = vec![stream[0]];
            while out.len() + 8 < stream.len() {
                let next = &stream[out.len()..];
                let mut d = next[..4].to_vec();
                if r.below(4) == 0 {
                    d[r.below(4) as usize] = 1;
                }
                let w = 1 + r.below(6).min(3) as usize;
                let k = if on { CFG.width } else { 4 };
                let (d, w) = if on { CFG.widen(&hist, d, w) } else { (d, w) };
                grown += u32::from(on && w == 7);
                assert!(cut_drafts(&d, 1, k, w).iter().all(|&t| t >= 0));
                // The verify rows are the target's greedy tokens until the first wrong draft; what
                // follows is conditioned on a wrong token, so make it junk.
                let ok = d[..w].iter().zip(next).take_while(|(a, b)| a == b).count();
                let mut v = next[..=w].to_vec();
                v[ok + 1..].fill(-7);
                let (d, v) = widen_outputs(&d, &v, 1, w, k).unwrap();
                assert_eq!((d.len(), v.len()), (k, k + 1));
                let m = (0..k).take_while(|&i| d[i] == v[i]).count();
                assert_eq!(m, ok);
                out.extend_from_slice(&v[..=m]);
                hist.extend_from_slice(&v[..=m]);
                *(if on { &mut wide } else { &mut plain }) += 1;
            }
            assert_eq!(out, stream[..out.len()], "case {case} lookup {on}");
        }
    }
    assert!(grown > 500 && wide < plain, "{grown} {wide} {plain}");
}

#[test]
fn ab_switch_changes_with_every_request() {
    assert!(AbSwitch::parse(None).unwrap().is_none());
    assert!(AbSwitch::parse(Some("")).is_err() && AbSwitch::parse(Some("0,1")).is_err());
    let mut ab = AbSwitch::parse(Some("012")).unwrap().unwrap();
    assert_eq!((ab.arm(), ab.request()), (0, 0));
    let step = |positions: Vec<i32>| crate::StepInput {
        query_start_loc: vec![0, positions.len() as i32],
        num_seqs: 1,
        positions,
        ..super::super::spec::tests::empty_step()
    };
    let mut arms = Vec::new();
    for _ in 0..4 {
        ab.observe_prefill(&step((0..5).collect()));
        ab.observe_prefill(&step((5..9).collect())); // the prompt's next chunk
        ab.observe_prefill(&step(vec![9])); // a plain decode step
        arms.push(ab.arm());
    }
    assert_eq!(arms, [0, 1, 2, 0]);
    // A prompt behind a cached prefix: the engine sends the cached part first (seed step, from 0),
    // then the prompt's own piece. One request, and none without the seed step.
    let mut ab = AbSwitch::parse(Some("012")).unwrap().unwrap();
    for i in 0..3 {
        ab.observe_prefill(&step((0..16).collect()));
        ab.observe_prefill(&step((16..20).collect()));
        assert_eq!((ab.arm(), ab.request()), (i as u8, i + 1));
    }
    ab.observe_prefill(&step((16..20).collect()));
    assert_eq!((ab.arm(), ab.request()), (2, 3));
}
