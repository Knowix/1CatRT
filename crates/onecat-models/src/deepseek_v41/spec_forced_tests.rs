// SPDX-License-Identifier: Apache-2.0
// CPU tests of the scripted debug rounds (`spec_forced.rs`).

use super::*;

const SCRIPT: &str = r#"{"requests": [
 {"name": "A", "prompt_len": 10, "first": 7, "rounds": [
  {"pos": 10, "last": 7, "drafts": [1, 2, 3, 4], "out": [1, 2, 3, 4, 5]},
  {"pos": 15, "last": 5, "drafts": [9, 9], "out": [6], "poison": 2}]},
 {"name": "B", "prompt_len": 10, "first": 7, "rounds": [
  {"pos": 10, "last": 7, "drafts": [1, 8, 8, 8], "out": [1, 2]}]}]}"#;

/// The engine's greedy accept (`commit_mtp_round_fast_with_counts`).
fn accepted(d: &[i32], v: &[i32]) -> usize {
    d.iter().zip(v).take_while(|(a, b)| a == b).count()
}

fn forced(tag: &str) -> (SpecForced, PathBuf) {
    let dir = std::env::temp_dir().join(format!("spec_forced_{}_{tag}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("dir");
    let script = dir.join("s.json");
    std::fs::write(&script, SCRIPT).expect("script");
    let out = dir.join("out");
    let get = |k: &str| match k {
        ENV_SPEC_FORCED => Some(script.display().to_string()),
        _ => Some(out.display().to_string()),
    };
    let f = SpecForced::build(get, 4, 1).expect("build").expect("on");
    (f, dir)
}

#[test]
fn off_unless_both_variables_are_set() {
    assert!(SpecForced::build(|_| None, 4, 0).expect("off").is_none());
    assert!(
        SpecForced::build(|_| Some(" ".into()), 4, 0)
            .expect("off")
            .is_none()
    );
    let one = |k: &str| (k == ENV_SPEC_FORCED).then(|| "x".to_string());
    assert!(SpecForced::build(one, 4, 0).is_err());
}

#[test]
fn requests_advance_in_order_and_rounds_match_by_position_and_token() {
    let (mut f, dir) = forced("order");
    assert!(f.take(10, 6).is_none(), "warm-up request before the script");
    let (name, r) = f.take(10, 7).expect("A first round");
    assert_eq!((name.as_str(), r.w(), r.poison), ("A", 4, 0));
    assert!(f.take(15, 4).is_none(), "wrong last token");
    let (_, r) = f.take(15, 5).expect("A second round");
    assert_eq!((r.w(), r.poison), (2, 2));
    assert!(f.take(16, 6).is_none(), "past the script");
    assert_eq!(f.take(10, 7).expect("B").0, "B");
    assert!(
        f.take(10, 7).is_some_and(|(n, _)| n == "B"),
        "stays on the last request"
    );
    std::fs::remove_dir_all(dir).expect("clean");
}

#[test]
fn outputs_accept_exactly_the_scripted_prefix() {
    for w in 0..=4usize {
        for n in 1..=w + 1 {
            let r = ForcedRound {
                pos: 10,
                last: 7,
                drafts: vec![99; w],
                out: (1..=n as i32).collect(),
                poison: 0,
            };
            let (d, v) = r.outputs(4);
            assert_eq!((d.len(), v.len()), (4, 5));
            let j = accepted(&d, &v);
            assert_eq!(j, n - 1, "w={w} n={n}");
            assert_eq!(&v[..=j], r.out.as_slice());
        }
    }
}

#[test]
fn bad_scripts_fail() {
    let one = |round: &str| {
        let s = format!(r#"{{"requests":[{{"prompt_len":3,"first":1,"rounds":[{round}]}}]}}"#);
        parse_script(&s, 4)
    };
    assert!(one(r#"{"pos":3,"last":1,"drafts":[1],"out":[1,2]}"#).is_ok());
    assert!(one(r#"{"pos":3,"last":1,"drafts":[1],"out":[1,2,3]}"#).is_err());
    assert!(one(r#"{"pos":3,"last":1,"drafts":[1,2,3,4,5],"out":[1]}"#).is_err());
    assert!(one(r#"{"pos":3,"last":1,"drafts":[-1],"out":[1]}"#).is_err());
    assert!(
        one(r#"{"pos":3,"last":1,"drafts":[],"out":[1]}"#).is_ok(),
        "a 1-row round"
    );
    assert!(one(r#"{"pos":3,"last":1,"drafts":[],"out":[1,2]}"#).is_err());
    assert!(one(r#"{"pos":3,"last":1,"drafts":[],"out":[]}"#).is_err());
    assert!(one(r#"{"pos":3,"last":1,"drafts":[1],"out":[1],"poison":4}"#).is_err());
    assert!(parse_script(r#"{"requests":[]}"#, 4).is_err());
}

/// Poisoned entries are never complete ones, and cover every entry a rejected row can write.
#[test]
fn stale_entries_are_disjoint_from_valid_ones() {
    for ratio in [1, 2] {
        for pos in 1..40 {
            let stale = stale_entries(pos, 4, ratio);
            assert!(*stale.start() >= valid_entries(pos, ratio));
            for p in pos..=pos + 4 {
                assert!(stale.contains(&(p / ratio)));
            }
            // The last valid entry belongs to accepted positions only.
            assert!(valid_entries(pos, ratio) * ratio <= pos);
        }
    }
}

#[test]
fn row_summary_orders_top_and_sums() {
    // FP16: 0x3C00 = 1.0, 0x4000 = 2.0, 0x0000 = 0.0.
    let (top, lse) = row_summary(&[0x3C00, 0x4000, 0x0000, 0x4000]);
    assert_eq!(top, vec![[1, 0x4000], [3, 0x4000], [0, 0x3C00], [2, 0]]);
    let want = (2.0 * 2f64.exp() + 1f64.exp() + 1.0).ln();
    assert!((lse - want).abs() < 1e-9);
    let row: Vec<u16> = (0..100).map(|i| 0x3C00 + i).collect();
    let (top, _) = row_summary(&row);
    assert_eq!(top.len(), TOP);
    assert_eq!(top[0], [99, 0x3C00 + 99]);
}
