// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — draft for one writing chat, plain decode for several (W27, off by default).
//
// `ONECAT_DSV41_SPEC_SOLO` (needs `ONECAT_DSV41_SPEC=dspark`):
//   unset / `0` / `off`  today's behaviour, nothing here runs.
//   `ring`               the engine drafts only while exactly one chat writes; with two or more it runs one plain
//                        step with all rows, and a chat that is alone again drafts at once. Plain steps keep the
//                        drafter context of every row (they already do in dspark mode: `spec_prepare_step` +
//                        `spec_after_forward` eager, `spec_graph_decode_capture` in graphs).
//   `lean`               as `ring`, but plain steps with 2 or more rows capture and commit nothing for the
//                        drafter: their graphs and kernels are those of a load without drafting. A chat that is
//                        alone again drafts with a partly stale 256-position ring (fewer accepted drafts until
//                        its own rounds have rewritten it; every draft is still verified).
//   anything else        the load stops, also with drafting off (CP-50 ON-5; read in `Dsv41Spec::build_with`).
// Limits (CP-50 F-6, ON-6): greedy requests only keep the tokens of plain decoding, and only up to rounding at
// near-ties; sampled requests and requests with logprobs keep a round's sampler path; no round above 16,384 tokens.
//
// What the runner changes with the switch on:
//   - the engine draws one row per round (`SpecSolo::draft_batch`): spec graphs for bucket 1 only, less VRAM;
//   - the long decode graphs (`ONECAT_DSV41_LONG_GRAPHS=1`) stay allowed with drafting on (long_graph.rs): solo
//     rounds never run above the verify graphs' capture length, so those steps are plain ones;
//   - `spec_solo()` tells the engine, which tells the scheduler (`ContinuousScheduler::with_spec_solo`).
// Tokens: a round verifies greedily as today. A plain step of 2+ rows under `lean` is the plain step of a load
// without drafting. A solo stretch runs 2-5 verify rows instead of 1 row, which can move the last bits at a
// near-tie, exactly as drafting does today (W20 unit 3).

use anyhow::{Result, bail};

use super::spec::{Dsv41Spec, SpecConfig, SpecMode};

pub const ENV_SPEC_SOLO: &str = "ONECAT_DSV41_SPEC_SOLO";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoloMode {
    /// Plain steps keep every row's drafter context.
    Ring,
    /// Plain steps of 2+ rows write no drafter context.
    Lean,
}

impl SoloMode {
    pub fn lean(self) -> bool {
        self == Self::Lean
    }
}

/// `None` = off. Anything but off / ring / lean is refused.
pub fn parse_spec_solo(v: Option<&str>) -> Result<Option<SoloMode>> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(None),
        Some("ring") => Ok(Some(SoloMode::Ring)),
        Some("lean") => Ok(Some(SoloMode::Lean)),
        Some(x) => bail!("{ENV_SPEC_SOLO}={x}: expected off, ring or lean"),
    }
}

/// The switch for this spec config; on only with the DSpark drafter (refused with ngram).
pub fn spec_solo_for(cfg: &SpecConfig, v: Option<&str>) -> Result<Option<SoloMode>> {
    let mode = parse_spec_solo(v)?;
    match (mode, cfg.mode) {
        (None, _) | (Some(_), SpecMode::Dspark) => Ok(mode),
        (Some(_), SpecMode::Off) => bail!("{ENV_SPEC_SOLO} needs ONECAT_DSV41_SPEC=dspark"),
        (Some(_), SpecMode::Ngram) => {
            bail!("{ENV_SPEC_SOLO} works with the DSpark drafter only (ONECAT_DSV41_SPEC=dspark)")
        }
    }
}

/// The switch read from the environment for `long_graph.rs` (before the spec state exists).
pub fn spec_solo_from_env() -> Result<Option<SoloMode>> {
    let cfg = SpecConfig::from_env()?;
    spec_solo_for(&cfg, std::env::var(ENV_SPEC_SOLO).ok().as_deref())
}

/// Whether a normal step writes drafter context: always, except a pure decode step of 2+ rows under `lean`.
pub fn step_commits_ctx(mode: Option<SoloMode>, pure_decode: bool, rows: usize) -> bool {
    step_commits_ctx_multi(mode, pure_decode, rows, 1)
}

/// As `step_commits_ctx`, with W30's `ONECAT_DSV41_SPEC_MULTI` (`multi` 1 = off): under `lean` a pure decode step
/// of up to `multi` rows keeps its drafter context too (its chats may draft together in the next step), rounded up
/// to a power of two: 3 writers replay the 4-row decode graph unless `ONECAT_GRAPH_EXACT_ROWS` lists 3, and the
/// graph's answer is keyed by its bucket.
pub fn step_commits_ctx_multi(
    mode: Option<SoloMode>,
    pure_decode: bool,
    rows: usize,
    multi: usize,
) -> bool {
    !(mode.is_some_and(SoloMode::lean) && pure_decode && rows > multi.max(1).next_power_of_two())
}

/// `long_graph.rs`: drafting keeps the long decode graphs off, unless solo drafting is on (no round above the
/// verify-graph length, so every long step is a plain one).
pub fn drafting_blocks_long_graphs(spec: SpecMode, solo: Option<SoloMode>) -> bool {
    spec != SpecMode::Off && solo.is_none()
}

/// Whether the decode graph of `bucket` captures and commits drafter context: not for 2+ rows under `lean`.
pub fn decode_graph_commits(spec: Option<&Dsv41Spec>, bucket: usize) -> bool {
    let multi = spec.map_or(1, |s| s.multi.writers);
    step_commits_ctx_multi(spec.and_then(|s| s.solo), true, bucket, multi)
}

/// `ModelRunner::spec_solo` of the DeepSeek runner. Graph rounds stop at the verify graphs' capture length (the
/// longest long one under `ONECAT_DSV41_SPEC_LONG`); eager rounds (spec graphs off) have no cap.
pub fn runner_spec_solo(
    spec: Option<&Dsv41Spec>,
    graph_max_kv_len: i32,
) -> Option<crate::SpecSolo> {
    let s = spec?;
    let max_kv = if let Some(g) = &s.graphs {
        let short = super::spec_graph::spec_graph_kv_cap(graph_max_kv_len);
        super::spec_long::verify_kv_cap(short, &g.long_lens).max(0) as usize
    } else {
        usize::MAX
    };
    Some(crate::SpecSolo {
        lean: s.solo?.lean(),
        max_kv,
        multi: s.multi.writers,
        widths: s.multi.widths,
        widths_pin: s.multi.pin,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(mode: &str) -> SpecConfig {
        SpecConfig::parse(|k| match k {
            "ONECAT_DSV41_SPEC" => Some(mode.to_string()),
            "ONECAT_DSV41_SPEC_K" => Some("4".to_string()),
            _ => None,
        })
        .unwrap()
    }

    #[test]
    fn parse_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" off ")] {
            assert_eq!(parse_spec_solo(off).unwrap(), None, "{off:?}");
        }
        assert_eq!(parse_spec_solo(Some("ring")).unwrap(), Some(SoloMode::Ring));
        assert_eq!(
            parse_spec_solo(Some(" lean")).unwrap(),
            Some(SoloMode::Lean)
        );
        for bad in ["1", "on", "Lean", "solo", "2"] {
            assert!(parse_spec_solo(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn dspark_only() {
        assert_eq!(
            spec_solo_for(&cfg("dspark"), Some("lean")).unwrap(),
            Some(SoloMode::Lean)
        );
        assert_eq!(spec_solo_for(&cfg("dspark"), None).unwrap(), None);
        assert!(spec_solo_for(&cfg("ngram"), Some("ring")).is_err());
        assert!(spec_solo_for(&cfg("off"), Some("ring")).is_err());
        assert_eq!(spec_solo_for(&cfg("off"), Some("off")).unwrap(), None);
        assert_eq!(spec_solo_for(&cfg("ngram"), None).unwrap(), None);
    }

    #[test]
    fn lean_skips_multi_row_plain_steps_only() {
        let (r, l) = (Some(SoloMode::Ring), Some(SoloMode::Lean));
        for rows in 1..=8 {
            for pure in [false, true] {
                assert!(step_commits_ctx(None, pure, rows));
                assert!(step_commits_ctx(r, pure, rows));
                assert_eq!(
                    step_commits_ctx(l, pure, rows),
                    !(pure && rows > 1),
                    "{rows} {pure}"
                );
            }
        }
    }

    #[test]
    fn spec_state_carries_the_switch() {
        use super::super::spec::{Dsv41Spec, ENV_SPEC_DSPARK_ALLOW};
        let env = |solo: &'static str| {
            move |k: &str| match k {
                ENV_SPEC_DSPARK_ALLOW => Some("1".to_string()),
                ENV_SPEC_SOLO => Some(solo.to_string()),
                _ => None,
            }
        };
        let build = |solo: &'static str| {
            Dsv41Spec::build_with(cfg("dspark"), 0, 5, 32, true, false, env(solo))
                .map(|s| s.unwrap())
        };
        assert_eq!(build("off").unwrap().solo, None);
        assert_eq!(build("ring").unwrap().solo, Some(SoloMode::Ring));
        let s = build("lean").unwrap();
        assert_eq!(
            (s.solo, s.max_batch),
            (Some(SoloMode::Lean), 5),
            "physical slots stay MAX_CONC"
        );
        assert!(build("yes").is_err());
        assert!(Dsv41Spec::build_with(cfg("ngram"), 0, 1, 32, true, false, env("ring")).is_err());
    }

    fn spec(spec_mode: &str, solo: &'static str, graphs: bool) -> Result<Option<Dsv41Spec>> {
        use super::super::spec::ENV_SPEC_DSPARK_ALLOW;
        let get = move |k: &str| match k {
            ENV_SPEC_DSPARK_ALLOW => Some("1".to_string()),
            ENV_SPEC_SOLO => Some(solo.to_string()),
            "ONECAT_DSV41_SPEC_GRAPHS" => Some(if graphs { "1" } else { "0" }.to_string()),
            _ => None,
        };
        Dsv41Spec::build_with(cfg(spec_mode), 0, 5, 32, true, graphs, get)
    }

    #[test]
    fn drafting_off_refuses_a_set_switch() {
        for v in ["lean", "ring", "Lean", "1", "banana"] {
            assert!(spec("off", v, false).is_err(), "{v}");
        }
        for v in ["", "0", "off", " off "] {
            assert!(spec("off", v, false).unwrap().is_none(), "{v:?}");
        }
    }

    #[test]
    fn long_graphs_beside_drafting_only_with_solo() {
        let (r, l) = (Some(SoloMode::Ring), Some(SoloMode::Lean));
        assert!(drafting_blocks_long_graphs(SpecMode::Dspark, None));
        assert!(drafting_blocks_long_graphs(SpecMode::Ngram, None));
        assert!(!drafting_blocks_long_graphs(SpecMode::Dspark, l));
        assert!(!drafting_blocks_long_graphs(SpecMode::Dspark, r));
        assert!(!drafting_blocks_long_graphs(SpecMode::Off, None));
    }

    #[test]
    fn lean_decode_graphs_commit_bucket_one_only() {
        let lean = spec("dspark", "lean", true).unwrap().unwrap();
        let ring = spec("dspark", "ring", true).unwrap().unwrap();
        let off = spec("dspark", "off", true).unwrap().unwrap();
        for b in 1..=5 {
            assert_eq!(decode_graph_commits(Some(&lean), b), b == 1, "lean {b}");
            assert!(decode_graph_commits(Some(&ring), b), "ring {b}");
            assert!(decode_graph_commits(Some(&off), b), "off {b}");
            assert!(decode_graph_commits(None, b), "no spec {b}");
        }
    }

    #[test]
    fn runner_reports_the_verify_graph_cap() {
        let lean = spec("dspark", "lean", true).unwrap().unwrap();
        let want = |max_kv| {
            Some(crate::SpecSolo {
                lean: true,
                max_kv,
                multi: 1,
                widths: false,
                widths_pin: 0,
            })
        };
        assert_eq!(runner_spec_solo(Some(&lean), 262_144), want(16_384));
        assert_eq!(runner_spec_solo(Some(&lean), 8_192), want(8_192));
        let eager = spec("dspark", "ring", false).unwrap().unwrap();
        let got = runner_spec_solo(Some(&eager), 262_144).unwrap();
        assert_eq!((got.lean, got.max_kv), (false, usize::MAX));
        let off = spec("dspark", "off", true).unwrap().unwrap();
        assert_eq!(runner_spec_solo(Some(&off), 262_144), None);
        assert_eq!(runner_spec_solo(None, 262_144), None);
    }

    #[test]
    fn draft_batch_is_one_when_on() {
        let on = Some(crate::SpecSolo {
            lean: true,
            max_kv: 16_384,
            multi: 1,
            widths: false,
            widths_pin: 0,
        });
        assert_eq!(crate::SpecSolo::draft_batch(None, 5), 5);
        assert_eq!(crate::SpecSolo::draft_batch(on, 5), 1);
        assert_eq!(crate::SpecSolo::draft_batch(on, 1), 1);
        assert_eq!(crate::SpecSolo::draft_batch(on, 0), 0);
    }
}
