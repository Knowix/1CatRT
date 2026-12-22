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
//                        its own rounds have rewritten it, never other tokens: every draft is verified).
//
// What the runner changes with the switch on:
//   - `mtp_max_batch()` = 1: spec graphs for bucket 1 only (no 2/4/5-chat verify graphs, less VRAM);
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
    !(mode.is_some_and(SoloMode::lean) && pure_decode && rows > 1)
}

/// Draft rows the engine captures spec graphs for and the scheduler may put in one round.
pub fn draft_batch(mode: Option<SoloMode>, max_batch: usize) -> usize {
    if mode.is_some() {
        max_batch.min(1)
    } else {
        max_batch
    }
}

/// `ModelRunner::mtp_max_batch` of the DeepSeek runner (`max_batch` stays the physical slot count).
pub fn runner_draft_batch(spec: Option<&Dsv41Spec>) -> usize {
    spec.map_or(0, |s| draft_batch(s.solo, s.max_batch))
}

/// `ModelRunner::spec_solo` of the DeepSeek runner. Graph rounds stop at the verify graphs' capture length;
/// eager rounds (spec graphs off) have no cap.
pub fn runner_spec_solo(
    spec: Option<&Dsv41Spec>,
    graph_max_kv_len: i32,
) -> Option<crate::SpecSolo> {
    let s = spec?;
    let max_kv = if s.graphs.is_some() {
        super::spec_graph::spec_graph_kv_cap(graph_max_kv_len).max(0) as usize
    } else {
        usize::MAX
    };
    Some(crate::SpecSolo {
        lean: s.solo?.lean(),
        max_kv,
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

    #[test]
    fn draft_batch_is_one_when_on() {
        assert_eq!(draft_batch(None, 5), 5);
        assert_eq!(draft_batch(Some(SoloMode::Ring), 5), 1);
        assert_eq!(draft_batch(Some(SoloMode::Lean), 1), 1);
        assert_eq!(draft_batch(Some(SoloMode::Lean), 0), 0);
    }
}
