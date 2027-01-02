// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-long-spec — solo draft rounds above 16,384 tokens through long verify graphs (W27, off by default).
//
// `ONECAT_DSV41_SPEC_LONG` (unset / `0` / `off` = off, `1` / `on` = on, anything else stops the load):
//   The verify graphs are captured at 16,384 tokens (`spec_graph.rs`, the indexer's Mode A / Mode B threshold, one
//   algorithm per graph), so a round longer than that ran eager, and solo drafting (`spec_solo.rs`) ran none at all.
//   With the switch on the engine captures every verify width once more at each long KV length the runner lists
//   (today the one length of the long decode graphs, `ONECAT_DSV41_LONG_GRAPHS`; W28's list later, FOR-W28.md), keyed
//   `long_verify_graph_key(tier, verify key)`. A round whose verify rows reach past 16,384 replays the verify graph of
//   the smallest listed length that holds them; the draft and sync graphs work on the drafter's own 256-position ring
//   and are the same at every length. The solo cap (`SpecSolo::max_kv`) becomes the longest listed length.
// Needs: `ONECAT_DSV41_SPEC=dspark`, `ONECAT_DSV41_SPEC_GRAPHS=1` with CUDA graphs on, `ONECAT_DSV41_SPEC_SOLO`, and
// long decode graphs (`ONECAT_DSV41_LONG_GRAPHS=1`, MAX_CONTEXT above 16,384). Without any of them a set switch stops
// the load (as CP-50 ON-5 for `SPEC_SOLO`). Off: no key, no capture, no decision changes.
// Tokens: a long round verifies greedily, as a short one; the verify rows run the same Mode B kernels as eager and as
// the long decode graphs. Rows 2..5 against 1-row plain steps can still part at near-ties (rounding), as below 16K.

use anyhow::{Result, bail};
use tracing::info;

use crate::{MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, long_verify_graph_key};

use super::DeepseekV41Rank;
use super::spec::{Dsv41Spec, SpecMode};
use super::spec_graph::SPEC_GRAPH_MAX_KV_LEN;

pub const ENV_SPEC_LONG: &str = "ONECAT_DSV41_SPEC_LONG";

/// Unset, empty, `0` or `off` = off; `1` or `on` = on; anything else is refused.
pub fn parse_spec_long(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(x) => bail!("{ENV_SPEC_LONG}={x}: expected 0/off or 1/on"),
    }
}

/// The long lengths a load may use: every one above the verify graphs' own length, ascending, at most
/// `LONG_VERIFY_MAX_TIERS`. `long_lens` = the long decode graphs' lengths (0 = none).
pub fn long_verify_lens(long_lens: &[i32]) -> Result<Vec<i32>> {
    let mut v: Vec<i32> = long_lens
        .iter()
        .copied()
        .filter(|&l| l > SPEC_GRAPH_MAX_KV_LEN)
        .collect();
    v.sort_unstable();
    v.dedup();
    if v.len() > crate::LONG_VERIFY_MAX_TIERS {
        bail!(
            "{ENV_SPEC_LONG}: {} long lengths, at most {}",
            v.len(),
            crate::LONG_VERIFY_MAX_TIERS
        );
    }
    Ok(v)
}

/// Reads the switch (`get`) and, when on, arms the spec state with the long lengths; a missing prerequisite stops
/// the load. `long_lens`: the long decode graphs' capture lengths of this load (`resolve_capture_lens`).
pub fn attach(
    spec: Option<&mut Dsv41Spec>,
    long_lens: &[i32],
    rank: usize,
    get: impl Fn(&str) -> Option<String>,
) -> Result<()> {
    let mut spec = spec;
    if let Some(h) = spec.as_mut().and_then(|s| s.host.as_mut()) {
        h.set_long_lens(long_lens)?; // #87 prompt lookup
    }
    if !parse_spec_long(get(ENV_SPEC_LONG).as_deref())? {
        return Ok(());
    }
    let Some(spec) = spec.filter(|s| s.cfg.mode == SpecMode::Dspark) else {
        bail!("{ENV_SPEC_LONG}=1 needs ONECAT_DSV41_SPEC=dspark");
    };
    if spec.solo.is_none() {
        bail!("{ENV_SPEC_LONG}=1 needs ONECAT_DSV41_SPEC_SOLO (ring or lean)");
    }
    let lens = long_verify_lens(long_lens)?;
    if lens.is_empty() {
        bail!(
            "{ENV_SPEC_LONG}=1 needs long decode graphs (ONECAT_DSV41_LONG_GRAPHS=1, MAX_CONTEXT above {SPEC_GRAPH_MAX_KV_LEN})"
        );
    }
    let Some(g) = spec.graphs.as_mut() else {
        bail!("{ENV_SPEC_LONG}=1 needs ONECAT_DSV41_SPEC_GRAPHS=1 with CUDA graphs on");
    };
    if rank == 0 {
        info!(
            long_kv_lens = ?lens,
            "W27 long verify graphs ({ENV_SPEC_LONG}): every verify width captured again at each length; a round above \
             {SPEC_GRAPH_MAX_KV_LEN} tokens replays the smallest that fits; solo rounds up to {} tokens",
            lens[lens.len() - 1]
        );
    }
    g.long_lens = lens;
    Ok(())
}

/// Which verify graph a round of length `round_kv` (`max(base) + w + 1`) replays: `(None, short)` for the verify
/// graphs' own length (also when nothing holds it: the caller's cap check sends that round eager), or
/// `(Some(t), long_lens[t])` for the smallest long length that holds it.
pub fn verify_tier(round_kv: i32, short: i32, long_lens: &[i32]) -> (Option<usize>, i32) {
    if round_kv <= short {
        return (None, short);
    }
    long_lens
        .iter()
        .position(|&l| round_kv <= l)
        .map_or((None, short), |t| (Some(t), long_lens[t]))
}

/// The key to look up or launch for `key` in a round of tier `tier`: verify keys move to their long twin, draft and
/// sync keys stay.
pub fn tier_key(tier: Option<usize>, key: u64) -> u64 {
    match tier {
        Some(t) if (MTP_VERIFY_GRAPH_BASE..MTP_SYNC_GRAPH_BASE).contains(&key) => {
            long_verify_graph_key(t, key)
        }
        _ => key,
    }
}

/// Longest round the verify graphs hold: the longest long length, else the short cap.
pub fn verify_kv_cap(short: i32, long_lens: &[i32]) -> i32 {
    long_lens.last().copied().unwrap_or(short).max(short)
}

impl DeepseekV41Rank {
    /// `ModelRunner::spec_long_verify_kv_lens`.
    pub(super) fn spec_long_lens(&self) -> Vec<i32> {
        self.spec
            .as_ref()
            .and_then(|s| s.graphs.as_ref())
            .map_or_else(Vec::new, |g| g.long_lens.clone())
    }

    /// `ModelRunner::set_spec_verify_capture_kv`.
    pub(super) fn spec_long_set_capture_kv(&mut self, kv: Option<i32>) {
        self.host_set_capture_kv(kv);
        if let Some(g) = self.spec.as_mut().and_then(|s| s.graphs.as_mut()) {
            g.capture_kv = kv;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MTP_DRAFT_GRAPH_BASE, spec_graph_key};

    const SHORT: i32 = 16_384;

    #[test]
    fn parse_values() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" off ")] {
            assert!(!parse_spec_long(off).unwrap(), "{off:?}");
        }
        for on in [Some("1"), Some("on"), Some(" 1 ")] {
            assert!(parse_spec_long(on).unwrap(), "{on:?}");
        }
        for bad in ["2", "yes", "On", "true", "262144"] {
            assert!(parse_spec_long(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn lengths_above_the_short_cap_ascending() {
        assert_eq!(long_verify_lens(&[0]).unwrap(), Vec::<i32>::new());
        assert_eq!(long_verify_lens(&[16_384]).unwrap(), Vec::<i32>::new());
        assert_eq!(long_verify_lens(&[262_144]).unwrap(), vec![262_144]);
        assert_eq!(
            long_verify_lens(&[1_048_576, 0, 262_144, 262_144]).unwrap(),
            vec![262_144, 1_048_576]
        );
        let nine: Vec<i32> = (1..=9).map(|i| SHORT + i).collect();
        assert!(long_verify_lens(&nine).is_err());
    }

    #[test]
    fn tier_choice_at_every_boundary() {
        let two = [262_144, 1_048_576];
        for (kv, want) in [
            (1, (None, SHORT)),
            (16_384, (None, SHORT)),
            (16_385, (Some(0), 262_144)),
            (262_144, (Some(0), 262_144)),
            (262_145, (Some(1), 1_048_576)),
            (1_048_576, (Some(1), 1_048_576)),
            (1_048_577, (None, SHORT)),
        ] {
            assert_eq!(verify_tier(kv, SHORT, &two), want, "kv {kv}");
        }
        // Off (no long lengths): exactly the old rule, the short cap only.
        for kv in [1, 16_384, 16_385, 300_000] {
            assert_eq!(verify_tier(kv, SHORT, &[]), (None, SHORT), "kv {kv}");
        }
        assert_eq!(verify_kv_cap(SHORT, &[]), SHORT);
        assert_eq!(verify_kv_cap(SHORT, &two), 1_048_576);
        assert_eq!(verify_kv_cap(8_192, &[]), 8_192);
    }

    fn env(
        spec: &'static str,
        solo: &'static str,
        graphs: &'static str,
        long: &'static str,
    ) -> impl Fn(&str) -> Option<String> {
        use super::super::spec::ENV_SPEC_DSPARK_ALLOW;
        use super::super::spec_solo::ENV_SPEC_SOLO;
        move |k: &str| {
            let v = match k {
                "ONECAT_DSV41_SPEC" => spec,
                ENV_SPEC_DSPARK_ALLOW => "1",
                ENV_SPEC_SOLO => solo,
                "ONECAT_DSV41_SPEC_GRAPHS" => graphs,
                ENV_SPEC_LONG => long,
                _ => return None,
            };
            (!v.is_empty()).then(|| v.to_string())
        }
    }

    /// The spec state of a load (`cudagraph` on) after `attach` with `long_lens`.
    fn load(
        get: impl Fn(&str) -> Option<String>,
        cudagraph: bool,
        long_lens: &[i32],
    ) -> Result<Option<Dsv41Spec>> {
        use super::super::spec::SpecConfig;
        let mut spec =
            Dsv41Spec::build_with(SpecConfig::parse(&get)?, 0, 5, 32, true, cudagraph, &get)?;
        attach(spec.as_mut(), long_lens, 1, &get)?;
        Ok(spec)
    }

    fn lens(s: &Option<Dsv41Spec>) -> Vec<i32> {
        s.as_ref()
            .and_then(|s| s.graphs.as_ref())
            .map_or_else(Vec::new, |g| g.long_lens.clone())
    }

    #[test]
    fn off_changes_nothing() {
        for long in ["", "0", "off"] {
            let s = load(env("dspark", "lean", "1", long), true, &[262_144]).unwrap();
            assert_eq!(lens(&s), Vec::<i32>::new(), "{long:?}");
            let g = s.as_ref().unwrap().graphs.as_ref().unwrap();
            assert_eq!((g.capture_kv, g.long_rounds), (None, 0));
            assert_eq!(
                g.summary(),
                "graph_rounds=0 eager_rounds=0 eager_over_cap=0"
            );
            // Unset switch beside drafting off, ngram, eager rounds or no long graphs: loads as before.
            assert!(load(env("", "", "", long), true, &[]).unwrap().is_none());
            assert!(load(env("dspark", "", "1", long), true, &[0]).is_ok());
            assert!(load(env("dspark", "ring", "0", long), false, &[262_144]).is_ok());
        }
    }

    #[test]
    fn on_arms_the_long_lengths() {
        let s = load(env("dspark", "lean", "1", "1"), true, &[262_144]).unwrap();
        assert_eq!(lens(&s), vec![262_144]);
        let g = s.as_ref().unwrap().graphs.as_ref().unwrap();
        assert_eq!(
            g.summary(),
            "graph_rounds=0 eager_rounds=0 eager_over_cap=0 long_rounds=0"
        );
        let s = load(
            env("dspark", "ring", "1", "on"),
            true,
            &[1_048_576, 262_144],
        )
        .unwrap();
        assert_eq!(lens(&s), vec![262_144, 1_048_576]);
    }

    #[test]
    fn on_refuses_a_load_that_cannot_use_it() {
        let refuse = |get, cudagraph, long_lens: &[i32]| load(get, cudagraph, long_lens).is_err();
        assert!(
            refuse(env("", "", "", "1"), true, &[262_144]),
            "drafting off"
        );
        assert!(
            refuse(env("dspark", "", "1", "1"), true, &[262_144]),
            "no solo"
        );
        assert!(
            refuse(env("dspark", "lean", "1", "1"), true, &[0]),
            "no long graphs"
        );
        assert!(
            refuse(env("dspark", "lean", "1", "1"), true, &[16_384]),
            "long = short"
        );
        assert!(
            refuse(env("dspark", "lean", "0", "1"), false, &[262_144]),
            "eager rounds"
        );
        assert!(
            refuse(env("dspark", "lean", "1", "1"), false, &[262_144]),
            "CUDA graphs off"
        );
        assert!(
            refuse(env("dspark", "lean", "1", "yes"), true, &[262_144]),
            "bad value"
        );
        assert!(
            refuse(env("dspark", "lean", "1", "2"), true, &[262_144]),
            "bad value"
        );
    }

    #[test]
    fn solo_cap_follows_the_longest_length() {
        use super::super::spec_solo::runner_spec_solo;
        let cap = |long: &'static str, long_lens: &[i32]| {
            let s = load(env("dspark", "lean", "1", long), true, long_lens).unwrap();
            runner_spec_solo(s.as_ref(), 262_144).unwrap().max_kv
        };
        assert_eq!(cap("", &[262_144]), 16_384, "off: the short cap, as before");
        assert_eq!(cap("1", &[262_144]), 262_144);
        assert_eq!(cap("1", &[1_048_576, 262_144]), 1_048_576);
    }

    /// The round's own composition (`spec_graph_round`): tier, cap, then `plan_graph_round` with mapped keys.
    #[test]
    fn rounds_replay_the_long_verify_graph_only_where_it_was_captured() {
        use super::super::spec_graph::{EagerWhy, plan_graph_round};
        use crate::MTP_SYNC_GRAPH_BASE as SYNC;
        let (b1, k) = (1, 4);
        let short: Vec<u64> = [MTP_DRAFT_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, SYNC]
            .iter()
            .map(|&base| spec_graph_key(base, b1, k, k))
            .collect();
        let long_v = long_verify_graph_key(0, spec_graph_key(MTP_VERIFY_GRAPH_BASE, b1, k, k));
        let plan = |base_kv: i32, long_lens: &[i32], captured: &[u64]| {
            let round_kv = base_kv + k as i32 + 1;
            let (tier, cap) = verify_tier(round_kv, SHORT, long_lens);
            plan_graph_round(Some(b1), 1, k, k, round_kv, cap, |key| {
                captured.contains(&tier_key(tier, key))
            })
        };
        let mut all = short.clone();
        all.push(long_v);
        // Off (no long lengths): as before, a round past 16,384 runs eager.
        assert_eq!(plan(16_379, &[], &short), Ok(1));
        assert_eq!(plan(16_380, &[], &short), Err(EagerWhy::OverCap));
        assert_eq!(plan(100_000, &[], &all), Err(EagerWhy::OverCap));
        // On: past 16,384 the long verify graph with the short draft and sync graphs.
        assert_eq!(plan(16_380, &[262_144], &all), Ok(1));
        assert_eq!(plan(262_139, &[262_144], &all), Ok(1));
        assert_eq!(plan(262_140, &[262_144], &all), Err(EagerWhy::OverCap));
        // A long verify graph missing (any rank): eager, never the short graph at a long length.
        assert_eq!(
            plan(100_000, &[262_144], &short),
            Err(EagerWhy::NotCaptured)
        );
        // Short rounds never look at the long graph.
        assert_eq!(plan(1_000, &[262_144], &short), Ok(1));
    }

    #[test]
    fn only_verify_keys_move() {
        for (b, k, max_k) in [(1, 4, 4), (1, 3, 4), (1, 1, 4), (5, 2, 2)] {
            let v = spec_graph_key(MTP_VERIFY_GRAPH_BASE, b, k, max_k);
            let d = spec_graph_key(MTP_DRAFT_GRAPH_BASE, b, k, max_k);
            let s = spec_graph_key(MTP_SYNC_GRAPH_BASE, b, k, max_k);
            assert_eq!(tier_key(None, v), v);
            assert_eq!(tier_key(Some(0), v), long_verify_graph_key(0, v));
            assert_ne!(tier_key(Some(0), v), tier_key(Some(1), v));
            for t in [None, Some(0), Some(3)] {
                assert_eq!(tier_key(t, d), d, "draft keys stay");
                assert_eq!(tier_key(t, s), s, "sync keys stay");
            }
        }
    }

    /// stack-fast17 (#66 + #67, FOR-W27.md s3): for the list init.rs passes (W28's mid lengths, then the long set),
    /// the decode pick (`GraphKvLimits::pick`) and the verify pick (`verify_tier`) name the same capture length at
    /// every boundary, and both run eager above the longest.
    #[test]
    fn decode_and_verify_picks_agree_on_w28s_lengths() {
        use crate::{GraphKvLimits, LONG_DECODE_GRAPH_BASE, mid_graph_key};
        for (long, mid) in [
            (0, [0, 0]),
            (262_144, [0, 0]),
            (1_048_576, [65_536, 262_144]),
            (1_048_576, [262_144, 0]),
            (1_048_576, [16_385, 0]),
        ] {
            let lim = GraphKvLimits {
                mid,
                ..GraphKvLimits::new(SHORT, long)
            };
            let lens: Vec<i32> = mid
                .iter()
                .copied()
                .chain([long])
                .filter(|&l| l > 0)
                .collect();
            let lens = long_verify_lens(&lens).unwrap();
            let mut kvs = vec![1, SHORT, SHORT + 1];
            for &l in &lens {
                kvs.extend([l - 1, l, l + 1]);
            }
            for kv in kvs {
                let decode = lim.pick(&[1], 1, kv).map(|k| match k {
                    1 => SHORT,
                    k if k == LONG_DECODE_GRAPH_BASE + 1 => long,
                    k => (0..2)
                        .find(|&t| mid_graph_key(t, 1) == k)
                        .map(|t| mid[t])
                        .unwrap(),
                });
                let (tier, len) = verify_tier(kv, SHORT, &lens);
                let verify = (kv <= SHORT || tier.is_some()).then_some(len);
                assert_eq!(decode, verify, "long {long} mid {mid:?} kv {kv}");
            }
        }
    }
}
