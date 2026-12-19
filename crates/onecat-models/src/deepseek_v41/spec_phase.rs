// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec-graphs — per-phase host wall time of the DeepSeek-V4.1 spec rounds.
//
// Off by default. `ONECAT_DSV41_SPEC_PHASES=1` (read once when spec decoding is built) splits
// every verify round into five back-to-back spans and logs their means on rank 0 with the
// acceptance line (`ONECAT_DSV41_SPEC_LOG` period and at exit), graph and eager rounds apart:
//
// - host_pre:   slot hand-over and the draft meta staging (host work, async uploads queued);
// - draft:      the DSpark drafter (graph replay or eager forward) up to its drafts D2H + sync;
// - host_mid:   the verify step build and its upload (`prepare_verify_replay` / `prepare_step_phys`);
// - verify_fwd: the target forward of `B * (K+1)` rows, ended by one extra stream sync (timer on
//               only) so the span covers the GPU work and not just the enqueue;
// - finish:     the c2 snapshot, the greedy argmax (with its TP gather) and the tokens D2H.
//
// The spans sum to the round time of `mean_round_ms`. Comm inside the verify forward is not split
// out: the collectives run inside the captured verify graph and `onecat_ops` has no event timer.
// With the timer off every hook is one branch on a `bool` and no extra sync is issued.

use std::time::Instant;

use anyhow::{Result, bail};
use onecat_ops::OnecatStream;
use onecat_ops::mem as ops_mem;

use super::DeepseekV41Rank;

pub const ENV_SPEC_PHASES: &str = "ONECAT_DSV41_SPEC_PHASES";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    HostPre = 0,
    Draft = 1,
    HostMid = 2,
    VerifyFwd = 3,
    Finish = 4,
}

pub const NUM_PHASES: usize = 5;
const PHASE_NAMES: [&str; NUM_PHASES] = ["host_pre", "draft", "host_mid", "verify_fwd", "finish"];

/// Sums of the phase spans per round kind (`[eager, graph]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhaseTimer {
    on: bool,
    last: Option<Instant>,
    sums_ms: [[f64; NUM_PHASES]; 2],
    rounds: [u64; 2],
}

impl PhaseTimer {
    /// `None`, empty, `0` or `off` = off; `1` or `on` = on.
    pub fn parse(v: Option<&str>) -> Result<Self> {
        let on = match v.map(str::trim) {
            None | Some("" | "0" | "off") => false,
            Some("1" | "on") => true,
            Some(v) => bail!("{ENV_SPEC_PHASES}={v}: expected 0 or 1"),
        };
        Ok(Self {
            on,
            ..Self::default()
        })
    }

    #[inline]
    pub fn on(&self) -> bool {
        self.on
    }

    /// Starts a round (the first span begins now).
    #[inline]
    pub fn start(&mut self) {
        if self.on {
            self.last = Some(Instant::now());
        }
    }

    /// Closes the span of `p` (from the previous mark or the start) and opens the next one.
    #[inline]
    pub fn mark(&mut self, p: Phase, graph: bool) {
        if let Some(t) = self.last {
            let now = Instant::now();
            self.add_ms(p, graph, (now - t).as_secs_f64() * 1e3);
            self.last = Some(now);
        }
    }

    /// Ends a started round (counts it); a round that failed midway is never counted.
    #[inline]
    pub fn end_round(&mut self, graph: bool) {
        if self.last.take().is_some() {
            self.rounds[usize::from(graph)] += 1;
        }
    }

    pub fn add_ms(&mut self, p: Phase, graph: bool, ms: f64) {
        self.sums_ms[usize::from(graph)][p as usize] += ms;
    }

    pub fn rounds(&self, graph: bool) -> u64 {
        self.rounds[usize::from(graph)]
    }

    /// Mean ms per round of each phase for one round kind (zeros before the first round).
    pub fn means_ms(&self, graph: bool) -> [f64; NUM_PHASES] {
        let i = usize::from(graph);
        let n = self.rounds[i].max(1) as f64;
        self.sums_ms[i].map(|s| s / n)
    }

    /// `graph rounds=N host_pre=.. .. total=.. | eager rounds=M ..`; kinds with no round skipped.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        for (graph, kind) in [(true, "graph"), (false, "eager")] {
            let n = self.rounds(graph);
            if n == 0 {
                continue;
            }
            let means = self.means_ms(graph);
            let mut s = format!("{kind} rounds={n}");
            for (name, m) in PHASE_NAMES.iter().zip(means) {
                s.push_str(&format!(" {name}={m:.3}"));
            }
            s.push_str(&format!(" total={:.3}", means.iter().sum::<f64>()));
            parts.push(s);
        }
        if parts.is_empty() {
            "no timed rounds".to_string()
        } else {
            parts.join(" | ")
        }
    }
}

impl DeepseekV41Rank {
    #[inline]
    pub(super) fn spec_phase_start(&mut self) {
        if let Some(s) = self.spec.as_mut() {
            s.phases.start();
        }
    }

    #[inline]
    pub(super) fn spec_phase(&mut self, p: Phase, graph: bool) {
        if let Some(s) = self.spec.as_mut() {
            s.phases.mark(p, graph);
        }
    }

    #[inline]
    pub(super) fn spec_phase_end(&mut self, graph: bool) {
        if let Some(s) = self.spec.as_mut() {
            s.phases.end_round(graph);
        }
    }

    /// Timer on: waits for the queued GPU work so the span closed next covers it. Off: no-op.
    #[inline]
    pub(super) fn spec_phase_sync(&self, stream: OnecatStream) -> Result<()> {
        if self.spec.as_ref().is_some_and(|s| s.phases.on()) {
            ops_mem::stream_sync(stream)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_is_off_by_default_and_strict() {
        for v in [None, Some(""), Some("0"), Some(" off ")] {
            assert!(!PhaseTimer::parse(v).unwrap().on(), "{v:?}");
        }
        for v in [Some("1"), Some("on")] {
            assert!(PhaseTimer::parse(v).unwrap().on(), "{v:?}");
        }
        assert!(PhaseTimer::parse(Some("2")).is_err());
    }

    #[test]
    fn off_timer_records_nothing() {
        let mut t = PhaseTimer::parse(None).unwrap();
        t.start();
        t.mark(Phase::Draft, true);
        t.end_round(true);
        assert_eq!(t, PhaseTimer::default());
        assert_eq!(t.summary(), "no timed rounds");
    }

    #[test]
    fn on_timer_counts_rounds_per_kind() {
        let mut t = PhaseTimer::parse(Some("1")).unwrap();
        for graph in [true, true, false] {
            t.start();
            for p in [
                Phase::HostPre,
                Phase::Draft,
                Phase::HostMid,
                Phase::VerifyFwd,
                Phase::Finish,
            ] {
                t.mark(p, graph);
            }
            t.end_round(graph);
        }
        assert_eq!((t.rounds(true), t.rounds(false)), (2, 1));
        // A mark without a start (failed round) adds nothing and is not counted.
        t.mark(Phase::Draft, true);
        t.end_round(true);
        assert_eq!(t.rounds(true), 2);
    }

    #[test]
    fn means_and_summary_match_the_sums() {
        let mut t = PhaseTimer::parse(Some("1")).unwrap();
        let spans = [1.0, 4.6, 1.5, 64.0, 0.9];
        for _ in 0..2 {
            t.start();
            for (p, ms) in [
                Phase::HostPre,
                Phase::Draft,
                Phase::HostMid,
                Phase::VerifyFwd,
                Phase::Finish,
            ]
            .into_iter()
            .zip(spans)
            {
                t.add_ms(p, true, ms);
            }
            t.end_round(true);
        }
        assert_eq!(t.means_ms(true), spans);
        assert_eq!(t.means_ms(false), [0.0; NUM_PHASES]);
        assert_eq!(
            t.summary(),
            "graph rounds=2 host_pre=1.000 draft=4.600 host_mid=1.500 verify_fwd=64.000 \
             finish=0.900 total=72.000"
        );
    }
}
