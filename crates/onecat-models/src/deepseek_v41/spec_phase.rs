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
// The five spans sum to the round time of `mean_round_ms` (`total=`). Two more spans cover the time
// between rounds, attributed to the kind of the round before them:
//
// - sync: `execute_mtp_sync` of that round (slot hand-over, c2 + Engram commit, the drafter ctx
//         commit graph or its eager twin), ended by one extra stream sync (timer on only);
// - gap:  the rest of the time from the end of that round to the start of the next one (engine
//         and scheduler). A normal (prefill / decode) step in between drops the gap.
//
// Comm inside the verify forward is not split out: the collectives run inside the captured verify
// graph and `onecat_ops` has no event timer. With the timer off every hook is one branch on a
// `bool` and no extra sync is issued.

use std::time::Instant;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, GraphCache, OnecatStream, Session};

use crate::MtpSyncInput;

use super::DeepseekV41Rank;

pub const ENV_SPEC_PHASES: &str = "ONECAT_DSV41_SPEC_PHASES";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    HostPre = 0,
    Draft = 1,
    HostMid = 2,
    VerifyFwd = 3,
    Finish = 4,
    Sync = 5,
    Gap = 6,
}

/// Spans inside a round (`total=` sums these).
pub const ROUND_PHASES: usize = 5;
pub const NUM_PHASES: usize = 7;
const PHASE_NAMES: [&str; NUM_PHASES] = [
    "host_pre",
    "draft",
    "host_mid",
    "verify_fwd",
    "finish",
    "sync",
    "gap",
];

/// Sums and counts of the phase spans per round kind (`[eager, graph]`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PhaseTimer {
    on: bool,
    last: Option<Instant>,
    sums_ms: [[f64; NUM_PHASES]; 2],
    counts: [[u64; NUM_PHASES]; 2],
    rounds: [u64; 2],
    /// Kind and end time of the last counted round, until the next round starts (gap).
    after_round: Option<(bool, Instant)>,
    /// Sync time spent since that round ended (taken out of the gap).
    sync_since_ms: f64,
    sync_t0: Option<Instant>,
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

    /// Starts a round (the first span begins now) and closes the gap after the previous one.
    #[inline]
    pub fn start(&mut self) {
        if self.on {
            self.start_at(Instant::now());
        }
    }

    fn start_at(&mut self, now: Instant) {
        if let Some((graph, t)) = self.after_round.take() {
            let gap = ((now - t).as_secs_f64() * 1e3 - self.sync_since_ms).max(0.0);
            self.add_ms(Phase::Gap, graph, gap);
        }
        self.sync_since_ms = 0.0;
        self.last = Some(now);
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
        if let Some(t) = self.last.take() {
            self.rounds[usize::from(graph)] += 1;
            self.after_round = Some((graph, t));
            self.sync_since_ms = 0.0;
        }
    }

    #[inline]
    pub fn sync_start(&mut self) {
        if self.on {
            self.sync_t0 = Some(Instant::now());
        }
    }

    /// Closes a sync span; it counts for the kind of the round it follows (none yet: dropped).
    #[inline]
    pub fn sync_end(&mut self) {
        if let Some(t0) = self.sync_t0.take() {
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some((graph, _)) = self.after_round {
                self.add_ms(Phase::Sync, graph, ms);
                self.sync_since_ms += ms;
            }
        }
    }

    /// A normal step ran: the time since the last round is no gap between two rounds.
    #[inline]
    pub fn no_gap(&mut self) {
        self.after_round = None;
        self.sync_since_ms = 0.0;
    }

    pub fn add_ms(&mut self, p: Phase, graph: bool, ms: f64) {
        let (k, i) = (usize::from(graph), p as usize);
        self.sums_ms[k][i] += ms;
        self.counts[k][i] += 1;
    }

    pub fn rounds(&self, graph: bool) -> u64 {
        self.rounds[usize::from(graph)]
    }

    pub fn count(&self, p: Phase, graph: bool) -> u64 {
        self.counts[usize::from(graph)][p as usize]
    }

    /// Mean ms of each phase per span for one round kind (zeros before the first span).
    pub fn means_ms(&self, graph: bool) -> [f64; NUM_PHASES] {
        let k = usize::from(graph);
        std::array::from_fn(|i| self.sums_ms[k][i] / self.counts[k][i].max(1) as f64)
    }

    /// `graph rounds=N host_pre=.. finish=.. total=.. sync=.. gap=.. syncs=S gaps=G | eager ..`;
    /// `total` sums the five round spans only. Kinds with no round are skipped.
    pub fn summary(&self) -> String {
        let mut parts = Vec::new();
        for (graph, kind) in [(true, "graph"), (false, "eager")] {
            let n = self.rounds(graph);
            if n == 0 {
                continue;
            }
            let means = self.means_ms(graph);
            let mut s = format!("{kind} rounds={n}");
            for (name, m) in PHASE_NAMES.iter().zip(means).take(ROUND_PHASES) {
                s.push_str(&format!(" {name}={m:.3}"));
            }
            s.push_str(&format!(
                " total={:.3}",
                means.iter().take(ROUND_PHASES).sum::<f64>()
            ));
            for (name, m) in PHASE_NAMES.iter().zip(means).skip(ROUND_PHASES) {
                s.push_str(&format!(" {name}={m:.3}"));
            }
            s.push_str(&format!(
                " syncs={} gaps={}",
                self.count(Phase::Sync, graph),
                self.count(Phase::Gap, graph)
            ));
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

    /// A normal (prefill / decode) step is being prepared: no gap until the next round ends.
    #[inline]
    pub(super) fn spec_phase_no_gap(&mut self) {
        if let Some(s) = self.spec.as_mut() {
            s.phases.no_gap();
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

    /// `spec_execute_sync` inside the timer's sync span (with its GPU work when the timer is on).
    pub(super) fn spec_execute_sync_timed(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if let Some(s) = self.spec.as_mut() {
            s.phases.sync_start();
        }
        self.spec_execute_sync(sess, comm, graph_cache, sync, stream)?;
        self.spec_phase_sync(stream)?;
        if let Some(s) = self.spec.as_mut() {
            s.phases.sync_end();
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "spec_phase_tests.rs"]
mod tests;
