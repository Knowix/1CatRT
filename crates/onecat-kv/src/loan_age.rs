// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — when cached history is old enough to give its room to the drafter (W29 loan).
//
// Two rules. `Keep(s)`: history unused for `s` seconds of wall time is old (`None`: never). `Auto` (ski rental):
// history is old once the drafting time a lone chat has gained, or lost waiting for the memory, since the history
// was last used reaches the time it would take to read that history again; history that never came back (a
// one-shot chat, a finished sub-agent) needs only a share of that. Either way the scheduler alone decides (on the
// coordinator); the ranks follow its hand-overs. The benefit is counted from tokens and context lengths, not from
// a wall clock, so the same requests give the same decisions.

use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};

/// Inputs of the automatic rule, as the scheduler has them at this pass.
#[derive(Debug, Clone, Copy)]
pub struct AutoAge<'a> {
    /// Drafting seconds a lone chat has gained or lost so far (monotone).
    pub benefit_s: f64,
    /// Seconds to read one block of history again.
    pub reread_s_per_block: f64,
    /// Share of its re-read time a history that never came back must wait.
    pub one_shot_weight: f64,
    /// Block hashes at which a later turn of a chat matched its cached history.
    pub returned: &'a HashSet<u64>,
    /// Wall-clock keep for history the benefit clock can no longer place.
    pub fallback: Duration,
}

/// How old cached history must be before the drafter may take its room.
#[derive(Debug, Clone, Copy)]
pub enum LoanAge<'a> {
    /// Unused for this long (`None`: never old).
    Keep(Option<Duration>),
    Auto(AutoAge<'a>),
}

impl From<Option<Duration>> for LoanAge<'static> {
    fn from(keep: Option<Duration>) -> Self {
        LoanAge::Keep(keep)
    }
}

impl LoanAge<'_> {
    fn benefit_s(&self) -> f64 {
        match self {
            LoanAge::Keep(_) => 0.0,
            LoanAge::Auto(a) => a.benefit_s,
        }
    }

    /// Whether an old-history scan can find anything.
    pub fn can_be_old(&self) -> bool {
        !matches!(self, LoanAge::Keep(None))
    }

    /// Whether `keys` holds a block at which a chat came back (`Auto` only).
    pub(crate) fn returned_in(&self, keys: &[u64]) -> bool {
        match self {
            LoanAge::Auto(a) if !a.returned.is_empty() => {
                keys.iter().any(|k| a.returned.contains(k))
            }
            _ => false,
        }
    }
}

/// Age of radix accesses from samples `(radix tick, time, benefit)`: an access with tick `t` had happened by the
/// sample whose tick is the first `>= t`.
#[derive(Debug, Default, Clone)]
pub struct LoanAgeClock {
    samples: VecDeque<(u64, Instant, f64)>,
    /// Samples were dropped by the count cap (`Auto`): ticks before the first sample are judged by the fallback.
    truncated: bool,
}

/// One sample per second of wall time at most, or per this much benefit (`Auto`).
const CLOCK_STEP: Duration = Duration::from_secs(1);
const BENEFIT_STEP_S: f64 = 0.25;
/// `Auto` keeps at most this many samples (one per second or per 0.25 s of benefit: hours of history).
const AUTO_SAMPLES: usize = 32_768;

impl LoanAgeClock {
    /// Records the current radix tick.
    pub fn note<'a>(&mut self, tick: u64, now: Instant, age: impl Into<LoanAge<'a>>) {
        let age = age.into();
        let b = age.benefit_s();
        let due = self.samples.back().is_none_or(|&(t, at, b0)| {
            t != tick
                && (now.saturating_duration_since(at) >= CLOCK_STEP || b - b0 >= BENEFIT_STEP_S)
        });
        if due {
            self.samples.push_back((tick, now, b));
        }
        match age {
            LoanAge::Keep(None) => self.samples.truncate(1),
            // Keep one sample at or before `now - keep` (it answers for every older tick) and all newer ones.
            LoanAge::Keep(Some(keep)) => {
                while self.samples.len() >= 2 && self.samples[1].1 + keep <= now {
                    self.samples.pop_front();
                }
            }
            LoanAge::Auto(_) => {
                while self.samples.len() > AUTO_SAMPLES {
                    self.samples.pop_front();
                    self.truncated = true;
                }
            }
        }
    }

    /// True only when an access with radix tick `tick` surely lies `keep` or more in the past.
    pub fn older_than(&self, tick: u64, now: Instant, keep: Option<Duration>) -> bool {
        let Some(keep) = keep else {
            return false;
        };
        self.first_at_or_after(tick)
            .is_some_and(|&(_, at, _)| at + keep <= now)
    }

    /// Whether history last used at `tick`, `blocks` long, is old under `age` (`returned`: a chat came back to it).
    pub fn is_old(
        &self,
        tick: u64,
        now: Instant,
        age: &LoanAge<'_>,
        blocks: usize,
        returned: bool,
    ) -> bool {
        match age {
            LoanAge::Keep(keep) => self.older_than(tick, now, *keep),
            LoanAge::Auto(a) => {
                let Some(&(t0, at, b0)) = self.first_at_or_after(tick) else {
                    return false;
                };
                if self.truncated && tick < t0 {
                    return at + a.fallback <= now;
                }
                let weight = if returned { 1.0 } else { a.one_shot_weight };
                a.benefit_s - b0 >= blocks as f64 * a.reread_s_per_block * weight
            }
        }
    }

    fn first_at_or_after(&self, tick: u64) -> Option<&(u64, Instant, f64)> {
        // Ticks only grow, so the samples are sorted by tick.
        self.samples
            .get(self.samples.partition_point(|&(t, _, _)| t < tick))
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }
}

#[cfg(test)]
#[path = "loan_age_tests.rs"]
mod tests;
