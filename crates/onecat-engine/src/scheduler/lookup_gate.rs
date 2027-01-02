// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — when a prompt-lookup round pays (`ONECAT_PROMPT_LOOKUP`), from step times measured while serving.
//
// Nothing here knows a model, a GPU count or a clock speed. For each number of writing chats the gate keeps the time and
// the tokens of the steps the engine runs anyway (plain steps, or a loaded drafter's rounds), and for each lookup shape
// its time as a multiple of that. A shape that has not run yet is priced from one number, the time of one more row as a
// share of a one-row step: 0.12 until shapes have been timed, then what they showed. `row_cost=` fixes that number,
// switches the clock off, and so makes every decision a function of the text alone.

use std::collections::HashMap;

use onecat_models::LOOKUP_MAX_CHATS;

const START_ROW_COST: f64 = 0.12;
/// A lookup must promise this much more than the step it replaces.
pub(super) const GAIN_MARGIN: f64 = 1.03;
/// Refusals in a row after which one lookup runs anyway, so that a bad early timing cannot shut the gate for good.
const PROBE_AFTER: u32 = 128;
/// Weight of the newest timing.
const ALPHA: f64 = 0.2;
/// Timings before a mean is used.
const WARM: u32 = 2;

/// Smoothed value: the first samples keep the lowest (cold starts), later ones move it at most by half.
#[derive(Debug, Default, Clone, Copy)]
struct Mean {
    value: f64,
    n: u32,
}

impl Mean {
    fn add_time(&mut self, v: f64) {
        if self.n < WARM {
            self.value = if self.n == 0 { v } else { v.min(self.value) };
        } else {
            self.value += ALPHA * (v.clamp(self.value * 0.5, self.value * 1.5) - self.value);
        }
        self.n = self.n.saturating_add(1);
    }

    fn add(&mut self, v: f64) {
        self.value += if self.n == 0 { 1.0 } else { ALPHA } * (v - self.value);
        self.n = self.n.saturating_add(1);
    }

    fn get(self) -> Option<f64> {
        (self.n >= WARM).then_some(self.value)
    }
}

/// The step in flight: `chats` writers, `rows` verify rows (padding included).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct StepShape {
    pub(super) chats: usize,
    pub(super) rows: usize,
    pub(super) lookup: bool,
}

#[derive(Debug, Default, Clone, Copy)]
struct Usual {
    us: Mean,
    tokens: Mean,
    rows: usize,
}

#[derive(Debug, Clone)]
pub(super) struct LookupGate {
    fixed: Option<f64>,
    /// Per number of writers: the steps the engine runs without a lookup.
    usual: [Usual; LOOKUP_MAX_CHATS + 1],
    /// `(writers, rows)` of a lookup round: its time over the usual step's.
    ratio: HashMap<(usize, usize), Mean>,
    refused: u32,
}

impl LookupGate {
    pub(super) fn new(row_cost: Option<f64>) -> Self {
        Self {
            fixed: row_cost,
            usual: Default::default(),
            ratio: HashMap::new(),
            refused: 0,
        }
    }

    /// `us` between the ends of two decode steps, the later one of shape `s` with `tokens` tokens.
    pub(super) fn observe(&mut self, s: StepShape, tokens: usize, us: f64) {
        let Some(usual) = self.usual.get_mut(s.chats).filter(|_| us > 0.0) else {
            return;
        };
        if !s.lookup {
            usual.us.add_time(us);
            usual.tokens.add(tokens as f64);
            usual.rows = s.rows;
        } else if let Some(base) = usual.us.get() {
            self.ratio
                .entry((s.chats, s.rows))
                .or_default()
                .add_time(us / base);
        }
    }

    /// Time of one more row over a one-row step.
    fn row_cost(&self) -> f64 {
        if let Some(c) = self.fixed {
            return c;
        }
        let (mut sum, mut n) = (START_ROW_COST, 1.0);
        for (&(chats, rows), mean) in &self.ratio {
            let Some(r) = mean.get() else { continue };
            // r = (1 + c (rows - 1)) / (1 + c (usual rows - 1)), solved for c.
            let span = (rows as f64 - 1.0) - r * (self.usual[chats].rows as f64 - 1.0);
            if span > 0.0 {
                sum += 3.0 * ((r - 1.0) / span).clamp(0.0, 1.0);
                n += 3.0;
            }
        }
        sum / n
    }

    fn ratio(&self, chats: usize, rows: usize, usual_rows: usize) -> f64 {
        if self.fixed.is_none()
            && let Some(r) = self.ratio.get(&(chats, rows)).and_then(|m| m.get())
        {
            return r;
        }
        let c = self.row_cost();
        (1.0 + c * (rows as f64 - 1.0)) / (1.0 + c * (usual_rows as f64 - 1.0))
    }

    /// Tokens of the usual step for `chats` writers; `None` while a loaded drafter's yield is not known.
    fn usual_tokens(&self, chats: usize, drafter: bool) -> Option<f64> {
        if drafter {
            self.usual[chats].tokens.get()
        } else {
            Some(chats as f64)
        }
    }

    /// What a lookup round of `rows` rows replaces: `(its time over the usual step's, tokens per chat of that step)`.
    pub(super) fn price(&self, chats: usize, drafter: bool, rows: usize) -> Option<(f64, f64)> {
        let usual = self.usual_tokens(chats, drafter)?;
        let usual_rows = if drafter {
            self.usual[chats].rows
        } else {
            chats
        };
        Some((self.ratio(chats, rows, usual_rows), usual / chats as f64))
    }

    /// The best of `options` (`(rows, expected tokens)`), if it beats the usual step of `chats` writers.
    pub(super) fn pick(
        &mut self,
        chats: usize,
        drafter: bool,
        options: &[(usize, f64)],
    ) -> Option<usize> {
        let usual = self.usual_tokens(chats, drafter)?;
        let (best, rate) = options
            .iter()
            .filter_map(|&(rows, tokens)| Some(tokens / self.price(chats, drafter, rows)?.0))
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))?;
        if rate > usual * GAIN_MARGIN {
            return Some(best);
        }
        self.refused += 1;
        (self.fixed.is_none() && self.refused >= PROBE_AFTER).then_some(best)
    }

    /// A lookup round was built.
    pub(super) fn ran(&mut self) {
        self.refused = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(chats: usize, rows: usize, lookup: bool) -> StepShape {
        StepShape {
            chats,
            rows,
            lookup,
        }
    }

    fn time(g: &mut LookupGate, s: StepShape, tokens: usize, us: f64, n: usize) {
        for _ in 0..n {
            g.observe(s, tokens, us);
        }
    }

    #[test]
    fn untimed_shapes_use_the_row_cost() {
        let mut g = LookupGate::new(None);
        // 8 rows cost 1.84 one-row steps before anything ran.
        assert_eq!(g.pick(1, false, &[(8, 2.0)]), Some(0));
        assert_eq!(g.pick(1, false, &[(8, 1.8)]), None);
        assert_eq!(g.pick(1, false, &[(8, 2.6), (4, 2.5)]), Some(1));
        let mut fixed = LookupGate::new(Some(0.5));
        time(&mut fixed, step(1, 1, false), 1, 100.0, 9);
        time(&mut fixed, step(1, 8, true), 8, 100.0, 9);
        assert_eq!(
            fixed.pick(1, false, &[(8, 4.0)]),
            None,
            "a fixed price ignores the clock"
        );
    }

    #[test]
    fn timings_replace_the_start_value() {
        let mut g = LookupGate::new(None);
        time(&mut g, step(1, 1, false), 1, 10_000.0, 5);
        time(&mut g, step(1, 8, true), 8, 30_000.0, 5);
        assert!((g.ratio(1, 8, 1) - 3.0).abs() < 1e-9);
        // (3 - 1) / 7 per row, three parts to one of the start value.
        assert!((g.row_cost() - (0.12 + 3.0 * 2.0 / 7.0) / 4.0).abs() < 1e-9);
        assert_eq!(g.pick(1, false, &[(8, 2.9)]), None);
        assert_eq!(g.pick(1, false, &[(8, 3.2)]), Some(0));
    }

    #[test]
    fn a_loaded_drafter_sets_the_bar() {
        let mut g = LookupGate::new(None);
        assert_eq!(
            g.pick(1, true, &[(8, 8.0)]),
            None,
            "its yield is not known yet"
        );
        time(&mut g, step(1, 5, false), 3, 38_000.0, 4);
        // 8 rows over 5: 1.84 / 1.48 = 1.24 drafter rounds of 3 tokens.
        assert_eq!(g.pick(1, true, &[(8, 3.6)]), None);
        assert_eq!(g.pick(1, true, &[(8, 4.0)]), Some(0));
    }

    #[test]
    fn a_shut_gate_probes_once_in_a_while() {
        let mut g = LookupGate::new(None);
        let runs = (0..PROBE_AFTER * 3).filter(|_| {
            let probe = g.pick(4, false, &[(8, 4.0)]).is_some();
            if probe {
                g.ran();
            }
            probe
        });
        assert_eq!(runs.count(), 3);
        let mut g = LookupGate::new(Some(0.12));
        assert!((0..1000).all(|_| g.pick(4, false, &[(8, 4.0)]).is_none()));
    }

    #[test]
    fn spikes_and_cold_starts_do_not_stick() {
        let mut m = Mean::default();
        for v in [90.0, 10.0, 10.0, 400.0, 10.0, 10.0, 10.0] {
            m.add_time(v);
        }
        assert!(m.get().unwrap() < 11.0, "{m:?}");
    }
}
