// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec — acceptance counters of the speculative rounds (moved out of spec.rs unchanged,
// except that the histogram holds the 7 drafts of a lookup round; see `trim_hist`).

use super::spec::{MAX_ROUND_K, MAX_SPEC_K};

/// The histogram as logged: `0..=MAX_SPEC_K`, longer only when a wider round was counted.
pub fn trim_hist(h: &[u64; MAX_ROUND_K + 1]) -> &[u64] {
    if h[MAX_SPEC_K + 1..].iter().all(|&n| n == 0) {
        &h[..=MAX_SPEC_K]
    } else {
        h
    }
}

/// Acceptance counters (per sequence-round) and host wall time of the verify rounds.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecStats {
    pub rounds: u64,
    pub seq_rounds: u64,
    pub proposed: u64,
    pub accepted: u64,
    /// `accept_hist[j]`: sequence-rounds that accepted `j` drafts (`j` = 0..=K).
    pub accept_hist: [u64; MAX_ROUND_K + 1],
    pub round_ms_sum: f64,
}

impl SpecStats {
    pub fn observe_seq(&mut self, k: usize, accepted: usize) {
        self.seq_rounds += 1;
        self.proposed += k as u64;
        self.accepted += accepted.min(k) as u64;
        self.accept_hist[accepted.min(k).min(MAX_ROUND_K)] += 1;
    }

    /// Fraction of offered drafts that were accepted.
    pub fn acceptance(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            self.accepted as f64 / self.proposed as f64
        }
    }

    /// Tokens emitted per sequence-round (accepted drafts + the verify's own token).
    pub fn tokens_per_round(&self) -> f64 {
        if self.seq_rounds == 0 {
            0.0
        } else {
            (self.accepted + self.seq_rounds) as f64 / self.seq_rounds as f64
        }
    }

    pub fn summary(&self) -> String {
        format!(
            "rounds={} seq_rounds={} proposed={} accepted={} acceptance={:.4} tokens_per_round={:.4} \
             accept_hist={:?} mean_round_ms={:.2}",
            self.rounds,
            self.seq_rounds,
            self.proposed,
            self.accepted,
            self.acceptance(),
            self.tokens_per_round(),
            trim_hist(&self.accept_hist),
            if self.rounds == 0 {
                0.0
            } else {
                self.round_ms_sum / self.rounds as f64
            }
        )
    }
}
