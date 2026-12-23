// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-multi-draft — scheduler side of shared draft rounds (`ONECAT_DSV41_SPEC_MULTI`, off by default).
//
// On only when the runner reports solo drafting (W27, spec_solo.rs) with `SpecSolo::multi` 2 or 3. Then 2..=multi
// writing chats share one draft round instead of one plain step, when ALL of these hold (else W27's plain step):
//   - every writer can draft (`can_draft`: drafter context ready, draft slot, no LoRA, the round fits the verify
//     graphs' length and MAX_CONTEXT, 2+ tokens left): a chat that just joined, or one past the graphs' length,
//     sends every writer to the plain step;
//   - every writer is pure greedy (no temperature / top-k sampling, no penalties or bias, no logprobs) and has no
//     token mask (tool-call grammar): the runner's common width is for greedy rounds only;
//   - the gate: the writers' mean recent accepted drafts per round (EWMA 0.3 per chat, start 1.5) is at least
//     `MULTI_THETA` (0.6 for 2 writers, 0.75 for 3), or `MULTI_PROBE` plain steps have passed since the last shared
//     round (one round then probes again). The thresholds come from W30's replay (multi-draft/tools/md_gate.py).
// With `SpecSolo::widths` (W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS`) the runner picks each chat's width, 0 for a weak
// one, and the EWMA gate above is not used. CP-89 P-2 keeps a floor instead (`open_widths`): a round verifies at least
// one draft row whatever the text is, so on text the drafter cannot follow every round costs more than the plain step
// (3 writers: 37.9 ms for 3 tokens against 28.6 ms). The floor keeps `pay`, the EWMA (0.1) of each shared round's
// tokens per ms over the plain step's by the runner's own time tables (`round_pay`), per number of writers, from
// 1.2; below `WIDTHS_FLOOR` (1.0) plain steps run, and every `MULTI_PROBE` plain steps one shared round probes, whose
// own ratio replaces `pay` (one paying probe reopens the rounds).
// Chats that are reading a prompt are not writers (as with W27). A round's own width is chosen on the GPU side from
// the drafter's probabilities (onecat-models spec_multi.rs); every token is the target's greedy token.

use std::collections::HashMap;

use onecat_models::SpecSolo;

use super::ContinuousScheduler;

/// EWMA weight of the newest round.
pub(super) const MULTI_ALPHA: f32 = 0.3;
/// EWMA of a chat with no round yet.
pub(super) const MULTI_START: f32 = 1.5;
/// Plain steps after which one shared round is tried whatever the EWMA says.
pub(super) const MULTI_PROBE: u32 = 32;

/// Gate threshold (mean accepted drafts per round) for `writers` chats.
pub(super) fn multi_theta(writers: usize) -> f32 {
    if writers <= 2 { 0.6 } else { 0.75 }
}

/// CP-89 P-2: EWMA weight of the newest round in `pay`.
pub(super) const WIDTHS_ALPHA: f32 = 0.1;
/// `pay` before the first round of a writer count.
pub(super) const WIDTHS_START: f32 = 1.2;
/// Shared rounds with per-chat widths run while `pay` is at least this (1.0 = as many tokens per ms as plain steps).
pub(super) const WIDTHS_FLOOR: f32 = 1.0;

/// Per-chat accepted drafts per round (fed by both round commits in commit.rs), and plain steps since the last
/// shared round.
#[derive(Debug, Default)]
pub(crate) struct MultiGate {
    ewma: HashMap<u64, f32>,
    since: u32,
    pub(super) rounds: u64,
    pub(super) gated: u64,
    /// CP-89 P-2: `pay[b]` of rounds of `b` writers with per-chat widths (`None` = no round yet).
    pay: [Option<f32>; 4],
    /// The round in flight is a probe (its ratio replaces `pay`).
    probing: bool,
    /// W30 B1 TEST ONLY pin: the round in flight was opened under the pin (it does not feed `pay`).
    pinned: bool,
    /// W30 B1: the floor of `b` writers is closed (plain steps); its changes and probes are logged.
    floor_closed: [bool; 4],
}

impl MultiGate {
    pub(super) fn ewma_of(&self, id: u64) -> f32 {
        self.ewma.get(&id).copied().unwrap_or(MULTI_START)
    }

    /// A round of chat `id` accepted `accepted` drafts.
    pub(super) fn observe(&mut self, id: u64, accepted: usize) {
        let e = self.ewma.entry(id).or_insert(MULTI_START);
        *e = (1.0 - MULTI_ALPHA) * *e + MULTI_ALPHA * accepted as f32;
    }

    /// Whether a shared round of these chats pays; counts a plain step when it does not.
    pub(super) fn open(&mut self, ids: &[u64]) -> bool {
        let mean = ids.iter().map(|&id| self.ewma_of(id)).sum::<f32>() / ids.len().max(1) as f32;
        if mean >= multi_theta(ids.len()) || self.since >= MULTI_PROBE {
            self.since = 0;
            self.rounds += 1;
            true
        } else {
            self.since += 1;
            self.gated += 1;
            false
        }
    }

    /// Drops chats that are gone.
    pub(super) fn retain(&mut self, live: impl Fn(u64) -> bool) {
        self.ewma.retain(|&id, _| live(id));
    }

    /// CP-89 P-2: `pay` of rounds of `b` writers.
    pub(super) fn pay_of(&self, b: usize) -> f32 {
        self.pay.get(b).copied().flatten().unwrap_or(WIDTHS_START)
    }

    /// CP-89 P-2: whether a shared round of `b` writers with per-chat widths runs; counts a plain step when not.
    pub(super) fn open_widths(&mut self, b: usize) -> bool {
        let pays = self.pay_of(b) >= WIDTHS_FLOOR;
        // W30 B1: one line when the floor of `b` writers closes or opens again, and one per probe.
        if let Some(closed) = self.floor_closed.get_mut(b)
            && *closed == pays
        {
            *closed = !pays;
            let pay = self.pay.get(b).copied().flatten().unwrap_or(WIDTHS_START);
            if pays {
                tracing::info!(
                    writers = b,
                    pay,
                    "spec widths floor open: shared rounds again"
                );
            } else {
                tracing::info!(writers = b, pay, "spec widths floor closed: plain steps");
            }
        }
        if !pays && self.since >= MULTI_PROBE {
            tracing::info!(writers = b, pay = self.pay_of(b), "spec widths floor probe");
        }
        if pays || self.since >= MULTI_PROBE {
            self.since = 0;
            self.rounds += 1;
            self.probing = !pays;
            true
        } else {
            self.since += 1;
            self.gated += 1;
            false
        }
    }

    /// CP-89 P-2: a shared round of `b` writers verified `rows` rows and accepted `accepted` drafts in all.
    pub(super) fn observe_round(&mut self, b: usize, rows: usize, accepted: usize) {
        let probing = std::mem::take(&mut self.probing);
        let Some(ratio) = onecat_models::deepseek_v41::spec_widths::round_pay(b, rows, accepted)
        else {
            return;
        };
        let old = self.pay_of(b);
        if let Some(p) = self.pay.get_mut(b) {
            *p = Some(if probing {
                ratio
            } else {
                (1.0 - WIDTHS_ALPHA) * old + WIDTHS_ALPHA * ratio
            });
        }
    }
}

impl ContinuousScheduler {
    /// Most chats per shared round; 1 = off.
    pub(super) fn spec_multi(&self) -> usize {
        SpecSolo::multi_of(self.spec_solo)
    }

    /// W30: whether `draft` (all writers, `ordinary` empty) runs one shared round instead of W27's plain step.
    pub(super) fn multi_round_ok(&mut self, draft: &[usize], ordinary: &[usize]) -> bool {
        let multi = self.spec_multi();
        if multi < 2 || !ordinary.is_empty() || !(2..=multi).contains(&draft.len()) {
            return false;
        }
        let greedy = draft.iter().all(|&i| {
            let r = &self.running[i].req;
            r.sampling.is_pure_greedy() && r.token_mask.is_none()
        });
        if !greedy {
            return false;
        }
        if self.multi_gate.ewma.len() > 4 * self.max_concurrency.max(1) {
            let live: Vec<u64> = self.running.iter().map(|s| s.req.id).collect();
            self.multi_gate.retain(|id| live.contains(&id));
        }
        let ids: Vec<u64> = draft.iter().map(|&i| self.running[i].req.id).collect();
        // W30 B1 per-chat widths: no EWMA gate, the runner gives a weak chat width 0 (its EWMA is still kept).
        // CP-89 P-2: the floor back to plain steps.
        if let Some(solo) = self.spec_solo.filter(|s| s.widths) {
            // W30 B1 TEST ONLY pin (`ONECAT_DSV41_SPEC_MULTI_WIDTHS_PIN=today:N`): the first N shared rounds are
            // opened by today's EWMA gate, as a load without per-chat widths opens them (the runner gives them
            // today's common width); they stay out of the floor's pay, so the floor starts afterwards as in a load
            // without the pin.
            let pin = u64::from(solo.widths_pin);
            if self.multi_gate.rounds < pin {
                let open = self.multi_gate.open(&ids);
                self.multi_gate.pinned = open;
                if open && self.multi_gate.rounds == pin {
                    tracing::warn!(
                        pin,
                        gated = self.multi_gate.gated,
                        "spec widths TEST PIN: last pinned shared round opened; the floor decides from the next one"
                    );
                }
                return open;
            }
            return self.multi_gate.open_widths(ids.len());
        }
        self.multi_gate.open(&ids)
    }

    /// CP-89 P-2: a committed round of 2+ chats with per-chat widths feeds the floor. `drafts` is the runner's
    /// `[b, k]` answer: a chat's drafts past its width are pads (negative), so its verify rows are its drafts + 1.
    pub(super) fn multi_round_done(&mut self, b: usize, k: usize, drafts: &[i32], accepted: usize) {
        if std::mem::take(&mut self.multi_gate.pinned) {
            return;
        }
        if b < 2 || k == 0 || drafts.len() != b * k || !self.spec_solo.is_some_and(|s| s.widths) {
            return;
        }
        let rows: usize = drafts
            .chunks(k)
            .map(|c| 1 + c.iter().take_while(|&&d| d >= 0).count())
            .sum();
        self.multi_gate.observe_round(b, rows, accepted);
    }
}
