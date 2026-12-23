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
// With `SpecSolo::widths` (W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS`) the gate is open for every such round: the runner
// picks each chat's width, 0 for a weak one, which replaces the gate (W30 b1calc).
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

/// Per-chat accepted drafts per round (fed by both round commits in commit.rs), and plain steps since the last
/// shared round.
#[derive(Debug, Default)]
pub(crate) struct MultiGate {
    ewma: HashMap<u64, f32>,
    since: u32,
    pub(super) rounds: u64,
    pub(super) gated: u64,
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
        // W30 B1 per-chat widths: no gate, the runner gives a weak chat width 0 (its EWMA is still kept).
        if self.spec_solo.is_some_and(|s| s.widths) {
            self.multi_gate.rounds += 1;
            return true;
        }
        self.multi_gate.open(&ids)
    }
}
