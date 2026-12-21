// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefill-share — wait for a beginning another chat is reading (opt-in, default OFF).
//
// `ONECAT_PREFILL_SHARED_WAIT=1`: a waiting request whose prompt begins like one that is being read stays in
// the queue until that beginning has its state snapshot, then restores it instead of reading it again. It
// uses the queue gate that `n > 1` siblings already have. The reader gets the shared end as a checkpoint
// target, which it gets today as well when the second request is admitted.
//
// A request waits only while the other prompt is read before it anyway (arrival order, or switch A of
// `prefill_order.rs`), so its own reading would not have begun yet: the wait costs it nothing. It keeps its
// place: it counts against `max_concurrency` and is read before every prompt that arrived after it.
// In DCP mode a restored prompt reads its rest off the fast path (`prefill_order.rs`), so there the rest must
// be at most two thirds of what the wait saves.

use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

use super::prefill_order::may_be_overtaken;
use super::vision_prefix::common_multimodal_prefix_len;
use super::{ActiveSequence, ContinuousScheduler, WaitingRequest};

const ENV_SHARED_WAIT: &str = "ONECAT_PREFILL_SHARED_WAIT";
/// Shorter shared beginnings are read again.
pub(super) const MIN_SAVED_TOKENS: usize = 1_024;

pub(super) fn shared_wait_from_env() -> bool {
    static ON: OnceLock<usize> = OnceLock::new();
    let parse = |v: Option<&str>| super::prefill_order::parse_on_off(ENV_SHARED_WAIT, v);
    super::prefill_order::env_switch(&ON, ENV_SHARED_WAIT, parse) == 1
}

/// One waiting request and the running prompt it waits for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct SharedWait {
    reader: u64,
    /// Shared tokens, a whole number of blocks: the reader's snapshot position.
    boundary: usize,
    saved: usize,
}

impl ActiveSequence {
    /// Makes `at` a shared-prefix checkpoint of this prompt (idempotent, lists stay sorted).
    pub(super) fn add_split_target(&mut self, at: usize) {
        if let Ok(p) = self.periodic_checkpoints.binary_search(&at) {
            self.periodic_checkpoints.remove(p);
        }
        for list in [&mut self.checkpoint_targets, &mut self.split_checkpoints] {
            if let Err(p) = list.binary_search(&at) {
                list.insert(p, at);
            }
        }
    }
}

impl ContinuousScheduler {
    /// Overrides the env-derived switch (tests and explicit configs).
    pub fn with_prefill_shared_wait(mut self, on: bool) -> Self {
        self.prefill_shared_wait = on;
        self
    }

    /// Whether waiting request `id` stays in the queue for a beginning that is being read.
    pub(super) fn waits_for_shared_beginning(&self, id: u64) -> bool {
        self.shared_waits.get(&id).is_some_and(|h| {
            self.running
                .iter()
                .any(|s| s.req.id == h.reader && s.prompt_processed < h.boundary)
        })
    }

    /// Siblings do not age while they wait for their leader. A request that waits for a shared beginning
    /// does, so a later request cannot take its place when the wait ends.
    pub(super) fn gated_without_aging(&self, w: &WaitingRequest) -> bool {
        self.is_waiting_on_prefix_leader(w) && !self.shared_waits.contains_key(&w.req.id)
    }

    /// Decides anew, before every admission, which waiting requests wait. Requests that left the queue, and
    /// readers that finished, were cancelled or pushed out, drop out here by themselves.
    pub(super) fn refresh_shared_waits(&mut self) {
        if !self.prefill_shared_wait {
            return;
        }
        let before = std::mem::take(&mut self.shared_waits);
        let waiting = &self.waiting;
        self.shared_waited
            .retain(|id| waiting.iter().any(|w| w.req.id == *id));
        if self.waiting.is_empty()
            || self.hybrid_cache.is_none()
            || !self.allow_prefix_reuse
            || self.disable_local_prefill_prefix_reuse
            || !self.prefill_switches_allowed()
        {
            return;
        }
        let order = self.prefill_step_order(false);
        let mut waits = HashMap::new();
        for w in &self.waiting {
            if let Some((idx, wait)) = self.plan_shared_wait(w, before.get(&w.req.id), &order) {
                waits.insert(w.req.id, (idx, wait));
            }
        }
        for (id, (idx, wait)) in waits {
            self.running[idx].add_split_target(wait.boundary);
            if before.get(&id).map(|b| b.reader) != Some(wait.reader) {
                tracing::info!(
                    seq_id = id,
                    reader = wait.reader,
                    boundary = wait.boundary,
                    saved = wait.saved,
                    "W20 waits for a shared beginning"
                );
            }
            self.shared_waits.insert(id, wait);
            self.shared_waited.insert(id);
        }
    }

    /// Where request `id` goes in `running` at admission: after a wait, before every prompt still being read
    /// that arrived later (they came in while it waited), else at the end.
    pub(super) fn admission_place(&mut self, id: u64, arrived: Instant) -> usize {
        let end = self.running.len();
        if !self.shared_waited.remove(&id) {
            return end;
        }
        let later = |s: &ActiveSequence| s.is_prefilling() && s.admitted_at > arrived;
        self.running.iter().position(later).unwrap_or(end)
    }

    /// The reader (index in `running`) that will have `w`'s beginning soonest, if waiting for it pays.
    fn plan_shared_wait(
        &self,
        w: &WaitingRequest,
        before: Option<&SharedWait>,
        order: &[usize],
    ) -> Option<(usize, SharedWait)> {
        let bs = self.kv_pool.block_size().max(1);
        let prompt = &w.req.prompt_tokens;
        if w.req.prefix_leader_id.is_some()
            || !w.req.vision_images.is_empty()
            || prompt.len() <= MIN_SAVED_TOKENS
        {
            return None;
        }
        let cached = std::cell::LazyCell::new(|| self.reusable_prefix_tokens(&w.req));
        let mut best: Option<(usize, usize, SharedWait)> = None;
        let mut ahead = 0usize;
        for &idx in order {
            let peer = &self.running[idx];
            let first = ahead;
            ahead += peer.prompt_left();
            if peer.req.lora_hash() != w.req.lora_hash() || !peer.req.vision_images.is_empty() {
                continue;
            }
            let peer_prompt = &peer.req.prompt_tokens;
            let common = common_multimodal_prefix_len(peer_prompt, &[], prompt, &[]);
            let boundary = common.min(prompt.len() - 1) / bs * bs;
            // A snapshot below rows that skipped the upper layers would be stale (W16 D1 guard).
            let exact_from = self.prompt_skip_exact_from.get(&peer.req.id);
            if boundary <= peer.prompt_processed
                || boundary >= peer_prompt.len()
                || exact_from.is_some_and(|&from| boundary < from)
            {
                continue;
            }
            // Would `w`, admitted now, be read before `peer`?
            let left = prompt.len().saturating_sub(*cached);
            let fast = self.prefill_fast_track.map(|(id, _)| id);
            let short = self.prefill_short_first;
            if left <= short
                && fast != Some(peer.req.id)
                && may_be_overtaken(peer, short, &self.prefill_overtaken)
            {
                continue;
            }
            let saved = before
                .filter(|b| b.reader == peer.req.id && b.boundary == boundary)
                .map_or_else(|| boundary.saturating_sub(*cached), |b| b.saved);
            let wait = SharedWait {
                reader: peer.req.id,
                boundary,
                saved,
            };
            let to_read = first + boundary - peer.prompt_processed;
            let rest = prompt.len() - boundary;
            let dcp_slow_rest = self.kv_pool.dcp_size() > 1 && self.prefill_fast_rows > 0;
            if saved < MIN_SAVED_TOKENS || (dcp_slow_rest && 3 * rest > 2 * saved) {
                continue;
            }
            if best.as_ref().is_none_or(|b| to_read < b.0) {
                best = Some((to_read, idx, wait));
            }
        }
        best.map(|(_, idx, wait)| (idx, wait))
    }
}
