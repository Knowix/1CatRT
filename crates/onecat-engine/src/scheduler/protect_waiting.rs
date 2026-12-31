// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29 — `ONECAT_PREFIX_PROTECT_WAITING=1` (off by default): a request that waits for a row keeps the
// cached history its prompt matches.
//
// Without it a queued chat's history is the least recently used in the radix while it waits (it was used when
// its last turn ended), so the running chats' new blocks evict it first; when it is admitted its whole history is
// read again (W29 sim, trace C with the drafter's memory taken from the pool: 22-53 of 207 returning turns read
// their whole chat again after 138-849 s in the queue, with 26 unused blocks; trace M without a drafter: 2.59M
// tokens). The switch marks the matched prefix of every waiting request, and the restore points on it, as just
// used, every few passes: idle history (finished sub-agents, chats not in the queue) is evicted before it. It
// pins nothing, so a pool that cannot hold every waiting chat still evicts one of them: the back of the queue
// goes first, the request admitted next last.

use std::sync::OnceLock;

use super::ContinuousScheduler;
use super::prefill_order::{env_switch, parse_on_off};

pub(super) const ENV_PROTECT_WAITING: &str = "ONECAT_PREFIX_PROTECT_WAITING";
/// Passes between two refreshes (a pass is one scheduled step, milliseconds; history lives for minutes).
pub(super) const PROTECT_EVERY: u64 = 20;

pub(super) fn protect_waiting_from_env() -> bool {
    static N: OnceLock<usize> = OnceLock::new();
    env_switch(&N, ENV_PROTECT_WAITING, |v| {
        parse_on_off(ENV_PROTECT_WAITING, v)
    }) == 1
}

impl ContinuousScheduler {
    /// Sets the switch (tests and the simulation; serving reads `ONECAT_PREFIX_PROTECT_WAITING`).
    pub fn with_protect_waiting(mut self, on: bool) -> Self {
        self.protect_waiting = on;
        self
    }

    /// Marks the cached prefix of each waiting request as just used (when the queue grew, else every
    /// `PROTECT_EVERY` calls); returns the blocks marked.
    pub(super) fn protect_waiting_prefixes(&mut self) -> usize {
        if !self.protect_waiting || !self.allow_prefix_reuse {
            return 0;
        }
        if self.waiting.is_empty() {
            self.protect_passes.1 = None;
            return 0;
        }
        // A request that just joined the queue (a new newest id) is marked at once (this pass may allocate for
        // others), the rest every `PROTECT_EVERY` passes.
        let (n, seen) = self.protect_passes;
        let newest = self.waiting.back().map(|w| w.req.id);
        self.protect_passes = (n.wrapping_add(1), newest);
        if newest == seen && !n.is_multiple_of(PROTECT_EVERY) {
            return 0;
        }
        let keys: Vec<Vec<u64>> = self
            .waiting
            .iter()
            .rev()
            .map(|w| {
                self.peek_resident_hashes(
                    &w.req.prompt_tokens,
                    &w.req.vision_images,
                    w.req.lora_hash(),
                )
            })
            .collect();
        // Back of the queue first: the request that is admitted next ends up the most recently used.
        // The restore points on each chain too (W29 sim T3 at 3 rows: a chat with 11,120 blocks resident came back
        // with 0 cached because its restore point had left the snapshot slots).
        let bs = self.kv_pool.block_size();
        if let Some(hc) = self.hybrid_cache.as_mut() {
            for k in &keys {
                hc.touch_chain(k, bs);
            }
        }
        keys.iter()
            .map(|k| self.kv_pool.touch_cached_prefix(k))
            .sum()
    }
}

#[cfg(test)]
#[path = "protect_waiting_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "protect_waiting_sim_tests.rs"]
mod sim_tests;
