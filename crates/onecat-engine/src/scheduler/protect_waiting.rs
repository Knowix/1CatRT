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
// pins nothing, so a pool that cannot hold every waiting chat still evicts one of them: blocks of the back of the
// queue go first, the request admitted next last. Restore points: the same among points of equal priority
// (shallowest first within a chain), otherwise their cost decides (default policy); superseded points are not
// marked. A prompt that matches only part of a cached chat marks the whole radix edge it ends in (CP-84 F-2,
// accepted: no content error, bounded by one edge per waiting request). Log: a start line on/off, a warning for a
// value other than 0/1, a counter every 1,000 walks and at the end.

use std::sync::OnceLock;

use super::ContinuousScheduler;
use super::prefill_order::parse_on_off;

pub(super) const ENV_PROTECT_WAITING: &str = "ONECAT_PREFIX_PROTECT_WAITING";
/// Passes between two refreshes (a pass is one scheduled step, milliseconds; history lives for minutes).
pub(super) const PROTECT_EVERY: u64 = 20;
/// Walks between two progress lines (~20,000 passes when the queue is steady; the "(final)" line can be lost
/// when a stop ends the log reader first).
const LOG_EVERY_WALKS: u64 = 1_000;

/// Reads the switch once and writes its start line (CP-84 F-3).
pub(super) fn protect_waiting_from_env() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| protect_switch(std::env::var(ENV_PROTECT_WAITING).ok().as_deref()))
}

/// `0`, empty or unset: off; `1`: on; anything else: a warning, and off.
pub(super) fn protect_switch(v: Option<&str>) -> bool {
    match parse_on_off(ENV_PROTECT_WAITING, v) {
        Ok(1) => {
            tracing::info!(
                switch = ENV_PROTECT_WAITING,
                value = 1,
                "W29 protect waiting on"
            );
            true
        }
        Ok(_) => {
            tracing::info!(
                switch = ENV_PROTECT_WAITING,
                value = 0,
                "W29 protect waiting off"
            );
            false
        }
        Err(e) => {
            tracing::warn!(
                switch = ENV_PROTECT_WAITING,
                "W29 protect waiting off, value not 0/1: {e}"
            );
            false
        }
    }
}

/// The switch, its pass count, the newest waiting id seen, and the counters of its log lines.
#[derive(Debug, Default)]
pub(super) struct ProtectWaiting {
    pub(super) on: bool,
    passes: u64,
    seen: Option<u64>,
    /// Walks over the queue, blocks marked, restore points marked.
    pub(super) walks: u64,
    pub(super) blocks: u64,
    pub(super) points: u64,
}

impl ProtectWaiting {
    pub(super) fn from_env() -> Self {
        Self {
            on: protect_waiting_from_env(),
            ..Self::default()
        }
    }

    fn count(&mut self, blocks: usize, points: usize) {
        self.walks += 1;
        self.blocks += blocks as u64;
        self.points += points as u64;
        if self.walks.is_multiple_of(LOG_EVERY_WALKS) {
            self.log("W29 protect waiting");
        }
    }

    fn log(&self, msg: &'static str) {
        let (walks, blocks, points) = (self.walks, self.blocks, self.points);
        tracing::info!(walks, blocks, points, "{msg}");
    }
}

impl Drop for ProtectWaiting {
    fn drop(&mut self) {
        if self.on {
            self.log("W29 protect waiting (final)");
        }
    }
}

impl ContinuousScheduler {
    /// Sets the switch (tests and the simulation; serving reads `ONECAT_PREFIX_PROTECT_WAITING`).
    pub fn with_protect_waiting(mut self, on: bool) -> Self {
        self.protect.on = on;
        self
    }

    /// Marks the cached prefix of each waiting request as just used (when the queue grew, else every
    /// `PROTECT_EVERY` calls); returns the blocks marked.
    pub(super) fn protect_waiting_prefixes(&mut self) -> usize {
        if !self.protect.on || !self.allow_prefix_reuse {
            return 0;
        }
        if self.waiting.is_empty() {
            self.protect.seen = None;
            return 0;
        }
        // A request that just joined the queue (a new newest id) is marked at once (this pass may allocate for
        // others), the rest every `PROTECT_EVERY` passes.
        let n = self.protect.passes;
        let newest = self.waiting.back().map(|w| w.req.id);
        let seen = std::mem::replace(&mut self.protect.seen, newest);
        self.protect.passes = n.wrapping_add(1);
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
        let points = match self.hybrid_cache.as_mut() {
            Some(hc) => keys.iter().map(|k| hc.touch_chain(k, bs)).sum(),
            None => 0,
        };
        let blocks = keys
            .iter()
            .map(|k| self.kv_pool.touch_cached_prefix(k))
            .sum();
        self.protect.count(blocks, points);
        blocks
    }
}

#[cfg(test)]
#[path = "protect_waiting_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "protect_waiting_sim_tests.rs"]
mod sim_tests;
