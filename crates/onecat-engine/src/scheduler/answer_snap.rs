// SPDX-License-Identifier: Apache-2.0
//! W25 answer snapshots (`ONECAT_ANSWER_SNAPSHOT_EVERY=<n>`, off by default).
//!
//! On models with recurrent prefix state, today only prompt reading saves state snapshots, so the
//! next turn of a chat reads the whole previous answer again. With the switch on, a plain 1-token
//! decode step whose sequence length reaches a multiple of `n` (a multiple of the KV block size)
//! inside the answer also copies the sequence's state into a prefix snapshot slot and commits the
//! answer's KV blocks up to that point. A later prompt that starts with the same tokens restores
//! it: the state is the same state as was written during decoding (it is not claimed to equal a
//! fresh prefill of those tokens).
//!
//! Slot rules: answer snapshots take a free slot or a `Superseded` one only, never a live prompt
//! snapshot of another request. Each new answer snapshot demotes the previous one of the same
//! answer to `Superseded`, except the last one before the first `</think>` (the think point),
//! which stays an `Endpoint` because a client may send the thinking back but not the rest.

use std::sync::atomic::{AtomicI64, Ordering};

use onecat_kv::CheckpointTier;
use onecat_kv::radix_cache::{hash_text_block, root_prefix_seed};

use super::{ContinuousScheduler, ScheduledSeqMeta, ScheduledStep};

use super::vision_prefix::last_block_hash_for_prefix;

/// `(save_gdn_copies, pending_gdn_saves)` of one step.
pub(super) type PlannedSaves = (Vec<(i32, i32)>, Vec<(u64, usize, i32, u64, CheckpointTier)>);

/// `</think>` id of the loaded model (set at engine start), `-1` = none.
static THINK_END_TOKEN: AtomicI64 = AtomicI64::new(-1);

/// Records the model's `</think>` token id for answer snapshots built after this call.
pub fn set_answer_snapshot_think_end(id: Option<u32>) {
    THINK_END_TOKEN.store(id.map_or(-1, i64::from), Ordering::Relaxed);
}

/// The id recorded by [`set_answer_snapshot_think_end`], if any.
pub(super) fn think_end_token() -> Option<i32> {
    i32::try_from(THINK_END_TOKEN.load(Ordering::Relaxed))
        .ok()
        .filter(|&t| t >= 0)
}

/// Env switch: snapshot every `n` answer tokens (`n` a positive multiple of the KV block size).
pub(crate) const ANSWER_SNAPSHOT_EVERY_ENV: &str = "ONECAT_ANSWER_SNAPSHOT_EVERY";

/// Parses the switch value: unset, empty, `0`, not a number, or not a multiple of `block_size`
/// -> `0` (off).
pub(super) fn every_from_value(value: Option<&str>, block_size: usize) -> usize {
    let Some(n) = value.and_then(|v| v.trim().parse::<usize>().ok()) else {
        return 0;
    };
    if n == 0 || block_size == 0 || !n.is_multiple_of(block_size) {
        if n != 0 {
            tracing::warn!(
                value = n,
                block_size,
                "{ANSWER_SNAPSHOT_EVERY_ENV} must be a multiple of the KV block size; answer snapshots stay off"
            );
        }
        return 0;
    }
    n
}

/// Reads [`ANSWER_SNAPSHOT_EVERY_ENV`] for a pool with `block_size` tokens per block.
pub(super) fn every_from_env(block_size: usize) -> usize {
    every_from_value(
        std::env::var(ANSWER_SNAPSHOT_EVERY_ENV).ok().as_deref(),
        block_size,
    )
}

/// Per running sequence answer-snapshot bookkeeping.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SeqAnswerSnap {
    /// `(token_count, block_hash)` of the chained text-block hash computed so far (incremental).
    hashed: Option<(usize, u64)>,
    /// `(token_count, block_hash)` of the last committed answer snapshot of this sequence.
    pub(super) last: Option<(usize, u64)>,
    /// True once the think point (last snapshot before the first `</think>`) is fixed.
    pub(super) think_kept: bool,
}

/// Result of committing one answer snapshot: the earlier snapshot to demote, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AnswerParent {
    /// First answer snapshot of this sequence: nothing to demote (the prompt snapshot stays).
    None,
    /// Demote this earlier answer snapshot to `Superseded`.
    Demote(u64),
    /// The previous snapshot is the think point: keep it as an `Endpoint`.
    KeepThinkPoint(u64),
}

/// Decides how a new answer snapshot at `token_count` relates to the previous one of the same
/// sequence and updates `state`. `tokens` are the sequence's tokens (prompt + answer).
pub(super) fn chain_answer_snapshot(
    state: &mut SeqAnswerSnap,
    tokens: &[i32],
    prompt_len: usize,
    token_count: usize,
    hash: u64,
    think_end: Option<i32>,
) -> AnswerParent {
    let prev = state.last;
    let from = prev.map_or(prompt_len, |(tc, _)| tc).min(token_count);
    let crossed_think = !state.think_kept
        && think_end.is_some_and(|t| tokens[from..token_count.min(tokens.len())].contains(&t));
    if crossed_think {
        state.think_kept = true;
    }
    state.last = Some((token_count, hash));
    match prev {
        None => AnswerParent::None,
        Some((_, ph)) if crossed_think => AnswerParent::KeepThinkPoint(ph),
        Some((_, ph)) => AnswerParent::Demote(ph),
    }
}

impl ContinuousScheduler {
    /// Turns answer snapshots on (`every` = 0 keeps them off) with the model's `</think>` token.
    pub fn with_answer_snapshots(mut self, every: usize, think_end: Option<i32>) -> Self {
        self.set_answer_snapshots(every, think_end);
        self
    }

    /// Same as [`Self::with_answer_snapshots`] on a built scheduler. `every` must be a multiple of
    /// the KV block size, else the snapshots stay off.
    pub fn set_answer_snapshots(&mut self, every: usize, think_end: Option<i32>) {
        let bs = self.kv_pool.block_size();
        self.answer_snap_every = if every > 0 && bs > 0 && every.is_multiple_of(bs) {
            every
        } else {
            0
        };
        self.answer_snap_think_end = think_end;
    }

    /// True when a decode step whose state reaches `next_len` tokens may carry an answer
    /// snapshot. The GPU must not run such a step ahead (decode lookahead): only a step the
    /// scheduler built and sent carries its state copy.
    pub fn answer_snapshot_due(&self, next_len: usize) -> bool {
        self.answer_snap_every > 0
            && self.hybrid_cache.is_some()
            && next_len.is_multiple_of(self.answer_snap_every)
    }

    /// Drops the state copies of a step the GPU already ran without them (decode lookahead) and
    /// returns their slots, so nothing unwritten is ever committed. Returns how many were dropped.
    pub fn drop_unexecuted_saves(&mut self, step: &mut ScheduledStep) -> usize {
        let n = step.pending_gdn_saves.len();
        if let Some(hc) = self.hybrid_cache.as_mut() {
            for &(_, _, dst_prefix_slot, _, _) in &step.pending_gdn_saves {
                hc.recycle_gdn_slot(dst_prefix_slot);
            }
        }
        step.pending_gdn_saves.clear();
        step.save_gdn_copies.clear();
        if n > 0 {
            tracing::warn!(dropped = n, "state snapshot of a step run ahead dropped");
        }
        n
    }

    /// Snapshot interval in tokens, `0` = off.
    pub fn answer_snapshot_every(&self) -> usize {
        self.answer_snap_every
    }

    /// Plans the answer snapshots of a plain 1-token decode step: after it, the state of each
    /// scheduled sequence covers `kv_len` tokens (its input was the last generated token).
    pub(super) fn plan_answer_saves(&mut self, seqs: &[ScheduledSeqMeta]) -> PlannedSaves {
        let mut saves = PlannedSaves::default();
        if self.answer_snap_every == 0 {
            return saves;
        }
        for meta in seqs {
            if let Some(idx) = self.running.iter().position(|s| s.req.id == meta.seq_id) {
                let end_len = self.running[idx].kv_len;
                self.maybe_plan_answer_save(idx, end_len, &mut saves.0, &mut saves.1);
            }
        }
        saves
    }

    /// Plans an answer snapshot for running sequence `seq_idx` after a plain decode step whose
    /// state then covers `end_len` tokens. Same bookkeeping as a prompt snapshot: the copy runs on
    /// every rank after the forward (`save_gdn_copies`), the commit happens in
    /// `commit_pending_gdn_saves` once the KV blocks are committed.
    pub(super) fn maybe_plan_answer_save(
        &mut self,
        seq_idx: usize,
        end_len: usize,
        save_gdn_copies: &mut Vec<(i32, i32)>,
        pending_gdn_saves: &mut Vec<(u64, usize, i32, u64, CheckpointTier)>,
    ) {
        let every = self.answer_snap_every;
        if every == 0 || end_len == 0 || !end_len.is_multiple_of(every) {
            return;
        }
        if self.hybrid_cache.is_none() {
            return;
        }
        let bs = self.kv_pool.block_size();
        let seq = &self.running[seq_idx];
        let seq_id = seq.req.id;
        if end_len <= seq.req.prompt_tokens.len()
            || seq.all_tokens.len() < end_len
            || seq.gdn_slot < 0
        {
            return;
        }
        if let Some(&from) = self.prompt_skip_exact_from.get(&seq_id)
            && end_len < from
        {
            return;
        }
        let Some(hash) = self.answer_block_hash(seq_idx, end_len, bs) else {
            return;
        };
        if pending_gdn_saves.iter().any(|&(_, _, _, h, _)| h == hash) {
            return;
        }
        let src_gdn_slot = self.running[seq_idx].gdn_slot;
        let allocated = match self.hybrid_cache.as_mut() {
            Some(hc) if hc.contains(hash) => {
                hc.touch(hash);
                return;
            }
            Some(hc) => hc.alloc_checkpoint_slot_spare(),
            None => return,
        };
        self.sync_state_unit_evictions(true);
        if let Some(dst_prefix_slot) = allocated {
            save_gdn_copies.push((src_gdn_slot, dst_prefix_slot));
            pending_gdn_saves.push((
                seq_id,
                end_len,
                dst_prefix_slot,
                hash,
                CheckpointTier::Endpoint,
            ));
            tracing::debug!(
                target: "onecat_engine::answer_snapshot",
                seq_id,
                end_len,
                dst_prefix_slot,
                "planned answer snapshot"
            );
        }
    }

    /// Block hash of `all_tokens[..end_len]`, extended incrementally for text-only sequences.
    fn answer_block_hash(&mut self, seq_idx: usize, end_len: usize, bs: usize) -> Option<u64> {
        let seq = &mut self.running[seq_idx];
        if !seq.req.vision_images.is_empty() {
            return last_block_hash_for_prefix(
                &seq.all_tokens[..end_len],
                &seq.req.vision_images,
                seq.req.lora_hash(),
                bs,
            );
        }
        if bs == 0 || end_len < bs || !end_len.is_multiple_of(bs) {
            return None;
        }
        let (mut len, mut h) = match seq.answer_snap.hashed {
            Some((len, h)) if len <= end_len => (len, h),
            _ => (0, root_prefix_seed(seq.req.lora_hash())),
        };
        while len < end_len {
            h = hash_text_block(h, &seq.all_tokens[len..len + bs]);
            len += bs;
        }
        seq.answer_snap.hashed = Some((len, h));
        Some(h)
    }
}

#[cfg(test)]
#[path = "answer_snap_tests.rs"]
mod tests;
