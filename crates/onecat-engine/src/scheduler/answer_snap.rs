// SPDX-License-Identifier: Apache-2.0
//! W25 answer snapshots (`ONECAT_ANSWER_SNAPSHOT_EVERY=<n>`, off by default).
//!
//! Switch: unset, empty or `0` = off; `n` = a positive multiple of the KV block size. Any other
//! value stops the engine at start, which also logs the state once. Refused at rank start, too,
//! for a model runner whose drafter keeps its own copy per prefix snapshot (Qwen4 + DFlash-2 ring):
//! that copy is only made on prefill steps, so a restore from an answer snapshot would hand the
//! drafter stale state.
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

use std::collections::{BTreeMap, HashMap};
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

/// Strict parse: unset, empty or `0` = off; a positive multiple of `block_size` written as plain
/// decimal digits (no sign, spaces or leading zeros) = on; anything else is refused.
pub(super) fn parse_every(value: Option<&str>, block_size: usize) -> Result<usize, String> {
    let v = match value {
        None | Some("") | Some("0") => return Ok(0),
        Some(v) => v,
    };
    match v.parse::<usize>() {
        Ok(n) if n > 0 && v == n.to_string() && block_size > 0 && n.is_multiple_of(block_size) => {
            Ok(n)
        }
        _ => Err(format!(
            "{ANSWER_SNAPSHOT_EVERY_ENV}={v:?}: expected unset, empty, 0 or a positive multiple of the KV block size ({block_size})"
        )),
    }
}

/// The switch as read from the environment (a value that is not valid Unicode is refused).
fn every_from_env_checked(block_size: usize) -> Result<usize, String> {
    match std::env::var(ANSWER_SNAPSHOT_EVERY_ENV) {
        Ok(v) => parse_every(Some(&v), block_size),
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(std::env::VarError::NotUnicode(v)) => Err(format!(
            "{ANSWER_SNAPSHOT_EVERY_ENV}={v:?}: expected unset, empty, 0 or a positive multiple of the KV block size ({block_size})"
        )),
    }
}

/// Reads [`ANSWER_SNAPSHOT_EVERY_ENV`] at scheduler build. A refused value never gets here (the
/// engine stops at start, [`answer_snapshot_every_at_start`]); anywhere else it counts as off.
pub(super) fn every_from_env(block_size: usize) -> usize {
    every_from_env_checked(block_size).unwrap_or(0)
}

/// Where the switch may not be used although its value parses (CP-46 ON-2, ON-3). Pure.
pub(super) fn setup_refusal(
    every: usize,
    pp_size: usize,
    family_checked: bool,
) -> Result<(), String> {
    if every == 0 {
        return Ok(());
    }
    if pp_size > 1 {
        return Err(format!(
            "{ANSWER_SNAPSHOT_EVERY_ENV}={every}: answer snapshots are not supported in pipeline-parallel mode (pp_size={pp_size}); its drafting commit does not register them. Unset {ANSWER_SNAPSHOT_EVERY_ENV}."
        ));
    }
    if !family_checked {
        return Err(format!(
            "{ANSWER_SNAPSHOT_EVERY_ENV}={every}: answer snapshots are checked for DeepSeek-V4.1 only; this model family is refused. Unset {ANSWER_SNAPSHOT_EVERY_ENV}."
        ));
    }
    Ok(())
}

/// What the restored state is, said in the start line when the switch is on (CP-46 ON-6).
pub(crate) const EXACTNESS_NOTE: &str = "a restored answer snapshot is the same state as was written while that chat was decoding; it is not bit-equal to reading the same tokens again, and the KV rows under it can come from another request with the same tokens";

/// Engine start: refuses a wrong value or a setup the switch is not checked for (the engine does
/// not start), and logs the state once.
pub fn answer_snapshot_every_at_start(
    block_size: usize,
    pp_size: usize,
    family_checked: bool,
) -> anyhow::Result<usize> {
    let every = every_from_env_checked(block_size).map_err(anyhow::Error::msg)?;
    setup_refusal(every, pp_size, family_checked).map_err(anyhow::Error::msg)?;
    if every == 0 {
        tracing::info!(
            answer_snapshot_every = every,
            "answer snapshots inside the answer: off ({ANSWER_SNAPSHOT_EVERY_ENV})"
        );
    } else {
        tracing::info!(
            answer_snapshot_every = every,
            "answer snapshots inside the answer: on ({ANSWER_SNAPSHOT_EVERY_ENV}); {EXACTNESS_NOTE}"
        );
    }
    Ok(every)
}

/// The refusal rule for drafters with their own state per prefix snapshot (CP-43 R3). An answer
/// snapshot is saved on a plain decode step, where no drafter copy is made, so a chat restored
/// from it would draft from a stale drafter state. Pure: no environment access.
pub(super) fn drafter_refusal(every: usize, keeps_draft_prefix_state: bool) -> Result<(), String> {
    if every > 0 && keeps_draft_prefix_state {
        return Err(format!(
            "{ANSWER_SNAPSHOT_EVERY_ENV}={every}: answer snapshots are not supported with a drafter that keeps its own copy per prefix snapshot (here: the DFlash-2 ring). An answer snapshot is saved on a plain decode step, where that copy is not made, so a chat restored from it would draft from stale state. Unset {ANSWER_SNAPSHOT_EVERY_ENV} or run without that drafter."
        ));
    }
    Ok(())
}

/// Rank start, right after the model runner is built: refuses the switch for a runner whose
/// drafter keeps a copy per prefix snapshot (`ModelRunner::keeps_draft_prefix_state`).
pub fn check_answer_snapshot_drafter(
    block_size: usize,
    keeps_draft_prefix_state: bool,
) -> anyhow::Result<()> {
    let every = every_from_env_checked(block_size).map_err(anyhow::Error::msg)?;
    drafter_refusal(every, keeps_draft_prefix_state).map_err(anyhow::Error::msg)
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

/// Most requests whose live snapshots are remembered; older records are dropped (the entries stay).
const MAX_OWNER_RECORDS: usize = 1024;

/// CP-46 ON-1: the live (`Endpoint`) snapshots each request left behind while answer snapshots are on:
/// its prompt snapshot, its think point and its last answer save. When a later request restores one
/// of them, that request's chat has continued past the rest, so they are demoted to `Superseded`.
/// Ownership is by saving request, so another chat's snapshots are never touched.
#[derive(Debug, Default)]
pub(crate) struct AnswerOwners {
    owner_of: HashMap<u64, u64>,
    owned: BTreeMap<u64, Vec<u64>>,
}

impl AnswerOwners {
    /// `owner` saved a live snapshot under `hash`.
    pub(super) fn record(&mut self, owner: u64, hash: u64) {
        if let Some(prev) = self.owner_of.insert(hash, owner)
            && prev != owner
            && let Some(v) = self.owned.get_mut(&prev)
        {
            v.retain(|&h| h != hash);
        }
        let v = self.owned.entry(owner).or_default();
        if !v.contains(&hash) {
            v.push(hash);
        }
        while self.owned.len() > MAX_OWNER_RECORDS {
            let Some((_, gone)) = self.owned.pop_first() else {
                break;
            };
            for h in gone {
                self.owner_of.remove(&h);
            }
        }
    }

    /// `hash` is no longer live (an earlier answer save of the same answer, demoted by the chain).
    pub(super) fn forget(&mut self, hash: u64) {
        if let Some(owner) = self.owner_of.remove(&hash)
            && let Some(v) = self.owned.get_mut(&owner)
        {
            v.retain(|&h| h != hash);
        }
    }

    /// A new request restores `restored`: the other live snapshots of the request that saved it.
    /// The record of that request is consumed.
    pub(super) fn take_siblings(&mut self, restored: u64) -> Vec<u64> {
        let Some(owner) = self.owner_of.get(&restored).copied() else {
            return Vec::new();
        };
        let all = self.owned.remove(&owner).unwrap_or_default();
        for h in &all {
            self.owner_of.remove(h);
        }
        all.into_iter().filter(|&h| h != restored).collect()
    }

    /// Number of requests with a record (tests).
    #[cfg(test)]
    pub(super) fn records(&self) -> usize {
        self.owned.len()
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

    /// CP-46 ON-1: a new request restores `restored`. The other live snapshots of the request that
    /// saved it (prompt snapshot, think point, last answer save) lie behind or beside the restore
    /// point of the same chat: demote them so they are evicted first. No effect when off.
    pub(super) fn answer_snap_on_restore(&mut self, restored: Option<u64>) {
        if self.answer_snap_every == 0 {
            return;
        }
        let (Some(h), Some(hc)) = (restored, self.hybrid_cache.as_mut()) else {
            return;
        };
        for s in self.answer_owners.take_siblings(h) {
            let demoted = hc.demote_unused_endpoint(s);
            tracing::debug!(
                target: "onecat_engine::answer_snapshot",
                hash = s,
                demoted,
                "earlier snapshot of a continued chat"
            );
        }
    }

    /// Records a committed live snapshot of `seq_id` (`answer`: an answer save and how it chains).
    pub(super) fn answer_snap_record(
        &mut self,
        seq_id: u64,
        hash: u64,
        answer: Option<AnswerParent>,
    ) {
        if self.answer_snap_every == 0 {
            return;
        }
        if let Some(AnswerParent::Demote(ph)) = answer {
            self.answer_owners.forget(ph);
        }
        self.answer_owners.record(seq_id, hash);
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
            // CP-46 ON-5: same form as `W16 snapshot save planned`; restores log `W16 snapshot restore`.
            tracing::info!(
                seq_id,
                rows = end_len,
                slot = dst_prefix_slot,
                "W25 answer snapshot save planned"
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
