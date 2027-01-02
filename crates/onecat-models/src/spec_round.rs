// SPDX-License-Identifier: Apache-2.0
// 1CatRT — host-side descriptors of one speculative round and its sync (moved from lib.rs, #87: `host_drafts` added).

/// Host-side descriptor for one MTP k-step speculative draft + target verify round.
#[derive(Debug, Clone, Default)]
pub struct MtpRoundInput {
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Last already-accepted token per sequence (`[num_seqs]`, target verify token 0).
    pub last_accepted_tokens: Vec<i32>,
    /// Logical KV length BEFORE this verify round (`[num_seqs]`, verify positions are `L..=L+K`).
    pub base_kv_lens: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` physical KV slots for logical positions `L..=L+K`.
    pub verify_slot_mapping: Vec<i32>,
    /// Row-major `[num_seqs, max_blocks_per_seq]`.
    pub block_table: Vec<i32>,
    pub max_blocks_per_seq: i32,
    pub max_kv_len: i32,
    /// Committed input GDN state slot per sequence (`[num_seqs]`).
    pub state_slots: Vec<i32>,
    /// Row-major `[num_seqs, K + 1]` candidate output GDN state slots per verify token.
    pub out_state_slots: Vec<i32>,
    /// Stable per-sequence MTP hidden/draft0 slot index (`[num_seqs]`).
    pub mtp_seq_slots: Vec<i32>,
    /// When `true`, materialize exact `[num_seqs * (K + 1), local_vocab]` FP16 target verify
    /// logits into `runner.logits_ptr()` instead of running greedy-only quantized LM-head argmax.
    pub materialize_logits: bool,
    /// Optional per-sequence 1D M-RoPE position delta (`rope_pos = base_kv_len + delta + offset`)
    /// for multimodal speculative draft & verify rounds. Empty when all deltas are 0.
    pub rope_pos_deltas: Vec<i32>,
    /// Row-major `[num_seqs, mtp_steps]` drafts the scheduler copied from the chats' own text
    /// (`ONECAT_PROMPT_LOOKUP`, prompt_lookup.rs; `-1` = that chat keeps the drafter's own). Empty: no lookup.
    pub host_drafts: Vec<i32>,
}

/// Host-side descriptor for post-verify MTP KV & hidden-state sync.
#[derive(Debug, Clone)]
pub struct MtpSyncInput {
    pub num_seqs: i32,
    pub mtp_steps: i32,
    /// Row-major `[num_seqs, K + 1]` shifted target tokens (`[v_0..=v_j, 0..]`).
    pub sync_tokens: Vec<i32>,
    /// Index `j in 0..=K` of the last accepted token per sequence (`[num_seqs]`).
    pub accept_indices: Vec<i32>,
    /// Stable per-sequence MTP slot index (`[num_seqs]`; `< 0` skips saving finished seqs).
    pub mtp_seq_slots: Vec<i32>,
    /// Active bucket size used during the immediately preceding Target Verify.
    pub bucket_size: Option<usize>,
}
