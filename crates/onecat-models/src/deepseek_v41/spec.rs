// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec — single-node (one PP stage, TP4) speculative decoding for DeepSeek-V4.1.
//
// Off by default: with `ONECAT_DSV41_SPEC` unset (or `off`) nothing here runs and every
// `ModelRunner` answer is the same as before (no MTP, `max_batch` state slots, identity slots).
//
// `ONECAT_DSV41_SPEC=ngram` (`ONECAT_DSV41_SPEC_K`, default 3, 1..=5): a model-free prompt-lookup
// drafter and an eager verify step. The K+1 tokens `[last, d_0 .. d_{K-1}]` of each sequence run
// as one extend step through the normal forward (every row gets logits, greedy top-1 on all
// ranks), then the scheduler accepts the longest matching prefix. Rollback after a partial accept
// uses the PP4 DSpark machinery: the ratio-2 compressor partial state (per-token history ->
// per-slot history -> commit) and the Engram 3-token history. KV, compressed KV, indexer K and the
// window ring are position-indexed; rejected positions are rewritten by the next step.
//
// The scheduler moves a sequence to one of K+1 candidate state slots each round (GDN style). The
// DeepSeek-V4.1 per-slot state (c2 partial state, window ring, Engram history) is not copied
// between slots: `SpecSlots` maps scheduler (logical) slots onto the `max_batch` physical slots
// and hands the physical slot to the winning candidate on sync.
//
// `ONECAT_DSV41_SPEC=dspark`: the DSpark-5 drafter from the Mia EXL3 `mtp-*` files
// (`dspark_exl3.rs`; exact greedy acceptance, same verify step). Its CPU tests pass but it has not
// run on a GPU: it is refused unless `ONECAT_DSV41_SPEC_DSPARK_ALLOW=1` (set only by a GPU test
// window), and only up to `DSPARK_MAX_DRAFT_BATCH` sequences. With CUDA graphs on it also needs
// `ONECAT_DSV41_SPEC_GRAPHS=1` (`spec_graph.rs`: graph draft/verify/sync, eager fallback).

use std::time::Instant;

use anyhow::{Result, anyhow, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};
use tracing::{info, warn};

use crate::blocks::{GdnSlotMapper, NgramLookupDrafter, SpecRoundHelpers};
use crate::{ModelRunner, MtpRoundInput, MtpSyncInput, StepInput};

use super::DeepseekV41Rank;
use super::prompt_lookup::{HostRounds, host_drafts, without_drafter};
use super::spec_graph::{ENV_SPEC_GRAPHS, SpecGraphState, parse_spec_graphs};
use super::spec_lookup::LookupConfig;
use super::spec_multi::{SpecMulti, multi_set_without_spec, spec_multi_for};
use super::spec_phase::{ENV_SPEC_PHASES, Phase, PhaseTimer};
use super::spec_prefetch::{ENV_SPEC_ENGRAM_PREFETCH, parse_engram_prefetch};
use super::spec_solo::{ENV_SPEC_SOLO, SoloMode, spec_solo_for};
pub use super::spec_stats::SpecStats;
use super::spec_window::SpecWindow;
use super::types::{DSPARK_MAX_DRAFT_BATCH, DSPARK_VERIFY_K, SPEC_HIST_ROWS};

pub const ENV_SPEC: &str = "ONECAT_DSV41_SPEC";
pub const ENV_SPEC_K: &str = "ONECAT_DSV41_SPEC_K";
/// Log the acceptance summary every N verify rounds on rank 0 (`0` = never). Default 64.
pub const ENV_SPEC_LOG: &str = "ONECAT_DSV41_SPEC_LOG";
/// `1` lets `dspark` load (GPU test windows only, until its GPU tests pass).
pub const ENV_SPEC_DSPARK_ALLOW: &str = "ONECAT_DSV41_SPEC_DSPARK_ALLOW";
pub const DEFAULT_SPEC_K: usize = 3;
/// c2 rollback keeps `DSPARK_VERIFY_K` = 6 states per slot, so K + 1 <= 6.
pub const MAX_SPEC_K: usize = DSPARK_VERIFY_K - 1;
/// Widest round of all: 8 verify rows, with `ONECAT_DSV41_SPEC_LOOKUP` (spec_lookup.rs) only.
pub const MAX_ROUND_K: usize = SPEC_HIST_ROWS - 1;
const DEFAULT_LOG_EVERY: u64 = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecMode {
    Off,
    Ngram,
    Dspark,
    /// No drafter: verify rounds of the scheduler's own drafts (`ONECAT_PROMPT_LOOKUP`, prompt_lookup.rs).
    Host,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecConfig {
    pub mode: SpecMode,
    /// Drafts per round. With `lookup`: DSpark drafts `lookup.draft_k`, prompt lookup the rest.
    pub k: usize,
    pub log_every: u64,
    pub lookup: Option<LookupConfig>,
    /// Most drafts of a `ONECAT_PROMPT_LOOKUP` round (prompt_lookup.rs); `None` = off.
    pub host_k: Option<usize>,
}

impl SpecConfig {
    /// Drafts the DSpark drafter makes per round.
    pub fn draft_k(&self) -> usize {
        self.lookup.map_or(self.k, |l| l.draft_k)
    }

    /// The host keeps each sequence's token history (n-gram drafter, prompt lookup).
    pub fn uses_history(&self) -> bool {
        self.mode == SpecMode::Ngram || self.lookup.is_some()
    }

    pub fn from_env() -> Result<Self> {
        Self::parse(|k| std::env::var(k).ok())
    }

    /// Parses the selector; `K` and the log period are only read (and validated) when on.
    pub fn parse(get: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let off = Self {
            mode: SpecMode::Off,
            k: 0,
            log_every: 0,
            lookup: None,
            host_k: None,
        };
        let mode = match get(ENV_SPEC).as_deref().map(str::trim) {
            None | Some("" | "off" | "0") => return without_drafter(&get, DEFAULT_LOG_EVERY, off),
            Some("ngram") => SpecMode::Ngram,
            Some("dspark") => SpecMode::Dspark,
            Some(v) => bail!("{ENV_SPEC}={v}: expected off, ngram or dspark"),
        };
        let num = |key: &str, default: u64| -> Result<u64> {
            match get(key).as_deref().map(str::trim) {
                None | Some("") => Ok(default),
                Some(v) => v
                    .parse::<u64>()
                    .map_err(|_| anyhow!("{key}={v}: not a number")),
            }
        };
        let k = num(ENV_SPEC_K, DEFAULT_SPEC_K as u64)? as usize;
        ensure!(
            (1..=MAX_SPEC_K).contains(&k),
            "{ENV_SPEC_K}={k}: must be 1..={MAX_SPEC_K} (verify rows K+1 <= {DSPARK_VERIFY_K})"
        );
        let lookup = LookupConfig::parse(&get, mode, k)?;
        Ok(Self {
            mode,
            k: lookup.map_or(k, |l| l.width),
            log_every: num(ENV_SPEC_LOG, DEFAULT_LOG_EVERY)?,
            host_k: host_drafts(&get, mode, lookup.is_some())?,
            lookup,
        })
    }
}

#[derive(Debug, Clone)]
struct PendingRound {
    /// Logical input slot per sequence.
    state_log: Vec<i32>,
    /// Row-major `[B, K+1]` logical candidate slots.
    out_log: Vec<i32>,
    /// Physical slot per sequence the verify step ran on.
    phys: Vec<i32>,
    /// Position of each sequence's last accepted token (verify row 0).
    base_pos: Vec<i32>,
    k1: usize,
}

/// Scheduler (logical) <-> DeepSeek-V4.1 (physical) state slots in spec mode.
///
/// Logical: `0..logical_usable` active + candidates, `logical_usable` dummy, then the prefix
/// snapshot slots. Physical: `0..max_batch` active, `max_batch` dummy (`dummy_state_slot`), then the
/// same prefix snapshot slots from `max_batch + 1` (`prefix_slot_start`).
#[derive(Debug, Clone)]
pub struct SpecSlots {
    mapper: GdnSlotMapper,
    pending: Option<PendingRound>,
    warned_unmapped: bool,
}

/// Outcome of a sync for the rollback commit: physical slot (`-1` = finished) and accept index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecCommit {
    pub phys: Vec<i32>,
    pub accept_idx: Vec<i32>,
    pub base_pos: Vec<i32>,
    pub k1: usize,
    /// Verify rows per sequence: `k1`, or `w + 1` after a cut round of 2+ chats (W30 spec_multi.rs).
    pub row_stride: usize,
}

impl SpecSlots {
    /// Scheduler-visible active slots: one per sequence plus K+1 candidates per drafting sequence.
    pub fn logical_usable_for(max_batch: usize, k: usize) -> usize {
        max_batch + 2 + max_batch * (k + 1)
    }

    pub fn new(max_batch: usize, k: usize, prefix_slots: usize) -> Self {
        let logical = Self::logical_usable_for(max_batch, k);
        Self {
            mapper: GdnSlotMapper::new(logical, max_batch, prefix_slots),
            pending: None,
            warned_unmapped: false,
        }
    }

    pub fn logical_usable(&self) -> usize {
        self.mapper.logical_usable()
    }

    pub fn logical_prefix_start(&self) -> i32 {
        self.mapper.logical_prefix_start()
    }

    #[cfg(test)]
    pub fn translate(&self, log: i32) -> i32 {
        self.mapper.translate(log)
    }

    /// A round whose sync never came (every sequence finished: the scheduler sends no sync).
    /// Its input slots still own physical slots; free them before anything else maps slots.
    pub fn reclaim_abandoned(&mut self) -> usize {
        let Some(p) = self.pending.take() else {
            return 0;
        };
        p.state_log
            .iter()
            .filter(|&&s| self.mapper.release_logical(s).is_some())
            .count()
    }

    fn acquire(&mut self, log: i32) -> Result<i32> {
        let phys = self.mapper.acquire_or_reset(log);
        ensure!(
            phys >= 0,
            "spec slots: logical slot {log} has no physical slot"
        );
        Ok(phys)
    }

    fn active_phys(&mut self, log: i32) -> Result<i32> {
        let phys = self.mapper.translate(log);
        if phys >= 0 {
            return Ok(phys);
        }
        if !self.warned_unmapped {
            self.warned_unmapped = true;
            warn!(
                logical_slot = log,
                "DSV41 spec: step uses an unmapped state slot without a reset; acquiring one"
            );
        }
        self.acquire(log)
    }

    /// The scheduler's step with physical state slots (new slots acquired and reset).
    pub fn map_step_input(&mut self, input: &StepInput) -> Result<StepInput> {
        self.reclaim_abandoned();
        let mut out = input.clone();
        for s in &mut out.reset_state_slots {
            *s = self.acquire(*s)?;
        }
        for s in &mut out.state_slots {
            if *s >= 0 {
                *s = self.active_phys(*s)?;
            }
        }
        Ok(out)
    }

    /// `(src_prefix, dst_active)` restore copies -> physical (dst acquired).
    pub fn map_restore_copies(&mut self, copies: &[(i32, i32)]) -> Result<Vec<(i32, i32)>> {
        self.reclaim_abandoned();
        copies
            .iter()
            .map(|&(src, dst)| Ok((self.mapper.translate(src), self.acquire(dst)?)))
            .collect()
    }

    /// `(src_active, dst_prefix)` save copies -> physical.
    pub fn map_save_copies(&mut self, copies: &[(i32, i32)]) -> Result<Vec<(i32, i32)>> {
        self.reclaim_abandoned();
        copies
            .iter()
            .map(|&(src, dst)| Ok((self.active_phys(src)?, self.mapper.translate(dst))))
            .collect()
    }

    pub fn release(&mut self, slots: &[i32]) {
        self.reclaim_abandoned();
        for &s in slots {
            let _ = self.mapper.release_logical(s);
        }
    }

    /// Records the round and returns the physical slot of each sequence.
    pub fn begin_round(&mut self, round: &MtpRoundInput) -> Result<Vec<i32>> {
        self.reclaim_abandoned();
        let b = round.num_seqs.max(0) as usize;
        let k1 = round.mtp_steps.max(0) as usize + 1;
        ensure!(
            round.state_slots.len() == b && round.out_state_slots.len() == b * k1,
            "spec round: {} state slots / {} candidates for {b} seqs x {k1}",
            round.state_slots.len(),
            round.out_state_slots.len()
        );
        let mut phys = Vec::with_capacity(b);
        for &s in &round.state_slots {
            phys.push(self.active_phys(s)?);
        }
        let mut seen = phys.clone();
        seen.sort_unstable();
        seen.dedup();
        ensure!(
            seen.len() == b,
            "spec round: two sequences share a physical slot {phys:?}"
        );
        self.pending = Some(PendingRound {
            state_log: round.state_slots.clone(),
            out_log: round.out_state_slots.clone(),
            phys: phys.clone(),
            base_pos: round.base_kv_lens.clone(),
            k1,
        });
        Ok(phys)
    }

    /// Hands each surviving sequence's physical slot to its winning candidate; frees finished ones.
    pub fn commit_sync(&mut self, sync: &MtpSyncInput) -> Result<Option<SpecCommit>> {
        let Some(p) = self.pending.take() else {
            return Ok(None);
        };
        let b = p.state_log.len();
        let k = p.k1 - 1;
        ensure!(
            sync.num_seqs.max(0) as usize == b && sync.mtp_steps.max(0) as usize == k,
            "spec sync for {} seqs x K={} after a round of {b} x K={k}",
            sync.num_seqs,
            sync.mtp_steps
        );
        let mut phys = p.phys.clone();
        let mut accept_idx = Vec::with_capacity(b);
        for (i, (&old, ph)) in p.state_log.iter().zip(phys.iter_mut()).enumerate() {
            let j = SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, i, k);
            accept_idx.push(j as i32);
            if sync.mtp_seq_slots.get(i).copied().unwrap_or(-1) >= 0 {
                let chosen = p.out_log[i * p.k1 + j];
                let (moved, _) = self.mapper.transfer_verify_winner(old, chosen);
                ensure!(
                    moved == *ph,
                    "spec sync: slot {old} -> {chosen} moved phys {moved}, round ran on {ph}"
                );
            } else {
                let _ = self.mapper.release_logical(old);
                *ph = -1;
            }
        }
        Ok(Some(SpecCommit {
            phys,
            accept_idx,
            base_pos: p.base_pos,
            k1: p.k1,
            row_stride: p.k1,
        }))
    }

    #[cfg(test)]
    pub fn check(&self) -> Result<()> {
        self.mapper.assert_invariants()
    }
}

/// Verify step of one round: `[last, d_0..d_{K-1}]` per sequence at positions `L..=L+K`, logits
/// on every row, on the given physical state slots.
pub fn build_verify_step(
    round: &MtpRoundInput,
    drafts: &[i32],
    phys_slots: &[i32],
) -> Result<StepInput> {
    let b = round.num_seqs.max(0) as usize;
    let k = round.mtp_steps.max(0) as usize;
    let k1 = k + 1;
    let mbs = round.max_blocks_per_seq.max(0) as usize;
    ensure!(b > 0 && k > 0, "verify step: {b} seqs x K={k}");
    ensure!(
        drafts.len() == b * k
            && round.last_accepted_tokens.len() == b
            && round.base_kv_lens.len() == b
            && phys_slots.len() == b
            && round.verify_slot_mapping.len() == b * k1
            && round.block_table.len() == b * mbs,
        "verify step: inconsistent round ({b} seqs, K={k}, {} drafts, {} slots, {} bt)",
        drafts.len(),
        round.verify_slot_mapping.len(),
        round.block_table.len()
    );
    ensure!(
        round.rope_pos_deltas.iter().all(|&d| d == 0),
        "verify step: M-RoPE deltas are not supported by DeepSeek-V4.1"
    );
    let n = b * k1;
    let mut token_ids = vec![0i32; n];
    SpecRoundHelpers::build_verify_tokens(
        &round.last_accepted_tokens,
        drafts,
        b,
        k,
        &mut token_ids,
    );
    let mut positions = Vec::with_capacity(n);
    let mut seq_lens = Vec::with_capacity(b);
    let mut query_start_loc = Vec::with_capacity(b + 1);
    query_start_loc.push(0);
    let mut max_kv_len = round.max_kv_len;
    for (i, &base) in round.base_kv_lens.iter().enumerate() {
        ensure!(base >= 0, "verify step: negative kv length {base}");
        positions.extend((0..k1 as i32).map(|j| base + j));
        seq_lens.push(base + k1 as i32);
        query_start_loc.push(((i + 1) * k1) as i32);
        max_kv_len = max_kv_len.max(base + k1 as i32);
    }
    Ok(StepInput {
        token_ids,
        positions,
        slot_mapping: round.verify_slot_mapping.clone(),
        block_table: round.block_table.clone(),
        max_blocks_per_seq: round.max_blocks_per_seq,
        seq_lens,
        query_start_loc,
        state_slots: phys_slots.to_vec(),
        reset_state_slots: Vec::new(),
        logit_token_indices: (0..n as i32).collect(),
        num_seqs: b as i32,
        num_tokens: n as i32,
        max_q_len: k1 as i32,
        max_kv_len,
        is_pure_decode: false,
        prompt_skip: Default::default(),
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: round.mtp_seq_slots.clone(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    })
}

/// Spec state of one rank (identical on every TP rank: same inputs, deterministic drafter).
pub struct Dsv41Spec {
    pub cfg: SpecConfig,
    pub max_batch: usize,
    pub slots: SpecSlots,
    pub(super) ngram: NgramLookupDrafter,
    pub stats: SpecStats,
    rank: usize,
    /// dspark: `(slots, positions)` captured by the current normal step, committed after its forward.
    pub pending_prefill_ctx: Option<(Vec<i32>, Vec<i32>)>,
    /// dspark with `ONECAT_DSV41_SPEC_GRAPHS=1` and CUDA graphs on (`spec_graph.rs`).
    pub graphs: Option<SpecGraphState>,
    /// `ONECAT_DSV41_SPEC_PHASES=1`: per-phase round time (`spec_phase.rs`); off by default.
    pub phases: PhaseTimer,
    /// `ONECAT_DSV41_SPEC_ENGRAM_PREFETCH=1` (`spec_prefetch.rs`); off by default.
    pub engram_prefetch: bool,
    pub window: SpecWindow, // ONECAT_DSV41_SPEC_CONF / _WINDOW (spec_window.rs); off by default
    /// W27 `ONECAT_DSV41_SPEC_SOLO` (spec_solo.rs); `None` = off (default).
    pub solo: Option<SoloMode>,
    /// W30 `ONECAT_DSV41_SPEC_MULTI` (spec_multi.rs); `writers` 1 = off (default).
    pub multi: SpecMulti,
    /// Verify rows per sequence of the last graph round when it cut 2+ chats (taken by its sync).
    pub(super) cut_w1: Option<usize>,
    pub host: Option<HostRounds>, // ONECAT_PROMPT_LOOKUP (prompt_lookup.rs); `None` = off
}

impl Dsv41Spec {
    /// `None` when off. Fails for what the eager single-stage path does not cover.
    pub fn build(
        cfg: SpecConfig,
        rank: usize,
        max_batch: usize,
        num_prefix_slots: usize,
        single_stage: bool,
        cudagraph: bool,
    ) -> Result<Option<Self>> {
        Self::build_with(
            cfg,
            rank,
            max_batch,
            num_prefix_slots,
            single_stage,
            cudagraph,
            |k| std::env::var(k).ok(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_with(
        cfg: SpecConfig,
        rank: usize,
        max_batch: usize,
        num_prefix_slots: usize,
        single_stage: bool,
        cudagraph: bool,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>> {
        // W27 (CP-50 ON-5): read before the drafting-off return, so a set switch without drafting stops the load.
        let solo = spec_solo_for(&cfg, get(ENV_SPEC_SOLO).as_deref())?;
        multi_set_without_spec(&cfg, &get)?; // W30: likewise
        match cfg.mode {
            SpecMode::Off => return Ok(None),
            SpecMode::Dspark => {
                ensure!(
                    get(ENV_SPEC_DSPARK_ALLOW).as_deref().map(str::trim) == Some("1"),
                    "{ENV_SPEC}=dspark: the EXL3 DSpark-5 drafter passed its CPU tests only; \
                     set {ENV_SPEC_DSPARK_ALLOW}=1 in a GPU test window, else use ngram or off"
                );
                ensure!(
                    max_batch <= DSPARK_MAX_DRAFT_BATCH,
                    "{ENV_SPEC}=dspark: max_batch {max_batch} > {DSPARK_MAX_DRAFT_BATCH} draft rows"
                );
            }
            SpecMode::Ngram | SpecMode::Host => {}
        }
        ensure!(
            single_stage,
            "{ENV_SPEC}: single-node only (one pipeline stage); PP4 has pp_worker/dspark"
        );
        let dspark = cfg.mode == SpecMode::Dspark;
        let graphs_on = parse_spec_graphs(get(ENV_SPEC_GRAPHS).as_deref())?;
        ensure!(
            !cudagraph || (graphs_on && dspark) || cfg.mode == SpecMode::Host,
            "{ENV_SPEC}: the verify step runs eagerly; start with --no-cudagraph (GRAPHS=0), \
             or use dspark with {ENV_SPEC_GRAPHS}=1"
        );
        if graphs_on && !cudagraph && rank == 0 {
            warn!("{ENV_SPEC_GRAPHS}=1 ignored: CUDA graphs are off (eager rounds)");
        }
        if let Some(l) = &cfg.lookup {
            l.check(max_batch, graphs_on && cudagraph, rank)?;
        }
        let graphs = (graphs_on && cudagraph && dspark).then(SpecGraphState::default);
        let phases = PhaseTimer::parse(get(ENV_SPEC_PHASES).as_deref())?;
        let engram_prefetch = parse_engram_prefetch(get(ENV_SPEC_ENGRAM_PREFETCH).as_deref())?;
        let mut window = SpecWindow::build(&get, &cfg, graphs.is_some(), rank)?;
        let multi = spec_multi_for(&cfg, solo, &window.cfg, graphs.is_some(), max_batch, &get)?;
        window.multi = multi.writers;
        let slots = SpecSlots::new(max_batch, cfg.widest(), num_prefix_slots);
        let ngram = NgramLookupDrafter::new(cfg.k, max_batch, max_batch + 2);
        if rank == 0 {
            info!(
                k = cfg.k,
                max_batch,
                logical_slots = slots.logical_usable(),
                phys_slots = max_batch,
                num_prefix_slots,
                log_every = cfg.log_every,
                drafter = ?cfg.mode,
                graphs = graphs.is_some(),
                phases = phases.on(),
                engram_prefetch,
                solo = ?solo,
                multi = multi.writers,
                "DSV41 speculative decoding ON (greedy verify)"
            );
        }
        Ok(Some(Self {
            host: HostRounds::new(&cfg, max_batch, cudagraph),
            cfg,
            max_batch,
            slots,
            ngram,
            stats: SpecStats::default(),
            rank,
            pending_prefill_ctx: None,
            graphs,
            phases,
            engram_prefetch,
            window,
            solo,
            multi,
            cut_w1: None,
        }))
    }

    pub fn draft(&self, round: &MtpRoundInput) -> Vec<i32> {
        self.ngram.draft_batch(round)
    }

    pub fn observe_prefill(&mut self, input: &StepInput, sampled: &[i32]) {
        self.ngram.observe_prefill(input, sampled);
    }

    /// Host side of a sync: drafter history, slot hand-over, counters. Returns the rollback commit.
    pub fn sync(&mut self, sync: &MtpSyncInput) -> Result<Option<SpecCommit>> {
        if self.cfg.uses_history() {
            self.ngram.observe_sync(sync);
        }
        let commit = self.slots.commit_sync(sync)?;
        let k = sync.mtp_steps.max(0) as usize;
        for (i, &slot) in sync.mtp_seq_slots.iter().enumerate() {
            if slot >= 0 {
                let j = SpecRoundHelpers::clamped_accept_index(&sync.accept_indices, i, k);
                self.stats.observe_seq(k, j);
            }
        }
        let every = self.cfg.log_every;
        self.window.observe(sync, self.stats.rounds, every);
        if self.rank == 0
            && every > 0
            && self.stats.rounds > 0
            && self.stats.rounds.is_multiple_of(every)
        {
            info!(stats = %self.stats.summary(), "DSV41 spec acceptance");
            if self.phases.on() {
                info!(phases = %self.phases.summary(), "DSV41 spec phases (mean ms per round)");
            }
        }
        Ok(commit)
    }
}

impl Drop for Dsv41Spec {
    fn drop(&mut self) {
        if self.rank == 0 && self.stats.rounds > 0 {
            info!(stats = %self.stats.summary(), "DSV41 spec acceptance (final)");
            if let Some(g) = &self.graphs {
                info!(graphs = %g.summary(), "DSV41 spec graph rounds (final)");
            }
            if self.phases.on() {
                info!(phases = %self.phases.summary(), "DSV41 spec phases (final, mean ms)");
            }
        }
    }
}

impl DeepseekV41Rank {
    #[inline]
    pub(super) fn spec_mut(&mut self) -> Result<&mut Dsv41Spec> {
        self.spec
            .as_mut()
            .ok_or_else(|| anyhow!("DSV41 speculative decoding is off ({ENV_SPEC})"))
    }

    /// Spec mode: the scheduler step with physical state slots. `None` when off.
    pub(super) fn spec_map_step(&mut self, input: &StepInput) -> Result<Option<StepInput>> {
        match self.spec.as_mut() {
            Some(s) => Ok(Some(s.slots.map_step_input(input)?)),
            None => Ok(None),
        }
    }

    /// Prefix snapshot copies in physical slots (`restore`: dst is an active slot).
    pub(super) fn spec_map_copies(
        &mut self,
        copies: &[(i32, i32)],
        restore: bool,
    ) -> Result<Vec<(i32, i32)>> {
        match self.spec.as_mut() {
            Some(s) if restore => s.slots.map_restore_copies(copies),
            Some(s) => s.slots.map_save_copies(copies),
            None => Ok(copies.to_vec()),
        }
    }

    pub(super) fn spec_release(&mut self, slots: &[i32]) {
        if let Some(s) = self.spec.as_mut() {
            s.slots.release(slots);
        }
    }

    /// Draft (host n-gram) + eager verify of `B * (K+1)` rows; returns `(drafts, verify)`.
    pub(super) fn spec_execute_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let t0 = Instant::now();
        self.spec_phase_start();
        let b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        let max_batch = self.step_io.max_batch;
        let spec = self.spec_mut()?;
        ensure!(
            b > 0 && b <= spec.max_batch.min(max_batch) && (1..=spec.cfg.k).contains(&k),
            "DSV41 spec round: {b} seqs (max {}) x K={k} (max {})",
            spec.max_batch,
            spec.cfg.k
        );
        let dspark = spec.cfg.mode == SpecMode::Dspark;
        let (drafts, phys) = if dspark {
            let phys = spec.slots.begin_round(round)?;
            self.spec_phase(Phase::HostPre, false);
            let drafts = self.spec_dspark_draft(sess, comm, round, &phys, stream)?;
            (self.spec_lookup_fill(round, drafts), phys)
        } else {
            let drafts = spec.draft(round);
            (drafts, spec.slots.begin_round(round)?)
        };
        self.spec_phase(Phase::Draft, false);
        let step = build_verify_step(round, &drafts, &phys)?;

        self.prepare_step_phys(&step, stream)?;
        self.spec_phase(Phase::HostMid, false);
        self.verify_save_c2 = true;
        if dspark {
            self.spec_dspark_verify_capture(step.num_tokens);
        }
        let fwd =
            self.forward_prepared_cancelable(sess, comm, step.forward_dims(), None, None, stream);
        self.verify_save_c2 = false;
        if dspark {
            self.dspark_clear_aux_capture();
        }
        fwd?;
        self.spec_phase_sync(stream)?;
        self.spec_phase(Phase::VerifyFwd, false);
        let k1 = k + 1;
        self.snapshot_verify_c2_by_slot(&phys, k1, stream)?;

        let verify = self.spec_finish_verify(sess, comm, round, b * k1, stream)?;
        self.spec_phase(Phase::Finish, false);
        self.spec_phase_end(false);
        let spec = self.spec_mut()?;
        spec.stats.rounds += 1;
        spec.stats.round_ms_sum += t0.elapsed().as_secs_f64() * 1e3;
        Ok((drafts, verify))
    }

    /// Outside any graph: greedy top-1 of the `n` verify rows on every rank, D2H, and the
    /// exact FP16 logits when the engine samples (non-greedy); ends with a stream sync.
    pub(super) fn spec_finish_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        n: usize,
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let rows = n as i32;
        self.lm_head.finish_greedy_argmax(
            comm,
            rows,
            DeviceMutPtr::from_buf(&self.lm_head.d_verify_tokens),
            false,
            true,
            false,
            stream,
        )?;
        let mut verify = vec![0i32; n];
        self.lm_head
            .d_verify_tokens
            .copy_to_host_slice(&mut verify, stream)?;
        if round.materialize_logits {
            // Exact FP16 logits of every row for the engine's rejection sampler (non-greedy).
            self.lm_head.project_logits_only(
                sess,
                DevicePtr::from_buf(&self.d_block_out_fp16),
                rows,
                DeviceMutPtr::from_buf(&self.d_workspace),
                self.d_workspace.len(),
                0,
                4096,
                stream,
            )?;
        }
        ops_mem::stream_sync(stream)?;
        Ok(verify)
    }

    /// Accept commit: slot hand-over, c2 partial state + Engram history rolled to the prefix.
    pub(super) fn spec_execute_sync(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        sync: &MtpSyncInput,
        stream: OnecatStream,
    ) -> Result<()> {
        let s = self.spec_mut()?;
        let cut_w1 = s.cut_w1.take();
        let Some(mut commit) = s.sync(sync)? else {
            return Ok(());
        };
        commit.row_stride = cut_w1.unwrap_or(commit.k1);
        self.commit_verify_accept(&commit.phys, &commit.accept_idx, commit.k1 as i32, stream)?;
        if self.spec_graph_sync(graph_cache, &commit, stream)? {
            return Ok(());
        }
        self.spec_dspark_commit(sess, comm, &commit, stream)
    }

    /// `prepare_step` in spec mode: physical slots, plus the dspark aux capture of a normal step.
    pub(super) fn spec_prepare_step(
        &mut self,
        mapped: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_clear_flags();
        self.prepare_step_phys(mapped, stream)?;
        self.spec_dspark_prepare_aux(mapped, stream)
    }

    pub(super) fn spec_prefill_sync(&mut self, input: &StepInput, sampled: &[i32]) {
        if let Some(s) = self.spec.as_mut()
            && s.cfg.uses_history()
        {
            s.observe_prefill(input, sampled);
        }
    }
}

#[cfg(test)]
#[path = "spec_tests.rs"]
mod tests;
