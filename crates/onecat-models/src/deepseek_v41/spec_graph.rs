// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec-graphs — CUDA Graph rounds for single-node DSpark speculative decoding (TP4).
//
// Off by default. `ONECAT_DSV41_SPEC_GRAPHS=1` with `ONECAT_DSV41_SPEC=dspark` and CUDA graphs on
// lets the engine capture, per `(bucket, K)` tier, three graphs through the `ModelRunner` MTP
// capture hooks (`capture_mtp_bucket_lockstep`, TP lockstep with barriers):
//
// - draft:  the DSpark-5 forward (`run_dspark_draft_forward_raw`, `bucket` rows, K Markov steps);
// - verify: the target forward of `bucket * (K+1)` rows with the c2 history save and the direct aux
//           capture of every row, captured at kv_len `min(graph_max_kv_len, 16,384)`;
// - sync:   the drafter ctx commit (`run_dspark_ctx_commit_raw`) of the same `bucket * (K+1)` rows.
//
// A round replays them in that order. The host keeps everything that depends on the accepted
// tokens: the draft meta upload, the drafts D2H, the verify step upload (tokens, positions, block
// table, Engram rows), the c2 snapshot by slot, the greedy argmax + D2H, and the slot hand-over and
// rollback copies of the sync. Rounds that cannot replay (no bucket, other K, kv above the cap) run
// the eager round of `spec.rs`, unchanged. FROZEN.md in tools/optb/spec-graphs lists the host
// decisions a capture freezes.
//
// Plain decode steps (after prefill, the last token, near max_context) replay the decode graphs.
// In this mode those graphs also capture the step's aux rows and commit them to the ctx ring
// (`prepare_graph_capture` arms it, `prepare_graph_replay` uploads the slots and positions), so
// the drafter context matches the eager path's `spec_dspark_prepare_aux` + `spec_after_forward`.

use anyhow::{Result, anyhow, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, GraphCache, OnecatStream, Session};
use tracing::{info, warn};

use crate::{
    GraphCaptureDims, MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE,
    MtpRoundInput, StepInput, spec_graph_key,
};

use super::DeepseekV41Rank;
use super::dspark_exl3::dspark_commit_rows;
use super::spec::{MAX_ROUND_K, SpecCommit, SpecMode, build_verify_step};
use super::spec_long::{tier_key, verify_tier};
use super::spec_phase::Phase;
use super::spec_widths::CutRows;
use super::spec_window::{cut_drafts, cut_round, widen_outputs};
use super::types::{DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH};

pub const ENV_SPEC_GRAPHS: &str = "ONECAT_DSV41_SPEC_GRAPHS";
/// Highest kv_len a verify graph is captured at (amend3b `DSV41_GRAPH_MAX_KV_LEN`): above 16,384
/// the eager forward switches Layers 24/28/32/36 to candidate pruning, so a capture above it would
/// take that path on every short round too. Longer rounds run eager.
pub const SPEC_GRAPH_MAX_KV_LEN: i32 = 16_384;

/// `ONECAT_DSV41_SPEC_GRAPHS`: unset / `0` / `off` = off, `1` = on.
pub fn parse_spec_graphs(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1") => Ok(true),
        Some(v) => Err(anyhow!("{ENV_SPEC_GRAPHS}={v}: expected 0 or 1")),
    }
}

/// kv_len of a verify capture: the engine's decode graph cap, at most 16,384.
pub fn spec_graph_kv_cap(graph_max_kv_len: i32) -> i32 {
    graph_max_kv_len.clamp(1, SPEC_GRAPH_MAX_KV_LEN)
}

/// Why a round runs eager instead of replaying.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EagerWhy {
    /// The engine sent no bucket (too many sequences, or its own kv cap).
    NoBucket,
    /// Draft width outside the captured tier.
    Width,
    /// More sequences than the bucket, or a bucket the drafter cannot hold.
    Batch,
    /// Some sequence's verify rows reach past the capture kv_len.
    OverCap,
    /// One of the three graphs of the tier is missing.
    NotCaptured,
}

/// The bucket a round replays at, or why it runs eager. `round_kv` = max over sequences of
/// `base_kv_len + K + 1` (the verify step's kv length).
pub fn plan_graph_round(
    bucket: Option<usize>,
    b: usize,
    k: usize,
    max_k: usize,
    round_kv: i32,
    cap: i32,
    has: impl Fn(u64) -> bool,
) -> std::result::Result<usize, EagerWhy> {
    let bucket = bucket.ok_or(EagerWhy::NoBucket)?;
    if k != max_k || !(1..=MAX_ROUND_K).contains(&k) {
        return Err(EagerWhy::Width);
    }
    if b == 0
        || b > bucket
        || bucket > DSPARK_MAX_DRAFT_BATCH
        || bucket * (k + 1) > DSPARK_AUX_MAX_TOKS
    {
        return Err(EagerWhy::Batch);
    }
    if round_kv > cap {
        return Err(EagerWhy::OverCap);
    }
    let all = [
        MTP_DRAFT_GRAPH_BASE,
        MTP_VERIFY_GRAPH_BASE,
        MTP_SYNC_GRAPH_BASE,
    ]
    .iter()
    .all(|&base| has(spec_graph_key(base, bucket, k, max_k)));
    if all {
        Ok(bucket)
    } else {
        Err(EagerWhy::NotCaptured)
    }
}

/// Ctx rows padded to `run` with skipped rows (slot `-1`, position 0).
pub fn pad_ctx_rows(slots: &[i32], pos: &[i32], run: usize) -> Result<(Vec<i32>, Vec<i32>)> {
    ensure!(
        slots.len() == pos.len() && slots.len() <= run && run <= DSPARK_AUX_MAX_TOKS,
        "ctx rows: {} slots / {} positions padded to {run} (max {DSPARK_AUX_MAX_TOKS})",
        slots.len(),
        pos.len()
    );
    let mut s = slots.to_vec();
    let mut p = pos.to_vec();
    s.resize(run, -1);
    p.resize(run, 0);
    Ok((s, p))
}

/// Ctx rows of a pure decode step (one row per sequence: its physical slot and position),
/// padded to `bucket`.
pub fn decode_ctx_rows(input: &StepInput, bucket: usize) -> Result<(Vec<i32>, Vec<i32>)> {
    let b = input.num_seqs.max(0) as usize;
    ensure!(
        input.num_tokens.max(0) as usize == b
            && input.positions.len() == b
            && input.state_slots.len() == b,
        "decode graph ctx rows: {b} seqs, {} tokens, {} positions, {} slots",
        input.num_tokens,
        input.positions.len(),
        input.state_slots.len()
    );
    pad_ctx_rows(&input.state_slots, &input.positions, bucket)
}

/// Graph state of the spec rounds (`Dsv41Spec::graphs`; `None` when off).
#[derive(Debug, Default)]
pub struct SpecGraphState {
    /// Draft width of the tier being captured (`set_mtp_capture_width`).
    capture_k: usize,
    /// Dims of the verify tier being captured.
    verify_dims: Option<GraphCaptureDims>,
    /// A decode graph capture is armed: its forward commits this many aux rows to the ctx ring.
    decode_ctx_rows: Option<usize>,
    /// `(bucket, K)` of the last round if it replayed (its sync replays the sync graph).
    last_graph_round: Option<(usize, usize)>,
    pub graph_rounds: u64,
    pub eager_rounds: u64,
    pub eager_over_cap: u64,
    /// `ONECAT_DSV41_SPEC_LONG` (`spec_long.rs`): long verify capture lengths, ascending (empty = off), the length
    /// of the verify capture being prepared (`None` = the short one), and the rounds that replayed a long one.
    pub long_lens: Vec<i32>,
    pub capture_kv: Option<i32>,
    pub long_rounds: u64,
    /// W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS` (spec_widths.rs): rounds with per-chat widths.
    pub widths: super::spec_widths::WidthStats,
}

impl SpecGraphState {
    pub fn summary(&self) -> String {
        format!(
            "graph_rounds={} eager_rounds={} eager_over_cap={}",
            self.graph_rounds, self.eager_rounds, self.eager_over_cap
        ) + &if self.long_lens.is_empty() {
            String::new()
        } else {
            format!(" long_rounds={}", self.long_rounds)
        } + &self.widths.summary()
    }
}

impl DeepseekV41Rank {
    fn spec_graphs(&self) -> Option<&SpecGraphState> {
        self.spec.as_ref()?.graphs.as_ref()
    }

    fn spec_graphs_mut(&mut self) -> Option<&mut SpecGraphState> {
        self.spec.as_mut()?.graphs.as_mut()
    }

    fn spec_graph_tier(&self, bucket: usize) -> Result<(usize, usize)> {
        let g = self
            .spec_graphs()
            .ok_or_else(|| anyhow!("DSV41 spec graphs are off ({ENV_SPEC_GRAPHS})"))?;
        let k = g.capture_k;
        ensure!(
            (1..=MAX_ROUND_K).contains(&k)
                && (1..=DSPARK_MAX_DRAFT_BATCH).contains(&bucket)
                && bucket * (k + 1) <= DSPARK_AUX_MAX_TOKS,
            "DSV41 spec graph tier: bucket {bucket} x K={k}"
        );
        Ok((k, k + 1))
    }

    /// `spec_capture_widths`: `[K]` when spec graphs are on (plus the window's narrower verify
    /// widths with `ONECAT_DSV41_SPEC_WINDOW`), else none.
    pub(super) fn spec_graph_widths(&self) -> Vec<usize> {
        match (self.spec.as_ref(), self.spec_graphs()) {
            (Some(s), Some(_)) => std::iter::once(s.cfg.k)
                // Lookup rounds (spec_lookup.rs): DSpark's own full width below the widened K.
                .chain(s.cfg.lookup.map(|l| l.draft_k))
                .chain(s.window.cfg.extra_widths(s.cfg.draft_k()))
                .collect(),
            _ => Vec::new(),
        }
    }

    pub(super) fn spec_graph_set_width(&mut self, k: usize) {
        if let Some(g) = self.spec_graphs_mut() {
            g.capture_k = k;
        }
    }

    /// Every capture-only switch off: verify c2 save, aux capture, decode ctx commit.
    pub(super) fn spec_graph_clear_flags(&mut self) {
        let Some(g) = self.spec_graphs_mut() else {
            return;
        };
        g.verify_dims = None;
        g.decode_ctx_rows = None;
        self.end_verify_capture();
    }

    /// Uploads `run` ctx rows (`d_ctx_slots`, `d_ctx_positions`) for a graph ctx commit.
    fn spec_graph_upload_ctx(
        &mut self,
        slots: &[i32],
        pos: &[i32],
        run: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (s, p) = pad_ctx_rows(slots, pos, run)?;
        let d = self.dspark_mut()?;
        d.h_ctx_slots[..run].copy_from_slice(&s);
        d.h_ctx_positions[..run].copy_from_slice(&p);
        d.d_ctx_slots
            .copy_from_host_slice(&d.h_ctx_slots[..run], stream)?;
        d.d_ctx_positions
            .copy_from_host_slice(&d.h_ctx_positions[..run], stream)?;
        Ok(())
    }

    pub(super) fn spec_graph_prepare_draft(
        &mut self,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_clear_flags();
        self.spec_graph_tier(bucket)?;
        self.dspark_stage_draft_meta(&[], &[], &[], bucket, stream, None)
    }

    pub(super) fn spec_graph_forward_draft(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (k, _) = self.spec_graph_tier(bucket)?;
        let k = self.spec.as_ref().map_or(k, |s| s.cfg.draft_k());
        ensure!(k <= DSPARK_BLOCK_SIZE, "DSpark draft graph: K={k}");
        self.run_dspark_draft_forward_raw(sess, comm, bucket, k, stream)
    }

    pub(super) fn spec_graph_prepare_verify(
        &mut self,
        sess: &Session,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_clear_flags();
        // W30 B1: a width of `RAGGED_CAPTURE_WIDTH_BASE + rows` captures a ragged verify graph (spec_widths.rs).
        let ragged = self
            .spec_graphs()
            .and_then(|g| super::spec_widths::ragged_capture_rows(g.capture_k));
        let k1 = match ragged {
            Some(_) => 0,
            None => self.spec_graph_tier(bucket)?.1,
        };
        let full = self.graph_max_kv_len;
        let long = self.spec_graphs().and_then(|g| g.capture_kv);
        self.graph_max_kv_len = long.unwrap_or_else(|| spec_graph_kv_cap(full));
        let dims = match ragged {
            Some(rows) => self.prepare_verify_capture_rows(bucket, rows, stream),
            None => self.prepare_verify_capture(sess, bucket, k1, stream),
        };
        self.graph_max_kv_len = full;
        let dims = dims?;
        if let Some(g) = self.spec_graphs_mut() {
            g.verify_dims = Some(dims);
        }
        Ok(())
    }

    pub(super) fn spec_graph_forward_verify(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<()> {
        let dims = self
            .spec_graphs()
            .and_then(|g| g.verify_dims)
            .ok_or_else(|| anyhow!("DSV41 spec verify forward without a prepared capture"))?;
        let n = self.layers.len();
        self.forward_prepared_layer_range(sess, comm, dims, None, 0, n, true, true, None, stream)?;
        Ok(())
    }

    pub(super) fn spec_graph_prepare_sync(
        &mut self,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_clear_flags();
        let (_, k1) = self.spec_graph_tier(bucket)?;
        self.spec_graph_upload_ctx(&[], &[], bucket * k1, stream)
    }

    pub(super) fn spec_graph_forward_sync(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let (_, k1) = self.spec_graph_tier(bucket)?;
        self.run_dspark_ctx_commit_raw(sess, comm, (bucket * k1) as i32, stream)
    }

    /// A spec round from the captured graphs; `None` when it must run eager (the caller does).
    pub(super) fn spec_graph_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        bucket: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        if self.spec_graphs().is_none() {
            return Ok(None);
        }
        self.spec_graph_clear_flags();
        let b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        let k1 = k + 1;
        let (max_k, draft_k, max_b) = {
            let s = self.spec_mut()?;
            ensure!(
                s.cfg.mode == SpecMode::Dspark,
                "DSV41 spec graphs need dspark"
            );
            (
                s.cfg.k,
                s.cfg.draft_k(),
                s.max_batch.min(self.step_io.max_batch),
            )
        };
        ensure!(
            (1..=max_b).contains(&b) && round.base_kv_lens.len() == b,
            "DSV41 spec graph round: {b} seqs (max {max_b}), {} kv lengths",
            round.base_kv_lens.len()
        );
        // W30 B1 test pin: every greedy shared round counts, graph or eager (spec_widths.rs).
        let pinned = self.spec_widths_count_round(round);
        let round_kv = round
            .base_kv_lens
            .iter()
            .map(|&l| l.saturating_add(k1 as i32))
            .max()
            .unwrap_or(0);
        // ONECAT_DSV41_SPEC_LONG: past the short cap the verify graph of the smallest long length that holds it.
        let short = spec_graph_kv_cap(self.graph_max_kv_len);
        let (tier, cap) = verify_tier(
            round_kv,
            short,
            self.spec_graphs().map_or(&[], |g| &g.long_lens),
        );
        let plan = plan_graph_round(bucket, b, k, max_k, round_kv, cap, |key| {
            graph_cache.has(tier_key(tier, key))
        });
        let bucket = match plan {
            Ok(bucket) => bucket,
            Err(why) => {
                if let Some(g) = self.spec_graphs_mut() {
                    g.last_graph_round = None;
                    g.eager_rounds += 1;
                    g.eager_over_cap += u64::from(why == EagerWhy::OverCap);
                }
                return Ok(None);
            }
        };
        let t0 = std::time::Instant::now();
        self.spec_phase_start();
        let phys = self.spec_mut()?.slots.begin_round(round)?;
        self.spec_engram_prewarm(&round.last_accepted_tokens, &phys);

        // Draft graph: meta of the real sequences padded with dummy ones, drafts back to the host.
        self.dspark_stage_draft_meta(
            &round.last_accepted_tokens,
            &round.base_kv_lens,
            &phys,
            bucket,
            stream,
            None,
        )?;
        self.spec_phase(Phase::HostPre, true);
        graph_cache.launch(
            spec_graph_key(MTP_DRAFT_GRAPH_BASE, bucket, k, max_k),
            stream,
        )?;
        let mut drafts = vec![0i32; b * draft_k];
        self.dspark_ref()?
            .d_draft_out
            .copy_to_host_slice(&mut drafts, stream)?;
        // ONECAT_DSV41_SPEC_CONF: the drafter's top-1 probability of each draft (empty when off).
        let conf = self.dspark_draft_conf(b * draft_k, stream)?;
        ops_mem::stream_sync(stream)?;
        self.spec_phase(Phase::Draft, true);

        // W30 B1 ONECAT_DSV41_SPEC_MULTI_WIDTHS: each chat of a shared round verifies its own number of drafts.
        if let Some(out) = self.spec_widths_round(
            sess,
            comm,
            graph_cache,
            round,
            &phys,
            &drafts,
            &conf,
            bucket,
            tier,
            pinned,
            stream,
        )? {
            return self
                .spec_graph_round_done(bucket, k, tier, t0, out)
                .map(Some);
        }

        // ONECAT_DSV41_SPEC_WINDOW: verify only the first `w` drafts (`spec_window.rs`).
        let w = {
            let s = self.spec_mut()?;
            let has = |w| {
                graph_cache.has(tier_key(
                    tier,
                    spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k),
                ))
            };
            s.window
                .pick(&conf, b, draft_k, !round.materialize_logits, has)
        };
        // ONECAT_DSV41_SPEC_LOOKUP: a full window the text's own repetition agrees with grows to K.
        let (drafts, w) = self.spec_lookup_widen(round, drafts, w);
        {
            let s = self.spec_mut()?;
            let round_no = s.stats.rounds + 1;
            s.window.note_round(round_no, &conf, w, k);
            // W30: the sync commits a cut round of 2+ chats at the verify's own row stride.
            s.cut_w1 = (b >= 2 && w < k).then_some(CutRows::Stride(w + 1));
        }
        let cut = if w < k {
            Some((cut_round(round, w)?, cut_drafts(&drafts, b, k, w)))
        } else {
            None
        };
        let (v_round, v_drafts) = match &cut {
            Some((r, d)) => (r, d.as_slice()),
            None => (round, drafts.as_slice()),
        };
        let w1 = w + 1;

        // Verify graph: the step padded to `bucket * (w+1)` rows (Engram rows on the host).
        let step = build_verify_step(v_round, v_drafts, &phys)?;
        self.spec_verify_upload(sess, &step, bucket, w1, stream)?;
        self.spec_phase(Phase::HostMid, true);
        graph_cache.launch(
            tier_key(
                tier,
                spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k),
            ),
            stream,
        )?;
        self.spec_phase_sync(stream)?;
        self.spec_phase(Phase::VerifyFwd, true);
        self.snapshot_verify_c2_by_slot(&phys, w1, stream)?;
        let verify = self.spec_finish_verify(sess, comm, v_round, b * w1, stream)?;
        self.spec_phase(Phase::Finish, true);
        self.spec_phase_end(true);
        // Back to K drafts / K + 1 rows: pads never match, so the engine accepts at most `w`.
        let out = if cut.is_some() {
            widen_outputs(&drafts, &verify, b, w, k)?
        } else {
            (drafts, verify)
        };
        self.spec_graph_round_done(bucket, k, tier, t0, out)
            .map(Some)
    }

    /// Bookkeeping of a replayed round (its sync replays the sync graph of `(bucket, k)`).
    fn spec_graph_round_done(
        &mut self,
        bucket: usize,
        k: usize,
        tier: Option<usize>,
        t0: std::time::Instant,
        out: (Vec<i32>, Vec<i32>),
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let spec = self.spec_mut()?;
        spec.stats.rounds += 1;
        spec.stats.round_ms_sum += t0.elapsed().as_secs_f64() * 1e3;
        if let Some(g) = spec.graphs.as_mut() {
            g.last_graph_round = Some((bucket, k));
            g.graph_rounds += 1;
            g.long_rounds += u64::from(tier.is_some());
        }
        Ok(out)
    }

    /// Ctx commit of a sync from the sync graph when its round replayed; `false` = run it eager.
    pub(super) fn spec_graph_sync(
        &mut self,
        graph_cache: &GraphCache,
        commit: &SpecCommit,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some((max_k, last)) = self.spec.as_mut().and_then(|s| {
            let k = s.cfg.k;
            s.graphs.as_mut().map(|g| (k, g.last_graph_round.take()))
        }) else {
            return Ok(false);
        };
        let Some((bucket, k)) = last else {
            return Ok(false);
        };
        let key = spec_graph_key(MTP_SYNC_GRAPH_BASE, bucket, k, max_k);
        if commit.k1 != k + 1 || commit.phys.len() > bucket || !graph_cache.has(key) {
            warn!(
                bucket,
                k,
                k1 = commit.k1,
                seqs = commit.phys.len(),
                "DSV41 spec graph sync does not match its round; eager ctx commit"
            );
            return Ok(false);
        }
        let (slots, pos) = dspark_commit_rows(commit);
        self.spec_graph_upload_ctx(&slots, &pos, bucket * commit.k1, stream)?;
        graph_cache.launch(key, stream)?;
        Ok(true)
    }

    /// Decode graph capture in spec graph mode: aux capture of the `bucket` rows, and the ctx
    /// commit armed for `spec_after_forward` (warm-up rows skip: slot -1).
    pub(super) fn spec_graph_decode_capture(
        &mut self,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.spec_graphs().is_none() {
            return Ok(());
        }
        self.spec_graph_clear_flags();
        if !self.spec_graph_decode_commits(bucket) {
            // W27 `SPEC_SOLO=lean`: this bucket's graph is the plain graph of a load without drafting.
            self.dspark_clear_aux_capture();
            return Ok(());
        }
        ensure!(
            (1..=DSPARK_AUX_MAX_TOKS).contains(&bucket),
            "DSV41 spec decode graph: bucket {bucket} > {DSPARK_AUX_MAX_TOKS} aux rows"
        );
        self.dspark_set_direct_aux_capture(bucket as i32);
        self.spec_graph_upload_ctx(&[], &[], bucket, stream)?;
        if let Some(g) = self.spec_graphs_mut() {
            g.decode_ctx_rows = Some(bucket);
        }
        if self.rank == 0 {
            info!(
                bucket,
                "DSV41 spec graphs: decode graph commits its aux rows"
            );
        }
        Ok(())
    }

    /// Decode graph replay in spec graph mode: the step's ctx rows (`mapped` = physical slots).
    pub(super) fn spec_graph_decode_replay(
        &mut self,
        mapped: &StepInput,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.spec_graphs().is_none() {
            return Ok(());
        }
        self.spec_graph_clear_flags();
        if !self.spec_graph_decode_commits(bucket) {
            return Ok(());
        }
        let (slots, pos) = decode_ctx_rows(mapped, bucket)?;
        self.spec_graph_upload_ctx(&slots, &pos, bucket, stream)
    }

    /// Whether the decode graph of `bucket` captures and commits its rows' drafter context. The same answer at
    /// capture and at replay (both keyed by bucket): `false` only for buckets of 2+ under `SPEC_SOLO=lean`.
    /// W29 drafter loan: never, since a decode graph may replay while the KV pool holds the drafter's memory.
    fn spec_graph_decode_commits(&self, bucket: usize) -> bool {
        super::spec_lend::decode_graph_commits_with_lend(
            self.lend.is_some(),
            super::spec_solo::decode_graph_commits(self.spec.as_ref(), bucket),
        )
    }

    /// After a forward: in an armed decode capture, the ctx commit (recorded into the graph).
    pub(super) fn spec_graph_after_forward(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(rows) = self.spec_graphs().and_then(|g| g.decode_ctx_rows) else {
            return Ok(false);
        };
        self.run_dspark_ctx_commit_raw(sess, comm, rows as i32, stream)?;
        Ok(true)
    }
}

#[cfg(test)]
#[path = "spec_graph_tests.rs"]
mod tests;
