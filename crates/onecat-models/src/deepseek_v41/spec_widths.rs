// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-b1-widths — per-chat widths in shared draft rounds (W30 stage B1, off by default).
//
// `ONECAT_DSV41_SPEC_MULTI_WIDTHS` (needs `ONECAT_DSV41_SPEC_MULTI` 2 or 3; the load stops otherwise):
//   unset / `0` / `off`  today's behaviour: every chat of a shared round verifies one common width (spec_multi.rs).
//   `1`                  each chat of a shared round verifies its own number of drafts `w_i` in `0..=K`, chosen from
//                        the drafter's probabilities so that the round gives the most expected tokens per ms, with
//                        `b < sum(w_i + 1) <= 8` verify rows. A chat with `w_i = 0` verifies only its last token (one
//                        row, as in a plain step); the others still draft. The scheduler then runs a shared round for
//                        every 2..=MULTI greedy writers (no EWMA gate: a weak chat simply gets width 0).
//   anything else        the load stops.
//
// How a round runs (spec_graph.rs calls `spec_widths_round` after the draft graph): the verify step holds chat `s` at
// rows `q_start[s] .. q_start[s] + w_s + 1` (`build_verify_step_ragged`) and replays the verify graph captured for
// `rows` rows of `b` chats (`ragged_verify_graph_key`, captured by the engine for every `rows` in `b+1..=8`, short and
// long tiers). The c2 history is snapshot per chat from its own row start, the drafter ctx commit gets each chat's
// own rows (`SpecCommit::chat_rows`), and the engine gets K drafts / K + 1 verify tokens padded as a cut round does.
// The attention, compressor, indexer and Engram kernels already read each chat's rows from `query_start_loc` /
// `token_to_seq`; nothing on the GPU side changes. With the switch on, the uniform narrower verify graphs of buckets
// of 2+ chats are not captured (the ragged ones replace them); the full-K graph set stays.
// Tokens: as any round, greedy verify. A row's last bits can differ from a plain step or another round size at a
// near-tie (rule (c') of CP-20), as drafting does today.

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, GraphCache, OnecatStream, Session};
use tracing::{info, warn};

use crate::blocks::step_io_ragged::balanced_rows;
use crate::{GraphCaptureDims, MtpRoundInput, StepInput, ragged_verify_graph_key};

use super::DeepseekV41Rank;
use super::spec::{MAX_ROUND_K, SpecCommit, build_verify_step};
use super::spec_long::tier_key;
use super::spec_multi::{MULTI_MAX_ROWS, MULTI_MAX_WRITERS, right_share};
use super::spec_phase::Phase;
use super::spec_window::{DRAFT_PAD, VERIFY_PAD};
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, SPEC_HIST_ROWS,
};

pub const ENV_SPEC_MULTI_WIDTHS: &str = "ONECAT_DSV41_SPEC_MULTI_WIDTHS";

/// `ONECAT_DSV41_SPEC_MULTI_WIDTHS`: unset / `0` / `off` = off, `1` = on.
pub fn parse_spec_widths(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1") => Ok(true),
        Some(x) => bail!("{ENV_SPEC_MULTI_WIDTHS}={x}: expected off or 1"),
    }
}

/// Round wall ms of 2 chats by verify rows (index = rows). MEASURED H3M (CP-87, pin18): 4 rows 37.4, 6 rows 46.4,
/// 8 rows 54.1; 3, 5, 7 rows INFERRED from the nearest measured point at 4.175 ms per row (W30 b1calc).
const ROUND_MS_2: [f32; 9] = [0.0, 0.0, 0.0, 33.2, 37.4, 41.6, 46.4, 50.6, 54.1];
/// Round wall ms of 3 chats by verify rows. MEASURED H3M: 6 rows 46.2; 4, 5, 7, 8 rows INFERRED at 4.175 ms per row.
const ROUND_MS_3: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 37.9, 42.0, 46.2, 50.4, 54.6];

/// Round ms of `b` chats with `rows` verify rows; `None` outside the table.
fn round_ms(b: usize, rows: usize) -> Option<f32> {
    let t = match b {
        2 => &ROUND_MS_2,
        3 => &ROUND_MS_3,
        _ => return None,
    };
    t.get(rows).copied().filter(|&ms| ms > 0.0)
}

/// Plain decode step ms of `b` writers. MEASURED H3M (CP-87, pin18): 2 writers 24.4, 3 writers 28.6.
const PLAIN_MS: [f32; 4] = [0.0, 0.0, 24.4, 28.6];
/// Ms per verify row past the tables (their own slope).
const ROW_MS_PAST: f32 = 4.175;

/// CP-89 P-2 (the scheduler's floor, onecat-engine scheduler/spec_multi.rs): tokens per ms of a shared round of `b`
/// chats that verified `rows` rows and accepted `accepted` drafts in all, over the plain step's of `b` writers, by
/// the tables above (1.0 = the round paid as much as `1 + accepted / b` plain steps would have). Rows past the
/// tables (a round that left the per-chat path verifies K + 1 rows per chat) cost `ROW_MS_PAST` each. `None` for
/// other chat counts.
pub fn round_pay(b: usize, rows: usize, accepted: usize) -> Option<f32> {
    let plain = PLAIN_MS.get(b).copied().filter(|&ms| ms > 0.0)?;
    let last = MULTI_MAX_ROWS.min(rows).max(b + 1);
    let ms = round_ms(b, last)? + ROW_MS_PAST * rows.saturating_sub(last) as f32;
    Some(((b + accepted) as f32 / ms) / (b as f32 / plain))
}

/// Expected accepted drafts of a chat verifying `w` drafts with drafter probabilities `conf` (its own `k`).
fn expect_accepted(conf: &[f32], w: usize) -> f32 {
    let (mut p, mut t) = (1.0f32, 0.0f32);
    for j in 0..w {
        p *= right_share(conf.get(j).copied().unwrap_or(f32::NAN), j == 0);
        t += p;
    }
    t
}

/// Per-chat widths of a round of `b` (2..=3) chats with `k` drafts each: the `w_i` in `0..=k` with the most expected
/// tokens per ms among layouts of `b < sum(w_i + 1) <= 8` rows whose verify graph exists (`has_rows`). `conf` holds
/// the `b * k` drafter probabilities, chat by chat. Ties keep the first layout in order (chat 0's width slowest).
/// `None` when no layout qualifies (the caller runs the common-width round).
pub fn chat_widths(
    conf: &[f32],
    b: usize,
    k: usize,
    has_rows: impl Fn(usize) -> bool,
) -> Option<Vec<usize>> {
    if !(2..=MULTI_MAX_WRITERS).contains(&b) || k == 0 || k > MAX_ROUND_K {
        return None;
    }
    let exp: Vec<Vec<f32>> = (0..b)
        .map(|s| {
            let c = conf.get(s * k..(s + 1) * k).unwrap_or(&[]);
            (0..=k).map(|w| expect_accepted(c, w)).collect()
        })
        .collect();
    let n = (k + 1).pow(b as u32);
    let mut best: Option<(f32, Vec<usize>)> = None;
    let mut ws = vec![0usize; b];
    for idx in 0..n {
        let mut x = idx;
        for s in (0..b).rev() {
            ws[s] = x % (k + 1);
            x /= k + 1;
        }
        let rows: usize = ws.iter().map(|w| w + 1).sum();
        if rows <= b || rows > MULTI_MAX_ROWS {
            continue;
        }
        let Some(ms) = round_ms(b, rows) else {
            continue;
        };
        if !has_rows(rows) {
            continue;
        }
        let tokens = b as f32 + ws.iter().enumerate().map(|(s, &w)| exp[s][w]).sum::<f32>();
        let rate = tokens / ms;
        if best.as_ref().is_none_or(|(r, _)| rate > *r) {
            best = Some((rate, ws.clone()));
        }
    }
    best.map(|(_, ws)| ws)
}

/// Verify step of a round with `ws[s]` drafts for chat `s`: chat `s` holds rows `[last, d_0..d_{w_s - 1}]` at
/// positions `L..=L + w_s`, packed one chat after the other. The uniform round of `build_verify_step` with its rows
/// past each chat's width dropped (for equal widths it equals the cut round's step).
pub fn build_verify_step_ragged(
    round: &MtpRoundInput,
    drafts: &[i32],
    phys: &[i32],
    ws: &[usize],
) -> Result<StepInput> {
    let b = round.num_seqs.max(0) as usize;
    let k = round.mtp_steps.max(0) as usize;
    let k1 = k + 1;
    ensure!(
        ws.len() == b && ws.iter().all(|&w| w <= k),
        "ragged verify step: widths {ws:?} for {b} chats x K={k}"
    );
    let mut st = build_verify_step(round, drafts, phys)?;
    let keep = |v: &[i32]| -> Vec<i32> {
        v.chunks(k1)
            .zip(ws)
            .flat_map(|(c, &w)| c[..w + 1].iter().copied())
            .collect()
    };
    st.token_ids = keep(&st.token_ids);
    st.positions = keep(&st.positions);
    st.slot_mapping = keep(&st.slot_mapping);
    let mut max_kv = round.max_kv_len;
    st.query_start_loc.truncate(1);
    for (i, &w) in ws.iter().enumerate() {
        let next = st.query_start_loc[i] + (w + 1) as i32;
        st.query_start_loc.push(next);
        st.seq_lens[i] = round.base_kv_lens[i] + (w + 1) as i32;
        max_kv = max_kv.max(st.seq_lens[i]);
    }
    let n = st.query_start_loc[b];
    st.num_tokens = n;
    st.max_q_len = ws.iter().map(|&w| w as i32 + 1).max().unwrap_or(1);
    st.max_kv_len = max_kv;
    st.logit_token_indices = (0..n).collect();
    Ok(st)
}

/// Back to the engine's `[b, k]` drafts and `[b, k + 1]` verify tokens: chat `s`'s drafts past `ws[s]` are
/// `DRAFT_PAD`, its verify rows past `ws[s] + 1` `VERIFY_PAD` (pads never match, so it accepts at most `ws[s]`).
pub fn widen_outputs_ragged(
    drafts: &[i32],
    verify: &[i32],
    ws: &[usize],
    k: usize,
) -> Result<(Vec<i32>, Vec<i32>)> {
    let b = ws.len();
    let rows: usize = ws.iter().map(|w| w + 1).sum();
    ensure!(
        ws.iter().all(|&w| w <= k) && drafts.len() == b * k && verify.len() == rows,
        "ragged widen: widths {ws:?}, K={k}, {} drafts, {} verify rows",
        drafts.len(),
        verify.len()
    );
    let mut d = Vec::with_capacity(b * k);
    let mut v = Vec::with_capacity(b * (k + 1));
    let mut r0 = 0;
    for (s, &w) in ws.iter().enumerate() {
        d.extend_from_slice(&drafts[s * k..s * k + w]);
        d.extend(std::iter::repeat_n(DRAFT_PAD, k - w));
        v.extend_from_slice(&verify[r0..r0 + w + 1]);
        v.extend(std::iter::repeat_n(VERIFY_PAD, k - w));
        r0 += w + 1;
    }
    Ok((d, v))
}

/// The accepted rows' drafter-context rows of a sync after a ragged round: chat `i` owns `rows[i]` rows, its rows past
/// the accepted index skipped (slot -1). Equal `rows` give `spec_multi::commit_rows` with that row stride.
pub fn commit_rows_ragged(
    phys: &[i32],
    accept_idx: &[i32],
    base_pos: &[i32],
    rows: &[usize],
) -> (Vec<i32>, Vec<i32>) {
    let n: usize = rows.iter().take(phys.len()).sum();
    let (mut slots, mut pos) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (i, &ph) in phys.iter().enumerate() {
        let acc = accept_idx.get(i).copied().unwrap_or(0);
        for j in 0..rows.get(i).copied().unwrap_or(0) as i32 {
            slots.push(if ph >= 0 && j <= acc { ph } else { -1 });
            pos.push(base_pos.get(i).copied().unwrap_or(0) + j);
        }
    }
    (slots, pos)
}

/// Verify rows per chat of the last graph round of 2+ chats that did not verify K + 1 rows each (taken by its sync).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CutRows {
    /// Every chat `w + 1` rows (common-width cut, spec_multi.rs).
    Stride(usize),
    /// Chat `i` `rows[i]` rows (per-chat widths).
    PerChat(Vec<usize>),
}

/// Sets a sync's ctx-commit layout from its round's cut (none: `k1` rows per chat). CP-89 P-1: a per-chat layout
/// of another round size, or one with a chat of 0 or more than `k1` rows, stops the sync (it would commit rows of
/// the wrong chat to the drafter context); every rank sees the same round and sync, so every rank stops.
pub fn apply_cut(commit: &mut SpecCommit, cut: Option<CutRows>) -> Result<()> {
    commit.row_stride = commit.k1;
    commit.chat_rows.clear();
    match cut {
        Some(CutRows::Stride(w1)) => {
            ensure!(
                (1..=commit.k1).contains(&w1),
                "spec sync: row stride {w1} of a cut round with K + 1 = {}",
                commit.k1
            );
            commit.row_stride = w1;
        }
        Some(CutRows::PerChat(rows)) => {
            ensure!(
                rows.len() == commit.phys.len() && rows.iter().all(|r| (1..=commit.k1).contains(r)),
                "spec sync: per-chat rows {rows:?} of another round ({} chats, K + 1 = {})",
                commit.phys.len(),
                commit.k1
            );
            commit.chat_rows = rows;
        }
        None => {}
    }
    Ok(())
}

/// Width encoding of a ragged verify capture in `ModelRunner::set_mtp_capture_width`: `RAGGED_CAPTURE_WIDTH_BASE +
/// rows` (no real width reaches it).
pub fn ragged_capture_rows(capture_k: usize) -> Option<usize> {
    capture_k
        .checked_sub(crate::RAGGED_CAPTURE_WIDTH_BASE)
        .filter(|&r| r > 0)
}

/// Ragged rounds of this load (rank 0 logs them with the graph summary).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct WidthStats {
    pub rounds: u64,
    /// `rows_hist[r]`: rounds of `r` verify rows.
    pub rows_hist: [u64; MULTI_MAX_ROWS + 1],
    /// `chat_hist[w]`: chats that verified `w` drafts.
    pub chat_hist: [u64; MAX_ROUND_K + 1],
    /// CP-89 P-1: greedy rounds of 2..=3 chats that left the per-chat path with the switch on (they verified
    /// K + 1 rows per chat on the full-K graph). 0 in a healthy load.
    pub fallback: u64,
}

impl WidthStats {
    pub fn note(&mut self, ws: &[usize], rows: usize) {
        self.rounds += 1;
        self.rows_hist[rows.min(MULTI_MAX_ROWS)] += 1;
        for &w in ws {
            self.chat_hist[w.min(MAX_ROUND_K)] += 1;
        }
    }

    pub fn summary(&self) -> String {
        if self.rounds == 0 && self.fallback == 0 {
            return String::new();
        }
        format!(
            " widths_rounds={} widths_rows={:?} widths_chat={:?} widths_fallback={}",
            self.rounds, self.rows_hist, self.chat_hist, self.fallback
        )
    }
}

impl DeepseekV41Rank {
    /// Dummy metadata of a ragged verify capture: `total` rows of `bucket` chats (2..=3), split as evenly as possible;
    /// the kernels size their row tiles for one chat holding `min(K + 1, total - (bucket - 1))` rows.
    pub(super) fn prepare_verify_capture_rows(
        &mut self,
        bucket: usize,
        total: usize,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let k1 = self.spec.as_ref().map_or(0, |s| s.cfg.k + 1);
        ensure!(
            (2..=MULTI_MAX_WRITERS).contains(&bucket)
                && (bucket + 1..=MULTI_MAX_ROWS.min(DSPARK_AUX_MAX_TOKS)).contains(&total)
                && k1 >= 2,
            "DSV41 ragged verify capture: {total} rows of {bucket} chats (K+1 = {k1})"
        );
        super::engram_dump::note_graph_capture();
        let max_q = k1.min(total - (bucket - 1));
        let dims = self.step_io.prepare_verify_graph_capture_rows(
            &balanced_rows(bucket, total),
            max_q,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            self.graph_max_kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                total * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.verify_save_c2 = true;
        if let Some(dspark) = &mut self.dspark {
            dspark.aux_capture_count = total as i32;
            dspark.aux_capture_direct = true;
        }
        Ok(dims)
    }

    /// `spec_verify_upload` of a ragged step (same order of work, both Engram modes).
    fn spec_verify_upload_rows(&mut self, step: &StepInput, stream: OnecatStream) -> Result<()> {
        let total = step.num_tokens.max(0) as usize;
        let late =
            self.spec.as_ref().is_some_and(|s| s.engram_prefetch) || self.engram_late.is_some();
        if late {
            self.engram_rows_start(step, total, stream)?;
        }
        self.vram_rt.before_step(step.num_tokens);
        self.step_image_runs.clear();
        self.reset_c2_slots(&step.reset_state_slots, stream)?;
        if !late {
            self.prepare_engram_rows(step, total, false, stream)?;
        }
        self.step_io
            .prepare_verify_step_replay_rows(step, self.dummy_state_slot, stream)?;
        if late {
            self.finish_engram_upload(stream)?;
        }
        Ok(())
    }

    /// `snapshot_verify_c2_by_slot` with chat `s`'s rows from `starts[s]` (equal widths: the same copies).
    fn snapshot_verify_c2_rows(
        &self,
        phys: &[i32],
        starts: &[i32],
        stream: OnecatStream,
    ) -> Result<()> {
        if self.c2_slot_hists.is_empty() || phys.is_empty() {
            return Ok(());
        }
        ensure!(
            starts.len() == phys.len() + 1,
            "c2 snapshot: {} starts for {} chats",
            starts.len(),
            phys.len()
        );
        let max_slot = self.dummy_state_slot as usize;
        let state_bytes = 2 * 512 * 4;
        let dst_stride_bytes = SPEC_HIST_ROWS * state_bytes;
        for c2_idx in 0..self.c2_slot_hists.len() {
            let src_buf = &self.c2_verify_hists[c2_idx];
            let dst_buf = &self.c2_slot_hists[c2_idx];
            for (s, &slot) in phys.iter().enumerate() {
                if slot < 0 || (slot as usize) > max_slot {
                    continue;
                }
                let (r0, r1) = (starts[s].max(0) as usize, starts[s + 1].max(0) as usize);
                let copy_bytes = r1.saturating_sub(r0).min(SPEC_HIST_ROWS) * state_bytes;
                let src_off = r0 * state_bytes;
                let dst_off = (slot as usize) * dst_stride_bytes;
                if copy_bytes > 0
                    && src_off + copy_bytes <= src_buf.len()
                    && dst_off + copy_bytes <= dst_buf.len()
                {
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf_offset(dst_buf, dst_off),
                        DevicePtr::from_buf_offset(src_buf, src_off),
                        copy_bytes,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The verify part of a shared graph round with per-chat widths, after the draft graph. `None` (nothing done) when
    /// the switch is off, the round is not a greedy round of 2..=3 chats at its exact bucket, or no ragged graph fits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn spec_widths_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        phys: &[i32],
        drafts: &[i32],
        conf: &[f32],
        bucket: usize,
        tier: Option<usize>,
        stream: OnecatStream,
    ) -> Result<Option<(Vec<i32>, Vec<i32>)>> {
        let b = round.num_seqs.max(0) as usize;
        let k = round.mtp_steps.max(0) as usize;
        let on = self.spec.as_ref().is_some_and(|s| s.multi.widths);
        if !on || !(2..=MULTI_MAX_WRITERS).contains(&b) || round.materialize_logits {
            return Ok(None);
        }
        let has = |rows| graph_cache.has(tier_key(tier, ragged_verify_graph_key(bucket, rows)));
        let ws = if bucket == b && conf.len() == b * k && drafts.len() == b * k {
            chat_widths(conf, b, k, has)
        } else {
            None
        };
        let Some(ws) = ws else {
            // CP-89 P-1: not silent. The round goes on to the common-width path, where no narrow graph of 2+ chats
            // exists with this switch: it verifies K + 1 rows per chat.
            let rank0 = self.rank == 0;
            let n = self.spec_mut()?.graphs.as_mut().map_or(0, |g| {
                g.widths.fallback += 1;
                g.widths.fallback
            });
            if rank0 && (n == 1 || n.is_multiple_of(256)) {
                warn!(
                    chats = b,
                    bucket,
                    k,
                    probabilities = conf.len(),
                    tier = ?tier,
                    count = n,
                    "DSV41 spec widths: round left the per-chat path (no per-chat verify graph fits); it verifies \
                     K + 1 rows per chat"
                );
            }
            return Ok(None);
        };
        let rows_per_chat: Vec<usize> = ws.iter().map(|w| w + 1).collect();
        {
            let s = self.spec_mut()?;
            let round_no = s.stats.rounds + 1;
            s.window.note_round(round_no, conf, ws[0], k);
            s.cut_w1 = Some(CutRows::PerChat(rows_per_chat));
        }
        let step = build_verify_step_ragged(round, drafts, phys, &ws)?;
        let total = step.num_tokens.max(0) as usize;
        self.spec_verify_upload_rows(&step, stream)?;
        self.spec_phase(Phase::HostMid, true);
        graph_cache.launch(
            tier_key(tier, ragged_verify_graph_key(bucket, total)),
            stream,
        )?;
        self.spec_phase_sync(stream)?;
        self.spec_phase(Phase::VerifyFwd, true);
        self.snapshot_verify_c2_rows(phys, &step.query_start_loc, stream)?;
        let verify = self.spec_finish_verify(sess, comm, round, total, stream)?;
        self.spec_phase(Phase::Finish, true);
        self.spec_phase_end(true);
        let out = widen_outputs_ragged(drafts, &verify, &ws, k)?;
        let rank0 = self.rank == 0;
        let spec = self.spec_mut()?;
        if let Some(g) = spec.graphs.as_mut() {
            g.widths.note(&ws, total);
        }
        if rank0 {
            info!(round = spec.stats.rounds + 1, widths = ?ws, rows = total, "DSV41 spec widths");
        }
        Ok(Some(out))
    }
}

#[cfg(test)]
#[path = "spec_widths_tests.rs"]
mod tests;
