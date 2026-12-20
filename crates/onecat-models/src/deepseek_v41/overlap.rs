// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 prefill micro-batch driver (W13 OV-1b, `ONECAT_PREFILL_OVERLAP=serial`).
//
// An eligible prefill chunk (`overlap_plan::plan`: 420 or 512 rows, one sequence, even first position, local-KV
// attention planned for both halves) runs as two consecutive sub-steps: A = rows [0, s), then B = rows [s, n).
// Each sub-step is prepared by the normal per-step path, exactly as if the scheduler had sent two chunks, and runs
// the whole layer range; A runs without the LM head. Every row-count-dependent kernel choice of both sub-steps is
// made for the chunk: `ov.plan_rows` = n (GEMM `plan_m`, indexer layout) and `ov.row_offset` (attention pieces on
// the chunk's 240-row grid). Anything not eligible takes today's path untouched (the decision is made at prepare
// time from host data only, before any state changes). OV-2 (`=1`, collectives on the comm stream with the two
// sub-steps interleaved per layer) is not in this build and is refused at the first step.

use std::sync::OnceLock;

use anyhow::{Result, bail};
use onecat_ops::comm_list as ops_comm_list;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{Comm, OnecatGemmFp16Desc, OnecatStream, Session};
use tracing::{debug, info, warn};

use crate::{ForwardOutcome, GraphCaptureDims, StepCancelContext, StepInput};

use super::DeepseekV41Rank;
use super::localkv_plan::{Geometry, Plan, StepView, plan_step};
use super::overlap_plan::{OV_CHUNK_ROWS, OVERLAP_ENV, OvRefusal, OvStep, OverlapMode, plan};
use super::types::DSV41_IMAGE_TOKEN_ID;

/// Diagnostic, default off: rank 0 logs the collectives (op, dtype, calls / elements) of every 420 / 512-row
/// one-sequence prefill chunk, split or not (CHECKPOINT-17: "the collectives list logged" in OV-1b).
const LIST_ENV: &str = "ONECAT_PREFILL_OVERLAP_LIST";
static LIST: OnceLock<bool> = OnceLock::new();

fn list_on() -> bool {
    *LIST.get_or_init(|| std::env::var(LIST_ENV).is_ok_and(|v| v.trim() == "1"))
}

static MODE: OnceLock<std::result::Result<OverlapMode, String>> = OnceLock::new();

fn mode() -> Result<OverlapMode> {
    match MODE.get_or_init(|| {
        OverlapMode::parse(std::env::var(OVERLAP_ENV).ok().as_deref()).map_err(|e| e.to_string())
    }) {
        Ok(m) => Ok(*m),
        Err(e) => bail!("{e}"),
    }
}

/// A split chosen at prepare time: sub-step A is prepared, B is prepared after A's forward.
pub(super) struct OvPending {
    b: StepInput,
    a_dims: GraphCaptureDims,
    b_dims: GraphCaptureDims,
    split: usize,
    chunk: usize,
}

#[derive(Default)]
pub(super) struct OvState {
    /// Dispatch rows of the running sub-step (`0` = its own rows, today's default).
    pub plan_rows: i32,
    /// Chunk row of the running sub-step's first row (attention piece grid).
    pub row_offset: usize,
    pending: Option<OvPending>,
    announced: bool,
    split_steps: u64,
    b_localkv_misses: u64,
}

/// Rows `[r0, r1)` of a one-sequence prefill step as its own step (what the scheduler would send).
fn sub_input(input: &StepInput, r0: usize, r1: usize) -> StepInput {
    let rows = r1 - r0;
    let mut s = input.clone();
    s.token_ids = input.token_ids[r0..r1].to_vec();
    s.positions = input.positions[r0..r1].to_vec();
    s.slot_mapping = input.slot_mapping[r0..r1].to_vec();
    s.seq_lens = vec![input.positions[r1 - 1] + 1];
    s.query_start_loc = vec![0, rows as i32];
    s.num_tokens = rows as i32;
    s.max_q_len = rows as i32;
    s.max_kv_len = s.seq_lens[0];
    if r0 > 0 {
        // B: the state slots were reset by A; Engram 3-gram history = A's last three tokens.
        s.reset_state_slots.clear();
        s.engram_prefix_seeds = vec![[
            input.token_ids[r0 - 3],
            input.token_ids[r0 - 2],
            input.token_ids[r0 - 1],
        ]];
        s.logit_token_indices = input
            .logit_token_indices
            .iter()
            .map(|&i| i - r0 as i32)
            .collect();
    } else {
        s.logit_token_indices = vec![rows as i32 - 1];
        if !s.mtp_produces_output.is_empty() {
            s.mtp_produces_output = vec![false];
        }
    }
    s
}

fn step_view(s: &StepInput) -> StepView<'_> {
    StepView {
        num_seqs: s.num_seqs,
        num_tokens: s.num_tokens,
        max_q_len: s.max_q_len,
        is_pure_decode: s.is_pure_decode,
        positions: &s.positions,
        seq_lens: &s.seq_lens,
        state_slots: &s.state_slots,
        block_table: &s.block_table,
        max_blocks_per_seq: s.max_blocks_per_seq,
    }
}

/// Host-only checks that the step is a plain one-sequence prefill chunk the split can reproduce.
fn plain_prefill(input: &StepInput) -> std::result::Result<(), &'static str> {
    let n = input.num_tokens as usize;
    let contiguous = input.positions.windows(2).all(|w| w[1] == w[0] + 1);
    let checks = [
        (!input.is_pure_decode, "decode"),
        (input.num_seqs == 1, "num_seqs"),
        (
            input.token_ids.len() == n && input.positions.len() == n,
            "lengths",
        ),
        (input.slot_mapping.len() == n, "slot_mapping"),
        (contiguous, "positions"),
        (
            input.seq_lens.len() == 1 && input.seq_lens[0] == input.positions[n - 1] + 1,
            "seq_lens",
        ),
        (input.max_kv_len == input.seq_lens[0], "max_kv_len"),
        (input.query_start_loc == [0, n as i32], "query_start_loc"),
        (input.max_q_len == n as i32, "max_q_len"),
        (
            input.vision_inputs.is_empty() && !input.token_ids.contains(&DSV41_IMAGE_TOKEN_ID),
            "vision",
        ),
        (
            input.mrope_positions.is_none() && input.rope_pos_deltas.is_empty(),
            "mrope",
        ),
        (input.lora_adapter_ids.iter().all(|&a| a < 0), "lora"),
        (input.mtp_shifted_tokens.is_empty(), "mtp"),
    ];
    match checks.iter().find(|(ok, _)| !ok) {
        Some((_, why)) => Err(why),
        None => Ok(()),
    }
}

impl DeepseekV41Rank {
    /// CHECKPOINT-17 N6: the FP16 -> FP32 GEMMs whose kernel choice follows M (router gate, ratio-2 compressor
    /// `wkv` / `wgate`, indexer `weights_proj`: `cublasGemmEx`'s heuristic or the tiny-N split-K). Inside a split
    /// (`ov.plan_rows` > m) every choice is made for the chunk's rows; otherwise today's call.
    pub(super) fn gemm_n6(
        &self,
        sess: &Session,
        desc: &OnecatGemmFp16Desc,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.ov.plan_rows > desc.m {
            ops_linear::gemm_fp16_planned(sess, desc, self.ov.plan_rows, stream)
        } else {
            ops_linear::gemm_fp16(sess, desc, stream)
        }
    }

    /// `prepare_step` entry for physical steps: today's prepare, or sub-step A of an eligible split.
    pub(super) fn ov_prepare_step(
        &mut self,
        input: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        self.ov.pending = None;
        self.ov.plan_rows = 0;
        self.ov.row_offset = 0;
        let m = mode()?;
        if m == OverlapMode::Off {
            return self.prepare_step_phys(input, stream);
        }
        if m == OverlapMode::Overlap {
            bail!("{OVERLAP_ENV}=1 (OV-2, comm-stream overlap) is not in this build; use serial");
        }
        if !self.ov.announced {
            self.ov.announced = true;
            info!(
                rank = self.rank,
                sizes = ?OV_CHUNK_ROWS,
                localkv = self.localkv.on,
                "W13 prefill overlap: {OVERLAP_ENV}=serial (OV-1b, two sub-steps per eligible chunk, chunk plan rows)"
            );
        }
        match self.ov_choose(input) {
            Ok(p) => {
                let a = sub_input(input, 0, p.split);
                debug!(
                    rank = self.rank,
                    chunk = p.chunk,
                    split = p.split,
                    "prefill overlap split"
                );
                self.prepare_step_phys(&a, stream)?;
                self.ov.pending = Some(p);
                Ok(())
            }
            Err(why) => {
                if OV_CHUNK_ROWS.contains(&(input.num_tokens as usize)) && !input.is_pure_decode {
                    info!(
                        rank = self.rank,
                        num_tokens = input.num_tokens,
                        pos0 = input.positions.first().copied().unwrap_or(-1),
                        reason = why,
                        "prefill overlap refused"
                    );
                }
                self.prepare_step_phys(input, stream)
            }
        }
    }

    fn ov_choose(&self, input: &StepInput) -> std::result::Result<OvPending, &'static str> {
        if !OV_CHUNK_ROWS.contains(&(input.num_tokens as usize)) {
            return Err("chunk-size");
        }
        plain_prefill(input)?;
        if self.dspark.is_some() {
            return Err("spec");
        }
        if !(self.is_first_stage() && self.is_last_stage()) {
            return Err("pipeline");
        }
        let n = input.num_tokens as usize;
        let p = plan(&OvStep {
            chunk_rows: n,
            num_seqs: input.num_seqs as usize,
            first_pos: i64::from(input.positions[0]),
            localkv_attn: self.localkv.on,
            sizes: &OV_CHUNK_ROWS,
        })
        .map_err(|e| match e {
            OvRefusal::ChunkSize => "chunk-size",
            OvRefusal::MultiSeq => "num_seqs",
            OvRefusal::OddStart => "odd-start",
            OvRefusal::NoLocalKv => "no-localkv",
            OvRefusal::ShortMicroBatch => "short-mb",
            OvRefusal::ShortPiece => "short-piece",
        })?;
        let split = p.mbs[1].row_start;
        if input
            .logit_token_indices
            .iter()
            .any(|&i| (i as usize) < split || i as usize >= n)
        {
            return Err("logit-rows");
        }
        let (a, b) = (sub_input(input, 0, split), sub_input(input, split, n));
        // Both sub-steps must get local-KV attention (pure planner, today's track, A's next track for B).
        let g = Geometry {
            block_size: self.block_size,
            dcp_size: self.dcp_size as i32,
            dcp_rank: self.dcp_rank as i32,
            virtual_dummy_block: self.dummy_kv_block,
            cap_blocks: self.localkv.cap_blocks,
        };
        let Plan::Use { next, .. } = plan_step(&step_view(&a), &g, self.localkv.track.as_ref())
        else {
            return Err("localkv-a");
        };
        if !matches!(plan_step(&step_view(&b), &g, Some(&next)), Plan::Use { .. }) {
            return Err("localkv-b");
        }
        Ok(OvPending {
            a_dims: a.forward_dims(),
            b_dims: b.forward_dims(),
            b,
            split,
            chunk: n,
        })
    }

    /// `forward_prepared` body: today's full layer range, or A then B of a prepared split.
    pub(super) fn ov_forward(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        dims: GraphCaptureDims,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let n_layers = self.layers.len();
        let pending = self.ov.pending.take();
        let list = list_on()
            && self.rank == 0
            && dims.num_seqs == 1
            && dims.max_q_len == dims.num_tokens
            && OV_CHUNK_ROWS.contains(&(dims.num_tokens as usize));
        if list {
            ops_comm_list::arm();
        }
        let out = match &pending {
            None => self.forward_prepared_layer_range(
                sess,
                comm,
                dims,
                logit_token_indices,
                0,
                n_layers,
                true,
                true,
                cancel,
                stream,
            ),
            Some(p) => self.ov_run_split(sess, comm, p, logit_token_indices, cancel, stream),
        };
        self.ov.plan_rows = 0;
        self.ov.row_offset = 0;
        if list {
            let l = ops_comm_list::take();
            info!(
                rank = self.rank,
                chunk = dims.num_tokens,
                split = pending.as_ref().map_or(0, |p| p.split),
                calls = l.len(),
                "prefill overlap comm list: {}",
                ops_comm_list::summary_text(&l)
            );
        }
        out
    }

    fn ov_run_split(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        p: &OvPending,
        logit_token_indices: Option<&[i32]>,
        cancel: Option<StepCancelContext<'_>>,
        stream: OnecatStream,
    ) -> Result<ForwardOutcome> {
        let n_layers = self.layers.len();
        let shifted: Option<Vec<i32>> = match logit_token_indices {
            Some(l) => {
                if l.iter()
                    .any(|&i| (i as usize) < p.split || i as usize >= p.chunk)
                {
                    bail!(
                        "prefill overlap: logit rows {l:?} outside sub-step B [{}, {})",
                        p.split,
                        p.chunk
                    );
                }
                Some(l.iter().map(|&i| i - p.split as i32).collect())
            }
            None => None,
        };
        self.ov.plan_rows = p.chunk as i32;
        self.ov.row_offset = 0;
        let out_a = self.forward_prepared_layer_range(
            sess, comm, p.a_dims, None, 0, n_layers, true, false, cancel, stream,
        )?;
        if matches!(out_a, ForwardOutcome::Aborted) {
            return Ok(out_a);
        }
        // B's uploads reuse the pinned staging A's uploads came from: wait for A before the host rewrites it.
        ops_mem::stream_sync(stream)?;
        self.prepare_step_phys(&p.b, stream)?;
        if self.localkv.on && self.localkv.pending.is_none() {
            self.ov.b_localkv_misses += 1;
            warn!(
                rank = self.rank,
                misses = self.ov.b_localkv_misses,
                "prefill overlap: sub-step B did not plan local KV (fallback)"
            );
        }
        self.ov.row_offset = p.split;
        let out = self.forward_prepared_layer_range(
            sess,
            comm,
            p.b_dims,
            shifted.as_deref(),
            0,
            n_layers,
            true,
            true,
            cancel,
            stream,
        )?;
        self.ov.split_steps += 1;
        info!(
            rank = self.rank,
            chunk = p.chunk,
            a = p.split,
            b = p.chunk - p.split,
            splits = self.ov.split_steps,
            b_localkv_misses = self.ov.b_localkv_misses,
            "prefill overlap split step done (serial)"
        );
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunk `[pos0, pos0 + n)` of one sequence, as the scheduler sends it.
    fn chunk(pos0: i32, n: i32) -> StepInput {
        let rows: Vec<i32> = (0..n).collect();
        StepInput {
            token_ids: rows.iter().map(|r| 1000 + pos0 + r).collect(),
            positions: rows.iter().map(|r| pos0 + r).collect(),
            slot_mapping: rows.iter().map(|r| 64 * 7 + pos0 + r).collect(),
            block_table: (0..40).collect(),
            max_blocks_per_seq: 40,
            seq_lens: vec![pos0 + n],
            query_start_loc: vec![0, n],
            state_slots: vec![3],
            reset_state_slots: if pos0 == 0 { vec![3] } else { vec![] },
            logit_token_indices: vec![n - 1],
            num_seqs: 1,
            num_tokens: n,
            max_q_len: n,
            max_kv_len: pos0 + n,
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        }
    }

    #[test]
    fn sub_steps_are_the_chunks_the_scheduler_would_send() {
        for (pos0, n, s) in [(0, 512, 256), (1024, 512, 256), (7168, 420, 192)] {
            let full = chunk(pos0, n);
            assert_eq!(plain_prefill(&full), Ok(()));
            let (a, b) = (
                sub_input(&full, 0, s as usize),
                sub_input(&full, s as usize, n as usize),
            );
            let mut want_a = chunk(pos0, s);
            want_a.max_blocks_per_seq = 40;
            assert_eq!(format!("{a:?}"), format!("{want_a:?}"));
            let mut want_b = chunk(pos0 + s, n - s);
            want_b.token_ids = full.token_ids[s as usize..].to_vec();
            want_b.slot_mapping = full.slot_mapping[s as usize..].to_vec();
            want_b.reset_state_slots.clear();
            want_b.engram_prefix_seeds = vec![[
                1000 + pos0 + s - 3,
                1000 + pos0 + s - 2,
                1000 + pos0 + s - 1,
            ]];
            assert_eq!(format!("{b:?}"), format!("{want_b:?}"));
            assert_eq!(plain_prefill(&a), Ok(()));
            assert_eq!(plain_prefill(&b), Ok(()));
        }
    }

    #[test]
    fn non_plain_steps_are_refused() {
        let base = chunk(512, 512);
        type Edit = fn(&mut StepInput);
        let cases: [(&str, Edit); 6] = [
            ("decode", |s| s.is_pure_decode = true),
            ("positions", |s| s.positions[100] += 1),
            ("vision", |s| s.token_ids[7] = DSV41_IMAGE_TOKEN_ID),
            ("mrope", |s| s.rope_pos_deltas = vec![2]),
            ("lora", |s| s.lora_adapter_ids = vec![0]),
            ("mtp", |s| s.mtp_shifted_tokens = vec![1; 512]),
        ];
        for (why, f) in cases {
            let mut s = base.clone();
            f(&mut s);
            assert_eq!(plain_prefill(&s), Err(why));
        }
    }
}
