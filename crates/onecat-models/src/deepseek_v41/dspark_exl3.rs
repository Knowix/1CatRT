// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec — DSpark-5 drafter from the Mia EXL3 checkpoint (`mtp-*.safetensors`), single
// node (one PP stage, TP4 + EP4), and its hooks into `spec.rs` (`ONECAT_DSV41_SPEC=dspark`).
//
// Load (`load_dspark_exl3`, plan `onecat_exl3::mtp::plan_mtp_rank`, main_proj Col):
//   dense linears  EXL3 -> FP16 -> the target's dense format (own `DenseStore`; FP8_BLOCK32 default)
//   routed experts EXL3 trellis, whole experts per rank (EP, LPT), the M2 kernels via `MoeWeights.exl3`
//   raw tensors    `mtp-native` rows converted on the host (`onecat_exl3::mtp_raw`)
//   embedding      the target's table (full FP16, or the vocab-parallel one: `dspark.rs`)
//   head           the target's vocab-sharded lm_head; markov_head rows must be the same vocab shard
// The draft forward is `run_dspark_draft_forward_raw` (dspark.rs) unchanged except: main_proj Col
// (local rows, then one FP16 all_gather per row into `d_block_in`), and the Markov steps always use
// the per-step all_gather (no persistent P2P-LL kernel on PCIe).
//
// Spec hooks (all ranks, same inputs):
//   normal step   aux capture of the last <= 128 tokens per sequence before target layers 37-39,
//                 committed to the ctx ring right after the forward
//   round         draft K tokens from (last token, its position, physical slot); verify with direct
//                 aux capture of all B*(K+1) rows
//   sync          ctx commit of rows 0..=accepted per sequence; every other row gets slot -1 (skipped)
//                 so the ring never holds a rejected position.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, anyhow, ensure};
use onecat_exl3::expert_pack::RankSlice;
use onecat_exl3::mtp::{
    MTP_EXPERTS, MTP_LAYERS, MainProjSplit, collect_mtp_linears, plan_mtp_rank,
};
use onecat_exl3::mtp_raw::read_raw_job;
use onecat_exl3::plan::ExpertSplit;
use onecat_ops::comm as ops_comm;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatQuantLayout, OnecatStream,
    Session,
};
use tracing::info;

use crate::blocks::require_comm;
use crate::{ForwardOutcome, MtpRoundInput, StepInput};

use super::DeepseekV41Rank;
use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};
use super::dspark_load::DsparkWeights;
use super::exl3_dense::for_each_exl3_dense_job_fp16;
use super::moe_exl3::load_exl3_experts_prefixed;
use super::spec::{SpecCommit, SpecMode};
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_NUM_EXPERTS,
    DSPARK_NUM_LAYERS, DsparkLayer, MhcWeights, MoeWeights, linear_forward_fast,
};
use super::vram_fit::{MARKOV_EMBED, MarkovHost, markov_host_on};

/// Raw (converted) tensors of drafter layer `l`, canonical names.
pub(super) fn dspark_layer_raw_names(l: usize) -> Vec<String> {
    [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "attn.attn_sink",
        "hc_attn_fn.weight",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_fn.weight",
        "hc_ffn_base",
        "hc_ffn_scale",
        "ffn.gate.weight",
        "ffn.gate.bias",
    ]
    .iter()
    .map(|t| format!("layers.{l}.{t}"))
    .collect()
}

/// Raw tensors shared by the drafter layers.
pub(super) const DSPARK_SHARED_RAW: [&str; 4] = [
    "main_norm.weight",
    "norm.weight",
    "markov_embed.weight",
    "markov_head.weight",
];

/// Dense linears of drafter layer `l` (store prefixes).
pub(super) fn dspark_layer_dense_names(l: usize) -> Vec<String> {
    [
        "attn.wq_a",
        "attn.wq_b",
        "attn.wkv",
        "attn.wo_a",
        "attn.wo_b",
        "ffn.shared_experts.gate_up_proj",
        "ffn.shared_experts.down_proj",
    ]
    .iter()
    .map(|t| format!("layers.{l}.{t}"))
    .collect()
}

/// Every name the loader reads: `(raw, dense)`.
pub(super) fn dspark_expected_names() -> (BTreeSet<String>, BTreeSet<String>) {
    let mut raw: BTreeSet<String> = DSPARK_SHARED_RAW.iter().map(|s| s.to_string()).collect();
    let mut dense: BTreeSet<String> = BTreeSet::from(["main_proj".to_string()]);
    for l in 0..MTP_LAYERS {
        raw.extend(dspark_layer_raw_names(l));
        dense.extend(dspark_layer_dense_names(l));
    }
    (raw, dense)
}

/// Ctx-commit rows of a verify round: row `i * row_stride + j` keeps `phys[i]` when the sequence survives and
/// `j <= accept_idx[i]` (the anchor plus the accepted drafts), else -1; positions `base_pos[i] + j`. The stride is
/// `k1`, or the verify's `w + 1` after a cut round of 2+ chats (W30): the aux rows sit at the verify's rows.
pub(super) fn dspark_commit_rows(c: &SpecCommit) -> (Vec<i32>, Vec<i32>) {
    if c.chat_rows.is_empty() {
        super::spec_multi::commit_rows(&c.phys, &c.accept_idx, &c.base_pos, c.row_stride)
    } else {
        super::spec_widths::commit_rows_ragged(&c.phys, &c.accept_idx, &c.base_pos, &c.chat_rows)
    }
}

/// Byte offset in `d_block_in` of rank `r`'s `cols` outputs of row `row` after the per-row
/// all_gather of the Col main_proj (all_gather concatenates rank slices).
pub(super) fn col_gather_dst_offset(row: usize, r: usize, cols: usize, tp: usize) -> usize {
    (row * cols * tp + r * cols) * 2
}

/// Owner of the EXL3 drafter's device memory (experts live in `MoeWeights.exl3`).
pub(super) struct DsparkExl3Keep {
    _dense: DenseStore,
    _raw: Vec<DeviceBuffer>,
}

impl DeepseekV41Rank {
    /// Loads the DSpark-5 drafter of the EXL3 checkpoint in `ONECAT_EXL3_DIR` on this rank.
    pub(super) fn load_dspark_exl3(&mut self, sess: &Session) -> Result<()> {
        // W29 drafter loan: the weights (not the scratch `install_dspark` adds) go to the loan's region.
        let (w, planned_mib, split) = match self.lend.as_ref().map(|l| l.sub()) {
            None => self.dspark_exl3_weights(sess)?,
            Some(sub) => onecat_ops::with_alloc_redirect(&sub, || self.dspark_exl3_weights(sess))??,
        };
        self.install_dspark(sess, w)?;
        let tp = self.tp_size.max(1);
        info!(
            rank = self.rank % tp,
            tp,
            planned_mib,
            main_proj = ?split,
            "DSpark-5 drafter loaded from the EXL3 checkpoint (mtp-*)"
        );
        Ok(())
    }

    /// The drafter's weights from the EXL3 checkpoint, its planned MiB and the main_proj split.
    fn dspark_exl3_weights(
        &mut self,
        sess: &Session,
    ) -> Result<(DsparkWeights, f64, MainProjSplit)> {
        let dir = std::env::var_os("ONECAT_EXL3_DIR")
            .filter(|v| !v.is_empty())
            .ok_or_else(|| anyhow!("ONECAT_DSV41_SPEC=dspark needs ONECAT_EXL3_DIR (Mia EXL3)"))?;
        ensure!(
            self.pp_size <= 1,
            "DSpark EXL3 drafter: single stage only (pp_size {})",
            self.pp_size
        );
        ensure!(
            DSPARK_NUM_EXPERTS as usize == MTP_EXPERTS && DSPARK_NUM_LAYERS == MTP_LAYERS,
            "DSpark constants differ from the Mia drafter"
        );
        let stream = sess.compute_stream();
        let (tp, rank) = (self.tp_size.max(1), self.rank % self.tp_size.max(1));
        let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&dir))?;
        let split = if tp > 1 {
            MainProjSplit::Col
        } else {
            MainProjSplit::Replicated
        };
        let plan = plan_mtp_rank(&st, tp, rank, split).context("DSpark EXL3 load plan")?;
        let lins = collect_mtp_linears(&st)?;
        let (want_raw, want_dense) = dspark_expected_names();
        let got_raw: BTreeSet<String> = plan.raw_jobs.iter().map(|j| j.canonical.clone()).collect();
        let got_dense: BTreeSet<String> = plan
            .dense_jobs
            .iter()
            .map(|j| j.canonical.clone())
            .collect();
        ensure!(
            got_raw == want_raw && got_dense == want_dense,
            "DSpark EXL3: plan names differ from the loader's ({} raw / {} dense planned)",
            got_raw.len(),
            got_dense.len()
        );

        // Dense: one FP16 tensor at a time into the drafter's own store (target's format).
        let mut dense = DenseStore::new(Dsv41DenseFormat::from_env()?, DSV41_WO_A_GROUP_ROWS);
        for_each_exl3_dense_job_fp16(
            sess,
            &st,
            &lins,
            &plan.dense_jobs,
            rank,
            stream,
            |_| false,
            |prefix, rows, cols, buf| dense.insert_fp16(sess, prefix, rows, cols, buf, stream),
        )?;
        dense.finish(rank);
        let lin = |name: &str| {
            dense
                .get(name)
                .copied()
                .ok_or_else(|| anyhow!("DSpark EXL3: dense '{name}' not loaded"))
        };

        // Raw: host conversion, one upload per tensor.
        let markov_on_host = markov_host_on()?;
        let mut markov_host = None;
        let mut raw_bufs = Vec::with_capacity(plan.raw_jobs.len());
        let mut raw: BTreeMap<String, DevicePtr> = BTreeMap::new();
        for job in &plan.raw_jobs {
            let bytes = read_raw_job(&st, job)?;
            if markov_on_host && job.canonical == MARKOV_EMBED {
                markov_host = Some(MarkovHost::new(sess, &bytes, stream)?);
                raw.insert(job.canonical.clone(), DevicePtr::null());
                continue;
            }
            let buf = sess.alloc_buffer(bytes.len())?;
            buf.copy_from_host_slice(&bytes, stream)?;
            ops_mem::stream_sync(stream)?; // `bytes` is pageable
            raw.insert(job.canonical.clone(), DevicePtr::from_buf(&buf));
            raw_bufs.push(buf);
        }
        let get = |name: &str| {
            raw.get(name)
                .copied()
                .ok_or_else(|| anyhow!("DSpark EXL3: raw '{name}' not loaded"))
        };
        let head = plan
            .raw_jobs
            .iter()
            .find(|j| j.canonical == "markov_head.weight")
            .ok_or_else(|| anyhow!("DSpark EXL3: markov_head missing"))?;
        ensure!(
            head.rows.start as i32 == self.lm_head.vocab_offset
                && head.rows.len() as i32 == self.lm_head.vocab_local,
            "DSpark EXL3: markov_head rows {:?} != lm_head shard {}+{}",
            head.rows,
            self.lm_head.vocab_offset,
            self.lm_head.vocab_local
        );
        let main_proj = lin("main_proj")?;
        let hidden = self.hidden_size as usize;
        ensure!(
            main_proj.in_features() as usize == 3 * hidden
                && main_proj.out_features() as usize * tp == hidden,
            "DSpark EXL3: main_proj [{} -> {}] at tp {tp}, hidden {hidden}",
            main_proj.in_features(),
            main_proj.out_features()
        );
        ensure!(
            self.embed_vp.is_some() || !self.embed_tokens.is_null(),
            "DSpark EXL3: no token embedding on this rank"
        );

        let mut layers = Vec::with_capacity(MTP_LAYERS);
        for l in 0..MTP_LAYERS {
            let lp = format!("layers.{l}");
            let exl3 = load_exl3_experts_prefixed(
                sess,
                &st,
                &lins,
                &format!("mtp.{l}"),
                l,
                MTP_EXPERTS,
                RankSlice {
                    tp,
                    rank,
                    split: ExpertSplit::ExpertParallel,
                },
                stream,
            )?;
            ensure!(
                exl3.tables.local_experts == plan.local_experts[l],
                "DSpark EXL3 layer {l}: expert placement differs from the plan"
            );
            layers.push(DsparkLayer {
                attn_norm: get(&format!("{lp}.attn_norm.weight"))?,
                ffn_norm: get(&format!("{lp}.ffn_norm.weight"))?,
                hc_attn: MhcWeights {
                    fn_weight: get(&format!("{lp}.hc_attn_fn.weight"))?,
                    base: get(&format!("{lp}.hc_attn_base"))?,
                    scale: get(&format!("{lp}.hc_attn_scale"))?,
                },
                hc_ffn: MhcWeights {
                    fn_weight: get(&format!("{lp}.hc_ffn_fn.weight"))?,
                    base: get(&format!("{lp}.hc_ffn_base"))?,
                    scale: get(&format!("{lp}.hc_ffn_scale"))?,
                },
                wq_a: lin(&format!("{lp}.attn.wq_a"))?,
                q_norm: get(&format!("{lp}.attn.q_norm.weight"))?,
                wq_b: lin(&format!("{lp}.attn.wq_b"))?,
                wkv: lin(&format!("{lp}.attn.wkv"))?,
                kv_norm: get(&format!("{lp}.attn.kv_norm.weight"))?,
                wo_a: lin(&format!("{lp}.attn.wo_a"))?,
                wo_b: lin(&format!("{lp}.attn.wo_b"))?,
                attn_sink: get(&format!("{lp}.attn.attn_sink"))?,
                moe: MoeWeights {
                    gate_weight: get(&format!("{lp}.ffn.gate.weight"))?,
                    gate_bias: get(&format!("{lp}.ffn.gate.bias"))?,
                    gate_bias_vl: None,
                    w13_codes: DevicePtr::null(),
                    w13_scales: DevicePtr::null(),
                    w13_gscales: sess.alloc_buffer(0)?,
                    w2_codes: DevicePtr::null(),
                    w2_scales: DevicePtr::null(),
                    w2_gscales: sess.alloc_buffer(0)?,
                    qpn_prepacked: false,
                    moe_layout: OnecatQuantLayout::ONECAT_LAYOUT_MXFP4_V41,
                    shared_gate_up: lin(&format!("{lp}.ffn.shared_experts.gate_up_proj"))?,
                    shared_down: lin(&format!("{lp}.ffn.shared_experts.down_proj"))?,
                    exl3: Some(exl3),
                },
            });
        }
        let w = DsparkWeights {
            arena: None,
            exl3_keep: None, // set below, once the closures borrowing `dense` are done
            embed_tokens: self.embed_tokens,
            main_proj,
            main_proj_col: split == MainProjSplit::Col,
            main_norm: get("main_norm.weight")?,
            final_norm: get("norm.weight")?,
            markov_embed: get(MARKOV_EMBED)?,
            markov_host,
            markov_head_bf16: get("markov_head.weight")?,
            layers,
            markov_force_gather: true,
        };
        let keep = DsparkExl3Keep {
            _dense: dense,
            _raw: raw_bufs,
        };
        Ok((
            DsparkWeights {
                exl3_keep: Some(keep),
                ..w
            },
            plan.bytes.total() as f64 / (1024.0 * 1024.0),
            split,
        ))
    }

    /// Col main_proj: local `[count, hidden/tp]` rows, then one FP16 all_gather per row into
    /// `d_block_in` (`[count, hidden]`, rank slices in order).
    pub(super) fn dspark_main_proj_col(
        &self,
        sess: &Session,
        comm: Option<&Comm>,
        local: &DeviceBuffer,
        count: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let dspark = self.dspark_ref()?;
        let tp = self.tp_size.max(1);
        let hidden = self.hidden_size as usize;
        let cols = hidden / tp;
        let rows = count.max(0) as usize;
        ensure!(
            rows * cols * 2 <= local.len() && rows * hidden * 2 <= self.d_block_in.len(),
            "DSpark main_proj (Col): {rows} rows exceed the scratch"
        );
        linear_forward_fast(
            &dspark.main_proj,
            sess,
            DevicePtr::from_buf(&dspark.d_aux_cat),
            DeviceMutPtr::from_buf(local),
            count,
            DeviceMutPtr::from_buf(&self.d_workspace),
            self.d_workspace.len(),
            stream,
        )?;
        if tp == 1 {
            return ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&self.d_block_in),
                DevicePtr::from_buf(local),
                rows * cols * 2,
                stream,
            );
        }
        let comm = require_comm(comm, "DSpark5 main_proj (Col) all_gather")?;
        for row in 0..rows {
            ops_comm::all_gather(
                comm,
                DevicePtr::from_buf_offset(local, row * cols * 2),
                DeviceMutPtr::from_buf_offset(
                    &self.d_block_in,
                    col_gather_dst_offset(row, 0, cols, tp),
                ),
                cols,
                OnecatDtype::ONECAT_DTYPE_FP16,
                stream,
            )?;
        }
        Ok(())
    }

    /// Loads the drafter when spec mode is `dspark` (end of init, after the target).
    pub(super) fn spec_load_drafter(&mut self, sess: &Session) -> Result<()> {
        if self
            .spec
            .as_ref()
            .is_some_and(|s| s.cfg.mode == SpecMode::Dspark)
        {
            self.load_dspark_exl3(sess)?;
            if self.spec.as_ref().is_some_and(|s| s.window.cfg.conf) {
                self.dspark_enable_conf(sess)?;
            }
        }
        Ok(())
    }

    /// Normal (non-round) step in dspark mode: capture the last tokens of each sequence.
    pub(super) fn spec_dspark_prepare_aux(
        &mut self,
        mapped: &StepInput,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_none() || self.spec.is_none() {
            return Ok(());
        }
        // W29: while the KV pool holds the drafter's memory, no drafter kernel runs.
        if self.lend.as_ref().is_some_and(|l| !l.drafter_mapped()) {
            self.spec_drop_prefill_capture();
            return Ok(());
        }
        // W16 skip step: Layers 37..39 do not run, so capture and commit nothing (stale rows otherwise).
        if self.prompt_skip_active(&mapped.forward_dims()) {
            self.spec_drop_prefill_capture();
            return Ok(());
        }
        // W27 `SPEC_SOLO=lean`: a plain step of 2+ rows writes no drafter context (spec_solo.rs).
        let (solo, multi) = self
            .spec
            .as_ref()
            .map_or((None, 1), |s| (s.solo, s.multi.writers));
        let rows = mapped.num_seqs.max(0) as usize;
        if !super::spec_solo::step_commits_ctx_multi(solo, mapped.is_pure_decode, rows, multi) {
            self.spec_drop_prefill_capture();
            return Ok(());
        }
        let ctx = self.dspark_prepare_prefill_aux(mapped, stream)?;
        if let Some(s) = self.spec.as_mut() {
            s.pending_prefill_ctx = (!ctx.0.is_empty()).then_some(ctx);
        }
        Ok(())
    }

    /// Neither captures nor commits the rows of the prepared step.
    pub(super) fn spec_drop_prefill_capture(&mut self) {
        self.dspark_clear_aux_capture();
        if let Some(s) = self.spec.as_mut() {
            s.pending_prefill_ctx = None;
        }
    }

    /// After every forward: commit a normal step's captured rows to the ctx ring (dspark mode).
    pub(super) fn spec_after_forward(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        outcome: &ForwardOutcome,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.spec_graph_after_forward(sess, comm, stream)? {
            return Ok(());
        }
        let Some(ctx) = self
            .spec
            .as_mut()
            .and_then(|s| s.pending_prefill_ctx.take())
        else {
            return Ok(());
        };
        self.dspark_clear_aux_capture();
        if matches!(outcome, ForwardOutcome::Completed(_)) {
            self.dspark_commit_context_kv_tp(sess, comm, &ctx.0, &ctx.1, stream)?;
        }
        Ok(())
    }

    /// Drafts `K` tokens per sequence on every rank (eager; identical on all ranks).
    pub(super) fn spec_dspark_draft(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        round: &MtpRoundInput,
        phys: &[i32],
        stream: OnecatStream,
    ) -> Result<Vec<i32>> {
        let b = phys.len();
        let k = self
            .spec
            .as_ref()
            .map_or(round.mtp_steps.max(0) as usize, |s| {
                s.cfg.draft_k().min(round.mtp_steps.max(0) as usize)
            });
        ensure!(
            (1..=DSPARK_MAX_DRAFT_BATCH).contains(&b) && (1..=DSPARK_BLOCK_SIZE).contains(&k),
            "DSpark draft: {b} seqs x K={k}"
        );
        self.dspark_stage_draft_meta(
            &round.last_accepted_tokens,
            &round.base_kv_lens,
            phys,
            b,
            stream,
            None,
        )?;
        self.run_dspark_draft_forward_raw(sess, comm, b, k, stream)?;
        let mut drafts = vec![0i32; b * k];
        self.dspark_ref()?
            .d_draft_out
            .copy_to_host_slice(&mut drafts, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(drafts)
    }

    /// Verify forward of a round: direct aux capture of all `rows` on / off.
    pub(super) fn spec_dspark_verify_capture(&mut self, rows: i32) {
        if rows > 0 && (rows as usize) <= DSPARK_AUX_MAX_TOKS {
            self.dspark_set_direct_aux_capture(rows);
        } else {
            self.dspark_clear_aux_capture();
        }
    }

    /// Sync: ctx commit of the anchor and accepted drafts of each surviving sequence.
    pub(super) fn spec_dspark_commit(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        commit: &SpecCommit,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dspark.is_none() {
            return Ok(());
        }
        let (slots, pos) = dspark_commit_rows(commit);
        self.dspark_commit_context_kv_tp(sess, comm, &slots, &pos, stream)
    }
}

#[cfg(test)]
#[path = "dspark_exl3_tests.rs"]
mod tests;
