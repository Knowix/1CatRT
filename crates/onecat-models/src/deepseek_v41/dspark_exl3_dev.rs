// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec + optb/w29 — every device allocation of the DSpark-5 drafter's EXL3 load, apart from the
// rank (`dspark_exl3.rs` checks the result against the target and assembles `DsparkWeights`).
//
// With the W29 drafter loan on, this runs under the loan's allocation redirect: every buffer that stays is
// carved from the drafter region (and copied to the host image at each take-back). Load temporaries — the
// dequant buffers, one FP16 copy per dense tensor, the FP8 prepack scratch — are taken outside the redirect
// (`onecat_ops::without_alloc_redirect`): freed during the load, in the region they left holes that the later
// expert parts could not use (L0 2026-12-22: 70.3 MiB of one expert part spilled to ordinary VRAM per rank).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_exl3::expert_pack::RankSlice;
use onecat_exl3::mtp::plan_mtp_rank;
use onecat_exl3::mtp::{MTP_EXPERTS, MTP_LAYERS, MainProjSplit, MtpRankPlan, collect_mtp_linears};
use onecat_exl3::mtp_raw::read_raw_job;
use onecat_exl3::plan::ExpertSplit;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, Session};

use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};
use super::dspark_exl3::dspark_expected_names;
use super::exl3_dense::for_each_exl3_dense_job_fp16;
use super::moe_exl3::{Exl3MoeExperts, load_exl3_experts_prefixed};
use super::vram_fit::{MARKOV_EMBED, MarkovHost};

/// The drafter's weights on one rank's device.
pub(super) struct DsparkExl3Device {
    pub plan: MtpRankPlan,
    pub split: MainProjSplit,
    pub dense: DenseStore,
    /// Raw tensors by canonical name (`MARKOV_EMBED` is null when it stays on the host).
    pub raw: BTreeMap<String, DevicePtr>,
    pub raw_bufs: Vec<DeviceBuffer>,
    pub markov_host: Option<MarkovHost>,
    /// Routed experts of each drafter layer.
    pub experts: Vec<Exl3MoeExperts>,
}

/// Loads the DSpark-5 drafter of the EXL3 checkpoint in `dir` for TP rank `rank` of `tp`: dense linears (in
/// `format`), raw tensors (the Markov table on the host with `markov_on_host`), then each layer's routed experts.
pub(super) fn dspark_exl3_device_load(
    sess: &Session,
    dir: &Path,
    (tp, rank): (usize, usize),
    format: Dsv41DenseFormat,
    markov_on_host: bool,
    stream: OnecatStream,
) -> Result<DsparkExl3Device> {
    let st = onecat_exl3::dsv41::open_dsv41_text(dir)?;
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
    let mut dense = DenseStore::new(format, DSV41_WO_A_GROUP_ROWS);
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

    // Raw: host conversion, one upload per tensor.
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

    let mut experts = Vec::with_capacity(MTP_LAYERS);
    for l in 0..MTP_LAYERS {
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
        experts.push(exl3);
    }
    Ok(DsparkExl3Device {
        plan,
        split,
        dense,
        raw,
        raw_bufs,
        markov_host,
        experts,
    })
}

#[cfg(test)]
#[path = "dspark_exl3_dev_tests.rs"]
mod tests;
