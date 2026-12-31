// SPDX-License-Identifier: Apache-2.0
// 1CatRT — PP x TP topology for the EXL3 DeepSeek-V4.1 checkpoint and exact per-GPU weight byte
// accounting computed from the safetensors headers (no data read).

use std::collections::BTreeMap;
use std::ops::Range;

use anyhow::{Result, bail, ensure};

use crate::dsv41::{ExpertProj, Role, TpRule, map_linear, map_raw};
use crate::exl3::{Exl3Linear, HAD_BLOCK, collect_linears};
use crate::st::ShardedSafetensors;

/// How a stage's TP ranks share the routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertSplit {
    /// Every rank holds every expert; w1/w3 split along the intermediate (n) and w2 along its
    /// input (k). Balanced work per token. Needs `inter / tp` to be a multiple of had128 (TP2 ok:
    /// 1152 = 9 x 128; TP4 not: 576).
    Inter,
    /// Whole experts are assigned to ranks (byte-balanced LPT placement).
    ExpertParallel,
}

/// What the dense (non-expert) EXL3 linears become on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DenseMode {
    /// Dequantised to FP16 at load (1CatRT `LinearWeight::Fp16`).
    Fp16,
    /// Dequantised, then re-quantised to 1CatRT FP8_BLOCK32 (E4M3 + fp32 [n/32, k/32] scales),
    /// i.e. the layout of the original DeepSeek checkpoint's dense weights (QPN8 fast path).
    Fp8Block32,
    /// Kept as EXL3 trellis (needs a dense EXL3 GEMV/GEMM kernel).
    Exl3,
    /// What optb/integ runs (`ONECAT_DSV41_DENSE_FORMAT=int8`, optb/dense `DenseStore`):
    /// INT8-QPN8 codes [n, k] + FP16 scales [k/128, n]; the tensors of [`keeps_fp16`] stay FP16;
    /// `engram.wkv` is not taken from the EXL3 checkpoint but loaded as FP8 [n/tp, k] + f32
    /// scales [n/32, k/32] from the Engram sidecar (optb/engram); the FP16 lm_head gets
    /// `UnifiedLmHead`'s INT8-QPN8 + INT4-QPN4 copies (`RankBytes::head_copies`).
    Int8Qpn8,
}

/// Mirror of optb/dense `dense_fmt::keeps_fp16`: tensors that stay FP16 whatever the format.
pub fn keeps_fp16(canonical: &str) -> bool {
    // optb/dense b8088e878: indexer.wq_b also stays FP16 by default (auditor C.4).
    canonical.ends_with(".attn.indexer.wq_b")
        || canonical.ends_with(".attn.compressor.wkv")
        || canonical.ends_with(".attn.compressor.wgate")
        || canonical.ends_with(".attn.indexer.wk")
        || canonical == "lm_head"
}

/// Bytes of `UnifiedLmHead::init_qpn8_qpn4_heads` for a `[vocab_local, hidden]` head
/// (blocks/lm_head_quant.rs: INT8 codes + FP16 g128 scales, INT4 codes + FP16 g64 scales).
pub fn lm_head_copy_bytes(vocab_local: u64, hidden: u64) -> u64 {
    vocab_local * hidden
        + (hidden / 128) * vocab_local * 2
        + vocab_local * hidden / 2
        + (hidden / 64) * vocab_local * 2
}

#[derive(Debug, Clone)]
pub struct StagePlan {
    pub stage: usize,
    pub layers: Range<usize>,
    /// CUDA device ordinals (PCI bus order) of the stage's TP ranks.
    pub gpus: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Topology {
    pub tp: usize,
    pub stages: Vec<StagePlan>,
    pub expert_split: ExpertSplit,
    pub num_layers: usize,
}

impl Topology {
    /// `layer_counts` per stage (sums to `num_layers`); GPUs assigned in order, `tp` per stage.
    pub fn new(layer_counts: &[usize], tp: usize, expert_split: ExpertSplit) -> Result<Self> {
        ensure!(tp >= 1 && !layer_counts.is_empty(), "empty topology");
        let mut stages = Vec::new();
        let mut l0 = 0;
        for (s, &c) in layer_counts.iter().enumerate() {
            ensure!(c > 0, "stage {s} has no layers");
            stages.push(StagePlan {
                stage: s,
                layers: l0..l0 + c,
                gpus: (s * tp..(s + 1) * tp).collect(),
            });
            l0 += c;
        }
        Ok(Self {
            tp,
            stages,
            expert_split,
            num_layers: l0,
        })
    }

    /// Stage 0 = GPU0+1 (switch A), stage 1 = GPU2+3 (switch B), 20/20 layers.
    pub fn pp2_tp2() -> Self {
        Self::new(&[20, 20], 2, ExpertSplit::Inter).expect("static topology")
    }

    /// One stage over all four GPUs; experts must be expert-parallel (see [`ExpertSplit::Inter`]).
    pub fn tp4() -> Self {
        Self::new(&[40], 4, ExpertSplit::ExpertParallel).expect("static topology")
    }

    pub fn stage_of_layer(&self, l: usize) -> Option<usize> {
        self.stages.iter().position(|s| s.layers.contains(&l))
    }
}

/// Bytes resident on one GPU, by category (weights only; all exact from headers).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RankBytes {
    pub routed: u64,
    pub routed_tables: u64,
    pub dense: u64,
    /// Engram `wkv` projections (dense format; the engine takes them from the sidecar, not the
    /// dense store). Separate from `dense` so `dense` compares with the dense store's `kept_mib`.
    pub engram: u64,
    pub raw: u64,
    pub embed: u64,
    pub head: u64,
    /// INT8 / INT4 copies of the lm_head (`DenseMode::Int8Qpn8` only).
    pub head_copies: u64,
    pub final_norm: u64,
}

impl RankBytes {
    pub fn total(&self) -> u64 {
        self.routed
            + self.routed_tables
            + self.dense
            + self.engram
            + self.raw
            + self.embed
            + self.head
            + self.head_copies
            + self.final_norm
    }
}

/// Bytes of the rank-local slice of one routed expert linear under [`ExpertSplit::Inter`].
/// w1/w3 (Col): trellis/tp + full suh + svh/tp. w2 (Row): trellis/tp + suh/tp + full svh.
/// `mul1` is a kernel constant and not uploaded.
pub fn inter_slice_bytes(lin: &Exl3Linear, proj: ExpertProj, tp: u64) -> u64 {
    let t = lin.trellis.nbytes / tp;
    match proj {
        ExpertProj::W1 | ExpertProj::W3 => t + lin.suh.nbytes + lin.svh.nbytes / tp,
        ExpertProj::W2 => t + lin.suh.nbytes / tp + lin.svh.nbytes,
    }
}

/// Device bytes of a whole expert linear (EP): trellis + suh + svh.
pub fn whole_bytes(lin: &Exl3Linear) -> u64 {
    lin.trellis.nbytes + lin.suh.nbytes + lin.svh.nbytes
}

/// Kernel tables per local expert: w13 offset (i64) + k_x2 (i32), w2 offset + k_x2,
/// plus one i32 of the global->local map per global expert (counted by the caller).
pub const TABLE_BYTES_PER_LOCAL_EXPERT: u64 = 2 * (8 + 4);

/// Deterministic longest-processing-time placement: expert -> rank, balancing bytes.
pub fn place_experts_lpt(bytes: &[u64], ranks: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..bytes.len()).collect();
    idx.sort_by(|&a, &b| bytes[b].cmp(&bytes[a]).then(a.cmp(&b)));
    let mut load = vec![0u64; ranks];
    let mut out = vec![0usize; bytes.len()];
    for e in idx {
        let r = (0..ranks)
            .min_by(|&x, &y| load[x].cmp(&load[y]).then(x.cmp(&y)))
            .unwrap_or(0);
        load[r] += bytes[e];
        out[e] = r;
    }
    out
}

/// The routed expert linears of one layer: `experts[e] = (w1, w2, w3)`.
pub fn layer_experts(
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
) -> Result<Vec<[Exl3Linear; 3]>> {
    layer_experts_prefixed(lins, &format!("layers.{layer}"), num_experts)
}

/// The routed expert linears under `{prefix}.ffn.experts.{e}.{w1,w2,w3}` (`prefix` = `layers.12`
/// for a decoder layer, `mtp.0` for a DSpark drafter layer).
pub fn layer_experts_prefixed(
    lins: &BTreeMap<String, Exl3Linear>,
    prefix: &str,
    num_experts: usize,
) -> Result<Vec<[Exl3Linear; 3]>> {
    (0..num_experts)
        .map(|e| expert_linears_prefixed(lins, prefix, e))
        .collect()
}

/// One routed expert's `(w1, w2, w3)`, checked: w1/w3 share K and shape, w2 is [inter -> hidden].
pub fn expert_linears(
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    e: usize,
) -> Result<[Exl3Linear; 3]> {
    expert_linears_prefixed(lins, &format!("layers.{layer}"), e)
}

/// [`expert_linears`] for an expert named `{prefix}.ffn.experts.{e}.*`.
pub fn expert_linears_prefixed(
    lins: &BTreeMap<String, Exl3Linear>,
    prefix: &str,
    e: usize,
) -> Result<[Exl3Linear; 3]> {
    let g = |p: &str| -> Result<Exl3Linear> {
        lins.get(&format!("{prefix}.ffn.experts.{e}.{p}"))
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("{prefix} expert {e} {p} missing"))
    };
    let (w1, w2, w3) = (g("w1")?, g("w2")?, g("w3")?);
    ensure!(
        w1.k_x2 == w3.k_x2 && w1.k == w3.k && w1.n == w3.n,
        "{prefix} expert {e}: w1/w3 differ in K or shape (gate/up share offsets)"
    );
    ensure!(
        w2.k == w1.n && w2.n == w1.k,
        "{prefix} expert {e}: w2 is not [inter -> hidden]"
    );
    Ok([w1, w2, w3])
}

/// Checks that an Inter split keeps strips (32) and had128 blocks whole on every rank.
pub fn check_inter_split(inter: usize, tp: usize) -> Result<()> {
    if !inter.is_multiple_of(tp) || !(inter / tp).is_multiple_of(HAD_BLOCK) {
        bail!(
            "intermediate {inter} / tp {tp} = {} is not a multiple of the had128 block; \
             use ExpertSplit::ExpertParallel",
            inter as f64 / tp as f64
        );
    }
    Ok(())
}

/// Per-stage, per-rank resident weight bytes. MTP/vision tensors are excluded (reported apart).
pub fn rank_weight_bytes(
    st: &ShardedSafetensors,
    topo: &Topology,
    dense: DenseMode,
    num_experts: usize,
) -> Result<Vec<Vec<RankBytes>>> {
    let lins = collect_linears(st)?;
    let tp = topo.tp;
    let tpu = tp as u64;
    let mut out: Vec<Vec<RankBytes>> = topo
        .stages
        .iter()
        .map(|_| vec![RankBytes::default(); tp])
        .collect();
    let last = topo.stages.len() - 1;
    // Routed experts.
    for (si, stg) in topo.stages.iter().enumerate() {
        for l in stg.layers.clone() {
            let ex = layer_experts(&lins, l, num_experts)?;
            match topo.expert_split {
                ExpertSplit::Inter => {
                    check_inter_split(ex[0][0].n, tp)?;
                    for [w1, w2, w3] in &ex {
                        let b = inter_slice_bytes(w1, ExpertProj::W1, tpu)
                            + inter_slice_bytes(w2, ExpertProj::W2, tpu)
                            + inter_slice_bytes(w3, ExpertProj::W3, tpu);
                        for r in &mut out[si] {
                            r.routed += b;
                            r.routed_tables += TABLE_BYTES_PER_LOCAL_EXPERT;
                        }
                    }
                }
                ExpertSplit::ExpertParallel => {
                    let bytes: Vec<u64> =
                        ex.iter().map(|t| t.iter().map(whole_bytes).sum()).collect();
                    let owner = place_experts_lpt(&bytes, tp);
                    for (e, &r) in owner.iter().enumerate() {
                        out[si][r].routed += bytes[e];
                        out[si][r].routed_tables += TABLE_BYTES_PER_LOCAL_EXPERT;
                    }
                }
            }
            for r in &mut out[si] {
                r.routed_tables += 4 * num_experts as u64; // global -> local map
            }
        }
    }
    // Dense linears.
    for (base, lin) in &lins {
        let m = map_linear(base)?;
        let (stage, rule) = match m.role {
            Role::Routed { .. } | Role::Mtp | Role::Vision => continue,
            Role::Head => (last, TpRule::Col),
            Role::LayerDense { layer, rule, .. } => match topo.stage_of_layer(layer) {
                Some(s) => (s, rule),
                None => continue,
            },
            _ => bail!("unexpected linear role for {base}"),
        };
        // 1CatRT keeps the lm_head in FP16 (`LmHeadWeight::RawFp16`) unless it stays EXL3.
        let dense = if m.role == Role::Head && dense == DenseMode::Fp8Block32 {
            DenseMode::Fp16
        } else {
            dense
        };
        let (k, n) = (lin.k as u64, lin.n as u64);
        let full = match dense {
            DenseMode::Fp16 => lin.fp16_bytes(),
            // optb/dense keeps these FP16 under every re-quantised format (`effective_format`).
            DenseMode::Fp8Block32 if keeps_fp16(&m.canonical) => lin.fp16_bytes(),
            DenseMode::Fp8Block32 => k * n + (k / 32) * (n / 32) * 4,
            DenseMode::Exl3 => whole_bytes(lin),
            DenseMode::Int8Qpn8 if m.canonical.contains(".engram.") => {
                k * n + (k / 32) * (n / 32) * 4
            }
            DenseMode::Int8Qpn8 if keeps_fp16(&m.canonical) => lin.fp16_bytes(),
            // TP4 shared down_proj (k = 2304 / 4 = 576) is not whole INT8 128-groups: optb/dense
            // refuses INT8 there, so INT8 runs need it in FP8_BLOCK32; counted as FP8 here.
            DenseMode::Int8Qpn8 if rule == TpRule::Row && !(k / tpu).is_multiple_of(128) => {
                k * n + (k / 32) * (n / 32) * 4
            }
            DenseMode::Int8Qpn8 => k * n + (k / 128) * n * 2,
        };
        let per_rank = match rule {
            TpRule::Replicated => full,
            TpRule::Col | TpRule::Row => full / tpu,
        };
        for r in &mut out[stage] {
            if m.role == Role::Head {
                r.head += per_rank;
                // init.rs builds the copies from every FP16-resident head, whatever the format.
                if dense != DenseMode::Exl3 {
                    r.head_copies += lm_head_copy_bytes(n / tpu, k);
                }
            } else if m.canonical.contains(".engram.") {
                r.engram += per_rank;
            } else {
                r.dense += per_rank;
            }
        }
    }
    // Raw tensors.
    for name in &st.order {
        if [".trellis", ".suh", ".svh", ".mul1"]
            .iter()
            .any(|s| name.ends_with(s))
        {
            continue;
        }
        let t = &st.tensors[name];
        let m = map_raw(name)?;
        match m.role {
            Role::Embed => {
                for r in &mut out[0] {
                    r.embed += t.nbytes; // bf16 -> fp16: same size
                }
            }
            Role::FinalNorm => {
                for r in &mut out[last] {
                    r.final_norm += t.nbytes;
                }
            }
            Role::LayerRaw { layer, rule } => {
                if let Some(s) = topo.stage_of_layer(layer) {
                    // The aux pack stores `hc_*_fn` (F32 in Mia) as FP16.
                    let nb = if name.ends_with("_fn") && t.dtype == crate::st::StDtype::F32 {
                        t.nbytes / 2
                    } else {
                        t.nbytes
                    };
                    let b = match rule {
                        TpRule::Replicated => nb,
                        _ => nb / tpu,
                    };
                    for r in &mut out[s] {
                        r.raw += b;
                    }
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

/// One dense EXL3 linear a rank must materialise: the `[k_range, n_range]` slice (whole had128
/// blocks, see `dense::dense_chunks`) dequantised to FP16 in 1CatRT's `[n, k]` orientation and
/// written at row `dst_row0` of the canonical tensor (`gate_up_proj` = [w1 slice; w3 slice],
/// `wo_a` = local groups stacked).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DenseJob {
    pub base: String,
    pub canonical: String,
    pub rule: TpRule,
    pub k: usize,
    pub n: usize,
    pub k_range: Range<usize>,
    pub n_range: Range<usize>,
    pub dst_row0: usize,
    /// Rows of the canonical per-rank tensor.
    pub dst_rows: usize,
}

/// Dense jobs of `(stage, rank)`, in a deterministic order.
pub fn dense_jobs(
    st: &ShardedSafetensors,
    topo: &Topology,
    stage: usize,
    rank: usize,
) -> Result<Vec<DenseJob>> {
    let lins = collect_linears(st)?;
    let last = topo.stages.len() - 1;
    dense_jobs_for_layers(
        &lins,
        topo.stages[stage].layers.clone(),
        stage == last,
        topo.tp,
        rank,
    )
}

/// Dense jobs of one rank of the stage holding `layers` (+ the head when `has_head`).
pub fn dense_jobs_for_layers(
    lins: &BTreeMap<String, Exl3Linear>,
    layers: Range<usize>,
    has_head: bool,
    tp: usize,
    rank: usize,
) -> Result<Vec<DenseJob>> {
    dense_jobs_for_layers_with(lins, layers, has_head, tp, rank, |_| false)
}

/// Canonical dense tensors a DeepSeek-V4.1 rank keeps whole when it runs without decode context
/// parallelism at TP > 1 (W18, `ONECAT_DSV41_NODCP=1`): the indexer query projection, so every
/// rank scores all 32 index heads locally (`weights_proj`, a raw tensor, is handled by the model).
pub fn dsv41_nodcp_replicated(canonical: &str) -> bool {
    canonical.ends_with(".attn.indexer.wq_b")
}

/// [`dense_jobs_for_layers`] where every canonical tensor for which `replicate` is true is kept
/// whole (rule `Replicated`) instead of its checkpoint TP rule. Grouped tensors (`wo_a` slices) and
/// the head are never replicated by this switch.
pub fn dense_jobs_for_layers_with(
    lins: &BTreeMap<String, Exl3Linear>,
    layers: Range<usize>,
    has_head: bool,
    tp: usize,
    rank: usize,
    replicate: impl Fn(&str) -> bool,
) -> Result<Vec<DenseJob>> {
    ensure!(rank < tp, "rank {rank} >= tp {tp}");
    let mut jobs = Vec::new();
    // wo_a: groups split across ranks (Col on the stacked [o_groups*o_rank, k] tensor).
    let mut wo_a_groups: BTreeMap<usize, usize> = BTreeMap::new();
    for base in lins.keys() {
        if let Role::LayerDense {
            layer,
            group: Some(_),
            ..
        } = map_linear(base)?.role
        {
            *wo_a_groups.entry(layer).or_default() += 1;
        }
    }
    for (base, lin) in lins {
        let m = map_linear(base)?;
        let (rule, group) = match m.role {
            Role::LayerDense { layer, rule, group } if layers.contains(&layer) => {
                if group.is_none() && replicate(&m.canonical) {
                    (TpRule::Replicated, None)
                } else {
                    (rule, group)
                }
            }
            Role::Head if has_head => (TpRule::Col, None),
            _ => continue,
        };
        let (k, n) = (lin.k, lin.n);
        let mut job = DenseJob {
            base: base.clone(),
            canonical: m.canonical.clone(),
            rule,
            k,
            n,
            k_range: 0..k,
            n_range: 0..n,
            dst_row0: 0,
            dst_rows: n,
        };
        if let Some(g) = group {
            let groups = wo_a_groups[&layer_of_base(base)];
            ensure!(
                groups.is_multiple_of(tp),
                "{base}: {groups} wo_a groups at tp={tp}"
            );
            let per = groups / tp;
            if g / per != rank {
                continue;
            }
            job.dst_row0 = (g % per) * n;
            job.dst_rows = per * n;
        } else {
            match rule {
                TpRule::Replicated => {}
                TpRule::Col => {
                    ensure!(n.is_multiple_of(tp), "{base}: n={n} at tp={tp}");
                    let c = n / tp;
                    job.n_range = rank * c..(rank + 1) * c;
                    job.dst_rows = c;
                    if base.ends_with("shared_experts.w1") || base.ends_with("shared_experts.w3") {
                        job.dst_rows = 2 * c;
                        job.dst_row0 = if base.ends_with("w3") { c } else { 0 };
                    }
                }
                TpRule::Row => {
                    ensure!(k.is_multiple_of(tp), "{base}: k={k} at tp={tp}");
                    let c = k / tp;
                    job.k_range = rank * c..(rank + 1) * c;
                }
            }
        }
        jobs.push(job);
    }
    Ok(jobs)
}

fn layer_of_base(base: &str) -> usize {
    base.strip_prefix("layers.")
        .and_then(|r| r.split('.').next())
        .and_then(|l| l.parse().ok())
        .unwrap_or(usize::MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpt_is_balanced_and_deterministic() {
        let b: Vec<u64> = (0..384).map(|e| 1000 + (e * 7919 % 97) as u64).collect();
        let o = place_experts_lpt(&b, 4);
        assert_eq!(o, place_experts_lpt(&b, 4));
        let mut load = [0u64; 4];
        for (e, &r) in o.iter().enumerate() {
            load[r] += b[e];
        }
        let (mx, mn) = (*load.iter().max().unwrap(), *load.iter().min().unwrap());
        assert!(mx - mn <= 1100, "{load:?}");
    }

    fn fake_lin(base: &str, k: usize, n: usize) -> Exl3Linear {
        let t = |suf: &str| crate::st::StTensor {
            name: format!("{base}.{suf}"),
            dtype: crate::st::StDtype::F16,
            shape: vec![1],
            shard: 0,
            offset: 0,
            nbytes: 2,
        };
        Exl3Linear {
            base: base.to_string(),
            k,
            n,
            k_x2: 10,
            trellis: t("trellis"),
            suh: t("suh"),
            svh: t("svh"),
            mul1: None,
        }
    }

    /// W18: the indexer query projection is whole on every rank under the replicate predicate, every
    /// other tensor keeps its TP rule, and the default entry point is unchanged.
    #[test]
    fn nodcp_replicates_only_the_indexer_wq_b() {
        let mut lins = BTreeMap::new();
        for (base, k, n) in [
            ("layers.2.attn.indexer.wq_b", 1280, 4096),
            ("layers.2.attn.wq_b", 1280, 32768),
            ("layers.2.attn.wo_b", 8192, 5120),
            ("layers.2.attn.indexer.wk", 5120, 128),
        ] {
            lins.insert(base.to_string(), fake_lin(base, k, n));
        }
        for rank in 0..4 {
            let plain = dense_jobs_for_layers(&lins, 0..40, false, 4, rank).unwrap();
            let rep =
                dense_jobs_for_layers_with(&lins, 0..40, false, 4, rank, dsv41_nodcp_replicated)
                    .unwrap();
            assert_eq!(plain.len(), rep.len());
            for (p, r) in plain.iter().zip(&rep) {
                assert_eq!(p.base, r.base);
                if p.base == "layers.2.attn.indexer.wq_b" {
                    assert_eq!(p.rule, TpRule::Col);
                    assert_eq!(p.n_range, rank * 1024..(rank + 1) * 1024);
                    assert_eq!(p.dst_rows, 1024);
                    assert_eq!(r.rule, TpRule::Replicated);
                    assert_eq!(r.n_range, 0..4096);
                    assert_eq!(r.k_range, 0..1280);
                    assert_eq!(r.dst_rows, 4096);
                    assert_eq!(r.dst_row0, 0);
                } else {
                    assert_eq!(p, r, "{} must keep its TP rule", p.base);
                }
            }
            // The whole tensor is the concatenation of the four rank slices, in rank order.
            let slices: Vec<_> = (0..4)
                .map(|q| {
                    dense_jobs_for_layers(&lins, 0..40, false, 4, q)
                        .unwrap()
                        .into_iter()
                        .find(|j| j.base == "layers.2.attn.indexer.wq_b")
                        .unwrap()
                        .n_range
                })
                .collect();
            assert_eq!(slices.first().unwrap().start, 0);
            assert!(slices.windows(2).all(|w| w[0].end == w[1].start));
            assert_eq!(slices.last().unwrap().end, 4096);
        }
        assert!(dsv41_nodcp_replicated("layers.36.attn.indexer.wq_b"));
        assert!(!dsv41_nodcp_replicated("layers.36.attn.wq_b"));
        assert!(!dsv41_nodcp_replicated("layers.36.attn.indexer.wk"));
    }

    #[test]
    fn inter_split_rules() {
        assert!(check_inter_split(2304, 2).is_ok());
        assert!(check_inter_split(2304, 4).is_err());
        let t = Topology::pp2_tp2();
        assert_eq!(t.stages[1].layers, 20..40);
        assert_eq!(t.stages[1].gpus, vec![2, 3]);
        assert_eq!(t.stage_of_layer(19), Some(0));
    }
}
