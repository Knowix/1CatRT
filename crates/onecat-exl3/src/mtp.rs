// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1 DSpark drafter (`mtp.{0,1,2}.*`, Mia-AiLab EXL3 `mtp-*.safetensors`) load
// plan: tensor roles + TP rules, EP expert placement, dense FP8 jobs and exact per-rank device bytes.
//
// CPU only. Canonical names follow the official DSpark sidecar (`pack_dsv41_dspark.rs` /
// `dspark_load.rs`): `main_proj`, `main_norm.weight`, `norm.weight`, `markov_embed.weight`,
// `markov_head.weight`, `layers.{l}.*` for drafter layer `l`. They live in the drafter's own store,
// never next to the target's `layers.{l}.*`.
//
// Device layout (matches the sidecar so the DSpark forward needs no new kernels except EXL3 experts):
//   routed experts      EXL3 trellis, whole experts per rank (EP), LPT by bytes (as the target)
//   dense linears       EXL3 -> FP8_BLOCK32 (wq_a/wkv replicated; wq_b, wo_a groups, shared w1/w3 Col;
//                       wo_b, shared w2 Row); main_proj replicated or Col (see `MainProjSplit`)
//   norms, gate.weight  FP16 replicated;  hc_*_fn FP16;  hc_*_base/scale, gate.bias FP32
//   attn_sink           FP32 split with the heads
//   markov_w1           == official markov_head.embed: FP16 replicated (looked up by previous token)
//   markov_w2           == official markov_head.head: BF16 vocab-sharded
//   confidence_head     not used by 1CatRT's DSpark-5 path: not loaded

use std::collections::BTreeMap;

use anyhow::{Result, bail, ensure};

use crate::dsv41::{ExpertProj, Role, TpRule, map_linear};
use crate::exl3::{Exl3Linear, collect_linears};
use crate::plan::{
    DenseJob, TABLE_BYTES_PER_LOCAL_EXPERT, dense_jobs_for_layers, layer_experts_prefixed,
    place_experts_lpt, whole_bytes,
};
use crate::st::{ShardedSafetensors, StDtype};

/// DSpark drafter layers (`num_nextn_predict_layers`).
pub const MTP_LAYERS: usize = 3;
/// Routed experts per drafter layer (`dspark_num_experts`).
pub const MTP_EXPERTS: usize = 128;
/// Mia-AiLab file names holding the drafter.
pub const MIA_MTP_FILES: [&str; 5] = [
    "mtp-adaptive0.safetensors",
    "mtp-adaptive1.safetensors",
    "mtp-adaptive2.safetensors",
    "mtp-dense.safetensors",
    "mtp-native.safetensors",
];

/// How `main_proj` ([3*hidden -> hidden], 75 MiB in FP8) is laid out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MainProjSplit {
    /// Every rank holds it (the sidecar layout; no extra collective).
    Replicated,
    /// Output features split over TP (saves 56.5 MiB/rank at TP4; needs one all-gather of
    /// [rows, hidden] per draft forward).
    Col,
}

/// Device storage of a raw (non-EXL3) drafter tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RawStore {
    Fp16,
    Bf16,
    Fp32,
}

impl RawStore {
    pub fn elem_bytes(self) -> u64 {
        match self {
            Self::Fp16 | Self::Bf16 => 2,
            Self::Fp32 => 4,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpRole {
    /// Dense EXL3 linear of drafter layer `layer` (`group` = wo_a slice).
    Dense {
        layer: usize,
        rule: TpRule,
        group: Option<usize>,
    },
    /// `mtp.0.main_proj` (shared by all drafter layers).
    MainProj,
    Routed {
        layer: usize,
        expert: usize,
        proj: ExpertProj,
    },
    /// Raw tensor converted to `store`; `Col` = split along dim 0 over TP.
    Raw { rule: TpRule, store: RawStore },
    /// In the checkpoint but not used by the DSpark-5 path.
    Unused,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpMapped {
    pub role: MtpRole,
    pub canonical: String,
}

fn mtp_layer_of(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("mtp.")?;
    let (l, tail) = rest.split_once('.')?;
    let l: usize = l.parse().ok()?;
    (l < MTP_LAYERS).then_some((l, tail))
}

/// Maps the base name of a drafter EXL3 linear (`mtp.{l}.X` for `mtp.{l}.X.trellis`).
pub fn map_mtp_linear(base: &str) -> Result<MtpMapped> {
    let Some((l, tail)) = mtp_layer_of(base) else {
        bail!("not a DSpark drafter linear: '{base}'");
    };
    if tail == "main_proj" {
        ensure!(
            l == 0,
            "main_proj is shared and only expected on mtp.0, got '{base}'"
        );
        return Ok(MtpMapped {
            role: MtpRole::MainProj,
            canonical: "main_proj".into(),
        });
    }
    // Same tails, roles and TP rules as a target decoder layer.
    let m = map_linear(&format!("layers.{l}.{tail}"))?;
    let role = match m.role {
        Role::LayerDense { rule, group, .. } => MtpRole::Dense {
            layer: l,
            rule,
            group,
        },
        Role::Routed { expert, proj, .. } => MtpRole::Routed {
            layer: l,
            expert,
            proj,
        },
        other => bail!("unexpected drafter linear '{base}' ({other:?})"),
    };
    Ok(MtpMapped {
        role,
        canonical: m.canonical,
    })
}

/// Maps a raw drafter tensor name.
pub fn map_mtp_raw(name: &str) -> Result<MtpMapped> {
    let Some((l, tail)) = mtp_layer_of(name) else {
        bail!("not a DSpark drafter tensor: '{name}'");
    };
    let lp = format!("layers.{l}");
    let raw = |rule, store, canonical: String| MtpMapped {
        role: MtpRole::Raw { rule, store },
        canonical,
    };
    use RawStore::{Bf16, Fp16, Fp32};
    use TpRule::{Col, Replicated};
    Ok(match tail {
        "attn_norm.weight" | "ffn_norm.weight" | "attn.q_norm.weight" | "attn.kv_norm.weight" => {
            raw(Replicated, Fp16, format!("{lp}.{tail}"))
        }
        "ffn.gate.weight" => raw(Replicated, Fp16, format!("{lp}.{tail}")),
        "ffn.gate.bias" => raw(Replicated, Fp32, format!("{lp}.{tail}")),
        "hc_attn_fn" | "hc_ffn_fn" => raw(Replicated, Fp16, format!("{lp}.{tail}.weight")),
        "hc_attn_base" | "hc_attn_scale" | "hc_ffn_base" | "hc_ffn_scale" => {
            raw(Replicated, Fp32, format!("{lp}.{tail}"))
        }
        "attn.attn_sink" => raw(Col, Fp32, format!("{lp}.{tail}")),
        "main_norm.weight" if l == 0 => raw(Replicated, Fp16, "main_norm.weight".into()),
        "norm.weight" if l == MTP_LAYERS - 1 => raw(Replicated, Fp16, "norm.weight".into()),
        "markov_head.markov_w1.weight" if l == MTP_LAYERS - 1 => {
            raw(Replicated, Fp16, "markov_embed.weight".into())
        }
        "markov_head.markov_w2.weight" if l == MTP_LAYERS - 1 => {
            raw(Col, Bf16, "markov_head.weight".into())
        }
        // Router bias for image tokens (in Mia's vision shard) and the unused confidence head.
        "confidence_head.proj.weight" | "ffn.gate.bias_vl" => MtpMapped {
            role: MtpRole::Unused,
            canonical: name.into(),
        },
        _ => bail!("unmapped DSpark drafter tensor '{name}'"),
    })
}

/// Maps any drafter tensor name (raw or an EXL3 part).
pub fn map_mtp_tensor(name: &str) -> Result<MtpMapped> {
    for suf in [".trellis", ".suh", ".svh", ".mul1"] {
        if let Some(base) = name.strip_suffix(suf) {
            return map_mtp_linear(base);
        }
    }
    map_mtp_raw(name)
}

/// Device bytes of an FP8_BLOCK32 `[n, k]` weight: 1 B/element + one f32 scale per 32x32 block.
pub fn fp8_block32_bytes(n: usize, k: usize) -> u64 {
    (n * k) as u64 + (n.div_ceil(32) * k.div_ceil(32) * 4) as u64
}

/// One raw tensor a rank materialises: `rows` of dim 0 (all rows when replicated).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawJob {
    pub name: String,
    pub canonical: String,
    pub src_dtype: StDtype,
    pub shape: Vec<usize>,
    pub store: RawStore,
    pub rows: std::ops::Range<usize>,
    pub device_bytes: u64,
}

/// Per-rank device bytes of the drafter weights.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpRankBytes {
    /// Routed experts (trellis + suh + svh) + kernel tables.
    pub routed: u64,
    /// The 7 dense linears of the 3 layers, FP8_BLOCK32.
    pub dense_fp8: u64,
    pub main_proj_fp8: u64,
    /// markov_embed (replicated) + markov_head (vocab shard).
    pub markov: u64,
    /// Every other raw tensor.
    pub raw: u64,
}

impl MtpRankBytes {
    pub fn total(&self) -> u64 {
        self.routed + self.dense_fp8 + self.main_proj_fp8 + self.markov + self.raw
    }
}

/// What one TP rank loads for the drafter.
#[derive(Debug, Clone)]
pub struct MtpRankPlan {
    pub tp: usize,
    pub rank: usize,
    pub main_proj: MainProjSplit,
    /// `local_experts[l]` = global expert ids of drafter layer `l` on this rank (ascending).
    pub local_experts: Vec<Vec<usize>>,
    /// Dense jobs (`base` = checkpoint name, `canonical` = drafter-store name), main_proj last.
    pub dense_jobs: Vec<DenseJob>,
    pub raw_jobs: Vec<RawJob>,
    pub bytes: MtpRankBytes,
}

/// Every drafter linear of the checkpoint, keyed by base name.
pub fn collect_mtp_linears(st: &ShardedSafetensors) -> Result<BTreeMap<String, Exl3Linear>> {
    Ok(collect_linears(st)?
        .into_iter()
        .filter(|(b, _)| b.starts_with("mtp."))
        .collect())
}

/// Checks that the checkpoint holds a complete drafter and nothing this plan does not know.
pub fn check_mtp_inventory(st: &ShardedSafetensors) -> Result<()> {
    let mut routed = 0usize;
    let mut dense = 0usize;
    let mut main_proj = 0usize;
    let mut raw = 0usize;
    for name in st.order.iter().filter(|n| n.starts_with("mtp.")) {
        let m = map_mtp_tensor(name)?;
        let is_trellis = name.ends_with(".trellis");
        match m.role {
            MtpRole::Routed { .. } if is_trellis => routed += 1,
            MtpRole::Dense { .. } if is_trellis => dense += 1,
            MtpRole::MainProj if is_trellis => main_proj += 1,
            MtpRole::Raw { .. } => raw += 1,
            _ => {}
        }
    }
    // Per layer: wq_a, wkv, wq_b, wo_a x 8, wo_b, shared w1/w2/w3 = 15 dense linears.
    ensure!(
        routed == MTP_LAYERS * MTP_EXPERTS * 3,
        "drafter routed linears: {routed}, want {}",
        MTP_LAYERS * MTP_EXPERTS * 3
    );
    ensure!(
        dense == MTP_LAYERS * 15,
        "drafter dense linears: {dense}, want {}",
        MTP_LAYERS * 15
    );
    ensure!(
        main_proj == 1,
        "drafter main_proj linears: {main_proj}, want 1"
    );
    // Per layer 13 (4 norms, gate w/b, 6 hc, sink) + main_norm + norm + markov w1/w2.
    ensure!(
        raw == MTP_LAYERS * 13 + 4,
        "drafter raw tensors: {raw}, want {}",
        MTP_LAYERS * 13 + 4
    );
    Ok(())
}

/// Dense jobs of the 3 drafter layers for `rank`, via the target's `dense_jobs_for_layers` (same
/// TP rules, wo_a grouping and shared-expert gate_up stacking), plus main_proj.
pub fn mtp_dense_jobs(
    lins: &BTreeMap<String, Exl3Linear>,
    tp: usize,
    rank: usize,
    main_proj: MainProjSplit,
) -> Result<Vec<DenseJob>> {
    let mut renamed: BTreeMap<String, Exl3Linear> = BTreeMap::new();
    let mut back: BTreeMap<String, String> = BTreeMap::new();
    let mut mp: Option<&Exl3Linear> = None;
    for (base, lin) in lins {
        match map_mtp_linear(base)?.role {
            MtpRole::Dense { layer, .. } => {
                let tail = &base[format!("mtp.{layer}.").len()..];
                let target = format!("layers.{layer}.{tail}");
                back.insert(target.clone(), base.clone());
                renamed.insert(target, lin.clone());
            }
            MtpRole::MainProj => mp = Some(lin),
            _ => {}
        }
    }
    let mut jobs = dense_jobs_for_layers(&renamed, 0..MTP_LAYERS, false, tp, rank)?;
    for j in &mut jobs {
        j.base = back[&j.base].clone();
    }
    let lin = mp.ok_or_else(|| anyhow::anyhow!("mtp.0.main_proj missing"))?;
    let (k, n) = (lin.k, lin.n);
    let mut job = DenseJob {
        base: lin.base.clone(),
        canonical: "main_proj".into(),
        rule: TpRule::Replicated,
        k,
        n,
        k_range: 0..k,
        n_range: 0..n,
        dst_row0: 0,
        dst_rows: n,
    };
    if main_proj == MainProjSplit::Col {
        ensure!(n.is_multiple_of(tp), "main_proj n={n} at tp={tp}");
        let c = n / tp;
        job.rule = TpRule::Col;
        job.n_range = rank * c..(rank + 1) * c;
        job.dst_rows = c;
    }
    jobs.push(job);
    Ok(jobs)
}

/// Bytes of one canonical dense tensor on a rank (jobs of one canonical share the tensor).
fn dense_canonical_bytes(jobs: &[DenseJob]) -> BTreeMap<String, u64> {
    let mut shape: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for j in jobs {
        let cols = j.k_range.len();
        shape.insert(j.canonical.clone(), (j.dst_rows, cols));
    }
    shape
        .into_iter()
        .map(|(c, (r, k))| (c, fp8_block32_bytes(r, k)))
        .collect()
}

/// The full drafter plan of one TP rank.
pub fn plan_mtp_rank(
    st: &ShardedSafetensors,
    tp: usize,
    rank: usize,
    main_proj: MainProjSplit,
) -> Result<MtpRankPlan> {
    ensure!(tp > 0 && rank < tp, "rank {rank} / tp {tp}");
    check_mtp_inventory(st)?;
    let lins = collect_mtp_linears(st)?;
    let mut bytes = MtpRankBytes::default();

    // Routed experts: EP, LPT by whole-expert bytes (same as the target's ExpertParallel plan).
    let mut local_experts = Vec::with_capacity(MTP_LAYERS);
    for l in 0..MTP_LAYERS {
        let ex = layer_experts_prefixed(&lins, &format!("mtp.{l}"), MTP_EXPERTS)?;
        let per: Vec<u64> = ex.iter().map(|t| t.iter().map(whole_bytes).sum()).collect();
        let owner = place_experts_lpt(&per, tp);
        let local: Vec<usize> = (0..MTP_EXPERTS).filter(|&e| owner[e] == rank).collect();
        bytes.routed += local
            .iter()
            .map(|&e| per[e] + TABLE_BYTES_PER_LOCAL_EXPERT)
            .sum::<u64>()
            + 4 * MTP_EXPERTS as u64;
        local_experts.push(local);
    }

    let dense_jobs = mtp_dense_jobs(&lins, tp, rank, main_proj)?;
    for (c, b) in dense_canonical_bytes(&dense_jobs) {
        if c == "main_proj" {
            bytes.main_proj_fp8 += b;
        } else {
            bytes.dense_fp8 += b;
        }
    }

    let mut raw_jobs = Vec::new();
    for name in st.order.iter().filter(|n| n.starts_with("mtp.")) {
        if [".trellis", ".suh", ".svh", ".mul1"]
            .iter()
            .any(|s| name.ends_with(s))
        {
            continue;
        }
        let m = map_mtp_raw(name)?;
        let MtpRole::Raw { rule, store } = m.role else {
            continue;
        };
        let t = st.require(name)?;
        let rows_total = *t.shape.first().unwrap_or(&1);
        let row_elems: u64 = t.shape.iter().skip(1).map(|&d| d as u64).product();
        let rows = match rule {
            TpRule::Col => {
                ensure!(
                    rows_total.is_multiple_of(tp),
                    "{name}: dim0 {rows_total} at tp={tp}"
                );
                let c = rows_total / tp;
                rank * c..(rank + 1) * c
            }
            _ => 0..rows_total,
        };
        let device_bytes = rows.len() as u64 * row_elems * store.elem_bytes();
        if m.canonical.starts_with("markov_") {
            bytes.markov += device_bytes;
        } else {
            bytes.raw += device_bytes;
        }
        raw_jobs.push(RawJob {
            name: name.clone(),
            canonical: m.canonical,
            src_dtype: t.dtype,
            shape: t.shape.clone(),
            store,
            rows,
            device_bytes,
        });
    }
    Ok(MtpRankPlan {
        tp,
        rank,
        main_proj,
        local_experts,
        dense_jobs,
        raw_jobs,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, Value, json};

    #[test]
    fn maps_mia_drafter_names() {
        let m = map_mtp_linear("mtp.1.attn.wq_b").unwrap();
        assert_eq!(
            m.role,
            MtpRole::Dense {
                layer: 1,
                rule: TpRule::Col,
                group: None
            }
        );
        assert_eq!(m.canonical, "layers.1.attn.wq_b");
        let m = map_mtp_linear("mtp.2.attn.wo_a.slice.5").unwrap();
        assert_eq!(
            m.role,
            MtpRole::Dense {
                layer: 2,
                rule: TpRule::Col,
                group: Some(5)
            }
        );
        let m = map_mtp_linear("mtp.0.ffn.shared_experts.w3").unwrap();
        assert_eq!(m.canonical, "layers.0.ffn.shared_experts.gate_up_proj");
        assert_eq!(
            map_mtp_linear("mtp.0.ffn.experts.127.w2").unwrap().role,
            MtpRole::Routed {
                layer: 0,
                expert: 127,
                proj: ExpertProj::W2
            }
        );
        assert_eq!(
            map_mtp_linear("mtp.0.main_proj").unwrap().role,
            MtpRole::MainProj
        );
        assert!(map_mtp_linear("mtp.1.main_proj").is_err());
        assert!(map_mtp_linear("mtp.3.attn.wq_a").is_err());
        assert!(map_mtp_linear("layers.0.attn.wq_a").is_err());

        let r = map_mtp_tensor("mtp.2.markov_head.markov_w1.weight").unwrap();
        assert_eq!(r.canonical, "markov_embed.weight");
        assert_eq!(
            r.role,
            MtpRole::Raw {
                rule: TpRule::Replicated,
                store: RawStore::Fp16
            }
        );
        let r = map_mtp_tensor("mtp.2.markov_head.markov_w2.weight").unwrap();
        assert_eq!(r.canonical, "markov_head.weight");
        assert_eq!(
            r.role,
            MtpRole::Raw {
                rule: TpRule::Col,
                store: RawStore::Bf16
            }
        );
        assert!(map_mtp_tensor("mtp.0.markov_head.markov_w1.weight").is_err());
        assert_eq!(
            map_mtp_tensor("mtp.1.hc_ffn_fn").unwrap().canonical,
            "layers.1.hc_ffn_fn.weight"
        );
        assert_eq!(
            map_mtp_tensor("mtp.0.main_norm.weight").unwrap().canonical,
            "main_norm.weight"
        );
        assert_eq!(
            map_mtp_tensor("mtp.2.confidence_head.proj.weight")
                .unwrap()
                .role,
            MtpRole::Unused
        );
        assert_eq!(
            map_mtp_tensor("mtp.0.attn.wkv.suh").unwrap().canonical,
            "layers.0.attn.wkv"
        );
        assert!(map_mtp_tensor("mtp.0.attn.indexer.wq_b.trellis").is_ok());
        assert!(map_mtp_tensor("mtp.0.something_new").is_err());
    }

    #[test]
    fn fp8_block32_bytes_match_the_dense_store_rule() {
        assert_eq!(fp8_block32_bytes(32, 32), 1024 + 4);
        assert_eq!(fp8_block32_bytes(5120, 15360), 78_643_200 + 160 * 480 * 4);
        assert_eq!(fp8_block32_bytes(33, 32), 33 * 32 + 2 * 4);
    }

    /// A tiny synthetic drafter (hidden 64, heads 8 x 16, 4 experts) in Mia's layout.
    struct Synth {
        hdr: Map<String, Value>,
        off: u64,
    }

    impl Synth {
        fn add(&mut self, name: &str, dtype: &str, shape: &[usize], eb: u64) {
            let n: u64 = shape.iter().map(|&d| d as u64).product::<u64>() * eb;
            self.hdr.insert(
                name.into(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": [self.off, self.off + n]}),
            );
            self.off += n;
        }
        fn lin(&mut self, base: &str, k: usize, n: usize, kbits: usize) {
            self.add(
                &format!("{base}.trellis"),
                "I16",
                &[k / 16, n / 16, 16 * kbits],
                2,
            );
            self.add(&format!("{base}.suh"), "F16", &[k], 2);
            self.add(&format!("{base}.svh"), "F16", &[n], 2);
            self.add(&format!("{base}.mul1"), "I32", &[], 4);
        }
    }

    const H: usize = 64;
    const QL: usize = 32;
    const HEADS: usize = 8;
    const HD: usize = 16;
    const OG: usize = 8;
    const OL: usize = 32;
    const INTER: usize = 32;
    const VOCAB: usize = 128;

    fn synth_st(experts: usize) -> ShardedSafetensors {
        let mut s = Synth {
            hdr: Map::new(),
            off: 0,
        };
        for l in 0..MTP_LAYERS {
            let p = format!("mtp.{l}");
            s.lin(&format!("{p}.attn.wq_a"), H, QL, 5);
            s.lin(&format!("{p}.attn.wkv"), H, HD, 5);
            s.lin(&format!("{p}.attn.wq_b"), QL, HEADS * HD, 5);
            for g in 0..OG {
                s.lin(&format!("{p}.attn.wo_a.slice.{g}"), HEADS * HD / OG, OL, 5);
            }
            s.lin(&format!("{p}.attn.wo_b"), OG * OL, H, 5);
            s.lin(&format!("{p}.ffn.shared_experts.w1"), H, INTER, 5);
            s.lin(&format!("{p}.ffn.shared_experts.w3"), H, INTER, 5);
            s.lin(&format!("{p}.ffn.shared_experts.w2"), INTER, H, 5);
            for e in 0..experts {
                // Uneven sizes so LPT placement is exercised.
                let kb = if e % 3 == 0 { 3 } else { 2 };
                s.lin(&format!("{p}.ffn.experts.{e}.w1"), H, INTER, kb);
                s.lin(&format!("{p}.ffn.experts.{e}.w3"), H, INTER, kb);
                s.lin(&format!("{p}.ffn.experts.{e}.w2"), INTER, H, 5);
            }
            for t in ["attn_norm.weight", "ffn_norm.weight"] {
                s.add(&format!("{p}.{t}"), "BF16", &[H], 2);
            }
            s.add(&format!("{p}.attn.q_norm.weight"), "BF16", &[QL], 2);
            s.add(&format!("{p}.attn.kv_norm.weight"), "BF16", &[HD], 2);
            s.add(&format!("{p}.attn.attn_sink"), "F32", &[HEADS], 4);
            s.add(&format!("{p}.ffn.gate.weight"), "F16", &[experts, H], 2);
            s.add(&format!("{p}.ffn.gate.bias"), "F16", &[experts], 2);
            for hc in ["hc_attn", "hc_ffn"] {
                s.add(&format!("{p}.{hc}_fn"), "F32", &[24, 4 * H], 4);
                s.add(&format!("{p}.{hc}_base"), "F32", &[24], 4);
                s.add(&format!("{p}.{hc}_scale"), "F32", &[3], 4);
            }
        }
        s.lin("mtp.0.main_proj", 3 * H, H, 5);
        s.add("mtp.0.main_norm.weight", "BF16", &[H], 2);
        s.add("mtp.2.norm.weight", "BF16", &[H], 2);
        s.add(
            "mtp.2.markov_head.markov_w1.weight",
            "BF16",
            &[VOCAB, 16],
            2,
        );
        s.add("mtp.2.markov_head.markov_w2.weight", "F16", &[VOCAB, 16], 2);
        s.add("mtp.2.confidence_head.proj.weight", "F16", &[1, H + 16], 2);
        let data = s.off;
        let bytes = serde_json::to_vec(&Value::Object(s.hdr)).unwrap();
        let len = 8 + bytes.len() as u64 + data;
        ShardedSafetensors::from_header_dumps(
            std::path::Path::new("/nonexistent"),
            vec![("mtp.safetensors".into(), bytes, len)],
            None,
        )
        .unwrap()
    }

    #[test]
    fn synthetic_drafter_plan_is_complete_and_balanced() {
        // The real drafter has 128 experts; the synthetic one keeps the inventory check honest
        // by using the same count with tiny shapes.
        let st = synth_st(MTP_EXPERTS);
        check_mtp_inventory(&st).unwrap();
        let tp = 4;
        let plans: Vec<MtpRankPlan> = (0..tp)
            .map(|r| plan_mtp_rank(&st, tp, r, MainProjSplit::Replicated).unwrap())
            .collect();
        // Every expert of every layer on exactly one rank, 32 each (128 / 4, LPT by bytes).
        for l in 0..MTP_LAYERS {
            let mut seen = vec![0; MTP_EXPERTS];
            for p in &plans {
                assert_eq!(p.local_experts[l].len(), MTP_EXPERTS / tp);
                for &e in &p.local_experts[l] {
                    seen[e] += 1;
                }
            }
            assert!(seen.iter().all(|&c| c == 1));
        }
        // Dense: same canonical set on every rank, wo_a holds 2 of 8 groups, Col/Row slices disjoint.
        let p0 = &plans[0];
        let canon: std::collections::BTreeSet<&str> =
            p0.dense_jobs.iter().map(|j| j.canonical.as_str()).collect();
        assert!(canon.contains("layers.2.attn.wo_a"));
        assert!(canon.contains("layers.0.ffn.shared_experts.gate_up_proj"));
        assert!(canon.contains("main_proj"));
        assert_eq!(canon.len(), MTP_LAYERS * 7 + 1);
        let wo_a: Vec<&DenseJob> = p0
            .dense_jobs
            .iter()
            .filter(|j| j.canonical == "layers.1.attn.wo_a")
            .collect();
        assert_eq!(wo_a.len(), OG / tp);
        assert!(
            wo_a.iter()
                .all(|j| j.base.starts_with("mtp.1.attn.wo_a.slice."))
        );
        assert_eq!(wo_a[0].dst_rows, (OG / tp) * OL);
        for (r, plan) in plans.iter().enumerate() {
            let wq_b = plan
                .dense_jobs
                .iter()
                .find(|j| j.base == "mtp.0.attn.wq_b")
                .unwrap();
            let c = HEADS * HD / tp;
            assert_eq!(wq_b.n_range, r * c..(r + 1) * c);
            let wo_b = plan
                .dense_jobs
                .iter()
                .find(|j| j.base == "mtp.0.attn.wo_b")
                .unwrap();
            let c = OG * OL / tp;
            assert_eq!(wo_b.k_range, r * c..(r + 1) * c);
            let mp = plan.dense_jobs.last().unwrap();
            assert_eq!(mp.canonical, "main_proj");
            assert_eq!(mp.n_range, 0..H);
        }
        // Raw: sink and markov head split, everything else whole; confidence head skipped.
        let sink = p0
            .raw_jobs
            .iter()
            .find(|j| j.name == "mtp.1.attn.attn_sink")
            .unwrap();
        assert_eq!(sink.rows, 0..HEADS / tp);
        let head = plans[3]
            .raw_jobs
            .iter()
            .find(|j| j.canonical == "markov_head.weight")
            .unwrap();
        assert_eq!(head.rows, 3 * VOCAB / tp..VOCAB);
        assert_eq!(head.store, RawStore::Bf16);
        assert!(p0.raw_jobs.iter().all(|j| !j.name.contains("confidence")));
        assert_eq!(p0.raw_jobs.len(), MTP_LAYERS * 13 + 4);
        // Byte accounting: markov = full embed fp16 + 1/tp head bf16.
        assert_eq!(
            p0.bytes.markov,
            (VOCAB * 16 * 2 + VOCAB / tp * 16 * 2) as u64
        );
        // hc_fn stored fp16: 2 per layer of [24, 4H].
        let hc_fn: u64 = p0
            .raw_jobs
            .iter()
            .filter(|j| j.canonical.ends_with("_fn.weight"))
            .map(|j| j.device_bytes)
            .sum();
        assert_eq!(hc_fn, (MTP_LAYERS * 2 * 24 * 4 * H * 2) as u64);
    }

    #[test]
    fn main_proj_col_split_saves_three_quarters() {
        let st = synth_st(MTP_EXPERTS);
        let rep = plan_mtp_rank(&st, 4, 1, MainProjSplit::Replicated).unwrap();
        let col = plan_mtp_rank(&st, 4, 1, MainProjSplit::Col).unwrap();
        assert_eq!(rep.bytes.main_proj_fp8, fp8_block32_bytes(H, 3 * H));
        assert_eq!(col.bytes.main_proj_fp8, fp8_block32_bytes(H / 4, 3 * H));
        let mp = col.dense_jobs.last().unwrap();
        assert_eq!(mp.n_range, H / 4..H / 2);
        assert_eq!(rep.bytes.routed, col.bytes.routed);
        assert_eq!(rep.bytes.dense_fp8, col.bytes.dense_fp8);
    }

    #[test]
    fn incomplete_drafter_is_rejected() {
        let st = synth_st(MTP_EXPERTS - 1);
        let e = check_mtp_inventory(&st).unwrap_err().to_string();
        assert!(e.contains("routed linears"), "{e}");
    }
}
