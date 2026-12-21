// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1-Flash-1214 EXL3 (Mia-AiLab "One DGX Spark") tensor names -> 1CatRT
// canonical names, roles and tensor-parallel rules (mirrors pack_dsv41.rs: Replicated/Col/Row).

use anyhow::{Result, bail};

/// How a weight is laid out across the TP ranks of one pipeline stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpRule {
    /// Every rank holds the whole tensor.
    Replicated,
    /// Output features (n) split across ranks.
    Col,
    /// Input features (k) split across ranks.
    Row,
}

/// Routed-expert projection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExpertProj {
    /// gate: [hidden -> inter]
    W1,
    /// down: [inter -> hidden]
    W2,
    /// up:   [hidden -> inter]
    W3,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Role {
    /// Token embedding (bf16 [vocab, hidden]) -> `embed_tokens.weight`.
    Embed,
    /// lm_head (EXL3 K=6) -> `lm_head.weight`, vocab-sharded on the last stage.
    Head,
    FinalNorm,
    /// Raw per-layer tensor (norms, mHC, router, sinks, indexer weights_proj, engram q/k).
    LayerRaw {
        layer: usize,
        rule: TpRule,
    },
    /// Dense EXL3 linear in a decoder layer. `group` = wo_a slice index (o_groups=8).
    LayerDense {
        layer: usize,
        rule: TpRule,
        group: Option<usize>,
    },
    /// Routed expert EXL3 linear.
    Routed {
        layer: usize,
        expert: usize,
        proj: ExpertProj,
    },
    /// DSpark / MTP drafter tensors (`mtp.*`), loaded by the drafter path.
    Mtp,
    /// Vision tower and image routing tensors.
    Vision,
}

/// Mapping result for one checkpoint name (an EXL3 linear base or a raw tensor name).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mapped {
    pub role: Role,
    /// 1CatRT canonical name (prefix for linears, as `LinearWeight::resolve` takes it).
    pub canonical: String,
}

fn layer_of(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("layers.")?;
    let (l, tail) = rest.split_once('.')?;
    Some((l.parse().ok()?, tail))
}

/// Maps the base name of an EXL3 linear (`X` for `X.trellis`).
pub fn map_linear(base: &str) -> Result<Mapped> {
    if base == "head" {
        return Ok(Mapped {
            role: Role::Head,
            canonical: "lm_head".into(),
        });
    }
    if base.starts_with("mtp.") {
        return Ok(Mapped {
            role: Role::Mtp,
            canonical: base.into(),
        });
    }
    let Some((layer, tail)) = layer_of(base) else {
        bail!("unmapped EXL3 linear '{base}'");
    };
    if let Some(rest) = tail.strip_prefix("ffn.experts.") {
        let (e, p) = rest
            .split_once('.')
            .ok_or_else(|| anyhow::anyhow!("bad expert name '{base}'"))?;
        let proj = match p {
            "w1" => ExpertProj::W1,
            "w2" => ExpertProj::W2,
            "w3" => ExpertProj::W3,
            _ => bail!("bad expert projection '{base}'"),
        };
        return Ok(Mapped {
            role: Role::Routed {
                layer,
                expert: e.parse()?,
                proj,
            },
            canonical: format!(
                "layers.{layer}.ffn.experts.{}",
                if proj == ExpertProj::W2 { "w2" } else { "w13" }
            ),
        });
    }
    let lp = format!("layers.{layer}");
    let dense = |rule, canonical: String, group| Mapped {
        role: Role::LayerDense { layer, rule, group },
        canonical,
    };
    Ok(match tail {
        "attn.wq_a" | "attn.wkv" => dense(TpRule::Replicated, format!("{lp}.{tail}"), None),
        "attn.wq_b" => dense(TpRule::Col, format!("{lp}.attn.wq_b"), None),
        "attn.wo_b" => dense(TpRule::Row, format!("{lp}.attn.wo_b"), None),
        "attn.indexer.wq_b" => dense(TpRule::Col, format!("{lp}.attn.indexer.wq_b"), None),
        "attn.indexer.wk" => dense(TpRule::Replicated, format!("{lp}.attn.indexer.wk"), None),
        "attn.compressor.wkv" | "attn.compressor.wgate" => {
            dense(TpRule::Replicated, format!("{lp}.{tail}"), None)
        }
        // w1 (gate) and w3 (up) are concatenated per rank into gate_up_proj, like pack_dsv41.rs.
        "ffn.shared_experts.w1" | "ffn.shared_experts.w3" => dense(
            TpRule::Col,
            format!("{lp}.ffn.shared_experts.gate_up_proj"),
            None,
        ),
        "ffn.shared_experts.w2" => dense(
            TpRule::Row,
            format!("{lp}.ffn.shared_experts.down_proj"),
            None,
        ),
        // 1CatRT splits engram wkv by output columns (local_cols = 5 * hidden / tp).
        "engram.wkv" => dense(TpRule::Col, format!("{lp}.engram.wkv"), None),
        t => {
            if let Some(g) = t.strip_prefix("attn.wo_a.slice.") {
                // wo_a [o_groups * o_lora_rank, heads/o_groups * head_dim]; groups split over TP.
                dense(TpRule::Col, format!("{lp}.attn.wo_a"), Some(g.parse()?))
            } else {
                bail!("unmapped EXL3 linear '{base}'")
            }
        }
    })
}

/// Maps a raw (non-EXL3) tensor name.
pub fn map_raw(name: &str) -> Result<Mapped> {
    let m = |role, canonical: &str| Mapped {
        role,
        canonical: canonical.to_string(),
    };
    match name {
        "embed.weight" => return Ok(m(Role::Embed, "embed_tokens.weight")),
        "norm.weight" => return Ok(m(Role::FinalNorm, "norm.weight")),
        _ => {}
    }
    if name.starts_with("mtp.") {
        return Ok(m(Role::Mtp, name));
    }
    if name.starts_with("vision.")
        || name.starts_with("aligner.")
        || matches!(name, "image_start" | "image_end" | "image_newline")
    {
        return Ok(m(Role::Vision, name));
    }
    let Some((layer, tail)) = layer_of(name) else {
        bail!("unmapped raw tensor '{name}'");
    };
    let raw = |rule, canonical: String| Mapped {
        role: Role::LayerRaw { layer, rule },
        canonical,
    };
    let lp = format!("layers.{layer}");
    Ok(match tail {
        "attn_norm.weight"
        | "ffn_norm.weight"
        | "attn.q_norm.weight"
        | "attn.kv_norm.weight"
        | "attn.compressor.norm.weight"
        | "attn.indexer.k_norm.weight"
        | "ffn.gate.weight"
        | "ffn.gate.bias"
        | "ffn.gate.bias_vl"
        | "hc_attn_base"
        | "hc_attn_scale"
        | "hc_ffn_base"
        | "hc_ffn_scale"
        | "engram.q_weight"
        | "engram.k_weight" => raw(TpRule::Replicated, name.to_string()),
        // 1CatRT names the mHC projections `<x>_fn.weight`.
        "hc_attn_fn" | "hc_ffn_fn" => raw(TpRule::Replicated, format!("{lp}.{tail}.weight")),
        // Per-head tensors split with the heads.
        "attn.attn_sink" | "attn.indexer.weights_proj.weight" => raw(TpRule::Col, name.into()),
        _ => bail!("unmapped raw tensor '{name}'"),
    })
}

/// Maps any checkpoint tensor name (raw or an EXL3 part) and returns the role of its owner.
pub fn map_tensor(name: &str) -> Result<Mapped> {
    for suf in [".trellis", ".suh", ".svh", ".mul1"] {
        if let Some(base) = name.strip_suffix(suf) {
            return map_linear(base);
        }
    }
    map_raw(name)
}

/// Opens a DeepSeek-V4.1 EXL3 checkpoint for text serving: like `ShardedSafetensors::open`, but a
/// shard may be missing/incomplete when every tensor it holds is vision-only, MTP (DSpark, not
/// wired) or `ffn.gate.bias_vl` (router bias for image tokens). Mia's `vision.safetensors` is
/// such a shard and is not downloaded on the lab.
pub fn open_dsv41_text(dir: &std::path::Path) -> Result<crate::st::ShardedSafetensors> {
    let st = crate::st::ShardedSafetensors::open_partial(dir)?;
    for (name, shard) in &st.skipped_tensors {
        let optional = name.ends_with(".ffn.gate.bias_vl")
            || map_tensor(name).is_ok_and(|m| matches!(m.role, Role::Vision | Role::Mtp));
        if !optional {
            bail!(
                "{}: '{name}' is in shard '{shard}', which is not usable yet ({:?})",
                dir.display(),
                st.skipped.get(shard)
            );
        }
    }
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_core_names() {
        let r = map_linear("layers.7.ffn.experts.383.w2").unwrap();
        assert_eq!(
            r.role,
            Role::Routed {
                layer: 7,
                expert: 383,
                proj: ExpertProj::W2
            }
        );
        assert_eq!(r.canonical, "layers.7.ffn.experts.w2");
        let r = map_linear("layers.3.attn.wo_a.slice.5").unwrap();
        assert_eq!(
            r.role,
            Role::LayerDense {
                layer: 3,
                rule: TpRule::Col,
                group: Some(5)
            }
        );
        assert_eq!(r.canonical, "layers.3.attn.wo_a");
        assert_eq!(
            map_linear("layers.0.ffn.shared_experts.w3")
                .unwrap()
                .canonical,
            "layers.0.ffn.shared_experts.gate_up_proj"
        );
        assert_eq!(map_linear("head").unwrap().role, Role::Head);
        assert_eq!(
            map_raw("layers.2.hc_ffn_fn").unwrap().canonical,
            "layers.2.hc_ffn_fn.weight"
        );
        assert_eq!(
            map_raw("embed.weight").unwrap().canonical,
            "embed_tokens.weight"
        );
        assert_eq!(map_tensor("mtp.0.ffn.gate.bias").unwrap().role, Role::Mtp);
        assert!(map_linear("layers.1.attn.wfoo").is_err());
    }

    #[test]
    fn text_open_tolerates_missing_vision_shard_only() {
        use crate::st::tests::make_safetensors;
        let dir = std::env::temp_dir().join(format!("onecat-exl3-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let t = |n: &str| (n.to_string(), "F32", vec![2usize], vec![0u8; 8]);
        let native = [t("norm.weight"), t("layers.0.attn_norm.weight")];
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = native
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        std::fs::write(dir.join("native.safetensors"), make_safetensors(&refs)).unwrap();
        let mut wm = serde_json::Map::new();
        for (n, ..) in &native {
            wm.insert(n.clone(), serde_json::json!("native.safetensors"));
        }
        for n in [
            "vision.blocks.0.norm1.weight",
            "layers.0.ffn.gate.bias_vl",
            "mtp.0.norm.weight",
        ] {
            wm.insert(n.into(), serde_json::json!("vision.safetensors"));
        }
        let write_idx = |wm: &serde_json::Map<String, serde_json::Value>| {
            std::fs::write(
                dir.join("model.safetensors.index.json"),
                serde_json::to_vec(&serde_json::json!({ "weight_map": wm })).unwrap(),
            )
            .unwrap()
        };
        write_idx(&wm);
        let st = open_dsv41_text(&dir).unwrap();
        assert!(st.get("norm.weight").is_some());
        assert_eq!(st.skipped_tensors.len(), 3);
        // A text tensor in a missing shard is refused.
        wm.insert(
            "layers.0.ffn_norm.weight".into(),
            serde_json::json!("vision.safetensors"),
        );
        write_idx(&wm);
        assert!(open_dsv41_text(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
