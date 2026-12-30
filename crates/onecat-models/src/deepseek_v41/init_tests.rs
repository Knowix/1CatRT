// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — CPU-only DeepSeek-V4.1 rank init tests for supported and unsupported TP packs.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use onecat_ops::{DeviceInfo, Session};
use onecat_plan::{EngineConfig, ModelConfig, SM70ExecutionPlan};
use onecat_weights::{
    LoadOptions, ONECW_HEADER_BYTES, ONECW_MAGIC, ONECW_VERSION, OnecwHeader, OnecwManifest,
    OnecwTensorMeta, WeightArena,
};
use serde_json::json;

use crate::build_model_runner;

use super::{DeepseekV41Rank, PipelineStageConfig};

const HIDDEN: i64 = 5120;
const QUERY_HEADS: i64 = 64;
const HEAD_DIM: i64 = 512;
/// First layer of the packs: 2 has no Engram sidecar, which would need host files.
const LAYER: usize = 2;

struct TmpDir(PathBuf);

impl TmpDir {
    fn new() -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "onecat_dsv41_init_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for TmpDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Writes a `.1cw` pack whose ranks hold the shapes of a `tp`-way DeepSeek-V4.1 split but no
/// weight bytes: the arena is 0 bytes, so loading it needs no VRAM.
fn write_shape_only_pack(dir: &Path, tp: usize) {
    let n = tp as i64;
    let lp = format!("layers.{LAYER}");
    let tensors: Vec<OnecwTensorMeta> = [
        ("attn_norm.weight", vec![HIDDEN]),
        ("attn.wq_a.weight", vec![1536, HIDDEN]),
        ("attn.wq_b.weight", vec![QUERY_HEADS * HEAD_DIM / n, 1536]),
        ("attn.wkv.weight", vec![HEAD_DIM, HIDDEN]),
        ("attn.wo_a.weight", vec![8192 / n, 4096]),
        ("hc_attn_fn.weight", vec![24, 4 * HIDDEN]),
        ("ffn.gate.weight", vec![384, HIDDEN]),
        (
            "ffn.shared_experts.down_proj.weight",
            vec![HIDDEN, 1536 / n],
        ),
        (
            "ffn.experts.w13.weight",
            vec![384, 2 * 1536 / n, HIDDEN / 2],
        ),
    ]
    .into_iter()
    .map(|(name, shape)| OnecwTensorMeta {
        name: format!("{lp}.{name}"),
        offset: 0,
        nbytes: 0,
        dtype: "fp16".to_string(),
        layout: "row_major".to_string(),
        shape,
        replicated: false,
        fnv64: 0,
        global_scale: 1.0,
    })
    .collect();
    for rank in 0..tp as u32 {
        let manifest = serde_json::to_vec(&OnecwManifest {
            format: "1cw".to_string(),
            model_arch: "deepseek_v41".to_string(),
            rank,
            world_size: tp as u32,
            tp_size: tp as u32,
            pp_size: 1,
            arena_bytes: 0,
            replicated_bytes: 0,
            file_data_offset_in_arena: 0,
            data_bytes: 0,
            tensors: tensors.clone(),
        })
        .unwrap();
        let header = OnecwHeader {
            magic: ONECW_MAGIC,
            version: ONECW_VERSION,
            header_bytes: ONECW_HEADER_BYTES,
            manifest_offset: u64::from(ONECW_HEADER_BYTES),
            manifest_bytes: manifest.len() as u64,
            data_offset: 4096,
            data_bytes: 0,
            manifest_fnv64: 0,
            rank,
            world_size: tp as u32,
            tp_size: tp as u32,
            pp_size: 1,
            flags: 0,
            reserved: 0,
        };
        let mut file = header.to_bytes().to_vec();
        file.extend_from_slice(&manifest);
        file.resize(file.len().next_multiple_of(4096), 0);
        fs::write(WeightArena::rank_file_path(dir, rank as usize), file).unwrap();
    }
}

fn dsv41_plan(tp: usize) -> (ModelConfig, SM70ExecutionPlan) {
    let model = ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": HIDDEN,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": QUERY_HEADS,
        "num_key_value_heads": QUERY_HEADS,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap();
    // Enough planned VRAM that the head count is the only thing wrong with a non-TP4 split.
    let hw: Vec<DeviceInfo> = (0..tp as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 1 << 40,
            free_vram_bytes: 1 << 40,
            nvlink_peers_mask: ((1u32 << tp) - 1) & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect();
    let cfg = EngineConfig {
        tp_size: tp,
        ..EngineConfig::default()
    };
    let plan = SM70ExecutionPlan::resolve(&cfg, &hw, &model).unwrap();
    (model, plan)
}

/// Loads rank 0 of a `tp`-way pack through the real loader and rank init, as a single-node
/// engine (`pp_stage: None`) or a PP stage does, and returns the init error.
fn rank_init_error(tp: usize, pp_stage: Option<usize>) -> String {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let dir = TmpDir::new();
        write_shape_only_pack(&dir.0, tp);
        WeightArena::validate_pack(&dir.0, tp, 1, 0).unwrap();
        let (model, plan) = dsv41_plan(tp);
        let sess = Session::detached();
        let arena =
            WeightArena::load_rank(&sess, None, &dir.0, 0, tp, &LoadOptions::default()).unwrap();
        let err = match pp_stage {
            None => build_model_runner(&sess, arena, &model, &plan, 0).err(),
            Some(pp_stage) => {
                let pp_cfg = PipelineStageConfig {
                    pp_recv_comm: None,
                    pp_send_comm: None,
                    pp_recv_peer: 0,
                    pp_send_peer: 1,
                    pp_stage,
                    pp_size: 2,
                };
                DeepseekV41Rank::new_with_pp(&sess, arena, &model, &plan, 0, Some(pp_cfg)).err()
            }
        };
        let _ = tx.send(err.map(|e| format!("{e:#}")));
    });
    rx.recv_timeout(Duration::from_secs(30))
        .expect("rank init hung or panicked")
        .expect("rank init must not succeed without a GPU")
}

#[test]
fn rank_init_rejects_non_tp4_packs_naming_tp4() {
    for (tp, heads) in [(1, 64), (2, 32), (8, 8)] {
        for pp_stage in [None, Some(0), Some(1)] {
            let err = rank_init_error(tp, pp_stage);
            assert!(
                err.contains(&format!("{heads} local query heads at tp={tp}"))
                    && err.contains("runs only at TP4"),
                "tp={tp} pp_stage={pp_stage:?}: {err}"
            );
        }
    }
}

/// A TP4 pack must get past the head check. It then stops at the first tensor this shape-only
/// pack leaves out.
#[test]
fn rank_init_accepts_tp4_head_count() {
    for pp_stage in [None, Some(0), Some(1)] {
        let err = rank_init_error(4, pp_stage);
        assert!(
            err.contains("missing tensor") && !err.contains("TP4"),
            "pp_stage={pp_stage:?}: {err}"
        );
    }
}
