// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Planner tests for `--kv-codec` / `--hicache-gb` on a fixed-layout family.

use onecat_ops::DeviceInfo;
use serde_json::json;

use super::SM70ExecutionPlan;
use crate::{EngineConfig, KvCodecKind, LatentFormat, ModelConfig};

const GIB: u64 = 1024 * 1024 * 1024;

fn full_mesh_v100s(n: usize) -> Vec<DeviceInfo> {
    let all_bits = (1u32 << n) - 1;
    (0..n as i32)
        .map(|id| DeviceInfo {
            device_id: id,
            sm_major: 7,
            sm_minor: 0,
            sm_count: 80,
            sm_clock_mhz: 1530,
            mem_clock_mhz: 877,
            total_vram_bytes: 32 * GIB,
            free_vram_bytes: 31 * GIB,
            nvlink_peers_mask: all_bits & !(1u32 << id),
            ecc_uncorrected: 0,
            name: "Tesla V100-SXM2-32GB".to_string(),
        })
        .collect()
}

fn deepseek_v41_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "mxfp4", "scale_fmt": "ue8m0"},
        "vocab_size": 129280,
        "hidden_size": 5120,
        "intermediate_size": 12288,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 64,
        "head_dim": 192,
        "n_routed_experts": 384,
        "num_experts_per_tok": 8,
        "moe_intermediate_size": 1536,
        "shared_expert_intermediate_size": 1536
    }))
    .unwrap()
}

fn qwen4_moe_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
        "text_config": {
            "model_type": "qwen4_moe_text",
            "vocab_size": 248320,
            "hidden_size": 2048,
            "intermediate_size": 4096,
            "num_hidden_layers": 40,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "full_attention_interval": 4,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512
        }
    }))
    .unwrap()
}

fn qwen25_fp16_cfg() -> ModelConfig {
    ModelConfig::from_json_value(&json!({
        "architectures": ["Qwen2ForCausalLM"],
        "model_type": "qwen2",
        "vocab_size": 152064,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "head_dim": 128,
        "max_position_embeddings": 32768,
        "tie_word_embeddings": false
    }))
    .unwrap()
}

fn dsv41_plan(cfg: &EngineConfig) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve(cfg, &full_mesh_v100s(4), &deepseek_v41_cfg())
}

fn dsv41_pp4_tp4_cfg() -> EngineConfig {
    EngineConfig {
        tp_size: 4,
        pp_size: 4,
        ..EngineConfig::default()
    }
}

#[test]
fn dsv41_reports_the_fixed_int8_kv_codec_and_rejects_other_codecs() {
    // The CLI default `fp16` is a no-op here: the plan reports the INT8 layout the rank stores.
    let default_plan = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    assert_eq!(default_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(default_plan.kernels.kv_codec, "int8_per_token_head");
    assert_eq!(
        default_plan.kernels.attention,
        "flash_v100_mla_dcp_int8_sm70"
    );
    let manifest = default_plan.manifest_string();
    let kv_line = manifest
        .lines()
        .find(|l| l.contains("[7] KV Codec"))
        .expect("[7] KV Codec line must be present");
    assert!(
        kv_line.contains("[7] KV Codec   : int8_per_token_head"),
        "got: {kv_line}"
    );
    let plan_json = serde_json::to_value(&default_plan).unwrap();
    assert_eq!(plan_json["kv_codec"], "int8_per_token_head");

    // `--kv-codec int8` matches the fixed layout, so it changes nothing.
    let int8_plan = dsv41_plan(&EngineConfig {
        kv_codec: KvCodecKind::Int8PerTokenHead,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();
    assert_eq!(int8_plan.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(
        int8_plan.vram.num_kv_blocks,
        default_plan.vram.num_kv_blocks
    );

    // Any other codec used to be accepted and silently ignored.
    for codec in [KvCodecKind::Fp8E4m3, KvCodecKind::Nvfp4Planar] {
        let err = dsv41_plan(&EngineConfig {
            kv_codec: codec,
            ..dsv41_pp4_tp4_cfg()
        })
        .expect_err("a codec the family cannot store must be rejected");
        assert!(
            err.to_string().contains(&format!(
                "deepseek_v41 stores a fixed int8_per_token_head KV cache, so it does not support --kv-codec {}",
                codec.as_str()
            )),
            "got: {err:#}"
        );
    }

    // A family with a selectable codec keeps echoing the request.
    let q4_int8 = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_int8.kv_codec, KvCodecKind::Int8PerTokenHead);
    assert_eq!(q4_int8.kernels.kv_codec, "int8_per_token_head");
}

#[test]
fn dsv41_pipeline_split_drops_the_hicache_budget_and_reports_zero() {
    let plain = dsv41_plan(&dsv41_pp4_tp4_cfg()).unwrap();
    let with_hicache = dsv41_plan(&EngineConfig {
        hicache_cpu_gb: 64.0,
        ..dsv41_pp4_tp4_cfg()
    })
    .unwrap();

    // The stages of a pipeline split hold different layouts, so no rank allocates an L2 slab.
    assert_eq!(with_hicache.hicache_cpu_gb, 0.0);
    assert_eq!(with_hicache.vram.num_kv_blocks, plain.vram.num_kv_blocks);
    assert_eq!(with_hicache.vram.kv_cache_bytes, plain.vram.kv_cache_bytes);
    assert_eq!(
        with_hicache.vram.activation_workspace_bytes,
        plain.vram.activation_workspace_bytes
    );
    assert_eq!(
        with_hicache.vram.gdn_state_bytes,
        plain.vram.gdn_state_bytes
    );
    assert_eq!(
        serde_json::to_value(&with_hicache).unwrap()["hicache_cpu_gb"],
        0.0
    );

    // A family with a host offload path keeps the requested budget untouched.
    let q4_hicache = SM70ExecutionPlan::resolve(
        &EngineConfig {
            tp_size: 4,
            hicache_cpu_gb: 64.0,
            ..EngineConfig::default()
        },
        &full_mesh_v100s(4),
        &qwen4_moe_cfg(),
    )
    .unwrap();
    assert_eq!(q4_hicache.hicache_cpu_gb, 64.0);
}

#[test]
fn max_context_error_only_suggests_a_kv_codec_switch_while_fp16() {
    // A fixed INT8 family cannot gain capacity from `--kv-codec int8`.
    let err = dsv41_plan(&EngineConfig {
        max_context: 100_000_000,
        strict_plan: true,
        ..dsv41_pp4_tp4_cfg()
    })
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        err.contains("requested max_context=100000000"),
        "got: {err}"
    );
    assert!(!err.contains("switch --kv-codec int8"), "got: {err}");

    // An FP16 family still gets the hint, and it is real advice: the same request fits once INT8.
    let hw2 = full_mesh_v100s(2);
    let million = EngineConfig {
        tp_size: 2,
        max_context: 1_048_576,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let fp16_err = SM70ExecutionPlan::resolve(&million, &hw2, &qwen25_fp16_cfg())
        .expect_err("a 1M FP16 context must exceed the hard ceiling")
        .to_string();
    assert!(
        fp16_err.contains("requested max_context=1048576"),
        "got: {fp16_err}"
    );
    assert!(
        fp16_err.contains("switch --kv-codec int8"),
        "got: {fp16_err}"
    );
    assert!(
        SM70ExecutionPlan::resolve(
            &EngineConfig {
                kv_codec: KvCodecKind::Int8PerTokenHead,
                ..million
            },
            &hw2,
            &qwen25_fp16_cfg(),
        )
        .is_ok()
    );

    // A family that already stores INT8 cannot gain from the hint, so it is left out.
    let impossible = EngineConfig {
        tp_size: 2,
        max_context: 100_000_000,
        strict_plan: true,
        ..EngineConfig::default()
    };
    let int8_err = SM70ExecutionPlan::resolve(
        &EngineConfig {
            kv_codec: KvCodecKind::Int8PerTokenHead,
            ..impossible
        },
        &hw2,
        &qwen25_fp16_cfg(),
    )
    .expect_err("an impossible max_context must be rejected")
    .to_string();
    assert!(
        int8_err.contains("requested max_context=100000000"),
        "got: {int8_err}"
    );
    assert!(
        !int8_err.contains("switch --kv-codec int8"),
        "got: {int8_err}"
    );
}

/// The plan of the DeepSeek-V4.1 test model with the packed-KV switches given.
fn dsv41_kv_plan(
    cfg: &EngineConfig,
    dcp: bool,
    latent: LatentFormat,
    key_fp4: bool,
) -> anyhow::Result<SM70ExecutionPlan> {
    SM70ExecutionPlan::resolve_with_kv_format(
        cfg,
        &full_mesh_v100s(cfg.tp_size),
        &deepseek_v41_cfg(),
        dcp,
        crate::SchedulerPolicyConfig::default(),
        crate::Dsv41KvFormat { latent, key_fp4 },
    )
}

/// Issue #89: the packed format changes the block bytes and the manifest, at every TP and DCP width.
#[test]
fn dsv41_packed_kv_scales_the_block_bytes_and_is_named_in_the_plan() {
    let mut planned = Vec::new();
    for (tp_size, pp_size) in [(2usize, 1usize), (4, 1), (4, 4), (8, 1), (8, 4)] {
        for dcp in [false, true] {
            let cfg = EngineConfig {
                tp_size,
                pp_size,
                ..EngineConfig::default()
            };
            let plan = |l, k| dsv41_kv_plan(&cfg, dcp, l, k);
            let Ok(int8) = plan(LatentFormat::Int8, false) else {
                continue; // the model does not fit this mesh, whatever the KV format
            };
            let (latent, both) = (
                plan(LatentFormat::Fp4, false).unwrap(),
                plan(LatentFormat::Fp4, true).unwrap(),
            );
            let mixed = plan(LatentFormat::Fp4RopeInt8, false).unwrap();
            let mixed_both = plan(LatentFormat::Fp4RopeInt8, true).unwrap();
            let rows = if pp_size >= 4 { 16 } else { 40 };
            let bytes = |row: u64| (rows * row).div_ceil(int8.dcp_size as u64);
            assert_eq!(int8.vram.kv_block_bytes, bytes(680));
            assert_eq!(latent.vram.kv_block_bytes, bytes(424));
            assert_eq!(both.vram.kv_block_bytes, bytes(356));
            assert_eq!(mixed.vram.kv_block_bytes, bytes(456));
            assert_eq!(mixed_both.vram.kv_block_bytes, bytes(388));
            assert!(mixed.vram.num_kv_blocks > int8.vram.num_kv_blocks);
            assert!(mixed.vram.num_kv_blocks < latent.vram.num_kv_blocks);
            assert!(latent.vram.num_kv_blocks > int8.vram.num_kv_blocks);
            assert!(both.vram.num_kv_blocks > latent.vram.num_kv_blocks);
            assert_eq!(latent.kernels.attention, "flash_v100_mla_dcp_fp4_sm70");
            assert_eq!(
                mixed.kernels.attention,
                "flash_v100_mla_dcp_fp4_rope_int8_sm70"
            );
            assert!(
                both.manifest_string()
                    .contains("fp4_e4m3_g16 + fp4_e8m0_g32 index")
            );
            // Off: not even the JSON of the plan changes.
            let json = serde_json::to_value(&int8).unwrap();
            assert!(json.get("dsv41_kv").is_none());
            planned.push((tp_size, int8.dcp_size));
        }
    }
    assert!(
        planned.contains(&(4, 1)) && planned.contains(&(4, 4)),
        "{planned:?}"
    );
}

/// `--max-context 786432 --max-concurrency 4`, and any other slot count: accepted when the ranks report a pool of
/// one full context, refused one block below.
#[test]
fn dsv41_786k_context_needs_a_pool_of_one_full_chat_for_any_slot_count() {
    const CTX: usize = 786_432;
    let latents = [LatentFormat::Fp4, LatentFormat::Fp4RopeInt8];
    for (slots, latent) in [1usize, 2, 4, 8]
        .into_iter()
        .flat_map(|s| latents.map(|l| (s, l)))
    {
        let cfg = EngineConfig {
            max_concurrency: slots,
            max_context: CTX,
            ..dsv41_pp4_tp4_cfg()
        };
        let mut plan = dsv41_kv_plan(&cfg, true, latent, true).unwrap();
        assert_eq!((plan.max_concurrency, plan.max_context), (slots, CTX));
        let blocks = CTX / plan.block_size;
        plan.reconcile_context(&cfg, blocks).unwrap();
        assert_eq!(plan.max_context, CTX);
        let err = plan
            .reconcile_context(&cfg, blocks - 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("max_context=786432"), "{err}");
    }
}
