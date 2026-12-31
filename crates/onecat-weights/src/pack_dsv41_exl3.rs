// SPDX-License-Identifier: Apache-2.0
// 1CatRT — "aux" `.1cw` pack of a DeepSeek-V4.1 EXL3 checkpoint (Mia-AiLab 1.55 bpw).
//
// An EXL3 checkpoint keeps every linear (attention, shared/routed experts, compressor, indexer,
// head) as an EXL3 trellis. Those are not packed: at load time the engine reads them straight from
// the checkpoint (`ONECAT_EXL3_DIR`; routed experts via `deepseek_v41/moe_exl3.rs`, dense linears
// dequantised to FP16 via `exl3_dense.rs` and converted by optb/dense's `DenseStore`).
// This pack holds only the raw (non-EXL3) tensors the engine resolves from its `WeightArena`,
// converted exactly like `pack_dsv41.rs` does for the official checkpoint:
//   stage 0  : embed_tokens.weight (BF16 -> FP16); with ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED=1 and
//              tp > 1 instead `embed_tokens.vp.weight`: each rank's vocab/tp rows + one zero row
//              (TP rows; the engine looks up remapped ids and sums the ranks with one FP16 all-reduce)
//   per layer: norms, hc_{attn,ffn}_{fn,base,scale}, ffn.gate.{weight,bias,bias_vl},
//              attn.compressor.norm.weight, attn.indexer.k_norm.weight            (replicated)
//              attn.attn_sink (FP32), attn.indexer.weights_proj.weight (FP16)       (TP rows)
//   last     : norm.weight
// Engram tensors (`layers.{1,14}.engram.*`) are skipped: they come from the Engram sidecar.
// The copied config.json gets the checkpoint's `original_quantization_config` (FP8) as its
// `quantization_config`, so the planner sees the official DeepSeek-V4.1 layout, plus
// `onecat_exl3_dir` pointing at the checkpoint.

use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use tracing::info;

use crate::auto_pack::PackSummary;
use crate::pack_dsv41::{Dsv41PackOptions, compute_stage_layer_range, resolve_pp_partition};
use crate::pack_dsv41_layers::{
    PreparedRepEntry, PreparedShardedEntry, emit_rep_bytes, emit_rep_fp16, finalize_and_verify,
    prepare_rep_fp16_entry, prepare_rep_fp32_entry, write_sharded_entries_parallel,
};
use crate::pack_qwen4_aux::row_slice_bytes;
use crate::st_reader::RawSafetensorsStore;
use crate::stream_writer::{
    StreamingOnecwWriter, bytes_to_f32_raw, bytes_to_fp16_raw, copy_support_files_with_compat,
};

/// Whether `config.json` of `model_dir` describes an EXL3 checkpoint.
pub fn is_exl3_checkpoint(root: &Value) -> bool {
    let text = root.get("text_config").unwrap_or(root);
    root.get("quantization_config")
        .or_else(|| text.get("quantization_config"))
        .and_then(|q| q.get("quant_method"))
        .and_then(Value::as_str)
        .is_some_and(|m| m.eq_ignore_ascii_case("exl3"))
}

fn rep_layer(store: &RawSafetensorsStore, l: usize) -> Result<Vec<PreparedRepEntry>> {
    let lp = format!("layers.{l}");
    let mut out = Vec::with_capacity(16);
    for suffix in [
        "attn_norm.weight",
        "ffn_norm.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
    ] {
        let k = format!("{lp}.{suffix}");
        out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
    }
    for hc in ["hc_attn", "hc_ffn"] {
        out.push(prepare_rep_fp16_entry(
            store,
            &format!("{lp}.{hc}_fn"),
            format!("{lp}.{hc}_fn.weight"),
        )?);
        let bk = format!("{lp}.{hc}_base");
        out.push(prepare_rep_fp32_entry(store, &bk, bk.clone())?);
        let sk = format!("{lp}.{hc}_scale");
        out.push(prepare_rep_fp32_entry(store, &sk, sk.clone())?);
    }
    for k in [
        format!("{lp}.attn.compressor.norm.weight"),
        format!("{lp}.attn.indexer.k_norm.weight"),
    ] {
        if store.has(&k) {
            out.push(prepare_rep_fp16_entry(store, &k, k.clone())?);
        }
    }
    let gk = format!("{lp}.ffn.gate.weight");
    out.push(prepare_rep_fp16_entry(store, &gk, gk.clone())?);
    let gbk = format!("{lp}.ffn.gate.bias");
    out.push(prepare_rep_fp32_entry(store, &gbk, gbk.clone())?);
    let gbk_vl = format!("{lp}.ffn.gate.bias_vl");
    if store.has(&gbk_vl) {
        out.push(prepare_rep_fp32_entry(store, &gbk_vl, gbk_vl.clone())?);
    }
    Ok(out)
}

/// Row-splits `key` over `tp` ranks, converting each slice to `dtype` ("fp32" or "fp16").
fn row_split(
    store: &RawSafetensorsStore,
    key: &str,
    tp: usize,
    dtype: &'static str,
) -> Result<PreparedShardedEntry> {
    let m = store
        .meta(key)
        .ok_or_else(|| anyhow::anyhow!("missing '{key}'"))?;
    if !m.shape[0].is_multiple_of(tp) {
        bail!("'{key}' dim0={} is not divisible by tp={tp}", m.shape[0]);
    }
    let c = m.shape[0] / tp;
    let raw = store.read_tensor(key)?;
    let eb = m.dtype.elem_bytes();
    let mut per_rank = Vec::with_capacity(tp);
    for r in 0..tp {
        let sl = row_slice_bytes(&raw, &m.shape, eb, r * c, c)?;
        per_rank.push(match dtype {
            "fp32" => bytes_to_f32_raw(m.dtype, sl)?,
            _ => bytes_to_fp16_raw(m.dtype, sl)?,
        });
    }
    let mut shape: Vec<i64> = m.shape.iter().map(|&d| d as i64).collect();
    shape[0] = c as i64;
    Ok(PreparedShardedEntry {
        name: key.to_string(),
        dtype,
        layout: "row_major",
        shape,
        per_rank,
    })
}

/// `embed_tokens.vp.weight`: rank r gets rows `[r*V/tp, (r+1)*V/tp)` of the embedding (FP16) plus
/// one zero row at index V/tp, the lookup target of every id another rank owns.
fn vocab_parallel_embed_entry(
    store: &RawSafetensorsStore,
    key: &str,
    tp: usize,
) -> Result<PreparedShardedEntry> {
    let mut e = row_split(store, key, tp, "fp16")?;
    let hidden = usize::try_from(e.shape[1])?;
    for b in &mut e.per_rank {
        b.resize(b.len() + hidden * 2, 0);
    }
    e.shape[0] += 1;
    e.name = "embed_tokens.vp.weight".to_string();
    Ok(e)
}

/// Rewrites `out_dir/config.json`: FP8 `original_quantization_config` as `quantization_config`,
/// plus `onecat_exl3_dir`.
fn rewrite_config(model_dir: &Path, out_dir: &Path) -> Result<()> {
    let p = out_dir.join("config.json");
    let mut root: Value = serde_json::from_str(&fs::read_to_string(&p)?)?;
    let take_orig = |v: &mut Value| -> bool {
        let Some(q) = v.get("quantization_config") else {
            return false;
        };
        let orig = q
            .get("original_quantization_config")
            .cloned()
            .unwrap_or_else(|| json!({"quant_method": "fp8", "weight_block_size": [128, 128]}));
        v["quantization_config"] = orig;
        true
    };
    if !take_orig(&mut root)
        && let Some(t) = root.get_mut("text_config")
    {
        take_orig(t);
    }
    root["onecat_exl3_dir"] = json!(model_dir.display().to_string());
    fs::write(&p, serde_json::to_vec_pretty(&root)?)?;
    Ok(())
}

/// Packs the raw tensors of one PP stage of an EXL3 DeepSeek-V4.1 checkpoint.
pub fn pack_deepseek_v41_exl3_aux_stage(
    model_dir: &Path,
    out_dir: &Path,
    opts: &Dsv41PackOptions,
) -> Result<PackSummary> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;
    let cfg_root: Value = serde_json::from_str(
        &fs::read_to_string(model_dir.join("config.json"))
            .with_context(|| format!("config.json in '{}'", model_dir.display()))?,
    )?;
    let text = cfg_root.get("text_config").unwrap_or(&cfg_root);
    let arch = cfg_root
        .get("architectures")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .unwrap_or("DeepseekV41ForCausalLM")
        .to_string();
    let num_layers = text
        .get("num_hidden_layers")
        .and_then(Value::as_u64)
        .unwrap_or(40) as usize;
    let tp = opts.tp_size;
    if !matches!(tp, 1 | 2 | 4 | 8) {
        bail!("DeepSeek-V4.1 EXL3 aux packer requires tp_size in {{1, 2, 4, 8}} (got {tp})");
    }
    let (pp, stage) = (opts.pp_size, opts.pp_stage);
    let pp_counts = resolve_pp_partition(num_layers, pp, opts.layer_split.as_deref())?;
    let (start_layer, end_layer) =
        compute_stage_layer_range(num_layers, pp, stage, opts.layer_split.as_deref())?;
    let (is_first, is_last) = (stage == 0, stage + 1 == pp);
    info!(
        model = %model_dir.display(), pp, tp, stage, start_layer, end_layer,
        "packing DeepSeek-V4.1 EXL3 aux stage (raw tensors only)"
    );
    // Every raw tensor the engine needs is in `native.safetensors` (Mia layout); opening it alone
    // avoids the vision-only shard (not downloaded) and the EXL3 shards.
    let native = model_dir.join("native.safetensors");
    let store = if native.is_file() {
        RawSafetensorsStore::open(&native)?
    } else {
        RawSafetensorsStore::open(model_dir)?
    };
    let mut writers: Vec<StreamingOnecwWriter> = (0..tp)
        .map(|r| {
            StreamingOnecwWriter::create(
                out_dir.join(format!("rank{r}.1cw")),
                r as u32,
                tp as u32,
                tp as u32,
                pp as u32,
                stage as u32,
                Some(start_layer),
                Some(end_layer),
                &arch,
                opts.dedup_replicated,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let vocab_parallel_embed = tp > 1
        && std::env::var("ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED").is_ok_and(|v| v.trim() == "1");
    if is_first && !vocab_parallel_embed {
        let ek = store
            .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing embed weight"))?;
        emit_rep_fp16(
            &mut writers,
            &store,
            &ek,
            "embed_tokens.weight",
            opts.checksum,
        )?;
    }
    if is_last {
        let nk = store
            .resolve_key(&["norm.weight", "model.norm.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing final norm.weight"))?;
        emit_rep_fp16(&mut writers, &store, &nk, "norm.weight", opts.checksum)?;
    }
    for l in start_layer..end_layer {
        for e in rep_layer(&store, l)? {
            emit_rep_bytes(
                &mut writers,
                &e.name,
                &e.bytes,
                e.dtype,
                e.layout,
                e.shape,
                opts.checksum,
            )?;
        }
    }
    for w in &mut writers {
        w.finish_replicated_phase()?;
    }
    if is_first && vocab_parallel_embed {
        let ek = store
            .resolve_key(&["embed.weight", "model.embed_tokens.weight"])
            .ok_or_else(|| anyhow::anyhow!("missing embed weight"))?;
        write_sharded_entries_parallel(
            &mut writers,
            &[vocab_parallel_embed_entry(&store, &ek, tp)?],
            opts.checksum,
        )?;
        info!(tp, "packed vocab-parallel embedding embed_tokens.vp.weight");
    }
    for l in start_layer..end_layer {
        let lp = format!("layers.{l}");
        let mut entries = vec![row_split(
            &store,
            &format!("{lp}.attn.attn_sink"),
            tp,
            "fp32",
        )?];
        let wp = format!("{lp}.attn.indexer.weights_proj.weight");
        if store.has(&wp) {
            entries.push(row_split(&store, &wp, tp, "fp16")?);
        }
        write_sharded_entries_parallel(&mut writers, &entries, opts.checksum)?;
    }

    let stats = finalize_and_verify(writers, opts.skip_verify)?;
    let copied = copy_support_files_with_compat(model_dir, out_dir)?;
    rewrite_config(model_dir, out_dir)?;
    let total_disk: u64 = stats.iter().map(|s| s.file_bytes).sum();
    let arena_bytes = stats.first().map_or(0, |s| s.arena_bytes);
    let replicated_bytes = stats.first().map_or(0, |s| s.replicated_bytes);
    let elapsed_s = t0.elapsed().as_secs_f64();
    fs::write(
        out_dir.join("stage_info.json"),
        serde_json::to_vec_pretty(&json!({
            "model_arch": arch,
            "model_dir": model_dir.display().to_string(),
            "exl3_aux": true,
            "pp_size": pp,
            "tp_size": tp,
            "pp_stage": stage,
            "pp_partition": pp_counts,
            "start_layer": start_layer,
            "end_layer": end_layer,
            "total_disk_bytes": total_disk,
            "pack_elapsed_s": (elapsed_s * 1000.0).round() / 1000.0,
            "copied_files": copied,
        }))?,
    )?;
    Ok(PackSummary {
        out_dir: out_dir.to_path_buf(),
        model_arch: arch,
        tp_size: tp,
        pp_size: pp,
        total_disk_bytes: total_disk,
        arena_bytes,
        replicated_bytes,
        elapsed_s,
        has_mtp: false,
        has_dflash2: false,
    })
}
