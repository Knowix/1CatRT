// SPDX-License-Identifier: Apache-2.0
// 1CatRT — dry run of a DeepSeek-V4.1 EXL3 (Mia) PP x TP load: reads only metadata (safetensors
// headers + index + config), touches no GPU, and prints the per-GPU allocation plan and the host
// RAM plan. Weight bytes are exact (headers); runtime buffers are formulas (THEORETICAL).
//
//   dsv41_exl3_plan --exl3-dir /srv/models/.../mia-exl3 [--headers-dir DIR] [--layer-split 20,20]
//                   [--tp 2] [--split inter|inter-blocks|ep] [--dense fp8|int8|fp16] [--engram-cache-bits 24]
//   TP4 (no PP): --layer-split 40 --tp 4 (split defaults to ep above TP2)
//                   [--max-context 262144] [--max-step-tokens 2048] [--slots 8]
//
// `--headers-dir` (headers/<shard>.json + sizes.tsv + model.safetensors.index.json, as fetched by
// m3's fetch_headers.py) plans from metadata while the download is still running; the real
// `--exl3-dir` is then only checked for completeness.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::dense::{DENSE_CHUNK_ELEMS, dense_chunks, job_cols};
use onecat_exl3::exl3::collect_linears;
use onecat_exl3::expert_pack::{RankSlice, plan_layer};
use onecat_exl3::plan::{
    DenseMode, ExpertSplit, Topology, dense_jobs, layer_experts, place_experts_lpt,
    rank_weight_bytes, whole_bytes,
};
use onecat_exl3::st::ShardedSafetensors;
use serde_json::Value;

const GIB: f64 = (1u64 << 30) as f64;
const MIB: u64 = 1 << 20;

struct Args {
    exl3_dir: PathBuf,
    headers_dir: Option<PathBuf>,
    layer_split: Vec<usize>,
    tp: usize,
    split: ExpertSplit,
    dense: DenseMode,
    engram_cache_bits: u32,
    max_context: u64,
    max_step_tokens: u64,
    /// `ONECAT_DSV41_KV_HEADROOM_MIB` of the run (KV + prefix rings get free - headroom).
    headroom_mib: u64,
    /// `cudaMemGetInfo` total of one card (V100-PCIE-32GB: 31.73 GiB in the engine's plan line).
    cuda_total_mib: u64,
    /// CUDA context + cuBLAS/cuBLASLt handles (THEORETICAL until the VRAM trace measures it).
    ctx_mib: u64,
    /// `ONECAT_DSV41_LMHEAD_COPIES`: all | int8 | none.
    lmhead_copies: String,
    /// `ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED=1` pack.
    vocab_parallel_embed: bool,
}

fn parse_args() -> Result<Args> {
    let mut kv: BTreeMap<String, String> = BTreeMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let key = k
            .strip_prefix("--")
            .with_context(|| format!("unexpected argument '{k}'"))?
            .to_string();
        let v = it
            .next()
            .with_context(|| format!("--{key} needs a value"))?;
        kv.insert(key, v);
    }
    let get = |k: &str, d: &str| kv.get(k).cloned().unwrap_or_else(|| d.to_string());
    let dense = match get("dense", "fp8").as_str() {
        "int8" => DenseMode::Int8Qpn8,
        "fp8" => DenseMode::Fp8Block32,
        "fp16" => DenseMode::Fp16,
        other => bail!("--dense {other}: expected int8|fp8|fp16"),
    };
    let tp: usize = get("tp", "2").parse()?;
    let split = match kv.get("split").map(String::as_str) {
        Some("inter") => ExpertSplit::Inter,
        Some("ep") => ExpertSplit::ExpertParallel,
        Some("inter-blocks") => ExpertSplit::InterBlocks,
        None if tp <= 2 => ExpertSplit::Inter,
        None => ExpertSplit::ExpertParallel,
        Some(other) => bail!("--split {other}: expected inter|inter-blocks|ep"),
    };
    Ok(Args {
        split,
        exl3_dir: PathBuf::from(kv.get("exl3-dir").context("--exl3-dir is required")?),
        headers_dir: kv.get("headers-dir").map(PathBuf::from),
        layer_split: get("layer-split", "20,20")
            .split(',')
            .map(|s| s.trim().parse::<usize>())
            .collect::<std::result::Result<_, _>>()?,
        tp,
        dense,
        engram_cache_bits: get("engram-cache-bits", "24").parse()?,
        max_context: get("max-context", "262144").parse()?,
        max_step_tokens: get("max-step-tokens", "2048").parse()?,
        headroom_mib: get("headroom-mib", "2304").parse()?,
        cuda_total_mib: get("cuda-total-mib", "32494").parse()?,
        ctx_mib: get("ctx-mib", "400").parse()?,
        lmhead_copies: match get("lmhead-copies", "all").as_str() {
            v @ ("all" | "int8" | "none") => v.to_string(),
            other => bail!("--lmhead-copies {other}: expected all|int8|none"),
        },
        vocab_parallel_embed: get("vocab-parallel-embed", "0") == "1",
    })
}

fn open_headers(dir: &Path) -> Result<ShardedSafetensors> {
    let sizes: BTreeMap<String, u64> = std::fs::read_to_string(dir.join("sizes.tsv"))?
        .lines()
        .filter_map(|l| {
            let (a, b) = l.split_once(char::is_whitespace)?;
            Some((a.to_string(), b.trim().parse().ok()?))
        })
        .collect();
    let mut dumps = Vec::new();
    for e in std::fs::read_dir(dir.join("headers"))? {
        let p = e?.path();
        let shard = p
            .file_name()
            .and_then(|n| n.to_str())
            .context("header file name")?
            .trim_end_matches(".json")
            .to_string();
        let len = *sizes
            .get(&shard)
            .with_context(|| format!("{shard} missing from sizes.tsv"))?;
        dumps.push((shard, std::fs::read(&p)?, len));
    }
    let idx = std::fs::read(dir.join("model.safetensors.index.json"))?;
    ShardedSafetensors::from_header_dumps(dir, dumps, Some(&idx))
}

/// Compressed-KV bytes per context token of the stage holding `layers` (INT8, 680 B per
/// compressed row; only KV-source layers own caches, a stage starting inside a source's range
/// imports that source). Mirrors m3's vram_plan.py / 1CatRT init.rs sizing.
fn kv_per_token(cfg: &Value, layers: &std::ops::Range<usize>) -> f64 {
    let ids = |k: &str| -> Vec<usize> {
        cfg[k]
            .as_array()
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_u64())
                    .map(|v| v as usize)
                    .collect()
            })
            .unwrap_or_default()
    };
    let src = ids("kv_source_layer_ids");
    let ratios = ids("compress_ratios");
    let mut own: Vec<usize> = src.iter().copied().filter(|l| layers.contains(l)).collect();
    let s0 = layers.start;
    if s0 > 0
        && ratios.get(s0).copied().unwrap_or(0) > 0
        && !src.contains(&s0)
        && let Some(&imp) = src.iter().filter(|&&x| x <= s0).max()
    {
        own.push(imp);
    }
    own.iter()
        .map(|&l| 680.0 / ratios.get(l).copied().unwrap_or(1).max(1) as f64)
        .sum()
}

/// Activations + workspaces at `tok` step tokens (vram_plan.py `act_bytes`).
/// Step buffers `deepseek_v41/init.rs` allocates between the weights and KV sizing (TP `tp`,
/// `tok` = max step tokens, 1 active sequence, 16K-32K context), from the code (optb/integ
/// GATE 2 follow-up; the previous formula missed the indexer, DCP, Engram and RoPE buffers,
/// ~210 MiB at 512 tokens). The MoE workspace has a 160 MiB floor; the indexer score buffer a
/// 32M-element FP16 floor.
fn act_bytes(tok: u64, tp: u64) -> u64 {
    let (h, ql, qflat, top, sh) = (5120u64, 1280u64, 64 * 512 / tp, 6u64, 2304 / tp);
    let (wo, idx_heads, rows) = (8 / tp * 1024, 32 / tp, 240u64.min(tok));
    let c2 = 18u64; // ratio-2 KV-source layers with a C2 partial state
    let mut b = tok * 4 * h * 4 // mHC residual stream (FP32, 4 streams)
        + tok * (16 * 3 + 64) + tok.max(1) * 4 * 160 // HC pre/post/comb/mixes (upper bound)
        + tok * h * (2 + 2 + 4) // block in / out FP16 / out FP32
        + tok * (ql + qflat + 2 * 512) * 2 // q latent, q full, kv + comp latent
        + 2 * tok * 512 * 4 // C2 kv / score FP32
        + c2 * (80 * 2 * 512 * 4 + 2 * 6 * 2 * 512 * 4) // C2 verify + slot histories
        + tok * (qflat + wo) * 2; // attention out, o_mid
    let idx_qw = idx_heads * 128 * 2 + idx_heads * 4;
    b += tok * (idx_qw + 128 * 2 + idx_heads * 4) + tp * rows * (idx_qw + idx_heads * 4) // indexer q/k/w + AG
        + (32 << 20) * 2 + (4 << 20) * 2 // indexer scores + block max (floors)
        + rows * 2048 * 8 * (1 + tp) // top-k pairs local + AG
        + tok * (512 + 2048) * 4; // top-k ids + candidate blocks
    let o_slice = rows * (64 / tp) * 512 * 2;
    b += tp * o_slice + 2 * tp * (o_slice + rows * (64 / tp) * 4); // DCP Q AG + O/LSE send/recv
    b += (tok * 4).max(512) * 384 + tok * top * 8 + tok * h * 4 + tok * sh * 3 * 2 + tok * h * 2; // MoE
    b += tok * 6144 * 2
        + tok * (5 * h / tp) * 2
        + tp * 256.min(tok) * (5 * h / tp) * 2
        + 2 * tok * 24 * 264; // Engram
    b += 2 * 16384 * 64 * 4; // RoPE caches
    b += 80 * (129_280 / tp) * 4 + 129_280 * 8; // lm_head logits buffers (approx.)
    b +=
        (160 * MIB).max((tok * top * (sh + h.max(2 * sh)) * 2 + 8 * MIB).min(320 * MIB)) + 16 * MIB;
    b += 2 * (40 * 144 * 512 * 2 + c2 * 2 * 512 * 4); // active state rings (2 slots)
    b
}

/// Applies the GATE 2 follow-up memory switches to one rank's weight bytes.
fn apply_savers(a: &Args, b: &mut onecat_exl3::plan::RankBytes) {
    let vocab_local = b.head / (5120 * 2);
    match a.lmhead_copies.as_str() {
        "none" => b.head_copies = 0,
        // keep the INT8 copy + its g128 scales, drop INT4 + g64 scales (plan::lm_head_copy_bytes)
        "int8" => b.head_copies = b.head_copies.min(vocab_local * 5120 + 40 * vocab_local * 2),
        _ => {}
    }
    if a.vocab_parallel_embed && a.tp > 1 && b.embed > 0 {
        let row = 5120 * 2;
        b.embed = (b.embed / row / a.tp as u64 + 1) * row + 129_280 * 4; // rows + zero row + id map
    }
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let cfg_root: Value = serde_json::from_str(
        &std::fs::read_to_string(a.exl3_dir.join("config.json"))
            .or_else(|_| {
                a.headers_dir
                    .as_ref()
                    .map(|d| std::fs::read_to_string(d.join("config.json")))
                    .unwrap_or_else(|| Err(std::io::Error::other("no config.json")))
            })
            .context("config.json")?,
    )?;
    let cfg = cfg_root.get("text_config").unwrap_or(&cfg_root).clone();
    let num_experts = cfg["n_routed_experts"].as_u64().unwrap_or(384) as usize;
    let engram_layers: Vec<usize> = cfg["engram_layer_ids"]
        .as_array()
        .map(|v| {
            v.iter()
                .filter_map(|x| x.as_u64())
                .map(|x| x as usize)
                .collect()
        })
        .unwrap_or_default();

    println!("# DeepSeek-V4.1 EXL3 dry run (no GPU touched)");
    // Real checkpoint state.
    match ShardedSafetensors::open_partial(&a.exl3_dir) {
        Ok(real) => {
            println!(
                "checkpoint {}: {} shards complete, {} not usable yet",
                a.exl3_dir.display(),
                real.shards.len(),
                real.skipped.len()
            );
            for (n, why) in real.skipped.iter().take(8) {
                println!("  not usable: {n} {why:?}");
            }
        }
        Err(e) => println!("checkpoint {}: cannot open ({e:#})", a.exl3_dir.display()),
    }
    let st = match &a.headers_dir {
        Some(d) => open_headers(d)?,
        None => onecat_exl3::dsv41::open_dsv41_text(&a.exl3_dir)
            .context("checkpoint incomplete: pass --headers-dir to plan from metadata")?,
    };
    println!(
        "metadata: {} shards, {} tensors, {} B",
        st.shards.len(),
        st.tensors.len(),
        st.total_tensor_bytes()
    );
    let lins = collect_linears(&st)?;
    let topo = Topology::new(&a.layer_split, a.tp, a.split)?;
    ensure!(
        topo.num_layers == cfg["num_hidden_layers"].as_u64().unwrap_or(40) as usize,
        "--layer-split must cover every layer"
    );
    let rb = rank_weight_bytes(&st, &topo, a.dense, num_experts)?;

    println!(
        "\n## Per GPU (GiB; dense={:?}; experts {:?}; weights exact from headers, runtime THEORETICAL)",
        a.dense, a.split
    );
    println!(
        "lm_head copies: {}; vocab-parallel embedding: {}; KV headroom {} MiB of {} MiB (cudaMemGetInfo total); CUDA ctx {} MiB (THEORETICAL)",
        a.lmhead_copies, a.vocab_parallel_embed, a.headroom_mib, a.cuda_total_mib, a.ctx_mib
    );
    println!(
        "| GPU | stage | layers | routed+tables | dense | engram wkv | raw | embed | lm_head | head copies | **weights** | act+ws | CUDA ctx | **pre-KV** | free at KV sizing | **above headroom** | KV needed ({} tok, DCP) |",
        a.max_context
    );
    println!("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|");
    for (si, stg) in topo.stages.iter().enumerate() {
        // The compressed KV is sharded over the DCP group (= TP group here) by tokens.
        let kv = kv_per_token(&cfg, &stg.layers) * a.max_context as f64 / a.tp as f64;
        let act = act_bytes(a.max_step_tokens, a.tp as u64) as f64;
        let ctx = (a.ctx_mib * MIB) as f64;
        for (r, b) in rb[si].iter().enumerate() {
            let mut b = b.clone();
            apply_savers(&a, &mut b);
            let w = b.total() as f64;
            let pre = w + act + ctx;
            let free = (a.cuda_total_mib * MIB) as f64 - pre;
            let above = free - (a.headroom_mib * MIB) as f64;
            println!(
                "| {} | {si} | {}-{} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} | **{:.2}** | {:.2} | {:.2} | **{:.2}** | {:.2} | **{:+.2}** | {:.2} |",
                stg.gpus[r],
                stg.layers.start,
                stg.layers.end - 1,
                (b.routed + b.routed_tables) as f64 / GIB,
                b.dense as f64 / GIB,
                b.engram as f64 / GIB,
                b.raw as f64 / GIB,
                b.embed as f64 / GIB,
                b.head as f64 / GIB,
                b.head_copies as f64 / GIB,
                w / GIB,
                act / GIB,
                ctx / GIB,
                pre / GIB,
                free / GIB,
                above / GIB,
                kv / GIB
            );
        }
    }
    println!(
        "The engine gives KV + prefix-snapshot rings everything above the headroom (init.rs). With prefix \
         snapshots on, rings take ~50 % of it (at least min(64 slots x {:.1} MiB, 55 %)); the KV pool needs >= 16 \
         blocks to start. Card usage after init ~= total - headroom + post-KV allocations (staging, lazy cuBLAS).",
        (40 * 144 * 512 * 2 + 18 * 2 * 512 * 4) as f64 / MIB as f64
    );

    println!("\n## Load plan per rank (what the engine will do, in order)");
    for (si, stg) in topo.stages.iter().enumerate() {
        for r in 0..a.tp {
            let jobs = dense_jobs(&st, &topo, si, r)?;
            let mut canon: BTreeMap<&str, usize> = BTreeMap::new();
            let (mut chunks, mut max_kn, mut skipped) = (0usize, 0usize, 0usize);
            for j in &jobs {
                if j.canonical.contains(".engram.") {
                    skipped += 1;
                    continue;
                }
                canon.insert(&j.canonical, j.dst_rows * job_cols(j) * 2);
                for c in dense_chunks(&lins[&j.base], j, DENSE_CHUNK_ELEMS)? {
                    chunks += 1;
                    max_kn = max_kn.max(c.k() * c.n());
                }
            }
            let largest = canon.values().copied().max().unwrap_or(0);
            let mut routed = 0u64;
            for l in stg.layers.clone() {
                let (t, _) = plan_layer(
                    &st,
                    &lins,
                    l,
                    num_experts,
                    RankSlice {
                        tp: a.tp,
                        rank: r,
                        split: a.split,
                    },
                )?;
                routed += t.total_bytes();
            }
            println!(
                "GPU{} (stage {si} rank {r}): 1) dense: {} tensors, {chunks} dequant chunks, {} engram jobs skipped (sidecar), \
                 peak extra {:.0} MiB (largest FP16 tensor) + {:.0} MiB temps; 2) routed: {} layers, {:.2} GiB, 64 MiB host staging",
                stg.gpus[r],
                canon.len(),
                skipped,
                largest as f64 / MIB as f64,
                (max_kn * 6) as f64 / MIB as f64,
                stg.layers.len(),
                routed as f64 / GIB
            );
        }
    }

    if a.split == ExpertSplit::ExpertParallel {
        println!(
            "\n## Expert placement over {} ranks (whole experts; bytes = w1+w2+w3 trellis+suh+svh)",
            a.tp
        );
        println!(
            "| placement | GiB per rank (all layers) | max-min GiB | experts per rank per layer (min..max) | worst layer max/mean bytes |"
        );
        println!("|---|---|---|---|---|");
        for name in ["lpt-bytes (used)", "by-id (contiguous ids)"] {
            let mut tot = vec![0u64; a.tp];
            let (mut cmin, mut cmax, mut worst) = (usize::MAX, 0usize, 0f64);
            for stg in &topo.stages {
                for l in stg.layers.clone() {
                    let ex = layer_experts(&lins, l, num_experts)?;
                    let bytes: Vec<u64> =
                        ex.iter().map(|t| t.iter().map(whole_bytes).sum()).collect();
                    let owner: Vec<usize> = if name.starts_with("lpt") {
                        place_experts_lpt(&bytes, a.tp)
                    } else {
                        (0..bytes.len()).map(|e| e * a.tp / bytes.len()).collect()
                    };
                    let mut lb = vec![0u64; a.tp];
                    let mut cnt = vec![0usize; a.tp];
                    for (e, &r) in owner.iter().enumerate() {
                        lb[r] += bytes[e];
                        cnt[r] += 1;
                    }
                    for r in 0..a.tp {
                        tot[r] += lb[r];
                    }
                    cmin = cmin.min(*cnt.iter().min().unwrap_or(&0));
                    cmax = cmax.max(*cnt.iter().max().unwrap_or(&0));
                    let mean = lb.iter().sum::<u64>() as f64 / a.tp as f64;
                    worst = worst.max(*lb.iter().max().unwrap_or(&0) as f64 / mean.max(1.0));
                }
            }
            let (mx, mn) = (
                *tot.iter().max().unwrap_or(&0),
                *tot.iter().min().unwrap_or(&0),
            );
            println!(
                "| {name} | {} | {:.3} | {cmin}..{cmax} | {worst:.3} |",
                tot.iter()
                    .map(|b| format!("{:.3}", *b as f64 / GIB))
                    .collect::<Vec<_>>()
                    .join(" / "),
                (mx - mn) as f64 / GIB
            );
        }
        println!(
            "Per-token load depends on which experts the router picks (6 of {num_experts}); byte balance \
             only evens the memory and the cost per picked expert. Popularity-balanced placement \
             needs routing statistics (none yet)."
        );
    }

    println!("\n## Host RAM per process (THEORETICAL)");
    for stg in &topo.stages {
        let eng: Vec<usize> = engram_layers
            .iter()
            .copied()
            .filter(|l| stg.layers.contains(l))
            .collect();
        let cache = (1u64 << a.engram_cache_bits) * (176 + 8) * eng.len() as u64;
        let staging = 6 * 4096 * 24 * 176 * eng.len() as u64;
        let loader = a.tp as u64 * (64 * MIB + (DENSE_CHUNK_ELEMS as u64) * 6);
        println!(
            "stage {} (GPUs {:?}): Engram layers {:?}: row cache 2^{} x 184 B = {:.2} GiB, pinned staging {:.0} MiB; \
             loader buffers {:.0} MiB (load time); total {:.2} GiB of 30",
            stg.stage,
            stg.gpus,
            eng,
            a.engram_cache_bits,
            cache as f64 / GIB,
            staging as f64 / MIB as f64,
            loader as f64 / MIB as f64,
            (cache + staging + loader) as f64 / GIB
        );
    }
    Ok(())
}
