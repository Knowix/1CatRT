// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb/integ first-token layer check (auditor GATE 2, condition 8), GPU side.
//
// Runs the integrated EXL3 load paths on ONE GPU and dumps what they produce, so
// `tools/optb/integ_layer_check.py` can compare it with a CPU decode of the same Mia tensors
// (the NumPy port of m2's checked EXL3 decoder, `dense_ref.py`):
//   1. dense hook (`for_each_exl3_dense_fp16`): TP4 ranks 0 to 3 of four layer-0 tensors that cover
//      the replicated, Col, Row and covering-window (576 = 4.5 had128 blocks) paths -> FP16 `[rows, cols]`;
//   2. routed EP4 (`load_exl3_layer_experts` + `exl3_routed_forward`, the engine's code): layer 0,
//      4 tokens x top-6 global ids (4 local to rank 1 + 2 on other ranks), run once per EP4 rank
//      (1, 0, 2, 3; one rank's experts on the GPU at a time) -> FP32 `[4, 5120]` per rank, so the
//      CPU side can check each rank against its local-expert reference AND that the 4 rank outputs
//      add up to the all-expert reference (auditor CHECKPOINT-3 A). `moe_y.f32` = rank 1, as before.
// No reference is computed here. `#[ignore]`: needs a GPU (`ONECAT_INTEG_GPU`, default 0), the
// checkpoint (`ONECAT_EXL3_DIR`) and an output dir (`ONECAT_INTEG_CHECK_OUT`).

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use onecat_exl3::expert_pack::RankSlice;
use onecat_exl3::plan::ExpertSplit;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_weights::gguf_dequant::f32_to_f16;

use super::exl3_dense::for_each_exl3_dense_fp16;
use super::moe_exl3::{exl3_routed_forward, load_exl3_layer_experts};

const DENSE: [&str; 4] = [
    "layers.0.attn.wq_a",
    "layers.0.attn.wo_b",
    "layers.0.ffn.shared_experts.gate_up_proj",
    "layers.0.ffn.shared_experts.down_proj",
];

fn put(dir: &Path, name: &str, bytes: impl Iterator<Item = u8>) -> Result<()> {
    let v: Vec<u8> = bytes.collect();
    std::fs::write(dir.join(name), v).with_context(|| format!("write {name}"))
}

/// Deterministic N(0, sigma)-ish values (sum of 4 uniforms), no RNG crate.
fn noise(n: usize, seed: u64, sigma: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    };
    (0..n)
        .map(|_| (u() + u() + u() + u() - 2.0) * sigma * 1.732)
        .collect()
}

#[test]
#[ignore = "GPU + Mia checkpoint: optb/integ first-token layer check (GATE 2 condition 8)"]
fn exl3_integ_layer_dump() -> Result<()> {
    let (Some(mia), Some(out)) = (
        std::env::var_os("ONECAT_EXL3_DIR"),
        std::env::var_os("ONECAT_INTEG_CHECK_OUT"),
    ) else {
        eprintln!("skip: ONECAT_EXL3_DIR / ONECAT_INTEG_CHECK_OUT not set");
        return Ok(());
    };
    let out = PathBuf::from(out);
    std::fs::create_dir_all(&out)?;
    let dev: i32 = std::env::var("ONECAT_INTEG_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&mia))?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    let mut meta = std::fs::File::create(out.join("dense.tsv"))?;

    // 1) Dense hook, TP4.
    for rank in [0usize, 1, 2, 3] {
        let mut seen = 0;
        for_each_exl3_dense_fp16(
            &sess,
            &st,
            &lins,
            0..1,
            false,
            4,
            rank,
            stream,
            |_| false,
            |c| !DENSE.contains(&c),
            |prefix, rows, cols, buf| {
                let mut h = vec![0u16; rows * cols];
                buf.copy_to_host_slice(&mut h, stream)?;
                ops_mem::stream_sync(stream)?;
                let file = format!("dense_{prefix}_r{rank}.f16");
                put(&out, &file, h.iter().flat_map(|x| x.to_le_bytes()))?;
                writeln!(meta, "{prefix}\t{rank}\t{rows}\t{cols}\t{file}")?;
                seen += 1;
                Ok(())
            },
        )?;
        ensure!(seen == DENSE.len(), "rank {rank}: {seen} dense tensors");
        println!("DENSE rank {rank}: {seen} tensors dumped");
    }

    // 2) Routed EP4, layer 0: ids from rank 1's local experts, then every rank on the same inputs.
    let (layer, t, k) = (0usize, 4usize, 6usize);
    let hidden: Vec<u16> = noise(t * 5120, 7, 0.5)
        .into_iter()
        .map(f32_to_f16)
        .collect();
    let weights: Vec<f32> = (0..t * k)
        .map(|i| 0.05 + 0.03 * (i % k) as f32 + 0.01 * (i / k) as f32)
        .collect();
    let mut ids: Vec<i32> = Vec::new();
    let mut local_by_rank = serde_json::Map::new();
    let mut ws_bytes = 0usize;
    for rank in [1usize, 0, 2, 3] {
        let slice = RankSlice {
            tp: 4,
            rank,
            split: ExpertSplit::ExpertParallel,
        };
        let ex = load_exl3_layer_experts(&sess, &st, &lins, layer, 384, slice, stream)?;
        let local = ex.tables.local_experts.clone();
        if ids.is_empty() {
            let other: Vec<usize> = (0..384).filter(|e| !local.contains(e)).collect();
            for ti in 0..t {
                let mut row: Vec<i32> = Vec::with_capacity(k);
                for j in 0..k {
                    let pool = if j < 4 { &local } else { &other };
                    let mut c = (ti * 17 + j * 29 + 3) % pool.len();
                    while row.contains(&(pool[c] as i32)) {
                        c = (c + 1) % pool.len();
                    }
                    row.push(pool[c] as i32);
                }
                ids.extend(row);
            }
        }
        let d_h = sess.alloc_buffer(hidden.len() * 2)?;
        let d_ids = sess.alloc_buffer(ids.len() * 4)?;
        let d_w = sess.alloc_buffer(weights.len() * 4)?;
        let d_y = sess.alloc_buffer(t * 5120 * 4)?;
        d_h.copy_from_host_slice(&hidden, stream)?;
        d_ids.copy_from_host_slice(&ids, stream)?;
        d_w.copy_from_host_slice(&weights, stream)?;
        ops_mem::stream_sync(stream)?;
        let per =
            ops_moe::moe_exl3_workspace_size(&ex_desc_probe(&ex, &d_h, &d_ids, &d_w, &d_y, t))?;
        ws_bytes = per + 4096;
        let ws = sess.alloc_buffer(ws_bytes)?;
        exl3_routed_forward(
            &sess,
            &ex,
            DevicePtr::from_buf(&d_h),
            DevicePtr::from_buf(&d_ids),
            DevicePtr::from_buf(&d_w),
            DeviceMutPtr::from_buf(&d_y),
            k as i32,
            t as i32,
            DeviceMutPtr::from_buf(&ws),
            ws_bytes,
            stream,
        )?;
        let mut y = vec![0f32; t * 5120];
        d_y.copy_to_host_slice(&mut y, stream)?;
        ops_mem::stream_sync(stream)?;
        put(
            &out,
            &format!("moe_y_r{rank}.f32"),
            y.iter().flat_map(|v| v.to_le_bytes()),
        )?;
        if rank == 1 {
            put(&out, "moe_y.f32", y.iter().flat_map(|v| v.to_le_bytes()))?;
        }
        local_by_rank.insert(rank.to_string(), serde_json::json!(local));
        let finite = y.iter().all(|v| v.is_finite());
        let norm: f64 = y
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        println!(
            "MOE layer {layer} EP4 rank {rank}: {t} tokens, |y| = {norm:.4e}, finite = {finite}"
        );
        ensure!(finite, "non-finite routed output on rank {rank}");
        drop(ex);
    }
    put(
        &out,
        "moe_x.f16",
        hidden.iter().flat_map(|v| v.to_le_bytes()),
    )?;
    put(
        &out,
        "moe_ids.i32",
        ids.iter().flat_map(|v| v.to_le_bytes()),
    )?;
    put(
        &out,
        "moe_w.f32",
        weights.iter().flat_map(|v| v.to_le_bytes()),
    )?;
    std::fs::write(
        out.join("moe.json"),
        serde_json::to_vec_pretty(&serde_json::json!({
            "layer": layer, "tp": 4, "rank": 1, "tokens": t, "top_k": k, "hidden": 5120,
            "local_experts": local_by_rank["1"], "local_experts_by_rank": local_by_rank,
            "swiglu_limit": super::types::DSV41_SWIGLU_LIMIT,
            "device": dev, "ws_bytes": ws_bytes,
        }))?,
    )?;
    Ok(())
}

/// Descriptor of all `t` tokens, only for the host-side workspace size query.
fn ex_desc_probe(
    ex: &super::moe_exl3::Exl3MoeExperts,
    h: &onecat_ops::DeviceBuffer,
    ids: &onecat_ops::DeviceBuffer,
    w: &onecat_ops::DeviceBuffer,
    y: &onecat_ops::DeviceBuffer,
    t: usize,
) -> onecat_ops::OnecatMoeExl3Desc {
    // The workspace pointer is not read by the size query.
    ex.desc(
        DevicePtr::from_buf(h),
        DevicePtr::from_buf(ids),
        DevicePtr::from_buf(w),
        DeviceMutPtr::from_buf(y),
        DeviceMutPtr::from_buf(y),
        0,
        0,
        t as i32,
        6,
    )
}

// ---- V9b (auditor CHECKPOINT-4): routed EP4 on REAL router outputs, a list of layers ----------
//
// `exl3_integ_layer_dump` above (GATE 3 step 09: layer 0, synthetic inputs) is unchanged. The V9b
// replay below reads what the engine's `moe_dump` hook captured on a real prompt: per layer, the
// FP16 routed-MoE input, the router's global ids and weights. For each EP4 rank in turn (0, 1, 2,
// 3; one rank's experts on the GPU at a time, as in step 09) it loads the layer's experts with the
// engine's own loader and LPT-by-bytes placement (`load_exl3_layer_experts`, `RankSlice { tp: 4,
// rank, ExpertParallel }`, the same call as `weights.rs`). It then runs `exl3_routed_forward` on
// the same inputs and dumps the FP32 partial.
//
// Output, per layer in `<out>/L<layer>/`: the step-09 file names (`moe_x.f16`, `moe_ids.i32`,
// `moe_w.f32`, `moe_y_r{0..3}.f32`, `moe.json` with `local_experts_by_rank`), plus per-rank VRAM
// (`cudaMemGetInfo` used after the forward, live `DeviceBuffer` bytes). `tools/optb/v9b_check.py`
// is the CPU side.
//
// Env:
//   ONECAT_EXL3_DIR, ONECAT_INTEG_CHECK_OUT (as step 09)
//   ONECAT_V9B_CAPTURE        the capture dir (ONECAT_DSV41_MOE_DUMP_DIR of the engine run)
//   ONECAT_V9B_LAYERS         default 1,14,20,39
//   ONECAT_V9B_CAPTURE_RANK   whose capture to replay (default 0; v9b_check.py checks the 4 ranks agree)
//   ONECAT_V9B_TOKENS         default: all captured rows
//   ONECAT_INTEG_GPU          default 0

const V9B_BAR_MIB: f64 = 30_720.0;
const MIB: f64 = 1024.0 * 1024.0;

fn v9b_layers() -> Result<Vec<usize>> {
    super::diag_capture::parse_layers(
        &std::env::var("ONECAT_V9B_LAYERS").unwrap_or_else(|_| "1,14,20,39".to_string()),
    )
}

#[test]
#[ignore = "GPU + Mia checkpoint + a moe_dump capture: V9b routed-layer replay (GPU 0 only)"]
fn exl3_v9b_routed_layers() -> Result<()> {
    let (Some(mia), Some(cap_dir), Some(out)) = (
        std::env::var_os("ONECAT_EXL3_DIR"),
        std::env::var_os("ONECAT_V9B_CAPTURE"),
        std::env::var_os("ONECAT_INTEG_CHECK_OUT"),
    ) else {
        eprintln!("skip: ONECAT_EXL3_DIR / ONECAT_V9B_CAPTURE / ONECAT_INTEG_CHECK_OUT not set");
        return Ok(());
    };
    let (cap_dir, out) = (PathBuf::from(cap_dir), PathBuf::from(out));
    let layers = v9b_layers()?;
    let cap_rank: usize = std::env::var("ONECAT_V9B_CAPTURE_RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let max_tokens: Option<usize> = std::env::var("ONECAT_V9B_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok());
    let dev: i32 = std::env::var("ONECAT_INTEG_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&mia))?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    let used_mib = || -> Result<(f64, f64)> {
        let i = onecat_ops::device_query(dev)?;
        Ok((
            i.total_vram_bytes.saturating_sub(i.free_vram_bytes) as f64 / MIB,
            i.total_vram_bytes as f64 / MIB,
        ))
    };
    let mut worst = 0f64;
    for &layer in &layers {
        let cap = super::moe_dump::read_capture(&cap_dir, layer, cap_rank)?;
        let (h, k) = (cap.hidden, cap.top_k);
        ensure!(h == 5120, "layer {layer}: capture hidden {h}");
        let t = max_tokens.map_or(cap.rows, |m| m.min(cap.rows));
        ensure!(t >= 1, "layer {layer}: no rows");
        let hidden = &cap.x[..t * h];
        let ids = &cap.ids[..t * k];
        let weights = &cap.w[..t * k];
        ensure!(
            ids.iter().all(|&e| (0..384).contains(&e)),
            "layer {layer}: captured id outside 0..383"
        );
        let ld = out.join(format!("L{layer:02}"));
        std::fs::create_dir_all(&ld)?;
        let mut local_by_rank = serde_json::Map::new();
        let mut vram = serde_json::Map::new();
        for rank in [0usize, 1, 2, 3] {
            let (before, total) = used_mib()?;
            let slice = RankSlice {
                tp: 4,
                rank,
                split: ExpertSplit::ExpertParallel,
            };
            let ex = load_exl3_layer_experts(&sess, &st, &lins, layer, 384, slice, stream)?;
            let d_h = sess.alloc_buffer(hidden.len() * 2)?;
            let d_ids = sess.alloc_buffer(ids.len() * 4)?;
            let d_w = sess.alloc_buffer(weights.len() * 4)?;
            let d_y = sess.alloc_buffer(t * h * 4)?;
            d_h.copy_from_host_slice(hidden, stream)?;
            d_ids.copy_from_host_slice(ids, stream)?;
            d_w.copy_from_host_slice(weights, stream)?;
            ops_mem::stream_sync(stream)?;
            let per = ops_moe::moe_exl3_workspace_size(&ex.desc(
                DevicePtr::from_buf(&d_h),
                DevicePtr::from_buf(&d_ids),
                DevicePtr::from_buf(&d_w),
                DeviceMutPtr::from_buf(&d_y),
                DeviceMutPtr::from_buf(&d_y),
                0,
                0,
                t as i32,
                k as i32,
            ))?;
            // EP: the remapped local ids sit in the head of the workspace (exl3_routed_forward).
            let ws_bytes = per + (t * k * 4).div_ceil(256) * 256 + 4096;
            let ws = sess.alloc_buffer(ws_bytes)?;
            exl3_routed_forward(
                &sess,
                &ex,
                DevicePtr::from_buf(&d_h),
                DevicePtr::from_buf(&d_ids),
                DevicePtr::from_buf(&d_w),
                DeviceMutPtr::from_buf(&d_y),
                k as i32,
                t as i32,
                DeviceMutPtr::from_buf(&ws),
                ws_bytes,
                stream,
            )?;
            let mut y = vec![0f32; t * h];
            d_y.copy_to_host_slice(&mut y, stream)?;
            ops_mem::stream_sync(stream)?;
            let (after, _) = used_mib()?;
            let live = onecat_ops::live_device_buffer_bytes(dev) as f64 / MIB;
            worst = worst.max(after);
            put(
                &ld,
                &format!("moe_y_r{rank}.f32"),
                y.iter().flat_map(|v| v.to_le_bytes()),
            )?;
            let local = ex.tables.local_experts.clone();
            let n_local = ids
                .iter()
                .filter(|&&e| local.contains(&(e as usize)))
                .count();
            let finite = y.iter().all(|v| v.is_finite());
            println!(
                "V9B layer {layer} EP4 rank {rank}: {t} tokens, {n_local}/{} local slots, {} local \
                 experts, experts {:.1} MiB, ws {:.2} MiB, GPU used {before:.0} -> {after:.0} of \
                 {total:.0} MiB (live buffers {live:.1} MiB), finite = {finite}",
                t * k,
                local.len(),
                ex.device_bytes() as f64 / MIB,
                ws_bytes as f64 / MIB,
            );
            ensure!(
                finite,
                "layer {layer} rank {rank}: non-finite routed output"
            );
            ensure!(
                after <= V9B_BAR_MIB,
                "layer {layer} rank {rank}: GPU used {after:.0} MiB > {V9B_BAR_MIB} MiB"
            );
            vram.insert(
                rank.to_string(),
                serde_json::json!({
                    "expert_mib": ex.device_bytes() as f64 / MIB, "ws_bytes": ws_bytes,
                    "used_mib_before_load": before, "used_mib_after_forward": after,
                    "live_buffers_mib": live, "local_slots": n_local,
                }),
            );
            local_by_rank.insert(rank.to_string(), serde_json::json!(local));
            drop((ws, d_h, d_ids, d_w, d_y, ex));
        }
        put(
            &ld,
            "moe_x.f16",
            hidden.iter().flat_map(|v| v.to_le_bytes()),
        )?;
        put(&ld, "moe_ids.i32", ids.iter().flat_map(|v| v.to_le_bytes()))?;
        put(
            &ld,
            "moe_w.f32",
            weights.iter().flat_map(|v| v.to_le_bytes()),
        )?;
        std::fs::write(
            ld.join("moe.json"),
            serde_json::to_vec_pretty(&serde_json::json!({
                "layer": layer, "tp": 4, "tokens": t, "top_k": k, "hidden": h,
                "local_experts_by_rank": local_by_rank, "vram_by_rank": vram,
                "swiglu_limit": super::types::DSV41_SWIGLU_LIMIT, "device": dev,
                "capture_dir": cap_dir.display().to_string(), "capture_rank": cap_rank,
                "capture_rows": cap.rows, "capture_num_tokens": cap.meta["num_tokens"],
                "capture_local_experts": cap.meta["local_experts"],
                "ksplit_env": std::env::var("ONECAT_EXL3_KSPLIT").ok(),
                "bar_mib": V9B_BAR_MIB,
            }))?,
        )?;
    }
    println!(
        "V9B replay done: layers {layers:?}, peak GPU used {worst:.0} MiB (bar {V9B_BAR_MIB})"
    );
    Ok(())
}

/// CPU only (metadata of the checkpoint, no CUDA context): the V9b working set per layer and rank.
/// The replay holds one rank's experts at a time plus its workspace and I/O buffers. The CUDA
/// context and session are not included here; step 09 measured them together with layer 0's
/// largest rank (peak 992 MiB on GPU 0), which is why layer 0 is in the default list.
#[test]
#[ignore = "Mia checkpoint (CPU only): V9b working-set plan"]
fn exl3_v9b_plan() -> Result<()> {
    let Some(mia) = std::env::var_os("ONECAT_EXL3_DIR") else {
        eprintln!("skip: ONECAT_EXL3_DIR not set");
        return Ok(());
    };
    let layers = super::diag_capture::parse_layers(
        &std::env::var("ONECAT_V9B_LAYERS").unwrap_or_else(|_| "0,1,14,20,39".to_string()),
    )?;
    let t: usize = std::env::var("ONECAT_V9B_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let ksplit: i32 = std::env::var("ONECAT_EXL3_KSPLIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let (h, k) = (5120usize, 6usize);
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&mia))?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    println!("V9B_PLAN tokens {t}, top_k {k}, ksplit {ksplit}");
    for &layer in &layers {
        let mut worst = 0f64;
        let mut all = Vec::new();
        for rank in [0usize, 1, 2, 3] {
            let slice = RankSlice {
                tp: 4,
                rank,
                split: ExpertSplit::ExpertParallel,
            };
            let (tables, _) = onecat_exl3::expert_pack::plan_layer(&st, &lins, layer, 384, slice)?;
            let tables_bytes = tables.offs13_words.len() * 8
                + tables.kx2_13.len() * 4
                + tables.offs2_words.len() * 8
                + tables.kx2_2.len() * 4
                + tables.global_to_local.len() * 4;
            let ws = ops_moe::moe_exl3_workspace_size(&onecat_ops::OnecatMoeExl3Desc {
                num_tokens: t as i32,
                num_experts: tables.local_experts.len() as i32,
                top_k: k as i32,
                hidden_size: h as i32,
                intermediate_size: tables.inter_local as i32,
                ksplit,
                codebook: super::moe_exl3::EXL3_CODEBOOK_MUL1,
                ..Default::default()
            })? + (t * k * 4).div_ceil(256) * 256
                + 4096;
            let io = t * h * 2 + t * k * 4 * 2 + t * h * 4;
            let total = tables.total_bytes() as f64 + (tables_bytes + ws + io) as f64;
            worst = worst.max(total / MIB);
            all.extend(tables.local_experts.iter().copied());
            println!(
                "V9B_PLAN layer {layer} rank {rank}: {} experts, expert parts {:.2} MiB, tables \
                 {:.3} MiB, ws {:.2} MiB, io {:.2} MiB, total {:.2} MiB",
                tables.local_experts.len(),
                tables.total_bytes() as f64 / MIB,
                tables_bytes as f64 / MIB,
                ws as f64 / MIB,
                io as f64 / MIB,
                total / MIB
            );
        }
        all.sort_unstable();
        let partition = all == (0..384).collect::<Vec<_>>();
        println!(
            "V9B_PLAN layer {layer}: largest rank {worst:.2} MiB of buffers; local sets partition \
             0..383: {partition}"
        );
        ensure!(
            partition,
            "layer {layer}: local sets do not partition 0..383"
        );
    }
    Ok(())
}

/// `ONECAT_EXL3_DECODE3` against the live decode2 path (`ONECAT_EXL3_DECODE2=7`) through the engine's
/// `exl3_routed_forward`, on layer 0's real tensors: same output bits for 1, 2, 3, 4, 5 and 8 rows on
/// every EP4 rank. GPU `ONECAT_INTEG_GPU` (default 0), checkpoint `ONECAT_EXL3_DIR`.
#[test]
#[ignore = "GPU + Mia checkpoint: decode3 == decode2 on real routed experts"]
fn exl3_decode3_matches_decode2() -> Result<()> {
    let Some(mia) = std::env::var_os("ONECAT_EXL3_DIR") else {
        eprintln!("skip: ONECAT_EXL3_DIR not set");
        return Ok(());
    };
    let dev: i32 = std::env::var("ONECAT_INTEG_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&mia))?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    let (k, h, experts) = (6usize, 5120usize, 384usize);
    let ws = sess.alloc_buffer(64 << 20)?;
    for rank in 0..4 {
        let slice = RankSlice {
            tp: 4,
            rank,
            split: ExpertSplit::ExpertParallel,
        };
        let mut ex = load_exl3_layer_experts(&sess, &st, &lins, 0, experts, slice, stream)?;
        ex.decode2 = 7;
        for t in [1usize, 2, 3, 4, 5, 8] {
            let hidden: Vec<u16> = noise(t * h, 11 + t as u64, 0.5)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let weights: Vec<f32> = (0..t * k).map(|i| 0.05 + 0.01 * (i % 23) as f32).collect();
            // Distinct ids within a token; tokens overlap in some of them, as verify rows do.
            let ids: Vec<i32> = (0..t * k)
                .map(|i| ((i % k * 61 + i / k * 7 * (i % 2)) % experts) as i32)
                .collect();
            let d_h = sess.alloc_buffer(hidden.len() * 2)?;
            let d_ids = sess.alloc_buffer(ids.len() * 4)?;
            let d_w = sess.alloc_buffer(weights.len() * 4)?;
            let d_y = sess.alloc_buffer(t * h * 4)?;
            d_h.copy_from_host_slice(&hidden, stream)?;
            d_ids.copy_from_host_slice(&ids, stream)?;
            d_w.copy_from_host_slice(&weights, stream)?;
            let probe = ex_desc_probe(&ex, &d_h, &d_ids, &d_w, &d_y, t);
            let need = ops_moe::moe_exl3_workspace_size3(&probe)?;
            ensure!(
                need.is_some_and(|n| n <= ws.len()),
                "T={t}: decode3 would not run ({need:?})"
            );
            let mut bits: Vec<Vec<u32>> = Vec::new();
            for decode3 in [false, true] {
                ex.decode3 = decode3;
                exl3_routed_forward(
                    &sess,
                    &ex,
                    DevicePtr::from_buf(&d_h),
                    DevicePtr::from_buf(&d_ids),
                    DevicePtr::from_buf(&d_w),
                    DeviceMutPtr::from_buf(&d_y),
                    k as i32,
                    t as i32,
                    DeviceMutPtr::from_buf(&ws),
                    ws.len(),
                    stream,
                )?;
                let mut y = vec![0f32; t * h];
                d_y.copy_to_host_slice(&mut y, stream)?;
                ops_mem::stream_sync(stream)?;
                bits.push(y.into_iter().map(f32::to_bits).collect());
            }
            let diff = bits[0].iter().zip(&bits[1]).filter(|(a, b)| a != b).count();
            println!(
                "DECODE3 rank {rank} T={t}: {diff} of {} values differ",
                t * h
            );
            ensure!(diff == 0, "rank {rank} T={t}: decode3 != decode2");
        }
    }
    Ok(())
}
