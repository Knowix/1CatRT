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
