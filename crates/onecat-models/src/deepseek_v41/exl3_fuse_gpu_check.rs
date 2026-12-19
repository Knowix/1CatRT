// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — GPU check of W15 #3 / #4 (`onecat_moe_exl3_forward2_fused`): the EXL3 decode2 routed
// MoE with the mid glue fused into the w13 launch and / or the post glue into the w2 launch, against
// the unfused `onecat_moe_exl3_forward2`, bit for bit, on real Mia expert layers (EP4, one rank's
// local experts on the GPU, global router ids mapped in-kernel as in FULL's decode2 = 7):
//   - T = 1..8 tokens, top-6, ids mixing local and other-rank experts; from T = 3 one token has no
//     local expert (post writes zeros for it); slots sharing an expert (GROUP path) from T = 2;
//   - fuse bits 1 (mid), 2 (post), 3 (both); flags 0 (per slot) and GROUP; three repeats, then a
//     graph-captured replay (counters must come back zeroed);
// then times forward2 vs fused (eager back-to-back and one-call graphs) at T = 1 and 4.
//
// Opt-in (does nothing otherwise): `ONECAT_EXL3_FUSE_GPU=<device>` and `ONECAT_EXL3_DIR` (the Mia
// checkpoint, read only). Optional `ONECAT_EXL3_FUSE_LAYERS` (default "1,20,39"),
// `ONECAT_EXL3_FUSE_RANK` (EP4 rank, default 1), `ONECAT_EXL3_FUSE_ITERS` (default 200).

use std::path::Path;

use anyhow::{Result, bail, ensure};
use onecat_exl3::expert_pack::RankSlice;
use onecat_exl3::plan::ExpertSplit;
use onecat_ops::mem as ops_mem;
use onecat_ops::moe as ops_moe;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, Session};
use onecat_weights::gguf_dequant::f32_to_f16;

use super::moe_exl3::{EXL3_FUSE_COUNTER_WORDS, Exl3MoeExperts, load_exl3_layer_experts};

const H: usize = 5120;
const K: usize = 6;
/// `ONECAT_MOE_EXL3_F2_GROUP` (ops_moe.h).
const GROUP: i32 = 1;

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

/// Router ids `[t, 6]` (global): token 2 (if any) all on other ranks; other tokens 2-4 local experts,
/// drawn from a small pool so tokens share experts (GROUP path).
fn make_ids(t: usize, local: &[usize], other: &[usize]) -> Vec<i32> {
    let mut ids = Vec::with_capacity(t * K);
    for ti in 0..t {
        let nloc = if ti == 2 { 0 } else { 2 + ti % 3 };
        let mut row: Vec<i32> = Vec::with_capacity(K);
        for j in 0..K {
            let (pool, base) = if j < nloc {
                (&local[..local.len().min(5)], ti + j)
            } else {
                (other, ti * 7 + j * 13)
            };
            let mut c = base % pool.len();
            while row.contains(&(pool[c] as i32)) {
                c = (c + 1) % pool.len();
            }
            row.push(pool[c] as i32);
        }
        ids.extend(row);
    }
    ids
}

struct Io {
    h: DeviceBuffer,
    ids: DeviceBuffer,
    w: DeviceBuffer,
    y: DeviceBuffer,
    ws: DeviceBuffer,
    ws_bytes: usize,
}

fn read_y(io: &Io, t: usize, s: onecat_ops::OnecatStream) -> Result<Vec<u32>> {
    let mut y = vec![0u32; t * H];
    ops_mem::memcpy_d2h_slice_async(&mut y, DevicePtr::from_buf(&io.y), s)?;
    ops_mem::stream_sync(s)?;
    Ok(y)
}

fn desc(ex: &Exl3MoeExperts, io: &Io, t: usize) -> onecat_ops::OnecatMoeExl3Desc {
    ex.desc(
        DevicePtr::from_buf(&io.h),
        DevicePtr::from_buf(&io.ids),
        DevicePtr::from_buf(&io.w),
        DeviceMutPtr::from_buf(&io.y),
        DeviceMutPtr::from_buf(&io.ws),
        io.ws_bytes,
        0,
        t as i32,
        K as i32,
    )
}

fn time_us(
    sess: &Session,
    iters: usize,
    s: onecat_ops::OnecatStream,
    mut f: impl FnMut() -> Result<()>,
) -> Result<f64> {
    for _ in 0..5 {
        f()?;
    }
    let (e0, e1) = (Event::new(sess, true)?, Event::new(sess, true)?);
    e0.record(s)?;
    for _ in 0..iters {
        f()?;
    }
    e1.record(s)?;
    e1.sync()?;
    Ok(f64::from(Event::elapsed_us(&e0, &e1)?) / iters as f64)
}

#[test]
fn dsv41_exl3_fuse_vs_forward2() -> Result<()> {
    let (Some(dev), Some(mia)) = (
        std::env::var("ONECAT_EXL3_FUSE_GPU")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok()),
        std::env::var_os("ONECAT_EXL3_DIR"),
    ) else {
        eprintln!("skip: ONECAT_EXL3_FUSE_GPU / ONECAT_EXL3_DIR not set");
        return Ok(());
    };
    let layers: Vec<usize> = std::env::var("ONECAT_EXL3_FUSE_LAYERS")
        .unwrap_or_else(|_| "1,20,39".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let rank: usize = std::env::var("ONECAT_EXL3_FUSE_RANK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let iters: usize = std::env::var("ONECAT_EXL3_FUSE_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let sess = Session::new(dev)?;
    let s = sess.compute_stream();
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&mia))?;
    let lins = onecat_exl3::exl3::collect_linears(&st)?;
    let ctr = sess.alloc_buffer(EXL3_FUSE_COUNTER_WORDS * 4)?;
    ops_mem::memset_async(
        DeviceMutPtr::from_buf(&ctr),
        0,
        EXL3_FUSE_COUNTER_WORDS * 4,
        s,
    )?;
    let ctl = |bits: i32| ops_moe::Exl3FuseCtl {
        bits,
        counters: DeviceMutPtr::from_buf(&ctr),
        words: EXL3_FUSE_COUNTER_WORDS,
    };
    let graphs = GraphCache::new(&sess)?;
    let mut total = 0usize;
    let mut key = 0x4558_0000u64;
    for &layer in &layers {
        let slice = RankSlice {
            tp: 4,
            rank,
            split: ExpertSplit::ExpertParallel,
        };
        let ex = load_exl3_layer_experts(&sess, &st, &lins, layer, 384, slice, s)?;
        let Some(g2l) = ex.g2l.as_ref() else {
            bail!("layer {layer}: EP4 rank {rank} has no global->local map");
        };
        let map = Some(DevicePtr::from_buf(g2l));
        let local = ex.tables.local_experts.clone();
        let other: Vec<usize> = (0..384).filter(|e| !local.contains(e)).collect();
        for t in 1..=8usize {
            let hidden: Vec<u16> = noise(t * H, 11 + t as u64, 0.5)
                .into_iter()
                .map(f32_to_f16)
                .collect();
            let ids = make_ids(t, &local, &other);
            let weights: Vec<f32> = (0..t * K)
                .map(|i| 0.04 + 0.03 * (i % K) as f32 + 0.01 * (i / K) as f32)
                .collect();
            let mut io = Io {
                h: sess.alloc_buffer(hidden.len() * 2)?,
                ids: sess.alloc_buffer(ids.len() * 4)?,
                w: sess.alloc_buffer(weights.len() * 4)?,
                y: sess.alloc_buffer(t * H * 4)?,
                ws: sess.alloc_buffer(256)?,
                ws_bytes: 0,
            };
            io.h.copy_from_host_slice(&hidden, s)?;
            io.ids.copy_from_host_slice(&ids, s)?;
            io.w.copy_from_host_slice(&weights, s)?;
            io.ws_bytes = ops_moe::moe_exl3_workspace_size(&desc(&ex, &io, t))? + 4096;
            io.ws = sess.alloc_buffer(io.ws_bytes)?;
            ops_mem::stream_sync(s)?;
            for flags in [0, GROUP] {
                let d = desc(&ex, &io, t);
                ops_mem::memset_async(DeviceMutPtr::from_buf(&io.y), 0xFF, t * H * 4, s)?;
                ops_moe::moe_exl3_forward2(&sess, &d, map, flags, s)?;
                let r = read_y(&io, t, s)?;
                ensure!(
                    r.iter().all(|&b| f32::from_bits(b).is_finite()),
                    "layer {layer} t {t}: non-finite forward2 output"
                );
                let mut line = Vec::new();
                for bits in [1, 2, 3] {
                    let mut worst = 0usize;
                    for _ in 0..3 {
                        ops_mem::memset_async(DeviceMutPtr::from_buf(&io.y), 0xFF, t * H * 4, s)?;
                        let ok =
                            ops_moe::moe_exl3_forward2_fused(&sess, &d, map, flags, &ctl(bits), s)?;
                        ensure!(ok, "fused path unsupported at t {t}");
                        let a = read_y(&io, t, s)?;
                        worst = worst.max(r.iter().zip(&a).filter(|(x, y)| x != y).count());
                    }
                    key += 1;
                    graphs.begin_capture(s)?;
                    ops_moe::moe_exl3_forward2_fused(&sess, &d, map, flags, &ctl(bits), s)?;
                    graphs.end_capture(key, s)?;
                    for _ in 0..2 {
                        ops_mem::memset_async(DeviceMutPtr::from_buf(&io.y), 0xFF, t * H * 4, s)?;
                        graphs.launch(key, s)?;
                        let g = read_y(&io, t, s)?;
                        worst = worst.max(r.iter().zip(&g).filter(|(x, y)| x != y).count());
                    }
                    total += worst;
                    line.push(format!("fuse{bits}_mism={worst}"));
                }
                println!(
                    "EXL3F\tbits\tlayer={layer}\trank={rank}\tt={t}\tflags={flags}\t{}\t{}",
                    line.join("\t"),
                    if line.iter().all(|l| l.ends_with("=0")) {
                        "PASS"
                    } else {
                        "FAIL"
                    }
                );
            }
            if t == 1 || t == 4 {
                let d = desc(&ex, &io, t);
                let flags = GROUP;
                let mut tm = Vec::new();
                for bits in [0, 1, 2, 3] {
                    let run = || -> Result<()> {
                        if bits == 0 {
                            ops_moe::moe_exl3_forward2(&sess, &d, map, flags, s)
                        } else {
                            ops_moe::moe_exl3_forward2_fused(&sess, &d, map, flags, &ctl(bits), s)
                                .map(|_| ())
                        }
                    };
                    let e = time_us(&sess, iters, s, run)?;
                    key += 1;
                    graphs.begin_capture(s)?;
                    run()?;
                    graphs.end_capture(key, s)?;
                    let k = key;
                    let g = time_us(&sess, iters, s, || Ok(graphs.launch(k, s)?))?;
                    tm.push(format!("fuse{bits}: eager {e:.2} graph {g:.2}"));
                }
                println!(
                    "EXL3F\ttime\tlayer={layer}\trank={rank}\tt={t}\tus\t{}",
                    tm.join("\t")
                );
            }
        }
        drop(ex);
    }
    println!("EXL3F\ttotal_mismatch={total}");
    if total > 0 {
        bail!("exl3 fuse: {total} mismatching values");
    }
    Ok(())
}
