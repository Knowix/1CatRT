// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W20 GPU check of `ONECAT_DSV41_LMHEAD_MAIN=int8` (lm_head_main.rs): one card, no model load.
//
// Builds one TP4 head shard twice through the production path (`DenseStore::insert_fp16`, then
// `UnifiedLmHead::project_and_local_argmax` with the arguments of `forward.rs`): FP16 as today, and INT8-QPN8 with
// the FP16 source freed. For each row count it prints the logit error of INT8 against FP16, whether the local
// argmax is the same, and the time of both heads (back-to-back launches, no graph).
//
// Opt-in (does nothing otherwise): `ONECAT_LMHEAD_GPU=<id>`. Optional: `ONECAT_LMHEAD_MS` (default 1,2,3,4,5,16),
// `ONECAT_LMHEAD_ITERS` (default 200). The head shard, first that applies:
//   `ONECAT_LMHEAD_EXL3=1`   the real shard of TP4 rank `ONECAT_LMHEAD_RANK` (default 0), dequantised from the EXL3
//                            checkpoint in `ONECAT_EXL3_DIR` by the engine's own dense loader (`for_each_exl3_dense_fp16`,
//                            no layer, head only)
//   `ONECAT_LMHEAD_W=<file>` raw FP16 [32,320 x 5,120]
//   default                  a fixed pseudo-random head: the times and the error size count, the argmax lines do not.
// The hidden rows are always pseudo-random, so the argmax lines never say anything about text quality.
// Lines: `LMHEAD source=exl3|file|noise rank=..`, one per row count
// `LMHEAD m=.. fp16_us=.. int8_us=.. saved_us=.. rel=.. max_abs=.. argmax_same=../..`, then
// `LMHEAD free_mib fp16=.. int8=.. saved=..` (what the two shards took from the free memory of the card).

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Event, Session};
use onecat_plan::{LmHeadAccelPolicy, LmHeadTop1Policy};
use onecat_weights::gguf_dequant::{f16_to_f32, f32_to_f16};

use crate::blocks::{LmHeadConfig, LmHeadWeight, UnifiedLmHead};

use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};

const N: usize = 32_320;
const K: usize = 5_120;

fn env_or<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(d)
}

/// Fixed pseudo-random FP16 values in [-a, a) (xorshift; the same on every run).
fn noise(len: usize, seed: u64, a: f32) -> Vec<u16> {
    let mut s = seed | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            f32_to_f16(((s >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a)
        })
        .collect()
}

fn head(sess: &Session, weight: LmHeadWeight) -> Result<UnifiedLmHead> {
    UnifiedLmHead::new(
        sess,
        LmHeadConfig {
            rank: 0,
            tp_size: 4,
            vocab_size: (N * 4) as i32,
            hidden_size: K as i32,
            vocab_local: N as i32,
            vocab_offset: 0,
            sharded: true,
            max_logit_rows: 64,
            max_full_logit_rows: 8,
            max_last_hidden_rows: 64,
            alloc_packed_argmax: false,
            alloc_verify_tokens: 64,
            lm_head_policy: LmHeadAccelPolicy::Fp16Sharded,
            top1_policy: LmHeadTop1Policy::DeviceArgmax,
            weight,
        },
        sess.compute_stream(),
    )
}

fn free_mib(dev: i32) -> Result<f64> {
    Ok(onecat_ops::device_query(dev)?.free_vram_bytes as f64 / 1048576.0)
}

/// The FP16 head shard of TP4 rank `rank`, dequantised from `ONECAT_EXL3_DIR` by the engine's dense loader.
fn real_shard(sess: &Session, rank: usize) -> Result<Vec<u16>> {
    let Some((st, lins, ..)) = super::weights::open_exl3_source(4)? else {
        bail!("ONECAT_LMHEAD_EXL3=1 needs ONECAT_EXL3_DIR");
    };
    let stream = sess.compute_stream();
    let mut out = None;
    super::exl3_dense::for_each_exl3_dense_fp16(
        sess,
        &st,
        &lins,
        0..0,
        true,
        4,
        rank,
        stream,
        |_| false,
        |c| c != "lm_head",
        |c, rows, cols, buf| {
            if c != "lm_head" || rows != N || cols != K {
                bail!("EXL3 head: got '{c}' [{rows}, {cols}], want lm_head [{N}, {K}]");
            }
            let mut h = vec![0u16; N * K];
            ops_mem::memcpy_d2h_slice_async(&mut h, DevicePtr::from_buf(&buf), stream)?;
            ops_mem::stream_sync(stream)?;
            out = Some(h);
            Ok(())
        },
    )?;
    out.context("the EXL3 checkpoint gave no lm_head")
}

#[test]
fn dsv41_lm_head_int8_main_vs_fp16() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_LMHEAD_GPU")
        .ok()
        .and_then(|v| v.parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_LMHEAD_GPU not set");
        return Ok(());
    };
    let iters: usize = env_or("ONECAT_LMHEAD_ITERS", 200);
    let ms: Vec<usize> = std::env::var("ONECAT_LMHEAD_MS")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect::<Vec<usize>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![1, 2, 3, 4, 5, 16]);
    if ms.iter().any(|&m| m == 0 || m > 64) {
        bail!("ONECAT_LMHEAD_MS: row counts 1..=64");
    }
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let rank: usize = env_or("ONECAT_LMHEAD_RANK", 0);
    let exl3 = std::env::var("ONECAT_LMHEAD_EXL3").is_ok_and(|v| v.trim() == "1");
    let (src, w_host): (&str, Vec<u16>) = match std::env::var_os("ONECAT_LMHEAD_W") {
        _ if exl3 => ("exl3", real_shard(&sess, rank)?),
        Some(p) => ("file", {
            let b = std::fs::read(&p).with_context(|| format!("read {p:?}"))?;
            if b.len() != N * K * 2 {
                bail!(
                    "ONECAT_LMHEAD_W: {} bytes, expected {} (FP16 [{N}, {K}])",
                    b.len(),
                    N * K * 2
                );
            }
            b.chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }),
        None => ("noise", noise(N * K, 0x5eed_1a4d, 0.03)),
    };
    println!("LMHEAD\tsource={src}\trank={rank}\titers={iters}");
    let upload = |store: &mut DenseStore| -> Result<()> {
        let buf = sess.alloc_buffer(N * K * 2)?;
        buf.copy_from_host_slice(&w_host, stream)?;
        ops_mem::stream_sync(stream)?;
        store.insert_fp16(&sess, "lm_head", N, K, buf, stream)
    };

    let free0 = free_mib(dev)?;
    let mut s16 = DenseStore::new(Dsv41DenseFormat::Fp8Block32, DSV41_WO_A_GROUP_ROWS);
    upload(&mut s16)?;
    let free16 = free0 - free_mib(dev)?;
    let free1 = free_mib(dev)?;
    let mut s8 =
        DenseStore::new(Dsv41DenseFormat::Fp8Block32, DSV41_WO_A_GROUP_ROWS).with_head_int8(true);
    upload(&mut s8)?;
    let free8 = free1 - free_mib(dev)?;
    let w16 = match s16.get("lm_head") {
        Some(&crate::LinearWeight::Fp16 { weight, .. }) => LmHeadWeight::RawFp16(weight),
        other => bail!("FP16 store: lm_head is {other:?}"),
    };
    let w8 = match s8.get("lm_head") {
        Some(&w @ crate::LinearWeight::Int8Qpn8 { .. }) => LmHeadWeight::Linear(w),
        other => bail!("INT8 store: lm_head is {other:?}"),
    };
    let (h16, h8) = (head(&sess, w16)?, head(&sess, w8)?);
    let ws = sess.alloc_buffer(16 << 20)?;
    let x_host = noise(64 * K, 0x1234_5678, 1.0);
    let x = sess.alloc_buffer(64 * K * 2)?;
    x.copy_from_host_slice(&x_host, stream)?;

    let run = |h: &UnifiedLmHead, m: usize| -> Result<()> {
        // `forward.rs` `run_final_stage_lm_head`: hmma_max_m 0, min_hmma_vocab 4096.
        h.project_and_local_argmax(
            &sess,
            DevicePtr::from_buf(&x),
            m as i32,
            DeviceMutPtr::from_buf(&ws),
            ws.len(),
            0,
            4096,
            stream,
        )
    };
    let time = |h: &UnifiedLmHead, m: usize| -> Result<f64> {
        for _ in 0..10 {
            run(h, m)?;
        }
        let (e0, e1) = (Event::new(&sess, true)?, Event::new(&sess, true)?);
        e0.record(stream)?;
        for _ in 0..iters {
            run(h, m)?;
        }
        e1.record(stream)?;
        e1.sync()?;
        Ok(f64::from(Event::elapsed_us(&e0, &e1)?) / iters as f64)
    };
    let read = |h: &UnifiedLmHead, m: usize| -> Result<(Vec<f32>, Vec<i32>)> {
        run(h, m)?;
        ops_mem::stream_sync(stream)?;
        let mut y = vec![0u16; m * N];
        ops_mem::memcpy_d2h_slice_async(&mut y, DevicePtr::from_buf(&h.d_logits), stream)?;
        let mut ids = vec![0i32; m];
        ops_mem::memcpy_d2h_slice_async(&mut ids, DevicePtr::from_buf(&h.d_local_max_ids), stream)?;
        ops_mem::stream_sync(stream)?;
        Ok((y.iter().map(|&v| f16_to_f32(v)).collect(), ids))
    };

    for &m in &ms {
        let (y16, id16) = read(&h16, m)?;
        let (y8, id8) = read(&h8, m)?;
        let (mut se, mut sw, mut max_abs) = (0f64, 0f64, 0f64);
        for (&a, &b) in y8.iter().zip(&y16) {
            let d = f64::from(a) - f64::from(b);
            se += d * d;
            sw += f64::from(b) * f64::from(b);
            max_abs = max_abs.max(d.abs());
        }
        let same = id16.iter().zip(&id8).filter(|(a, b)| a == b).count();
        let (t16, t8) = (time(&h16, m)?, time(&h8, m)?);
        println!(
            "LMHEAD\tm={m}\tfp16_us={t16:.1}\tint8_us={t8:.1}\tsaved_us={:.1}\trel={:.3e}\tmax_abs={max_abs:.3e}\targmax_same={same}/{m}",
            t16 - t8,
            (se / sw.max(1e-300)).sqrt(),
        );
        if !y8.iter().all(|v| v.is_finite()) {
            bail!("INT8 head: a logit is not finite at m={m}");
        }
    }
    println!(
        "LMHEAD\tfree_mib\tfp16={free16:.1}\tint8={free8:.1}\tsaved={:.1}",
        free16 - free8
    );
    Ok(())
}
