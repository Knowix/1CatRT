// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 dense-op GPU check against the CPU reference of `dense_ref.py`
// (EXL3 -> FP16 dense weights): per-op max error and microbench time for FP16 / FP8_BLOCK32 / INT8-QPN8.
//
// Opt-in (does nothing otherwise): `ONECAT_DSV41_DENSE_REF_DIR=<ref>/L2` (op dirs with `w.f16.bin`, `x.f16.bin`,
// `y.f32.bin`, `y_i8.f32.bin`, `i8_codes.u8.bin`, `i8_scales.f16.bin`, `meta.json`), `ONECAT_DENSE_GPU=<id>`
// (default 0), optional `ONECAT_DENSE_ITERS` (default 200). Prints one TSV line per (op, format, M).

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, Event, Session};
use onecat_weights::dense_requant::{
    Fp8Block32, TpSplit, e8m0_to_f32, fp8_qpn8_prepack, quant_fp8_block32_f16, slice_fp8_block32,
};
use onecat_weights::gguf_dequant::f16_to_f32;

use crate::LinearWeight;

use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};

fn read_u16(p: &Path) -> Result<Vec<u16>> {
    let b = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
    Ok(b.chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect())
}

fn read_f32(p: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(p).with_context(|| format!("read {}", p.display()))?;
    Ok(b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

struct Op {
    tag: String,
    n: usize,
    k: usize,
    m_ref: usize,
    groups: usize,
    w: Vec<u16>,
    x: Vec<u16>,
    y: Vec<f32>,
    y_i8: Vec<f32>,
    codes_ref: Vec<u8>,
    scales_ref: Vec<u16>,
}

fn load_op(d: &Path) -> Result<Op> {
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("meta.json"))?)?;
    let get = |k: &str| meta[k].as_u64().map(|v| v as usize).context(k.to_string());
    Ok(Op {
        tag: meta["tag"].as_str().unwrap_or("?").to_string(),
        n: get("n")?,
        k: get("k")?,
        m_ref: get("m")?,
        groups: meta["groups"].as_u64().unwrap_or(1) as usize,
        w: read_u16(&d.join("w.f16.bin"))?,
        x: read_u16(&d.join("x.f16.bin"))?,
        y: read_f32(&d.join("y.f32.bin"))?,
        y_i8: read_f32(&d.join("y_i8.f32.bin"))?,
        codes_ref: std::fs::read(d.join("i8_codes.u8.bin"))?,
        scales_ref: read_u16(&d.join("i8_scales.f16.bin"))?,
    })
}

/// Canonical prefix for the store's per-tensor policy (`wo_a` grouping, FP16-only tensors).
fn prefix_of(tag: &str) -> String {
    match tag {
        "wo_a" | "wo_b" | "wq_a" | "wq_b" | "wkv" => format!("layers.2.attn.{tag}"),
        "compressor_wkv" => "layers.2.attn.compressor.wkv".into(),
        "compressor_wgate" => "layers.2.attn.compressor.wgate".into(),
        "indexer_wq_b" => "layers.2.attn.indexer.wq_b".into(),
        "indexer_wk" => "layers.2.attn.indexer.wk".into(),
        other => format!("layers.2.ffn.{other}"),
    }
}

/// Batch sizes to run: `ONECAT_DENSE_MS` (comma list, default `1,8,64`).
fn ms() -> Vec<usize> {
    std::env::var("ONECAT_DENSE_MS")
        .ok()
        .map(|v| {
            v.split(',')
                .filter_map(|x| x.trim().parse().ok())
                .collect::<Vec<usize>>()
        })
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| vec![1, 8, 64])
}

struct Stats {
    max_abs: f64,
    rel: f64,
}

fn compare(got: &[f32], want: &[f32]) -> Stats {
    let (mut se, mut sw, mut max_abs) = (0f64, 0f64, 0f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        se += d * d;
        sw += f64::from(w) * f64::from(w);
        max_abs = max_abs.max(d.abs());
    }
    Stats {
        max_abs,
        rel: (se / sw.max(1e-300)).sqrt(),
    }
}

/// Host reference `x[:m, kslice] @ W^T` for an arbitrary dequantised weight (row-major f32 `[n, k]`).
fn host_ref(wf: &[f32], x: &[u16], m: usize, n: usize, k: usize, groups: usize) -> Vec<f32> {
    let ng = n / groups;
    let kx = k * groups;
    let mut y = vec![0f32; m * n];
    for i in 0..m {
        for r in 0..n {
            let g = r / ng;
            let xr = &x[i * kx + g * k..i * kx + (g + 1) * k];
            let wr = &wf[r * k..(r + 1) * k];
            let mut acc = 0f64;
            for (a, b) in xr.iter().zip(wr) {
                acc += f64::from(f16_to_f32(*a)) * f64::from(*b);
            }
            y[i * n + r] = acc as f32;
        }
    }
    y
}

/// Runs `w` (grouped like V2's `run_grouped_wo_a` generic path when `groups > 1`) on `x[:m]` -> FP16 `[m, n]`.
#[allow(clippy::too_many_arguments)]
fn run(
    sess: &Session,
    w: &LinearWeight,
    op: &Op,
    m: usize,
    d_x: &DeviceBuffer,
    d_xg: &DeviceBuffer,
    d_yg: &DeviceBuffer,
    d_y: &DeviceBuffer,
    ws: &DeviceBuffer,
) -> Result<()> {
    let stream = sess.compute_stream();
    let (n, k, groups) = (op.n, op.k, op.groups);
    if groups == 1 {
        return w.forward(
            sess,
            d_x.as_ptr(),
            d_y.as_mut_ptr(),
            m as i32,
            ws.as_mut_ptr(),
            ws.len(),
            stream,
        );
    }
    let ng = n / groups;
    for g in 0..groups {
        let wg = match *w {
            LinearWeight::Fp16 { weight, .. } => LinearWeight::Fp16 {
                weight: weight.byte_add(g * ng * k * 2),
                n: ng as i32,
                k: k as i32,
            },
            LinearWeight::Fp8 {
                codes,
                scales,
                layout,
                block_n,
                block_k,
                ..
            } => LinearWeight::Fp8 {
                codes: codes.byte_add(g * ng * k),
                scales: scales.byte_add(g * (ng / 32) * (k / 32) * 4),
                layout,
                block_n,
                block_k,
                n: ng as i32,
                k: k as i32,
            },
            LinearWeight::Int8Qpn8 { .. } => w.int8_qpn8_row_block(g).context("row block")?,
            _ => bail!("unexpected weight kind"),
        };
        // x[:, g*k .. (g+1)*k] -> contiguous [m, k]; y_g [m, ng] -> y[:, g*ng ..]
        onecat_ops::tensor::tensor_slice_copy_fp16(
            &onecat_ops::OnecatSliceCopyDesc {
                src: d_x.as_ptr(),
                dst: d_xg.as_mut_ptr(),
                num_rows: m as i32,
                copy_cols: k as i32,
                src_stride: (k * groups) as i32,
                src_col_off: (g * k) as i32,
                dst_stride: k as i32,
                dst_col_off: 0,
            },
            stream,
        )?;
        wg.forward(
            sess,
            d_xg.as_ptr(),
            d_yg.as_mut_ptr(),
            m as i32,
            ws.as_mut_ptr(),
            ws.len(),
            stream,
        )?;
        onecat_ops::tensor::tensor_slice_copy_fp16(
            &onecat_ops::OnecatSliceCopyDesc {
                src: d_yg.as_ptr(),
                dst: d_y.as_mut_ptr(),
                num_rows: m as i32,
                copy_cols: ng as i32,
                src_stride: ng as i32,
                src_col_off: 0,
                dst_stride: n as i32,
                dst_col_off: (g * ng) as i32,
            },
            stream,
        )?;
    }
    Ok(())
}

fn check_op(sess: &Session, dir: &Path, iters: usize) -> Result<()> {
    let op = load_op(dir)?;
    let stream = sess.compute_stream();
    let (n, k, groups) = (op.n, op.k, op.groups);
    let kx = k * groups;
    let m_list = ms();
    let m_max = m_list.iter().copied().max().unwrap_or(64);
    // x for M up to 64: the reference rows, repeated.
    let mut x64 = vec![0u16; m_max * kx];
    for i in 0..m_max {
        let src = i % op.m_ref;
        x64[i * kx..(i + 1) * kx].copy_from_slice(&op.x[src * kx..(src + 1) * kx]);
    }
    let d_x = sess.alloc_buffer(x64.len() * 2)?;
    d_x.copy_from_host_slice(&x64, stream)?;
    let d_xg = sess.alloc_buffer(m_max * k * 2)?;
    let d_yg = sess.alloc_buffer(m_max * (n / groups) * 2)?;
    let d_y = sess.alloc_buffer(m_max * n * 2)?;
    let ws = sess.alloc_buffer(64 << 20)?;
    let prefix = prefix_of(&op.tag);

    for fmt in [
        Dsv41DenseFormat::Fp16,
        Dsv41DenseFormat::Fp8Block32,
        Dsv41DenseFormat::Int8Qpn8,
    ] {
        // indexer wq_b is FP16 by default; quantise it here to measure it.
        let mut store = DenseStore::new(fmt, DSV41_WO_A_GROUP_ROWS).with_quant_indexer(true);
        let d_w = sess.alloc_buffer(op.w.len() * 2)?;
        d_w.copy_from_host_slice(&op.w, stream)?;
        ops_mem::stream_sync(stream)?;
        store.insert_fp16(sess, &prefix, n, k, d_w, stream)?;
        let w = *store.get(&prefix).context("inserted")?;
        let kind = match w {
            LinearWeight::Fp16 { .. } => "fp16",
            LinearWeight::Fp8 { .. } => "fp8_qpn8",
            LinearWeight::Int8Qpn8 { .. } => "int8_qpn8",
            _ => "other",
        };
        // Own-format CPU reference (exact weights the GPU holds) and the FP16 reference.
        let (own_ref, extra) = match w {
            LinearWeight::Int8Qpn8 {
                codes, scales_f16, ..
            } => {
                let mut c = vec![0u8; n * k];
                let mut s = vec![0u16; op.scales_ref.len()];
                ops_mem::memcpy_d2h_slice_async(&mut c, codes, stream)?;
                ops_mem::memcpy_d2h_slice_async(&mut s, scales_f16, stream)?;
                ops_mem::stream_sync(stream)?;
                let cd = c.iter().zip(&op.codes_ref).filter(|(a, b)| a != b).count();
                let sd = s.iter().zip(&op.scales_ref).filter(|(a, b)| a != b).count();
                (
                    op.y_i8.clone(),
                    format!("gpu_pack_vs_cpu: codes_diff={cd} scales_diff={sd}"),
                )
            }
            LinearWeight::Fp8 { codes, scales, .. } => {
                // On-device bytes after the in-place QPN8 prepack vs the CPU twin (quantiser + prepack).
                let q = quant_fp8_block32_f16(&op.w, n, k)?;
                let want = fp8_qpn8_prepack(&q.codes, n, k)?;
                let mut c = vec![0u8; n * k];
                let mut s = vec![0f32; q.scales.len()];
                ops_mem::memcpy_d2h_slice_async(&mut c, codes, stream)?;
                ops_mem::memcpy_d2h_slice_async(&mut s, scales, stream)?;
                ops_mem::stream_sync(stream)?;
                let cd = c.iter().zip(&want).filter(|(a, b)| a != b).count();
                let sd = s
                    .iter()
                    .zip(&q.scales)
                    .filter(|(a, b)| a.to_bits() != b.to_bits())
                    .count();
                let wf: Vec<f32> = (0..n * k).map(|i| q.dequant(i / k, i % k)).collect();
                (
                    host_ref(&wf, &op.x, op.m_ref, n, k, groups),
                    format!(
                        "gpu_bytes_vs_cpu: codes_diff={cd} scales_diff={sd} n_codes={}",
                        n * k
                    ),
                )
            }
            _ => (op.y.clone(), String::new()),
        };
        for &m in &m_list {
            run(sess, &w, &op, m, &d_x, &d_xg, &d_yg, &d_y, &ws)?;
            ops_mem::stream_sync(stream)?;
            let mut yh = vec![0u16; m * n];
            ops_mem::memcpy_d2h_slice_async(&mut yh, DevicePtr::from_buf(&d_y), stream)?;
            ops_mem::stream_sync(stream)?;
            let yf: Vec<f32> = yh.iter().map(|&h| f16_to_f32(h)).collect();
            let mr = m.min(op.m_ref);
            let own = compare(&yf[..mr * n], &own_ref[..mr * n]);
            let vs16 = compare(&yf[..mr * n], &op.y[..mr * n]);
            // Rows >= m_ref repeat earlier rows: they must match those rows bit for bit.
            let mut row_repeat_ok = true;
            for i in op.m_ref..m {
                let s = i % op.m_ref;
                row_repeat_ok &= yh[i * n..(i + 1) * n] == yh[s * n..(s + 1) * n];
            }
            // Microbench (graph-free, back-to-back launches on the compute stream).
            for _ in 0..10 {
                run(sess, &w, &op, m, &d_x, &d_xg, &d_yg, &d_y, &ws)?;
            }
            let (e0, e1) = (Event::new(sess, true)?, Event::new(sess, true)?);
            e0.record(stream)?;
            for _ in 0..iters {
                run(sess, &w, &op, m, &d_x, &d_xg, &d_yg, &d_y, &ws)?;
            }
            e1.record(stream)?;
            e1.sync()?;
            let us = f64::from(Event::elapsed_us(&e0, &e1)?) / iters as f64;
            let wbytes = match w {
                LinearWeight::Fp16 { .. } => n * k * 2,
                LinearWeight::Fp8 { .. } => n * k + (n / 32) * (k / 32) * 4,
                LinearWeight::Int8Qpn8 { .. } => n * k + (k / 128) * n * 2,
                _ => 0,
            };
            println!(
                "DENSE\t{}\t{}\t{}\tm={m}\tn={n}\tk={k}\tgroups={groups}\tmax_abs_vs_own={:.3e}\trel_vs_own={:.3e}\t\
                 rel_vs_fp16={:.3e}\trows_repeat_ok={row_repeat_ok}\tus={us:.2}\tweight_GBps={:.1}\t{extra}",
                op.tag,
                fmt.as_str(),
                kind,
                own.max_abs,
                own.rel,
                vs16.rel,
                wbytes as f64 / (us * 1e3),
            );
        }
    }
    Ok(())
}

#[test]
fn dsv41_dense_ops_vs_cpu_reference() -> Result<()> {
    let Some(dir) = std::env::var_os("ONECAT_DSV41_DENSE_REF_DIR") else {
        eprintln!("skip: ONECAT_DSV41_DENSE_REF_DIR not set");
        return Ok(());
    };
    let dev: i32 = std::env::var("ONECAT_DENSE_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let iters: usize = std::env::var("ONECAT_DENSE_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let sess = Session::new(dev)?;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("w.f16.bin").is_file())
        .collect();
    dirs.sort();
    if let Ok(only) = std::env::var("ONECAT_DENSE_OPS") {
        let keep: Vec<&str> = only.split(',').collect();
        dirs.retain(|d| keep.iter().any(|k| d.ends_with(k)));
    }
    for d in &dirs {
        check_op(&sess, d, iters).with_context(|| format!("op {}", d.display()))?;
    }
    Ok(())
}

/// Option X: official FP8_BLOCK32 bytes (`fp8_codes.u8.bin` `[n, k]`, `fp8_scale.e8m0.bin` `[n/32, k/32]`) ->
/// `DenseStore::insert_fp8_block32` (full tensor and the TP2 slices) -> V2's FP8-QPN8 kernels, against the
/// float64 reference `y.f32.bin` = x @ W_official^T. Opt-in: `ONECAT_DSV41_DENSE_OFFICIAL_DIR=<dir of op dirs>`.
fn check_official_op(sess: &Session, d: &Path, iters: usize) -> Result<()> {
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(d.join("meta.json"))?)?;
    let get = |k: &str| meta[k].as_u64().map(|v| v as usize).context(k.to_string());
    let (tag, n, k, m_ref) = (
        meta["tag"].as_str().unwrap_or("?").to_string(),
        get("n")?,
        get("k")?,
        get("m")?,
    );
    let split = match meta["tp2"].as_str().unwrap_or("rep") {
        "col" => TpSplit::Col,
        "row" => TpSplit::Row,
        _ => TpSplit::Replicated,
    };
    let codes = std::fs::read(d.join("fp8_codes.u8.bin"))?;
    let scales: Vec<f32> = std::fs::read(d.join("fp8_scale.e8m0.bin"))?
        .into_iter()
        .map(e8m0_to_f32)
        .collect();
    let x = read_u16(&d.join("x.f16.bin"))?;
    let y = read_f32(&d.join("y.f32.bin"))?;
    let stream = sess.compute_stream();
    let m_list = ms();
    let m_max = m_list.iter().copied().max().unwrap_or(64);
    let mut x64 = vec![0u16; m_max * k];
    for i in 0..m_max {
        let src = i % m_ref;
        x64[i * k..(i + 1) * k].copy_from_slice(&x[src * k..(src + 1) * k]);
    }
    let d_x = sess.alloc_buffer(x64.len() * 2)?;
    d_x.copy_from_host_slice(&x64, stream)?;
    let d_y = sess.alloc_buffer(m_max * n * 2)?;
    let ws = sess.alloc_buffer(64 << 20)?;
    // (label, slice, x column offset, y column offset)
    let mut cases: Vec<(String, Fp8Block32, usize, usize)> = vec![(
        "full".into(),
        Fp8Block32 {
            codes: codes.clone(),
            scales: scales.clone(),
            n,
            k,
        },
        0,
        0,
    )];
    if split != TpSplit::Replicated {
        for r in 0..2 {
            let q = slice_fp8_block32(&codes, &scales, n, k, split, r, 2)?;
            let (xo, yo) = match split {
                TpSplit::Col => (0, r * n / 2),
                _ => (r * k / 2, 0),
            };
            cases.push((format!("tp2_r{r}_{split:?}"), q, xo, yo));
        }
    }
    let mut row_partials: Vec<Vec<f32>> = Vec::new();
    for (label, q, xo, yo) in &cases {
        let mut store = DenseStore::new(Dsv41DenseFormat::Fp8Block32, DSV41_WO_A_GROUP_ROWS);
        let prefix = format!("official.{tag}.{label}");
        store.insert_fp8_block32(sess, &prefix, q, stream)?;
        let w = *store.get(&prefix).context("inserted")?;
        let LinearWeight::Fp8 {
            codes: dc,
            scales: dsc,
            ..
        } = w
        else {
            bail!("not FP8");
        };
        let want = fp8_qpn8_prepack(&q.codes, q.n, q.k)?;
        let mut c = vec![0u8; q.n * q.k];
        let mut sc = vec![0f32; q.scales.len()];
        ops_mem::memcpy_d2h_slice_async(&mut c, dc, stream)?;
        ops_mem::memcpy_d2h_slice_async(&mut sc, dsc, stream)?;
        ops_mem::stream_sync(stream)?;
        let cd = c.iter().zip(&want).filter(|(a, b)| a != b).count();
        let sd = sc
            .iter()
            .zip(&q.scales)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        // x slice for Row-split ranks: [m, k/2] from columns xo..
        let d_xs = sess.alloc_buffer(m_max * q.k * 2)?;
        let mut xs = vec![0u16; m_max * q.k];
        for i in 0..m_max {
            xs[i * q.k..(i + 1) * q.k].copy_from_slice(&x64[i * k + xo..i * k + xo + q.k]);
        }
        d_xs.copy_from_host_slice(&xs, stream)?;
        for &m in &m_list {
            w.forward(
                sess,
                d_xs.as_ptr(),
                d_y.as_mut_ptr(),
                m as i32,
                ws.as_mut_ptr(),
                ws.len(),
                stream,
            )?;
            ops_mem::stream_sync(stream)?;
            let mut yh = vec![0u16; m * q.n];
            ops_mem::memcpy_d2h_slice_async(&mut yh, DevicePtr::from_buf(&d_y), stream)?;
            ops_mem::stream_sync(stream)?;
            let yf: Vec<f32> = yh.iter().map(|&h| f16_to_f32(h)).collect();
            let mr = m.min(m_ref);
            // reference columns for this slice (Col: yo..yo+n/2; Row ranks are partial sums, checked as a pair)
            let mut want_y = vec![0f32; mr * q.n];
            for i in 0..mr {
                want_y[i * q.n..(i + 1) * q.n].copy_from_slice(&y[i * n + yo..i * n + yo + q.n]);
            }
            let (st, note) = if split == TpSplit::Row && label != "full" {
                if m == 8 {
                    row_partials.push(yf[..mr * q.n].to_vec());
                }
                (None, "row partial: checked as r0 + r1 below".to_string())
            } else {
                (Some(compare(&yf[..mr * q.n], &want_y)), String::new())
            };
            for _ in 0..10 {
                w.forward(
                    sess,
                    d_xs.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    ws.as_mut_ptr(),
                    ws.len(),
                    stream,
                )?;
            }
            let (e0, e1) = (Event::new(sess, true)?, Event::new(sess, true)?);
            e0.record(stream)?;
            for _ in 0..iters {
                w.forward(
                    sess,
                    d_xs.as_ptr(),
                    d_y.as_mut_ptr(),
                    m as i32,
                    ws.as_mut_ptr(),
                    ws.len(),
                    stream,
                )?;
            }
            e1.record(stream)?;
            e1.sync()?;
            let us = f64::from(Event::elapsed_us(&e0, &e1)?) / iters as f64;
            let wbytes = q.n * q.k + q.scales.len() * 4;
            println!(
                "OFFICIAL\t{tag}\t{label}\tm={m}\tn={}\tk={}\tmax_abs_vs_f64={}\trel_vs_f64={}\tus={us:.2}\t\
                 weight_GBps={:.1}\tgpu_bytes_vs_cpu: codes_diff={cd} scales_diff={sd} n_codes={}\t{note}",
                q.n,
                q.k,
                st.as_ref()
                    .map_or("-".into(), |s| format!("{:.3e}", s.max_abs)),
                st.as_ref().map_or("-".into(), |s| format!("{:.3e}", s.rel)),
                wbytes as f64 / (us * 1e3),
                q.n * q.k,
            );
        }
    }
    if row_partials.len() == 2 {
        let mr = 8.min(m_ref);
        let sum: Vec<f32> = row_partials[0]
            .iter()
            .zip(&row_partials[1])
            .map(|(a, b)| a + b)
            .collect();
        let st = compare(&sum, &y[..mr * n]);
        println!(
            "OFFICIAL\t{tag}\ttp2_row_sum\tm=8\tn={n}\tk={k}\tmax_abs_vs_f64={:.3e}\trel_vs_f64={:.3e}",
            st.max_abs, st.rel
        );
    }
    Ok(())
}

#[test]
fn dsv41_dense_official_fp8_vs_cpu() -> Result<()> {
    let Some(dir) = std::env::var_os("ONECAT_DSV41_DENSE_OFFICIAL_DIR") else {
        eprintln!("skip: ONECAT_DSV41_DENSE_OFFICIAL_DIR not set");
        return Ok(());
    };
    let dev: i32 = std::env::var("ONECAT_DENSE_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let iters: usize = std::env::var("ONECAT_DENSE_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let sess = Session::new(dev)?;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(&dir)?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("fp8_codes.u8.bin").is_file())
        .collect();
    dirs.sort();
    for d in &dirs {
        check_official_op(&sess, d, iters).with_context(|| format!("op {}", d.display()))?;
    }
    Ok(())
}
