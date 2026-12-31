// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 dense-op GPU check, part 2: official FP8_BLOCK32 bytes (Option X) against
// float64 references (moved out of dense_gpu_check.rs unchanged; LOC cap). Opt-in as documented below.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Event, Session};
use onecat_weights::dense_requant::{
    Fp8Block32, TpSplit, e8m0_to_f32, fp8_qpn8_prepack, slice_fp8_block32,
};
use onecat_weights::gguf_dequant::f16_to_f32;

use crate::LinearWeight;

use super::dense_fmt::{DSV41_WO_A_GROUP_ROWS, DenseStore, Dsv41DenseFormat};
use super::dense_gpu_check::{compare, ms, read_f32, read_u16};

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

/// Option X on one GPU, TP4 emulated rank by rank: `DenseStore::load_official_layer` for ranks 0..4 of
/// `ONECAT_DSV41_OPTX_LAYER` (default 20) from `ONECAT_DSV41_OFFICIAL_DENSE_DIR`; per tensor the device bytes
/// must equal the CPU FP8-QPN8 twin (FP16: the host bytes) and `y = x @ W^T` (M = 8) is compared with the float64
/// product of the FULL official tensor: Col / replicated ranks against their output columns, gate_up against
/// [w1 cols of r; w3 cols of r], Row ranks summed over the 4 ranks.
#[test]
fn dsv41_dense_option_x_tp4_vs_f64() -> Result<()> {
    use onecat_weights::official_dense::{
        OfficialDenseSource, OfficialDenseTensor, dequant_fp8_block32_f64,
    };
    let Some(dir) = std::env::var_os("ONECAT_DSV41_OFFICIAL_DENSE_DIR") else {
        eprintln!("skip: ONECAT_DSV41_OFFICIAL_DENSE_DIR not set");
        return Ok(());
    };
    let dev: i32 = std::env::var("ONECAT_DENSE_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let layer: usize = std::env::var("ONECAT_DSV41_OPTX_LAYER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(20);
    const TP: usize = 4;
    const M: usize = 8;
    let src = OfficialDenseSource::open(Path::new(&dir))?;
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let lp = format!("layers.{layer}");

    // x per input width (deterministic, FP16), and the float64 reference of each FULL official tensor.
    let x_for = |k: usize| -> Vec<u16> {
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ k as u64;
        (0..M * k)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                onecat_weights::gguf_dequant::f32_to_f16(v)
            })
            .collect()
    };
    let ref_full = |w: &[f64], n: usize, k: usize| -> Vec<f64> {
        let x = x_for(k);
        let mut y = vec![0f64; M * n];
        for i in 0..M {
            let xr: Vec<f64> = x[i * k..(i + 1) * k]
                .iter()
                .map(|&h| f64::from(f16_to_f32(h)))
                .collect();
            for r in 0..n {
                y[i * n + r] = xr
                    .iter()
                    .zip(&w[r * k..(r + 1) * k])
                    .map(|(a, b)| a * b)
                    .sum();
            }
        }
        y
    };
    let mut refs: std::collections::BTreeMap<String, (usize, usize, Vec<f64>)> = Default::default();
    let ranks0 = src.layer_rank(layer, TP, 0)?;
    for t in &ranks0 {
        let name = t
            .prefix()
            .strip_prefix(&format!("{lp}."))
            .unwrap_or("")
            .to_string();
        let srcs: Vec<&str> = match name.as_str() {
            "ffn.shared_experts.gate_up_proj" => {
                vec!["ffn.shared_experts.w1", "ffn.shared_experts.w3"]
            }
            "ffn.shared_experts.down_proj" => vec!["ffn.shared_experts.w2"],
            other => vec![other],
        };
        for s in srcs {
            let full = format!("{lp}.{s}");
            let (n, k, w) = match t {
                OfficialDenseTensor::Fp8 { .. } => {
                    let q = src.read_fp8(&full)?;
                    (q.n, q.k, dequant_fp8_block32_f64(&q))
                }
                OfficialDenseTensor::Fp16 { .. } => {
                    let (n, k, d) = src.read_fp16(&full)?;
                    (n, k, d.iter().map(|&h| f64::from(f16_to_f32(h))).collect())
                }
            };
            refs.insert(s.to_string(), (n, k, ref_full(&w, n, k)));
        }
    }

    let d_y = sess.alloc_buffer(M * 32768 * 2)?;
    let ws = sess.alloc_buffer(64 << 20)?;
    let mut row_sums: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    let (mut worst_rel, mut byte_diffs) = (0f64, 0usize);
    for rank in 0..TP {
        let mut store = DenseStore::new(Dsv41DenseFormat::Fp8Block32, DSV41_WO_A_GROUP_ROWS);
        let n_ins = store.load_official_layer(&sess, &src, layer, TP, rank, stream)?;
        let host = src.layer_rank(layer, TP, rank)?;
        if n_ins != host.len() {
            bail!("inserted {n_ins} != {}", host.len());
        }
        for t in &host {
            let prefix = t.prefix();
            let name = prefix.strip_prefix(&format!("{lp}.")).unwrap_or("");
            let w = *store.get(prefix).context("inserted")?;
            // device bytes vs host
            let (n, k, split, diff) = match (t, w) {
                (
                    OfficialDenseTensor::Fp8 { w: q, split, .. },
                    LinearWeight::Fp8 {
                        codes: dc,
                        scales: dsc,
                        ..
                    },
                ) => {
                    let want = fp8_qpn8_prepack(&q.codes, q.n, q.k)?;
                    let mut c = vec![0u8; q.n * q.k];
                    let mut sc = vec![0f32; q.scales.len()];
                    ops_mem::memcpy_d2h_slice_async(&mut c, dc, stream)?;
                    ops_mem::memcpy_d2h_slice_async(&mut sc, dsc, stream)?;
                    ops_mem::stream_sync(stream)?;
                    let d = c.iter().zip(&want).filter(|(a, b)| a != b).count()
                        + sc.iter()
                            .zip(&q.scales)
                            .filter(|(a, b)| a.to_bits() != b.to_bits())
                            .count();
                    (q.n, q.k, *split, d)
                }
                (
                    OfficialDenseTensor::Fp16 {
                        rows, cols, data, ..
                    },
                    LinearWeight::Fp16 { weight, .. },
                ) => {
                    let mut h = vec![0u16; rows * cols];
                    ops_mem::memcpy_d2h_slice_async(&mut h, weight, stream)?;
                    ops_mem::stream_sync(stream)?;
                    let d = h.iter().zip(data).filter(|(a, b)| a != b).count();
                    (*rows, *cols, TpSplit::Replicated, d)
                }
                (_, other) => bail!("{prefix}: unexpected device weight {other:?}"),
            };
            byte_diffs += diff;
            // input slice of this rank
            let full_k = match split {
                TpSplit::Row => k * TP,
                _ => k,
            };
            let x = x_for(full_k);
            let xo = if split == TpSplit::Row { rank * k } else { 0 };
            let mut xs = vec![0u16; M * k];
            for i in 0..M {
                xs[i * k..(i + 1) * k].copy_from_slice(&x[i * full_k + xo..i * full_k + xo + k]);
            }
            let d_x = sess.alloc_buffer(xs.len() * 2)?;
            d_x.copy_from_host_slice(&xs, stream)?;
            w.forward(
                &sess,
                d_x.as_ptr(),
                d_y.as_mut_ptr(),
                M as i32,
                ws.as_mut_ptr(),
                ws.len(),
                stream,
            )?;
            let mut yh = vec![0u16; M * n];
            ops_mem::memcpy_d2h_slice_async(&mut yh, DevicePtr::from_buf(&d_y), stream)?;
            ops_mem::stream_sync(stream)?;
            let y: Vec<f64> = yh.iter().map(|&h| f64::from(f16_to_f32(h))).collect();
            // reference columns of this rank
            let pick = |key: &str, c0: usize, cn: usize| -> Vec<f64> {
                let (fnn, _, yr) = &refs[key];
                (0..M)
                    .flat_map(|i| yr[i * fnn + c0..i * fnn + c0 + cn].iter().copied())
                    .collect()
            };
            let want: Option<Vec<f64>> = match (name, split) {
                ("ffn.shared_experts.gate_up_proj", _) => {
                    let half = n / 2;
                    let a = pick("ffn.shared_experts.w1", rank * half, half);
                    let b = pick("ffn.shared_experts.w3", rank * half, half);
                    Some(
                        (0..M)
                            .flat_map(|i| {
                                a[i * half..(i + 1) * half]
                                    .iter()
                                    .chain(&b[i * half..(i + 1) * half])
                                    .copied()
                                    .collect::<Vec<_>>()
                            })
                            .collect(),
                    )
                }
                (_, TpSplit::Row) => {
                    let key = if name == "ffn.shared_experts.down_proj" {
                        "ffn.shared_experts.w2"
                    } else {
                        name
                    };
                    let acc = row_sums
                        .entry(key.to_string())
                        .or_insert_with(|| vec![0f64; M * n]);
                    for (a, v) in acc.iter_mut().zip(&y) {
                        *a += v;
                    }
                    None
                }
                (_, TpSplit::Col) => Some(pick(name, rank * n, n)),
                (_, TpSplit::Replicated) => Some(pick(name, 0, n)),
            };
            let st = want.as_ref().map(|wv| {
                let g: Vec<f32> = y.iter().map(|&v| v as f32).collect();
                let w32: Vec<f32> = wv.iter().map(|&v| v as f32).collect();
                compare(&g, &w32)
            });
            if let Some(s) = &st {
                worst_rel = worst_rel.max(s.rel);
            }
            println!(
                "OPTX\t{lp}\tr{rank}/{TP}\t{name}\t{split:?}\tn={n}\tk={k}\tdevice_byte_diffs={diff}\t\
                 max_abs_vs_f64={}\trel_vs_f64={}",
                st.as_ref()
                    .map_or("-".into(), |s| format!("{:.3e}", s.max_abs)),
                st.as_ref()
                    .map_or("row partial".into(), |s| format!("{:.3e}", s.rel)),
            );
        }
        drop(store);
    }
    for (key, sum) in &row_sums {
        let (fnn, _, yr) = &refs[key.as_str()];
        let g: Vec<f32> = sum.iter().map(|&v| v as f32).collect();
        let w32: Vec<f32> = yr.iter().map(|&v| v as f32).collect();
        let s = compare(&g, &w32);
        worst_rel = worst_rel.max(s.rel);
        println!(
            "OPTX\t{lp}\tsum_r0..r3\t{key}\tRow\tn={fnn}\tmax_abs_vs_f64={:.3e}\trel_vs_f64={:.3e}",
            s.max_abs, s.rel
        );
    }
    println!(
        "OPTX\t{lp}\tSUMMARY\tdevice_byte_diffs={byte_diffs}\tworst_rel_vs_f64={worst_rel:.3e}"
    );
    if byte_diffs != 0 || worst_rel > 5e-3 {
        bail!("option X TP4 check failed: byte diffs {byte_diffs}, worst rel {worst_rel:.3e}");
    }
    Ok(())
}
