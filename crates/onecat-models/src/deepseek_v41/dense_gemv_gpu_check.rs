// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — GPU check of the opt-in m8x FP8-QPN8 GEMV (`onecat_gemm_fp8_qpn8_m8x_sm70`) against the
// default M <= 8 kernels it replaces, on the DeepSeek-V4.1 TP4 per-rank shapes with random weights:
//   - bitwise identity of the FP16 output for M = 1..8 (single weight, multi-weight / multi-out, grouped2 wo_a,
//     shared gate_up + SiLU pair vs gemm + silu_and_mul), three repeats (tile counters reset), counters zero after;
//   - microbench of both (back-to-back launches, no graph) for the ring depths 2 / 4 / 6 and grids 80 / 160.
//
// m8p (`onecat_gemm_fp8_qpn8_m8p_sm70`, `ONECAT_DENSE_GEMV_KERNELS` contains `p`, the default) gets the same bit
// checks and its own timing variants. Timed loops rotate over weight copies (>= 24 MiB in all) so the 6 MiB L2
// cannot keep a weight between launches (as in the engine, where every layer has its own weights).
//
// Opt-in (does nothing otherwise): `ONECAT_DENSE_GEMV_GPU=<device>`, `ONECAT_DENSE_GEMV_KERNELS` (`p`, `x`, `x,p`). Optional `ONECAT_DENSE_ITERS` (default
// 200), `ONECAT_DENSE_GEMV_BLOCK` (block_n = block_k, default 32 = FP8_BLOCK32 dense store; 128 also valid),
// `ONECAT_DENSE_GEMV_SHAPES` (comma list of shape names). Prints one TSV line per (shape, M, variant).

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::norm_hc as ops_norm;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, OnecatDenseLinearExDesc, OnecatDtype,
    OnecatGemmFp8Desc, OnecatGemmFp8M8xDesc, OnecatQuantLayout, OnecatStream, Session,
};

use super::types::DSV41_SWIGLU_LIMIT;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Single,
    Multi,
    Grouped2,
    SiluPair,
}

struct Shape {
    name: &'static str,
    kind: Kind,
    w_n: &'static [i32],
    k: i32,
}

// TP4 per-rank shapes (hidden 5120): q_lora 1280, kv 512, 64 local heads x 128, idx 8 x 128,
// wo_a 2 groups x 1024 over 4096, shared inter 576.
const SHAPES: &[Shape] = &[
    Shape {
        name: "sh_gate_up",
        kind: Kind::Single,
        w_n: &[1152],
        k: 5120,
    },
    Shape {
        name: "qkv_fused",
        kind: Kind::Multi,
        w_n: &[1280, 512],
        k: 5120,
    },
    Shape {
        name: "wq_b",
        kind: Kind::Single,
        w_n: &[8192],
        k: 1280,
    },
    Shape {
        name: "wq_b_idx",
        kind: Kind::Multi,
        w_n: &[8192, 1024],
        k: 1280,
    },
    Shape {
        name: "wo_a_g2",
        kind: Kind::Grouped2,
        w_n: &[2048],
        k: 4096,
    },
    Shape {
        name: "wo_b",
        kind: Kind::Single,
        w_n: &[5120],
        k: 2048,
    },
    Shape {
        name: "sh_gate_up_silu",
        kind: Kind::SiluPair,
        w_n: &[1152],
        k: 5120,
    },
    Shape {
        name: "sh_down",
        kind: Kind::Single,
        w_n: &[5120],
        k: 576,
    },
    Shape {
        name: "wkv",
        kind: Kind::Single,
        w_n: &[512],
        k: 5120,
    },
    Shape {
        name: "idx_wq_b",
        kind: Kind::Single,
        w_n: &[1024],
        k: 1280,
    },
];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// FP8 E4M3 byte with exponent <= 7 (never NaN / huge).
    fn fp8(&mut self) -> u8 {
        (self.next() as u8) & 0xBF
    }
    /// FP16 in +-[2^-5, 1).
    fn f16(&mut self) -> u16 {
        let r = self.next();
        let s = ((r >> 20) & 1) as u16;
        let e = 10 + (r % 5) as u16;
        let mant = ((r >> 32) & 0x3FF) as u16;
        (s << 15) | (e << 10) | mant
    }
    /// Block scale in [2^-9, 2^-5).
    fn scale(&mut self) -> f32 {
        let r = self.next();
        (2f32).powi(-9 + (r % 4) as i32) * (1.0 + ((r >> 16) & 0xFF) as f32 / 256.0)
    }
}

struct Bufs {
    x: DeviceBuffer,
    /// [copy][weight]; copy 0 for the bit checks, all copies in rotation for timing.
    codes: Vec<Vec<DeviceBuffer>>,
    scales: Vec<Vec<DeviceBuffer>>,
    y_ref: DeviceBuffer,
    y_x: DeviceBuffer,
    tmp: DeviceBuffer,
    ws_ref: DeviceBuffer,
    ws_x: DeviceBuffer,
    ctr: DeviceBuffer,
}

fn total_n(s: &Shape) -> i32 {
    s.w_n.iter().sum()
}

/// Output columns per token row (all outputs concatenated in `y`).
fn out_cols(s: &Shape) -> i32 {
    if s.kind == Kind::SiluPair {
        total_n(s) / 2
    } else {
        total_n(s)
    }
}

/// Output pointers for the multi-out kernels: output i starts after the previous outputs' `m x n_i` blocks.
fn out_ptrs(s: &Shape, y: &DeviceBuffer, m: i32) -> Vec<*mut c_void> {
    let mut off = 0usize;
    let mut v = Vec::new();
    for &n in s.w_n {
        v.push(DeviceMutPtr::from_buf_offset(y, off).as_mut_ptr());
        off += (m as usize) * (n as usize) * 2;
    }
    v
}

fn run_ref(
    sess: &Session,
    s: &Shape,
    b: &Bufs,
    copy: usize,
    m: i32,
    blk: i32,
    stream: OnecatStream,
) -> Result<()> {
    let codes: Vec<*const c_void> = b.codes[copy].iter().map(|c| c.as_ptr()).collect();
    let scales: Vec<*const c_void> = b.scales[copy].iter().map(|c| c.as_ptr()).collect();
    let single = |out: *mut c_void, n: i32| OnecatGemmFp8Desc {
        input: b.x.as_ptr(),
        weight_codes: codes[0],
        weight_scales: scales[0],
        bias: ptr::null(),
        output: out,
        workspace: b.ws_ref.as_mut_ptr(),
        workspace_bytes: b.ws_ref.len(),
        m,
        n,
        k: s.k,
        block_n: blk,
        block_k: blk,
        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
    };
    match s.kind {
        Kind::Single => {
            ops_linear::gemm_fp8(sess, &single(b.y_ref.as_mut_ptr(), total_n(s)), stream)
        }
        Kind::Grouped2 => ops_linear::gemm_fp8_grouped2_sm70(
            sess,
            &OnecatGemmFp8Desc {
                workspace: ptr::null_mut(),
                workspace_bytes: 0,
                ..single(b.y_ref.as_mut_ptr(), total_n(s))
            },
            stream,
        ),
        Kind::SiluPair => {
            ops_linear::gemm_fp8(sess, &single(b.tmp.as_mut_ptr(), total_n(s)), stream)?;
            ops_norm::silu_and_mul_fp16(
                DevicePtr::from_buf(&b.tmp),
                DeviceMutPtr::from_buf(&b.y_ref),
                m,
                total_n(s) / 2,
                DSV41_SWIGLU_LIMIT,
                stream,
            )
        }
        Kind::Multi => {
            let outs = out_ptrs(s, &b.y_ref, m);
            ops_linear::dense_linear_ex(
                sess,
                &OnecatDenseLinearExDesc {
                    a_fp16: b.x.as_ptr(),
                    w_codes: codes.as_ptr(),
                    w_scales: scales.as_ptr(),
                    outputs: outs.as_ptr(),
                    w_n_list: s.w_n.as_ptr(),
                    out_n_list: s.w_n.as_ptr(),
                    workspace: b.ws_ref.as_mut_ptr(),
                    workspace_bytes: b.ws_ref.len(),
                    num_weights: s.w_n.len() as i32,
                    num_outs: s.w_n.len() as i32,
                    m,
                    k: s.k,
                    block_n: blk,
                    block_k: blk,
                    weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
                    layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                    ..Default::default()
                },
                stream,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_x(
    sess: &Session,
    s: &Shape,
    b: &Bufs,
    copy: usize,
    m: i32,
    blk: i32,
    (kernel_p, ctas, depth): (bool, i32, i32),
    stream: OnecatStream,
) -> Result<bool> {
    let codes: Vec<*const c_void> = b.codes[copy].iter().map(|c| c.as_ptr()).collect();
    let scales: Vec<*const c_void> = b.scales[copy].iter().map(|c| c.as_ptr()).collect();
    let outs = if s.kind == Kind::Multi {
        out_ptrs(s, &b.y_x, m)
    } else {
        vec![b.y_x.as_mut_ptr()]
    };
    let desc = OnecatGemmFp8M8xDesc {
        input: b.x.as_ptr(),
        w_codes: codes.as_ptr(),
        w_scales: scales.as_ptr(),
        outputs: outs.as_ptr(),
        w_n_list: s.w_n.as_ptr(),
        out_n_list: if s.kind == Kind::Multi {
            s.w_n.as_ptr()
        } else {
            ptr::null()
        },
        workspace: b.ws_x.as_mut_ptr(),
        workspace_bytes: b.ws_x.len(),
        counters: b.ctr.as_mut_ptr().cast::<u32>(),
        counters_len: (b.ctr.len() / 4) as i32,
        num_weights: s.w_n.len() as i32,
        num_outs: outs.len() as i32,
        m,
        k: s.k,
        block_n: blk,
        block_k: blk,
        grouped2: i32::from(s.kind == Kind::Grouped2),
        silu_inter: if s.kind == Kind::SiluPair {
            total_n(s) / 2
        } else {
            0
        },
        silu_limit: DSV41_SWIGLU_LIMIT,
        ctas,
        depth,
    };
    if kernel_p {
        ops_linear::gemm_fp8_qpn8_m8p_sm70(sess, &desc, stream)
    } else {
        ops_linear::gemm_fp8_qpn8_m8x_sm70(sess, &desc, stream)
    }
}

fn read_y(y: &DeviceBuffer, elems: usize, stream: OnecatStream) -> Result<Vec<u16>> {
    let mut h = vec![0u16; elems];
    ops_mem::memcpy_d2h_slice_async(&mut h, DevicePtr::from_buf(y), stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(h)
}

fn time_us(
    sess: &Session,
    iters: usize,
    stream: OnecatStream,
    mut f: impl FnMut() -> Result<()>,
) -> Result<f64> {
    for _ in 0..10 {
        f()?;
    }
    let (e0, e1) = (Event::new(sess, true)?, Event::new(sess, true)?);
    e0.record(stream)?;
    for _ in 0..iters {
        f()?;
    }
    e1.record(stream)?;
    e1.sync()?;
    Ok(f64::from(Event::elapsed_us(&e0, &e1)?) / iters as f64)
}

#[test]
fn dsv41_dense_gemv_m8x_vs_default() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_DENSE_GEMV_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_DENSE_GEMV_GPU not set");
        return Ok(());
    };
    let iters: usize = std::env::var("ONECAT_DENSE_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(200);
    let blk: i32 = std::env::var("ONECAT_DENSE_GEMV_BLOCK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let only: Option<Vec<String>> = std::env::var("ONECAT_DENSE_GEMV_SHAPES")
        .ok()
        .map(|v| v.split(',').map(str::to_string).collect());
    let kernels = std::env::var("ONECAT_DENSE_GEMV_KERNELS").unwrap_or_else(|_| "p".to_string());
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut mismatches_total = 0usize;
    for s in SHAPES {
        if only
            .as_ref()
            .is_some_and(|o| !o.iter().any(|n| n == s.name))
        {
            continue;
        }
        let k = s.k as usize;
        let xs = if s.kind == Kind::Grouped2 { 2 } else { 1 };
        let x: Vec<u16> = (0..xs * 8 * k).map(|_| rng.f16()).collect();
        let mut codes = Vec::new();
        let mut scales = Vec::new();
        let mut wbytes = 0usize;
        for &n in s.w_n {
            let n = n as usize;
            let c: Vec<u8> = (0..n * k).map(|_| rng.fp8()).collect();
            let nsc = n.div_ceil(blk as usize) * k.div_ceil(blk as usize);
            let sc: Vec<f32> = (0..nsc).map(|_| rng.scale()).collect();
            wbytes += n * k + nsc * 4;
            let dc = sess.alloc_buffer(c.len())?;
            dc.copy_from_host_slice(&c, stream)?;
            let ds = sess.alloc_buffer(sc.len() * 4)?;
            ds.copy_from_host_slice(&sc, stream)?;
            codes.push(dc);
            scales.push(ds);
        }
        // Weight copies for timing: >= 24 MiB in all (4x the L2), at most 8.
        let copies = (24usize << 20).div_ceil(wbytes).clamp(1, 8);
        let mut codes = vec![codes];
        let mut scales = vec![scales];
        for _ in 1..copies {
            let mut cc = Vec::new();
            let mut ss = Vec::new();
            for (c0, s0) in codes[0].iter().zip(&scales[0]) {
                let dc = sess.alloc_buffer(c0.len())?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&dc),
                    DevicePtr::from_buf(c0),
                    c0.len(),
                    stream,
                )?;
                let ds = sess.alloc_buffer(s0.len())?;
                ops_mem::memcpy_d2d_async(
                    DeviceMutPtr::from_buf(&ds),
                    DevicePtr::from_buf(s0),
                    s0.len(),
                    stream,
                )?;
                cc.push(dc);
                ss.push(ds);
            }
            codes.push(cc);
            scales.push(ss);
        }
        let n_tot = total_n(s) as usize;
        let d_x = sess.alloc_buffer(x.len() * 2)?;
        d_x.copy_from_host_slice(&x, stream)?;
        let b = Bufs {
            x: d_x,
            codes,
            scales,
            y_ref: sess.alloc_buffer(8 * n_tot * 2)?,
            y_x: sess.alloc_buffer(8 * n_tot * 2)?,
            tmp: sess.alloc_buffer(8 * n_tot * 2)?,
            ws_ref: sess.alloc_buffer(64 << 20)?,
            ws_x: sess.alloc_buffer(8 << 20)?,
            ctr: sess.alloc_buffer(4096 * 4)?,
        };
        b.ctr.memset(0, stream)?;
        ops_mem::stream_sync(stream)?;
        for m in 1..=8i32 {
            let elems = (m as usize) * out_cols(s) as usize;
            b.y_ref.memset(0, stream)?;
            run_ref(&sess, s, &b, 0, m, blk, stream)?;
            let want = read_y(&b.y_ref, elems, stream)?;
            let mut rot = 0usize;
            let ref_us = time_us(&sess, iters, stream, || {
                rot += 1;
                run_ref(&sess, s, &b, rot % copies, m, blk, stream)
            })?;
            let gbps = |us: f64| wbytes as f64 / us / 1e3;
            let mut line = format!(
                "M8\t{}\tm={m}\tn={n_tot}\tk={k}\tblk={blk}\tcopies={copies}\tref_us={ref_us:.2}\tref_GBps={:.0}",
                s.name,
                gbps(ref_us)
            );
            for (tag, kernel_p, variants) in [
                ("x", false, [(160, 2), (160, 4), (160, 6), (80, 4)]),
                ("p", true, [(0, 2), (0, 4), (80, 4), (120, 4)]),
            ] {
                if !kernels.split(',').any(|k| k.trim() == tag) {
                    continue;
                }
                // Bits: 3 repeats with the default knobs (x also checks its counters).
                let mut mism = 0usize;
                let mut covered = true;
                for rep in 0..3 {
                    b.y_x.memset(0xFF, stream)?;
                    if !run_x(&sess, s, &b, 0, m, blk, (kernel_p, 0, 4), stream)? {
                        covered = false;
                        break;
                    }
                    let got = read_y(&b.y_x, elems, stream)?;
                    let d = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    if d > 0 && rep == 0 {
                        let i = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                        eprintln!(
                            "MISMATCH {tag} {} m={m}: {d}/{elems} first at {i}: got {:#06x} want {:#06x}",
                            s.name, got[i], want[i]
                        );
                    }
                    mism += d;
                }
                let mut ctr_h = vec![0u32; 4096];
                ops_mem::memcpy_d2h_slice_async(&mut ctr_h, DevicePtr::from_buf(&b.ctr), stream)?;
                ops_mem::stream_sync(stream)?;
                let ctr_nonzero = ctr_h.iter().filter(|&&c| c != 0).count();
                mismatches_total += mism + ctr_nonzero;
                line += &format!(
                    "\t{tag}:covered={covered}/bit_mismatch={mism}/ctr_nonzero={ctr_nonzero}"
                );
                if !covered {
                    continue;
                }
                for (ctas, depth) in variants {
                    let mut rot = 0usize;
                    let us = time_us(&sess, iters, stream, || {
                        rot += 1;
                        run_x(
                            &sess,
                            s,
                            &b,
                            rot % copies,
                            m,
                            blk,
                            (kernel_p, ctas, depth),
                            stream,
                        )
                        .map(|_| ())
                    })?;
                    // Every variant must give the same bits (grid and ring depth only move work).
                    b.y_x.memset(0xFF, stream)?;
                    run_x(&sess, s, &b, 0, m, blk, (kernel_p, ctas, depth), stream)?;
                    let got = read_y(&b.y_x, elems, stream)?;
                    let d = got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    mismatches_total += d;
                    line += &format!(
                        "\t{tag}_c{ctas}_d{depth}_us={us:.2}/{:.0}GBps/{:.2}x/mism={d}",
                        gbps(us),
                        ref_us / us
                    );
                }
            }
            println!("{line}");
        }
    }
    if mismatches_total > 0 {
        bail!("m8x/m8p: {mismatches_total} mismatching outputs / non-zero counters");
    }
    Ok(())
}
