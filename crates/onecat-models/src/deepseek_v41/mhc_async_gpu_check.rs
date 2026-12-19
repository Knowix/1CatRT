// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — GPU check of W15 #1 (`ONECAT_DSV41_MHC_SINK_ASYNC`): a chain of decode mHC
// transitions shaped like the forward (attention transition with an FP16 block output, FFN
// transition with an FP32 block output, pre_a/pre_b ping-pong, two weight sets), each followed by
// a fake "block" on the main stream (copy of the collapse output into the next block output, plus
// a pad copy that stands in for the block's time). Compared, bit for bit, against the fused path:
//   - eager: fused chain vs side-stream chain (`mhc_async::MhcSinkAsync`, real fork/join), for
//     W15 #1 alone and #1 + #2 (tail kernel);
//   - graph: the side-stream chain captured into a CUDA graph (state reset copies inside the
//     graph), replayed, vs the eager fused chain. This checks the fork/join capture.
// Then times: each kernel alone (fused transition, part 0/1/2) and the chain per transition
// (fused vs side stream, eager and graph).
//
// Opt-in (does nothing otherwise): `ONECAT_MHC_ASYNC_GPU=<device>`. Optional `ONECAT_MHC_ITERS`
// (default 200), `ONECAT_MHC_PAD_KIB` (pad copy per block, default 8192), `ONECAT_MHC_CHAIN`
// (transitions per chain, default 12). Prints one TSV line per check / timing.

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, Event, GraphCache, OnecatHcTransitionDesc, OnecatStream,
    Session,
};

use super::mhc_async::MhcSinkAsync;
use super::types::{DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS};

const H: usize = 5120;
const MAXM: usize = 8;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// Uniform in [lo, hi).
    fn uni(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
    fn f16(&mut self, lo: f32, hi: f32) -> u16 {
        f32_to_f16(self.uni(lo, hi))
    }
}

/// Round-to-nearest-even f32 -> f16 bits (normal range only; inputs here are small).
fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let a = f32::from_bits(b & 0x7FFF_FFFF);
    if a < 6.2e-5 {
        return sign;
    }
    let e = ((a.to_bits() >> 23) as i32) - 127 + 15;
    let m = a.to_bits() & 0x7F_FFFF;
    let mut h = ((e as u32) << 10) | (m >> 13);
    let rest = m & 0x1FFF;
    if rest > 0x1000 || (rest == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    sign | h as u16
}

struct Weights {
    fn_w: DeviceBuffer,   // [24, 4H] fp16
    scale: DeviceBuffer,  // [3] f32
    base: DeviceBuffer,   // [24] f32
    norm_w: DeviceBuffer, // [H] fp16
}

/// Mutable chain state (device) + its initial copy.
struct State {
    hidden: DeviceBuffer,   // [MAXM, 4, H] f32
    pre_a: DeviceBuffer,    // [MAXM, 4] f32
    pre_b: DeviceBuffer,    // [MAXM, 4] f32
    post: DeviceBuffer,     // [MAXM, 4] f32
    comb: DeviceBuffer,     // [MAXM, 16] f32
    block_in: DeviceBuffer, // [MAXM, H] fp16
    out16: DeviceBuffer,    // [MAXM, H] fp16 (attention block output)
}

struct Fixed {
    out32: DeviceBuffer, // [MAXM, H] f32 (FFN block output, constant)
    cbuf: DeviceBuffer,  // [MAXM, H] f32
    ws: DeviceBuffer,    // mixes workspace
    pad_src: DeviceBuffer,
    pad_dst: DeviceBuffer,
    w: [Weights; 2],
}

fn upload_f32(sess: &Session, v: &[f32], s: OnecatStream) -> Result<DeviceBuffer> {
    let d = sess.alloc_buffer(v.len() * 4)?;
    d.copy_from_host_slice(v, s)?;
    Ok(d)
}
fn upload_u16(sess: &Session, v: &[u16], s: OnecatStream) -> Result<DeviceBuffer> {
    let d = sess.alloc_buffer(v.len() * 2)?;
    d.copy_from_host_slice(v, s)?;
    Ok(d)
}

fn bufs_of(st: &State) -> [&DeviceBuffer; 7] {
    [
        &st.hidden,
        &st.pre_a,
        &st.pre_b,
        &st.post,
        &st.comb,
        &st.block_in,
        &st.out16,
    ]
}

fn copy_state(dst: &State, src: &State, s: OnecatStream) -> Result<()> {
    for (d, x) in bufs_of(dst).iter().zip(bufs_of(src)) {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(d),
            DevicePtr::from_buf(x),
            x.len(),
            s,
        )?;
    }
    Ok(())
}

fn read_bits(st: &State, s: OnecatStream) -> Result<Vec<Vec<u8>>> {
    let mut out = Vec::new();
    for b in bufs_of(st) {
        let mut h = vec![0u8; b.len()];
        ops_mem::memcpy_d2h_slice_async(&mut h, DevicePtr::from_buf(b), s)?;
        out.push(h);
    }
    ops_mem::stream_sync(s)?;
    Ok(out)
}

/// Transition `i` of the chain: even = attention (FP16 block out, pre_b -> pre_a, weights 0),
/// odd = FFN (FP32 block out, pre_a -> pre_b, weights 1). Same field wiring as moe.rs.
fn desc(st: &State, fx: &Fixed, i: usize, m: i32) -> OnecatHcTransitionDesc {
    let attn = i.is_multiple_of(2);
    let w = &fx.w[i % 2];
    let (cpre, opre) = if attn {
        (&st.pre_b, &st.pre_a)
    } else {
        (&st.pre_a, &st.pre_b)
    };
    OnecatHcTransitionDesc {
        prev_block_out: if attn {
            st.out16.as_ptr()
        } else {
            fx.out32.as_ptr()
        },
        hidden_inout_fp32: DeviceMutPtr::from_buf(&st.hidden).as_typed_mut_ptr::<f32>(),
        prev_post_fp32: DevicePtr::from_buf(&st.post).as_typed_ptr::<f32>(),
        prev_comb_fp32: DevicePtr::from_buf(&st.comb).as_typed_ptr::<f32>(),
        collapse_pre_fp32: DevicePtr::from_buf(cpre).as_typed_ptr::<f32>(),
        collapse_norm_w_fp16: w.norm_w.as_ptr(),
        collapse_out_fp16: st.block_in.as_mut_ptr(),
        collapse_cbuf_fp32: DeviceMutPtr::from_buf(&fx.cbuf).as_typed_mut_ptr::<f32>(),
        collapse_inv_rms_fp32: DeviceMutPtr::from_buf(&fx.ws).as_typed_mut_ptr::<f32>(),
        next_fn_weight_fp16: w.fn_w.as_ptr(),
        next_scale_fp32: DevicePtr::from_buf(&w.scale).as_typed_ptr::<f32>(),
        next_base_fp32: DevicePtr::from_buf(&w.base).as_typed_ptr::<f32>(),
        out_pre_fp32: DeviceMutPtr::from_buf(opre).as_typed_mut_ptr::<f32>(),
        out_post_fp32: DeviceMutPtr::from_buf(&st.post).as_typed_mut_ptr::<f32>(),
        out_comb_fp32: DeviceMutPtr::from_buf(&st.comb).as_typed_mut_ptr::<f32>(),
        ws_mixes_fp32: DeviceMutPtr::from_buf_offset(&fx.ws, MAXM * 4 * 4)
            .as_typed_mut_ptr::<f32>(),
        num_tokens: m,
        hidden_size: H as i32,
        prev_block_out_fp32: !attn,
        norm_eps: DSV41_RMS_EPS,
        hc_eps: DSV41_HC_EPS,
        sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
    }
}

/// Fake block on the main stream: next attention block output = this collapse output (keeps the
/// chain data-dependent), plus the pad copy (block time).
fn block(st: &State, fx: &Fixed, m: i32, pad: usize, s: OnecatStream) -> Result<()> {
    ops_mem::memcpy_d2d_async(
        DeviceMutPtr::from_buf(&st.out16),
        DevicePtr::from_buf(&st.block_in),
        m as usize * H * 2,
        s,
    )?;
    if pad > 0 {
        ops_mem::memcpy_d2d_async(
            DeviceMutPtr::from_buf(&fx.pad_dst),
            DevicePtr::from_buf(&fx.pad_src),
            pad,
            s,
        )?;
    }
    Ok(())
}

fn chain(
    st: &State,
    fx: &Fixed,
    side: Option<&MhcSinkAsync>,
    m: i32,
    len: usize,
    pad: usize,
    s: OnecatStream,
) -> Result<()> {
    for i in 0..len {
        let d = desc(st, fx, i, m);
        match side {
            Some(a) => {
                if !a.transition(&d, s)? {
                    bail!("mhc_async: proj80 shape unsupported at m={m}");
                }
            }
            None => ops_mhc::hc_transition_fp32(&d, s)?,
        }
        block(st, fx, m, pad, s)?;
    }
    if let Some(a) = side {
        a.join(s)?;
    }
    Ok(())
}

fn time_us(
    sess: &Session,
    iters: usize,
    s: OnecatStream,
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

fn mismatches(a: &[Vec<u8>], b: &[Vec<u8>], m: usize) -> [usize; 7] {
    // Bytes per token row of each state buffer: hidden, pre_a, pre_b, post, comb, block_in, out16.
    let row = [4 * H * 4, 16, 16, 16, 64, H * 2, H * 2];
    let mut out = [0usize; 7];
    for k in 0..7 {
        let n = row[k] * m;
        let es = if k == 5 || k == 6 { 2 } else { 4 };
        out[k] = a[k][..n]
            .chunks(es)
            .zip(b[k][..n].chunks(es))
            .filter(|(x, y)| x != y)
            .count();
    }
    out
}

#[test]
fn dsv41_mhc_sink_async_vs_fused() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_MHC_ASYNC_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_MHC_ASYNC_GPU not set");
        return Ok(());
    };
    let env = |k: &str, d: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(d)
    };
    let iters = env("ONECAT_MHC_ITERS", 200);
    let pad = env("ONECAT_MHC_PAD_KIB", 8192) * 1024;
    let len = env("ONECAT_MHC_CHAIN", 12).max(2);
    let sess = Session::new(dev)?;
    let s = sess.compute_stream();
    let mut rng = Rng(0x2545_F491_4F6C_DD1D);

    let mk_w = |rng: &mut Rng| -> Result<Weights> {
        let fn_w: Vec<u16> = (0..24 * 4 * H).map(|_| rng.f16(-0.05, 0.05)).collect();
        let scale: Vec<f32> = (0..3).map(|_| rng.uni(0.5, 1.5)).collect();
        let base: Vec<f32> = (0..24).map(|_| rng.uni(-0.5, 0.5)).collect();
        let norm_w: Vec<u16> = (0..H).map(|_| rng.f16(0.5, 1.5)).collect();
        Ok(Weights {
            fn_w: upload_u16(&sess, &fn_w, s)?,
            scale: upload_f32(&sess, &scale, s)?,
            base: upload_f32(&sess, &base, s)?,
            norm_w: upload_u16(&sess, &norm_w, s)?,
        })
    };
    let w0 = mk_w(&mut rng)?;
    let w1 = mk_w(&mut rng)?;
    let out32: Vec<f32> = (0..MAXM * H).map(|_| rng.uni(-0.5, 0.5)).collect();
    let ws_floats = (MAXM * 160).max(MAXM + 64 * 80 * 26) + MAXM * 4;
    let fx = Fixed {
        out32: upload_f32(&sess, &out32, s)?,
        cbuf: sess.alloc_buffer(MAXM * H * 4)?,
        ws: sess.alloc_buffer(ws_floats * 4)?,
        pad_src: sess.alloc_buffer(pad.max(256))?,
        pad_dst: sess.alloc_buffer(pad.max(256))?,
        w: [w0, w1],
    };
    let init = {
        let hidden: Vec<f32> = (0..MAXM * 4 * H).map(|_| rng.uni(-1.0, 1.0)).collect();
        let pre: Vec<f32> = (0..MAXM * 4).map(|_| rng.uni(0.1, 1.0)).collect();
        let pre2: Vec<f32> = (0..MAXM * 4).map(|_| rng.uni(0.1, 1.0)).collect();
        let post: Vec<f32> = (0..MAXM * 4).map(|_| rng.uni(0.0, 2.0)).collect();
        let comb: Vec<f32> = (0..MAXM * 16).map(|_| rng.uni(0.0, 0.5)).collect();
        let bin: Vec<u16> = (0..MAXM * H).map(|_| rng.f16(-1.0, 1.0)).collect();
        let o16: Vec<u16> = (0..MAXM * H).map(|_| rng.f16(-0.5, 0.5)).collect();
        State {
            hidden: upload_f32(&sess, &hidden, s)?,
            pre_a: upload_f32(&sess, &pre, s)?,
            pre_b: upload_f32(&sess, &pre2, s)?,
            post: upload_f32(&sess, &post, s)?,
            comb: upload_f32(&sess, &comb, s)?,
            block_in: upload_u16(&sess, &bin, s)?,
            out16: upload_u16(&sess, &o16, s)?,
        }
    };
    let alloc_state = || -> Result<State> {
        Ok(State {
            hidden: sess.alloc_buffer(init.hidden.len())?,
            pre_a: sess.alloc_buffer(init.pre_a.len())?,
            pre_b: sess.alloc_buffer(init.pre_b.len())?,
            post: sess.alloc_buffer(init.post.len())?,
            comb: sess.alloc_buffer(init.comb.len())?,
            block_in: sess.alloc_buffer(init.block_in.len())?,
            out16: sess.alloc_buffer(init.out16.len())?,
        })
    };
    let st = alloc_state()?;
    // Variant 1 = W15 #1 (side-stream Sinkhorn); variant 2 = #1 + #2 (tail kernel for M <= 8).
    let variants = [
        ("sink", MhcSinkAsync::new(&sess, None)?),
        ("sink+tail", MhcSinkAsync::new(&sess, Some(MAXM as i32))?),
    ];
    let graphs = GraphCache::new(&sess)?;
    ops_mem::stream_sync(s)?;

    let mut total_mismatch = 0usize;
    for m in 1..=MAXM as i32 {
        // Reference: fused chain, eager.
        copy_state(&st, &init, s)?;
        chain(&st, &fx, None, m, len, 0, s)?;
        let r = read_bits(&st, s)?;
        for (vi, (name, side)) in variants.iter().enumerate() {
            // Side-stream chain, eager, three repeats (one with the pad so the overlap is real).
            let mut worst = [0usize; 7];
            for rep in 0..3 {
                copy_state(&st, &init, s)?;
                let p = if rep == 1 { pad } else { 0 };
                chain(&st, &fx, Some(side), m, len, p, s)?;
                let a = read_bits(&st, s)?;
                let mm = mismatches(&r, &a, m as usize);
                for k in 0..7 {
                    worst[k] = worst[k].max(mm[k]);
                }
            }
            // Side-stream chain captured into a graph (reset copies inside), replayed twice.
            let key = 0x4D48_4300 + 0x100 * vi as u64 + m as u64;
            graphs.begin_capture(s)?;
            copy_state(&st, &init, s)?;
            chain(&st, &fx, Some(side), m, len, pad, s)?;
            graphs.end_capture(key, s)?;
            let mut gworst = [0usize; 7];
            for _ in 0..2 {
                graphs.launch(key, s)?;
                let g = read_bits(&st, s)?;
                let mm = mismatches(&r, &g, m as usize);
                for k in 0..7 {
                    gworst[k] = gworst[k].max(mm[k]);
                }
            }
            let sum: usize = worst.iter().sum::<usize>() + gworst.iter().sum::<usize>();
            total_mismatch += sum;
            println!(
                "MHC\tbits\t{name}\tm={m}\tchain={len}\teager_mism(hidden,pre_a,pre_b,post,comb,block_in,out16)={worst:?}\tgraph_mism={gworst:?}\t{}",
                if sum == 0 { "PASS" } else { "FAIL" }
            );
        }
    }

    // Timing (M = 1, 2, 4).
    let tail = &variants[1].1;
    for m in [1i32, 2, 4] {
        copy_state(&st, &init, s)?;
        let d = desc(&st, &fx, 1, m);
        let t_fused = time_us(&sess, iters, s, || ops_mhc::hc_transition_fp32(&d, s))?;
        let mut tp = [0f64; 3];
        for (p, t) in tp.iter_mut().enumerate() {
            *t = time_us(&sess, iters, s, || {
                ops_mhc::hc_transition80_part_fp32(&d, p as i32, s).map(|_| ())
            })?;
        }
        let t_tail = time_us(&sess, iters, s, || tail.transition(&d, s).map(|_| ()))?;
        tail.join(s)?;
        let t_pad = time_us(&sess, iters, s, || block(&st, &fx, m, pad, s))?;
        let chain_iters = (iters / len).max(3);
        let mut row = Vec::new();
        for (vi, side) in [None, Some(&variants[0].1), Some(tail)]
            .into_iter()
            .enumerate()
        {
            let e = time_us(&sess, chain_iters, s, || {
                chain(&st, &fx, side, m, len, pad, s)
            })?;
            let key = 0x4D48_5400 + 0x100 * vi as u64 + m as u64;
            graphs.begin_capture(s)?;
            chain(&st, &fx, side, m, len, pad, s)?;
            graphs.end_capture(key, s)?;
            let g = time_us(&sess, chain_iters, s, || Ok(graphs.launch(key, s)?))?;
            row.push((e / len as f64, g / len as f64));
        }
        println!(
            "MHC\ttime\tm={m}\tfused_us={t_fused:.2}\tpart0_us={:.2}\tpart1_sink_us={:.2}\tpart2_collapse_us={:.2}\ttail_transition_us={t_tail:.2}\tblock_pad_us={t_pad:.2}\tchain_per_transition_us eager fused/sink/sink+tail={:.2}/{:.2}/{:.2}\tgraph fused/sink/sink+tail={:.2}/{:.2}/{:.2}\tgraph_saved sink={:.2} sink+tail={:.2}",
            tp[0],
            tp[1],
            tp[2],
            row[0].0,
            row[1].0,
            row[2].0,
            row[0].1,
            row[1].1,
            row[2].1,
            row[0].1 - row[1].1,
            row[0].1 - row[2].1
        );
    }
    ops_mem::stream_sync(s)?;
    println!("MHC\ttotal_mismatch={total_mismatch}");
    if total_mismatch > 0 {
        bail!("mhc_async: {total_mismatch} mismatching values");
    }
    Ok(())
}
