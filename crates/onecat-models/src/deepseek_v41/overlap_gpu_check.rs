// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — W13 OV-1a: GPU byte check of the prefill micro-batch split (auditor CHECKPOINT-17
// section 5, one card, no communication). For each kernel the full-chunk launch is the reference; the
// two micro-batch launches (rows [0, a) and [a, n), same buffers at the row offsets) must give the same
// bytes with the row plan ("pinned"). An unpinned control (no `plan_m`; for per-row kernels 64-row
// launches, the other mHC family) shows the check can see a difference.
//
// Sizes: 512 = 256 + 256 and 420 = 192 + 228 (the only chunk sizes overlap may use, CHECKPOINT-17 2b).
// Shapes: DeepSeek-V4.1-Flash `config.json` per TP4 rank (hidden 5120, q_lora 1280, 64 heads x 512,
// o_lora 1024 in 8 groups -> 2 per rank, MoE inter 2304 -> shared 576, 384 experts top-6, 32 index heads
// x 128 -> 8 per rank, mHC hc_mult 4), dense format FP8_BLOCK32 prepacked to QPN8, workspace 160 MiB.
// Kernels:
//   FP8 QPN8: dense_linear_ex fused q/kv, gemm_fp8 wq_b, wo_a group, wo_b, shared gate_up / down (plan_m)
//   FP16 cuBLASLt (batch-invariant algo): indexer wq_b, indexer wk, compressor wkv (ratio 1)
//   FP16 -> FP32 N6 GEMMs (cublasGemmEx heuristic / tiny-N split-K follow M): router gate, compressor wkv /
//     wgate (ratio 2), indexer weights_proj. Reference = today's `gemm_fp16`; split = `gemm_fp16_planned`
//     (plan_m = chunk rows); open point 1 (`op1_diff`) = `gemm_fp16_planned` at the chunk's own rows vs today's
//     call, 0 bytes required; control = the split without a plan (must differ on some N6 case).
//   mHC: mixes, transition (FP32 and FP16 block input), collapse_norm, expand; router top-k (sqrtsoftplus)
// Not covered here (engine-level, OV-1b): DCP attention and the indexer score / top-k (paged caches).
// cuBLASLt algo / tile / split-K: run with CUBLASLT_LOG_LEVEL=5 CUBLASLT_LOG_FILE=<path> and read the trace.
//
// Opt-in: `ONECAT_OV1A_GPU=<device>`. `ONECAT_OV1A_ORDER=split_first` runs the micro-batch launches
// before the full launch (first-use plan / algo caches built by the micro-batch rows; run both orders, in
// two processes). `ONECAT_OV1A_CASES` = comma list of case names. One TSV line per (case, size).

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::moe as ops_moe;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDenseLinearExDesc, OnecatDtype,
    OnecatGemmFp16Desc, OnecatHcCollapseExpandDesc, OnecatHcMixesDesc, OnecatHcTransitionDesc,
    OnecatMoeRouterSqrtSpDesc, OnecatQuantLayout, OnecatStream, Session,
};

use crate::LinearWeight;

use super::types::{
    DSV41_HC_EPS, DSV41_HC_SINKHORN_ITERS, DSV41_RMS_EPS, DSV41_ROUTED_SCALING_FACTOR,
};

const H: usize = 5120;
const HC: usize = 4;
const MAX_T: usize = 512;
const WS_BYTES: usize = 160 << 20;
const BLK: i32 = 32;
const SIZES: [(usize, usize); 2] = [(512, 256), (420, 192)];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn fp8(&mut self) -> u8 {
        (self.next() as u8) & 0xBF
    }
    /// FP16 in +-[2^-5, 1).
    fn f16(&mut self) -> u16 {
        let r = self.next();
        let s = ((r >> 20) & 1) as u16;
        let e = 10 + (r % 5) as u16;
        (s << 15) | (e << 10) | ((r >> 32) & 0x3FF) as u16
    }
    /// FP32 in (-1, 1).
    fn f32(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn scale(&mut self) -> f32 {
        let r = self.next();
        (2f32).powi(-9 + (r % 4) as i32) * (1.0 + ((r >> 16) & 0xFF) as f32 / 256.0)
    }
}

struct Ctx {
    sess: Session,
    stream: OnecatStream,
    rng: Rng,
    ws: DeviceBuffer,
}

impl Ctx {
    fn buf_f16(&mut self, elems: usize) -> Result<DeviceBuffer> {
        let h: Vec<u16> = (0..elems).map(|_| self.rng.f16()).collect();
        let b = self.sess.alloc_buffer(elems * 2)?;
        b.copy_from_host_slice(&h, self.stream)?;
        Ok(b)
    }
    fn buf_f32(&mut self, elems: usize, lo: f32, hi: f32) -> Result<DeviceBuffer> {
        let h: Vec<f32> = (0..elems)
            .map(|_| lo + (hi - lo) * (self.rng.f32() * 0.5 + 0.5))
            .collect();
        let b = self.sess.alloc_buffer(elems * 4)?;
        b.copy_from_host_slice(&h, self.stream)?;
        Ok(b)
    }
    fn fp8_weight(&mut self, n: usize, k: usize) -> Result<(DeviceBuffer, DeviceBuffer)> {
        let c: Vec<u8> = (0..n * k).map(|_| self.rng.fp8()).collect();
        let nsc = n.div_ceil(BLK as usize) * k.div_ceil(BLK as usize);
        let sc: Vec<f32> = (0..nsc).map(|_| self.rng.scale()).collect();
        let dc = self.sess.alloc_buffer(c.len())?;
        dc.copy_from_host_slice(&c, self.stream)?;
        let ds = self.sess.alloc_buffer(nsc * 4)?;
        ds.copy_from_host_slice(&sc, self.stream)?;
        Ok((dc, ds))
    }
    fn zeros(&self, bytes: usize) -> Result<DeviceBuffer> {
        let b = self.sess.alloc_buffer(bytes)?;
        b.memset(0, self.stream)?;
        Ok(b)
    }
}

/// Row-indexed device tensor: `buf` holds `MAX_T` rows of `row` bytes.
struct Rows {
    buf: DeviceBuffer,
    row: usize,
}
impl Rows {
    fn at(&self, r: usize) -> DevicePtr {
        DevicePtr::from_buf_offset(&self.buf, r * self.row)
    }
    fn at_mut(&self, r: usize) -> DeviceMutPtr {
        DeviceMutPtr::from_buf_offset(&self.buf, r * self.row)
    }
}

enum Kind {
    Fp8 {
        w: LinearWeight,
    },
    Fp8Multi {
        codes: Vec<DeviceBuffer>,
        scales: Vec<DeviceBuffer>,
        w_n: Vec<i32>,
    },
    Fp16 {
        w: LinearWeight,
    },
    Fp16Out32 {
        w: DeviceBuffer,
        n: i32,
        alpha: f32,
    },
    MhcMixes {
        fn_w: DeviceBuffer,
        scale: DeviceBuffer,
        base: DeviceBuffer,
    },
    MhcTransition {
        prev_fp32: bool,
        norm_w: DeviceBuffer,
        fn_w: DeviceBuffer,
        scale: DeviceBuffer,
        base: DeviceBuffer,
    },
    MhcCollapse {
        norm_w: DeviceBuffer,
    },
    MhcExpand,
    RouterTopk {
        bias: DeviceBuffer,
    },
}

/// One kernel case: read-only row inputs, in/out rows restored from `pristine` before every run, outputs.
struct Case {
    name: &'static str,
    class: &'static str,
    kind: Kind,
    k: usize,
    ins: Vec<Rows>,
    inout: Vec<(Rows, DeviceBuffer)>,
    outs: Vec<Rows>,
    scratch: Vec<DeviceBuffer>,
}

impl Case {
    fn planned(&self) -> bool {
        matches!(
            self.kind,
            Kind::Fp8 { .. } | Kind::Fp8Multi { .. } | Kind::Fp16Out32 { .. }
        )
    }

    fn n6(&self) -> bool {
        matches!(self.kind, Kind::Fp16Out32 { .. })
    }

    fn reset(&self, stream: OnecatStream) -> Result<()> {
        for (r, p) in &self.inout {
            ops_mem::memcpy_d2d_async(
                DeviceMutPtr::from_buf(&r.buf),
                DevicePtr::from_buf(p),
                p.len(),
                stream,
            )?;
        }
        for o in &self.outs {
            o.buf.memset(0xFF, stream)?;
        }
        Ok(())
    }

    /// Every compared byte: outputs, then in/out tensors, first `n` rows each.
    fn read(&self, n: usize, stream: OnecatStream) -> Result<Vec<u8>> {
        let mut all = Vec::new();
        for r in self.outs.iter().chain(self.inout.iter().map(|(r, _)| r)) {
            let mut h = vec![0u8; n * r.row];
            ops_mem::memcpy_d2h_slice_async(&mut h, DevicePtr::from_buf(&r.buf), stream)?;
            all.extend(h);
        }
        ops_mem::stream_sync(stream)?;
        Ok(all)
    }

    #[allow(clippy::too_many_lines)]
    fn launch(&self, cx: &Ctx, r0: usize, m: usize, plan: usize) -> Result<()> {
        let (sess, stream) = (&cx.sess, cx.stream);
        // plan == m only for the N6 open-point-1 run (planned path at the chunk's own rows).
        let (mi, pm) = (
            m as i32,
            if plan >= m && plan > 0 {
                plan as i32
            } else {
                0
            },
        );
        let ws = (cx.ws.as_mut_ptr(), cx.ws.len());
        let x = |i: usize| self.ins[i].at(r0);
        let o = |i: usize| self.outs[i].at_mut(r0);
        let io = |i: usize| self.inout[i].0.at_mut(r0);
        let sc = |i: usize| DeviceMutPtr::from_buf(&self.scratch[i]);
        match &self.kind {
            Kind::Fp8 { w } | Kind::Fp16 { w } => w.forward_planned(
                sess,
                x(0).as_ptr(),
                o(0).as_mut_ptr(),
                mi,
                pm,
                ws.0,
                ws.1,
                stream,
            )?,
            Kind::Fp8Multi { codes, scales, w_n } => {
                let w_codes: Vec<*const c_void> = codes.iter().map(|c| c.as_ptr()).collect();
                let w_scales: Vec<*const c_void> = scales.iter().map(|c| c.as_ptr()).collect();
                let outputs: Vec<*mut c_void> = (0..w_n.len()).map(|i| o(i).as_mut_ptr()).collect();
                ops_linear::dense_linear_ex(
                    sess,
                    &OnecatDenseLinearExDesc {
                        a_fp16: x(0).as_ptr(),
                        w_codes: w_codes.as_ptr(),
                        w_scales: w_scales.as_ptr(),
                        outputs: outputs.as_ptr(),
                        w_n_list: w_n.as_ptr(),
                        out_n_list: w_n.as_ptr(),
                        workspace: ws.0,
                        workspace_bytes: ws.1,
                        num_weights: w_n.len() as i32,
                        num_outs: w_n.len() as i32,
                        m: mi,
                        k: self.k as i32,
                        block_n: BLK,
                        block_k: BLK,
                        weight_dtype: OnecatDtype::ONECAT_DTYPE_FP8_E4M3,
                        layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                        plan_m: pm,
                        ..Default::default()
                    },
                    stream,
                )?;
            }
            Kind::Fp16Out32 { w, n, alpha } => ops_linear::gemm_fp16_planned(
                sess,
                &OnecatGemmFp16Desc {
                    a: x(0).as_ptr(),
                    b: w.as_ptr(),
                    bias: ptr::null(),
                    c: o(0).as_mut_ptr(),
                    m: mi,
                    n: *n,
                    k: self.k as i32,
                    alpha: *alpha,
                    beta: 0.0,
                    out_fp32: true,
                    accumulate_fp32: true,
                },
                pm,
                stream,
            )?,
            Kind::MhcMixes { fn_w, scale, base } => ops_mhc::hc_mixes_split80_fp32(
                &OnecatHcMixesDesc {
                    hidden_fp32: x(0).as_typed_ptr::<f32>(),
                    fn_weight_fp16: fn_w.as_ptr(),
                    scale_fp32: DevicePtr::from_buf(scale).as_typed_ptr::<f32>(),
                    base_fp32: DevicePtr::from_buf(base).as_typed_ptr::<f32>(),
                    out_pre_fp32: o(0).as_typed_mut_ptr::<f32>(),
                    out_post_fp32: o(1).as_typed_mut_ptr::<f32>(),
                    out_comb_fp32: o(2).as_typed_mut_ptr::<f32>(),
                    ws_mixes_fp32: sc(0).as_typed_mut_ptr::<f32>(),
                    num_tokens: mi,
                    hidden_size: H as i32,
                    norm_eps: DSV41_RMS_EPS,
                    hc_eps: DSV41_HC_EPS,
                    sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
                },
                stream,
            )?,
            Kind::MhcTransition {
                prev_fp32,
                norm_w,
                fn_w,
                scale,
                base,
            } => {
                // Engine aliasing (moe.rs run_mhc_transition): post / comb are read and written in place,
                // collapse_inv_rms and ws_mixes are distinct scratch (the fused prefill path needs that).
                ops_mhc::hc_transition_fp32(
                    &OnecatHcTransitionDesc {
                        prev_block_out: x(0).as_ptr(),
                        hidden_inout_fp32: io(0).as_typed_mut_ptr::<f32>(),
                        prev_post_fp32: io(1).as_typed_mut_ptr::<f32>() as *const f32,
                        prev_comb_fp32: io(2).as_typed_mut_ptr::<f32>() as *const f32,
                        collapse_pre_fp32: x(1).as_typed_ptr::<f32>(),
                        collapse_norm_w_fp16: norm_w.as_ptr(),
                        collapse_out_fp16: o(0).as_mut_ptr(),
                        collapse_cbuf_fp32: sc(0).as_typed_mut_ptr::<f32>(),
                        collapse_inv_rms_fp32: sc(1).as_typed_mut_ptr::<f32>(),
                        next_fn_weight_fp16: fn_w.as_ptr(),
                        next_scale_fp32: DevicePtr::from_buf(scale).as_typed_ptr::<f32>(),
                        next_base_fp32: DevicePtr::from_buf(base).as_typed_ptr::<f32>(),
                        out_pre_fp32: o(1).as_typed_mut_ptr::<f32>(),
                        out_post_fp32: io(1).as_typed_mut_ptr::<f32>(),
                        out_comb_fp32: io(2).as_typed_mut_ptr::<f32>(),
                        ws_mixes_fp32: sc(2).as_typed_mut_ptr::<f32>(),
                        num_tokens: mi,
                        hidden_size: H as i32,
                        prev_block_out_fp32: *prev_fp32,
                        norm_eps: DSV41_RMS_EPS,
                        hc_eps: DSV41_HC_EPS,
                        sinkhorn_iters: DSV41_HC_SINKHORN_ITERS,
                    },
                    stream,
                )?;
            }
            Kind::MhcCollapse { norm_w } => ops_mhc::hc_collapse_norm_fp16(
                &OnecatHcCollapseExpandDesc {
                    hidden_fp32: x(0).as_typed_ptr::<f32>(),
                    pre_fp32: x(1).as_typed_ptr::<f32>(),
                    norm_w_fp16: norm_w.as_ptr(),
                    out_fp16: o(0).as_mut_ptr(),
                    num_tokens: mi,
                    hidden_size: H as i32,
                    eps: DSV41_RMS_EPS,
                    ..Default::default()
                },
                stream,
            )?,
            Kind::MhcExpand => ops_mhc::hc_expand_fp32(
                &OnecatHcCollapseExpandDesc {
                    block_out: x(0).as_ptr(),
                    hidden_inout_fp32: io(0).as_typed_mut_ptr::<f32>(),
                    post_fp32: x(1).as_typed_ptr::<f32>(),
                    comb_fp32: x(2).as_typed_ptr::<f32>(),
                    num_tokens: mi,
                    hidden_size: H as i32,
                    block_out_fp32: true,
                    ..Default::default()
                },
                stream,
            )?,
            Kind::RouterTopk { bias } => ops_moe::moe_router_topk_sqrtsoftplus_fp32(
                &OnecatMoeRouterSqrtSpDesc {
                    logits_fp32: x(0).as_typed_ptr::<f32>(),
                    bias_fp32: DevicePtr::from_buf(bias).as_typed_ptr::<f32>(),
                    out_ids: o(0).as_typed_mut_ptr::<i32>(),
                    out_weights: o(1).as_typed_mut_ptr::<f32>(),
                    num_tokens: mi,
                    num_experts: 384,
                    top_k: 6,
                    routed_scaling_factor: DSV41_ROUTED_SCALING_FACTOR,
                    norm_topk_prob: true,
                    ..Default::default()
                },
                stream,
            )?,
        }
        Ok(())
    }
}

fn rows(cx: &Ctx, row: usize) -> Result<Rows> {
    Ok(Rows {
        buf: cx.zeros(MAX_T * row)?,
        row,
    })
}

fn rows_f16(cx: &mut Ctx, cols: usize) -> Result<Rows> {
    Ok(Rows {
        buf: cx.buf_f16(MAX_T * cols)?,
        row: cols * 2,
    })
}

fn rows_f32(cx: &mut Ctx, cols: usize, lo: f32, hi: f32) -> Result<Rows> {
    Ok(Rows {
        buf: cx.buf_f32(MAX_T * cols, lo, hi)?,
        row: cols * 4,
    })
}

fn inout_f32(cx: &mut Ctx, cols: usize, lo: f32, hi: f32) -> Result<(Rows, DeviceBuffer)> {
    let p = cx.buf_f32(MAX_T * cols, lo, hi)?;
    Ok((rows(cx, cols * 4)?, p))
}

fn gemm(
    name: &'static str,
    class: &'static str,
    kind: Kind,
    k: usize,
    ins: Rows,
    outs: Vec<Rows>,
) -> Case {
    Case {
        name,
        class,
        kind,
        k,
        ins: vec![ins],
        inout: Vec::new(),
        outs,
        scratch: Vec::new(),
    }
}

#[allow(clippy::too_many_lines)]
fn build_cases(cx: &mut Ctx) -> Result<Vec<Case>> {
    let mut v = Vec::new();
    // FP8 QPN8 (plan_m).
    for (name, n, k) in [
        ("fp8_wq_b", 8192usize, 1280usize),
        ("fp8_wo_a_group", 1024, 4096),
        ("fp8_wo_b", 5120, 2048),
        ("fp8_shared_gate_up", 1152, 5120),
        ("fp8_shared_down", 5120, 576),
    ] {
        let (c, s) = cx.fp8_weight(n, k)?;
        let w = LinearWeight::Fp8 {
            codes: DevicePtr::from_buf(&c),
            scales: DevicePtr::from_buf(&s),
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
            block_n: BLK,
            block_k: BLK,
            n: n as i32,
            k: k as i32,
        };
        let x = rows_f16(cx, k)?;
        let y = rows(cx, n * 2)?;
        let mut case = gemm(name, "fp8_qpn8", Kind::Fp8 { w }, k, x, vec![y]);
        case.scratch = vec![c, s];
        v.push(case);
    }
    {
        let (k, w_n) = (5120usize, vec![1280i32, 512]);
        let (mut codes, mut scales) = (Vec::new(), Vec::new());
        for &n in &w_n {
            let (c, s) = cx.fp8_weight(n as usize, k)?;
            codes.push(c);
            scales.push(s);
        }
        let x = rows_f16(cx, k)?;
        let outs = vec![rows(cx, 1280 * 2)?, rows(cx, 512 * 2)?];
        v.push(gemm(
            "fp8_qkv_fused",
            "fp8_qpn8_multi",
            Kind::Fp8Multi { codes, scales, w_n },
            k,
            x,
            outs,
        ));
    }
    // FP16 cuBLASLt (FP16 out, batch-invariant algo; plan ignored).
    for (name, n, k) in [
        ("fp16_idx_wq_b", 1024usize, 1280usize),
        ("fp16_idx_wk", 128, 512),
        ("fp16_comp_wkv_r1", 512, 5120),
    ] {
        let wb = cx.buf_f16(n * k)?;
        let w = LinearWeight::Fp16 {
            weight: DevicePtr::from_buf(&wb),
            n: n as i32,
            k: k as i32,
        };
        let x = rows_f16(cx, k)?;
        let y = rows(cx, n * 2)?;
        let mut case = gemm(name, "fp16_lt", Kind::Fp16 { w }, k, x, vec![y]);
        case.scratch = vec![wb];
        v.push(case);
    }
    // N6: FP16 -> FP32 through cublasGemmEx.
    for (name, n, k, alpha) in [
        ("n6_router_gate", 384usize, 5120usize, 1.0f32),
        ("n6_comp_wkv_r2", 512, 5120, 1.0),
        ("n6_comp_wgate_r2", 512, 5120, 1.0),
        ("n6_idx_weights_proj", 8, 5120, 1.0 / 64.0),
    ] {
        let w = cx.buf_f16(n * k)?;
        let x = rows_f16(cx, k)?;
        let y = rows(cx, n * 4)?;
        v.push(gemm(
            name,
            "n6_gemmex_fp32",
            Kind::Fp16Out32 {
                w,
                n: n as i32,
                alpha,
            },
            k,
            x,
            vec![y],
        ));
    }
    // mHC.
    let hc_ws_bytes = (MAX_T * 160).max(MAX_T + 64 * 80 * 26) * 4;
    {
        let kind = Kind::MhcMixes {
            fn_w: cx.buf_f16(24 * HC * H)?,
            scale: cx.buf_f32(64, 0.5, 1.5)?,
            base: cx.buf_f32(64, -0.5, 0.5)?,
        };
        v.push(Case {
            name: "mhc_mixes",
            class: "mhc",
            kind,
            k: 0,
            ins: vec![rows_f32(cx, HC * H, -1.0, 1.0)?],
            inout: Vec::new(),
            outs: vec![rows(cx, 16)?, rows(cx, 16)?, rows(cx, 64)?],
            scratch: vec![cx.zeros(hc_ws_bytes)?],
        });
    }
    for (name, prev_fp32) in [("mhc_transition_f32", true), ("mhc_transition_f16", false)] {
        let prev = if prev_fp32 {
            rows_f32(cx, H, -1.0, 1.0)?
        } else {
            rows_f16(cx, H)?
        };
        let kind = Kind::MhcTransition {
            prev_fp32,
            norm_w: cx.buf_f16(H)?,
            fn_w: cx.buf_f16(24 * HC * H)?,
            scale: cx.buf_f32(64, 0.5, 1.5)?,
            base: cx.buf_f32(64, -0.5, 0.5)?,
        };
        v.push(Case {
            name,
            class: "mhc",
            kind,
            k: 0,
            ins: vec![prev, rows_f32(cx, HC, 0.0, 1.0)?],
            inout: vec![
                inout_f32(cx, HC * H, -1.0, 1.0)?,
                inout_f32(cx, HC, 0.0, 1.0)?,
                inout_f32(cx, HC * HC, 0.0, 1.0)?,
            ],
            outs: vec![rows(cx, H * 2)?, rows(cx, 16)?],
            scratch: vec![
                cx.zeros(MAX_T * H * 4)?,
                cx.zeros(MAX_T * 4)?,
                cx.zeros(hc_ws_bytes)?,
            ],
        });
    }
    {
        let kind = Kind::MhcCollapse {
            norm_w: cx.buf_f16(H)?,
        };
        v.push(Case {
            name: "mhc_collapse_norm",
            class: "mhc",
            kind,
            k: 0,
            ins: vec![
                rows_f32(cx, HC * H, -1.0, 1.0)?,
                rows_f32(cx, HC, 0.0, 1.0)?,
            ],
            inout: Vec::new(),
            outs: vec![rows(cx, H * 2)?],
            scratch: Vec::new(),
        });
    }
    v.push(Case {
        name: "mhc_expand",
        class: "mhc",
        kind: Kind::MhcExpand,
        k: 0,
        ins: vec![
            rows_f32(cx, H, -1.0, 1.0)?,
            rows_f32(cx, HC, 0.0, 1.0)?,
            rows_f32(cx, HC * HC, 0.0, 1.0)?,
        ],
        inout: vec![inout_f32(cx, HC * H, -1.0, 1.0)?],
        outs: Vec::new(),
        scratch: Vec::new(),
    });
    {
        let kind = Kind::RouterTopk {
            bias: cx.buf_f32(384, -0.1, 0.1)?,
        };
        v.push(Case {
            name: "router_topk_sqrtsp",
            class: "router",
            kind,
            k: 0,
            ins: vec![rows_f32(cx, 384, -4.0, 4.0)?],
            inout: Vec::new(),
            outs: vec![rows(cx, 6 * 4)?, rows(cx, 6 * 4)?],
            scratch: Vec::new(),
        });
    }
    Ok(v)
}

fn diff(a: &[u8], b: &[u8]) -> (usize, Option<usize>) {
    let n = a.iter().zip(b).filter(|(x, y)| x != y).count();
    (n, a.iter().zip(b).position(|(x, y)| x != y))
}

#[test]
fn ov1a_microbatch_split_bytes() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_OV1A_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_OV1A_GPU not set");
        return Ok(());
    };
    let split_first = std::env::var("ONECAT_OV1A_ORDER").is_ok_and(|v| v.trim() == "split_first");
    let only: Option<Vec<String>> = std::env::var("ONECAT_OV1A_CASES")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let ws = sess.alloc_buffer(WS_BYTES)?;
    let mut cx = Ctx {
        sess,
        stream,
        rng: Rng(0x0BAD_5EED_1234_5678),
        ws,
    };
    let cases = build_cases(&mut cx)?;
    ops_mem::stream_sync(stream)?;
    let order = if split_first {
        "split_first"
    } else {
        "full_first"
    };
    let (mut pinned_bad, mut fp8_control_seen, mut n6_control_seen) = (0usize, false, false);
    for c in &cases {
        if only
            .as_ref()
            .is_some_and(|o| !o.iter().any(|n| n == c.name))
        {
            continue;
        }
        for (n, a) in SIZES {
            let run_full = |cx: &Ctx| -> Result<Vec<u8>> {
                c.reset(cx.stream)?;
                c.launch(cx, 0, n, 0)?;
                c.read(n, cx.stream)
            };
            let run_split = |cx: &Ctx, plan: usize| -> Result<Vec<u8>> {
                c.reset(cx.stream)?;
                c.launch(cx, 0, a, plan)?;
                c.launch(cx, a, n - a, plan)?;
                c.read(n, cx.stream)
            };
            let (want, pinned) = if split_first {
                let p = run_split(&cx, n)?;
                (run_full(&cx)?, p)
            } else {
                let w = run_full(&cx)?;
                let p = run_split(&cx, n)?;
                (w, p)
            };
            let pinned2 = run_split(&cx, n)?;
            let full2 = run_full(&cx)?;
            // Control: GEMMs without plan_m; per-row kernels in 64-row launches (other mHC family).
            let control = if c.planned() {
                run_split(&cx, 0)?
            } else {
                c.reset(cx.stream)?;
                let mut r = 0;
                while r < n {
                    let m = (n - r).min(64);
                    c.launch(&cx, r, m, 0)?;
                    r += m;
                }
                c.read(n, cx.stream)?
            };
            // Open point 1 (N6): the planned path at the chunk's own rows must give today's bytes.
            let op1 = if c.n6() {
                c.reset(cx.stream)?;
                c.launch(&cx, 0, n, n)?;
                let p = c.read(n, cx.stream)?;
                Some(diff(&want, &p).0)
            } else {
                None
            };
            let (d1, first) = diff(&want, &pinned);
            let (d2, _) = diff(&want, &pinned2);
            let (d3, _) = diff(&want, &full2);
            let (dc, _) = diff(&want, &control);
            pinned_bad += d1 + d2 + d3 + op1.unwrap_or(0);
            fp8_control_seen |= c.class.starts_with("fp8") && dc > 0;
            n6_control_seen |= c.n6() && dc > 0;
            let unwritten = want.chunks(4).filter(|w| *w == [0xFF; 4]).count();
            println!(
                "OV1A\t{}\tclass={}\tn={n}\tsplit={a}+{}\torder={order}\tbytes={}\tpinned_diff={d1}\t\
                 pinned_rep_diff={d2}\tfull_rep_diff={d3}\tcontrol_diff={dc}\top1_diff={}\tref_ff_words={unwritten}{}",
                c.name,
                c.class,
                n - a,
                want.len(),
                op1.map_or_else(|| "-".to_string(), |d| d.to_string()),
                first.map_or(String::new(), |i| format!("\tfirst_diff_byte={i}")),
            );
        }
    }
    println!(
        "OV1A_SUMMARY\torder={order}\tpinned_bad_bytes={pinned_bad}\tfp8_control_differs={fp8_control_seen}\t\
         n6_control_differs={n6_control_seen}"
    );
    if pinned_bad > 0 {
        bail!("OV-1a: {pinned_bad} differing bytes with the row plan");
    }
    if only.is_none() && !(fp8_control_seen && n6_control_seen) {
        bail!(
            "OV-1a: an unpinned control never differed (fp8 {fp8_control_seen}, n6 {n6_control_seen}): \
             the check cannot see a missing plan"
        );
    }
    Ok(())
}
