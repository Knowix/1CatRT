// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 opt-in M = 1..8 FP8-QPN8 dense GEMV (`ONECAT_DSV41_DENSE_GEMV=x`).
//
// Routes the decode / verify dense projections (fused q/kv, wq_b (+ indexer wq_b), grouped wo_a, wo_b, shared
// expert gate_up + SiLU and down) through `onecat_gemm_fp8_qpn8_m8x_sm70`: same arithmetic, split-K and sum
// order as the default M <= 8 kernels (bit-identical output), but a fixed balanced grid and a deeper load ring.
// Default off: without the variable nothing is allocated and every call takes its usual path. Shapes the kernel
// does not cover (`Ok(false)`) also take the usual path.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatGemmFp8M8xDesc, OnecatQuantLayout, OnecatStream,
    Session,
};
use tracing::info;

use crate::LinearWeight;

use super::DeepseekV41Rank;
use super::types::linear_forward_fast;

/// Stream family of a call. Each lane owns its partials and tile counters, so a main-stream GEMV and a
/// `shared_stream` GEMV may overlap. All calls of one lane must be ordered (same stream or joined by events).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum GemvLane {
    Main,
    Shared,
}

// FP32 slice partials: n_tiles * S * m * 128 B. Main lane worst case at m = 8: wo_b 160 tiles x S 16 = 2.5 MiB.
// Shared lane: shared down 160 x 12 = 1.9 MiB. Larger shapes return `Ok(false)` and take the usual path.
const MAIN_WS_BYTES: usize = 3 << 20;
const SHARED_WS_BYTES: usize = 2 << 20;
const MAX_TILES: usize = 4096;

pub(super) struct DenseGemvX {
    ws_main: DeviceBuffer,
    ws_shared: DeviceBuffer,
    ctr_main: DeviceBuffer,
    ctr_shared: DeviceBuffer,
    ctas: i32,
    depth: i32,
}

fn env_i32(key: &str) -> Option<i32> {
    std::env::var(key)
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
}

impl DenseGemvX {
    /// Reads `ONECAT_DSV41_DENSE_GEMV` once at init: `x` enables the m8x GEMV, unset / `0` / `off` keeps the
    /// default kernels. Tuning: `ONECAT_DSV41_DENSE_GEMV_CTAS` (grid, default 160), `_DEPTH` (2 | 4 | 6).
    pub(super) fn from_env(sess: &Session, stream: OnecatStream) -> Result<Option<Self>> {
        let sel = std::env::var("ONECAT_DSV41_DENSE_GEMV").unwrap_or_default();
        match sel.trim() {
            "" | "0" | "off" => return Ok(None),
            "x" => {}
            other => bail!("ONECAT_DSV41_DENSE_GEMV={other}: expected x | off"),
        }
        let ctas = env_i32("ONECAT_DSV41_DENSE_GEMV_CTAS").unwrap_or(0);
        let depth = env_i32("ONECAT_DSV41_DENSE_GEMV_DEPTH").unwrap_or(4);
        if !matches!(depth, 2 | 4 | 6) {
            bail!("ONECAT_DSV41_DENSE_GEMV_DEPTH={depth}: expected 2 | 4 | 6");
        }
        let ws_main = sess.alloc_buffer(MAIN_WS_BYTES)?;
        let ws_shared = sess.alloc_buffer(SHARED_WS_BYTES)?;
        let ctr_main = sess.alloc_buffer(MAX_TILES * 4)?;
        let ctr_shared = sess.alloc_buffer(MAX_TILES * 4)?;
        // The kernel needs zero counters at its first launch and leaves them zero.
        ctr_main.memset(0, stream)?;
        ctr_shared.memset(0, stream)?;
        ops_mem::stream_sync(stream)?;
        info!(
            ctas,
            depth, "DeepSeek-V4.1 dense GEMV m8x on (ONECAT_DSV41_DENSE_GEMV=x)"
        );
        Ok(Some(Self {
            ws_main,
            ws_shared,
            ctr_main,
            ctr_shared,
            ctas,
            depth,
        }))
    }
}

/// One m8x launch: 1..4 FP8-QPN8 weights with the same `k / block_n / block_k`, 1..4 outputs.
pub(super) struct GemvXCall<'a> {
    pub(super) weights: &'a [&'a LinearWeight],
    pub(super) outputs: &'a [*mut c_void],
    /// Columns per output; `None` = one output of all weight rows.
    pub(super) out_n: Option<&'a [i32]>,
    pub(super) input: *const c_void,
    pub(super) m: i32,
    pub(super) grouped2: bool,
    /// > 0: one `[gate; up]` weight, output `silu(gate) * up` of this many columns.
    pub(super) silu_inter: i32,
    pub(super) silu_limit: f32,
    pub(super) lane: GemvLane,
}

impl<'a> GemvXCall<'a> {
    pub(super) fn plain(
        weights: &'a [&'a LinearWeight],
        outputs: &'a [*mut c_void],
        out_n: Option<&'a [i32]>,
        input: *const c_void,
        m: i32,
        lane: GemvLane,
    ) -> Self {
        Self {
            weights,
            outputs,
            out_n,
            input,
            m,
            grouped2: false,
            silu_inter: 0,
            silu_limit: 0.0,
            lane,
        }
    }
}

impl DeepseekV41Rank {
    /// Rows the dense GEMM dispatch decides on for an `m`-row call: `m`, or the planned step rows
    /// of the current micro-batch (W13 OV-1, `gemm_plan_rows`), so its paths match the full step.
    #[inline]
    pub(super) fn dispatch_m(&self, m: i32) -> i32 {
        m.max(self.gemm_plan_rows)
    }

    /// `plan_m` for an `m`-row kernel descriptor: the planned rows, or `0` (no plan) when unset.
    #[inline]
    pub(super) fn plan_m_for(&self, m: i32) -> i32 {
        if self.gemm_plan_rows > m {
            self.gemm_plan_rows
        } else {
            0
        }
    }

    /// `linear_forward_fast` with the current row plan (`gemm_plan_rows`; `0` = plain forward).
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub(super) fn lin_fwd(
        &self,
        w: &LinearWeight,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let plan_m = self.plan_m_for(m);
        if plan_m == 0 {
            return linear_forward_fast(w, sess, input, output, m, ws_ptr, ws_bytes, stream);
        }
        w.forward_planned(
            sess,
            input.as_ptr(),
            output.as_mut_ptr(),
            m,
            plan_m,
            ws_ptr.as_mut_ptr(),
            ws_bytes,
            stream,
        )
    }

    /// Runs `call` on the m8x GEMV. `Ok(false)`: selector off or shape not covered, nothing launched.
    pub(super) fn gemv_x(
        &self,
        sess: &Session,
        call: &GemvXCall<'_>,
        stream: OnecatStream,
    ) -> Result<bool> {
        let Some(x) = self.dense_gemv_x.as_ref() else {
            return Ok(false);
        };
        let nw = call.weights.len();
        let no = call.outputs.len();
        if !(1..=8).contains(&self.dispatch_m(call.m))
            || !(1..=4).contains(&nw)
            || !(1..=4).contains(&no)
        {
            return Ok(false);
        }
        if no > 1 && call.out_n.is_none_or(|o| o.len() != no) {
            return Ok(false);
        }
        let mut codes = [ptr::null::<c_void>(); 4];
        let mut scales = [ptr::null::<c_void>(); 4];
        let mut w_n = [0i32; 4];
        let mut shape: Option<(i32, i32, i32)> = None;
        for (i, w) in call.weights.iter().enumerate() {
            let LinearWeight::Fp8 {
                codes: c,
                scales: s,
                layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_QPN8,
                block_n,
                block_k,
                n,
                k,
            } = **w
            else {
                return Ok(false);
            };
            match shape {
                None => shape = Some((k, block_n, block_k)),
                Some(sh) if sh == (k, block_n, block_k) => {}
                Some(_) => return Ok(false),
            }
            codes[i] = c.as_ptr();
            scales[i] = s.as_ptr();
            w_n[i] = n;
        }
        let Some((k, block_n, block_k)) = shape else {
            return Ok(false);
        };
        let (ws, ctr) = match call.lane {
            GemvLane::Main => (&x.ws_main, &x.ctr_main),
            GemvLane::Shared => (&x.ws_shared, &x.ctr_shared),
        };
        let desc = OnecatGemmFp8M8xDesc {
            input: call.input,
            w_codes: codes.as_ptr(),
            w_scales: scales.as_ptr(),
            outputs: call.outputs.as_ptr(),
            w_n_list: w_n.as_ptr(),
            out_n_list: call.out_n.map_or(ptr::null(), |o| o.as_ptr()),
            workspace: ws.as_mut_ptr(),
            workspace_bytes: ws.len(),
            counters: ctr.as_mut_ptr().cast::<u32>(),
            counters_len: (ctr.len() / 4) as i32,
            num_weights: nw as i32,
            num_outs: no as i32,
            m: call.m,
            k,
            block_n,
            block_k,
            grouped2: i32::from(call.grouped2),
            silu_inter: call.silu_inter,
            silu_limit: call.silu_limit,
            ctas: x.ctas,
            depth: x.depth,
        };
        ops_linear::gemm_fp8_qpn8_m8x_sm70(sess, &desc, stream)
    }

    /// `linear_forward_fast` that first tries the opt-in m8x GEMV (one weight, one output).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense_fwd(
        &self,
        w: &LinearWeight,
        sess: &Session,
        input: DevicePtr,
        output: DeviceMutPtr,
        m: i32,
        ws_ptr: DeviceMutPtr,
        ws_bytes: usize,
        lane: GemvLane,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.dense_gemv_x.is_some() {
            let weights = [w];
            let outputs = [output.as_mut_ptr()];
            let call = GemvXCall::plain(&weights, &outputs, None, input.as_ptr(), m, lane);
            if self.gemv_x(sess, &call, stream)? {
                return Ok(());
            }
        }
        self.lin_fwd(w, sess, input, output, m, ws_ptr, ws_bytes, stream)
    }
}
