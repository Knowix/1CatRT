// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Polymorphic quantized/FP16 linear projection bound into WeightArena.

use std::ffi::c_void;
use std::ptr;

use anyhow::{Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::{
    DevicePtr, OnecatDtype, OnecatGemmBf16Desc, OnecatGemmFp8Desc, OnecatGemmFp16Desc,
    OnecatGemmGgufDesc, OnecatGemmInt8Qpn8Desc, OnecatGemmNvfp4Desc, OnecatGemmWna16Desc,
    OnecatGgmlType, OnecatQuantLayout, OnecatStream, Session,
};
use onecat_weights::WeightArena;

/// Polymorphic quantized/FP16/BF16 linear projection bound directly into the WeightArena.
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight {
    Fp16 {
        weight: DevicePtr,
        n: i32,
        k: i32,
    },
    Bf16 {
        weight: DevicePtr,
        n: i32,
        k: i32,
    },
    Nvfp4 {
        codes: DevicePtr,
        scales: DevicePtr,
        global_scale: f32,
        layout: OnecatQuantLayout,
        n: i32,
        k: i32,
    },
    Fp8 {
        codes: DevicePtr,
        scales: DevicePtr,
        layout: OnecatQuantLayout,
        block_n: i32,
        block_k: i32,
        n: i32,
        k: i32,
    },
    Wna16 {
        qweight: DevicePtr,
        scales: DevicePtr,
        qzeros: DevicePtr,
        bits: i32,
        group_size: i32,
        has_zero_point: bool,
        zeros_are_fp16: bool,
        layout: OnecatQuantLayout,
        n: i32,
        k: i32,
    },
    GgufNative {
        weight: DevicePtr,
        ggml_type: OnecatGgmlType,
        n: i32,
        k: i32,
    },
    /// SM70 INT8-QPN8: `codes` `u8 [n * k]` (`q + 128`, Volta fragment order), `scales_f16`
    /// FP16 `[k / 128, block_rows]` per block of `block_rows` rows (`block_rows == n` except for
    /// grouped projections such as DeepSeek-V4.1 `wo_a`, which keep one scale block per group).
    /// Runs on `onecat_gemm_int8_qpn8_sm70` (custom HMMA kernels for every M, no cuBLAS/workspace).
    Int8Qpn8 {
        codes: DevicePtr,
        scales_f16: DevicePtr,
        n: i32,
        k: i32,
        block_rows: i32,
    },
}

impl LinearWeight {
    pub fn resolve_opt(arena: &WeightArena, prefix: &str) -> Option<Self> {
        if arena.has(&format!("{prefix}.qpn8_codes"))
            || arena.has(&format!("{prefix}.qweight"))
            || arena.has(&format!("{prefix}.weight_packed"))
            || arena.has(&format!("{prefix}.weight"))
        {
            Self::resolve(arena, prefix).ok()
        } else {
            None
        }
    }

    pub fn resolve(arena: &WeightArena, prefix: &str) -> Result<Self> {
        let qpn8_codes_name = format!("{prefix}.qpn8_codes");
        if let Some((c_meta, c_ptr)) = arena.get_opt(&qpn8_codes_name) {
            let scales_name = format!("{prefix}.qpn8_scales");
            let (s_meta, s_ptr) = arena.get(&scales_name)?;
            if c_meta.shape.len() != 2 {
                bail!(
                    "INT8-QPN8 codes '{qpn8_codes_name}' expected 2D [n, k], got {:?}",
                    c_meta.shape
                );
            }
            let (n, k) = (c_meta.shape[0] as i32, c_meta.shape[1] as i32);
            let block_rows = match s_meta.shape.as_slice() {
                [kb, sn] if *kb as i32 * 128 == k && *sn as i32 == n => n,
                [blocks, kb, br] if *kb as i32 * 128 == k && (*blocks * *br) as i32 == n => {
                    *br as i32
                }
                other => bail!(
                    "INT8-QPN8 scales '{scales_name}' shape {other:?} does not match codes [{n}, {k}]"
                ),
            };
            Self::check_int8_qpn8(n, k, block_rows)
                .map_err(|e| anyhow::anyhow!("'{qpn8_codes_name}': {e}"))?;
            return Ok(Self::Int8Qpn8 {
                codes: DevicePtr::from_raw(c_ptr),
                scales_f16: DevicePtr::from_raw(s_ptr),
                n,
                k,
                block_rows,
            });
        }

        let qweight_name = format!("{prefix}.qweight");
        if let Some((q_meta, q_ptr)) = arena.get_opt(&qweight_name) {
            if q_meta.shape.len() != 2 {
                bail!(
                    "WNA16 weight '{qweight_name}' expected 2D shape, got {:?}",
                    q_meta.shape
                );
            }
            let bits = match q_meta.dtype {
                OnecatDtype::ONECAT_DTYPE_INT4_AWQ | OnecatDtype::ONECAT_DTYPE_INT4_GPTQ => 4,
                OnecatDtype::ONECAT_DTYPE_W8A16 => 8,
                other => bail!("unsupported WNA16 qweight dtype {other:?} for '{qweight_name}'"),
            };
            let (n, k) = (q_meta.shape[0] as i32, q_meta.shape[1] as i32);
            let scale_name = format!("{prefix}.scales");
            let (s_meta, s_ptr) = arena.get(&scale_name)?;
            let group_size = if q_meta.quant_group_size > 0 {
                q_meta.quant_group_size
            } else if s_meta.shape.len() == 2 {
                let ng = if s_meta.layout == OnecatQuantLayout::ONECAT_LAYOUT_AWQ_QPN {
                    s_meta.shape[0] as i32
                } else {
                    s_meta.shape[1] as i32
                };
                if ng > 0 && k % ng == 0 { k / ng } else { k }
            } else {
                k
            };
            let qzeros_name = format!("{prefix}.qzeros");
            let (qzeros, has_zero_point, zeros_are_fp16) =
                if let Some((z_meta, z_ptr)) = arena.get_opt(&qzeros_name) {
                    (
                        DevicePtr::from_raw(z_ptr),
                        true,
                        z_meta.dtype == OnecatDtype::ONECAT_DTYPE_FP16,
                    )
                } else {
                    (DevicePtr::null(), false, false)
                };
            return Ok(Self::Wna16 {
                qweight: DevicePtr::from_raw(q_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout: q_meta.layout,
                n,
                k,
            });
        }

        let packed_name = format!("{prefix}.weight_packed");
        if let Some((c_meta, c_ptr)) = arena.get_opt(&packed_name) {
            let scale_name = format!("{prefix}.weight_scale");
            let (_, s_ptr) = arena.get(&scale_name)?;
            if c_meta.shape.len() != 2 {
                bail!(
                    "NVFP4 weight '{packed_name}' expected 2D shape, got {:?}",
                    c_meta.shape
                );
            }
            let n = c_meta.shape[0] as i32;
            let k = (c_meta.shape[1] * 2) as i32;
            return Ok(Self::Nvfp4 {
                codes: DevicePtr::from_raw(c_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                global_scale: c_meta.global_scale,
                layout: c_meta.layout,
                n,
                k,
            });
        }

        let weight_name = format!("{prefix}.weight");
        let (w_meta, w_ptr) = arena.get(&weight_name)?;
        if w_meta.shape.len() != 2 {
            bail!(
                "linear weight '{weight_name}' expected 2D shape, got {:?}",
                w_meta.shape
            );
        }
        let n = w_meta.shape[0] as i32;
        let k = w_meta.shape[1] as i32;

        if w_meta.dtype == OnecatDtype::ONECAT_DTYPE_GGUF_RAW {
            let ggml_type = w_meta.ggml_type.ok_or_else(|| {
                anyhow::anyhow!("GGUF native weight '{weight_name}' missing ggml_type metadata")
            })?;
            return Ok(Self::GgufNative {
                weight: DevicePtr::from_raw(w_ptr),
                ggml_type,
                n,
                k,
            });
        }

        let fp8_scale_name = format!("{prefix}.weight_scale_inv");
        if let Some((s_meta, s_ptr)) = arena.get_opt(&fp8_scale_name) {
            let block_n = if s_meta.shape.first().copied().unwrap_or(0) > 0 {
                (n / s_meta.shape[0] as i32).max(1)
            } else {
                128
            };
            let block_k = if s_meta.shape.get(1).copied().unwrap_or(0) > 0 {
                (k / s_meta.shape[1] as i32).max(1)
            } else {
                128
            };
            return Ok(Self::Fp8 {
                codes: DevicePtr::from_raw(w_ptr),
                scales: DevicePtr::from_raw(s_ptr),
                layout: w_meta.layout,
                block_n,
                block_k,
                n,
                k,
            });
        }

        if w_meta.dtype == OnecatDtype::ONECAT_DTYPE_BF16 {
            return Ok(Self::Bf16 {
                weight: DevicePtr::from_raw(w_ptr),
                n,
                k,
            });
        }

        Ok(Self::Fp16 {
            weight: DevicePtr::from_raw(w_ptr),
            n,
            k,
        })
    }

    /// Shape rules of `onecat_gemm_int8_qpn8_sm70` / `onecat_int8_qpn8_quant_pack_fp16`.
    pub fn check_int8_qpn8(n: i32, k: i32, block_rows: i32) -> Result<()> {
        if n <= 0 || k <= 0 || n % 32 != 0 || k % 128 != 0 {
            bail!("INT8-QPN8 needs n % 32 == 0 and k % 128 == 0 (n={n}, k={k})");
        }
        if block_rows <= 0 || block_rows % 32 != 0 || n % block_rows != 0 {
            bail!("INT8-QPN8 block_rows={block_rows} must be a multiple of 32 dividing n={n}");
        }
        Ok(())
    }

    /// Row block `b` of a blocked INT8-QPN8 weight as a standalone `[block_rows, k]` weight.
    pub fn int8_qpn8_row_block(&self, b: usize) -> Option<Self> {
        match *self {
            Self::Int8Qpn8 {
                codes,
                scales_f16,
                n,
                k,
                block_rows,
            } if (b + 1) * (block_rows as usize) <= n as usize => {
                let (br, ku) = (block_rows as usize, k as usize);
                Some(Self::Int8Qpn8 {
                    codes: codes.byte_add(b * br * ku),
                    scales_f16: scales_f16.byte_add(b * (ku / 128) * br * 2),
                    n: block_rows,
                    k,
                    block_rows,
                })
            }
            _ => None,
        }
    }

    #[inline]
    pub fn out_features(&self) -> i32 {
        match *self {
            Self::Fp16 { n, .. }
            | Self::Bf16 { n, .. }
            | Self::Nvfp4 { n, .. }
            | Self::Fp8 { n, .. }
            | Self::Wna16 { n, .. }
            | Self::GgufNative { n, .. }
            | Self::Int8Qpn8 { n, .. } => n,
        }
    }

    #[inline]
    pub fn in_features(&self) -> i32 {
        match *self {
            Self::Fp16 { k, .. }
            | Self::Bf16 { k, .. }
            | Self::Nvfp4 { k, .. }
            | Self::Fp8 { k, .. }
            | Self::Wna16 { k, .. }
            | Self::GgufNative { k, .. }
            | Self::Int8Qpn8 { k, .. } => k,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            ptr::null(),
            output,
            m,
            0,
            workspace,
            workspace_bytes,
            false,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_bias(
        &self,
        sess: &Session,
        input: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.forward_impl(
            sess,
            input,
            bias,
            output,
            m,
            0,
            workspace,
            workspace_bytes,
            false,
            stream,
        )
    }

    /// `forward` whose kernel / tile / split-K choices are made for `plan_m` rows
    /// (`plan_m >= m`; `0` = `m`, identical to `forward`), so a row range of a `plan_m`-row
    /// step computes bit-identical rows. FP8 passes the plan to the kernels; FP16 is already
    /// row-count invariant (batch-invariant cuBLASLt algo); other formats refuse a plan.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn forward_planned(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        plan_m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if plan_m != 0 && plan_m < m {
            bail!("LinearWeight::forward_planned: plan_m {plan_m} < m {m}");
        }
        if plan_m > m && !matches!(self, Self::Fp8 { .. } | Self::Fp16 { .. }) {
            bail!("LinearWeight::forward_planned: no row plan for this weight format");
        }
        self.forward_impl(
            sess,
            input,
            ptr::null(),
            output,
            m,
            plan_m,
            workspace,
            workspace_bytes,
            false,
            stream,
        )
    }

    /// Runs fused `SiLU(gate) * up` when backed by NVFP4 (`n % 64 == 0`), WNA16 (`n % 2 == 0`),
    /// or native GGUF (`n % 2 == 0`). Returns `Ok(true)` if fused epilogue ran (writing `[m, n/2]`
    /// directly into `output`), or `Ok(false)` if caller should run standard `forward` + `silu_and_mul_fp16`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn try_forward_fused_silu_mul(
        &self,
        sess: &Session,
        input: *const c_void,
        output: *mut c_void,
        m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: OnecatStream,
    ) -> Result<bool> {
        let can_fuse = match *self {
            Self::Nvfp4 { n, .. } => n > 0 && n % 64 == 0,
            Self::Wna16 { n, .. } | Self::GgufNative { n, .. } => n > 0 && n % 2 == 0,
            Self::Fp16 { .. } | Self::Bf16 { .. } | Self::Fp8 { .. } | Self::Int8Qpn8 { .. } => {
                false
            }
        };
        if can_fuse {
            self.forward_impl(
                sess,
                input,
                ptr::null(),
                output,
                m,
                0,
                workspace,
                workspace_bytes,
                true,
                stream,
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn forward_impl(
        &self,
        sess: &Session,
        input: *const c_void,
        bias: *const c_void,
        output: *mut c_void,
        m: i32,
        plan_m: i32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        fuse_silu_mul: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        match *self {
            Self::Fp16 { weight, n, k } => ops_linear::gemm_fp16(
                sess,
                &OnecatGemmFp16Desc {
                    a: input,
                    b: weight.as_ptr(),
                    bias,
                    c: output,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    beta: 0.0,
                    out_fp32: false,
                    accumulate_fp32: true,
                },
                stream,
            )?,
            Self::Bf16 { weight, n, k } => ops_linear::gemm_bf16(
                sess,
                &OnecatGemmBf16Desc {
                    input,
                    weight: weight.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    alpha: 1.0,
                    input_fp32: false,
                    out_fp32: false,
                    bias_fp32: false,
                },
                stream,
            )?,
            Self::Nvfp4 {
                codes,
                scales,
                global_scale,
                layout,
                n,
                k,
            } => ops_linear::gemm_nvfp4(
                sess,
                &OnecatGemmNvfp4Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    global_scale: ptr::null(),
                    global_scale_host: global_scale,
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    layout,
                    fuse_silu_mul,
                },
                stream,
            )?,
            Self::Fp8 {
                codes,
                scales,
                layout,
                block_n,
                block_k,
                n,
                k,
            } => ops_linear::gemm_fp8(
                sess,
                &OnecatGemmFp8Desc {
                    input,
                    weight_codes: codes.as_ptr(),
                    weight_scales: scales.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    block_n,
                    block_k,
                    layout,
                    plan_m,
                },
                stream,
            )?,
            Self::Wna16 {
                qweight,
                scales,
                qzeros,
                bits,
                group_size,
                has_zero_point,
                zeros_are_fp16,
                layout,
                n,
                k,
            } => ops_linear::gemm_wna16(
                sess,
                &OnecatGemmWna16Desc {
                    input,
                    qweight: qweight.as_ptr(),
                    scales: scales.as_ptr(),
                    qzeros: qzeros.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    bits,
                    group_size,
                    has_zero_point,
                    zeros_are_fp16,
                    fuse_silu_mul,
                    layout,
                },
                stream,
            )?,
            Self::GgufNative {
                weight,
                ggml_type,
                n,
                k,
            } => ops_linear::gemm_gguf(
                sess,
                &OnecatGemmGgufDesc {
                    input,
                    weight: weight.as_ptr(),
                    bias,
                    output,
                    workspace,
                    workspace_bytes,
                    m,
                    n,
                    k,
                    ggml_type,
                    input_is_q8_1: false,
                    fuse_silu_mul,
                },
                stream,
            )?,
            Self::Int8Qpn8 {
                n, k, block_rows, ..
            } => {
                if !bias.is_null() || fuse_silu_mul {
                    bail!("INT8-QPN8 linear has no bias / fused SiLU epilogue");
                }
                let blocks = (n / block_rows.max(1)) as usize;
                if blocks > 1 && m != 1 {
                    bail!(
                        "INT8-QPN8 weight with {blocks} scale blocks must be run per block for m={m} \
                         (use int8_qpn8_row_block)"
                    );
                }
                for b in 0..blocks {
                    let Some(Self::Int8Qpn8 {
                        codes,
                        scales_f16,
                        n: bn,
                        ..
                    }) = self.int8_qpn8_row_block(b)
                    else {
                        bail!("INT8-QPN8 row block {b} out of range");
                    };
                    // blocks > 1 only for m == 1: block b's outputs start at column b * block_rows.
                    let out = output.wrapping_byte_add(b * (block_rows as usize) * 2);
                    let outs = [out];
                    let ns = [bn];
                    ops_linear::gemm_int8_qpn8_sm70(
                        &OnecatGemmInt8Qpn8Desc {
                            a: input,
                            codes: codes.as_ptr(),
                            scales_f16: scales_f16.as_ptr(),
                            outputs: outs.as_ptr(),
                            n_list: ns.as_ptr(),
                            num_outs: 1,
                            m,
                            k,
                            alpha: 1.0,
                            ..Default::default()
                        },
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
}
