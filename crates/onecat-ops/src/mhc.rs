// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for Sinkhorn hyper-connections (mHC) and N-gram embedding ops.

use anyhow::Result;
use onecat_sys::ffi::{
    OnecatHcCollapseExpandDesc, OnecatHcMixesDesc, OnecatHcTransitionDesc, OnecatNgramGateDesc,
    OnecatStream,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

#[inline]
pub fn hc_init_fp32(
    embed_fp16: DevicePtr,
    hidden_fp32: DeviceMutPtr,
    pre_fp32: DeviceMutPtr,
    num_tokens: i32,
    hidden_size: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_hc_init_fp32(
            embed_fp16.as_ptr(),
            hidden_fp32.as_typed_mut_ptr::<f32>(),
            pre_fp32.as_typed_mut_ptr::<f32>(),
            num_tokens,
            hidden_size,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_collapse_norm_fp16(
    desc: &OnecatHcCollapseExpandDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_hc_collapse_norm_fp16(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_expand_fp32(desc: &OnecatHcCollapseExpandDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_expand_and_mixes_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_expand_and_mixes_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_mixes_split80_fp32(desc: &OnecatHcMixesDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_mixes_split80_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn hc_transition_fp32(desc: &OnecatHcTransitionDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_hc_transition_fp32(desc, stream) })?;
    Ok(())
}

/// W15 #1: one part (0 = expand/collapse/projection, 1 = Sinkhorn mixes, 2 = collapse scale) of
/// the proj80 decode transition (H = 5120, 1 <= M <= 64). Parts 1 + 2 give the same bits as the
/// fused reduce in [`hc_transition_fp32`]. `Ok(false)` = shape not supported (nothing launched).
#[inline]
pub fn hc_transition80_part_fp32(
    desc: &OnecatHcTransitionDesc,
    part: i32,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe { ffi::onecat_hc_transition80_part_fp32(desc, part, stream) };
    if st == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}

/// W15 #2: parts 0 + 2 of [`hc_transition80_part_fp32`] in one launch. `tile_counters`: >= 8
/// zeroed `u32` (left zeroed). `Ok(false)` = shape not supported (nothing launched).
#[inline]
pub fn hc_transition80_tail_fp32(
    desc: &OnecatHcTransitionDesc,
    tile_counters: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe {
        ffi::onecat_hc_transition80_tail_fp32(desc, tile_counters.as_typed_mut_ptr::<u32>(), stream)
    };
    if st == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}

#[inline]
pub fn comm_ll_ar_mhc_transition_fp32(
    comm: &Comm,
    desc: &OnecatHcTransitionDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_ll_ar_mhc_transition_fp32(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_decode_rows_fp16(
    raw_rows: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_rows: i32,
    row_bias: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ngram_embed_decode_rows_fp16(
            raw_rows.as_typed_ptr::<u8>(),
            out_fp16.as_mut_ptr(),
            num_rows,
            row_bias,
            stream,
        )
    })?;
    Ok(())
}

/// Decodes `num_rows` GGML Q5_K Engram rows (176 B, one `block_q5_K` = one 256-wide row)
/// into FP16 `[num_rows, 256]`, the same output as the FP8 row decode. Each value is
/// ggml's `dequantize_row_q5_K` result rounded to FP16 (round to nearest even).
#[inline]
pub fn ngram_embed_decode_rows_q5k_fp16(
    raw_rows: DevicePtr,
    out_fp16: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_ngram_embed_decode_rows_q5k_fp16(
            raw_rows.as_typed_ptr::<u8>(),
            out_fp16.as_mut_ptr(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn ngram_embed_gate_fp32(desc: &OnecatNgramGateDesc, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_ngram_embed_gate_fp32(desc, stream) })?;
    Ok(())
}

#[inline]
pub fn tensor_add_fp32_fp16(
    a_fp32: DevicePtr,
    b_fp16: DevicePtr,
    out_fp32: DeviceMutPtr,
    numel: i64,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_tensor_add_fp32_fp16(
            a_fp32.as_typed_ptr::<f32>(),
            b_fp16.as_ptr(),
            out_fp32.as_typed_mut_ptr::<f32>(),
            numel,
            stream,
        )
    })?;
    Ok(())
}
