// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 dense projection formats for checkpoints that are not the official FP8 one
// (Mia EXL3: every dense EXL3 linear is dequantised to FP16 at load time, then kept FP16 or re-quantised).
//
// The official path (`.1cw` FP8_BLOCK32 -> in-place FP8-QPN8) is untouched: with an empty `DenseStore`
// every `resolve` falls through to `LinearWeight::resolve(arena, ..)`.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail};
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatQuantLayout, OnecatStream, Session};
use onecat_weights::WeightArena;
use onecat_weights::dense_requant::{FP8_BLOCK, Fp8Block32, quant_fp8_block32_f16};
use onecat_weights::official_dense::{OfficialDenseSource, OfficialDenseTensor};
use tracing::info;

use crate::LinearWeight;

use super::types::prepack_fp8_qpn8_in_place;
use super::weight_block::{DENSE_PORTION, WeightBlocks};

/// Rows per `wo_a` group (`o_lora_rank` of DeepSeek-V4.1-Flash; Mia `wo_a.slice.G` = 1024 x 4096).
pub const DSV41_WO_A_GROUP_ROWS: usize = 1024;

/// How the dense projections (MLA, shared experts, indexer) are held in VRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dsv41DenseFormat {
    /// Official checkpoint packed to `.1cw` (FP8_BLOCK32, prepacked to FP8-QPN8). No `DenseStore` entries.
    Fp8Official,
    /// EXL3 -> FP16, kept FP16 (`gemm_fp16`: HMMA decode kernels for small M, cuBLAS above).
    Fp16,
    /// EXL3 -> FP16 -> FP8 E4M3 + power-of-two 32x32 block scale (host), then FP8-QPN8 in place.
    Fp8Block32,
    /// EXL3 -> FP16 -> INT8-QPN8 (per row, per 128 k, FP16 scale) on the GPU.
    Int8Qpn8,
}

impl Dsv41DenseFormat {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s.trim().to_ascii_lowercase().as_str() {
            "official" | "fp8_official" => Self::Fp8Official,
            "fp16" => Self::Fp16,
            "fp8" | "fp8_block32" => Self::Fp8Block32,
            "int8" | "int8_qpn8" | "qpn8" => Self::Int8Qpn8,
            other => bail!("unknown ONECAT_DSV41_DENSE_FORMAT '{other}' (fp16 | fp8 | int8)"),
        })
    }

    /// Format used for EXL3 checkpoints when `ONECAT_DSV41_DENSE_FORMAT` is unset: FP8_BLOCK32 (decision
    /// 2026-12-19, provisional). Against the official FP8 weights, FP8 re-quantisation adds only +0.06..+0.17 pp
    /// to EXL3's 3.5-4.3 % error (INT8: +0.05..+0.11 pp), runs at the FP8-QPN8 speed (INT8-QPN8 is 4-10x slower
    /// at M=2048) and splits for TP4 (INT8 needs k % 128, shared `down_proj` k = 2304 / 4 = 576 does not).
    /// `fp16` stays the reference path; option X (`ONECAT_DSV41_DENSE_SOURCE=official`) is the A/B arm.
    pub const EXL3_DEFAULT: Self = Self::Fp8Block32;

    /// `ONECAT_EXL3_DIR` unset -> official FP8 path. Otherwise `ONECAT_DSV41_DENSE_FORMAT`
    /// (default [`Self::EXL3_DEFAULT`]).
    pub fn from_env() -> Result<Self> {
        let exl3 = std::env::var_os("ONECAT_EXL3_DIR").is_some_and(|v| !v.is_empty());
        let fmt = std::env::var("ONECAT_DSV41_DENSE_FORMAT").ok();
        Self::select(exl3, fmt.as_deref())
    }

    /// Pure form of [`Self::from_env`].
    pub fn select(exl3: bool, format: Option<&str>) -> Result<Self> {
        if !exl3 {
            return Ok(Self::Fp8Official);
        }
        match format {
            Some(v) if !v.trim().is_empty() => Self::parse(v),
            _ => Ok(Self::EXL3_DEFAULT),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fp8Official => "fp8_official",
            Self::Fp16 => "fp16",
            Self::Fp8Block32 => "fp8_block32",
            Self::Int8Qpn8 => "int8_qpn8",
        }
    }
}

/// Tensors that stay FP16 whatever the format: raw-pointer consumers (`mla.rs` runs the compressor through
/// `gemm_fp16` with n = 512 hard-coded), the tiny indexer `wk` (128 x 512) and the LM head (`UnifiedLmHead`
/// takes FP16 and builds its own QPN8 / QPN4 copies).
pub fn keeps_fp16(prefix: &str) -> bool {
    prefix.ends_with(".attn.compressor.wkv")
        || prefix.ends_with(".attn.compressor.wgate")
        || prefix.ends_with(".attn.indexer.wk")
        || prefix == "lm_head"
}

/// The indexer query projection (`attn.indexer.wq_b`, K6 in Mia, ~84 MB FP16 for the whole model) feeds the
/// top-512 KV selection. It stays FP16 unless `ONECAT_DSV41_DENSE_INDEXER_QUANT=1` (auditor CHECKPOINT-1 C.4:
/// quantise it only once the top-512 selection is shown to agree with the FP16 run).
pub fn is_indexer_wq_b(prefix: &str) -> bool {
    prefix.ends_with(".attn.indexer.wq_b")
}

/// `ONECAT_DSV41_DENSE_INDEXER_QUANT=1` lets `indexer.wq_b` take the store format.
pub fn quant_indexer_from_env() -> bool {
    std::env::var("ONECAT_DSV41_DENSE_INDEXER_QUANT").is_ok_and(|v| v.trim() == "1")
}

/// Format actually used for `prefix` under `format` (default policy: indexer `wq_b` kept FP16).
pub fn effective_format(format: Dsv41DenseFormat, prefix: &str) -> Dsv41DenseFormat {
    effective_format_ex(format, prefix, false)
}

/// [`effective_format`] with the indexer `wq_b` opt-in.
pub fn effective_format_ex(
    format: Dsv41DenseFormat,
    prefix: &str,
    quant_indexer: bool,
) -> Dsv41DenseFormat {
    if keeps_fp16(prefix)
        || format == Dsv41DenseFormat::Fp8Official
        || (is_indexer_wq_b(prefix) && !quant_indexer)
    {
        Dsv41DenseFormat::Fp16
    } else {
        format
    }
}

/// [`effective_format_ex`] plus `ONECAT_DSV41_LMHEAD_MAIN=int8` (`lm_head_main.rs`): the head becomes INT8-QPN8
/// whatever the store format; every other prefix as before.
pub fn effective_format_head(
    format: Dsv41DenseFormat,
    prefix: &str,
    quant_indexer: bool,
    head_int8: bool,
) -> Dsv41DenseFormat {
    if head_int8 && prefix == "lm_head" {
        Dsv41DenseFormat::Int8Qpn8
    } else {
        effective_format_ex(format, prefix, quant_indexer)
    }
}

/// INT8-QPN8 scale block rows: `wo_a` keeps one block per group so `run_grouped_wo_a` can slice groups.
pub fn int8_block_rows(prefix: &str, rows: usize, wo_a_group_rows: usize) -> usize {
    if prefix.ends_with(".attn.wo_a") && wo_a_group_rows > 0 && rows.is_multiple_of(wo_a_group_rows)
    {
        wo_a_group_rows
    } else {
        rows
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct DenseStoreStats {
    pub tensors: usize,
    pub fp16_bytes_in: usize,
    pub bytes_kept: usize,
}

/// Owns the converted dense weights of one rank and resolves them by canonical prefix.
pub struct DenseStore {
    format: Dsv41DenseFormat,
    wo_a_group_rows: usize,
    quant_indexer: bool,
    /// `ONECAT_DSV41_LMHEAD_MAIN=int8`: `lm_head` is packed to INT8-QPN8 and its FP16 source freed.
    head_int8: bool,
    weights: BTreeMap<String, LinearWeight>,
    owned: Vec<DeviceBuffer>,
    /// `owned[..in_block]` already lie in a weight block.
    in_block: usize,
    scratch: Option<DeviceBuffer>,
    stats: DenseStoreStats,
}

impl DenseStore {
    pub fn new(format: Dsv41DenseFormat, wo_a_group_rows: usize) -> Self {
        Self {
            format,
            wo_a_group_rows,
            quant_indexer: quant_indexer_from_env(),
            head_int8: false,
            weights: BTreeMap::new(),
            owned: Vec::new(),
            in_block: 0,
            scratch: None,
            stats: DenseStoreStats::default(),
        }
    }

    #[inline]
    pub fn format(&self) -> Dsv41DenseFormat {
        self.format
    }

    /// Overrides `ONECAT_DSV41_DENSE_INDEXER_QUANT` (tests, offline checks).
    pub fn with_quant_indexer(mut self, on: bool) -> Self {
        self.quant_indexer = on;
        self
    }

    /// `ONECAT_DSV41_LMHEAD_MAIN=int8` (`lm_head_main.rs`; init passes the parsed switch, tests set it).
    pub fn with_head_int8(mut self, on: bool) -> Self {
        self.head_int8 = on;
        self
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.weights.is_empty()
    }

    #[inline]
    pub fn stats(&self) -> DenseStoreStats {
        self.stats
    }

    pub fn get(&self, prefix: &str) -> Option<&LinearWeight> {
        self.weights.get(prefix)
    }

    /// True once `prefix` was inserted (the EXL3 loader skips these when option X already filled them).
    pub fn contains(&self, prefix: &str) -> bool {
        self.weights.contains_key(prefix)
    }

    /// Option X: inserts every official dense tensor of `layers.{layer}` for TP rank `rank` of `tp`
    /// (FP8 bytes as they are via [`Self::insert_fp8_block32`], whatever the store format; BF16 -> FP16 tensors
    /// via [`Self::insert_fp16`], which keeps them FP16). The official `indexer.wq_b` is FP8 already, so it is
    /// inserted as FP8 (lossless; the FP16 rule only avoids re-quantising the EXL3 copy). Returns the number of
    /// tensors inserted.
    pub fn load_official_layer(
        &mut self,
        sess: &Session,
        src: &OfficialDenseSource,
        layer: usize,
        tp: usize,
        rank: usize,
        stream: OnecatStream,
    ) -> Result<usize> {
        let tensors = src
            .layer_rank(layer, tp, rank)
            .with_context(|| format!("option X layer {layer} rank {rank}/{tp}"))?;
        for t in &tensors {
            match t {
                OfficialDenseTensor::Fp8 { prefix, w, .. } => {
                    self.insert_fp8_block32(sess, prefix, w, stream)?;
                }
                OfficialDenseTensor::Fp16 {
                    prefix,
                    rows,
                    cols,
                    data,
                } => {
                    let buf = sess.alloc_buffer(rows * cols * 2)?;
                    buf.copy_from_host_slice(data, stream)?;
                    ops_mem::stream_sync(stream)?; // `data` is pageable host memory
                    self.insert_fp16(sess, prefix, *rows, *cols, buf, stream)?;
                }
            }
        }
        Ok(tensors.len())
    }

    /// Takes one dequantised FP16 matrix `[rows = out, cols = in]` (row-major, already TP-sliced) and converts
    /// it to the store's format. Call once per canonical prefix, on the rank's load stream.
    pub fn insert_fp16(
        &mut self,
        sess: &Session,
        prefix: &str,
        rows: usize,
        cols: usize,
        buf: DeviceBuffer,
        stream: OnecatStream,
    ) -> Result<()> {
        if rows == 0 || cols == 0 || buf.len() < rows * cols * 2 {
            bail!(
                "dense '{prefix}': FP16 buffer of {} bytes is smaller than [{rows}, {cols}]",
                buf.len()
            );
        }
        if self.weights.contains_key(prefix) {
            bail!("dense '{prefix}' inserted twice");
        }
        let (n, k) = (i32::try_from(rows)?, i32::try_from(cols)?);
        self.stats.tensors += 1;
        self.stats.fp16_bytes_in += rows * cols * 2;
        let w = match effective_format_head(self.format, prefix, self.quant_indexer, self.head_int8)
        {
            Dsv41DenseFormat::Fp16 | Dsv41DenseFormat::Fp8Official => {
                // A W29 drafter region keeps the weight: the FP16 copy came from outside it (a temporary).
                let buf = if onecat_ops::alloc_redirect_active() {
                    let kept = sess.alloc_buffer(buf.len())?;
                    ops_mem::memcpy_d2d_async(
                        DeviceMutPtr::from_buf(&kept),
                        DevicePtr::from_buf(&buf),
                        buf.len(),
                        stream,
                    )?;
                    ops_mem::stream_sync(stream)?;
                    kept
                } else {
                    buf
                };
                let w = LinearWeight::Fp16 {
                    weight: DevicePtr::from_buf(&buf),
                    n,
                    k,
                };
                self.stats.bytes_kept += buf.len();
                self.owned.push(buf);
                w
            }
            Dsv41DenseFormat::Int8Qpn8 => {
                let br = int8_block_rows(prefix, rows, self.wo_a_group_rows);
                LinearWeight::check_int8_qpn8(n, k, br as i32)
                    .with_context(|| format!("dense '{prefix}'"))?;
                let codes = sess.alloc_buffer(rows * cols)?;
                let scales = sess.alloc_buffer((cols / 128) * rows * 2)?;
                for b in 0..rows / br {
                    ops_linear::int8_qpn8_quant_pack_fp16(
                        &[DevicePtr::from_buf_offset(&buf, b * br * cols * 2)],
                        &[br as i32],
                        DeviceMutPtr::from_buf_offset(&codes, b * br * cols),
                        DeviceMutPtr::from_buf_offset(&scales, b * (cols / 128) * br * 2),
                        k,
                        stream,
                    )?;
                }
                ops_mem::stream_sync(stream)?; // the FP16 source is freed below
                drop(buf);
                let w = LinearWeight::Int8Qpn8 {
                    codes: DevicePtr::from_buf(&codes),
                    scales_f16: DevicePtr::from_buf(&scales),
                    n,
                    k,
                    block_rows: br as i32,
                };
                self.stats.bytes_kept += codes.len() + scales.len();
                self.owned.push(codes);
                self.owned.push(scales);
                w
            }
            Dsv41DenseFormat::Fp8Block32 => {
                if !rows.is_multiple_of(FP8_BLOCK) || !cols.is_multiple_of(FP8_BLOCK) {
                    bail!(
                        "dense '{prefix}': FP8_BLOCK32 needs rows, cols % 32 == 0 ([{rows}, {cols}])"
                    );
                }
                let mut host = vec![0u16; rows * cols];
                buf.copy_to_host_slice(&mut host, stream)?;
                ops_mem::stream_sync(stream)?;
                drop(buf);
                let (codes_h, scales_h) = quant_fp8_block32_parallel(&host, rows, cols)?;
                drop(host);
                self.upload_fp8_block32(sess, rows, cols, &codes_h, &scales_h, stream)?
            }
        };
        self.weights.insert(prefix.to_string(), w);
        Ok(())
    }

    /// Option X (official dense weights, no second rounding): takes the official FP8_BLOCK32 bytes of one tensor,
    /// already TP-sliced on the host (`onecat_weights::dense_requant::slice_fp8_block32`; scales converted with
    /// `e8m0_to_f32`), uploads them and prepacks to FP8-QPN8 exactly like the `.1cw` path. Independent of the
    /// store format (the bytes are used as they are).
    pub fn insert_fp8_block32(
        &mut self,
        sess: &Session,
        prefix: &str,
        q: &Fp8Block32,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.weights.contains_key(prefix) {
            bail!("dense '{prefix}' inserted twice");
        }
        if q.codes.len() != q.n * q.k
            || q.scales.len() != (q.n / FP8_BLOCK) * (q.k / FP8_BLOCK)
            || !q.n.is_multiple_of(FP8_BLOCK)
            || !q.k.is_multiple_of(FP8_BLOCK)
        {
            bail!(
                "dense '{prefix}': bad FP8_BLOCK32 tensor [{}, {}]",
                q.n,
                q.k
            );
        }
        self.stats.tensors += 1;
        let w = self.upload_fp8_block32(sess, q.n, q.k, &q.codes, &q.scales, stream)?;
        self.weights.insert(prefix.to_string(), w);
        Ok(())
    }

    /// Host FP8_BLOCK32 codes + f32 scales -> device, prepacked to FP8-QPN8 (once, so every later copy of the
    /// `LinearWeight` has the right layout).
    fn upload_fp8_block32(
        &mut self,
        sess: &Session,
        rows: usize,
        cols: usize,
        codes_h: &[u8],
        scales_h: &[f32],
        stream: OnecatStream,
    ) -> Result<LinearWeight> {
        let codes = sess.alloc_buffer(rows * cols)?;
        let scales = sess.alloc_buffer(scales_h.len() * 4)?;
        codes.copy_from_host_slice(codes_h, stream)?;
        scales.copy_from_host_slice(scales_h, stream)?;
        let mut w = LinearWeight::Fp8 {
            codes: DevicePtr::from_buf(&codes),
            scales: DevicePtr::from_buf(&scales),
            layout: OnecatQuantLayout::ONECAT_LAYOUT_FP8_BLOCK32,
            block_n: FP8_BLOCK as i32,
            block_k: FP8_BLOCK as i32,
            n: i32::try_from(rows)?,
            k: i32::try_from(cols)?,
        };
        let need = rows * cols;
        if self.scratch.as_ref().is_none_or(|s| s.len() < need) {
            self.scratch = None;
            // A temporary: outside a W29 drafter region (`onecat_ops::without_alloc_redirect`).
            self.scratch = Some(onecat_ops::without_alloc_redirect(|| {
                sess.alloc_buffer(need)
            })?);
        }
        let Some(scratch) = self.scratch.as_ref() else {
            bail!("FP8-QPN8 prepack scratch missing [{rows}, {cols}]");
        };
        if !prepack_fp8_qpn8_in_place(&mut w, scratch, stream)? {
            bail!("FP8-QPN8 prepack refused [{rows}, {cols}]");
        }
        ops_mem::stream_sync(stream)?; // host vectors and the scratch reuse
        self.stats.bytes_kept += codes.len() + scales.len();
        self.owned.push(codes);
        self.owned.push(scales);
        Ok(w)
    }

    /// Moves the finished weights that still have an allocation of their own into `blocks` (`all`, or once
    /// they add up to [`DENSE_PORTION`]) and frees those allocations (`ONECAT_DSV41_WEIGHT_BLOCK`; `None` =
    /// off). Only while loading: a copy of a `LinearWeight` taken before the move would keep the old address.
    pub(super) fn move_to_block(
        &mut self,
        sess: &Session,
        blocks: Option<&mut WeightBlocks>,
        all: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(blocks) = blocks else {
            return Ok(());
        };
        let waiting: usize = self.owned[self.in_block..]
            .iter()
            .map(DeviceBuffer::len)
            .sum();
        if waiting == 0 || (!all && waiting < DENSE_PORTION) {
            return Ok(());
        }
        let old = self.owned.split_off(self.in_block);
        // Address -> (weight, the pointer to change).
        let mut slots: BTreeMap<u64, (&str, &mut DevicePtr)> = BTreeMap::new();
        for (prefix, w) in &mut self.weights {
            let ptrs = match w {
                LinearWeight::Fp16 { weight, .. } => [Some(weight), None],
                LinearWeight::Fp8 { codes, scales, .. } => [Some(codes), Some(scales)],
                LinearWeight::Int8Qpn8 {
                    codes, scales_f16, ..
                } => [Some(codes), Some(scales_f16)],
                other => bail!("dense '{prefix}': no weight block for {other:?}"),
            };
            for p in ptrs.into_iter().flatten() {
                slots.insert(p.as_u64(), (prefix, p));
            }
        }
        let mut items = Vec::with_capacity(old.len());
        for buf in &old {
            let addr = DevicePtr::from_buf(buf).as_u64();
            let slot = slots.remove(&addr);
            items.push(slot.with_context(|| format!("dense buffer {addr:#x} has no weight"))?);
        }
        let names: Vec<&str> = items.iter().map(|(name, _)| *name).collect();
        let new = blocks.move_in(sess, &names, old, stream)?;
        for ((_, ptr), buf) in items.into_iter().zip(&new) {
            *ptr = DevicePtr::from_buf(buf);
        }
        self.owned.extend(new);
        self.in_block = self.owned.len();
        Ok(())
    }

    /// Frees the FP8 prepack scratch and logs a summary (call after the last `insert_fp16`).
    /// The device buffers the store holds (tests).
    #[cfg(test)]
    pub(crate) fn owned_buffers(&self) -> impl Iterator<Item = &DeviceBuffer> {
        self.owned.iter()
    }

    pub fn finish(&mut self, rank: usize) {
        self.scratch = None;
        if !self.weights.is_empty() {
            info!(
                rank,
                format = self.format.as_str(),
                tensors = self.stats.tensors,
                fp16_in_mib = self.stats.fp16_bytes_in >> 20,
                kept_mib = self.stats.bytes_kept >> 20,
                "DeepSeek-V4.1 dense weights converted"
            );
        }
    }

    /// Converted weight if present, else the arena tensor (official `.1cw`).
    pub fn resolve(&self, arena: &WeightArena, prefix: &str) -> Result<LinearWeight> {
        match self.weights.get(prefix) {
            Some(w) => Ok(*w),
            None => LinearWeight::resolve(arena, prefix),
        }
    }

    pub fn resolve_opt(&self, arena: &WeightArena, prefix: &str) -> Option<LinearWeight> {
        match self.weights.get(prefix) {
            Some(w) => Some(*w),
            None => LinearWeight::resolve_opt(arena, prefix),
        }
    }

    /// Raw FP16 `[n, k]` pointer for consumers that call `gemm_fp16` directly (compressor).
    pub fn raw_fp16(&self, arena: &WeightArena, prefix: &str) -> Result<DevicePtr> {
        match self.weights.get(prefix) {
            Some(LinearWeight::Fp16 { weight, .. }) => Ok(*weight),
            Some(other) => {
                bail!("dense '{prefix}' must be FP16 for its raw consumer, got {other:?}")
            }
            None => Ok(DevicePtr::from_raw(
                arena.get(&format!("{prefix}.weight"))?.1,
            )),
        }
    }

    pub fn raw_fp16_opt(&self, arena: &WeightArena, prefix: &str) -> Result<Option<DevicePtr>> {
        if self.weights.contains_key(prefix) {
            return self.raw_fp16(arena, prefix).map(Some);
        }
        Ok(arena
            .get_opt(&format!("{prefix}.weight"))
            .map(|(_, p)| DevicePtr::from_raw(p)))
    }
}

/// Host FP8_BLOCK32 quantisation split into 32-row bands over up to 8 threads (same bytes as one call).
fn quant_fp8_block32_parallel(w: &[u16], rows: usize, cols: usize) -> Result<(Vec<u8>, Vec<f32>)> {
    let bands = rows / FP8_BLOCK;
    let threads = std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .clamp(1, 8);
    let per = bands.div_ceil(threads).max(1);
    let mut codes = vec![0u8; rows * cols];
    let mut scales = vec![0f32; bands * (cols / FP8_BLOCK)];
    std::thread::scope(|s| -> Result<()> {
        let mut handles = Vec::new();
        for (ci, (cchunk, schunk)) in codes
            .chunks_mut(per * FP8_BLOCK * cols)
            .zip(scales.chunks_mut(per * (cols / FP8_BLOCK)))
            .enumerate()
        {
            let r0 = ci * per * FP8_BLOCK;
            let nr = cchunk.len() / cols;
            let src = &w[r0 * cols..(r0 + nr) * cols];
            handles.push(s.spawn(move || -> Result<()> {
                let q = quant_fp8_block32_f16(src, nr, cols)?;
                cchunk.copy_from_slice(&q.codes);
                schunk.copy_from_slice(&q.scales);
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|_| anyhow::anyhow!("FP8_BLOCK32 worker panicked"))??;
        }
        Ok(())
    })?;
    Ok((codes, scales))
}

#[cfg(test)]
mod dense_fmt_tests {
    use super::*;
    use onecat_weights::gguf_dequant::f32_to_f16;

    #[test]
    fn parse_and_policy() {
        assert_eq!(
            Dsv41DenseFormat::parse("INT8").unwrap(),
            Dsv41DenseFormat::Int8Qpn8
        );
        assert_eq!(
            Dsv41DenseFormat::parse("fp8").unwrap(),
            Dsv41DenseFormat::Fp8Block32
        );
        assert_eq!(
            Dsv41DenseFormat::parse("fp16").unwrap(),
            Dsv41DenseFormat::Fp16
        );
        assert!(Dsv41DenseFormat::parse("exl3").is_err());
        assert_eq!(
            Dsv41DenseFormat::select(false, Some("fp16")).unwrap(),
            Dsv41DenseFormat::Fp8Official
        );
        assert_eq!(
            Dsv41DenseFormat::select(true, None).unwrap(),
            Dsv41DenseFormat::Fp8Block32
        );
        assert_eq!(
            Dsv41DenseFormat::select(true, Some(" ")).unwrap(),
            Dsv41DenseFormat::Fp8Block32
        );
        assert_eq!(
            Dsv41DenseFormat::select(true, Some("int8")).unwrap(),
            Dsv41DenseFormat::Int8Qpn8
        );
        assert_eq!(
            Dsv41DenseFormat::select(true, Some("fp16")).unwrap(),
            Dsv41DenseFormat::Fp16
        );
        for p in [
            "layers.2.attn.compressor.wkv",
            "layers.2.attn.compressor.wgate",
            "layers.2.attn.indexer.wk",
            "layers.2.attn.indexer.wq_b",
            "lm_head",
        ] {
            assert_eq!(
                effective_format(Dsv41DenseFormat::Int8Qpn8, p),
                Dsv41DenseFormat::Fp16
            );
            assert_eq!(
                effective_format(Dsv41DenseFormat::Fp8Block32, p),
                Dsv41DenseFormat::Fp16
            );
        }
        assert_eq!(
            effective_format_ex(
                Dsv41DenseFormat::Int8Qpn8,
                "layers.2.attn.indexer.wq_b",
                true
            ),
            Dsv41DenseFormat::Int8Qpn8
        );
        assert_eq!(
            effective_format_ex(
                Dsv41DenseFormat::Fp8Block32,
                "layers.2.attn.indexer.wk",
                true
            ),
            Dsv41DenseFormat::Fp16
        );
        for p in [
            "layers.2.attn.wq_a",
            "layers.2.ffn.shared_experts.gate_up_proj",
        ] {
            assert_eq!(
                effective_format(Dsv41DenseFormat::Int8Qpn8, p),
                Dsv41DenseFormat::Int8Qpn8
            );
        }
        assert_eq!(int8_block_rows("layers.3.attn.wo_a", 4096, 1024), 1024);
        assert_eq!(int8_block_rows("layers.3.attn.wo_b", 5120, 1024), 5120);
    }

    /// TP4 (no PP, hidden 5120): the sharded dense slices stay FP8_BLOCK32-aligned (all 40 layers checked
    /// from the real headers in `official_dense_real_tp4_vs_f64`), `wo_a` keeps 2 whole 1024-row groups per
    /// rank, and INT8-QPN8 cannot hold the shared `down_proj` slice (k = 2304 / 4 = 576, not a multiple of 128).
    #[test]
    fn tp4_shapes_fp8_ok_int8_down_proj_refused() {
        for (p, n, k) in [
            ("attn.wo_a", 8192usize / 4, 4096usize),
            ("attn.wo_b", 5120, 8192 / 4),
            ("ffn.shared_experts.gate_up_proj", 2 * 2304 / 4, 5120),
            ("ffn.shared_experts.down_proj", 5120, 2304 / 4),
        ] {
            assert!(
                n.is_multiple_of(FP8_BLOCK) && k.is_multiple_of(FP8_BLOCK),
                "{p} [{n}, {k}]"
            );
        }
        assert_eq!((8192 / 4) / DSV41_WO_A_GROUP_ROWS, 2);
        assert!(LinearWeight::check_int8_qpn8(5120, 576, 5120).is_err());
        assert!(LinearWeight::check_int8_qpn8(5120, 2048, 5120).is_ok());
    }

    /// W20 `ONECAT_DSV41_LMHEAD_MAIN=int8`: only `lm_head` changes, to INT8-QPN8 in one scale block, whatever
    /// the store format; off keeps every earlier answer.
    #[test]
    fn head_int8_moves_only_the_head() {
        let all = [
            Dsv41DenseFormat::Fp16,
            Dsv41DenseFormat::Fp8Block32,
            Dsv41DenseFormat::Int8Qpn8,
            Dsv41DenseFormat::Fp8Official,
        ];
        let prefixes = [
            "lm_head",
            "layers.2.attn.wq_a",
            "layers.2.attn.indexer.wq_b",
            "layers.2.attn.compressor.wkv",
            "layers.2.attn.indexer.wk",
            "layers.2.attn.wo_a",
            "mtp.0.lm_head",
        ];
        for f in all {
            for p in prefixes {
                for qi in [false, true] {
                    assert_eq!(
                        effective_format_head(f, p, qi, false),
                        effective_format_ex(f, p, qi),
                        "{p} off"
                    );
                    let on = effective_format_head(f, p, qi, true);
                    if p == "lm_head" {
                        assert_eq!(on, Dsv41DenseFormat::Int8Qpn8, "{p} {f:?}");
                    } else {
                        assert_eq!(on, effective_format_ex(f, p, qi), "{p} on");
                    }
                }
            }
        }
        let (n, k) = (129_280 / 4, 5_120);
        assert_eq!(int8_block_rows("lm_head", n, DSV41_WO_A_GROUP_ROWS), n);
        assert!(LinearWeight::check_int8_qpn8(n as i32, k, n as i32).is_ok());
        assert!(!DenseStore::new(Dsv41DenseFormat::Fp8Block32, 0).head_int8);
        assert!(
            DenseStore::new(Dsv41DenseFormat::Fp8Block32, 0)
                .with_head_int8(true)
                .head_int8
        );
    }

    #[test]
    fn parallel_fp8_equals_single_call() {
        let (rows, cols) = (32 * 11, 96);
        let w: Vec<u16> = (0..rows * cols)
            .map(|i| f32_to_f16(((i * 7919 % 1013) as f32 - 506.0) * 1e-3))
            .collect();
        let one = quant_fp8_block32_f16(&w, rows, cols).unwrap();
        let (codes, scales) = quant_fp8_block32_parallel(&w, rows, cols).unwrap();
        assert_eq!(codes, one.codes);
        assert_eq!(scales, one.scales);
    }
}
