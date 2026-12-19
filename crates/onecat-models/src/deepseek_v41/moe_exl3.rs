// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1 routed experts read straight from an EXL3 safetensors checkpoint
// (Mia-AiLab DeepSeek-V4.1-Flash-1214 1.55 bpw: mixed K = 1 / 1.5 / 2 / 2.5 per expert).
//
// Modeled on PR #1939's moe_gguf.rs: `MoeWeights.exl3` carries the rank's experts; when set,
// `run_moe_block` routes through `run_exl3_routed` instead of the MXFP4 paths, and the block's
// existing FP32 all-reduce sums the partial outputs (TP "Inter": every rank holds a 1/tp slice of
// each expert's intermediate; "ExpertParallel": every rank holds whole experts).
//
// No repack on disk: experts are `pread` from the shards and permuted to strip-major on the host,
// one expert linear at a time, through a bounded staging buffer (default 64 MiB).
//
// The SM70 kernels come from branch optb/m2 (port of vLLM's exl3_moe_sm70.cu, mixed-K variant).
// Until that lands, `UnlinkedExl3Kernels` fails loudly; the interface below is what m3 assumes.

use std::collections::BTreeMap;
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use onecat_exl3::exl3::Exl3Linear;
use onecat_exl3::expert_pack::{
    ExpertLayerTables, PACK_PARTS, PackPart, PackSink, RankSlice, pack_layer, plan_layer,
};
use onecat_exl3::st::ShardedSafetensors;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::DeepseekV41Rank;
use super::types::DSV41_SWIGLU_LIMIT;

/// Host staging bound for the expert upload (pageable; flushed with a stream sync).
pub(super) const EXL3_STAGING_BYTES: usize = 64 * 1024 * 1024;

/// One layer's rank-local routed experts on the device.
pub(super) struct Exl3MoeExperts {
    /// Bulk parts (`W1`, `W3`, `W2` trellis words; `Suh*`/`Svh*` FP16 scales).
    pub(super) parts: BTreeMap<PackPart, DeviceBuffer>,
    /// `[E_local] i64` word offsets of w1/w3 (shared) and w2; `[E_local] i32` 2*K.
    pub(super) offs13: DeviceBuffer,
    pub(super) kx2_13: DeviceBuffer,
    pub(super) offs2: DeviceBuffer,
    pub(super) kx2_2: DeviceBuffer,
    /// `[E] i32` global expert id -> local index, -1 when another rank owns it.
    pub(super) global_to_local: DeviceBuffer,
    pub(super) tables: ExpertLayerTables,
}

#[allow(dead_code)] // `part` and the dense hook are consumed by optb/m2's kernel wrappers.
impl Exl3MoeExperts {
    pub(super) fn part(&self, p: PackPart) -> DevicePtr {
        DevicePtr::from_buf(&self.parts[&p])
    }
    pub(super) fn device_bytes(&self) -> usize {
        self.parts.values().map(DeviceBuffer::len).sum::<usize>()
            + self.offs13.len()
            + self.kx2_13.len()
            + self.offs2.len()
            + self.kx2_2.len()
            + self.global_to_local.len()
    }
}

/// Everything one routed pass needs (device pointers; graph-capturable, no host sync).
#[allow(dead_code)] // read by optb/m2's kernel wrapper
pub(super) struct Exl3MoeForwardDesc<'a> {
    pub(super) experts: &'a Exl3MoeExperts,
    /// `[T, hidden]` FP16 (post-norm block input).
    pub(super) hidden_in: DevicePtr,
    /// `[T, top_k]` I32 global expert ids / FP32 routing weights (scaled, normalised).
    pub(super) expert_ids: DevicePtr,
    pub(super) expert_weights: DevicePtr,
    /// `[T, hidden]` FP32 partial routed output of this rank (summed by the block all-reduce).
    pub(super) out_fp32: DeviceMutPtr,
    pub(super) workspace: DeviceMutPtr,
    pub(super) workspace_bytes: usize,
    pub(super) num_tokens: i32,
    pub(super) top_k: i32,
    pub(super) swiglu_limit: f32,
}

/// One dense dequant call: a window of whole had128 blocks of an EXL3 linear (`exl3_dense.rs`
/// cuts it), written as FP16 in 1CatRT's `[n, k]` (out-features-major) orientation into a strided
/// destination block. EXL3 stores `W [k, n]` with `y = x @ W`; the block is
/// `out[j][i] = W[k0 + i][n0 + j]` for `i < k`, `j < n`.
#[allow(dead_code)] // built by exl3_dense.rs, consumed by optb/m2's kernel wrapper
pub(super) struct Exl3DenseDequantDesc {
    /// int16 `[k/16, n/16, 16K]` window, exllamav3 tile order (sm80, no colmajor marker).
    pub(super) trellis: DevicePtr,
    /// fp16 `[k]` / `[n]`: the window's slices of `suh` / `svh`.
    pub(super) suh: DevicePtr,
    pub(super) svh: DevicePtr,
    /// Element (0, 0) of the output block; `ld_out` elements between output rows.
    pub(super) out_fp16: DeviceMutPtr,
    pub(super) ld_out: i32,
    /// Window size in elements (multiples of 128) and 2 * bits (10 for K5, 12 for K6).
    pub(super) k: i32,
    pub(super) n: i32,
    pub(super) k_x2: i32,
}

/// The SM70 EXL3 kernels m3 expects from branch optb/m2.
pub(super) trait Exl3Kernels: Send + Sync {
    /// pre(had128(x * suh)) -> gemv w1 & w3 (fused, shared offsets) -> mid(SwiGLU with limit,
    /// had128, svh/suh) -> gemv w2 -> post(had128, svh, routing weight, sum over top_k).
    /// Slots whose `global_to_local` is -1 are skipped.
    fn routed_forward(
        &self,
        sess: &Session,
        d: &Exl3MoeForwardDesc<'_>,
        stream: OnecatStream,
    ) -> Result<()>;
    /// W = diag(suh) H T H diag(svh) of one window, to FP16 `[n, k]` (strided).
    #[allow(dead_code)]
    fn dense_dequant_fp16(
        &self,
        sess: &Session,
        d: &Exl3DenseDequantDesc,
        stream: OnecatStream,
    ) -> Result<()>;
}

/// Placeholder until optb/m2's kernels are linked into lib1cat_sm70.
pub(super) struct UnlinkedExl3Kernels;

impl Exl3Kernels for UnlinkedExl3Kernels {
    fn routed_forward(
        &self,
        _: &Session,
        _: &Exl3MoeForwardDesc<'_>,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("EXL3 SM70 MoE kernel not linked (needs branch optb/m2: exl3 mixed-K moe)")
    }
    fn dense_dequant_fp16(
        &self,
        _: &Session,
        _: &Exl3DenseDequantDesc,
        _: OnecatStream,
    ) -> Result<()> {
        bail!("EXL3 SM70 dense dequant kernel not linked (needs branch optb/m2)")
    }
}

pub(super) fn exl3_kernels() -> Arc<dyn Exl3Kernels> {
    Arc::new(UnlinkedExl3Kernels)
}

/// Uploads packed parts through a bounded host staging buffer.
struct DeviceSink<'a> {
    bufs: &'a BTreeMap<PackPart, DeviceBuffer>,
    cursor: BTreeMap<PackPart, usize>,
    staged: Vec<(PackPart, Vec<u8>)>,
    staged_bytes: usize,
    limit: usize,
    stream: OnecatStream,
}

impl DeviceSink<'_> {
    fn flush(&mut self) -> Result<()> {
        for (p, bytes) in self.staged.drain(..) {
            let off = self.cursor.entry(p).or_default();
            let buf = &self.bufs[&p];
            if *off + bytes.len() > buf.len() {
                bail!(
                    "EXL3 pack overflow in {p:?}: {} + {} > {}",
                    off,
                    bytes.len(),
                    buf.len()
                );
            }
            ops_mem::memcpy_h2d_slice_async(
                DeviceMutPtr::from_buf_offset(buf, *off),
                &bytes,
                self.stream,
            )?;
            *off += bytes.len();
        }
        // The staging vectors are dropped after this sync, so pageable copies are complete.
        ops_mem::stream_sync(self.stream)?;
        self.staged_bytes = 0;
        Ok(())
    }
}

impl PackSink for DeviceSink<'_> {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()> {
        match self.staged.last_mut() {
            Some((p, v)) if *p == part => v.extend_from_slice(bytes),
            _ => self.staged.push((part, bytes.to_vec())),
        }
        self.staged_bytes += bytes.len();
        if self.staged_bytes >= self.limit {
            self.flush()?;
        }
        Ok(())
    }
}

fn upload<T: Copy>(sess: &Session, v: &[T], stream: OnecatStream) -> Result<DeviceBuffer> {
    let buf = sess.alloc_buffer(std::mem::size_of_val(v))?;
    buf.copy_from_host_slice(v, stream)?;
    Ok(buf)
}

/// Loads layer `layer`'s experts for `slice` from the EXL3 checkpoint onto the device.
pub(super) fn load_exl3_layer_experts(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
    stream: OnecatStream,
) -> Result<Exl3MoeExperts> {
    let (tables, local) = plan_layer(st, lins, layer, num_experts, slice)
        .with_context(|| format!("EXL3 experts of layer {layer}"))?;
    let mut parts = BTreeMap::new();
    for p in PACK_PARTS {
        parts.insert(p, sess.alloc_buffer(tables.part_bytes[&p] as usize)?);
    }
    let mut sink = DeviceSink {
        bufs: &parts,
        cursor: BTreeMap::new(),
        staged: Vec::new(),
        staged_bytes: 0,
        limit: EXL3_STAGING_BYTES,
        stream,
    };
    pack_layer(st, &tables, &local, &mut sink)?;
    sink.flush()?;
    for p in PACK_PARTS {
        let got = sink.cursor.get(&p).copied().unwrap_or(0);
        if got as u64 != tables.part_bytes[&p] {
            bail!(
                "layer {layer} {p:?}: uploaded {got} B, planned {}",
                tables.part_bytes[&p]
            );
        }
    }
    let ex = Exl3MoeExperts {
        offs13: upload(sess, &tables.offs13_words, stream)?,
        kx2_13: upload(sess, &tables.kx2_13, stream)?,
        offs2: upload(sess, &tables.offs2_words, stream)?,
        kx2_2: upload(sess, &tables.kx2_2, stream)?,
        global_to_local: upload(sess, &tables.global_to_local, stream)?,
        parts,
        tables,
    };
    ops_mem::stream_sync(stream)?;
    tracing::info!(
        layer,
        rank = slice.rank,
        tp = slice.tp,
        local_experts = ex.tables.local_experts.len(),
        device_mib = ex.device_bytes() as f64 / (1024.0 * 1024.0),
        "loaded EXL3 routed experts"
    );
    Ok(ex)
}

impl DeepseekV41Rank {
    /// Routed experts of an EXL3 checkpoint into `d_moe_out_fp32` (partial; the block
    /// all-reduce after the shared-expert add sums the ranks).
    pub(super) fn run_exl3_routed(
        &self,
        sess: &Session,
        ex: &Exl3MoeExperts,
        top_k: i32,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let d = Exl3MoeForwardDesc {
            experts: ex,
            hidden_in: DevicePtr::from_buf(&self.d_block_in),
            expert_ids: DevicePtr::from_buf(&self.d_expert_ids),
            expert_weights: DevicePtr::from_buf(&self.d_expert_weights),
            out_fp32: DeviceMutPtr::from_buf(&self.d_moe_out_fp32),
            workspace: DeviceMutPtr::from_buf(&self.d_workspace),
            workspace_bytes: self.d_workspace.len(),
            num_tokens,
            top_k,
            swiglu_limit: DSV41_SWIGLU_LIMIT,
        };
        exl3_kernels().routed_forward(sess, &d, stream)
    }
}
