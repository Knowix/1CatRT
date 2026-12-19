// SPDX-License-Identifier: Apache-2.0
// 1CatRT — dense EXL3 weights of one (stage, rank) dequantised to FP16 on the device.
//
// Hook for the FP16 dense compute path (branch optb/dense): `load_exl3_dense_fp16` returns one
// FP16 `[rows, cols]` row-major buffer per canonical 1CatRT tensor name (`layers.L.attn.wq_b`,
// `layers.L.ffn.shared_experts.gate_up_proj`, `lm_head.weight`, ...), already sliced for the
// rank's TP share (`onecat_exl3::plan::dense_jobs`). Raw (non-EXL3) tensors such as norms,
// router weights, `attn_sink` and the embedding are not handled here: read them with
// `ShardedSafetensors::read_vec` and map names with `onecat_exl3::dsv41::map_tensor`.
//
// Host RAM: one trellis window of at most `DENSE_STAGING_BYTES` (64 MiB) plus its suh/svh slices;
// the device keeps one staging buffer of the largest window. The dequant itself is m2's kernel
// (`Exl3Kernels::dense_dequant_fp16`); until it is linked this fails loudly.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::dense::{
    DENSE_STAGING_BYTES, dense_chunks, job_cols, read_fp16_range, read_trellis_window,
};
use onecat_exl3::exl3::Exl3Linear;
use onecat_exl3::plan::{Topology, dense_jobs};
use onecat_exl3::st::ShardedSafetensors;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};

use super::moe_exl3::{Exl3DenseDequantDesc, exl3_kernels};

/// One canonical dense tensor of this rank, FP16 `[rows, cols]` row-major (rows = out features).
#[allow(dead_code)] // consumed by optb/dense
pub(super) struct Exl3DenseTensor {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) buf: DeviceBuffer,
}

/// Dequantises every dense EXL3 linear `(stage, rank)` keeps to FP16 on `sess`'s device.
#[allow(dead_code)] // consumed by optb/dense
pub(super) fn load_exl3_dense_fp16(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    topo: &Topology,
    stage: usize,
    rank: usize,
    stream: OnecatStream,
) -> Result<BTreeMap<String, Exl3DenseTensor>> {
    let jobs = dense_jobs(st, topo, stage, rank)?;
    // Plan every chunk first: shapes, coverage and staging sizes are checked before any upload.
    let mut shapes: BTreeMap<&str, (usize, usize, usize)> = BTreeMap::new(); // rows, cols, rows seen
    let mut plan = Vec::with_capacity(jobs.len());
    let (mut max_tr, mut max_k, mut max_n) = (0usize, 0usize, 0usize);
    for job in &jobs {
        let lin = lins
            .get(&job.base)
            .with_context(|| format!("{} is not an EXL3 linear", job.base))?;
        let cols = job_cols(job);
        let e = shapes
            .entry(job.canonical.as_str())
            .or_insert((job.dst_rows, cols, 0));
        ensure!(
            e.0 == job.dst_rows && e.1 == cols,
            "{}: inconsistent canonical shape ({}x{} vs {}x{})",
            job.canonical,
            e.0,
            e.1,
            job.dst_rows,
            cols
        );
        e.2 += job.n_range.len();
        let chunks = dense_chunks(lin, job, DENSE_STAGING_BYTES)?;
        for c in &chunks {
            max_tr = max_tr.max(c.win.tiles() * lin.tile_bytes());
            max_k = max_k.max(c.k());
            max_n = max_n.max(c.n());
        }
        plan.push((job, lin, chunks));
    }
    for (name, (rows, _, seen)) in &shapes {
        ensure!(rows == seen, "{name}: {seen} of {rows} rows covered");
    }
    let mut out = BTreeMap::new();
    for (name, &(rows, cols, _)) in &shapes {
        let buf = sess.alloc_buffer(rows * cols * 2)?;
        out.insert(name.to_string(), Exl3DenseTensor { rows, cols, buf });
    }
    if plan.is_empty() {
        return Ok(out);
    }
    let d_tr = sess.alloc_buffer(max_tr)?;
    let d_suh = sess.alloc_buffer(max_k * 2)?;
    let d_svh = sess.alloc_buffer(max_n * 2)?;
    let kern = exl3_kernels();
    let mut host = Vec::new();
    let mut bytes = 0u64;
    for (job, lin, chunks) in &plan {
        let t = &out[&job.canonical];
        let svh = read_fp16_range(st, &lin.svh, job.n_range.start, job.n_range.len())?;
        ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_svh), &svh, stream)?;
        for c in chunks {
            read_trellis_window(st, lin, c.win, &mut host)?;
            let suh = read_fp16_range(st, &lin.suh, c.k0(), c.k())?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_tr), &host, stream)?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_suh), &suh, stream)?;
            let elem = c.dst_row * t.cols + c.dst_col;
            if (elem + (c.n() - 1) * t.cols + c.k()) * 2 > t.buf.len() {
                bail!("{}: chunk {c:?} outside {}x{}", job.base, t.rows, t.cols);
            }
            let d = Exl3DenseDequantDesc {
                trellis: DevicePtr::from_buf(&d_tr),
                suh: DevicePtr::from_buf(&d_suh),
                svh: DevicePtr::from_buf(&d_svh),
                out_fp16: DeviceMutPtr::from_buf_offset(&t.buf, elem * 2),
                ld_out: t.cols as i32,
                k: c.k() as i32,
                n: c.n() as i32,
                k_x2: lin.k_x2 as i32,
            };
            kern.dense_dequant_fp16(sess, &d, stream)
                .with_context(|| format!("dequant {} {c:?}", job.base))?;
            // Host buffers and the device staging are reused by the next chunk.
            ops_mem::stream_sync(stream)?;
            bytes += host.len() as u64;
        }
    }
    tracing::info!(
        stage,
        rank,
        tensors = out.len(),
        trellis_mib = bytes as f64 / (1024.0 * 1024.0),
        fp16_mib = out.values().map(|t| t.buf.len()).sum::<usize>() as f64 / (1024.0 * 1024.0),
        "dequantised EXL3 dense weights"
    );
    Ok(out)
}
