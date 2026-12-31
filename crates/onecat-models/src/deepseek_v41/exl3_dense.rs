// SPDX-License-Identifier: Apache-2.0
// 1CatRT — dense EXL3 weights of one (stage, rank) dequantised to FP16 on the device.
//
// `for_each_exl3_dense_fp16` builds, one canonical tensor at a time, the FP16 `[rows, cols]`
// row-major buffer (rows = out features) of every dense EXL3 linear the rank keeps, already
// TP-sliced (`onecat_exl3::plan::dense_jobs_for_layers`), and hands it to a callback
// (optb/dense: `DenseStore::insert_fp16`, which converts and frees it). Only one FP16 tensor is
// alive at a time (largest: the lm_head shard, 0.62 GiB at TP2).
//
// Per chunk (whole had128 blocks along n, the whole blocks covering the job's k): pread the trellis
// window, dequant on the GPU with optb/m2's `onecat_dequant_exl3_to_fp16` (original basis,
// `[k, n_c]` FP16), copy it back, transpose on the host to `[n_c, k]`, keep the rank's sub-slice
// (only when a TP4 slice cuts a had128 block) and upload it as a contiguous run of rows.
// Host RAM per chunk <= `DENSE_CHUNK_ELEMS` x 4 B; device temps ~48 MiB, freed on return.
//
// Raw (non-EXL3) tensors (norms, router, `attn_sink`, `hc_*`, embedding) come from the aux `.1cw`
// (`onecat pack` of the EXL3 dir, see `onecat_weights::pack_dsv41_exl3`), not from here.

use std::collections::BTreeMap;
use std::ops::Range;

use anyhow::{Context, Result, ensure};
use onecat_exl3::dense::{
    DENSE_CHUNK_ELEMS, dense_chunks, extract_kept, job_cols, read_fp16_range, read_trellis_window,
    transpose_kn_to_nk,
};
use onecat_exl3::exl3::Exl3Linear;
use onecat_exl3::plan::{DenseJob, dense_jobs_for_layers_with};
use onecat_exl3::st::ShardedSafetensors;
use onecat_ops::linear as ops_linear;
use onecat_ops::mem as ops_mem;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDequantExl3Desc, OnecatStream, Session,
};

use super::moe_exl3::EXL3_CODEBOOK_MUL1;

/// What one rank's dense pass did (for the load log).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Exl3DenseStats {
    pub(super) tensors: usize,
    pub(super) chunks: usize,
    pub(super) trellis_bytes: u64,
    pub(super) fp16_bytes: u64,
}

/// Dequantises every dense EXL3 linear of the stage holding `layers` (+ the head when
/// `has_head`) for `rank` of `tp`, and calls `sink(canonical, rows, cols, fp16_buffer)` once per
/// canonical tensor. Tensors for which `skip(canonical)` is true are not touched; tensors for which
/// `replicate(canonical)` is true are kept whole instead of TP-sliced (W18 no-DCP indexer).
#[allow(clippy::too_many_arguments)]
pub(super) fn for_each_exl3_dense_fp16(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layers: Range<usize>,
    has_head: bool,
    tp: usize,
    rank: usize,
    stream: OnecatStream,
    replicate: impl Fn(&str) -> bool,
    skip: impl Fn(&str) -> bool,
    sink: impl FnMut(&str, usize, usize, DeviceBuffer) -> Result<()>,
) -> Result<Exl3DenseStats> {
    let jobs = dense_jobs_for_layers_with(lins, layers, has_head, tp, rank, replicate)?;
    for_each_exl3_dense_job_fp16(sess, st, lins, &jobs, rank, stream, skip, sink)
}

/// [`for_each_exl3_dense_fp16`] over an explicit job list (the DSpark drafter's
/// `onecat_exl3::mtp::mtp_dense_jobs`: `base` = checkpoint name, `canonical` = drafter store name).
#[allow(clippy::too_many_arguments)]
pub(super) fn for_each_exl3_dense_job_fp16(
    sess: &Session,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    jobs: &[DenseJob],
    rank: usize,
    stream: OnecatStream,
    skip: impl Fn(&str) -> bool,
    mut sink: impl FnMut(&str, usize, usize, DeviceBuffer) -> Result<()>,
) -> Result<Exl3DenseStats> {
    // Group by canonical tensor (wo_a groups and shared w1/w3 share one destination).
    let mut by_canon: BTreeMap<String, Vec<&DenseJob>> = BTreeMap::new();
    for j in jobs {
        if !skip(&j.canonical) {
            by_canon.entry(j.canonical.clone()).or_default().push(j);
        }
    }
    // Plan every chunk first: shapes, coverage and temp sizes are checked before any upload.
    let (mut max_tr, mut max_k, mut max_n, mut max_kn) = (0usize, 0usize, 0usize, 0usize);
    let mut plans = Vec::with_capacity(by_canon.len());
    for (canon, js) in &by_canon {
        let (rows, cols) = (js[0].dst_rows, job_cols(js[0]));
        let mut seen = 0usize;
        let mut parts = Vec::with_capacity(js.len());
        for j in js {
            ensure!(
                j.dst_rows == rows && job_cols(j) == cols,
                "{canon}: inconsistent canonical shape"
            );
            seen += j.n_range.len();
            let lin = lins
                .get(&j.base)
                .with_context(|| format!("{} is not an EXL3 linear", j.base))?;
            let chunks = dense_chunks(lin, j, DENSE_CHUNK_ELEMS)?;
            for c in &chunks {
                max_tr = max_tr.max(c.win.tiles() * lin.tile_bytes());
                max_k = max_k.max(c.k());
                max_n = max_n.max(c.n());
                max_kn = max_kn.max(c.k() * c.n());
            }
            parts.push((*j, lin, chunks));
        }
        ensure!(seen == rows, "{canon}: {seen} of {rows} rows covered");
        plans.push((canon.as_str(), rows, cols, parts));
    }
    let mut stats = Exl3DenseStats::default();
    if plans.is_empty() {
        return Ok(stats);
    }
    // Temporaries (also each tensor's FP16 copy below) stay out of a W29 drafter region: see
    // `onecat_ops::without_alloc_redirect`.
    let temp = |n: usize| onecat_ops::without_alloc_redirect(|| sess.alloc_buffer(n));
    let d_tr = temp(max_tr)?;
    let d_suh = temp(max_k * 2)?;
    let d_svh = temp(max_n * 2)?;
    let d_out = temp(max_kn * 2)?;
    let d_scr = temp(max_kn * 4)?;
    let (mut host_tr, mut host_kn, mut host_nk, mut host_keep) =
        (Vec::new(), Vec::<u16>::new(), Vec::new(), Vec::new());
    for (canon, rows, cols, parts) in plans {
        let buf = temp(rows * cols * 2)?;
        for (job, lin, chunks) in parts {
            // Every chunk of a job spans the same covering k blocks.
            let (k0, kc) = (chunks[0].k0(), chunks[0].k());
            let suh = read_fp16_range(st, &lin.suh, k0, kc)?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_suh), &suh, stream)?;
            for c in &chunks {
                let (k, n) = (c.k(), c.n());
                read_trellis_window(st, lin, c.win, &mut host_tr)?;
                let svh = read_fp16_range(st, &lin.svh, c.n0(), n)?;
                ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_tr), &host_tr, stream)?;
                ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_svh), &svh, stream)?;
                let d = OnecatDequantExl3Desc {
                    trellis: DevicePtr::from_buf(&d_tr).as_ptr(),
                    suh: DevicePtr::from_buf(&d_suh).as_ptr(),
                    svh: DevicePtr::from_buf(&d_svh).as_ptr(),
                    out_fp16: DeviceMutPtr::from_buf(&d_out).as_mut_ptr(),
                    scratch: DeviceMutPtr::from_buf(&d_scr).as_typed_mut_ptr::<f32>(),
                    k: k as i32,
                    n_total: n as i32,
                    n_start: 0,
                    n_count: n as i32,
                    ldo: n as i32,
                    k2: lin.k_x2 as i32,
                    codebook: EXL3_CODEBOOK_MUL1,
                    apply_hadamard: true,
                };
                ops_linear::dequant_exl3_to_fp16(&d, stream)
                    .with_context(|| format!("EXL3 dequant {} {c:?}", job.base))?;
                host_kn.resize(k * n, 0);
                ops_mem::memcpy_d2h_slice_async(&mut host_kn, DevicePtr::from_buf(&d_out), stream)?;
                ops_mem::stream_sync(stream)?;
                transpose_kn_to_nk(&host_kn, k, n, &mut host_nk);
                ensure!(
                    k == kc && c.keep_k == cols && (c.dst_row + c.keep_n) * cols * 2 <= buf.len(),
                    "{canon}: chunk {c:?} outside {rows}x{cols}"
                );
                let rows_out = if c.keeps_all() {
                    &host_nk
                } else {
                    extract_kept(c, &host_nk, &mut host_keep);
                    &host_keep
                };
                ops_mem::memcpy_h2d_slice_async(
                    DeviceMutPtr::from_buf_offset(&buf, c.dst_row * cols * 2),
                    rows_out,
                    stream,
                )?;
                // Host vectors and device temps are reused by the next chunk.
                ops_mem::stream_sync(stream)?;
                stats.chunks += 1;
                stats.trellis_bytes += host_tr.len() as u64;
            }
        }
        stats.tensors += 1;
        stats.fp16_bytes += (rows * cols * 2) as u64;
        sink(canon, rows, cols, buf).with_context(|| format!("dense sink for {canon}"))?;
    }
    tracing::info!(
        rank,
        tensors = stats.tensors,
        chunks = stats.chunks,
        trellis_mib = stats.trellis_bytes as f64 / (1024.0 * 1024.0),
        fp16_mib = stats.fp16_bytes as f64 / (1024.0 * 1024.0),
        "dequantised EXL3 dense weights"
    );
    Ok(stats)
}
