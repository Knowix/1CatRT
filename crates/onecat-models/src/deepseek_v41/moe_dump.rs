// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb V9b capture hook: the real routed-MoE inputs of chosen layers, written once per rank.
//
// Auditor CHECKPOINT-4 V9b compares the routed EP4 4-rank sum of layers 1, 14, 20 and 39 with an
// all-expert float64 reference, on REAL router outputs for REAL tokens. Those exist only inside an
// engine run. So this hook (off unless `ONECAT_DSV41_MOE_DUMP_DIR` is set) writes, right after a
// layer's routed MoE:
//   - the block input that the experts read (`d_block_in`, FP16 `[rows, H]`),
//   - the router's global ids and weights (`[rows, top_k]` i32 / f32),
//   - the rank's own routed partial (`d_moe_out_fp32`, EXL3 path only).
// `exl3_gpu_check::exl3_v9b_routed_layers` replays the inputs on one GPU (the 4 ranks' expert sets
// in turn), and `tools/optb/v9b_check.py` does the float64 comparison.
//
// Environment (shared shape, see diag_capture.rs; spec `diag_capture::MOE`):
//   ONECAT_DSV41_MOE_DUMP_DIR         output dir (files under L<layer>/, one set per rank)
//   ONECAT_DSV41_MOE_DUMP_LAYERS      global layer ids, comma separated (default 1,14,20,39)
//   ONECAT_DSV41_MOE_DUMP_ROWS        rows (tokens) written, from row 0 (default 64)
//   ONECAT_DSV41_MOE_DUMP_MIN_TOKENS  only forwards with at least this many tokens (default 2, so a
//                                     decode step never dumps)
//
// One dump per (rank, layer) per process: the first qualifying forward, i.e. the first prefill chunk
// of the first request. Existing files are never overwritten.
//
// Eager mode only, because it syncs the stream: the load fails if the variable is set while CUDA
// graphs are on (diag_capture::check_at_load). The M3 configuration runs GRAPHS=0. When the variable
// is unset the hook costs one OnceLock read per layer.
//
// Files per rank R:
//   x_rR.f16 [rows, H]
//   ids_rR.i32 [rows, top_k]
//   w_rR.f32 [rows, top_k]
//   y_rR.f32 [rows, H]   EXL3 only
//   tok_rR.i32 [rows]    the step's token ids of the kept rows
//   pos_rR.i32 [rows]    the step's positions of the kept rows (row 0 = position 0 on a first chunk)
//   meta_rR.json         includes the rank's local experts and ksplit

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use onecat_ops::OnecatStream;
use onecat_ops::mem as ops_mem;

use super::DeepseekV41Rank;
use super::diag_capture::{self as dc, le, write_new};
use super::types::DeepseekV41Layer;

/// Host copy of one layer's routed-MoE inputs (and the rank's routed partial) for one rank.
pub(super) struct MoeCapture<'a> {
    pub layer: usize,
    pub rank: usize,
    pub tp: usize,
    /// Tokens of the forward that was captured (rows <= num_tokens are written).
    pub num_tokens: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub x: &'a [u16],
    pub ids: &'a [i32],
    pub w: &'a [f32],
    pub y: Option<&'a [f32]>,
    /// The step's token ids and positions of the kept rows.
    pub tok: &'a [i32],
    pub pos: &'a [i32],
    pub local_experts: Option<&'a [usize]>,
    pub ksplit: Option<i32>,
}

/// Writes one rank's capture of one layer under `dir/L<layer>/` and returns that directory.
pub(super) fn write_capture(dir: &Path, c: &MoeCapture) -> Result<PathBuf> {
    ensure!(c.hidden > 0 && c.top_k > 0, "empty shape");
    let rows = c.x.len() / c.hidden;
    ensure!(
        c.x.len() == rows * c.hidden
            && c.ids.len() == rows * c.top_k
            && c.w.len() == rows * c.top_k
            && c.y.is_none_or(|y| y.len() == rows * c.hidden)
            && c.tok.len() == rows
            && c.pos.len() == rows
            && rows <= c.num_tokens,
        "capture shapes disagree (rows {rows})"
    );
    let ld = dc::layer_dir(dir, c.layer)?;
    let r = c.rank;
    write_new(&ld.join(format!("x_r{r}.f16")), &le(c.x, u16::to_le_bytes))?;
    write_new(
        &ld.join(format!("ids_r{r}.i32")),
        &le(c.ids, i32::to_le_bytes),
    )?;
    write_new(&ld.join(format!("w_r{r}.f32")), &le(c.w, f32::to_le_bytes))?;
    if let Some(y) = c.y {
        write_new(&ld.join(format!("y_r{r}.f32")), &le(y, f32::to_le_bytes))?;
    }
    dc::write_step_rows(&dc::MOE, &ld, r, c.tok, c.pos)?;
    let meta = serde_json::json!({
        "layer": c.layer, "rank": r, "tp": c.tp, "num_tokens": c.num_tokens, "rows": rows,
        "hidden": c.hidden, "top_k": c.top_k, "has_y": c.y.is_some(),
        "local_experts": c.local_experts, "ksplit": c.ksplit,
        "tok0": c.tok.first(), "pos0": c.pos.first(),
        "x": "f16 [rows, hidden] = d_block_in (routed-MoE input)",
        "ids": "i32 [rows, top_k] router global expert ids",
        "w": "f32 [rows, top_k] router weights (scaled, normalised)",
        "y": "f32 [rows, hidden] = d_moe_out_fp32, this rank's routed partial (before shared add / all-reduce)",
        "tok": "i32 [rows] step token ids", "pos": "i32 [rows] step positions",
    });
    write_new(
        &ld.join(format!("meta_r{r}.json")),
        &serde_json::to_vec_pretty(&meta)?,
    )?;
    Ok(ld)
}

/// One rank's capture of one layer, read back (replay test and the CPU round-trip test).
#[cfg(test)]
pub(super) struct CaptureIn {
    pub rows: usize,
    pub hidden: usize,
    pub top_k: usize,
    pub x: Vec<u16>,
    pub ids: Vec<i32>,
    pub w: Vec<f32>,
    pub y: Option<Vec<f32>>,
    pub tok: Vec<i32>,
    pub pos: Vec<i32>,
    pub meta: serde_json::Value,
}

#[cfg(test)]
pub(super) fn read_capture(dir: &Path, layer: usize, rank: usize) -> Result<CaptureIn> {
    use anyhow::Context;
    let ld = dir.join(format!("L{layer:02}"));
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(ld.join(format!("meta_r{rank}.json")))
            .with_context(|| format!("capture of layer {layer} rank {rank} in {}", ld.display()))?,
    )?;
    let get = |k: &str| -> Result<usize> {
        meta[k]
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| anyhow::anyhow!("meta_r{rank}.json: no {k}"))
    };
    let (rows, hidden, top_k) = (get("rows")?, get("hidden")?, get("top_k")?);
    ensure!(get("layer")? == layer, "meta layer != {layer}");
    let read = |name: String, elems: usize, size: usize| -> Result<Vec<u8>> {
        let b = std::fs::read(ld.join(&name)).with_context(|| format!("read {name}"))?;
        ensure!(
            b.len() == elems * size,
            "{name}: {} bytes, expected {}",
            b.len(),
            elems * size
        );
        Ok(b)
    };
    let x = read(format!("x_r{rank}.f16"), rows * hidden, 2)?
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let ids = read(format!("ids_r{rank}.i32"), rows * top_k, 4)?
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let w = read(format!("w_r{rank}.f32"), rows * top_k, 4)?
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let i32s = |name: String| -> Result<Vec<i32>> {
        Ok(read(name, rows, 4)?
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    };
    let tok = i32s(format!("tok_r{rank}.i32"))?;
    let pos = i32s(format!("pos_r{rank}.i32"))?;
    let y = if meta["has_y"].as_bool() == Some(true) {
        Some(
            read(format!("y_r{rank}.f32"), rows * hidden, 4)?
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    } else {
        None
    };
    Ok(CaptureIn {
        rows,
        hidden,
        top_k,
        x,
        ids,
        w,
        y,
        tok,
        pos,
        meta,
    })
}

impl DeepseekV41Rank {
    /// V9b capture after `run_moe_block` of `layer` (no-op unless `ONECAT_DSV41_MOE_DUMP_DIR`).
    pub(super) fn maybe_dump_moe(
        &self,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(c) = dc::wants(&dc::MOE, layer.global_id, num_tokens) else {
            return Ok(());
        };
        if !dc::claim(&dc::MOE, self.rank, layer.global_id)? {
            return Ok(());
        }
        let (h, k) = (self.hidden_size as usize, self.top_k as usize);
        let rows = (num_tokens as usize).min(c.rows);
        let (tok, pos) = dc::step_rows(self.rank, rows)?;
        let mut x = vec![0u16; rows * h];
        let mut ids = vec![0i32; rows * k];
        let mut w = vec![0f32; rows * k];
        self.d_block_in.copy_to_host_slice(&mut x, stream)?;
        self.d_expert_ids.copy_to_host_slice(&mut ids, stream)?;
        self.d_expert_weights.copy_to_host_slice(&mut w, stream)?;
        let ex = layer.moe.exl3.as_ref();
        let mut y = ex.map(|_| vec![0f32; rows * h]);
        if let Some(y) = y.as_mut() {
            self.d_moe_out_fp32.copy_to_host_slice(y, stream)?;
        }
        ops_mem::stream_sync(stream)?;
        let ld = write_capture(
            &c.dir,
            &MoeCapture {
                layer: layer.global_id,
                rank: self.rank,
                tp: self.tp_size,
                num_tokens: num_tokens as usize,
                hidden: h,
                top_k: k,
                x: &x,
                ids: &ids,
                w: &w,
                y: y.as_deref(),
                tok: &tok,
                pos: &pos,
                local_experts: ex.map(|e| e.tables.local_experts.as_slice()),
                ksplit: ex.map(|e| e.ksplit),
            },
        )?;
        dc::log_written(
            &dc::MOE,
            layer.global_id,
            self.rank,
            rows,
            num_tokens,
            tok[0],
            pos[0],
            &ld,
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// CPU only: the files the engine writes are what the replay test reads, bit for bit.
    #[test]
    fn moe_dump_capture_round_trip() {
        let dir = std::env::temp_dir().join(format!("v9b_capture_rt_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (rows, h, k) = (3usize, 256usize, 6usize);
        let x: Vec<u16> = (0..rows * h).map(|i| (i * 7919 % 65536) as u16).collect();
        let ids: Vec<i32> = (0..rows * k).map(|i| (i * 61 % 384) as i32).collect();
        let w: Vec<f32> = (0..rows * k).map(|i| 0.01 * i as f32 - 0.03).collect();
        let y: Vec<f32> = (0..rows * h).map(|i| (i as f32).sin()).collect();
        let (tok, pos) = (vec![0, 128803, 101859], vec![0, 1, 2]);
        let local = [5usize, 9, 300];
        let cap = MoeCapture {
            layer: 14,
            rank: 2,
            tp: 4,
            num_tokens: 512,
            hidden: h,
            top_k: k,
            x: &x,
            ids: &ids,
            w: &w,
            y: Some(&y),
            tok: &tok,
            pos: &pos,
            local_experts: Some(&local),
            ksplit: Some(1),
        };
        write_capture(&dir, &cap).unwrap();
        // never overwrites an old capture
        assert!(write_capture(&dir, &cap).is_err());
        let back = read_capture(&dir, 14, 2).unwrap();
        assert_eq!((back.rows, back.hidden, back.top_k), (rows, h, k));
        assert_eq!(back.x, x);
        assert_eq!(back.ids, ids);
        assert_eq!(
            back.w.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            w.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            back.y
                .unwrap()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            y.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!((back.tok, back.pos), (tok, pos));
        assert_eq!(back.meta["num_tokens"], 512);
        assert_eq!(back.meta["pos0"], 0);
        assert_eq!(back.meta["local_experts"], serde_json::json!([5, 9, 300]));
        assert!(read_capture(&dir, 14, 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
