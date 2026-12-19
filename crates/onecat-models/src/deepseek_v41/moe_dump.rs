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
// Environment:
//   ONECAT_DSV41_MOE_DUMP_DIR         output dir (files under L<layer>/, one set per rank)
//   ONECAT_DSV41_MOE_DUMP_LAYERS      global layer ids, comma separated (default 1,14,20,39)
//   ONECAT_DSV41_MOE_DUMP_ROWS        rows (tokens) written, from row 0 (default 64)
//   ONECAT_DSV41_MOE_DUMP_MIN_TOKENS  only forwards with at least this many tokens (default 2, so a
//                                     decode step never dumps)
//
// One dump per (rank, layer) per process: the first qualifying forward, i.e. the first prefill chunk
// of the first request. Existing files are never overwritten.
//
// Eager mode only, because it syncs the stream. The M3 configuration runs GRAPHS=0. When the
// variable is unset the hook costs one OnceLock read per layer.
//
// Files per rank R:
//   x_rR.f16 [rows, H]
//   ids_rR.i32 [rows, top_k]
//   w_rR.f32 [rows, top_k]
//   y_rR.f32 [rows, H]   EXL3 only
//   meta_rR.json         includes the rank's local experts and ksplit

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, ensure};
use onecat_ops::OnecatStream;
use onecat_ops::mem as ops_mem;

use super::DeepseekV41Rank;
use super::types::DeepseekV41Layer;

const DEFAULT_LAYERS: &str = "1,14,20,39";

struct MoeDumpCfg {
    dir: PathBuf,
    layers: Vec<usize>,
    rows: usize,
    min_tokens: i32,
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

/// Comma-separated layer ids ("1,14,20,39"); empty items are ignored.
pub(super) fn parse_layers(s: &str) -> Result<Vec<usize>> {
    let v = s
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<usize>()
                .map_err(|e| anyhow!("layer list {s:?}: {x:?}: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(!v.is_empty(), "layer list {s:?} is empty");
    Ok(v)
}

fn cfg() -> Option<&'static MoeDumpCfg> {
    static CFG: OnceLock<Option<MoeDumpCfg>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var_os("ONECAT_DSV41_MOE_DUMP_DIR").filter(|v| !v.is_empty())?;
        let parsed = (|| -> Result<MoeDumpCfg> {
            let layers = parse_layers(&env_or("ONECAT_DSV41_MOE_DUMP_LAYERS", DEFAULT_LAYERS))?;
            let rows: usize = env_or("ONECAT_DSV41_MOE_DUMP_ROWS", "64").parse()?;
            let min_tokens: i32 = env_or("ONECAT_DSV41_MOE_DUMP_MIN_TOKENS", "2").parse()?;
            ensure!(
                rows >= 1 && min_tokens >= 1,
                "rows and min tokens must be >= 1"
            );
            Ok(MoeDumpCfg {
                dir: PathBuf::from(dir),
                layers,
                rows,
                min_tokens,
            })
        })();
        match parsed {
            Ok(c) => {
                tracing::warn!(
                    dir = %c.dir.display(),
                    layers = ?c.layers,
                    rows = c.rows,
                    min_tokens = c.min_tokens,
                    "ONECAT_DSV41_MOE_DUMP_DIR set: routed-MoE capture on (diagnostic, eager only)"
                );
                Some(c)
            }
            Err(e) => {
                tracing::error!("ONECAT_DSV41_MOE_DUMP_*: {e:#}; capture OFF");
                None
            }
        }
    })
    .as_ref()
}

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
    pub local_experts: Option<&'a [usize]>,
    pub ksplit: Option<i32>,
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {} (old capture? use a new dir)", path.display()))?;
    f.write_all(bytes)
        .with_context(|| format!("write {}", path.display()))
}

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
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
            && rows <= c.num_tokens,
        "capture shapes disagree (rows {rows})"
    );
    let ld = dir.join(format!("L{:02}", c.layer));
    std::fs::create_dir_all(&ld).with_context(|| format!("mkdir {}", ld.display()))?;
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
    let meta = serde_json::json!({
        "layer": c.layer, "rank": r, "tp": c.tp, "num_tokens": c.num_tokens, "rows": rows,
        "hidden": c.hidden, "top_k": c.top_k, "has_y": c.y.is_some(),
        "local_experts": c.local_experts, "ksplit": c.ksplit,
        "x": "f16 [rows, hidden] = d_block_in (routed-MoE input)",
        "ids": "i32 [rows, top_k] router global expert ids",
        "w": "f32 [rows, top_k] router weights (scaled, normalised)",
        "y": "f32 [rows, hidden] = d_moe_out_fp32, this rank's routed partial (before shared add / all-reduce)",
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
    pub meta: serde_json::Value,
}

#[cfg(test)]
pub(super) fn read_capture(dir: &Path, layer: usize, rank: usize) -> Result<CaptureIn> {
    let ld = dir.join(format!("L{layer:02}"));
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(ld.join(format!("meta_r{rank}.json")))
            .with_context(|| format!("capture of layer {layer} rank {rank} in {}", ld.display()))?,
    )?;
    let get = |k: &str| -> Result<usize> {
        meta[k]
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| anyhow!("meta_r{rank}.json: no {k}"))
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
        meta,
    })
}

static DONE: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);

impl DeepseekV41Rank {
    /// V9b capture after `run_moe_block` of `layer` (no-op unless `ONECAT_DSV41_MOE_DUMP_DIR`).
    pub(super) fn maybe_dump_moe(
        &self,
        layer: &DeepseekV41Layer,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(c) = cfg() else {
            return Ok(());
        };
        if num_tokens < c.min_tokens || !c.layers.contains(&layer.global_id) {
            return Ok(());
        }
        {
            let mut g = DONE
                .lock()
                .map_err(|_| anyhow!("moe dump: lock poisoned"))?;
            if !g
                .get_or_insert_with(HashSet::new)
                .insert((self.rank, layer.global_id))
            {
                return Ok(());
            }
        }
        let (h, k) = (self.hidden_size as usize, self.top_k as usize);
        let rows = (num_tokens as usize).min(c.rows);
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
                local_experts: ex.map(|e| e.tables.local_experts.as_slice()),
                ksplit: ex.map(|e| e.ksplit),
            },
        )?;
        tracing::warn!(
            layer = layer.global_id,
            rank = self.rank,
            rows,
            num_tokens,
            dir = %ld.display(),
            "routed-MoE capture written"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_dump_layer_list() {
        assert_eq!(parse_layers(DEFAULT_LAYERS).unwrap(), vec![1, 14, 20, 39]);
        assert_eq!(parse_layers(" 0 ,39,").unwrap(), vec![0, 39]);
        assert!(parse_layers("1,x").is_err());
        assert!(parse_layers(" , ").is_err());
    }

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
        assert_eq!(back.meta["num_tokens"], 512);
        assert_eq!(back.meta["local_experts"], serde_json::json!([5, 9, 300]));
        assert!(read_capture(&dir, 14, 1).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
