// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb V9c-s: in-situ Engram dump inside a real engine run (auditor CHECKPOINT-6, section 2).
//
// V9c parts 1-2 run the Engram path on one GPU with a synthetic hidden state and an emulated TP4.
// This hook (off unless `ONECAT_DSV41_ENGRAM_DUMP_DIR` is set) writes what `run_engram` really sees
// in a full TP run, for rows 0..ROWS of the first prefill chunk, at every Engram layer (1 and 14),
// on every rank, in the file format of `engram_v9c_check.rs`:
//   raw.u8     the uploaded table rows             `[rows*24, row_bytes]`
//   emb.f16    the decoded FP16 rows               `[rows, 6144]`
//   kv.f16     the all-gathered key/value exactly as the gate reads it (first gate span), re-laid
//              from `[rank][span_rows][local_cols]` to token-major `[rows, 5H]`
//   h_in.f32   the FP32 hidden state before the gate `[rows, hc, H]`
//   h_out.f32  the same rows after the gate
//   meta.json  token ids and positions of those rows, shapes, gather layout
// `tools/optb/v9c/engram_v9c_compare.py insitu` checks that the ranks agree bit for bit and runs
// the V9c verdict on them (DeepSeek reference with the real hidden state and the real all-gather).
//
// Environment (read once):
//   ONECAT_DSV41_ENGRAM_DUMP_DIR         output dir: rank<R>/layer<LL>/... (never overwritten)
//   ONECAT_DSV41_ENGRAM_DUMP_ROWS        rows from row 0 (default 64)
//   ONECAT_DSV41_ENGRAM_DUMP_MIN_TOKENS  only forwards with at least this many tokens (default 2,
//                                        so a decode step never dumps)
// One dump per (rank, layer) per process: the first forward with >= MIN_TOKENS tokens, no image
// tokens, and positions 0..rows at rows 0..rows (the first prefill chunk of a sequence).
//
// Eager only: it syncs the stream. Once any CUDA-graph capture was prepared in this process
// (`note_graph_capture`, called from `prepare_graph_capture` / `prepare_verify_capture`) it refuses
// to arm. When the variable is unset every entry point returns after one OnceLock read, before any
// CUDA call.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream};

use super::engram::DSV41_ENGRAM_WKV_IN;
use super::types::DSV41_ENGRAM_HEADS;
use crate::StepInput;

struct EngramDumpCfg {
    dir: PathBuf,
    rows: usize,
    min_tokens: i32,
}

fn env_or(name: &str, default: &str) -> String {
    std::env::var(name)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| default.to_string())
}

fn cfg() -> Option<&'static EngramDumpCfg> {
    static CFG: OnceLock<Option<EngramDumpCfg>> = OnceLock::new();
    CFG.get_or_init(|| {
        let dir = std::env::var_os("ONECAT_DSV41_ENGRAM_DUMP_DIR").filter(|v| !v.is_empty())?;
        let parsed = (|| -> Result<EngramDumpCfg> {
            let rows: usize = env_or("ONECAT_DSV41_ENGRAM_DUMP_ROWS", "64").parse()?;
            let min_tokens: i32 = env_or("ONECAT_DSV41_ENGRAM_DUMP_MIN_TOKENS", "2").parse()?;
            ensure!(rows >= 1 && min_tokens >= 1, "rows and min tokens must be >= 1");
            Ok(EngramDumpCfg {
                dir: PathBuf::from(dir),
                rows,
                min_tokens,
            })
        })();
        match parsed {
            Ok(c) => {
                tracing::warn!(
                    dir = %c.dir.display(),
                    rows = c.rows,
                    min_tokens = c.min_tokens,
                    "ONECAT_DSV41_ENGRAM_DUMP_DIR set: in-situ Engram dump on (diagnostic, eager only)"
                );
                Some(c)
            }
            Err(e) => {
                tracing::error!("ONECAT_DSV41_ENGRAM_DUMP_*: {e:#}; dump OFF");
                None
            }
        }
    })
    .as_ref()
}

static GRAPHS_SEEN: AtomicBool = AtomicBool::new(false);
static REFUSAL_LOGGED: AtomicBool = AtomicBool::new(false);

/// Called where a CUDA-graph capture is prepared: from then on no diagnostic dump arms.
pub(super) fn note_graph_capture() {
    GRAPHS_SEEN.store(true, Ordering::SeqCst);
}

/// True once a CUDA-graph capture was prepared in this process (dump hooks must not arm).
pub(super) fn graphs_seen() -> bool {
    GRAPHS_SEEN.load(Ordering::SeqCst)
}

#[derive(Clone)]
struct StepHead {
    num_tokens: i32,
    tokens: Vec<i32>,
    positions: Vec<i32>,
}

static STEPS: Mutex<Option<HashMap<usize, StepHead>>> = Mutex::new(None);
static DONE: Mutex<Option<HashSet<(usize, usize)>>> = Mutex::new(None);

/// Host-side head of the step about to run on `rank` (token ids and positions of the dump rows).
pub(super) fn note_step(rank: usize, input: &StepInput) {
    let Some(c) = cfg() else {
        return;
    };
    if graphs_seen() || input.num_tokens < c.min_tokens {
        return;
    }
    let n = c.rows.min(input.token_ids.len()).min(input.positions.len());
    if let Ok(mut g) = STEPS.lock() {
        g.get_or_insert_with(HashMap::new).insert(
            rank,
            StepHead {
                num_tokens: input.num_tokens,
                tokens: input.token_ids[..n].to_vec(),
                positions: input.positions[..n].to_vec(),
            },
        );
    }
}

/// Rows 0..rows hold positions 0..rows (one sequence from its start).
fn positions_from_zero(positions: &[i32], rows: usize) -> bool {
    positions.len() >= rows
        && positions[..rows]
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i32)
}

/// `[rank][span_rows][local_cols]` (the all-gather output) -> token-major `[rows][tp*local_cols]`.
fn relayout_gathered(
    gathered: &[u16],
    tp: usize,
    span_rows: usize,
    lc: usize,
    rows: usize,
) -> Vec<u16> {
    let mut kv = vec![0u16; rows * tp * lc];
    for r in 0..tp {
        for t in 0..rows {
            let src = (r * span_rows + t) * lc;
            let dst = (t * tp + r) * lc;
            kv[dst..dst + lc].copy_from_slice(&gathered[src..src + lc]);
        }
    }
    kv
}

/// One armed dump of one (rank, layer); filled by `run_engram` while it runs.
pub(super) struct EngramDump {
    dir: PathBuf,
    rank: usize,
    tp: usize,
    layer: usize,
    num_tokens: usize,
    rows: usize,
    tokens: Vec<i32>,
    positions: Vec<i32>,
    raw: Vec<u8>,
    row_bytes: usize,
    emb: Vec<u16>,
    h_in: Vec<f32>,
    kv: Option<Vec<u16>>,
    span_rows: usize,
    gather: &'static str,
}

/// Arms the dump for this forward, or returns None (always None when the variable is unset).
pub(super) fn try_arm(
    rank: usize,
    tp: usize,
    layer: usize,
    num_tokens: i32,
    text_only: bool,
) -> Option<EngramDump> {
    let c = cfg()?;
    if graphs_seen() {
        if !REFUSAL_LOGGED.swap(true, Ordering::SeqCst) {
            tracing::error!(
                "ONECAT_DSV41_ENGRAM_DUMP_DIR set but CUDA graphs are on: in-situ Engram dump refuses to arm"
            );
        }
        return None;
    }
    if num_tokens < c.min_tokens || !text_only {
        return None;
    }
    let head = STEPS.lock().ok()?.as_ref()?.get(&rank).cloned()?;
    let rows = c.rows.min(num_tokens as usize);
    if head.num_tokens != num_tokens
        || head.tokens.len() < rows
        || !positions_from_zero(&head.positions, rows)
    {
        return None;
    }
    if !DONE
        .lock()
        .ok()?
        .get_or_insert_with(HashSet::new)
        .insert((rank, layer))
    {
        return None;
    }
    Some(EngramDump {
        dir: c.dir.clone(),
        rank,
        tp,
        layer,
        num_tokens: num_tokens as usize,
        rows,
        tokens: head.tokens[..rows].to_vec(),
        positions: head.positions[..rows].to_vec(),
        raw: Vec::new(),
        row_bytes: 0,
        emb: Vec::new(),
        h_in: Vec::new(),
        kv: None,
        span_rows: 0,
        gather: "",
    })
}

impl EngramDump {
    /// After the wkv GEMM, before the first gate: rows, embeddings and the hidden state.
    pub(super) fn capture_pre(
        &mut self,
        raw: &DeviceBuffer,
        row_bytes: usize,
        emb: &DeviceBuffer,
        hidden: &DeviceBuffer,
        hc_hidden: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.row_bytes = row_bytes;
        self.raw = vec![0u8; self.rows * DSV41_ENGRAM_HEADS * row_bytes];
        self.emb = vec![0u16; self.rows * DSV41_ENGRAM_WKV_IN];
        self.h_in = vec![0f32; self.rows * hc_hidden];
        ops_mem::memcpy_d2h_slice_async(&mut self.raw, DevicePtr::from_buf(raw), stream)?;
        ops_mem::memcpy_d2h_slice_async(&mut self.emb, DevicePtr::from_buf(emb), stream)?;
        ops_mem::memcpy_d2h_slice_async(&mut self.h_in, DevicePtr::from_buf(hidden), stream)?;
        ops_mem::stream_sync(stream)
    }

    /// Inside the first gate span, right after its all-gather: the key/value the gate will read.
    pub(super) fn capture_kv(
        &mut self,
        gathered: DevicePtr,
        span_rows: usize,
        local_cols: usize,
        gather: &'static str,
        stream: OnecatStream,
    ) -> Result<()> {
        if self.kv.is_some() {
            return Ok(());
        }
        self.rows = self.rows.min(span_rows);
        let mut g = vec![0u16; self.tp * span_rows * local_cols];
        ops_mem::memcpy_d2h_slice_async(&mut g, gathered, stream)?;
        ops_mem::stream_sync(stream)?;
        self.kv = Some(relayout_gathered(
            &g, self.tp, span_rows, local_cols, self.rows,
        ));
        self.span_rows = span_rows;
        self.gather = gather;
        Ok(())
    }

    /// After all gate spans: the updated hidden state, then the files.
    pub(super) fn finish(
        mut self,
        hidden: &DeviceBuffer,
        hc: usize,
        hidden_size: usize,
        local_cols: usize,
        codec: &str,
        stream: OnecatStream,
    ) -> Result<()> {
        let kv = self.kv.take().context("Engram dump: no gate span ran")?;
        let rows = self.rows;
        let mut h_out = vec![0f32; rows * hc * hidden_size];
        ops_mem::memcpy_d2h_slice_async(&mut h_out, DevicePtr::from_buf(hidden), stream)?;
        ops_mem::stream_sync(stream)?;
        let rb = self.row_bytes;
        self.raw.truncate(rows * DSV41_ENGRAM_HEADS * rb);
        self.emb.truncate(rows * DSV41_ENGRAM_WKV_IN);
        self.h_in.truncate(rows * hc * hidden_size);
        let ld = write_dump(
            &self.dir,
            &DumpFiles {
                rank: self.rank,
                tp: self.tp,
                layer: self.layer,
                num_tokens: self.num_tokens,
                rows,
                tokens: &self.tokens[..rows],
                positions: &self.positions[..rows],
                raw: &self.raw,
                emb: &self.emb,
                kv: &kv,
                h_in: &self.h_in,
                h_out: &h_out,
                hc,
                hidden: hidden_size,
                local_cols,
                span_rows: self.span_rows,
                gather: self.gather,
                codec,
                row_bytes: rb,
            },
        )?;
        tracing::warn!(
            layer = self.layer,
            rank = self.rank,
            rows,
            num_tokens = self.num_tokens,
            dir = %ld.display(),
            "in-situ Engram dump written"
        );
        Ok(())
    }
}

struct DumpFiles<'a> {
    rank: usize,
    tp: usize,
    layer: usize,
    num_tokens: usize,
    rows: usize,
    tokens: &'a [i32],
    positions: &'a [i32],
    raw: &'a [u8],
    emb: &'a [u16],
    kv: &'a [u16],
    h_in: &'a [f32],
    h_out: &'a [f32],
    hc: usize,
    hidden: usize,
    local_cols: usize,
    span_rows: usize,
    gather: &'a str,
    codec: &'a str,
    row_bytes: usize,
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {} (old dump? use a new dir)", path.display()))?;
    f.write_all(bytes)
        .with_context(|| format!("write {}", path.display()))
}

fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

fn write_dump(dir: &Path, d: &DumpFiles) -> Result<PathBuf> {
    ensure!(
        d.raw.len() == d.rows * DSV41_ENGRAM_HEADS * d.row_bytes
            && d.emb.len() == d.rows * DSV41_ENGRAM_WKV_IN
            && d.kv.len() == d.rows * d.tp * d.local_cols
            && d.h_in.len() == d.rows * d.hc * d.hidden
            && d.h_out.len() == d.h_in.len()
            && d.tokens.len() == d.rows
            && d.positions.len() == d.rows,
        "Engram dump shapes disagree (rows {})",
        d.rows
    );
    let ld = dir
        .join(format!("rank{}", d.rank))
        .join(format!("layer{:02}", d.layer));
    std::fs::create_dir_all(&ld).with_context(|| format!("mkdir {}", ld.display()))?;
    write_new(&ld.join("raw.u8"), d.raw)?;
    write_new(&ld.join("emb.f16"), &le(d.emb, u16::to_le_bytes))?;
    write_new(&ld.join("kv.f16"), &le(d.kv, u16::to_le_bytes))?;
    write_new(&ld.join("h_in.f32"), &le(d.h_in, f32::to_le_bytes))?;
    write_new(&ld.join("h_out.f32"), &le(d.h_out, f32::to_le_bytes))?;
    let meta = serde_json::json!({
        "test": "engram_dump (in situ, V9c-s)", "layer": d.layer, "rank": d.rank, "tp": d.tp,
        "num_tokens": d.num_tokens, "rows": d.rows, "tokens": d.tokens, "positions": d.positions,
        "hc": d.hc, "hidden": d.hidden, "local_cols": d.local_cols, "codec": d.codec,
        "row_bytes": d.row_bytes, "first_gate_span_rows": d.span_rows, "gather": d.gather,
        "kv": "f16 [rows, tp*local_cols]: the first gate span's gathered key/value, re-laid from [rank][span_rows][local_cols]",
        "h_in": "f32 [rows, hc, hidden] before the gate", "h_out": "f32 [rows, hc, hidden] after the gate",
    });
    write_new(&ld.join("meta.json"), &serde_json::to_vec_pretty(&meta)?)?;
    Ok(ld)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engram_dump_positions_and_relayout() {
        assert!(positions_from_zero(&[0, 1, 2, 3], 3));
        assert!(!positions_from_zero(&[0, 1, 0, 1], 3));
        assert!(!positions_from_zero(&[5, 6, 7], 2));
        assert!(!positions_from_zero(&[0], 2));
        // tp 2, span 3 rows, lc 2: rank-major in, token-major out, rows cut to 2.
        let g: Vec<u16> = (0..12).collect(); // r0: t0 [0,1] t1 [2,3] t2 [4,5]; r1: t0 [6,7] ...
        assert_eq!(
            relayout_gathered(&g, 2, 3, 2, 2),
            vec![0, 1, 6, 7, 2, 3, 8, 9]
        );
    }

    /// CPU only: the files and their shapes, and that an old dump is never overwritten.
    #[test]
    fn engram_dump_write_files() {
        let dir = std::env::temp_dir().join(format!("v9cs_dump_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (rows, tp, lc, hc, h, rb) = (2usize, 2usize, 4usize, 4usize, 8usize, 176usize);
        let raw = vec![7u8; rows * DSV41_ENGRAM_HEADS * rb];
        let emb = vec![1u16; rows * DSV41_ENGRAM_WKV_IN];
        let kv = vec![2u16; rows * tp * lc];
        let hin: Vec<f32> = (0..rows * hc * h).map(|i| i as f32).collect();
        let d = DumpFiles {
            rank: 1,
            tp,
            layer: 14,
            num_tokens: 512,
            rows,
            tokens: &[0, 9],
            positions: &[0, 1],
            raw: &raw,
            emb: &emb,
            kv: &kv,
            h_in: &hin,
            h_out: &hin,
            hc,
            hidden: h,
            local_cols: lc,
            span_rows: 320,
            gather: "workspace",
            codec: "Q5K176",
            row_bytes: rb,
        };
        let ld = write_dump(&dir, &d).unwrap();
        assert!(ld.ends_with("rank1/layer14"));
        assert_eq!(std::fs::read(ld.join("raw.u8")).unwrap(), raw);
        assert_eq!(
            std::fs::read(ld.join("h_in.f32")).unwrap().len(),
            rows * hc * h * 4
        );
        let meta: serde_json::Value =
            serde_json::from_slice(&std::fs::read(ld.join("meta.json")).unwrap()).unwrap();
        assert_eq!(meta["tokens"], serde_json::json!([0, 9]));
        assert!(write_dump(&dir, &d).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
