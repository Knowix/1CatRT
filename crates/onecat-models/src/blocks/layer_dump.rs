// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Off-by-default per-op activation dump used to diff two dense runs (TP1 vs TP4).
//
// `ONECAT_DEBUG_LAYER_DUMP=<dir>` writes, for the last token of every sequence in each step,
// `<dir>/rank<r>.jsonl` (checksum, L2, max-abs) and the raw FP16 row in `<dir>/rank<r>.bin`.
// `ONECAT_DEBUG_LAYER_DUMP_OPS=logits,o_partial` limits the ops. To compare TP1 with TP4,
// concatenate `q`, `k`, `v`, `attn_out`, `mlp_mid` and `logits` over ranks and sum `o_partial` and
// `down_partial`; every other op is replicated. Unset: one `Option` check per hook.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream, mem as ops_mem};
use onecat_weights::format::fnv1a_64;

use super::f16_to_f32;
use crate::StepInput;

struct DumpRow {
    token_idx: usize,
    pos: i32,
    token: i32,
}

pub struct LayerDump {
    index: BufWriter<File>,
    raw: BufWriter<File>,
    offset: usize,
    ops: Vec<String>,
    request: u32,
    decode: bool,
    rows: Vec<DumpRow>,
}

impl LayerDump {
    /// Opens the dump when `ONECAT_DEBUG_LAYER_DUMP` is set. Fails under CUDA Graphs, whose
    /// captured steps cannot read activations back.
    pub fn from_env(rank: usize, cudagraph: bool) -> Result<Option<Self>> {
        let Some(dir) = std::env::var_os("ONECAT_DEBUG_LAYER_DUMP").filter(|d| !d.is_empty())
        else {
            return Ok(None);
        };
        if cudagraph {
            bail!("ONECAT_DEBUG_LAYER_DUMP needs --no-cudagraph");
        }
        let ops = std::env::var("ONECAT_DEBUG_LAYER_DUMP_OPS").unwrap_or_default();
        Self::create(PathBuf::from(dir), rank, &ops).map(Some)
    }

    fn create(dir: PathBuf, rank: usize, ops: &str) -> Result<Self> {
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        let open = |ext| File::create(dir.join(format!("rank{rank}.{ext}"))).map(BufWriter::new);
        Ok(Self {
            index: open("jsonl")?,
            raw: open("bin")?,
            offset: 0,
            ops: ops
                .split(',')
                .filter(|s| !s.is_empty())
                .map(String::from)
                .collect(),
            request: 0,
            decode: true,
            rows: Vec::new(),
        })
    }

    /// Selects the rows of this step. A prefill that follows a decode starts a new request, so
    /// request numbers line up between runs that send one request at a time.
    pub fn begin(this: &mut Option<Self>, input: &StepInput) {
        let Some(d) = this else { return };
        d.request += u32::from(d.decode && !input.is_pure_decode);
        d.decode = input.is_pure_decode;
        let ends = input.query_start_loc.iter().skip(1);
        d.rows = ends
            .filter_map(|&end| {
                let token_idx = usize::try_from(end - 1).ok()?;
                Some(DumpRow {
                    token_idx,
                    pos: *input.positions.get(token_idx)?,
                    token: *input.token_ids.get(token_idx)?,
                })
            })
            .collect();
    }

    /// Records each `(op, [tokens, cols] FP16 buffer, cols)` at the selected token rows.
    pub fn tokens(
        this: &mut Option<Self>,
        layer: usize,
        bufs: &[(&str, &DeviceBuffer, i32)],
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(d) = this else { return Ok(()) };
        for &(op, buf, cols) in bufs {
            d.record(layer, op, buf, cols, false, stream)?;
        }
        Ok(())
    }

    /// Records `[num_seqs, cols]` logits (one row per sequence) and ends the step.
    pub fn logits(
        this: &mut Option<Self>,
        layer: usize,
        buf: &DeviceBuffer,
        cols: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(d) = this else { return Ok(()) };
        d.record(layer, "logits", buf, cols, true, stream)?;
        d.rows.clear();
        d.raw.flush()?;
        Ok(d.index.flush()?)
    }

    fn record(
        &mut self,
        layer: usize,
        op: &str,
        buf: &DeviceBuffer,
        cols: i32,
        per_seq: bool,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.ops.is_empty() && !self.ops.iter().any(|o| o == op) {
            return Ok(());
        }
        let cols = usize::try_from(cols)?;
        for (seq, row) in std::mem::take(&mut self.rows).into_iter().enumerate() {
            let idx = if per_seq { seq } else { row.token_idx };
            let src = DevicePtr::from_buf_offset(buf, idx * cols * 2);
            let bits: Vec<u16> = ops_mem::read_device_vec(src, cols, stream)?;
            self.write_row(layer, op, &row, &bits)?;
            self.rows.push(row);
        }
        Ok(())
    }

    fn write_row(&mut self, layer: usize, op: &str, row: &DumpRow, bits: &[u16]) -> Result<()> {
        let bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
        let (sq, max_abs) = bits.iter().fold((0f64, 0f64), |(sq, mx), &b| {
            let v = f64::from(f16_to_f32(b));
            (sq + v * v, mx.max(v.abs()))
        });
        let line = serde_json::json!({
            "request": self.request, "pos": row.pos, "token": row.token, "decode": self.decode,
            "layer": layer, "op": op, "cols": bits.len(), "offset": self.offset,
            "fnv": format!("{:016x}", fnv1a_64(&bytes)), "l2": sq.sqrt(), "max_abs": max_abs,
        });
        writeln!(self.index, "{line}")?;
        self.raw.write_all(&bytes)?;
        self.offset += bytes.len();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dump_rows_follow_last_token_and_requests() {
        let dir = std::env::temp_dir().join(format!("onecat_layer_dump_{}", std::process::id()));
        let mut dump = Some(LayerDump::create(dir.clone(), 3, "o_partial,logits").unwrap());
        let step = |tokens: &[i32], pos0: i32, decode| StepInput {
            positions: (pos0..pos0 + tokens.len() as i32).collect(),
            is_pure_decode: decode,
            ..super::super::build_dummy_embed_step(tokens, 0, 16, 0).unwrap()
        };
        // Two prefill chunks and one decode belong to request 1; the next prefill opens request 2.
        let mut seen = Vec::new();
        for (s, want) in [
            (step(&[5, 6, 7], 0, false), 1),
            (step(&[8], 3, false), 1),
            (step(&[9], 4, true), 1),
            (step(&[5, 6], 0, false), 2),
        ] {
            LayerDump::begin(&mut dump, &s);
            let d = dump.as_ref().unwrap();
            assert_eq!(d.request, want);
            seen.push((d.rows[0].token_idx, d.rows[0].pos, d.rows[0].token));
        }
        assert_eq!(seen, [(2, 2, 7), (0, 3, 8), (0, 4, 9), (1, 1, 6)]);

        let d = dump.as_mut().unwrap();
        let row = DumpRow {
            token_idx: 0,
            pos: 4,
            token: 9,
        };
        d.write_row(1, "o_partial", &row, &[0x3C00, 0xC000])
            .unwrap();
        d.write_row(1, "logits", &row, &[0x3C00]).unwrap();
        drop(dump);
        let text = std::fs::read_to_string(dir.join("rank3.jsonl")).unwrap();
        let recs: Vec<serde_json::Value> = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        assert_eq!(recs[0]["max_abs"], 2.0);
        assert_eq!(recs[0]["l2"].as_f64().unwrap(), 5f64.sqrt());
        assert_eq!(recs[1]["offset"], 4);
        let raw = std::fs::read(dir.join("rank3.bin")).unwrap();
        assert_eq!(raw, [0x00, 0x3C, 0x00, 0xC0, 0x00, 0x3C]);
        std::fs::remove_dir_all(dir).unwrap();
    }
}
