// SPDX-License-Identifier: Apache-2.0
// 1CatRT — Engram rows read in place from a GGUF (the lab holds the DeepSeek-V4.1-Flash-1214
// Engram tables as Q5_K, 176 B per 256-wide row, 135.2 GB, instead of the 188.8 GiB FP8 originals
// Mia's README points to). Minimal GGUF v3 header parser, a `pread` row reader with a bounded RAM
// cache, and a CPU reference Q5_K row dequantiser (ggml `dequantize_row_q5_K`).

use std::collections::BTreeMap;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};

pub const GGML_TYPE_Q5_K: u32 = 13;
pub const QK_K: usize = 256;
/// Q5_K super-block: d (f16) + dmin (f16) + scales[12] + qh[32] + qs[128].
pub const Q5K_BLOCK_BYTES: usize = 176;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensor {
    pub name: String,
    /// ggml dims (ne0 fastest): an Engram table is [256, rows].
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Absolute file offset of the tensor data.
    pub offset: u64,
}

#[derive(Debug)]
pub struct GgufHeader {
    pub version: u32,
    pub alignment: u64,
    pub data_start: u64,
    pub tensors: BTreeMap<String, GgufTensor>,
    pub kv_u64: BTreeMap<String, u64>,
}

struct Rd<'a> {
    f: &'a File,
    pos: u64,
    buf: Vec<u8>,
    buf_pos: u64,
}

impl<'a> Rd<'a> {
    fn new(f: &'a File) -> Self {
        Self {
            f,
            pos: 0,
            buf: Vec::new(),
            buf_pos: 0,
        }
    }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>> {
        ensure!(n <= 1 << 30, "implausible GGUF field length {n}");
        let end = self.pos + n as u64;
        if self.pos < self.buf_pos || end > self.buf_pos + self.buf.len() as u64 {
            let want = n.max(1 << 20);
            self.buf.resize(want, 0);
            let got = read_some_at(self.f, &mut self.buf, self.pos)?;
            self.buf.truncate(got);
            self.buf_pos = self.pos;
            ensure!(got >= n, "GGUF header truncated at byte {}", self.pos);
        }
        let s = (self.pos - self.buf_pos) as usize;
        self.pos = end;
        Ok(self.buf[s..s + n].to_vec())
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8_lossy(&self.bytes(n)?).into_owned())
    }
    /// Skips (or returns, for integer scalars) one value of GGUF type `t`.
    fn value(&mut self, t: u32) -> Result<Option<u64>> {
        Ok(match t {
            0 | 1 | 7 => Some(u64::from(self.bytes(1)?[0])),
            2 | 3 => Some(u64::from(u16::from_le_bytes(
                self.bytes(2)?.try_into().unwrap(),
            ))),
            4 | 5 => Some(u64::from(self.u32()?)),
            6 => {
                self.bytes(4)?;
                None
            }
            8 => {
                self.string()?;
                None
            }
            9 => {
                let it = self.u32()?;
                let n = self.u64()?;
                for _ in 0..n {
                    self.value(it)?;
                }
                None
            }
            10 | 11 => Some(self.u64()?),
            12 => {
                self.bytes(8)?;
                None
            }
            other => bail!("unknown GGUF value type {other}"),
        })
    }
}

fn read_some_at(f: &File, buf: &mut [u8], off: u64) -> Result<usize> {
    let mut got = 0;
    while got < buf.len() {
        let n = f.read_at(&mut buf[got..], off + got as u64)?;
        if n == 0 {
            break;
        }
        got += n;
    }
    Ok(got)
}

/// Parses a GGUF v2/v3 header (metadata skipped except integer scalars) and tensor table.
pub fn read_gguf_header(path: &Path) -> Result<GgufHeader> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let flen = f.metadata()?.len();
    let mut r = Rd::new(&f);
    ensure!(
        &r.bytes(4)? == b"GGUF",
        "{}: not a GGUF file",
        path.display()
    );
    let version = r.u32()?;
    ensure!(
        version == 2 || version == 3,
        "unsupported GGUF version {version}"
    );
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    let mut kv_u64 = BTreeMap::new();
    for _ in 0..n_kv {
        let k = r.string()?;
        let t = r.u32()?;
        if let Some(v) = r.value(t)? {
            kv_u64.insert(k, v);
        }
    }
    let alignment = kv_u64.get("general.alignment").copied().unwrap_or(32);
    let mut raw = Vec::with_capacity(n_tensors as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        ensure!(nd <= 8, "tensor {name}: {nd} dims");
        let dims = (0..nd).map(|_| r.u64()).collect::<Result<Vec<_>>>()?;
        let ty = r.u32()?;
        let off = r.u64()?;
        raw.push((name, dims, ty, off));
    }
    let data_start = r.pos.div_ceil(alignment) * alignment;
    let mut tensors = BTreeMap::new();
    for (name, dims, ty, off) in raw {
        ensure!(
            data_start + off <= flen,
            "tensor {name} starts past the end of the file"
        );
        tensors.insert(
            name.clone(),
            GgufTensor {
                name,
                dims,
                ggml_type: ty,
                offset: data_start + off,
            },
        );
    }
    Ok(GgufHeader {
        version,
        alignment,
        data_start,
        tensors,
        kv_u64,
    })
}

/// Fixed-size rows of one Engram table inside a GGUF file.
pub struct EngramRowFile {
    file: File,
    pub offset: u64,
    pub rows: u64,
    pub row_bytes: usize,
}

/// DeepSeek-V4.1-Flash-1214 Engram rows per layer (`engram_num_embeddings` in config.json).
pub const DSV41_ENGRAM_LAYER_ROWS: [(usize, u64); 2] = [(1, 384_006_168), (14, 384_016_682)];
/// unsloth's GGUF stores both layers back to back in one Q5_K tensor [256, 768,022,850].
pub const GGUF_STACKED_ENGRAM_TENSOR: &str = "per_layer_token_embd.weight";

impl EngramRowFile {
    /// Opens `rows` Q5_K rows of tensor `name` starting at row `row0`.
    pub fn open_q5k_rows(path: &Path, name: &str, row0: u64, rows: u64) -> Result<Self> {
        let h = read_gguf_header(path)?;
        let t = h
            .tensors
            .get(name)
            .with_context(|| format!("{name} not in {}", path.display()))?;
        ensure!(
            t.ggml_type == GGML_TYPE_Q5_K && t.dims.len() == 2 && t.dims[0] == QK_K as u64,
            "{name}: expected Q5_K [256, rows], got type {} dims {:?}",
            t.ggml_type,
            t.dims
        );
        ensure!(
            row0 + rows <= t.dims[1],
            "{name}: rows {row0}..{} exceed {}",
            row0 + rows,
            t.dims[1]
        );
        let file = File::open(path)?;
        let offset = t.offset + row0 * Q5K_BLOCK_BYTES as u64;
        let need = offset + rows * Q5K_BLOCK_BYTES as u64;
        ensure!(
            file.metadata()?.len() >= need,
            "{}: file shorter than {name} (incomplete download?)",
            path.display()
        );
        Ok(Self {
            file,
            offset,
            rows,
            row_bytes: Q5K_BLOCK_BYTES,
        })
    }

    /// Opens DeepSeek-V4.1 Engram layer `layer` (1 or 14): a per-layer tensor
    /// `layers.{layer}.engram.embed.weight` if present, else the slice of the stacked
    /// `per_layer_token_embd.weight` (layer 1 rows first, then layer 14).
    pub fn open_q5k(path: &Path, layer: usize) -> Result<Self> {
        let h = read_gguf_header(path)?;
        let per_layer = format!("layers.{layer}.engram.embed.weight");
        if let Some(t) = h.tensors.get(&per_layer) {
            let rows = t.dims.get(1).copied().unwrap_or(0);
            return Self::open_q5k_rows(path, &per_layer, 0, rows);
        }
        let mut row0 = 0u64;
        for (l, rows) in DSV41_ENGRAM_LAYER_ROWS {
            if l == layer {
                return Self::open_q5k_rows(path, GGUF_STACKED_ENGRAM_TENSOR, row0, rows);
            }
            row0 += rows;
        }
        bail!("layer {layer} is not a DeepSeek-V4.1 Engram layer")
    }

    pub fn read_row(&self, row: u64, out: &mut [u8]) -> Result<()> {
        ensure!(row < self.rows, "engram row {row} >= {}", self.rows);
        ensure!(out.len() == self.row_bytes, "row buffer size");
        self.file
            .read_exact_at(out, self.offset + row * self.row_bytes as u64)
            .context("engram row pread")
    }
}

/// Direct-mapped row cache with a hard byte budget (same policy as engram_io.rs's
/// `EngramRowRamCache`, sized for 176 B rows: 2^20 rows = 176 MiB per Engram layer).
pub struct RowCache {
    bits: u32,
    row_bytes: usize,
    keys: Vec<u64>,
    data: Vec<u8>,
    pub hits: u64,
    pub misses: u64,
}

impl RowCache {
    pub fn new(bits: u32, row_bytes: usize) -> Self {
        let n = 1usize << bits;
        Self {
            bits,
            row_bytes,
            keys: vec![u64::MAX; n],
            data: vec![0u8; n * row_bytes],
            hits: 0,
            misses: 0,
        }
    }
    pub fn bytes(&self) -> usize {
        self.data.len() + self.keys.len() * 8
    }
    #[inline]
    fn slot(&self, row: u64) -> usize {
        (row.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> (64 - self.bits)) as usize
    }
    pub fn fetch(&mut self, f: &EngramRowFile, row: u64, out: &mut [u8]) -> Result<()> {
        let s = self.slot(row);
        let o = s * self.row_bytes;
        if self.keys[s] == row {
            self.hits += 1;
            out.copy_from_slice(&self.data[o..o + self.row_bytes]);
            return Ok(());
        }
        self.misses += 1;
        f.read_row(row, out)?;
        self.data[o..o + self.row_bytes].copy_from_slice(out);
        self.keys[s] = row;
        Ok(())
    }
}

fn f16_to_f32(h: u16) -> f32 {
    let s = u32::from(h >> 15) << 31;
    let e = u32::from((h >> 10) & 0x1f);
    let m = u32::from(h & 0x3ff);
    let bits = if e == 0 {
        if m == 0 {
            s
        } else {
            // subnormal
            let mut e2 = 127 - 15 + 1;
            let mut m2 = m;
            while m2 & 0x400 == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            s | ((e2 as u32) << 23) | ((m2 & 0x3ff) << 13)
        }
    } else if e == 31 {
        s | 0x7f80_0000 | (m << 13)
    } else {
        s | ((e + 127 - 15) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// ggml `dequantize_row_q5_K` for one 256-value super-block.
pub fn dequant_q5k_block(b: &[u8], out: &mut [f32]) {
    assert!(b.len() == Q5K_BLOCK_BYTES && out.len() == QK_K);
    let d = f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
    let scales = &b[4..16];
    let qh = &b[16..48];
    let mut ql = &b[48..176];
    let (mut is, mut u1, mut u2) = (0usize, 1u8, 2u8);
    let mut y = 0;
    for _ in (0..QK_K).step_by(64) {
        let (sc, m) = scale_min_k4(is, scales);
        let (d1, m1) = (d * f32::from(sc), dmin * f32::from(m));
        let (sc, m) = scale_min_k4(is + 1, scales);
        let (d2, m2) = (d * f32::from(sc), dmin * f32::from(m));
        for l in 0..32 {
            let hi = if qh[l] & u1 != 0 { 16.0 } else { 0.0 };
            out[y] = d1 * (f32::from(ql[l] & 0xF) + hi) - m1;
            y += 1;
        }
        for l in 0..32 {
            let hi = if qh[l] & u2 != 0 { 16.0 } else { 0.0 };
            out[y] = d2 * (f32::from(ql[l] >> 4) + hi) - m2;
            y += 1;
        }
        ql = &ql[32..];
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q5k_known_block() {
        // d = 1.0, dmin = 0.5, all sub-block scales 1 / mins 2, qh all set for sub-block 0 only.
        let mut b = vec![0u8; Q5K_BLOCK_BYTES];
        b[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // 1.0
        b[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // 0.5
        for j in 0..4 {
            b[4 + j] = 1; // scale j
            b[8 + j] = 2; // min j
        }
        for j in 0..4 {
            b[12 + j] = 0x21; // scales 4..7 low nibble 1, mins high nibble 2
        }
        for l in 0..32 {
            b[16 + l] = 0x01; // qh bit 0 -> +16 on the first 32 values
        }
        for l in 0..128 {
            b[48 + l] = 0x53; // low nibble 3, high nibble 5
        }
        let mut out = vec![0f32; QK_K];
        dequant_q5k_block(&b, &mut out);
        assert_eq!(out[0], 1.0 * (3.0 + 16.0) - 1.0);
        assert_eq!(out[32], 5.0 - 1.0);
        assert_eq!(out[255], 5.0 - 1.0);
        assert_eq!(out[64], 3.0 - 1.0);
    }

    #[test]
    fn f16_conv() {
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    }
}
