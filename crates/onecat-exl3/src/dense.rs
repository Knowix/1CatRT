// SPDX-License-Identifier: Apache-2.0
// 1CatRT — dense EXL3 linears -> per-rank FP16 tensors, host side.
//
// A `DenseJob` (plan.rs) says which `[k_range, n_range]` slice of one EXL3 linear a rank keeps and
// where it lands in the canonical 1CatRT tensor (FP16 `[dst_rows, cols]`, row-major, rows = output
// features, cols = the job's k slice). Here the slice is cut into dequant chunks of whole had128
// blocks along n, each spanning the job's full k range: every chunk is an independent
// `W = diag(suh) H T H diag(svh)` sub-block, and its transposed `[n_c, k]` output is a contiguous
// run of destination rows. Each chunk's trellis window is read with one pread per k-tile row, so
// host RAM stays bounded by `max_elems` whatever the tensor size (the head is 496 MB at K6).

use anyhow::{Context, Result, ensure};

use crate::exl3::{Exl3Linear, HAD_BLOCK, TileWindow, had_aligned};
use crate::plan::DenseJob;
use crate::st::{ShardedSafetensors, StTensor};

/// Default bound on the elements of one dense chunk (`k * n_c`): 8 Mi elements = 16 MiB FP16
/// output + 32 MiB FP32 dequant scratch on the device, at most ~10 MiB of K6 trellis.
pub const DENSE_CHUNK_ELEMS: usize = 8 << 20;

/// One dequant call: a window of whole had128 blocks and where its FP16 output goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseChunk {
    /// Tiles of the source trellis (`k_tiles`, `n_tiles` multiples of 8; full job k range).
    pub win: TileWindow,
    /// First row of the output block in the canonical `[dst_rows, cols]` tensor (all cols).
    pub dst_row: usize,
}

impl DenseChunk {
    pub fn k0(&self) -> usize {
        self.win.k_tile0 * 16
    }
    pub fn k(&self) -> usize {
        self.win.k_tiles * 16
    }
    pub fn n0(&self) -> usize {
        self.win.n_tile0 * 16
    }
    pub fn n(&self) -> usize {
        self.win.n_tiles * 16
    }
}

/// Columns of the canonical tensor a job writes into (= its k slice).
pub fn job_cols(job: &DenseJob) -> usize {
    job.k_range.len()
}

/// Splits `job` into chunks of whole had128 blocks along n (full k range each), at most
/// `max_elems` elements per chunk but at least one block.
pub fn dense_chunks(lin: &Exl3Linear, job: &DenseJob, max_elems: usize) -> Result<Vec<DenseChunk>> {
    ensure!(
        lin.k == job.k && lin.n == job.n && lin.base == job.base,
        "{}: job/linear mismatch",
        job.base
    );
    ensure!(
        had_aligned(job.k_range.start, job.k_range.len())
            && had_aligned(job.n_range.start, job.n_range.len()),
        "{}: TP slice k {:?} n {:?} splits a had128 block",
        job.base,
        job.k_range,
        job.n_range
    );
    ensure!(
        job.dst_row0 + job.n_range.len() <= job.dst_rows,
        "{}: rows {}+{} exceed the canonical {}",
        job.base,
        job.dst_row0,
        job.n_range.len(),
        job.dst_rows
    );
    let tpb = HAD_BLOCK / 16;
    let k = job.k_range.len();
    let per_chunk = (max_elems / (k * HAD_BLOCK)).max(1);
    let nb0 = job.n_range.start / HAD_BLOCK;
    let nbs = job.n_range.len() / HAD_BLOCK;
    let mut out = Vec::with_capacity(nbs.div_ceil(per_chunk));
    let mut b = 0;
    while b < nbs {
        let nb = per_chunk.min(nbs - b);
        out.push(DenseChunk {
            win: TileWindow {
                k_tile0: job.k_range.start / 16,
                k_tiles: k / 16,
                n_tile0: (nb0 + b) * tpb,
                n_tiles: nb * tpb,
            },
            dst_row: job.dst_row0 + b * HAD_BLOCK,
        });
        b += nb;
    }
    Ok(out)
}

/// `[k, n]` row-major FP16 (as the dequant kernel writes it) -> `[n, k]` row-major.
pub fn transpose_kn_to_nk(src: &[u16], k: usize, n: usize, dst: &mut Vec<u16>) {
    assert_eq!(src.len(), k * n);
    dst.clear();
    dst.resize(k * n, 0);
    const B: usize = 64;
    for k0 in (0..k).step_by(B) {
        for n0 in (0..n).step_by(B) {
            for i in k0..(k0 + B).min(k) {
                for j in n0..(n0 + B).min(n) {
                    dst[j * k + i] = src[i * n + j];
                }
            }
        }
    }
}

/// Reads `win` of `lin`'s trellis in exllamav3 order `[win.k_tiles, win.n_tiles, 16K]`
/// (one pread per k-tile row, a single pread when the window spans all n tiles).
pub fn read_trellis_window(
    st: &ShardedSafetensors,
    lin: &Exl3Linear,
    win: TileWindow,
    out: &mut Vec<u8>,
) -> Result<()> {
    let (kt, nt, tb) = (lin.k_tiles(), lin.n_tiles(), lin.tile_bytes());
    ensure!(
        win.k_tile0 + win.k_tiles <= kt && win.n_tile0 + win.n_tiles <= nt,
        "{}: tile window {win:?} out of range {kt}x{nt}",
        lin.base
    );
    out.clear();
    out.resize(win.tiles() * tb, 0);
    let ctx = || format!("{}.trellis window {win:?}", lin.base);
    if win.n_tile0 == 0 && win.n_tiles == nt {
        return st
            .read_at(&lin.trellis, (win.k_tile0 * nt * tb) as u64, out)
            .with_context(ctx);
    }
    let row = win.n_tiles * tb;
    for (i, tk) in (win.k_tile0..win.k_tile0 + win.k_tiles).enumerate() {
        let off = ((tk * nt + win.n_tile0) * tb) as u64;
        st.read_at(&lin.trellis, off, &mut out[i * row..(i + 1) * row])
            .with_context(ctx)?;
    }
    Ok(())
}

/// Reads FP16 elements `[start, start + len)` of a 1-D tensor (`suh` / `svh`).
pub fn read_fp16_range(
    st: &ShardedSafetensors,
    t: &StTensor,
    start: usize,
    len: usize,
) -> Result<Vec<u8>> {
    let mut v = vec![0u8; len * 2];
    st.read_at(t, (start * 2) as u64, &mut v)
        .with_context(|| format!("{}[{start}..{}]", t.name, start + len))?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsv41::TpRule;
    use crate::exl3::linear_from;
    use crate::st::tests::make_safetensors;

    fn synth(dir: &std::path::Path, k: usize, n: usize, k_x2: usize) -> ShardedSafetensors {
        std::fs::create_dir_all(dir).unwrap();
        let w = 8 * k_x2;
        let (kt, nt) = (k / 16, n / 16);
        let mut tr = Vec::with_capacity(kt * nt * w * 2);
        for t in 0..kt * nt {
            for _ in 0..w {
                tr.extend_from_slice(&(t as u16).to_le_bytes());
            }
        }
        let b = "layers.0.attn.wo_b";
        let bytes = make_safetensors(&[
            (&format!("{b}.trellis"), "I16", vec![kt, nt, w], tr),
            (
                &format!("{b}.suh"),
                "F16",
                vec![k],
                (0..k).flat_map(|i| (i as u16).to_le_bytes()).collect(),
            ),
            (
                &format!("{b}.svh"),
                "F16",
                vec![n],
                (0..n).flat_map(|i| (i as u16).to_le_bytes()).collect(),
            ),
            (
                &format!("{b}.mul1"),
                "I32",
                vec![],
                0x83DC_D12Du32.to_le_bytes().to_vec(),
            ),
        ]);
        std::fs::write(dir.join("dense-00.safetensors"), &bytes).unwrap();
        let wm: serde_json::Map<String, serde_json::Value> = ["trellis", "suh", "svh", "mul1"]
            .iter()
            .map(|s| {
                (
                    format!("{b}.{s}"),
                    serde_json::json!("dense-00.safetensors"),
                )
            })
            .collect();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": wm})).unwrap(),
        )
        .unwrap();
        ShardedSafetensors::open(dir).unwrap()
    }

    #[test]
    fn chunks_cover_slice_and_windows_read_right_tiles() {
        let dir = std::env::temp_dir().join(format!("onecat-exl3-dense-{}", std::process::id()));
        let (k, n) = (512usize, 384usize);
        let st = synth(&dir, k, n, 5);
        let lin = linear_from(&st, "layers.0.attn.wo_b").unwrap();
        let tb = lin.tile_bytes();
        // Row split, rank 1: k 256..512, all n; force one n block per chunk.
        let job = DenseJob {
            base: lin.base.clone(),
            canonical: lin.base.clone(),
            rule: TpRule::Row,
            k,
            n,
            k_range: 256..512,
            n_range: 0..n,
            dst_row0: 0,
            dst_rows: n,
        };
        let ch = dense_chunks(&lin, &job, 256 * 128).unwrap();
        assert_eq!(ch.len(), 3);
        assert_eq!(
            (ch[0].k0(), ch[0].k(), ch[0].n0(), ch[0].n()),
            (256, 256, 0, 128)
        );
        assert_eq!((ch[2].n0(), ch[2].dst_row), (256, 256));
        let mut buf = Vec::new();
        read_trellis_window(&st, &lin, ch[1].win, &mut buf).unwrap();
        assert_eq!(buf.len(), 16 * 8 * tb);
        // first tile of the window is (k_tile 16, n_tile 8) = linear tile 16*24 + 8
        assert_eq!(u16::from_le_bytes([buf[0], buf[1]]), 16 * 24 + 8);
        // second k-tile row starts with (17, 8)
        let o = 8 * tb;
        assert_eq!(u16::from_le_bytes([buf[o], buf[o + 1]]), 17 * 24 + 8);
        // Col window (n 128..256) of a gate_up-like job landing at row 128 of 256.
        let job_c = DenseJob {
            k_range: 0..k,
            n_range: 128..256,
            rule: TpRule::Col,
            dst_row0: 128,
            dst_rows: 256,
            ..job.clone()
        };
        let ch = dense_chunks(&lin, &job_c, DENSE_CHUNK_ELEMS).unwrap();
        assert_eq!(ch.len(), 1);
        assert_eq!(
            (ch[0].k(), ch[0].n0(), ch[0].n(), ch[0].dst_row),
            (512, 128, 128, 128)
        );
        let svh = read_fp16_range(&st, &lin.svh, 128, 128).unwrap();
        assert_eq!(u16::from_le_bytes([svh[0], svh[1]]), 128);
        // A slice that cuts a had128 block is refused.
        let bad = DenseJob {
            n_range: 64..192,
            ..job_c
        };
        assert!(dense_chunks(&lin, &bad, DENSE_CHUNK_ELEMS).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn transpose_roundtrip() {
        let (k, n) = (130usize, 70usize);
        let src: Vec<u16> = (0..k * n).map(|i| i as u16).collect();
        let mut t = Vec::new();
        transpose_kn_to_nk(&src, k, n, &mut t);
        assert_eq!(t[3 * k + 5], src[5 * n + 3]);
        let mut back = Vec::new();
        transpose_kn_to_nk(&t, n, k, &mut back);
        assert_eq!(back, src);
    }
}
