// SPDX-License-Identifier: Apache-2.0
// 1CatRT — dense EXL3 linears -> per-rank FP16 tensors, host side.
//
// A `DenseJob` (plan.rs) says which `[k_range, n_range]` slice of one EXL3 linear a rank keeps and
// where it lands in the canonical 1CatRT tensor (FP16 `[dst_rows, cols]`, row-major, rows = output
// features, cols = the job's k slice). Here the slice is cut into dequant chunks of whole had128
// blocks along n, each spanning the job's full k range: every chunk is an independent
// `W = diag(suh) H T H diag(svh)` sub-block, and its transposed `[n_c, k]` output is a contiguous
// run of destination rows. A TP slice that cuts a had128 block (TP4: shared-expert inter 2304/4 =
// 576, head vocab 129280/4 = 32320) is dequantised over the covering whole blocks and only the
// rank's part (`keep_*`) is kept: after the dequant the Hadamard is undone, so slicing is exact. Each chunk's trellis window is read with one pread per k-tile row, so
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
    /// Tiles of the source trellis (`k_tiles`, `n_tiles` multiples of 8; the whole had128
    /// blocks covering the job's k range).
    pub win: TileWindow,
    /// Part of the window's `[k, n]` the rank keeps, relative to the window: k offset/len
    /// (= the canonical cols) and n offset/len (= rows written).
    pub keep_k0: usize,
    pub keep_k: usize,
    pub keep_n0: usize,
    pub keep_n: usize,
    /// Row of the canonical `[dst_rows, cols]` tensor that receives kept row `keep_n0`.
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
    /// True when the whole window is kept (no sub-slice copy needed).
    pub fn keeps_all(&self) -> bool {
        self.keep_k0 == 0 && self.keep_k == self.k() && self.keep_n0 == 0 && self.keep_n == self.n()
    }
}

/// Columns of the canonical tensor a job writes into (= its k slice).
pub fn job_cols(job: &DenseJob) -> usize {
    job.k_range.len()
}

/// Splits `job` into chunks of whole had128 blocks along n (each spanning the whole blocks that
/// cover the job's k range), at most `max_elems` elements per chunk but at least one block.
pub fn dense_chunks(lin: &Exl3Linear, job: &DenseJob, max_elems: usize) -> Result<Vec<DenseChunk>> {
    ensure!(
        lin.k == job.k && lin.n == job.n && lin.base == job.base,
        "{}: job/linear mismatch",
        job.base
    );
    ensure!(
        had_aligned(0, lin.k) && had_aligned(0, lin.n),
        "{}: k={} n={} not whole had128 blocks",
        job.base,
        lin.k,
        lin.n
    );
    ensure!(
        !job.k_range.is_empty()
            && !job.n_range.is_empty()
            && job.k_range.end <= lin.k
            && job.n_range.end <= lin.n,
        "{}: empty or out-of-range slice k {:?} n {:?}",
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
    let kc0 = job.k_range.start / HAD_BLOCK * HAD_BLOCK;
    let kc1 = job.k_range.end.div_ceil(HAD_BLOCK) * HAD_BLOCK;
    let k = kc1 - kc0;
    let per_chunk = (max_elems / (k * HAD_BLOCK)).max(1);
    let nb_end = job.n_range.end.div_ceil(HAD_BLOCK);
    let mut b = job.n_range.start / HAD_BLOCK;
    let mut out = Vec::with_capacity((nb_end - b).div_ceil(per_chunk));
    while b < nb_end {
        let nb = per_chunk.min(nb_end - b);
        let (w0, w1) = (b * HAD_BLOCK, (b + nb) * HAD_BLOCK);
        let (n0, n1) = (job.n_range.start.max(w0), job.n_range.end.min(w1));
        out.push(DenseChunk {
            win: TileWindow {
                k_tile0: kc0 / 16,
                k_tiles: k / 16,
                n_tile0: b * tpb,
                n_tiles: nb * tpb,
            },
            keep_k0: job.k_range.start - kc0,
            keep_k: job.k_range.len(),
            keep_n0: n0 - w0,
            keep_n: n1 - n0,
            dst_row: job.dst_row0 + (n0 - job.n_range.start),
        });
        b += nb;
    }
    Ok(out)
}

/// Copies the kept part of a transposed chunk (`[c.n(), c.k()]` row-major) into `dst`
/// (`[c.keep_n, c.keep_k]` row-major).
pub fn extract_kept(c: &DenseChunk, nk: &[u16], dst: &mut Vec<u16>) {
    let k = c.k();
    assert_eq!(nk.len(), c.n() * k);
    dst.clear();
    dst.reserve(c.keep_n * c.keep_k);
    for r in c.keep_n0..c.keep_n0 + c.keep_n {
        dst.extend_from_slice(&nk[r * k + c.keep_k0..r * k + c.keep_k0 + c.keep_k]);
    }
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
        assert!(ch[0].keeps_all());
        // TP-style slices that cut had128 blocks: covering window, kept sub-slice.
        let cut_n = DenseJob {
            n_range: 64..288,
            dst_row0: 0,
            dst_rows: 224,
            ..job_c.clone()
        };
        let ch = dense_chunks(&lin, &cut_n, 512 * 128).unwrap();
        let got: Vec<_> = ch
            .iter()
            .map(|c| (c.n0(), c.n(), c.keep_n0, c.keep_n, c.dst_row))
            .collect();
        assert_eq!(
            got,
            vec![
                (0, 128, 64, 64, 0),
                (128, 128, 0, 128, 64),
                (256, 128, 0, 32, 192)
            ]
        );
        let cut_k = DenseJob {
            k_range: 192..320,
            n_range: 0..n,
            rule: TpRule::Row,
            dst_row0: 0,
            dst_rows: n,
            ..job_c
        };
        let ch = dense_chunks(&lin, &cut_k, DENSE_CHUNK_ELEMS).unwrap();
        assert_eq!(ch.len(), 1);
        assert_eq!(
            (ch[0].k0(), ch[0].k(), ch[0].keep_k0, ch[0].keep_k),
            (128, 256, 64, 128)
        );
        // extract_kept picks rows keep_n0.. and cols keep_k0.. of the transposed chunk.
        let c = DenseChunk {
            keep_k0: 1,
            keep_k: 2,
            keep_n0: 2,
            keep_n: 1,
            ..ch[0]
        };
        let nk: Vec<u16> = (0..c.n() * c.k()).map(|i| i as u16).collect();
        let mut kept = Vec::new();
        extract_kept(&c, &nk, &mut kept);
        let row2 = (2 * c.k()) as u16;
        assert_eq!(kept, vec![row2 + 1, row2 + 2]);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn tp4_slices_tile_the_tensor() {
        // Every rank's kept rows/cols are disjoint and cover the tensor, for the TP4 shapes
        // that cut had128 blocks (shared w1 n=2304 Col, w2 k=2304 Row, head n=129280 Col).
        let mk = |k: usize, n: usize, rule: TpRule, r: usize| {
            let (kr, nr) = match rule {
                TpRule::Row => (r * k / 4..(r + 1) * k / 4, 0..n),
                _ => (0..k, r * n / 4..(r + 1) * n / 4),
            };
            DenseJob {
                base: "x".into(),
                canonical: "x".into(),
                rule,
                k,
                n,
                dst_rows: nr.len(),
                k_range: kr,
                n_range: nr,
                dst_row0: 0,
            }
        };
        for (k, n, rule) in [
            (5120, 2304, TpRule::Col),
            (2304, 5120, TpRule::Row),
            (5120, 129280, TpRule::Col),
        ] {
            let t = |shape: Vec<usize>| crate::st::StTensor {
                name: "x".into(),
                dtype: crate::st::StDtype::F16,
                shape,
                shard: 0,
                offset: 0,
                nbytes: 0,
            };
            let lin = Exl3Linear {
                base: "x".into(),
                k,
                n,
                k_x2: 10,
                trellis: t(vec![k / 16, n / 16, 80]),
                suh: t(vec![k]),
                svh: t(vec![n]),
                mul1: None,
            };
            let mut cols = vec![0u8; k];
            let mut rows = vec![0u8; n];
            for r in 0..4 {
                let j = mk(k, n, rule, r);
                let mut covered = 0;
                for c in dense_chunks(&lin, &j, DENSE_CHUNK_ELEMS).unwrap() {
                    assert!(c.k0() % 128 == 0 && c.k() % 128 == 0 && c.n0() % 128 == 0);
                    assert_eq!(c.dst_row, covered);
                    covered += c.keep_n;
                    let r0 = c.n0() + c.keep_n0;
                    rows[r0..r0 + c.keep_n].iter_mut().for_each(|x| *x += 1);
                    if rule == TpRule::Row {
                        assert_eq!(c.k0() + c.keep_k0, j.k_range.start);
                    }
                }
                assert_eq!(covered, j.dst_rows);
                cols[j.k_range.clone()].iter_mut().for_each(|x| *x += 1);
            }
            let want_rows = if rule == TpRule::Row { 4 } else { 1 };
            let want_cols = if rule == TpRule::Row { 1 } else { 4 };
            assert!(rows.iter().all(|&x| x == want_rows), "{k}x{n} rows");
            assert!(cols.iter().all(|&x| x == want_cols), "{k}x{n} cols");
        }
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
