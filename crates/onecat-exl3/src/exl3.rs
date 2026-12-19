// SPDX-License-Identifier: Apache-2.0
// 1CatRT — EXL3 (exllamav3 trellis, mul1 codebook) linear descriptors and the host-side
// strip-major trellis permutation the SM70 EXL3 MoE kernels read.
//
// exllamav3 stores one linear `W [k_in, n_out]` (y = x @ W) as
//   trellis int16 [k/16, n/16, 16*K]   one tail-biting 256*K-bit stream per 16x16 tile
//   suh     fp16  [k]                  input sign/scale (applied before had128 on the input)
//   svh     fp16  [n]                  output sign/scale (applied after had128 on the output)
//   mul1    int32 []                   codebook multiplier (0x83DCD12D for every Mia tensor)
// so W = diag(suh) H T H diag(svh) with H = blockwise Sylvester-128 / sqrt(128).
// K is the bit width (1, 1.5, 2, 2.5 for Mia's routed experts; 5/6 for dense/head).
// Half-bit K is carried as `k_x2 = 2*K` everywhere in this crate (tile = 8*k_x2 int16 words).

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};

use crate::st::{ShardedSafetensors, StDtype, StTensor};

/// exllamav3's `mul1` codebook multiplier; the kernels hard-code it.
pub const MUL1_MULTIPLIER: u32 = 0x83DC_D12D;
/// Hadamard block exllamav3 rotates inputs/outputs with. TP slices must align to it.
pub const HAD_BLOCK: usize = 128;

/// One EXL3 linear (`<base>.trellis/.suh/.svh/.mul1`).
#[derive(Debug, Clone)]
pub struct Exl3Linear {
    pub base: String,
    /// Input features (rows of W, the reduction dim).
    pub k: usize,
    /// Output features.
    pub n: usize,
    /// 2 * bits per weight.
    pub k_x2: u32,
    pub trellis: StTensor,
    pub suh: StTensor,
    pub svh: StTensor,
    pub mul1: Option<StTensor>,
}

impl Exl3Linear {
    pub fn bits(&self) -> f64 {
        f64::from(self.k_x2) / 2.0
    }
    pub fn k_tiles(&self) -> usize {
        self.k / 16
    }
    pub fn n_tiles(&self) -> usize {
        self.n / 16
    }
    /// int16 words per 16x16 tile.
    pub fn tile_words(&self) -> usize {
        tile_words(self.k_x2)
    }
    pub fn tile_bytes(&self) -> usize {
        2 * self.tile_words()
    }
    /// All stored bytes (trellis + suh + svh + mul1).
    pub fn stored_bytes(&self) -> u64 {
        self.trellis.nbytes
            + self.suh.nbytes
            + self.svh.nbytes
            + self.mul1.as_ref().map_or(0, |m| m.nbytes)
    }
    /// Bytes of the FP16 matrix this linear dequantises to.
    pub fn fp16_bytes(&self) -> u64 {
        (self.k as u64) * (self.n as u64) * 2
    }
}

#[inline]
pub const fn tile_words(k_x2: u32) -> usize {
    8 * k_x2 as usize
}

/// Groups every `*.trellis` tensor with its `suh`/`svh`/`mul1` siblings and validates shapes.
pub fn collect_linears(st: &ShardedSafetensors) -> Result<BTreeMap<String, Exl3Linear>> {
    let mut out = BTreeMap::new();
    for name in &st.order {
        let Some(base) = name.strip_suffix(".trellis") else {
            continue;
        };
        out.insert(base.to_string(), linear_from(st, base)?);
    }
    Ok(out)
}

/// Resolves and validates one EXL3 linear.
pub fn linear_from(st: &ShardedSafetensors, base: &str) -> Result<Exl3Linear> {
    let trellis = st.require(&format!("{base}.trellis"))?.clone();
    let suh = st.require(&format!("{base}.suh"))?.clone();
    let svh = st.require(&format!("{base}.svh"))?.clone();
    let mul1 = st.get(&format!("{base}.mul1")).cloned();
    ensure!(
        trellis.dtype == StDtype::I16 && trellis.shape.len() == 3,
        "{base}.trellis must be int16 [k/16, n/16, 16K], got {:?} {:?}",
        trellis.dtype,
        trellis.shape
    );
    let (kt, nt, w) = (trellis.shape[0], trellis.shape[1], trellis.shape[2]);
    ensure!(
        w % 8 == 0 && w > 0,
        "{base}: last trellis dim {w} is not 16*K for a half-bit K"
    );
    let k_x2 = (w / 8) as u32;
    ensure!(
        (2..=16).contains(&k_x2),
        "{base}: K = {} outside 1..=8",
        f64::from(k_x2) / 2.0
    );
    let (k, n) = (kt * 16, nt * 16);
    ensure!(
        suh.dtype == StDtype::F16 && suh.shape == [k],
        "{base}.suh must be fp16 [{k}], got {:?} {:?}",
        suh.dtype,
        suh.shape
    );
    ensure!(
        svh.dtype == StDtype::F16 && svh.shape == [n],
        "{base}.svh must be fp16 [{n}], got {:?} {:?}",
        svh.dtype,
        svh.shape
    );
    if let Some(m) = &mul1 {
        ensure!(
            m.dtype == StDtype::I32 && m.numel() == 1,
            "{base}.mul1 must be a scalar int32"
        );
    }
    Ok(Exl3Linear {
        base: base.to_string(),
        k,
        n,
        k_x2,
        trellis,
        suh,
        svh,
        mul1,
    })
}

/// Reads `mul1` and checks it is the codebook the kernels implement.
pub fn check_mul1(st: &ShardedSafetensors, lin: &Exl3Linear) -> Result<()> {
    let Some(m) = &lin.mul1 else {
        bail!("{}: no mul1 tensor (mcg codebook?) - unsupported", lin.base);
    };
    let mut b = [0u8; 4];
    st.read_at(m, 0, &mut b)?;
    let v = u32::from_le_bytes(b);
    ensure!(
        v == MUL1_MULTIPLIER,
        "{}: mul1 multiplier {v:#x} != {MUL1_MULTIPLIER:#x}",
        lin.base
    );
    Ok(())
}

/// A rectangular block of tiles: `k_tiles` x `n_tiles` starting at `(k_tile0, n_tile0)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TileWindow {
    pub k_tile0: usize,
    pub k_tiles: usize,
    pub n_tile0: usize,
    pub n_tiles: usize,
}

impl TileWindow {
    pub fn full(lin: &Exl3Linear) -> Self {
        Self {
            k_tile0: 0,
            k_tiles: lin.k_tiles(),
            n_tile0: 0,
            n_tiles: lin.n_tiles(),
        }
    }
    pub fn tiles(&self) -> usize {
        self.k_tiles * self.n_tiles
    }
}

/// Permutes an exllamav3 trellis `[kt, nt, W]` (row-major, `tile_bytes` per tile) into the
/// strip-major order the SM70 kernels stream, restricted to `win`:
///   out `[win.n_tiles/2 (strips of 32 cols), win.k_tiles, 2 (tiles of the strip), W]`.
/// `win.n_tile0` and `win.n_tiles` must be even (a strip is two adjacent 16-col tiles).
pub fn strip_major_window(
    src: &[u8],
    kt: usize,
    nt: usize,
    tile_bytes: usize,
    win: TileWindow,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        src.len() == kt * nt * tile_bytes,
        "trellis buffer is {} B, expected {kt}x{nt}x{tile_bytes}",
        src.len()
    );
    ensure!(
        win.n_tile0.is_multiple_of(2) && win.n_tiles.is_multiple_of(2),
        "strip-major needs an even n-tile window ({}+{})",
        win.n_tile0,
        win.n_tiles
    );
    ensure!(
        win.k_tile0 + win.k_tiles <= kt && win.n_tile0 + win.n_tiles <= nt,
        "tile window out of range"
    );
    out.reserve(win.tiles() * tile_bytes);
    for s in 0..win.n_tiles / 2 {
        for tk in win.k_tile0..win.k_tile0 + win.k_tiles {
            for t in 0..2 {
                let tn = win.n_tile0 + 2 * s + t;
                let off = (tk * nt + tn) * tile_bytes;
                out.extend_from_slice(&src[off..off + tile_bytes]);
            }
        }
    }
    Ok(())
}

/// Copies `win` out of an exllamav3 trellis `[kt, nt, W]` keeping exllamav3's own tile order:
///   out `[win.k_tiles, win.n_tiles, W]` (row-major tiles; tile-internal order untouched).
/// This is the per-expert layout the SM70 EXL3 MoE kernel (optb/m2, `OnecatMoeExl3Desc`) reads.
pub fn rowmajor_window(
    src: &[u8],
    kt: usize,
    nt: usize,
    tile_bytes: usize,
    win: TileWindow,
    out: &mut Vec<u8>,
) -> Result<()> {
    ensure!(
        src.len() == kt * nt * tile_bytes,
        "trellis buffer is {} B, expected {kt}x{nt}x{tile_bytes}",
        src.len()
    );
    ensure!(
        win.k_tile0 + win.k_tiles <= kt && win.n_tile0 + win.n_tiles <= nt,
        "tile window out of range"
    );
    out.reserve(win.tiles() * tile_bytes);
    let row = win.n_tiles * tile_bytes;
    for tk in win.k_tile0..win.k_tile0 + win.k_tiles {
        let off = (tk * nt + win.n_tile0) * tile_bytes;
        out.extend_from_slice(&src[off..off + row]);
    }
    Ok(())
}

/// Inverse of [`strip_major_window`] for a full window (used by tests and debug dumps).
pub fn strip_major_to_rowmajor(src: &[u8], kt: usize, nt: usize, tile_bytes: usize) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    let mut i = 0;
    for s in 0..nt / 2 {
        for tk in 0..kt {
            for t in 0..2 {
                let tn = 2 * s + t;
                let off = (tk * nt + tn) * tile_bytes;
                out[off..off + tile_bytes].copy_from_slice(&src[i..i + tile_bytes]);
                i += tile_bytes;
            }
        }
    }
    out
}

/// Whether a TP slice `[start, start+len)` of a dimension keeps exllamav3's had128 blocks whole.
#[inline]
pub fn had_aligned(start: usize, len: usize) -> bool {
    start.is_multiple_of(HAD_BLOCK) && len.is_multiple_of(HAD_BLOCK)
}

/// Reads the full trellis of `lin` (row-major, as stored).
pub fn read_trellis(st: &ShardedSafetensors, lin: &Exl3Linear) -> Result<Vec<u8>> {
    let mut v = vec![0u8; lin.trellis.nbytes as usize];
    st.read_at(&lin.trellis, 0, &mut v)
        .with_context(|| format!("{}.trellis", lin.base))?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rowmajor_window_keeps_tile_order() {
        let (kt, nt, tb) = (3usize, 4usize, 6usize);
        let mut src = vec![0u8; kt * nt * tb];
        for tk in 0..kt {
            for tn in 0..nt {
                let o = (tk * nt + tn) * tb;
                src[o..o + tb].fill((tk * 16 + tn) as u8);
            }
        }
        let mut full = Vec::new();
        rowmajor_window(
            &src,
            kt,
            nt,
            tb,
            TileWindow {
                k_tile0: 0,
                k_tiles: kt,
                n_tile0: 0,
                n_tiles: nt,
            },
            &mut full,
        )
        .unwrap();
        assert_eq!(full, src);
        let mut w = Vec::new();
        rowmajor_window(
            &src,
            kt,
            nt,
            tb,
            TileWindow {
                k_tile0: 1,
                k_tiles: 2,
                n_tile0: 2,
                n_tiles: 2,
            },
            &mut w,
        )
        .unwrap();
        let f: Vec<u8> = w.chunks(tb).map(|c| c[0]).collect();
        assert_eq!(f, vec![18, 19, 34, 35]);
    }

    #[test]
    fn strip_major_roundtrip_and_window() {
        let (kt, nt, tb) = (3usize, 4usize, 6usize);
        // tile (tk, tn) filled with byte tk*16+tn
        let mut src = vec![0u8; kt * nt * tb];
        for tk in 0..kt {
            for tn in 0..nt {
                let o = (tk * nt + tn) * tb;
                src[o..o + tb].fill((tk * 16 + tn) as u8);
            }
        }
        let mut sm = Vec::new();
        strip_major_window(
            &src,
            kt,
            nt,
            tb,
            TileWindow {
                k_tile0: 0,
                k_tiles: kt,
                n_tile0: 0,
                n_tiles: nt,
            },
            &mut sm,
        )
        .unwrap();
        // first strip: (0,0),(0,1),(1,0),(1,1),(2,0),(2,1)
        let firsts: Vec<u8> = sm.chunks(tb).map(|c| c[0]).collect();
        assert_eq!(firsts, vec![0, 1, 16, 17, 32, 33, 2, 3, 18, 19, 34, 35]);
        assert_eq!(strip_major_to_rowmajor(&sm, kt, nt, tb), src);
        // TP2 along n: rank 1 gets strip 1 only
        let mut r1 = Vec::new();
        strip_major_window(
            &src,
            kt,
            nt,
            tb,
            TileWindow {
                k_tile0: 0,
                k_tiles: kt,
                n_tile0: 2,
                n_tiles: 2,
            },
            &mut r1,
        )
        .unwrap();
        assert_eq!(r1, sm[sm.len() / 2..]);
        // TP2 along k (w2 style): rank 1 gets k-tiles 2.. of every strip
        let mut k1 = Vec::new();
        strip_major_window(
            &src,
            kt,
            nt,
            tb,
            TileWindow {
                k_tile0: 2,
                k_tiles: 1,
                n_tile0: 0,
                n_tiles: nt,
            },
            &mut k1,
        )
        .unwrap();
        let f: Vec<u8> = k1.chunks(tb).map(|c| c[0]).collect();
        assert_eq!(f, vec![32, 33, 34, 35]);
        // odd window rejected
        assert!(
            strip_major_window(
                &src,
                kt,
                nt,
                tb,
                TileWindow {
                    k_tile0: 0,
                    k_tiles: 1,
                    n_tile0: 1,
                    n_tiles: 2
                },
                &mut Vec::new()
            )
            .is_err()
        );
    }

    #[test]
    fn tile_words_half_bits() {
        assert_eq!(tile_words(2), 16); // K=1
        assert_eq!(tile_words(3), 24); // K=1.5  (Mia trellis last dim 24)
        assert_eq!(tile_words(5), 40); // K=2.5
        assert_eq!(tile_words(10), 80); // K=5
        assert_eq!(tile_words(12), 96); // K=6
        assert!(had_aligned(1152, 1152));
        assert!(!had_aligned(576, 576));
    }
}
