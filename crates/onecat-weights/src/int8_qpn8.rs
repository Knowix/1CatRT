// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Byte-exact host twin of the SM70 INT8-QPN8 weight packer
// (`onecat_int8_qpn8_quant_pack_fp16`, `csrc/sm70/kernels/gemm/fp8_qpn8_gemm.cu`).
//
// Format for a row-major FP16 weight `W[n, k]` (`n % 32 == 0`, `k % 128 == 0`):
// * scales: FP16 `[k / 128, n]`, `s[kb][r] = fp16(min(amax(W[r, kb*128 .. +128]) / 127 * 128, 65504))`;
// * codes: `u8 = q + 128`, `q = clamp(rint_even(w * (1 / (amax / 127))), -127, 127)` in FP32,
//   stored in Volta fragment order: one 16-byte chunk per (row, 16-wide k group) at chunk index
//   `((row / 32) * (k / 16) + col / 16) * 32 + qlane(row % 32)`, element `col % 16` at byte `pk(col % 16)`;
// * value: `(code - 128) * s / 128`.
// The chunk position depends only on the 32-row tile and `k`, so packing a block of rows on its own gives
// the same code bytes as packing the full matrix; only the scale array is per block (see `quant_pack_blocks`).

use anyhow::{Result, bail};

use crate::gguf_dequant::{f16_to_f32, f32_to_f16};

pub const INT8_QPN8_GROUP_K: usize = 128;

/// Lane of row `c` (0..32) inside a 32-row tile.
#[inline]
pub fn qlane(c: usize) -> usize {
    (c & 3) | (((c >> 3) & 3) << 2) | (((c >> 2) & 1) << 4)
}

/// Byte position of k element `lk` (0..16) inside its 16-byte chunk.
#[inline]
pub fn pk(lk: usize) -> usize {
    (lk & 8) + ((lk & 7) >> 1) + ((lk & 1) << 2)
}

/// Byte offset of `W[row, col]`'s code in a packed `[n, k]` matrix.
#[inline]
pub fn code_offset(row: usize, col: usize, k: usize) -> usize {
    let chunk = ((row >> 5) * (k >> 4) + (col >> 4)) * 32 + qlane(row & 31);
    (chunk << 4) + pk(col & 15)
}

#[derive(Debug, Clone)]
pub struct Int8Qpn8Packed {
    /// `n * k` code bytes (fragment order).
    pub codes: Vec<u8>,
    /// FP16 bits, `n / block_rows` blocks of `[k / 128, block_rows]`.
    pub scales_f16: Vec<u16>,
    pub n: usize,
    pub k: usize,
    pub block_rows: usize,
}

fn check_shape(len: usize, n: usize, k: usize, block_rows: usize) -> Result<()> {
    if n == 0 || k == 0 || !n.is_multiple_of(32) || !k.is_multiple_of(INT8_QPN8_GROUP_K) {
        bail!("INT8-QPN8 needs n % 32 == 0 and k % 128 == 0 (n={n}, k={k})");
    }
    if block_rows == 0 || !block_rows.is_multiple_of(32) || !n.is_multiple_of(block_rows) {
        bail!("INT8-QPN8 block_rows={block_rows} must be a multiple of 32 dividing n={n}");
    }
    if len != n * k {
        bail!(
            "INT8-QPN8 source has {len} elements, expected n*k={}",
            n * k
        );
    }
    Ok(())
}

/// Quantises one 128-wide group exactly as `int8_qpn8_quant_pack_concat_kernel`.
/// Returns (stored FP16 scale bits, codes in natural k order).
#[inline]
fn quant_group(src: &[u16]) -> (u16, [u8; INT8_QPN8_GROUP_K]) {
    let mut amax = 0.0f32;
    for &h in src {
        amax = amax.max(f16_to_f32(h).abs());
    }
    let scale = amax / 127.0f32;
    let inv = if scale > 0.0 { 1.0f32 / scale } else { 0.0 };
    let sc128 = if scale.is_finite() {
        (scale * 128.0f32).clamp(-65504.0, 65504.0)
    } else {
        0.0
    };
    let mut q = [0u8; INT8_QPN8_GROUP_K];
    for (j, &h) in src.iter().enumerate() {
        let v = (f16_to_f32(h) * inv).round_ties_even();
        let qi = if v.is_nan() {
            0
        } else {
            (v as i32).clamp(-127, 127)
        };
        q[j] = (qi + 128) as u8;
    }
    (f32_to_f16(sc128), q)
}

/// Packs `W[n, k]` (FP16 bits, row-major) with one scale block per `block_rows` rows.
/// `block_rows == n` reproduces `onecat_int8_qpn8_quant_pack_fp16` with a single source.
pub fn quant_pack_blocks(
    w_f16: &[u16],
    n: usize,
    k: usize,
    block_rows: usize,
) -> Result<Int8Qpn8Packed> {
    check_shape(w_f16.len(), n, k, block_rows)?;
    let kb_count = k / INT8_QPN8_GROUP_K;
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0u16; kb_count * n];
    for r in 0..n {
        let block = r / block_rows;
        let r_in = r % block_rows;
        let scale_base = block * kb_count * block_rows;
        for kb in 0..kb_count {
            let off = r * k + kb * INT8_QPN8_GROUP_K;
            let (s, q) = quant_group(&w_f16[off..off + INT8_QPN8_GROUP_K]);
            scales[scale_base + kb * block_rows + r_in] = s;
            for (j, &c) in q.iter().enumerate() {
                codes[code_offset(r, kb * INT8_QPN8_GROUP_K + j, k)] = c;
            }
        }
    }
    Ok(Int8Qpn8Packed {
        codes,
        scales_f16: scales,
        n,
        k,
        block_rows,
    })
}

/// Single-block packing (the GPU kernel's layout).
pub fn quant_pack_int8_qpn8_f16(w_f16: &[u16], n: usize, k: usize) -> Result<Int8Qpn8Packed> {
    quant_pack_blocks(w_f16, n, k, n)
}

impl Int8Qpn8Packed {
    /// Dequantised row `r` (FP32), for tests and host references.
    pub fn dequant_row(&self, r: usize) -> Vec<f32> {
        let kb_count = self.k / INT8_QPN8_GROUP_K;
        let block = r / self.block_rows;
        let r_in = r % self.block_rows;
        let scale_base = block * kb_count * self.block_rows;
        (0..self.k)
            .map(|c| {
                let s = f16_to_f32(
                    self.scales_f16[scale_base + (c / INT8_QPN8_GROUP_K) * self.block_rows + r_in],
                );
                let code = self.codes[code_offset(r, c, self.k)];
                (f32::from(code) - 128.0) * (s / 128.0)
            })
            .collect()
    }

    /// Byte offsets (codes, scales) of row block `g` when every block has its own scale array.
    pub fn block_offsets(block: usize, block_rows: usize, k: usize) -> (usize, usize) {
        (
            block * block_rows * k,
            block * (k / INT8_QPN8_GROUP_K) * block_rows * 2,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg_f16(n: usize, seed: u64, amp: f32) -> Vec<u16> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32) * 2.0 - 1.0;
                f32_to_f16(u * amp)
            })
            .collect()
    }

    #[test]
    fn lane_maps_are_permutations() {
        let mut seen = [false; 32];
        for c in 0..32 {
            seen[qlane(c)] = true;
        }
        assert!(seen.iter().all(|&b| b));
        let mut seen16 = [false; 16];
        for lk in 0..16 {
            seen16[pk(lk)] = true;
        }
        assert!(seen16.iter().all(|&b| b));
    }

    #[test]
    fn code_offsets_are_a_bijection() {
        let (n, k) = (64, 256);
        let mut seen = vec![false; n * k];
        for r in 0..n {
            for c in 0..k {
                let o = code_offset(r, c, k);
                assert!(!seen[o], "duplicate offset {o}");
                seen[o] = true;
            }
        }
    }

    #[test]
    fn known_group_codes_and_scale() {
        // Row 0 group 0: w = j / 127 (j = -64..64): amax = 64/127, scale = 64/127/127.
        let (n, k) = (32, 128);
        let mut w = vec![0u16; n * k];
        for (j, v) in w.iter_mut().take(128).enumerate() {
            *v = f32_to_f16((j as f32 - 64.0) / 127.0);
        }
        let p = quant_pack_int8_qpn8_f16(&w, n, k).unwrap();
        let amax = f16_to_f32(f32_to_f16(64.0 / 127.0));
        assert_eq!(p.scales_f16[0], f32_to_f16(amax / 127.0 * 128.0));
        assert_eq!(p.codes[code_offset(0, 0, k)], 1); // -64/127 -> q = -127
        assert_eq!(p.codes[code_offset(0, 127, k)], 128 + 125); // 63/127 * 127/(64/127) = 125.0
        assert_eq!(p.codes[code_offset(0, 64, k)], 128);
        // All-zero rows: scale 0, codes 128.
        assert_eq!(p.scales_f16[5], 0);
        assert_eq!(p.codes[code_offset(5, 17, k)], 128);
    }

    #[test]
    fn dequant_error_is_bounded_by_half_step() {
        let (n, k) = (64, 384);
        let w = lcg_f16(n * k, 7, 0.05);
        let p = quant_pack_int8_qpn8_f16(&w, n, k).unwrap();
        for r in 0..n {
            let row = p.dequant_row(r);
            for kb in 0..k / 128 {
                let s = f16_to_f32(p.scales_f16[kb * n + r]) / 128.0;
                for c in kb * 128..(kb + 1) * 128 {
                    let err = (row[c] - f16_to_f32(w[r * k + c])).abs();
                    // half a step, plus the FP16 rounding of the stored scale (q <= 127, rel 2^-11)
                    assert!(
                        err <= 0.5 * s + 127.0 * s * 1.0e-3 + 1e-7,
                        "r={r} c={c} err={err} s={s}"
                    );
                }
            }
        }
    }

    #[test]
    fn blocked_codes_equal_full_codes() {
        let (n, k) = (128, 256);
        let w = lcg_f16(n * k, 11, 0.02);
        let full = quant_pack_int8_qpn8_f16(&w, n, k).unwrap();
        let blk = quant_pack_blocks(&w, n, k, 32).unwrap();
        assert_eq!(full.codes, blk.codes);
        for r in 0..n {
            assert_eq!(full.dequant_row(r), blk.dequant_row(r));
        }
        // Block 2's scales start at block_offsets and equal the full layout's column slice.
        let (c_off, s_off) = Int8Qpn8Packed::block_offsets(2, 32, k);
        assert_eq!(c_off, 2 * 32 * k);
        for kb in 0..k / 128 {
            for ri in 0..32 {
                assert_eq!(
                    blk.scales_f16[s_off / 2 + kb * 32 + ri],
                    full.scales_f16[kb * n + 64 + ri]
                );
            }
        }
    }

    /// Cross-implementation check on real tensors: `ONECAT_DSV41_DENSE_REF_DIR=<dense_ref.py --out>/L2`
    /// (every op dir with `w.f16.bin`, `i8_codes.u8.bin`, `i8_scales.f16.bin`, `meta.json`). Also checks the
    /// host FP8_BLOCK32 re-quantiser against the reference's `w_rel_fp8`. Skipped when the variable is unset.
    #[test]
    fn matches_python_reference_bytes() {
        let Some(dir) = std::env::var_os("ONECAT_DSV41_DENSE_REF_DIR") else {
            eprintln!("skip: ONECAT_DSV41_DENSE_REF_DIR not set");
            return;
        };
        let mut checked = 0;
        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        entries.sort();
        for d in entries {
            if !d.join("w.f16.bin").is_file() || !d.join("i8_codes.u8.bin").is_file() {
                continue;
            }
            let meta: serde_json::Value =
                serde_json::from_slice(&std::fs::read(d.join("meta.json")).unwrap()).unwrap();
            let n = meta["n"].as_u64().unwrap() as usize;
            let k = meta["k"].as_u64().unwrap() as usize;
            let groups = meta["groups"].as_u64().unwrap_or(1) as usize;
            let raw = std::fs::read(d.join("w.f16.bin")).unwrap();
            let w: Vec<u16> = raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let p = quant_pack_blocks(&w, n, k, n / groups).unwrap();
            let codes_ref = std::fs::read(d.join("i8_codes.u8.bin")).unwrap();
            let sc_raw = std::fs::read(d.join("i8_scales.f16.bin")).unwrap();
            let sc_ref: Vec<u16> = sc_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            let code_diff = p
                .codes
                .iter()
                .zip(&codes_ref)
                .filter(|(a, b)| a != b)
                .count();
            let scale_diff = p
                .scales_f16
                .iter()
                .zip(&sc_ref)
                .filter(|(a, b)| a != b)
                .count();
            // FP8_BLOCK32 relative weight error vs the reference's float64 computation.
            let q8 = crate::dense_requant::quant_fp8_block32_f16(&w, n, k).unwrap();
            let (mut se, mut sw) = (0f64, 0f64);
            for r in 0..n {
                for c in 0..k {
                    let x = f64::from(f16_to_f32(w[r * k + c]));
                    let y = f64::from(q8.dequant(r, c));
                    se += (x - y) * (x - y);
                    sw += x * x;
                }
            }
            let rel8 = (se / sw).sqrt();
            let rel8_ref = meta["w_rel_fp8"].as_f64().unwrap();
            eprintln!(
                "{}: n={n} k={k} groups={groups} code_diff={code_diff}/{} scale_diff={scale_diff}/{} \
                 fp8_rel={rel8:.6} (ref {rel8_ref:.6})",
                d.display(),
                codes_ref.len(),
                sc_ref.len()
            );
            assert_eq!(codes_ref.len(), p.codes.len());
            assert_eq!(sc_ref.len(), p.scales_f16.len());
            assert_eq!(code_diff, 0);
            assert_eq!(scale_diff, 0);
            assert!(
                (rel8 - rel8_ref).abs() <= 1e-4 * rel8_ref,
                "fp8 rel {rel8} vs {rel8_ref}"
            );
            checked += 1;
        }
        assert!(checked > 0, "no reference op dirs under {dir:?}");
    }

    #[test]
    fn rejects_bad_shapes() {
        assert!(quant_pack_int8_qpn8_f16(&[0u16; 16 * 128], 16, 128).is_err());
        assert!(quant_pack_int8_qpn8_f16(&[0u16; 32 * 64], 32, 64).is_err());
        assert!(quant_pack_blocks(&[0u16; 64 * 128], 64, 128, 48).is_err());
    }
}
