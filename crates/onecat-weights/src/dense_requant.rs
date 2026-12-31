// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Host FP16 -> FP8_BLOCK32 (E4M3 + power-of-two 32x32 block scale) re-quantiser for dense
// weights that arrive in another format (e.g. EXL3-dequantised DeepSeek-V4.1 projections), producing exactly
// what `LinearWeight::Fp8 { layout: FP8_BLOCK32, block_n: 32, block_k: 32 }` + `prepack_fp8_qpn8_in_place` read:
// codes `u8 [n, k]` E4M3FN and `f32 [n / 32, k / 32]` dequant multipliers (`weight_scale_inv`).

use anyhow::{Result, bail};

use crate::gguf_dequant::f16_to_f32;

pub const FP8_BLOCK: usize = 32;
pub const E4M3_MAX: f32 = 448.0;

/// E4M3FN value of a code byte (NaN for 0x7F / 0xFF).
#[inline]
pub fn e4m3_to_f32(b: u8) -> f32 {
    let e = i32::from((b >> 3) & 15);
    let m = i32::from(b & 7);
    if e == 15 && m == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        (m as f32) * 2f32.powi(-9)
    } else {
        ((8 + m) as f32) * 2f32.powi(e - 10)
    };
    if b & 0x80 != 0 { -v } else { v }
}

/// Round-to-nearest-even E4M3FN encode, saturating at +-448 (never NaN), subnormals kept.
#[inline]
pub fn f32_to_e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80u8 } else { 0 };
    let a = x.abs();
    if a.is_nan() || a == 0.0 {
        return sign;
    }
    if a >= E4M3_MAX {
        return sign | 0x7E;
    }
    // Exponent of the binade (clamped to the subnormal binade 2^-6, step 2^-9).
    let e = a.log2().floor().clamp(-6.0, 8.0) as i32;
    let step = 2f32.powi(e - 3);
    let q = (a / step).round_ties_even(); // in [8, 16] for normals, [0, 8] in the subnormal binade
    let (e, q) = if q >= 16.0 { (e + 1, 8.0) } else { (e, q) };
    if e == -6 && q < 8.0 {
        return sign | (q as u8); // subnormal (or 2^-6 exactly when q == 8 handled below)
    }
    let biased = (e + 7) as u8;
    let code = (biased << 3) | ((q as u8) - 8);
    if code >= 0x7F {
        return sign | 0x7E;
    }
    sign | code
}

#[derive(Debug, Clone)]
pub struct Fp8Block32 {
    pub codes: Vec<u8>,
    /// `[n / 32, k / 32]` multipliers, each `2^e`.
    pub scales: Vec<f32>,
    pub n: usize,
    pub k: usize,
}

/// FP16 bits `W[n, k]` -> FP8_BLOCK32 with `scale = 2^ceil(log2(amax / 448))` per 32x32 block.
pub fn quant_fp8_block32_f16(w_f16: &[u16], n: usize, k: usize) -> Result<Fp8Block32> {
    if n == 0
        || k == 0
        || !n.is_multiple_of(FP8_BLOCK)
        || !k.is_multiple_of(FP8_BLOCK)
        || w_f16.len() != n * k
    {
        bail!(
            "FP8_BLOCK32 needs n % 32 == 0, k % 32 == 0 and n*k elements (n={n}, k={k}, len={})",
            w_f16.len()
        );
    }
    let (nb, kb) = (n / FP8_BLOCK, k / FP8_BLOCK);
    let mut codes = vec![0u8; n * k];
    let mut scales = vec![0f32; nb * kb];
    for bi in 0..nb {
        for bj in 0..kb {
            let mut amax = 0f32;
            for r in bi * FP8_BLOCK..(bi + 1) * FP8_BLOCK {
                for c in bj * FP8_BLOCK..(bj + 1) * FP8_BLOCK {
                    amax = amax.max(f16_to_f32(w_f16[r * k + c]).abs());
                }
            }
            let scale = if amax > 0.0 && amax.is_finite() {
                2f32.powi((amax / E4M3_MAX).log2().ceil() as i32)
            } else {
                1.0
            };
            scales[bi * kb + bj] = scale;
            let inv = 1.0 / scale; // exact (power of two)
            for r in bi * FP8_BLOCK..(bi + 1) * FP8_BLOCK {
                for c in bj * FP8_BLOCK..(bj + 1) * FP8_BLOCK {
                    codes[r * k + c] = f32_to_e4m3(f16_to_f32(w_f16[r * k + c]) * inv);
                }
            }
        }
    }
    Ok(Fp8Block32 {
        codes,
        scales,
        n,
        k,
    })
}

/// Host twin of `skinny_moe_fp8_qpn8_prepack_kernel` (`prepack_fp8_qpn8_in_place`, one expert): row-major
/// E4M3 codes `[n, k]` -> FP8-QPN8 order. Thread `idx` = `(tile * (k / 16) + group) * 32 + lane` writes 16 bytes
/// from row `tile * 32 + col(lane)`, k `group * 16 ..`, bytes reordered `[0,2,4,6,1,3,5,7,8,10,12,14,9,11,13,15]`
/// (`__byte_perm` 0x6420 / 0x7531). Same fragment order as INT8-QPN8 (`int8_qpn8::code_offset`).
pub fn fp8_qpn8_prepack(codes: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    if !n.is_multiple_of(32) || !k.is_multiple_of(16) || codes.len() != n * k {
        bail!(
            "fp8_qpn8_prepack: bad shape [{n}, {k}] for {} codes",
            codes.len()
        );
    }
    const PERM: [usize; 16] = [0, 2, 4, 6, 1, 3, 5, 7, 8, 10, 12, 14, 9, 11, 13, 15];
    let groups = k / 16;
    let mut out = vec![0u8; n * k];
    for idx in 0..(n / 32) * groups * 32 {
        let lane = idx & 31;
        let group = (idx >> 5) % groups;
        let tile = (idx >> 5) / groups;
        let col = ((lane >> 2) & 3) * 8 + if lane & 16 != 0 { 4 } else { 0 } + (lane & 3);
        let src = &codes[(tile * 32 + col) * k + group * 16..][..16];
        for (j, &p) in PERM.iter().enumerate() {
            out[idx * 16 + j] = src[p];
        }
    }
    Ok(out)
}

/// Official DeepSeek-V4.1 block scale (F8_E8M0) -> the f32 multiplier V2 stores (same as
/// `stream_writer::e8m0_to_fp32_bytes`: 0 -> 2^-127, 255 -> NaN, else 2^(v - 127)).
#[inline]
pub fn e8m0_to_f32(b: u8) -> f32 {
    f32::from_bits(match b {
        0 => 1u32 << 22,
        255 => 0x7FC0_0000,
        v => u32::from(v) << 23,
    })
}

/// How a dense tensor is split across tensor-parallel ranks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TpSplit {
    Replicated,
    /// Output rows `[rank * n / tp, (rank + 1) * n / tp)`.
    Col,
    /// Input columns `[rank * k / tp, (rank + 1) * k / tp)`.
    Row,
}

/// Rank slice of an FP8_BLOCK32 tensor `[n, k]` (codes row-major, f32 scales `[n / 32, k / 32]`). The slice
/// must stay 32-aligned so every block keeps its own scale (no re-quantisation).
pub fn slice_fp8_block32(
    codes: &[u8],
    scales: &[f32],
    n: usize,
    k: usize,
    split: TpSplit,
    rank: usize,
    tp: usize,
) -> Result<Fp8Block32> {
    if tp == 0
        || rank >= tp
        || codes.len() != n * k
        || scales.len() != (n / FP8_BLOCK) * (k / FP8_BLOCK)
    {
        bail!("slice_fp8_block32: bad args n={n} k={k} rank={rank} tp={tp}");
    }
    let (r0, r1, c0, c1) = match split {
        TpSplit::Replicated => (0, n, 0, k),
        TpSplit::Col => (rank * n / tp, (rank + 1) * n / tp, 0, k),
        TpSplit::Row => (0, n, rank * k / tp, (rank + 1) * k / tp),
    };
    if !(r1 - r0).is_multiple_of(FP8_BLOCK)
        || !(c1 - c0).is_multiple_of(FP8_BLOCK)
        || !r0.is_multiple_of(FP8_BLOCK)
        || !c0.is_multiple_of(FP8_BLOCK)
    {
        bail!("slice_fp8_block32: [{n}, {k}] {split:?} / {tp} is not 32-aligned");
    }
    let (sn, sk) = (r1 - r0, c1 - c0);
    let mut out_c = Vec::with_capacity(sn * sk);
    for r in r0..r1 {
        out_c.extend_from_slice(&codes[r * k + c0..r * k + c1]);
    }
    let kb = k / FP8_BLOCK;
    let mut out_s = Vec::with_capacity((sn / FP8_BLOCK) * (sk / FP8_BLOCK));
    for br in r0 / FP8_BLOCK..r1 / FP8_BLOCK {
        out_s.extend_from_slice(&scales[br * kb + c0 / FP8_BLOCK..br * kb + c1 / FP8_BLOCK]);
    }
    Ok(Fp8Block32 {
        codes: out_c,
        scales: out_s,
        n: sn,
        k: sk,
    })
}

impl Fp8Block32 {
    pub fn dequant(&self, r: usize, c: usize) -> f32 {
        e4m3_to_f32(self.codes[r * self.k + c])
            * self.scales[(r / FP8_BLOCK) * (self.k / FP8_BLOCK) + c / FP8_BLOCK]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_dequant::f32_to_f16;

    #[test]
    fn e8m0_and_tp_slices_keep_every_block_exact() {
        assert_eq!(e8m0_to_f32(127), 1.0);
        assert_eq!(e8m0_to_f32(120), 2f32.powi(-7));
        assert_eq!(e8m0_to_f32(0).to_bits(), 1u32 << 22);
        assert!(e8m0_to_f32(255).is_nan());
        let (n, k) = (128, 96);
        let codes: Vec<u8> = (0..n * k).map(|i| (i % 251) as u8 & 0x7E).collect();
        let scales: Vec<f32> = (0..(n / 32) * (k / 32))
            .map(|i| e8m0_to_f32(100 + i as u8))
            .collect();
        let full = Fp8Block32 {
            codes: codes.clone(),
            scales: scales.clone(),
            n,
            k,
        };
        for (split, tp) in [
            (TpSplit::Col, 2),
            (TpSplit::Col, 4),
            (TpSplit::Row, 3),
            (TpSplit::Replicated, 2),
        ] {
            for rank in 0..tp {
                let s = slice_fp8_block32(&codes, &scales, n, k, split, rank, tp).unwrap();
                let (r0, c0) = match split {
                    TpSplit::Col => (rank * n / tp, 0),
                    TpSplit::Row => (0, rank * k / tp),
                    TpSplit::Replicated => (0, 0),
                };
                for r in 0..s.n {
                    for c in 0..s.k {
                        assert_eq!(
                            s.dequant(r, c).to_bits(),
                            full.dequant(r0 + r, c0 + c).to_bits()
                        );
                    }
                }
            }
        }
        assert!(slice_fp8_block32(&codes, &scales, n, k, TpSplit::Row, 0, 2).is_err()); // 48 cols: not 32-aligned
    }

    #[test]
    fn fp8_prepack_twin_matches_int8_fragment_order() {
        let (n, k) = (64, 256);
        let codes: Vec<u8> = (0..n * k).map(|i| (i * 7 + i / k) as u8).collect();
        let p = fp8_qpn8_prepack(&codes, n, k).unwrap();
        for r in 0..n {
            for c in 0..k {
                assert_eq!(
                    p[crate::int8_qpn8::code_offset(r, c, k)],
                    codes[r * k + c],
                    "r {r} c {c}"
                );
            }
        }
        assert!(fp8_qpn8_prepack(&codes[1..], n, k).is_err());
    }

    #[test]
    fn e4m3_roundtrips_every_finite_code() {
        for b in 0u8..=255 {
            let v = e4m3_to_f32(b);
            if v.is_nan() {
                continue;
            }
            let back = f32_to_e4m3(v);
            assert_eq!(e4m3_to_f32(back), v, "code {b:#x}");
        }
    }

    #[test]
    fn e4m3_rounds_to_nearest_even_and_saturates() {
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.0625)), 1.0); // tie between 1.0 and 1.125 -> even (1.0)
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1.1875)), 1.25); // tie between 1.125 and 1.25 -> even (1.25)
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1000.0)), 448.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(-500.0)), -448.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(2f32.powi(-10))), 0.0); // half the smallest subnormal -> even (0)
        assert_eq!(
            e4m3_to_f32(f32_to_e4m3(3.0 * 2f32.powi(-10))),
            2f32.powi(-8)
        );
        assert_eq!(e4m3_to_f32(f32_to_e4m3(15.9)), 16.0); // carries into the next binade
    }

    #[test]
    fn block32_error_and_scale_are_bounded() {
        let (n, k) = (64, 96);
        let mut s = 3u64;
        let w: Vec<u16> = (0..n * k)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                f32_to_f16((((s >> 33) as f32) / 2147483648.0 - 0.5) * 0.1)
            })
            .collect();
        let q = quant_fp8_block32_f16(&w, n, k).unwrap();
        for bi in 0..n / 32 {
            for bj in 0..k / 32 {
                let sc = q.scales[bi * (k / 32) + bj];
                assert_eq!(sc.log2().fract(), 0.0);
                for r in bi * 32..(bi + 1) * 32 {
                    for c in bj * 32..(bj + 1) * 32 {
                        let x = f16_to_f32(w[r * k + c]);
                        let y = q.dequant(r, c);
                        assert!(x.abs() <= 448.0 * sc);
                        // relative half-ulp of E4M3 (2^-4) or the subnormal step
                        assert!(
                            (x - y).abs() <= x.abs() * 0.0625 + sc * 2f32.powi(-10),
                            "{x} {y}"
                        );
                    }
                }
            }
        }
    }
}
