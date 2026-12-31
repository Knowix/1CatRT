// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DSpark drafter raw tensors (norms, router, mHC, sink, Markov head) of the Mia EXL3
// `mtp-native.safetensors`: rank rows read and converted to the device dtype of `RawJob::store`.
//
// CPU only. Conversions go through f32: F16 / BF16 -> f32 is exact; f32 -> F16 / BF16 rounds to
// nearest even. A finite value that overflows the target type is an error, not an inf.

use anyhow::{Result, bail, ensure};

use crate::mtp::{RawJob, RawStore};
use crate::st::{ShardedSafetensors, StDtype};

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: value = m * 2^-24.
            let v = m as f32 * (1.0 / 16_777_216.0);
            return if sign != 0 { -v } else { v };
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7fc0_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Round-to-nearest-even f32 -> F16. `None` when a finite input overflows.
pub fn f32_to_f16(x: f32) -> Option<u16> {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return Some(sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 });
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return None;
    }
    if e <= 0 {
        if exp == 0 || e < -10 {
            return Some(sign); // below half the smallest subnormal (or an f32 subnormal)
        }
        let full = mant | 0x80_0000;
        let shift = (126 - exp) as u32; // >= 14
        let mut h = full >> shift;
        let rem = full & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return Some(sign | h as u16);
    }
    let mut h = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1;
    }
    if h >= 0x7c00 {
        return None;
    }
    Some(sign | h as u16)
}

/// Round-to-nearest-even f32 -> BF16. `None` when a finite input overflows.
pub fn f32_to_bf16(x: f32) -> Option<u16> {
    let bits = x.to_bits();
    if x.is_nan() {
        return Some(((bits >> 16) as u16) | 0x40);
    }
    let r = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
    let out = r as u16;
    if x.is_finite() && (out & 0x7f80) == 0x7f80 {
        return None;
    }
    Some(out)
}

fn src_to_f32(dtype: StDtype, b: &[u8]) -> Result<f32> {
    Ok(match dtype {
        StDtype::F16 => f16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        StDtype::Bf16 => bf16_to_f32(u16::from_le_bytes([b[0], b[1]])),
        StDtype::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        other => bail!("raw drafter tensor dtype {other:?} is not F16 / BF16 / F32"),
    })
}

/// Converts little-endian `src` elements of `dtype` to `store` bytes (little-endian).
pub fn convert_raw(dtype: StDtype, src: &[u8], store: RawStore, name: &str) -> Result<Vec<u8>> {
    let eb = dtype.elem_bytes() as usize;
    ensure!(
        src.len().is_multiple_of(eb),
        "{name}: {} bytes is not a whole number of {dtype:?} elements",
        src.len()
    );
    let n = src.len() / eb;
    let mut out = Vec::with_capacity(n * store.elem_bytes() as usize);
    for (i, c) in src.chunks_exact(eb).enumerate() {
        // Same dtype in and out: copy the bits (keeps -0.0, NaN payloads and FP16 subnormals).
        let same = matches!(
            (dtype, store),
            (StDtype::F16, RawStore::Fp16)
                | (StDtype::Bf16, RawStore::Bf16)
                | (StDtype::F32, RawStore::Fp32)
        );
        if same {
            out.extend_from_slice(c);
            continue;
        }
        let v = src_to_f32(dtype, c)?;
        match store {
            RawStore::Fp32 => out.extend_from_slice(&v.to_le_bytes()),
            RawStore::Fp16 => match f32_to_f16(v) {
                Some(h) => out.extend_from_slice(&h.to_le_bytes()),
                None => bail!("{name}[{i}] = {v} overflows FP16"),
            },
            RawStore::Bf16 => match f32_to_bf16(v) {
                Some(h) => out.extend_from_slice(&h.to_le_bytes()),
                None => bail!("{name}[{i}] = {v} overflows BF16"),
            },
        }
    }
    Ok(out)
}

/// Reads the job's rows (dim 0) and converts them to the job's device dtype.
pub fn read_raw_job(st: &ShardedSafetensors, job: &RawJob) -> Result<Vec<u8>> {
    let t = st.require(&job.name)?;
    let row_elems: u64 = t.shape.iter().skip(1).map(|&d| d as u64).product();
    let eb = t.dtype.elem_bytes();
    let start = job.rows.start as u64 * row_elems * eb;
    let mut buf = vec![0u8; (job.rows.len() as u64 * row_elems * eb) as usize];
    st.read_at(t, start, &mut buf)?;
    let out = convert_raw(t.dtype, &buf, job.store, &job.name)?;
    ensure!(
        out.len() as u64 == job.device_bytes,
        "{}: converted {} B, planned {}",
        job.name,
        out.len(),
        job.device_bytes
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_finite_f16_round_trips_through_f32() {
        for h in 0u16..=0xffff {
            let exp = (h >> 10) & 0x1f;
            if exp == 0x1f {
                continue;
            }
            let back = f32_to_f16(f16_to_f32(h)).expect("finite");
            assert_eq!(back, h, "f16 {h:#06x}");
        }
    }

    #[test]
    fn every_finite_bf16_round_trips_through_f32() {
        for b in 0u16..=0xffff {
            if (b & 0x7f80) == 0x7f80 {
                continue;
            }
            assert_eq!(f32_to_bf16(bf16_to_f32(b)), Some(b), "bf16 {b:#06x}");
        }
    }

    #[test]
    fn rounding_is_nearest_even_and_overflow_is_an_error() {
        // 1 + 2^-11 is exactly half an F16 ulp above 1.0: ties to even (1.0).
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), Some(0x3c00));
        // 1 + 3 * 2^-11 ties between 0x3c01 and 0x3c02: even is 0x3c02.
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), Some(0x3c02));
        assert_eq!(f32_to_f16(65504.0), Some(0x7bff));
        assert_eq!(f32_to_f16(65520.0), None); // rounds to inf
        assert_eq!(f32_to_f16(-1e6), None);
        assert_eq!(f32_to_f16(2f32.powi(-25)), Some(0)); // tie to even zero
        assert_eq!(f32_to_f16(3.0 * 2f32.powi(-26)), Some(1)); // above half -> smallest subnormal
        assert_eq!(f32_to_bf16(1.0 + 2f32.powi(-8)), Some(0x3f80)); // tie to even
        assert_eq!(f32_to_bf16(f32::MAX), None);
    }

    #[test]
    fn bf16_markov_embed_to_fp16_and_f16_head_to_bf16() {
        // BF16 values in FP16 range convert to the nearest FP16; an F16 that came from BF16 goes back exactly.
        let bf: Vec<u16> = [0.5f32, -0.0078125, 3.140625, 0.0]
            .iter()
            .map(|&v| f32_to_bf16(v).unwrap())
            .collect();
        let src: Vec<u8> = bf.iter().flat_map(|v| v.to_le_bytes()).collect();
        let fp16 = convert_raw(StDtype::Bf16, &src, RawStore::Fp16, "w1").unwrap();
        let back = convert_raw(StDtype::F16, &fp16, RawStore::Bf16, "w2").unwrap();
        assert_eq!(back, src);
        let big: Vec<u8> = f32_to_bf16(1e6).unwrap().to_le_bytes().to_vec();
        assert!(convert_raw(StDtype::Bf16, &big, RawStore::Fp16, "w1").is_err());
        let f32s: Vec<u8> = [1.5f32, -2.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_eq!(
            convert_raw(StDtype::F32, &f32s, RawStore::Fp16, "n").unwrap(),
            [0x3e00u16, 0xc080]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            convert_raw(StDtype::F32, &f32s, RawStore::Fp32, "n").unwrap(),
            f32s
        );
    }
}
