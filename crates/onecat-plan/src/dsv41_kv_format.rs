// SPDX-License-Identifier: Apache-2.0
// 1CatRT — storage format of the DeepSeek-V4.1 compressed KV (issue #89): INT8 (default) or packed 4-bit.
//
// `ONECAT_DSV41_KV_FP4=1`          latent rows as FP4 (E2M1) with one E4M3 scale byte per 16 values.
// `ONECAT_DSV41_KV_FP4_MIXED=1`    the same, except that the 64 RoPE values keep their INT8 bytes and scale.
// `ONECAT_DSV41_KV_FP4_INDEXER=1`  index-key rows as FP4 with one E8M0 scale byte per 32 values.
//
// | Row of one compressed token | INT8           | mixed          | 4-bit          |
// |-----------------------------|----------------|----------------|----------------|
// | latent (512 values)         | 512 + 32 = 544 | 288 + 32 = 320 | 256 + 32 = 288 |
// | index key (128 values)      | 128 + 8 = 136  |                | 64 + 4 = 68    |
//
// All are off by default. The index switch combines with every latent format; the two latent switches exclude each
// other. The 4-bit formats are the ones the official DeepSeek-V4.1 inference code rounds to. This file is the only
// place that knows the row sizes: the planner, the pool, and every byte mover (block copies, host parking, prefill
// shadows, prefill/decode transfer) read them from here.
// Design and measured rounding errors: `docs/design/dsv41-kv-fp4.md`.

use anyhow::{Result, bail};
use onecat_ops::OnecatMlaKvFormat;
use serde::{Deserialize, Serialize};

pub const KV_FP4_ENV: &str = "ONECAT_DSV41_KV_FP4";
pub const KV_FP4_MIXED_ENV: &str = "ONECAT_DSV41_KV_FP4_MIXED";
pub const KV_FP4_INDEXER_ENV: &str = "ONECAT_DSV41_KV_FP4_INDEXER";

/// Values of a compressed latent row.
pub const LATENT_DIM: usize = 512;
/// Values at the end of a latent row that went through RoPE. They are the last INT8 group of 64.
pub const LATENT_ROPE_DIM: usize = 64;
/// Values of an index-key row.
pub const KEY_DIM: usize = 128;

/// Storage format of a latent row.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LatentFormat {
    #[default]
    Int8,
    /// All 512 values in FP4.
    Fp4,
    /// 448 values in FP4, the 64 RoPE values in INT8.
    Fp4RopeInt8,
}

impl LatentFormat {
    pub const fn is_int8(self) -> bool {
        matches!(self, Self::Int8)
    }
}

/// How the two parts of the compressed KV are stored. The default is INT8 for both.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41KvFormat {
    pub latent: LatentFormat,
    pub key_fp4: bool,
}

/// How a run splits and stores its KV, for the VRAM budget.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvSplit {
    pub dcp_size: usize,
    /// DeepSeek-V4.1 only; other families ignore it.
    pub dsv41: Dsv41KvFormat,
}

/// Strict: unset, empty or `0` is off, `1` is on, anything else refuses the start.
fn parse_switch(env: &str, v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(other) => bail!("{env}={other:?}: expected unset, 0 or 1"),
    }
}

impl Dsv41KvFormat {
    pub const INT8: Self = Self {
        latent: LatentFormat::Int8,
        key_fp4: false,
    };

    /// Values of the three switches: full FP4 latent, mixed latent, FP4 index key.
    pub fn parse(fp4: Option<&str>, mixed: Option<&str>, key: Option<&str>) -> Result<Self> {
        let latent = match (
            parse_switch(KV_FP4_ENV, fp4)?,
            parse_switch(KV_FP4_MIXED_ENV, mixed)?,
        ) {
            (false, false) => LatentFormat::Int8,
            (true, false) => LatentFormat::Fp4,
            (false, true) => LatentFormat::Fp4RopeInt8,
            (true, true) => bail!(
                "{KV_FP4_ENV}=1 and {KV_FP4_MIXED_ENV}=1 are two formats for the same rows: set only one \
                 ({KV_FP4_MIXED_ENV} keeps the 64 RoPE values in INT8)"
            ),
        };
        Ok(Self {
            latent,
            key_fp4: parse_switch(KV_FP4_INDEXER_ENV, key)?,
        })
    }

    pub fn from_env() -> Result<Self> {
        let get = |k: &str| std::env::var(k).ok();
        Self::parse(
            get(KV_FP4_ENV).as_deref(),
            get(KV_FP4_MIXED_ENV).as_deref(),
            get(KV_FP4_INDEXER_ENV).as_deref(),
        )
    }

    /// True when any part is stored in 4 bits.
    pub const fn is_packed(&self) -> bool {
        !self.latent.is_int8() || self.key_fp4
    }

    pub const fn is_int8(&self) -> bool {
        !self.is_packed()
    }

    /// Bytes of one compressed row in each of the four buffers of a cache: latent codes, latent scales,
    /// index-key codes, index-key scales.
    pub const fn row_bytes(&self) -> [usize; 4] {
        const FP4_DIM: usize = LATENT_DIM - LATENT_ROPE_DIM;
        let (lc, ls) = match self.latent {
            LatentFormat::Int8 => (LATENT_DIM, LATENT_DIM / 64 * 4),
            LatentFormat::Fp4 => (LATENT_DIM / 2, LATENT_DIM / 16),
            LatentFormat::Fp4RopeInt8 => (FP4_DIM / 2 + LATENT_ROPE_DIM, FP4_DIM / 16 + 4),
        };
        let (kc, ks) = if self.key_fp4 {
            (KEY_DIM / 2, KEY_DIM / 32)
        } else {
            (KEY_DIM, KEY_DIM / 64 * 4)
        };
        [lc, ls, kc, ks]
    }

    /// Bytes of one compressed row over all four buffers (INT8: 680).
    pub const fn comp_row_bytes(&self) -> usize {
        let b = self.row_bytes();
        b[0] + b[1] + b[2] + b[3]
    }

    /// Bytes of one latent row with its scales (INT8: 544).
    pub const fn latent_row_bytes(&self) -> usize {
        let b = self.row_bytes();
        b[0] + b[1]
    }

    /// `kv_format` of the latent write and attention descriptors.
    pub const fn latent_kernel_format(&self) -> i32 {
        let f = match self.latent {
            LatentFormat::Int8 => OnecatMlaKvFormat::ONECAT_MLA_KV_INT8_G64,
            LatentFormat::Fp4 => OnecatMlaKvFormat::ONECAT_MLA_KV_FP4_E4M3_G16,
            LatentFormat::Fp4RopeInt8 => OnecatMlaKvFormat::ONECAT_MLA_KV_FP4_ROPE_INT8,
        };
        f as i32
    }

    /// `kv_format` of the index-key write and score descriptors.
    pub const fn key_kernel_format(&self) -> i32 {
        if self.key_fp4 {
            OnecatMlaKvFormat::ONECAT_MLA_KV_FP4_E8M0_G32 as i32
        } else {
            OnecatMlaKvFormat::ONECAT_MLA_KV_INT8_G64 as i32
        }
    }

    /// Name in the plan manifest, in logs and in the prefill/decode handshake.
    pub const fn as_str(&self) -> &'static str {
        match (self.latent, self.key_fp4) {
            (LatentFormat::Int8, false) => "int8_per_token_head",
            (LatentFormat::Fp4, false) => "fp4_e4m3_g16 + int8 index",
            (LatentFormat::Fp4RopeInt8, false) => "fp4_e4m3_g16 rope int8 + int8 index",
            (LatentFormat::Int8, true) => "int8 latent + fp4_e8m0_g32 index",
            (LatentFormat::Fp4, true) => "fp4_e4m3_g16 + fp4_e8m0_g32 index",
            (LatentFormat::Fp4RopeInt8, true) => "fp4_e4m3_g16 rope int8 + fp4_e8m0_g32 index",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const fn fmt(latent: LatentFormat, key_fp4: bool) -> Dsv41KvFormat {
        Dsv41KvFormat { latent, key_fp4 }
    }
    const LATENT: Dsv41KvFormat = fmt(LatentFormat::Fp4, false);
    const MIXED: Dsv41KvFormat = fmt(LatentFormat::Fp4RopeInt8, false);
    const BOTH: Dsv41KvFormat = fmt(LatentFormat::Fp4, true);
    const MIXED_BOTH: Dsv41KvFormat = fmt(LatentFormat::Fp4RopeInt8, true);

    #[test]
    fn switches_are_strict_and_off_by_default() {
        let parse = Dsv41KvFormat::parse;
        let on = Some("1");
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(parse(off, off, off).unwrap().is_int8(), "{off:?}");
            assert_eq!(parse(on, off, off).unwrap(), LATENT);
            assert_eq!(parse(off, on, off).unwrap(), MIXED);
            assert_eq!(parse(Some(" 1\n"), off, on).unwrap(), BOTH);
            assert_eq!(parse(off, on, on).unwrap(), MIXED_BOTH);
        }
        let key = parse(None, None, on).unwrap();
        assert!(key.latent.is_int8() && key.key_fp4 && key.is_packed());
        for bad in ["2", "on", "true", "yes", "-1", "11"] {
            let bad = Some(bad);
            assert!(parse(bad, None, None).is_err(), "{bad:?}");
            assert!(parse(None, bad, None).is_err(), "{bad:?}");
            assert!(parse(None, None, bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn two_latent_formats_at_once_are_refused() {
        for key in [None, Some("1")] {
            let e = Dsv41KvFormat::parse(Some("1"), Some("1"), key)
                .unwrap_err()
                .to_string();
            assert!(
                e.contains(KV_FP4_ENV) && e.contains(KV_FP4_MIXED_ENV),
                "{e}"
            );
        }
    }

    #[test]
    fn row_sizes_match_the_kernels() {
        for (f, rows, latent, all) in [
            (Dsv41KvFormat::INT8, [512, 32, 128, 8], 544, 680),
            (LATENT, [256, 32, 128, 8], 288, 424),
            (MIXED, [288, 32, 128, 8], 320, 456),
            (BOTH, [256, 32, 64, 4], 288, 356),
            (MIXED_BOTH, [288, 32, 64, 4], 320, 388),
        ] {
            assert_eq!(f.row_bytes(), rows, "{f:?}");
            assert_eq!(f.latent_row_bytes(), latent, "{f:?}");
            assert_eq!(f.comp_row_bytes(), all, "{f:?}");
        }
    }

    #[test]
    fn kernel_formats_match_the_header() {
        for (f, latent, key) in [
            (Dsv41KvFormat::INT8, 0, 0),
            (LATENT, 1, 0),
            (MIXED, 3, 0),
            (BOTH, 1, 2),
            (MIXED_BOTH, 3, 2),
        ] {
            assert_eq!(
                (f.latent_kernel_format(), f.key_kernel_format()),
                (latent, key),
                "{f:?}"
            );
        }
    }
}
