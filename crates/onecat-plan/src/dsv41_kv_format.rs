// SPDX-License-Identifier: Apache-2.0
// 1CatRT — storage format of the DeepSeek-V4.1 compressed KV (issue #89): INT8 (default) or packed 4-bit.
//
// `ONECAT_DSV41_KV_FP4=1`          latent rows as FP4 (E2M1) with one E4M3 scale byte per 16 values.
// `ONECAT_DSV41_KV_FP4_INDEXER=1`  index-key rows as FP4 with one E8M0 scale byte per 32 values.
//
// | Row of one compressed token | INT8           | 4-bit         |
// |-----------------------------|----------------|---------------|
// | latent (512 values)         | 512 + 32 = 544 | 256 + 32 = 288 |
// | index key (128 values)      | 128 + 8 = 136  | 64 + 4 = 68    |
//
// Both are off by default and independent of each other. They are the formats the official DeepSeek-V4.1
// inference code rounds to. This file is the only place that knows the row sizes: the planner, the pool, and
// every byte mover (block copies, host parking, prefill shadows, prefill/decode transfer) read them from here.
// Design and measured rounding errors: `docs/design/dsv41-kv-fp4.md`.

use anyhow::{Result, bail};
use onecat_ops::OnecatMlaKvFormat;
use serde::{Deserialize, Serialize};

pub const KV_FP4_ENV: &str = "ONECAT_DSV41_KV_FP4";
pub const KV_FP4_INDEXER_ENV: &str = "ONECAT_DSV41_KV_FP4_INDEXER";

/// Values of a compressed latent row.
pub const LATENT_DIM: usize = 512;
/// Values of an index-key row.
pub const KEY_DIM: usize = 128;

/// Which parts of the compressed KV are stored in 4 bits. The default is INT8 for both.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dsv41KvFormat {
    pub latent_fp4: bool,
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
        latent_fp4: false,
        key_fp4: false,
    };

    pub fn parse(latent: Option<&str>, key: Option<&str>) -> Result<Self> {
        Ok(Self {
            latent_fp4: parse_switch(KV_FP4_ENV, latent)?,
            key_fp4: parse_switch(KV_FP4_INDEXER_ENV, key)?,
        })
    }

    pub fn from_env() -> Result<Self> {
        let get = |k: &str| std::env::var(k).ok();
        Self::parse(
            get(KV_FP4_ENV).as_deref(),
            get(KV_FP4_INDEXER_ENV).as_deref(),
        )
    }

    /// True when any part is stored in 4 bits.
    pub const fn is_packed(&self) -> bool {
        self.latent_fp4 || self.key_fp4
    }

    pub const fn is_int8(&self) -> bool {
        !self.is_packed()
    }

    /// Bytes of one compressed row in each of the four buffers of a cache: latent codes, latent scales,
    /// index-key codes, index-key scales.
    pub const fn row_bytes(&self) -> [usize; 4] {
        let (lc, ls) = if self.latent_fp4 {
            (LATENT_DIM / 2, LATENT_DIM / 16)
        } else {
            (LATENT_DIM, LATENT_DIM / 64 * 4)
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
        if self.latent_fp4 {
            OnecatMlaKvFormat::ONECAT_MLA_KV_FP4_E4M3_G16 as i32
        } else {
            OnecatMlaKvFormat::ONECAT_MLA_KV_INT8_G64 as i32
        }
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
        match (self.latent_fp4, self.key_fp4) {
            (false, false) => "int8_per_token_head",
            (true, false) => "fp4_e4m3_g16 + int8 index",
            (false, true) => "int8 latent + fp4_e8m0_g32 index",
            (true, true) => "fp4_e4m3_g16 + fp4_e8m0_g32 index",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATENT: Dsv41KvFormat = Dsv41KvFormat {
        latent_fp4: true,
        key_fp4: false,
    };
    const BOTH: Dsv41KvFormat = Dsv41KvFormat {
        latent_fp4: true,
        key_fp4: true,
    };

    #[test]
    fn switches_are_strict_independent_and_off_by_default() {
        for off in [None, Some(""), Some("0"), Some(" 0 ")] {
            assert!(Dsv41KvFormat::parse(off, off).unwrap().is_int8(), "{off:?}");
        }
        assert_eq!(Dsv41KvFormat::parse(Some("1"), None).unwrap(), LATENT);
        assert_eq!(Dsv41KvFormat::parse(Some(" 1\n"), Some("1")).unwrap(), BOTH);
        let key = Dsv41KvFormat::parse(None, Some("1")).unwrap();
        assert!(!key.latent_fp4 && key.key_fp4 && key.is_packed());
        for bad in ["2", "on", "true", "yes", "-1", "11"] {
            assert!(Dsv41KvFormat::parse(Some(bad), None).is_err(), "{bad}");
            assert!(Dsv41KvFormat::parse(None, Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn row_sizes_match_the_kernels() {
        assert_eq!(Dsv41KvFormat::INT8.row_bytes(), [512, 32, 128, 8]);
        assert_eq!(Dsv41KvFormat::INT8.comp_row_bytes(), 680);
        assert_eq!(LATENT.row_bytes(), [256, 32, 128, 8]);
        assert_eq!(LATENT.latent_row_bytes(), 288);
        assert_eq!(LATENT.comp_row_bytes(), 424);
        assert_eq!(BOTH.row_bytes(), [256, 32, 64, 4]);
        assert_eq!(BOTH.comp_row_bytes(), 356);
    }

    #[test]
    fn kernel_formats_match_the_header() {
        let i = Dsv41KvFormat::INT8;
        assert_eq!((i.latent_kernel_format(), i.key_kernel_format()), (0, 0));
        assert_eq!(
            (LATENT.latent_kernel_format(), LATENT.key_kernel_format()),
            (1, 0)
        );
        assert_eq!(
            (BOTH.latent_kernel_format(), BOTH.key_kernel_format()),
            (1, 2)
        );
    }
}
