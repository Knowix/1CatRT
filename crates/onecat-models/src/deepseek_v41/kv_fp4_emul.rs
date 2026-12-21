// SPDX-License-Identifier: Apache-2.0
//! `ONECAT_DSV41_KV_FP4_EMUL` (test T1, default off): rounds the chat memory onto the formats the official
//! DeepSeek-V4.1 inference code stores (`inference/model.py`), in FP16, right before today's writes. The
//! cache layout, the INT8 writes and every reader stay as they are, so the INT8 store rounds the grid
//! values a second time (small: `lab-notes/optb/kv-fp4/second_rounding.out`). Rounding only; it changes
//! results.
//!
//! | Value | Latent after RoPE (E2M1, E4M3 / 16) | Index key (E2M1, E8M0 / 32) | Window KV (E4M3, E8M0 / 32) | Index query (E2M1, E8M0 / 32) |
//! |---|---|---|---|---|
//! | unset, `0` | | | | |
//! | `1` | yes | yes | | |
//! | `2` | yes | yes | yes | |
//! | `3` | yes | yes | | yes |
//! | `4` | | | | yes |
//! | `5` | yes | yes | yes | yes |
//!
//! Official places: latent `model.py` `_compress_kv` (`fp4_act_quant(latent, 16, True, e4m3)` after RoPE),
//! index key `Indexer.forward` (`fp4_act_quant(k, 32, True)` after k_norm and RoPE), index query
//! `Indexer.forward` (`fp4_act_quant(q, 32, True)` after RoPE), window KV `_window_kv`
//! (`act_quant(kv, 32, "ue8m0", .., True)` after kv_norm and RoPE, whole 512-wide row).
//! Not covered: the DSpark drafter's own window KV (spec is off in T1).

use anyhow::{Result, bail};
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatKvQuantEmulDesc, OnecatStream};

pub(crate) const KV_FP4_EMUL_ENV: &str = "ONECAT_DSV41_KV_FP4_EMUL";

/// Kernel kinds of `onecat_dsv41_kv_quant_emul_fp16`.
pub(super) const KIND_FP4_E4M3: i32 = 0;
pub(super) const KIND_FP4_E8M0: i32 = 1;
pub(super) const KIND_FP8_E8M0: i32 = 2;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct KvEmul {
    pub latent: bool,
    pub key: bool,
    pub ring: bool,
    pub query: bool,
}

impl KvEmul {
    /// Strict: unset, empty or `0` is off; `1` to `5` as in the table; anything else refuses the start.
    pub(crate) fn parse(v: Option<&str>) -> Result<Self> {
        let (latent, key, ring, query) = match v.map(str::trim) {
            None | Some("") | Some("0") => (false, false, false, false),
            Some("1") => (true, true, false, false),
            Some("2") => (true, true, true, false),
            Some("3") => (true, true, false, true),
            Some("4") => (false, false, false, true),
            Some("5") => (true, true, true, true),
            Some(other) => bail!("{KV_FP4_EMUL_ENV}={other:?}: expected unset, 0, 1, 2, 3, 4 or 5"),
        };
        Ok(Self {
            latent,
            key,
            ring,
            query,
        })
    }

    pub(crate) fn from_env(rank: usize) -> Result<Self> {
        let raw = std::env::var(KV_FP4_EMUL_ENV).ok();
        let e = Self::parse(raw.as_deref())?;
        tracing::info!(
            rank,
            value = raw.as_deref().unwrap_or(""),
            latent = e.latent,
            index_key = e.key,
            window_ring = e.ring,
            index_query = e.query,
            "DeepSeek-V4.1 KV format emulation ({KV_FP4_EMUL_ENV})"
        );
        Ok(e)
    }
}

/// Rounds `rows` x `dim` FP16 values at `x` in place.
pub(super) fn round_rows(
    x: DeviceMutPtr,
    rows: i32,
    dim: i32,
    block: i32,
    kind: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_mla::dsv41_kv_quant_emul_fp16(
        &OnecatKvQuantEmulDesc {
            x_fp16: x.as_mut_ptr(),
            rows,
            dim,
            block,
            kind,
            ..Default::default()
        },
        stream,
    )
}

/// Rounds each token's row of a window ring in place (the rows `attn_mla_ring_prep_fp16` just wrote).
#[allow(clippy::too_many_arguments)]
pub(super) fn round_ring_rows(
    ring: DeviceMutPtr,
    token_to_seq: DevicePtr,
    state_slots: DevicePtr,
    positions: DevicePtr,
    tokens: i32,
    ring_len: i32,
    stream: OnecatStream,
) -> Result<()> {
    ops_mla::dsv41_kv_quant_emul_fp16(
        &OnecatKvQuantEmulDesc {
            x_fp16: ring.as_mut_ptr(),
            token_to_seq: token_to_seq.as_typed_ptr::<i32>(),
            state_slots: state_slots.as_typed_ptr::<i32>(),
            positions: positions.as_typed_ptr::<i32>(),
            rows: tokens,
            dim: 512,
            block: 32,
            kind: KIND_FP8_E8M0,
            ring_len,
        },
        stream,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        let off = KvEmul::default();
        assert_eq!(KvEmul::parse(None).unwrap(), off);
        assert_eq!(KvEmul::parse(Some("")).unwrap(), off);
        assert_eq!(KvEmul::parse(Some("0")).unwrap(), off);
        let t = |l, k, r, q| KvEmul {
            latent: l,
            key: k,
            ring: r,
            query: q,
        };
        assert_eq!(
            KvEmul::parse(Some("1")).unwrap(),
            t(true, true, false, false)
        );
        assert_eq!(
            KvEmul::parse(Some("2")).unwrap(),
            t(true, true, true, false)
        );
        assert_eq!(
            KvEmul::parse(Some("3")).unwrap(),
            t(true, true, false, true)
        );
        assert_eq!(
            KvEmul::parse(Some("4")).unwrap(),
            t(false, false, false, true)
        );
        assert_eq!(KvEmul::parse(Some("5")).unwrap(), t(true, true, true, true));
        for bad in ["6", "on", "true", "1,2", "-1", "01x"] {
            assert!(KvEmul::parse(Some(bad)).is_err(), "{bad}");
        }
    }
}
