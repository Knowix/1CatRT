// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1: the INT8 copy as the main LM head (W20, research/VRAM-EFFICIENCY.md lever 4, test T3).
//
//   ONECAT_DSV41_LMHEAD_MAIN=fp16   (default, also when unset) the FP16 vocab shard, as before
//   ONECAT_DSV41_LMHEAD_MAIN=int8   the EXL3 loader's FP16 head shard is packed to INT8-QPN8 (codes + FP16 g128
//                                   scales, the same packing as the drafter's copy in `blocks/lm_head_quant.rs`)
//                                   inside `DenseStore::insert_fp16`, and the FP16 shard is freed there. Every
//                                   logit then comes from `LinearWeight::Int8Qpn8::forward`
//                                   (`onecat_gemm_int8_qpn8_sm70`, any row count): decode rows 1-5 in and out of
//                                   the graphs, verify rows, the last row of a prompt, and the logprobs (they
//                                   read the same `d_logits`).
//
// At TP4 the shard is [32,320, 5,120]: FP16 315.6 MiB, INT8 157.8 + 2.5 MiB scales (COMPUTED, `head_bytes`).
// This CHANGES THE ROUNDING of every logit: never call it lossless.
//
// Refused at start, before any weight is read:
//   - any other value (a typo must not load the FP16 head silently);
//   - without `ONECAT_DSV41_LMHEAD_COPIES=none`: the drafter's INT8 / INT4 copies are packed from the FP16 shard,
//     which no longer exists;
//   - with speculative decoding (`ONECAT_DSV41_SPEC` other than off): the candidate selector and the drafter read
//     the FP16 shard; never run with this switch;
//   - a checkpoint whose head lies in the `.1cw` arena (`init.rs`): only the EXL3 dense store converts.

use anyhow::{Result, bail};
use onecat_ops::DevicePtr;
use tracing::info;

use crate::LinearWeight;
use crate::blocks::LmHeadWeight;

pub(super) const ENV: &str = "ONECAT_DSV41_LMHEAD_MAIN";
const COPIES: &str = "ONECAT_DSV41_LMHEAD_COPIES";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HeadMain {
    Fp16,
    Int8,
}

pub(super) fn parse(v: Option<&str>) -> Result<HeadMain> {
    Ok(match v.map(str::trim) {
        None | Some("" | "fp16") => HeadMain::Fp16,
        Some("int8") => HeadMain::Int8,
        Some(o) => bail!("{ENV}={o}: expected fp16 or int8"),
    })
}

/// The start-up refusals of the head comment. `copies` = the raw `ONECAT_DSV41_LMHEAD_COPIES`, `spec_off` = no
/// speculative mode.
pub(super) fn check(head: HeadMain, copies: Option<&str>, spec_off: bool) -> Result<()> {
    if head == HeadMain::Fp16 {
        return Ok(());
    }
    if copies.map(str::trim) != Some("none") {
        bail!(
            "{ENV}=int8 keeps no FP16 head to pack the drafter's copies from: set {COPIES}=none (now {})",
            copies.unwrap_or("unset = all")
        );
    }
    if !spec_off {
        bail!(
            "{ENV}=int8 with speculative decoding: the candidate selector and the drafter read the FP16 head"
        );
    }
    Ok(())
}

/// Parses and checks the switch (speculative mode from `ONECAT_DSV41_SPEC`); `true` = int8.
pub(super) fn int8_from_env() -> Result<bool> {
    let head = parse(std::env::var(ENV).ok().as_deref())?;
    let spec_off = super::spec::SpecConfig::from_env()?.mode == super::spec::SpecMode::Off;
    check(head, std::env::var(COPIES).ok().as_deref(), spec_off)?;
    Ok(head == HeadMain::Int8)
}

/// This rank's head for `UnifiedLmHead`: `(weight, vocab_local, vocab_offset, sharded)`. `arena` = the `.1cw` tensor
/// `lm_head.weight` (`(dim 0, pointer)`), `dense` = the EXL3 dense store's `lm_head`. FP16 from either source when off;
/// with `int8`, only the dense store's INT8-QPN8 head in one scale block. No head (a PP stage without it) = inactive.
pub(super) fn head_source(
    head_int8: bool,
    arena: Option<(Option<i64>, DevicePtr)>,
    dense: Option<&LinearWeight>,
    (rank, tp, vocab_size, hidden): (usize, usize, i32, i32),
) -> Result<(LmHeadWeight, i32, i32, bool)> {
    let (w, n) = match (arena, dense) {
        (Some(_), _) if head_int8 => {
            bail!(
                "{ENV}=int8: this checkpoint's lm_head lies in the .1cw arena; only the EXL3 dense store converts it"
            )
        }
        (Some((n, p)), _) => (
            LmHeadWeight::RawFp16(p),
            n.unwrap_or(vocab_size as i64) as i32,
        ),
        (None, Some(LinearWeight::Fp16 { weight, n, .. })) if !head_int8 => {
            (LmHeadWeight::RawFp16(*weight), *n)
        }
        (
            None,
            Some(
                w @ LinearWeight::Int8Qpn8 {
                    n, k, block_rows, ..
                },
            ),
        ) if head_int8 => {
            if *block_rows != *n || *k != hidden {
                bail!("lm_head INT8-QPN8: expected one scale block of [{n}, {hidden}], got {w:?}");
            }
            let (f16, codes, scales) = head_bytes(*n as usize, *k as usize);
            info!(
                rank,
                rows = *n,
                cols = *k,
                int8_mib = format!("{:.1}", (codes + scales) as f64 / 1048576.0),
                fp16_mib_not_kept = format!("{:.1}", f16 as f64 / 1048576.0),
                "W20 lm_head main int8: the INT8-QPN8 head computes every logit, the FP16 shard was freed"
            );
            (LmHeadWeight::Linear(*w), *n)
        }
        (None, Some(other)) => bail!(
            "lm_head from the EXL3 dense store must be {}, got {other:?}",
            if head_int8 { "INT8-QPN8" } else { "FP16" }
        ),
        (None, None) => return Ok((LmHeadWeight::Inactive, 0, 0, false)),
    };
    if n == vocab_size {
        Ok((w, vocab_size, 0, false))
    } else if n > 0 && n * (tp as i32) == vocab_size {
        Ok((w, n, (rank as i32) * n, true))
    } else {
        bail!("unexpected lm_head.weight dim0={n} for vocab_size={vocab_size} tp={tp}")
    }
}

/// `(fp16 bytes, int8 code bytes, int8 scale bytes)` of a `[n, k]` head shard (`k % 128 == 0`).
pub(super) const fn head_bytes(n: usize, k: usize) -> (usize, usize, usize) {
    (n * k * 2, n * k, (k / 128) * n * 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_values() {
        assert_eq!(parse(None).unwrap(), HeadMain::Fp16);
        assert_eq!(parse(Some("")).unwrap(), HeadMain::Fp16);
        assert_eq!(parse(Some("fp16")).unwrap(), HeadMain::Fp16);
        assert_eq!(parse(Some(" int8 ")).unwrap(), HeadMain::Int8);
        for bad in ["1", "INT8", "int4", "on", "fp8"] {
            let e = parse(Some(bad)).unwrap_err().to_string();
            assert!(e.contains(ENV) && e.contains(bad), "{e}");
        }
    }

    #[test]
    fn refusals() {
        // fp16: nothing is refused, whatever the other switches.
        check(HeadMain::Fp16, None, false).unwrap();
        check(HeadMain::Fp16, Some("all"), true).unwrap();
        // int8 needs copies=none ...
        for c in [None, Some("all"), Some("int8"), Some("")] {
            let e = check(HeadMain::Int8, c, true).unwrap_err().to_string();
            assert!(e.contains("LMHEAD_COPIES=none"), "{e}");
        }
        // ... and no speculative decoding.
        let e = check(HeadMain::Int8, Some("none"), false)
            .unwrap_err()
            .to_string();
        assert!(e.contains("speculative"), "{e}");
        check(HeadMain::Int8, Some(" none "), true).unwrap();
    }

    #[test]
    fn tp4_head_sizes() {
        // DeepSeek-V4.1-Flash: vocab 129,280 / 4 = 32,320 rows of 5,120 (CP-3:95: 157.8 + 2.5 MiB).
        let (f16, codes, scales) = head_bytes(129_280 / 4, 5_120);
        let mib = |b: usize| b as f64 / f64::from(1 << 20);
        assert_eq!(f16, 330_956_800);
        assert_eq!(codes, 165_478_400);
        assert_eq!(scales, 2_585_600);
        assert!((mib(f16) - 315.62).abs() < 0.01);
        assert!((mib(codes) - 157.81).abs() < 0.01);
        assert!((mib(scales) - 2.47).abs() < 0.01);
        // Saved per card before page rounding: 155.3 MiB (the FP16 shard minus codes and scales).
        assert!((mib(f16 - codes - scales) - 155.34).abs() < 0.01);
    }
}
