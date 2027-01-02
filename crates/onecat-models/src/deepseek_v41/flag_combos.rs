// SPDX-License-Identifier: Apache-2.0
// 1CatRT — start-up check of opt-in switches that come from different branches and were never used together.
//
// Only pairs that no other check covers are listed. Pairs that work together, or that a switch refuses or
// ignores by itself (drafting with LOCALCOPY or LONG_GRAPHS, LOCALCOPY with NODCP), are not repeated here.

use anyhow::{Result, bail};

/// `(switch A, switch B, reason)`.
const REFUSED: [(&str, &str, &str); 21] = [
    (
        "ONECAT_DSV41_ENGRAM_AHEAD",
        "ONECAT_DSV41_ENGRAM_FULL",
        "with the full path there is no gather to start ahead",
    ),
    (
        "ONECAT_DSV41_ENGRAM_AHEAD",
        "ONECAT_DSV41_ROW_OWNED",
        "the row-owned residual gates only its own rows, from the gather inside the layer",
    ),
    (
        "ONECAT_DSV41_ENGRAM_AHEAD",
        "ONECAT_DSV41_ENGRAM_DUMP_DIR",
        "the dump reads the gather inside the layer",
    ),
    (
        "ONECAT_HOST_REDUCE",
        "ONECAT_PREFILL_COMM",
        "both replace the flat all-reduce of prefill-sized calls; the pair path would take them first",
    ),
    (
        "ONECAT_FLAT_ONCE",
        "ONECAT_PREFILL_COMM",
        "the pair prefill path and the write-once flat path were never checked together on one communicator",
    ),
    (
        "ONECAT_DSV41_ROW_OWNED",
        "ONECAT_PREFILL_COMM",
        "the row-owned residual sums through the flat stage buffers only",
    ),
    (
        "ONECAT_DSV41_ROW_OWNED",
        "ONECAT_DSV41_PROBE_DIR",
        ROW_OWNED_DUMP,
    ),
    (
        "ONECAT_DSV41_ROW_OWNED",
        "ONECAT_DSV41_MOE_DUMP_DIR",
        ROW_OWNED_DUMP,
    ),
    (
        "ONECAT_DSV41_ROW_OWNED",
        "ONECAT_DSV41_ENGRAM_DUMP_DIR",
        ROW_OWNED_DUMP,
    ),
    ("ONECAT_DSV41_MOE_AR16", "ONECAT_DSV41_ROW_OWNED", AR16_ROWS),
    ("ONECAT_DSV41_MOE_AR16", "ONECAT_DSV41_ROW_TAIL", AR16_ROWS),
    (
        "ONECAT_DSV41_MOE_AR16",
        "ONECAT_PREFILL_COMM",
        "the pair prefill path (on hold) was never run with the FP16 MoE sum of this port",
    ),
    (MICROBATCH, "ONECAT_DSV41_ROW_OWNED", HALVES_SPLIT),
    (MICROBATCH, "ONECAT_DSV41_ROW_TAIL", HALVES_SPLIT),
    (MICROBATCH, "ONECAT_DSV41_ENGRAM_FULL", HALVES_SPLIT),
    (MICROBATCH, "ONECAT_DSV41_PROBE_DIR", HALVES_DUMP),
    (MICROBATCH, "ONECAT_DSV41_MOE_DUMP_DIR", HALVES_DUMP),
    (MICROBATCH, "ONECAT_DSV41_ENGRAM_DUMP_DIR", HALVES_DUMP),
    (MICROBATCH, "ONECAT_DSV41_TOPK_DUMP_DIR", HALVES_DUMP),
    (MICROBATCH, "ONECAT_DSV41_ROUTE_LOG_DIR", HALVES_DUMP),
    (MICROBATCH, "ONECAT_DSV41_MOE_AR16_SATLOG", HALVES_DUMP),
];
const MICROBATCH: &str = super::microbatch::ENV_MICROBATCH;
const HALVES_SPLIT: &str =
    "both change which rows a launch or an all-reduce of a prompt step takes; never built together";
const HALVES_DUMP: &str = "the diagnostic reads whole prompt steps; with halves it would miss them";
const AR16_ROWS: &str = "the row-owned residual replaces the MoE all-reduce by an FP32 reduce-scatter of rows, so the FP16 \
     MoE sum would silently not run; the two were never built or measured together";
const ROW_OWNED_DUMP: &str = "the dump reads residual rows that this rank no longer computes";

/// `(switch, reason)`: refused together with parking of idle conversations (`--hicache-gb` above 0, `HICACHE_GB` of the
/// launcher).
const REFUSED_WITH_PARKING: [(&str, &str); 1] = [(
    "ONECAT_DSV41_LOCALCOPY",
    "a parked chat comes back under block ids that a local copy may still hold for another chat; the notice that drops \
     such copies was never tested on the cards (auditor's rule CP-29)",
)];

fn is_on(v: Option<String>) -> bool {
    !matches!(v.as_deref().map(str::trim), None | Some("" | "0" | "off"))
}

/// `hicache_gb`: the host RAM budget for parked conversations, 0 = parking off.
pub(super) fn check(hicache_gb: f32, var: impl Fn(&str) -> Option<String>) -> Result<()> {
    // CP-54 F-61-3: a value the scheduler does not know stops the load instead of running as unset.
    super::prompt_skip::parse_prompt_skip_marks(var("ONECAT_DSV41_PROMPT_SKIP_MARKS").as_deref())
        .map_err(anyhow::Error::msg)?;
    for (a, b, why) in REFUSED {
        if is_on(var(a)) && is_on(var(b)) {
            bail!("{a} and {b} cannot both be on: {why}");
        }
    }
    for (a, why) in REFUSED_WITH_PARKING {
        if hicache_gb > 0.0 && is_on(var(a)) {
            bail!("{a} and --hicache-gb {hicache_gb} cannot both be on: {why}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_only_the_listed_pairs_when_both_are_on() {
        let env = |set: &[(&str, &str)], k: &str| {
            let hit = set.iter().find(|(n, _)| *n == k);
            hit.map(|(_, v)| (*v).to_string())
        };
        for (a, b, _) in REFUSED {
            assert!(check(0.0, |k| env(&[(a, "1"), (b, "pair")], k)).is_err());
            for off in ["", "0", "off"] {
                assert!(check(0.0, |k| env(&[(a, "1"), (b, off)], k)).is_ok());
                assert!(check(0.0, |k| env(&[(a, off), (b, "1")], k)).is_ok());
            }
            assert!(check(0.0, |k| env(&[(a, "1")], k)).is_ok());
        }
        assert!(check(0.0, |_| None).is_ok());
    }

    #[test]
    fn refuses_an_unknown_marks_value_and_accepts_the_known_ones() {
        let marks = |v: &'static str| {
            move |k: &str| (k == "ONECAT_DSV41_PROMPT_SKIP_MARKS").then(|| v.to_string())
        };
        for ok in ["", "0", "keep", "turns", "all", " turns "] {
            assert!(check(0.0, marks(ok)).is_ok(), "{ok:?}");
        }
        for bad in ["1", "on", "Turns", "turn", "all,turns", "restored"] {
            let err = check(0.0, marks(bad)).unwrap_err().to_string();
            assert!(
                err.contains("ONECAT_DSV41_PROMPT_SKIP_MARKS"),
                "{bad:?}: {err}"
            );
        }
    }

    #[test]
    fn refuses_parking_with_local_copies() {
        for (a, _) in REFUSED_WITH_PARKING {
            let on = |k: &str| (k == a).then(|| "1".to_string());
            let off = |k: &str| (k == a).then(|| "0".to_string());
            let err = check(8.0, on).unwrap_err().to_string();
            assert!(err.contains(a) && err.contains("--hicache-gb 8"), "{err}");
            assert!(check(0.0, on).is_ok(), "copies alone");
            assert!(
                check(8.0, off).is_ok() && check(8.0, |_| None).is_ok(),
                "parking alone"
            );
        }
    }
}
