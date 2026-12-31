// SPDX-License-Identifier: Apache-2.0
// 1CatRT — start-up check of opt-in switches that come from different branches and were never used together.
//
// Only pairs that no other check covers are listed. Pairs that work together, or that a switch refuses or
// ignores by itself (drafting with LOCALCOPY or LONG_GRAPHS, LOCALCOPY with NODCP), are not repeated here.

use anyhow::{Result, bail};

/// `(switch A, switch B, reason)`.
const REFUSED: [(&str, &str, &str); 5] = [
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
];
const ROW_OWNED_DUMP: &str = "the dump reads residual rows that this rank no longer computes";

fn is_on(v: Option<String>) -> bool {
    !matches!(v.as_deref().map(str::trim), None | Some("" | "0" | "off"))
}

pub(super) fn check(var: impl Fn(&str) -> Option<String>) -> Result<()> {
    for (a, b, why) in REFUSED {
        if is_on(var(a)) && is_on(var(b)) {
            bail!("{a} and {b} cannot both be on: {why}");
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
            assert!(check(|k| env(&[(a, "1"), (b, "pair")], k)).is_err());
            for off in ["", "0", "off"] {
                assert!(check(|k| env(&[(a, "1"), (b, off)], k)).is_ok());
                assert!(check(|k| env(&[(a, off), (b, "1")], k)).is_ok());
            }
            assert!(check(|k| env(&[(a, "1")], k)).is_ok());
        }
        assert!(check(|_| None).is_ok());
    }
}
