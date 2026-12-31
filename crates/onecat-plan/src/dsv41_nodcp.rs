// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W18 opt-in switch: DeepSeek-V4.1 at TP > 1 without decode context parallelism (DCP).
//
// `ONECAT_DSV41_NODCP=1` resolves the plan with `dcp_size = 1` for DeepSeek-V4.1 (as if its config.json
// said `"dcp_enabled": false`). Attention is then split by heads only (16 per rank at TP4), and every
// rank holds the whole compressed KV and index-key cache (replicated, 4x the per-rank KV bytes at TP4)
// and the whole indexer (all 32 heads), so the per-layer DCP collectives (Q all_gather, O+LSE
// all_to_all, indexer Q/W and top-k pair all_gathers, layer-20 candidate all_gather) are not issued.
// The model side (`deepseek_v41`) refuses to load at TP > 1 with DCP 1 unless the indexer weights are
// whole on every rank. Default off: every existing configuration resolves exactly as before.

/// Environment switch (off unless the trimmed value is exactly `1`).
pub const DSV41_NODCP_ENV: &str = "ONECAT_DSV41_NODCP";

/// `"1"` (after trimming) turns the switch on; anything else, or unset, leaves it off.
pub fn parse_nodcp(v: Option<&str>) -> bool {
    v.is_some_and(|s| s.trim() == "1")
}

/// Reads [`DSV41_NODCP_ENV`] from the process environment.
pub fn nodcp_from_env() -> bool {
    parse_nodcp(std::env::var(DSV41_NODCP_ENV).ok().as_deref())
}

/// `dcp_enabled` after the switch: forced off for DeepSeek-V4.1 when requested, unchanged otherwise
/// (other families never read the switch).
pub fn resolve_dcp_enabled(is_dsv41: bool, config_dcp_enabled: bool, nodcp: bool) -> bool {
    if is_dsv41 && nodcp {
        false
    } else {
        config_dcp_enabled
    }
}

/// True when a DeepSeek-V4.1 rank must hold the whole indexer and the whole KV (TP > 1, DCP 1).
pub fn needs_replicated_attention_state(tp_size: usize, dcp_size: usize) -> bool {
    tp_size > 1 && dcp_size.max(1) == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_is_strict() {
        assert!(parse_nodcp(Some("1")));
        assert!(parse_nodcp(Some(" 1\n")));
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("true"),
            Some("on"),
            Some("11"),
            Some("yes"),
        ] {
            assert!(!parse_nodcp(v), "{v:?}");
        }
    }

    #[test]
    fn only_dsv41_is_forced_off() {
        assert!(!resolve_dcp_enabled(true, true, true));
        assert!(resolve_dcp_enabled(true, true, false));
        assert!(!resolve_dcp_enabled(true, false, false));
        // Other families keep their config value whatever the switch says.
        assert!(resolve_dcp_enabled(false, true, true));
        assert!(!resolve_dcp_enabled(false, false, true));
    }

    #[test]
    fn replication_needed_only_without_dcp_at_tp_gt_1() {
        assert!(needs_replicated_attention_state(4, 1));
        assert!(needs_replicated_attention_state(2, 0));
        assert!(!needs_replicated_attention_state(4, 4));
        assert!(!needs_replicated_attention_state(1, 1));
    }
}
