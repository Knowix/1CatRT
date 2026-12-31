// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-prefill-share — how many prompt rows the prefill local KV holds, for the scheduler.

use onecat_plan::Dsv41KvFormat;

use super::localkv_plan::{
    LOCALKV_DEFAULT_MIB, LOCALKV_ENV, LOCALKV_MIB_ENV, shadow_cap_blocks, shadow_slot_bytes,
};
use super::types::{dsv41_compress_ratio, dsv41_is_kv_source};

/// Prompt rows one prefill can keep in the shadow (`ONECAT_PREFILL_LOCALKV=1`, `_MIB`), 0 = lever off. For the
/// scheduler, which only orders prompts by it; the plan of each step stays with `plan_step`.
pub fn prefill_localkv_rows(block_size: usize) -> usize {
    if !std::env::var(LOCALKV_ENV).is_ok_and(|v| v.trim() == "1") {
        return 0;
    }
    let mib = std::env::var(LOCALKV_MIB_ENV).ok();
    let mib = mib.map_or(Some(LOCALKV_DEFAULT_MIB), |v| v.trim().parse().ok());
    // The planner has already refused a bad switch value; this only orders prompts.
    let fmt = Dsv41KvFormat::from_env().unwrap_or_default();
    localkv_rows(mib.unwrap_or(0), block_size, fmt)
}

/// Rows of a prompt with evenly spread owners that fit in `mib` (`localkv_cap_tokens_balanced` in the log).
pub(super) fn localkv_rows(mib: usize, block_size: usize, fmt: Dsv41KvFormat) -> usize {
    let sources = (0..40).filter(|&l| dsv41_is_kv_source(l));
    let ratios: Vec<i32> = sources.map(dsv41_compress_ratio).collect();
    shadow_cap_blocks(mib, shadow_slot_bytes(&ratios, block_size as i32, fmt)) * 4 / 3 * block_size
}
