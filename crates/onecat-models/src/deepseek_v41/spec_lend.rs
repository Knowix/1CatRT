// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — the drafter's memory as a loan to the KV pool (W29, off by default).
//
// `ONECAT_DSV41_SPEC_LEND` (needs `ONECAT_DSV41_SPEC=dspark`, `ONECAT_DSV41_SPEC_SOLO=lean`, no DCP, one stage):
//   unset / `0` / `off`  today's behaviour: the drafter has a fixed reserve, nothing here runs.
//   `on`                 = `keep:1800`.
//   `keep:<s>`           the drafter's weights sit on 2 MiB chunks that also back the tail of every KV tensor
//                        (CUDA VMM, fixed addresses). History used in the last <s> seconds wins over the drafter:
//                        when the pool needs the tail for live chats or for such history, the scheduler takes the
//                        chunks back (drafting stops); it lends them to the drafter again when the tail is clear.
//   `keep:inf`           any history wins over the drafter.
//   `auto`               ski rental: history gives way once the drafting time lost by keeping it equals the time
//                        to read it again (half that for a chat that never came back); fallback keep 300 s.
//   anything else        the load stops.
// Tokens: a load without drafting computes the same tokens with the switch on or off; with drafting, a chat that
// drafts again after a reclaim starts from a stale drafter context (fewer accepted drafts; every draft is still
// verified), as with `SPEC_SOLO=lean`. Design and risks: lab-notes optb/lend-drafter/DESIGN.md.

use anyhow::{Result, bail, ensure};

use crate::drafter_loan::LoanKeep;

pub const ENV_SPEC_LEND: &str = "ONECAT_DSV41_SPEC_LEND";

/// Default keep time of `on` (s): option c of DESIGN.md section 4.
pub const SPEC_LEND_DEFAULT_KEEP_S: u64 = 1800;

/// `auto`: keep time for history the benefit clock can no longer place (s).
pub const SPEC_LEND_AUTO_FALLBACK_S: u64 = 300;

/// The switch when on: how long cached history wins over the drafter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LendMode {
    pub keep: LoanKeep,
}

/// `None` = off. Anything but off / on / keep:<s> / keep:inf / auto is refused.
pub fn parse_spec_lend(v: Option<&str>) -> Result<Option<LendMode>> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(None),
        Some("on") => Ok(Some(LendMode {
            keep: LoanKeep::Secs(SPEC_LEND_DEFAULT_KEEP_S),
        })),
        Some("keep:inf") => Ok(Some(LendMode {
            keep: LoanKeep::Inf,
        })),
        Some("auto") => Ok(Some(LendMode {
            keep: LoanKeep::Auto {
                fallback_s: SPEC_LEND_AUTO_FALLBACK_S,
            },
        })),
        Some(x) => {
            let s = x
                .strip_prefix("keep:")
                .and_then(|n| n.parse::<u64>().ok())
                .filter(|&n| n > 0);
            match s {
                Some(n) => Ok(Some(LendMode {
                    keep: LoanKeep::Secs(n),
                })),
                None => {
                    bail!(
                        "{ENV_SPEC_LEND}={x}: expected off, on, keep:<seconds > 0>, keep:inf or auto"
                    )
                }
            }
        }
    }
}

/// What the switch needs from the rest of the load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LendNeeds {
    pub dspark: bool,
    pub solo_lean: bool,
    pub dcp_size: usize,
    pub pp_size: usize,
}

/// The switch for this load, or the reason it cannot run.
pub fn spec_lend_for(v: Option<&str>, needs: LendNeeds) -> Result<Option<LendMode>> {
    let Some(mode) = parse_spec_lend(v)? else {
        return Ok(None);
    };
    ensure!(
        needs.dspark,
        "{ENV_SPEC_LEND} needs ONECAT_DSV41_SPEC=dspark"
    );
    ensure!(
        needs.solo_lean,
        "{ENV_SPEC_LEND} needs ONECAT_DSV41_SPEC_SOLO=lean (one drafting chat; plain steps of several chats \
         must not touch the drafter)"
    );
    ensure!(
        needs.dcp_size == 1,
        "{ENV_SPEC_LEND} needs the no-DCP pool (dcp_size {})",
        needs.dcp_size
    );
    ensure!(
        needs.pp_size <= 1,
        "{ENV_SPEC_LEND}: single stage only (pp_size {})",
        needs.pp_size
    );
    Ok(Some(mode))
}

/// The switch read from the environment (`init.rs`, before the spec state exists).
pub fn spec_lend_from_env(needs: LendNeeds) -> Result<Option<LendMode>> {
    spec_lend_for(std::env::var(ENV_SPEC_LEND).ok().as_deref(), needs)
}

/// Whether a decode graph captures the drafter-context commit: never with the loan on (the graph may replay while
/// the KV pool holds the drafter's memory), else `base` (W27's rule).
pub fn decode_graph_commits_with_lend(lend_on: bool, base: bool) -> bool {
    !lend_on && base
}

fn round_up(x: usize, g: usize) -> usize {
    x.div_ceil(g) * g
}

/// The layout of one KV tensor under the loan (bytes; all offsets multiples of the granularity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorLend {
    /// Bytes per block.
    pub block_bytes: usize,
    /// Reserved virtual bytes: `(pool_blocks + 1) * block_bytes` (the last block is the dummy) rounded up.
    pub va_bytes: usize,
    /// `[0, head_end)`: always backed (blocks below the lent range, rounded up to a whole chunk; the whole
    /// tensor when `movable` is 0).
    pub head_end: usize,
    /// `[tail_start, va_bytes)`: always backed (holds the dummy block).
    pub tail_start: usize,
    /// Movable chunks `[head_end, tail_start)` (0 when the lent range lies inside the fixed chunks).
    pub movable: usize,
    /// Offset of this tensor's first movable chunk in the drafter region.
    pub region_offset: usize,
}

/// Per-tensor layout of the loan, the drafter region, and the lent block range `[pool_blocks - lent, pool_blocks)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LendPlan {
    pub gran: usize,
    pub pool_blocks: usize,
    pub lent_blocks: usize,
    pub tensors: Vec<TensorLend>,
    /// Bytes of the drafter region (all movable chunks).
    pub region_bytes: usize,
}

impl LendPlan {
    /// Lays out `block_bytes` tensors of `pool_blocks` usable blocks (+1 dummy) so that the movable chunks hold
    /// at least `need_bytes`, lending as few blocks as possible.
    pub fn new(
        block_bytes: &[usize],
        pool_blocks: usize,
        gran: usize,
        need_bytes: usize,
    ) -> Result<Self> {
        ensure!(
            gran > 0 && gran.is_power_of_two(),
            "lend plan: granularity {gran}"
        );
        ensure!(!block_bytes.is_empty(), "lend plan: no KV tensors");
        ensure!(
            block_bytes.iter().all(|&s| s > 0),
            "lend plan: empty block size"
        );
        ensure!(pool_blocks > 1, "lend plan: pool of {pool_blocks} blocks");
        let movable_at =
            |lent: usize| -> usize { Self::layout(block_bytes, pool_blocks, gran, lent).1 };
        let max_lent = pool_blocks - 1;
        ensure!(
            movable_at(max_lent) >= need_bytes,
            "lend plan: the drafter needs {need_bytes} bytes, the whole pool frees only {}",
            movable_at(max_lent)
        );
        // Movable bytes never fall as more blocks are lent: binary search for the fewest.
        let (mut lo, mut hi) = (0usize, max_lent);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if movable_at(mid) >= need_bytes {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let (tensors, region_bytes) = Self::layout(block_bytes, pool_blocks, gran, lo);
        Ok(Self {
            gran,
            pool_blocks,
            lent_blocks: lo,
            tensors,
            region_bytes,
        })
    }

    fn layout(
        block_bytes: &[usize],
        pool: usize,
        gran: usize,
        lent: usize,
    ) -> (Vec<TensorLend>, usize) {
        let mut region = 0usize;
        let mut out = Vec::with_capacity(block_bytes.len());
        for &s in block_bytes {
            let va_bytes = round_up((pool + 1) * s, gran);
            let head_end = round_up((pool - lent) * s, gran);
            let tail_start = (pool * s) / gran * gran;
            let movable = if lent > 0 && head_end < tail_start {
                (tail_start - head_end) / gran
            } else {
                0
            };
            // No movable chunk: the whole tensor is one fixed head.
            let (head_end, tail_start) = if movable == 0 {
                (va_bytes, va_bytes)
            } else {
                (head_end, tail_start)
            };
            out.push(TensorLend {
                block_bytes: s,
                va_bytes,
                head_end,
                tail_start,
                movable,
                region_offset: region,
            });
            region += movable * gran;
        }
        (out, region)
    }

    /// Fixed chunks over all tensors (always backed).
    pub fn fixed_chunks(&self) -> usize {
        self.tensors
            .iter()
            .map(|t| (t.head_end + (t.va_bytes - t.tail_start)) / self.gran)
            .sum()
    }

    pub fn movable_chunks(&self) -> usize {
        self.region_bytes / self.gran
    }

    /// First lent block id.
    pub fn lent_lo(&self) -> usize {
        self.pool_blocks - self.lent_blocks
    }
}

#[cfg(test)]
#[path = "spec_lend_tests.rs"]
mod tests;
