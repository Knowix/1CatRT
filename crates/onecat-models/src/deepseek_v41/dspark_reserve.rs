// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/spec-graphs — VRAM reserve of the DSpark drafter at KV sizing.
//
// The drafter loads at the end of init (`spec_load_drafter`: it needs the finished rank: lm_head
// shard, embedding, workspaces), after the prefix rings and the KV pool took
// `free - ONECAT_DSV41_KV_HEADROOM_MIB`. Without a reserve its ~0.86 GiB/rank comes out of the
// headroom, so the headroom had to grow by the same amount (2,944 MiB in the dspark-gpu run list).
// `init.rs` now sizes rings and KV with `headroom + reserve`, where the reserve is the drafter's
// planned bytes on this rank (`plan_mtp_rank`, headers only) + the `install_dspark` buffers + slack:
// the same order as loading it first, and the headroom keeps its meaning (2,048 MiB for M3).
// After the load, `spec_load_drafter_reserved` logs reserved vs measured.

use std::path::Path;

use anyhow::{Context, Result};
use onecat_exl3::mtp::{MainProjSplit, plan_mtp_rank};
use onecat_ops::{Session, device_query};
use tracing::{info, warn};

use super::DeepseekV41Rank;
use super::spec::{SpecConfig, SpecMode};
use super::types::{
    DSPARK_AUX_MAX_TOKS, DSPARK_BLOCK_SIZE, DSPARK_MAX_DRAFT_BATCH, DSPARK_META_I32_LEN,
    DSPARK_NUM_LAYERS, DSPARK_RING_LEN,
};
use super::vram_fit::{MARKOV_EMBED, markov_host_on};

/// Allocation slack over the planned bytes (allocator rounding of ~110 raw tensors and the dense
/// store; the spec memory plan's S margin).
pub const DSPARK_RESERVE_SLACK_BYTES: u64 = 32 << 20;

/// Device bytes `install_dspark` allocates around the weights (ctx rings, aux, draft scratch,
/// Col main_proj scratch); `total_slots` = `dummy_state_slot + 1`.
pub fn dspark_scratch_bytes(total_slots: usize, hidden: usize, tp: usize) -> u64 {
    let tp = tp.max(1);
    let max_dt = DSPARK_MAX_DRAFT_BATCH * DSPARK_BLOCK_SIZE;
    let rings = DSPARK_NUM_LAYERS * total_slots * DSPARK_RING_LEN as usize * 512 * 2;
    // d_aux_cat + d_aux_src_idx + d_ctx_slots + d_ctx_positions.
    let aux = DSPARK_AUX_MAX_TOKS * (3 * hidden * 2 + 3 * 4);
    let draft = DSPARK_META_I32_LEN * 4
        + max_dt * 512 * 2
        + DSPARK_MAX_DRAFT_BATCH * 2 * 4 * (1 + tp)
        + 16 * 1024
        + max_dt * 4;
    let col = if tp > 1 {
        DSPARK_AUX_MAX_TOKS * (hidden / tp) * 2
    } else {
        0
    };
    (rings + aux + draft + col) as u64
}

/// The KV-sizing reserve of one rank (all zero unless `ONECAT_DSV41_SPEC=dspark`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsparkReserve {
    pub weights: u64,
    pub scratch: u64,
    pub slack: u64,
}

impl DsparkReserve {
    pub fn total(&self) -> u64 {
        self.weights + self.scratch + self.slack
    }

    pub fn from_parts(weights: u64, scratch: u64) -> Self {
        Self {
            weights,
            scratch,
            slack: DSPARK_RESERVE_SLACK_BYTES,
        }
    }
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// Reserve for the dspark drafter of rank `rank` (planned from the EXL3 headers in
/// `ONECAT_EXL3_DIR`; nothing is loaded here).
pub(super) fn dspark_kv_reserve(
    rank: usize,
    tp: usize,
    hidden: usize,
    total_slots: usize,
) -> Result<DsparkReserve> {
    if SpecConfig::from_env()?.mode != SpecMode::Dspark {
        return Ok(DsparkReserve::default());
    }
    let tp = tp.max(1);
    let Some(dir) = std::env::var_os("ONECAT_EXL3_DIR").filter(|v| !v.is_empty()) else {
        // The drafter load fails later with the same message; reserve nothing until then.
        warn!(
            rank,
            "DSpark reserve: ONECAT_EXL3_DIR unset; no drafter reserve"
        );
        return Ok(DsparkReserve::default());
    };
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&dir))?;
    let split = if tp > 1 {
        MainProjSplit::Col
    } else {
        MainProjSplit::Replicated
    };
    let plan = plan_mtp_rank(&st, tp, rank % tp, split).context("DSpark reserve: load plan")?;
    // `ONECAT_DSV41_SPEC_MARKOV_HOST=1`: the Markov table goes to host RAM (vram_fit.rs).
    let host: u64 = if markov_host_on()? {
        let jobs = plan.raw_jobs.iter();
        jobs.filter(|j| j.canonical == MARKOV_EMBED)
            .map(|j| j.device_bytes)
            .sum()
    } else {
        0
    };
    let r = DsparkReserve::from_parts(
        plan.bytes.total() - host,
        dspark_scratch_bytes(total_slots, hidden, tp),
    );
    info!(
        rank,
        weights_mib = mib(r.weights),
        scratch_mib = mib(r.scratch),
        slack_mib = mib(r.slack),
        reserve_mib = mib(r.total()),
        "DSpark drafter reserve taken out of the KV/ring budget (it loads after KV sizing)"
    );
    Ok(r)
}

impl DeepseekV41Rank {
    /// `spec_load_drafter` with the free-VRAM drop measured against the reserve.
    pub(super) fn spec_load_drafter_reserved(
        &mut self,
        sess: &Session,
        reserve: DsparkReserve,
    ) -> Result<()> {
        let before = device_query(sess.device_id())?.free_vram_bytes;
        self.spec_load_drafter(sess)?;
        if let Some(lend) = self.lend.as_mut() {
            lend.finish_load(sess, self.rank)?;
        }
        if reserve.total() > 0 {
            let after = device_query(sess.device_id())?.free_vram_bytes;
            let used = before.saturating_sub(after);
            info!(
                rank = self.rank,
                reserved_mib = mib(reserve.total()),
                used_mib = mib(used),
                free_after_mib = mib(after),
                over_reserve = used > reserve.total(),
                "DSpark drafter VRAM: reserved vs measured (free drop over the load)"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_matches_install_dspark() {
        // TP4, hidden 4096, 1 active slot + dummy: rings 3 x 2 x 256 x 1 KiB, aux 512 rows x 24 KiB
        // + 6 KiB indices, Col scratch 512 x 1024 x 2.
        let b = dspark_scratch_bytes(2, 4096, 4);
        let rings = 3 * 2 * 256 * 1024;
        let aux = 512 * (3 * 4096 * 2 + 12);
        let draft = 208 * 4 + 80 * 1024 + 16 * 8 * 5 + 16 * 1024 + 80 * 4;
        let col = 512 * 1024 * 2;
        assert_eq!(b, (rings + aux + draft + col) as u64);
        assert!(mib(b) < 16.0, "{} MiB", mib(b));
        // TP1 has no Col scratch.
        assert_eq!(
            dspark_scratch_bytes(2, 4096, 1) + (col + 16 * 8 * 3) as u64,
            b
        );
    }

    #[test]
    fn reserve_adds_slack() {
        let r = DsparkReserve::from_parts(900 << 20, 14 << 20);
        assert_eq!(r.total(), (900 + 14 + 32) << 20);
        assert_eq!(DsparkReserve::default().total(), 0);
    }
}
