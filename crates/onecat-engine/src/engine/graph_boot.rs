// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22: decode graphs captured at load, and two opt-in changes for more than four rows (both default off).
//
// `ONECAT_LONG_GRAPH_FAIL_SOFT=1`: a failed capture of a LONG decode graph (above 16,384 tokens) leaves the shared
// abort flag set, which also blocks every later capture of the short set: 5 to 8 short chats then stay eager. With the
// switch the long set is given up as a whole (its steps run eager, as after any failed capture) and the flag is cleared
// in lockstep, so the short set goes on. A failed SHORT capture still blocks everything, as before.
//
// `ONECAT_GRAPH_BOOT_ROWS=N` (5..=64): row counts above 4 are captured on first use, which makes that step slow. With the
// switch they are captured at load, up to N rows, short set and long set, AFTER the graphs captured at load today, so a
// failure there costs none of those.
//
// `ONECAT_VRAM_FLOOR_MIB=N`: after all captures of the load, each rank must still have N MiB of free VRAM, else the
// engine does not start. Meant for a KV pool sized close to the end of the card: better no start than a failed
// allocation while several chats are open. Together with `ONECAT_GRAPH_BOOT_ROWS` no graph is left for later.
//
// Always on: every rank reads the shared abort flag before any rank may start the next capture (`Lockstep::meet`).
// Without that a capture that fails at once could be seen by a slower rank one step too early; the ranks then waited at
// different barriers for ever. Cost: host barriers on capture paths only, none in a step whose graph is there.

use std::collections::HashSet;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Result, bail};
use onecat_models::blocks::GraphBucketPolicy;
use onecat_models::{
    GraphKvLimits, MAX_MID_TIERS, ModelRunner, boot_graph_keys_tiers, is_long_graph_key,
    long_keys_of,
};
use onecat_ops::{GraphCache, OnecatStream};
use onecat_plan::is_exact_rows_bucket;
use tracing::{info, warn};

use super::rank_worker_init::{ActiveRankState, RankCtx, capture_decode_bucket_lockstep};

const ENV_FAIL_SOFT: &str = "ONECAT_LONG_GRAPH_FAIL_SOFT";
const ENV_BOOT_ROWS: &str = "ONECAT_GRAPH_BOOT_ROWS";
const ENV_VRAM_FLOOR: &str = "ONECAT_VRAM_FLOOR_MIB";

/// Both switches of one load.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct GraphBootOpts {
    pub(super) long_fail_soft: bool,
    /// Largest row count captured at load; 0 = 1, 2 and 4 only.
    pub(super) boot_rows: usize,
}

impl GraphBootOpts {
    /// Unset, empty, `0` or `off` = off; any other unknown value is refused.
    pub(super) fn parse(soft: Option<&str>, rows: Option<&str>) -> Result<Self> {
        let long_fail_soft = match soft.map(str::trim) {
            None | Some("" | "0" | "off") => false,
            Some("1" | "on") => true,
            Some(x) => bail!("{ENV_FAIL_SOFT}={x}: expected 0/off or 1/on"),
        };
        let boot_rows = match rows.map(str::trim) {
            None | Some("" | "0" | "off") => 0,
            Some(x) => match x.parse::<usize>() {
                Ok(n @ 5..=64) => n,
                _ => bail!("{ENV_BOOT_ROWS}={x}: expected 0/off or 5..=64"),
            },
        };
        Ok(Self {
            long_fail_soft,
            boot_rows,
        })
    }

    fn from_env() -> Result<Self> {
        let var = |k: &str| std::env::var(k).ok();
        Self::parse(var(ENV_FAIL_SOFT).as_deref(), var(ENV_BOOT_ROWS).as_deref())
    }
}

/// Refuses a start that leaves less free VRAM than the floor; unset, empty, `0` or `off` = no floor.
fn vram_floor(var: Option<&str>, rank: usize, free_bytes: u64) -> Result<()> {
    let floor = match var.map(str::trim) {
        None | Some("" | "0" | "off") => return Ok(()),
        Some(x) => match x.parse::<u64>() {
            Ok(n @ 1..=32_768) => n,
            _ => bail!("{ENV_VRAM_FLOOR}={x}: expected 0/off or MiB up to 32768"),
        },
    };
    let free = free_bytes >> 20;
    if free < floor {
        bail!(
            "{ENV_VRAM_FLOOR}={floor}: rank {rank} has {free} MiB of free VRAM after the load; raise the KV headroom"
        );
    }
    info!(
        rank,
        free_mib = free,
        floor_mib = floor,
        "free VRAM after the load is above the floor"
    );
    Ok(())
}

/// Called by each rank after its last capture, when no barrier of the load is left.
pub(super) fn check_vram_floor(rank: usize, free_bytes: u64) -> Result<()> {
    vram_floor(
        std::env::var(ENV_VRAM_FLOOR).ok().as_deref(),
        rank,
        free_bytes,
    )
}

/// Decode-graph keys captured at load, in order: rows 1, 2, 4 (short set, then long set), then the sizes added with
/// `ONECAT_GRAPH_EXACT_ROWS` and, with `boot_rows`, the larger default sizes (short set, then long set).
fn boot_keys(
    graph_buckets: &[usize],
    max_batch: usize,
    long_kv: i32,
    boot_rows: usize,
) -> Vec<usize> {
    let limits = GraphKvLimits {
        short: 0,
        long: long_kv,
        mid: [0; MAX_MID_TIERS],
        spec_long: 0,
    };
    boot_keys_tiers(graph_buckets, max_batch, limits, boot_rows)
}

/// `boot_keys` with W28's mid long sets of `limits` (`ONECAT_DSV41_LONG_GRAPH_LENS`): each group of row counts
/// gets its short set, its long set, then one set per mid tier. Without mid tiers: `boot_keys`.
fn boot_keys_tiers(
    graph_buckets: &[usize],
    max_batch: usize,
    limits: GraphKvLimits,
    boot_rows: usize,
) -> Vec<usize> {
    let eager =
        GraphBucketPolicy::priority_eager_with_lazy(max_batch).select_eager_buckets(graph_buckets);
    let more = graph_buckets
        .iter()
        .copied()
        .filter(|&b| {
            !eager.contains(&b) && b <= max_batch && (b <= boot_rows || is_exact_rows_bucket(b))
        })
        .collect();
    let mut keys = boot_graph_keys_tiers(eager, limits);
    keys.extend(boot_graph_keys_tiers(more, limits));
    keys
}

/// What the load captured.
#[derive(Debug, Default)]
pub(super) struct BootGraphs {
    /// Row counts of the short set, for the load report.
    pub(super) short: Vec<usize>,
    pub(super) captured: HashSet<usize>,
    pub(super) failed: HashSet<usize>,
    pub(super) long_fail_soft: bool,
}

/// What one rank needs to keep the capture decisions of all ranks the same.
struct Lockstep<'a> {
    rank: usize,
    barrier: &'a Barrier,
    abort: &'a AtomicBool,
    graph_buckets: &'a [usize],
    soft: bool,
}

impl<'a> Lockstep<'a> {
    fn new(ctx: &'a RankCtx, soft: bool) -> Self {
        Self {
            rank: ctx.rank,
            barrier: &ctx.graph_barrier,
            abort: &ctx.graph_abort,
            graph_buckets: &ctx.plan.graph_buckets,
            soft,
        }
    }

    /// No rank goes on before all are here, so none can change the abort flag while another one still has to read it.
    fn meet(&self) {
        self.barrier.wait();
    }

    /// Books a failed capture of `key`. Every rank calls it after the same failed capture (the capture returns
    /// `false` on all ranks or on none). Returns `true` when the short set may go on.
    fn note_failed(&self, key: usize, failed: &mut HashSet<usize>) -> bool {
        failed.insert(key);
        if !(self.soft && is_long_graph_key(key)) {
            return false;
        }
        failed.extend(self.graph_buckets.iter().flat_map(|&b| long_keys_of(b)));
        if self.rank == 0 {
            self.abort.store(false, Ordering::Release);
        }
        self.barrier.wait();
        warn!(
            rank = self.rank,
            key,
            "long decode graphs given up after a failed capture; short set goes on ({ENV_FAIL_SOFT})"
        );
        true
    }

    /// The capture loop at load; `capture` returns `Ok(false)` on every rank when any rank failed.
    fn at_load(
        &self,
        keys: Vec<usize>,
        mut capture: impl FnMut(usize) -> Result<bool>,
    ) -> Result<BootGraphs> {
        let mut out = BootGraphs {
            long_fail_soft: self.soft,
            ..BootGraphs::default()
        };
        for key in keys {
            if out.failed.contains(&key) {
                continue;
            }
            let ok = capture(key)?;
            self.meet();
            if ok {
                out.short.extend((!is_long_graph_key(key)).then_some(key));
                out.captured.insert(key);
            } else if !self.note_failed(key, &mut out.failed) {
                break;
            }
        }
        Ok(out)
    }

    /// Captures `key` before a step if it is still missing and no capture is blocked.
    fn first_use(
        &self,
        key: usize,
        captured: &mut HashSet<usize>,
        failed: &mut HashSet<usize>,
        capture: impl FnOnce() -> Result<bool>,
    ) -> Result<()> {
        if captured.contains(&key) || failed.contains(&key) {
            return Ok(());
        }
        let blocked = self.abort.load(Ordering::Acquire);
        self.meet();
        if blocked {
            // The flag stays set after a failed capture, so this key is given up here: later steps with it do not
            // come back to the barrier.
            failed.insert(key);
            return Ok(());
        }
        let ok = capture()?;
        self.meet();
        if ok {
            captured.insert(key);
        } else {
            self.note_failed(key, failed);
        }
        Ok(())
    }
}

/// Captures the decode graphs of this load on every rank in lockstep.
pub(super) fn capture_boot_graphs(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    max_batch: usize,
    stream: OnecatStream,
) -> Result<BootGraphs> {
    let opts = GraphBootOpts::from_env()?;
    if !ctx.plan.enable_cudagraph {
        return Ok(BootGraphs::default());
    }
    let buckets = &ctx.plan.graph_buckets;
    let keys = boot_keys_tiers(
        buckets,
        max_batch,
        GraphKvLimits::of(&*runner),
        opts.boot_rows,
    );
    if opts != GraphBootOpts::default() {
        info!(
            rank = ctx.rank,
            ?opts,
            ?keys,
            "decode graphs captured at load, opt-in rules"
        );
    }
    Lockstep::new(ctx, opts.long_fail_soft).at_load(keys, |key| {
        capture_decode_bucket_lockstep(
            ctx,
            runner,
            graph_cache,
            key,
            ctx.config.strict_plan,
            stream,
        )
    })
}

/// Captures the decode graph `key` of this step if it is still missing, on every rank in lockstep.
pub(super) fn capture_on_first_use(
    ctx: &RankCtx,
    st: &mut ActiveRankState,
    key: usize,
    stream: OnecatStream,
) -> Result<()> {
    let (runner, cache) = (&mut st.runner, &st.graph_cache);
    Lockstep::new(ctx, st.long_fail_soft).first_use(
        key,
        &mut st.captured_decode_buckets,
        &mut st.failed_decode_buckets,
        || capture_decode_bucket_lockstep(ctx, runner.as_mut(), cache, key, false, stream),
    )
}

#[cfg(test)]
#[path = "graph_boot_tests.rs"]
mod tests;
