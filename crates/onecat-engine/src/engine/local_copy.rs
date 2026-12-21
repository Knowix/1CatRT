// SPDX-License-Identifier: Apache-2.0
// 1CatRT — engine side of the local-KV-copy decode graphs (`onecat_models::LocalCopyGraphs`).
//
// A runner with such graphs gets, right after each decode graph, a second capture of the same bucket under
// `LOCAL_COPY_GRAPH_BASE | bucket`, and names per step which of the two is launched. For every other runner
// (`local_copy() == None`, the default) each function here does exactly what the engine did before.

use std::sync::Barrier;

use anyhow::{Result, ensure};
use onecat_models::{LOCAL_COPY_GRAPH_BASE, ModelRunner};
use onecat_ops::{Comm, GraphCache, OnecatStream};

use super::rank_worker_init::{ActiveRankState, RankCtx, capture_decode_bucket_lockstep};

/// Graph-cache key of the capture that is running.
pub(super) fn capture_key(runner: &mut dyn ModelRunner, bucket: usize) -> u64 {
    let copy = runner.local_copy().is_some_and(|lc| lc.capturing());
    (if copy {
        LOCAL_COPY_GRAPH_BASE | bucket
    } else {
        bucket
    }) as u64
}

/// Runs the capture of a twin once every rank is here. Each rank has just read the abort flag for the base graph; without
/// this barrier a twin that fails at once on a fast rank sets the flag before a slow rank has read it, the slow rank skips
/// its twin, and the others wait forever.
pub(super) fn twin_in_lockstep<T>(barrier: &Barrier, capture: impl FnOnce() -> T) -> T {
    barrier.wait();
    capture()
}

/// Called when the decode graph of `bucket` is captured on every rank: captures its local-copy twin in the
/// same lockstep. A bucket counts as captured only with both graphs, on every rank.
pub(super) fn capture_copy_graph(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    strict_fail: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let Some(lc) = runner.local_copy().filter(|lc| !lc.capturing()) else {
        return Ok(true);
    };
    lc.set_capturing(true);
    let res = twin_in_lockstep(&ctx.graph_barrier, || {
        capture_decode_bucket_lockstep(ctx, runner, graph_cache, bucket, strict_fail, stream)
    });
    if let Some(lc) = runner.local_copy() {
        lc.set_capturing(false);
    }
    res
}

/// Launches the decode graph of the step just prepared.
pub(super) fn launch_decode_graph(
    comm: Option<&Comm>,
    st: &mut ActiveRankState,
    bucket: usize,
    stream: OnecatStream,
) -> Result<()> {
    let key = match st.runner.local_copy() {
        Some(lc) => lc.launch_key(comm, bucket, stream)?,
        None => bucket,
    };
    ensure!(
        key == bucket || st.graph_cache.has(key as u64),
        "local-copy graph {key:#x} was not captured"
    );
    st.graph_cache.launch(key as u64, stream)?;
    Ok(())
}
