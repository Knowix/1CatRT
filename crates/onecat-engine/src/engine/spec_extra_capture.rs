// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-spec — verify-only CUDA graphs for narrower speculative widths (Track A).
//
// With fixed K (`plan.spec_dynamic == false`, Track A) the engine captures only the `[max_k]`
// tier. A runner whose `spec_capture_widths()` also lists widths `w < max_k` (DeepSeek-V4.1 with
// `ONECAT_DSV41_SPEC_WINDOW`; every other runner lists only `max_k`) gets one more verify graph
// per such width, keyed `spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k)`, right after its
// max-width tier. The runner replays one only when `GraphCache::has` finds it, so every rank must
// hold the same set: a width that fails on any rank (the shared abort flag) fails the whole
// capture, on every rank, with an error. Nothing here runs for runners without extra widths.

use std::sync::atomic::Ordering;

use anyhow::{Result, bail};
use onecat_models::{MTP_VERIFY_GRAPH_BASE, ModelRunner, spec_graph_key};
use onecat_ops::{GraphCache, OnecatStream, stream_sync};

use super::rank_worker_init::{RankCtx, capture_mtp_phase};

/// Widths below `max_k` advertised by the runner (Track A only; Track B captures full tiers).
/// Width 0 (one verify row) is advertised only by the scripted debug rounds of DeepSeek-V4.1.
pub(super) fn extra_verify_widths(
    runner_widths: &[usize],
    max_k: usize,
    dynamic: bool,
) -> Vec<usize> {
    if dynamic {
        return Vec::new();
    }
    let mut w: Vec<usize> = runner_widths
        .iter()
        .copied()
        .filter(|&k| k < max_k)
        .collect();
    w.sort_unstable_by(|a, b| b.cmp(a));
    w.dedup();
    w
}

/// Captures the extra verify widths of `bucket` in TP lockstep (every rank runs every barrier).
pub(super) fn capture_extra_verify_widths(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    max_k: usize,
    stream: OnecatStream,
) -> Result<()> {
    let widths = extra_verify_widths(&runner.spec_capture_widths(), max_k, ctx.plan.spec_dynamic);
    let (sess, comm, bar, abort) = (
        &ctx.sess,
        ctx.comm.as_ref(),
        &ctx.graph_barrier,
        &ctx.mtp_graph_abort,
    );
    for w in widths {
        runner.set_mtp_capture_width(w);
        let res = capture_mtp_phase(
            runner,
            graph_cache,
            bar,
            abort,
            spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k),
            stream,
            |r| {
                r.prepare_mtp_verify_capture(sess, bucket, stream)?;
                r.forward_mtp_verify_prepared(sess, comm, bucket, stream)?;
                stream_sync(stream)?;
                Ok(())
            },
            |r| r.forward_mtp_verify_prepared(sess, comm, bucket, stream),
        );
        runner.set_mtp_capture_width(max_k);
        let aborted = abort.load(Ordering::Acquire);
        bar.wait();
        if ctx.rank == 0 {
            abort.store(false, Ordering::Release);
        }
        bar.wait();
        if let Err(e) = res {
            bail!(
                "extra verify graph B={bucket} w={w} (max K {max_k}) failed on rank {}: {e}",
                ctx.rank
            );
        }
        if aborted {
            bail!(
                "extra verify graph B={bucket} w={w} (max K {max_k}) failed on a peer rank (rank {})",
                ctx.rank
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::extra_verify_widths;

    #[test]
    fn only_track_a_widths_below_max_k() {
        assert!(
            extra_verify_widths(&[2], 2, false).is_empty(),
            "default runner: [max_k]"
        );
        assert!(extra_verify_widths(&[], 4, false).is_empty());
        assert_eq!(
            extra_verify_widths(&[4, 1, 3, 3, 0, 9, 2], 4, false),
            vec![3, 2, 1, 0]
        );
        assert!(
            extra_verify_widths(&[4, 3, 2], 4, true).is_empty(),
            "Track B: full tiers"
        );
    }
}
