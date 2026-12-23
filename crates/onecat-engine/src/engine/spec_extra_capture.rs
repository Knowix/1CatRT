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

use anyhow::{Result, anyhow, bail};
use onecat_models::{
    LONG_VERIFY_MAX_TIERS, MTP_VERIFY_GRAPH_BASE, ModelRunner, RAGGED_CAPTURE_WIDTH_BASE,
    long_verify_graph_key, ragged_verify_graph_key, spec_graph_key,
};
use onecat_ops::{GraphCache, OnecatStream, stream_sync};

use super::rank_worker_init::{RankCtx, capture_mtp_phase};

/// Widths below `max_k` advertised by the runner (Track A only; Track B captures full tiers).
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
        .filter(|&k| (1..max_k).contains(&k))
        .collect();
    w.sort_unstable_by(|a, b| b.cmp(a));
    w.dedup();
    w
}

/// Long verify tiers of a runner (`spec_long_verify_kv_lens`, ascending): `(tier, kv_len)` for each verify width
/// (`max_k` first, then the extra widths), every tier in turn. Empty when the runner lists no long length.
pub(super) fn long_verify_captures(
    long_lens: &[i32],
    max_k: usize,
    extra: &[usize],
) -> Vec<(usize, i32, usize)> {
    let widths: Vec<usize> = std::iter::once(max_k)
        .chain(extra.iter().copied())
        .collect();
    long_lens
        .iter()
        .take(LONG_VERIFY_MAX_TIERS)
        .enumerate()
        .flat_map(|(t, &len)| widths.iter().map(move |&w| (t, len, w)))
        .collect()
}

/// Captures the extra verify widths of `bucket` in TP lockstep (every rank runs every barrier), then, for a runner
/// with long verify lengths (`ONECAT_DSV41_SPEC_LONG`), every verify width again at each long length, keyed
/// `long_verify_graph_key(tier, verify key)`. Any failure stops the start, on every rank.
pub(super) fn capture_extra_verify_widths(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    max_k: usize,
    stream: OnecatStream,
) -> Result<()> {
    let mut widths =
        extra_verify_widths(&runner.spec_capture_widths(), max_k, ctx.plan.spec_dynamic);
    // W30 `ONECAT_DSV41_SPEC_MULTI`: for 2+ chats only the widths of at most 8 rows (no-op when off).
    let solo = runner.spec_solo();
    widths.retain(|&w| onecat_models::SpecSolo::keeps_verify_width(solo, bucket, w, max_k));
    for &w in &widths {
        let key = spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k);
        capture_verify(
            ctx,
            runner,
            graph_cache,
            bucket,
            w,
            max_k,
            key,
            None,
            stream,
        )
        .map_err(|e| anyhow!("extra verify graph B={bucket} w={w} (max K {max_k}): {e}"))?;
    }
    let long_lens = runner.spec_long_verify_kv_lens();
    for (t, len, w) in long_verify_captures(&long_lens, max_k, &widths) {
        let key = long_verify_graph_key(t, spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, w, max_k));
        capture_verify(
            ctx,
            runner,
            graph_cache,
            bucket,
            w,
            max_k,
            key,
            Some(len),
            stream,
        )
        .map_err(|e| {
            anyhow!(
                "long verify graph B={bucket} w={w} (max K {max_k}) at kv {len} (tier {t}): {e}"
            )
        })?;
    }
    capture_ragged_verify(ctx, runner, graph_cache, bucket, max_k, &long_lens, stream)
}

/// W30 B1 `ONECAT_DSV41_SPEC_MULTI_WIDTHS`: the ragged verify graphs of `bucket` (`SpecSolo::ragged_verify_rows`, none
/// when off), at the runner's own length and then at each long length, keyed `ragged_verify_graph_key` (and its long
/// twin). Any failure stops the start, on every rank.
fn capture_ragged_verify(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    max_k: usize,
    long_lens: &[i32],
    stream: OnecatStream,
) -> Result<()> {
    let rows = onecat_models::SpecSolo::ragged_verify_rows(runner.spec_solo(), bucket, max_k);
    let tiers = std::iter::once(None).chain(
        long_lens
            .iter()
            .take(LONG_VERIFY_MAX_TIERS)
            .enumerate()
            .map(|(t, &len)| Some((t, len))),
    );
    for tier in tiers {
        for &r in &rows {
            let key = ragged_verify_graph_key(bucket, r);
            let key = tier.map_or(key, |(t, _)| long_verify_graph_key(t, key));
            let w = RAGGED_CAPTURE_WIDTH_BASE + r;
            capture_verify(
                ctx,
                runner,
                graph_cache,
                bucket,
                w,
                max_k,
                key,
                tier.map(|(_, len)| len),
                stream,
            )
            .map_err(|e| anyhow!("ragged verify graph B={bucket} rows={r} (tier {tier:?}): {e}"))?;
        }
    }
    Ok(())
}

/// One verify graph of width `w` under `key`, captured at `capture_kv` (`None` = the runner's own length).
#[allow(clippy::too_many_arguments)]
fn capture_verify(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    bucket: usize,
    w: usize,
    max_k: usize,
    key: u64,
    capture_kv: Option<i32>,
    stream: OnecatStream,
) -> Result<()> {
    let (sess, comm, bar, abort) = (
        &ctx.sess,
        ctx.comm.as_ref(),
        &ctx.graph_barrier,
        &ctx.mtp_graph_abort,
    );
    runner.set_mtp_capture_width(w);
    runner.set_spec_verify_capture_kv(capture_kv);
    let res = capture_mtp_phase(
        runner,
        graph_cache,
        bar,
        abort,
        key,
        stream,
        |r| {
            r.prepare_mtp_verify_capture(sess, bucket, stream)?;
            r.forward_mtp_verify_prepared(sess, comm, bucket, stream)?;
            stream_sync(stream)?;
            Ok(())
        },
        |r| r.forward_mtp_verify_prepared(sess, comm, bucket, stream),
    );
    runner.set_spec_verify_capture_kv(None);
    runner.set_mtp_capture_width(max_k);
    let aborted = abort.load(Ordering::Acquire);
    bar.wait();
    if ctx.rank == 0 {
        abort.store(false, Ordering::Release);
    }
    bar.wait();
    if let Err(e) = res {
        bail!("failed on rank {}: {e}", ctx.rank);
    }
    if aborted {
        bail!("failed on a peer rank (rank {})", ctx.rank);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{extra_verify_widths, long_verify_captures};

    #[test]
    fn only_track_a_widths_below_max_k() {
        assert!(
            extra_verify_widths(&[2], 2, false).is_empty(),
            "default runner: [max_k]"
        );
        assert!(extra_verify_widths(&[], 4, false).is_empty());
        assert_eq!(
            extra_verify_widths(&[4, 1, 3, 3, 0, 9, 2], 4, false),
            vec![3, 2, 1]
        );
        assert!(
            extra_verify_widths(&[4, 3, 2], 4, true).is_empty(),
            "Track B: full tiers"
        );
    }

    #[test]
    fn long_tiers_capture_every_width_at_every_length() {
        assert!(
            long_verify_captures(&[], 4, &[3, 2, 1]).is_empty(),
            "off: nothing more"
        );
        assert_eq!(
            long_verify_captures(&[262_144], 4, &[3, 2, 1]),
            vec![
                (0, 262_144, 4),
                (0, 262_144, 3),
                (0, 262_144, 2),
                (0, 262_144, 1)
            ]
        );
        assert_eq!(
            long_verify_captures(&[262_144, 1_048_576], 2, &[]),
            vec![(0, 262_144, 2), (1, 1_048_576, 2)]
        );
        let nine: Vec<i32> = (1..=9).map(|i| 16_384 + i).collect();
        assert_eq!(
            long_verify_captures(&nine, 1, &[]).len(),
            8,
            "at most 8 tiers"
        );
    }
}
