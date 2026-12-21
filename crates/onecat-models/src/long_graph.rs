// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22: a second set of captured decode graphs for KV lengths above the first set's capture length.
//
// A decode graph is captured for one batch bucket at one KV length. A model whose attention changes algorithm at some
// length (DeepSeek-V4.1: candidate-block pruning above 16,384 tokens) can only capture below that length, so longer
// decode steps run eager. A model that reports `ModelRunner::long_graph_max_kv_len() > 0` gets a second graph per
// bucket, captured at that longer length, and the coordinator picks the set by the step's KV length.
//
// The engine names a decode graph by one `usize` key: `bucket` for the first set (unchanged) and
// `LONG_DECODE_GRAPH_BASE + bucket` for the second. The keys share the `GraphCache` with the MTP phases
// (`0x10000..0x40000`), so the base sits above them. `0x80000..0x100000` stays free: optb/dcp-localcopy launches
// `key + 0x80000` for a rank-local variant of either set. With a long limit of 0 every function here gives the old
// result.

use anyhow::Result;
use onecat_ops::{OnecatStream, Session};

use crate::{GraphCaptureDims, ModelRunner};

/// Key base of the long decode graphs (above the draft, verify and sync ranges of `spec_graph_key`).
pub const LONG_DECODE_GRAPH_BASE: usize = 0x40000;

/// Whether `key` names a long decode graph.
#[inline]
pub const fn is_long_graph_key(key: usize) -> bool {
    key >= LONG_DECODE_GRAPH_BASE
}

/// Batch bucket of a decode-graph key (either set).
#[inline]
pub const fn key_bucket(key: usize) -> usize {
    if is_long_graph_key(key) {
        key - LONG_DECODE_GRAPH_BASE
    } else {
        key
    }
}

/// Longest `max_kv_len` each set of decode graphs may replay. `long == 0`: no second set.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GraphKvLimits {
    pub short: i32,
    pub long: i32,
}

impl From<i32> for GraphKvLimits {
    fn from(short: i32) -> Self {
        Self { short, long: 0 }
    }
}

impl GraphKvLimits {
    pub fn of(runner: &dyn ModelRunner) -> Self {
        Self {
            short: runner.graph_max_kv_len(),
            long: runner.long_graph_max_kv_len(),
        }
    }

    /// Lowest limits over all ranks (0 / 0 without any).
    pub fn min_over(ranks: impl Iterator<Item = Self>) -> Self {
        ranks
            .reduce(|a, b| Self {
                short: a.short.min(b.short),
                long: a.long.min(b.long),
            })
            .unwrap_or_default()
    }

    /// Key of the decode graph for `num_seqs` rows whose longest sequence has `kv_len` tokens; `None` = run eager.
    pub fn pick(self, buckets: &[usize], num_seqs: i32, kv_len: i32) -> Option<usize> {
        let base = if kv_len <= self.short {
            0
        } else if kv_len <= self.long {
            LONG_DECODE_GRAPH_BASE
        } else {
            return None;
        };
        let fits = |&cap: &usize| cap >= num_seqs as usize;
        buckets.iter().copied().find(fits).map(|b| base + b)
    }

    /// Longest `max_kv_len` the graph named `key` may replay.
    pub fn limit_of(self, key: usize) -> i32 {
        if is_long_graph_key(key) {
            self.long
        } else {
            self.short
        }
    }
}

/// Keys captured at boot: the eager buckets, then the same buckets again as long graphs when the model has them.
pub fn boot_graph_keys(eager_buckets: Vec<usize>, long_graph_max_kv_len: i32) -> Vec<usize> {
    let mut keys = eager_buckets;
    if long_graph_max_kv_len > 0 {
        keys.extend_from_within(..);
        let n = keys.len() / 2;
        keys[n..]
            .iter_mut()
            .for_each(|k| *k += LONG_DECODE_GRAPH_BASE);
    }
    keys
}

/// Prepares the capture of the decode graph named `key` (either set).
pub fn prepare_keyed_capture(
    runner: &mut dyn ModelRunner,
    sess: &Session,
    key: usize,
    stream: OnecatStream,
) -> Result<GraphCaptureDims> {
    if is_long_graph_key(key) {
        runner.prepare_long_graph_capture(sess, key_bucket(key), stream)
    } else {
        runner.prepare_graph_capture(sess, key, stream)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MTP_DRAFT_GRAPH_BASE, MTP_SYNC_GRAPH_BASE, MTP_VERIFY_GRAPH_BASE, spec_graph_key};

    const BUCKETS: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
    const ON: GraphKvLimits = GraphKvLimits {
        short: 16_384,
        long: 262_144,
    };

    /// The rule before W22 (`single_node_dispatch.rs`), kept here as the reference for the flag-off case.
    fn old_pick(buckets: &[usize], num_seqs: i32, kv_len: i32, max_kv: i32) -> Option<usize> {
        (kv_len <= max_kv).then(|| {
            buckets
                .iter()
                .copied()
                .find(|&cap| cap >= num_seqs as usize)
        })?
    }

    #[test]
    fn choice_at_the_boundary() {
        let long = |b: usize| Some(LONG_DECODE_GRAPH_BASE + b);
        for (kv, want) in [
            (16_383, Some(1)),
            (16_384, Some(1)),
            (16_385, long(1)),
            (262_143, long(1)),
            (262_144, long(1)),
            (262_145, None),
        ] {
            assert_eq!(ON.pick(&BUCKETS, 1, kv), want, "kv {kv}");
        }
        // The row count picks the bucket in both sets; more rows than the largest bucket run eager.
        assert_eq!(ON.pick(&BUCKETS, 3, 16_384), Some(4));
        assert_eq!(ON.pick(&BUCKETS, 3, 16_385), long(4));
        assert_eq!(ON.pick(&BUCKETS, 65, 16_384), None);
        assert_eq!(ON.pick(&BUCKETS, 65, 16_385), None);
        assert_eq!(ON.pick(&[], 1, 16_385), None);
    }

    #[test]
    fn flag_off_is_the_old_rule() {
        for short in [128, 4_096, 16_384] {
            let off = GraphKvLimits::from(short);
            assert_eq!(off.long, 0);
            for n in [1, 2, 3, 8, 64, 65] {
                for kv in (0..40_000)
                    .step_by(37)
                    .chain([short - 1, short, short + 1, 262_144])
                {
                    assert_eq!(
                        off.pick(&BUCKETS, n, kv),
                        old_pick(&BUCKETS, n, kv, short),
                        "short {short}, rows {n}, kv {kv}"
                    );
                }
            }
        }
        assert_eq!(
            GraphKvLimits::from(16_384).pick(&BUCKETS, 1, 16_385),
            None,
            "flag off: eager above 16,384"
        );
        assert_eq!(boot_graph_keys(vec![1, 2, 4], 0), vec![1, 2, 4]);
    }

    #[test]
    fn keys_split_and_never_collide() {
        let mut seen = std::collections::HashSet::new();
        for b in 1..=255usize {
            let long = LONG_DECODE_GRAPH_BASE + b;
            assert!(!is_long_graph_key(b) && is_long_graph_key(long));
            assert_eq!((key_bucket(b), key_bucket(long)), (b, b));
            assert!(seen.insert(b as u64) && seen.insert(long as u64));
            assert!(long < 0x80000, "reserved range");
            for base in [
                MTP_DRAFT_GRAPH_BASE,
                MTP_VERIFY_GRAPH_BASE,
                MTP_SYNC_GRAPH_BASE,
            ] {
                for k in 1..=7 {
                    assert!(seen.insert(spec_graph_key(base, b, k, 7)), "b {b}, k {k}");
                }
            }
        }
    }

    #[test]
    fn boot_keys_capture_the_short_set_first() {
        let l = LONG_DECODE_GRAPH_BASE;
        assert_eq!(
            boot_graph_keys(vec![1, 2, 4], 262_144),
            vec![1, 2, 4, l + 1, l + 2, l + 4]
        );
        assert!(boot_graph_keys(Vec::new(), 262_144).is_empty());
    }

    #[test]
    fn limits_follow_the_graph_and_the_weakest_rank() {
        assert_eq!(ON.limit_of(2), 16_384);
        assert_eq!(ON.limit_of(LONG_DECODE_GRAPH_BASE + 2), 262_144);
        let low = GraphKvLimits::from(16_384);
        assert_eq!(GraphKvLimits::min_over([ON, low, ON].into_iter()), low);
        assert_eq!(GraphKvLimits::min_over([ON, ON].into_iter()), ON);
        assert_eq!(
            GraphKvLimits::min_over(std::iter::empty()),
            GraphKvLimits::default()
        );
    }
}
