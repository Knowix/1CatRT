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
//
// W28 (length list, `GraphKvLimits::mid`): up to `MAX_MID_TIERS` more long sets, captured at lengths between the short
// and the long limit, named `LONG_DECODE_GRAPH_BASE + (tier + 1) * LONG_TIER_STRIDE + bucket`. A step replays the
// set with the smallest limit that covers its KV length; the capture length, not the chat length, sets the cost of a
// long decode step (G248). With no mid tier (`mid == [0; 2]`, the default) every function gives W22's result.

use anyhow::Result;
use onecat_ops::{OnecatStream, Session};

use crate::{GraphCaptureDims, ModelRunner};

/// Key base of the long decode graphs (above the draft, verify and sync ranges of `spec_graph_key`).
pub const LONG_DECODE_GRAPH_BASE: usize = 0x40000;

/// Key distance between two long tiers (W28); buckets stay below it.
pub const LONG_TIER_STRIDE: usize = 0x10000;

/// Most long sets between the short and the long limit (W28): keys stay below the `0x80000` range.
pub const MAX_MID_TIERS: usize = 2;

/// Key of the decode graph of `bucket` in mid tier `tier` (0-based, W28).
#[inline]
pub const fn mid_graph_key(tier: usize, bucket: usize) -> usize {
    LONG_DECODE_GRAPH_BASE + (tier + 1) * LONG_TIER_STRIDE + bucket
}

/// Mid tier of a long key (`None`: the top long set or not a long key).
#[inline]
pub const fn mid_tier_of(key: usize) -> Option<usize> {
    if key > LONG_DECODE_GRAPH_BASE + LONG_TIER_STRIDE
        && key < LONG_DECODE_GRAPH_BASE + (MAX_MID_TIERS + 1) * LONG_TIER_STRIDE
    {
        Some((key - LONG_DECODE_GRAPH_BASE) / LONG_TIER_STRIDE - 1)
    } else {
        None
    }
}

/// Whether `key` names a long decode graph.
#[inline]
pub const fn is_long_graph_key(key: usize) -> bool {
    key >= LONG_DECODE_GRAPH_BASE
}

/// Batch bucket of a decode-graph key (either set).
#[inline]
pub const fn key_bucket(key: usize) -> usize {
    if mid_tier_of(key).is_some() {
        key % LONG_TIER_STRIDE
    } else if is_long_graph_key(key) {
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
    /// W28: capture lengths of the mid tiers, ascending, each between `short` and `long`; 0 = no such tier.
    pub mid: [i32; MAX_MID_TIERS],
    /// W27 (`ONECAT_DSV41_SPEC_LONG`): longest KV length the runner's long verify graphs hold (0 = none).
    pub spec_long: i32,
}

impl From<i32> for GraphKvLimits {
    fn from(short: i32) -> Self {
        Self::new(short, 0)
    }
}

impl GraphKvLimits {
    /// Decode limits only (no mid tiers, no long verify graphs).
    pub const fn new(short: i32, long: i32) -> Self {
        Self {
            short,
            long,
            mid: [0; MAX_MID_TIERS],
            spec_long: 0,
        }
    }

    pub fn of(runner: &dyn ModelRunner) -> Self {
        let long = runner.long_graph_max_kv_len();
        Self {
            short: runner.graph_max_kv_len(),
            long,
            mid: if long > 0 {
                runner.mid_graph_kv_lens()
            } else {
                [0; MAX_MID_TIERS]
            },
            spec_long: runner
                .spec_long_verify_kv_lens()
                .last()
                .copied()
                .unwrap_or(0),
        }
    }

    /// Lowest limits over all ranks (0 / 0 without any).
    pub fn min_over(ranks: impl Iterator<Item = Self>) -> Self {
        ranks
            .reduce(|a, b| Self {
                short: a.short.min(b.short),
                long: a.long.min(b.long),
                // A tier any rank lacks is off on all (its steps take the next tier up).
                mid: std::array::from_fn(|i| a.mid[i].min(b.mid[i])),
                spec_long: a.spec_long.min(b.spec_long),
            })
            .unwrap_or_default()
    }

    /// Key of the decode graph for `num_seqs` rows whose longest sequence has `kv_len` tokens; `None` = run eager.
    pub fn pick(self, buckets: &[usize], num_seqs: i32, kv_len: i32) -> Option<usize> {
        let base = if kv_len <= self.short {
            0
        } else if let Some(t) = self.mid_tier_for(kv_len) {
            mid_graph_key(t, 0)
        } else if kv_len <= self.long {
            LONG_DECODE_GRAPH_BASE
        } else {
            return None;
        };
        let fits = |&cap: &usize| cap >= num_seqs as usize;
        buckets.iter().copied().find(fits).map(|b| base + b)
    }

    /// Batch bucket of the graphs an MTP round of `num_seqs` rows up to `kv_len` replays; `None` = run eager. Above
    /// the short limit only with long verify graphs (`spec_long`), so with none it is the old short-only pick.
    pub fn pick_mtp(self, buckets: &[usize], num_seqs: i32, kv_len: i32) -> Option<usize> {
        let mtp = Self {
            short: self.short,
            long: self.spec_long,
            // W28's mid tiers are decode sets: an MTP round never replays them.
            mid: [0; MAX_MID_TIERS],
            spec_long: 0,
        };
        mtp.pick(buckets, num_seqs, kv_len).map(key_bucket)
    }

    /// Whether mid tier `t` (W28) is on: a length strictly between the short and the long limit.
    fn mid_on(self, t: usize) -> bool {
        self.long > 0 && self.mid[t] > self.short && self.mid[t] < self.long
    }

    /// Smallest mid tier (W28) whose limit covers `kv_len` above the short limit.
    pub fn mid_tier_for(self, kv_len: i32) -> Option<usize> {
        if kv_len <= self.short {
            return None;
        }
        (0..MAX_MID_TIERS)
            .filter(|&t| self.mid_on(t) && kv_len <= self.mid[t])
            .min_by_key(|&t| self.mid[t])
    }

    /// Capture lengths of the long sets in boot order: the top set (`None`), then the mid tiers (W28) that are on.
    pub fn long_tiers(self) -> Vec<(Option<usize>, i32)> {
        if self.long <= 0 {
            return Vec::new();
        }
        let mut v = vec![(None, self.long)];
        v.extend(
            (0..MAX_MID_TIERS)
                .filter(|&t| self.mid_on(t))
                .map(|t| (Some(t), self.mid[t])),
        );
        v
    }

    /// Longest `max_kv_len` the graph named `key` may replay.
    pub fn limit_of(self, key: usize) -> i32 {
        if let Some(t) = mid_tier_of(key) {
            if self.mid_on(t) { self.mid[t] } else { 0 }
        } else if is_long_graph_key(key) {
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

/// W27 (`ONECAT_DSV41_SPEC_LONG`): key offset of the verify graphs captured again at long KV lengths. They sit in the
/// verify phase's own range (`MTP_VERIFY_GRAPH_BASE..+0x10000`), above every `spec_graph_key` there (which stays below
/// `+0x800`: `k <= 7`, `bucket <= 255`) and below `LONG_DECODE_GRAPH_BASE`, so no decode key and no other phase moves.
pub const LONG_VERIFY_KEY_OFFSET: u64 = 0x8000;
/// Long capture lengths a runner may list for its verify graphs (tier `t` in `0..8`).
pub const LONG_VERIFY_MAX_TIERS: usize = 8;

/// Key of the verify graph `verify_key` (a `spec_graph_key` of the verify phase) captured at the runner's long
/// length number `tier` (ascending list, `ModelRunner::spec_long_verify_kv_lens`).
#[inline]
pub const fn long_verify_graph_key(tier: usize, verify_key: u64) -> u64 {
    verify_key + LONG_VERIFY_KEY_OFFSET + ((tier as u64) << 12)
}

/// W28: keys captured at boot with the mid tiers of `limits`: W22's keys (`boot_graph_keys`), then the same buckets
/// once per mid tier that is on. Without mid tiers this is `boot_graph_keys(eager, limits.long)`.
pub fn boot_graph_keys_tiers(eager_buckets: Vec<usize>, limits: GraphKvLimits) -> Vec<usize> {
    let mut keys = boot_graph_keys(eager_buckets.clone(), limits.long);
    for (t, _) in limits.long_tiers() {
        if let Some(t) = t {
            keys.extend(eager_buckets.iter().map(|&b| mid_graph_key(t, b)));
        }
    }
    keys
}

/// Every long-set key of `bucket` (the top set and all mid tiers), for giving the long sets up together.
pub fn long_keys_of(bucket: usize) -> impl Iterator<Item = usize> {
    std::iter::once(LONG_DECODE_GRAPH_BASE + bucket)
        .chain((0..MAX_MID_TIERS).map(move |t| mid_graph_key(t, bucket)))
}

/// Prepares the capture of the decode graph named `key` (either set).
pub fn prepare_keyed_capture(
    runner: &mut dyn ModelRunner,
    sess: &Session,
    key: usize,
    stream: OnecatStream,
) -> Result<GraphCaptureDims> {
    if let Some(t) = mid_tier_of(key) {
        let kv_len = runner.mid_graph_kv_lens()[t];
        runner.prepare_mid_graph_capture(sess, key_bucket(key), kv_len, stream)
    } else if is_long_graph_key(key) {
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
    const ON: GraphKvLimits = GraphKvLimits::new(16_384, 262_144);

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
    fn mtp_pick_is_the_old_short_pick_without_long_verify_graphs() {
        let spec_long = GraphKvLimits {
            spec_long: 262_144,
            ..ON
        };
        for kv in [1, 16_383, 16_384, 16_385, 100_000, 262_144, 262_145] {
            for n in [0, 1, 2, 5, 64, 65] {
                // Off (decode long graphs or not): the rule before W27, `GraphKvLimits::from(short).pick`.
                let old = old_pick(&BUCKETS, n, kv, 16_384);
                assert_eq!(ON.pick_mtp(&BUCKETS, n, kv), old, "{n} rows at {kv}");
                assert_eq!(GraphKvLimits::from(16_384).pick_mtp(&BUCKETS, n, kv), old);
                // On: a plain bucket (never a long decode key) up to the longest long verify length.
                assert_eq!(
                    spec_long.pick_mtp(&BUCKETS, n, kv),
                    old_pick(&BUCKETS, n, kv, 262_144)
                );
            }
        }
        let rows = |l: GraphKvLimits| l.pick_mtp(&BUCKETS, 1, 200_000);
        assert_eq!(rows(spec_long), Some(1));
        assert_eq!(
            rows(GraphKvLimits::min_over([spec_long, ON].into_iter())),
            None,
            "one rank without: eager"
        );
    }

    #[test]
    fn long_verify_keys_stay_in_the_verify_range_and_never_meet() {
        for max_k in 1..=7usize {
            // One load has one max_k: within it every (tier, bucket, k) gets its own key.
            let mut seen = std::collections::HashSet::new();
            for bucket in [1usize, 2, 4, 5, 8, 255] {
                for k in 1..=max_k {
                    let v = spec_graph_key(MTP_VERIFY_GRAPH_BASE, bucket, k, max_k);
                    assert!(
                        v < MTP_VERIFY_GRAPH_BASE + 0x800,
                        "short verify keys stay below +0x800"
                    );
                    for t in 0..LONG_VERIFY_MAX_TIERS {
                        let l = long_verify_graph_key(t, v);
                        assert!(
                            (MTP_VERIFY_GRAPH_BASE + LONG_VERIFY_KEY_OFFSET..MTP_SYNC_GRAPH_BASE)
                                .contains(&l)
                        );
                        assert!(
                            !is_long_graph_key(l as usize)
                                && l != spec_graph_key(MTP_DRAFT_GRAPH_BASE, bucket, k, max_k)
                        );
                        assert!(seen.insert(l), "{l:#x} twice (max_k {max_k})");
                    }
                }
            }
        }
        // Distinct per (tier, short key): same short key, different tiers, and different short keys never meet.
        let keys: std::collections::HashSet<u64> = (0..LONG_VERIFY_MAX_TIERS)
            .flat_map(|t| {
                (1..=4usize).map(move |k| {
                    long_verify_graph_key(t, spec_graph_key(MTP_VERIFY_GRAPH_BASE, 1, k, 4))
                })
            })
            .collect();
        assert_eq!(keys.len(), LONG_VERIFY_MAX_TIERS * 4);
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

    /// W28: 262,144 and 1,048,576 with a 65,536 tier below.
    const TIERS: GraphKvLimits = GraphKvLimits {
        short: 16_384,
        long: 1_048_576,
        mid: [65_536, 262_144],
        spec_long: 0,
    };

    #[test]
    fn mid_tiers_pick_the_smallest_cover() {
        let (m0, m1, lg) = (
            |b| Some(mid_graph_key(0, b)),
            |b| Some(mid_graph_key(1, b)),
            |b| Some(LONG_DECODE_GRAPH_BASE + b),
        );
        for (kv, want) in [
            (1, Some(1)),
            (16_384, Some(1)),
            (16_385, m0(1)),
            (65_536, m0(1)),
            (65_537, m1(1)),
            (262_144, m1(1)),
            (262_145, lg(1)),
            (1_048_576, lg(1)),
            (1_048_577, None),
        ] {
            assert_eq!(TIERS.pick(&BUCKETS, 1, kv), want, "kv {kv}");
            if let Some(k) = want {
                assert!(
                    kv <= TIERS.limit_of(k),
                    "kv {kv} above the limit of its graph"
                );
            }
        }
        assert_eq!(TIERS.pick(&BUCKETS, 5, 100_000), m1(8));
        assert_eq!(TIERS.pick(&BUCKETS, 65, 100_000), None);
        // One tier only (the second slot): the same rule.
        let one = GraphKvLimits {
            mid: [0, 262_144],
            ..TIERS
        };
        assert_eq!(one.pick(&BUCKETS, 1, 20_000), m1(1));
        assert_eq!(one.pick(&BUCKETS, 1, 262_145), lg(1));
    }

    #[test]
    fn no_mid_tier_is_w22s_rule_everywhere() {
        for long in [0, 20_480, 262_144, 1_048_576] {
            let w22 = GraphKvLimits {
                short: 16_384,
                long,
                mid: [0; MAX_MID_TIERS],
                spec_long: 0,
            };
            // the W22 rule written out
            let old = |n: i32, kv: i32| {
                let base = if kv <= 16_384 {
                    0
                } else if kv <= long {
                    LONG_DECODE_GRAPH_BASE
                } else {
                    return None;
                };
                BUCKETS
                    .iter()
                    .copied()
                    .find(|&c| c >= n as usize)
                    .map(|b| base + b)
            };
            for n in [1, 3, 8, 64, 65] {
                for kv in (0..1_100_000)
                    .step_by(4_093)
                    .chain([16_384, 16_385, long, long + 1])
                {
                    assert_eq!(
                        w22.pick(&BUCKETS, n, kv),
                        old(n, kv),
                        "long {long} rows {n} kv {kv}"
                    );
                }
            }
            assert_eq!(
                boot_graph_keys_tiers(vec![1, 2, 4], w22),
                boot_graph_keys(vec![1, 2, 4], long)
            );
            assert!(w22.long_tiers().iter().all(|(t, _)| t.is_none()));
        }
    }

    #[test]
    fn mid_tiers_out_of_range_are_off() {
        for mid in [[16_384, 0], [1_048_576, 0], [2_000_000, 0], [-5, 0]] {
            let lim = GraphKvLimits { mid, ..TIERS };
            assert_eq!(
                lim.pick(&BUCKETS, 1, 16_385),
                Some(LONG_DECODE_GRAPH_BASE + 1),
                "{mid:?}"
            );
            assert_eq!(lim.long_tiers(), vec![(None, 1_048_576)]);
        }
        // Without the long set a mid length does nothing.
        let off = GraphKvLimits { long: 0, ..TIERS };
        assert_eq!(off.pick(&BUCKETS, 1, 16_385), None);
        assert!(off.long_tiers().is_empty());
    }

    #[test]
    fn mid_keys_are_long_keys_with_their_own_range() {
        let mut seen = std::collections::HashSet::new();
        for b in 1..=255usize {
            let k = [
                b,
                LONG_DECODE_GRAPH_BASE + b,
                mid_graph_key(0, b),
                mid_graph_key(1, b),
            ];
            for (i, &key) in k.iter().enumerate() {
                assert!(seen.insert(key), "key {key:#x} twice");
                assert_eq!(key_bucket(key), b);
                assert_eq!(is_long_graph_key(key), i > 0);
                assert!(key < 0x80000, "reserved local-copy range");
                assert_eq!(
                    (0x80000 | key) % 0x10000,
                    b,
                    "local-copy twins read the low 16 bits"
                );
            }
            assert_eq!(mid_tier_of(k[1]), None);
            assert_eq!((mid_tier_of(k[2]), mid_tier_of(k[3])), (Some(0), Some(1)));
            assert_eq!(long_keys_of(b).collect::<Vec<_>>(), k[1..].to_vec());
            assert_eq!(
                (
                    TIERS.limit_of(k[0]),
                    TIERS.limit_of(k[1]),
                    TIERS.limit_of(k[2]),
                    TIERS.limit_of(k[3])
                ),
                (16_384, 1_048_576, 65_536, 262_144)
            );
            for base in [
                MTP_DRAFT_GRAPH_BASE,
                MTP_VERIFY_GRAPH_BASE,
                MTP_SYNC_GRAPH_BASE,
            ] {
                for kk in 1..=7 {
                    assert!(!k.contains(&(spec_graph_key(base, b, kk, 7) as usize)));
                }
            }
        }
    }

    #[test]
    fn a_rank_without_a_tier_turns_it_off_for_all() {
        let lacking = GraphKvLimits {
            mid: [65_536, 0],
            ..TIERS
        };
        let m = GraphKvLimits::min_over([TIERS, lacking, TIERS].into_iter());
        assert_eq!(m.mid, [65_536, 0]);
        assert_eq!(
            m.pick(&BUCKETS, 1, 100_000),
            Some(LONG_DECODE_GRAPH_BASE + 1)
        );
        assert_eq!(GraphKvLimits::min_over([TIERS, TIERS].into_iter()), TIERS);
    }
}
