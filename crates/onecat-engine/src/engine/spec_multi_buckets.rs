// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-multi-draft — MTP graph buckets for shared draft rounds (W30 `ONECAT_DSV41_SPEC_MULTI`).
//
// With the switch off (`multi` 1) both functions return exactly what the engine used before: the buckets of
// `MTP_GRAPH_BUCKETS` up to the draft batch, eager [1, 2, 4] and the rest lazily. With `multi` 2 or 3 the draft batch
// is `multi` (`SpecSolo::draft_batch`): the exact bucket `multi` joins the list (a round of 3 chats replays a 3-row
// bucket, not 4: there is no 4) and every MTP bucket is captured at boot (no lazy MTP capture mid-run).

use onecat_models::blocks::GraphBucketPolicy;

use super::rank_worker_init::MTP_GRAPH_BUCKETS;

/// MTP graph buckets for a draft batch of `max_b` chats.
pub(super) fn mtp_buckets(max_b: usize, multi: usize) -> Vec<usize> {
    let mut v: Vec<usize> = MTP_GRAPH_BUCKETS
        .into_iter()
        .filter(|&b| b <= max_b)
        .collect();
    if multi >= 2 && max_b >= 1 && !v.contains(&max_b) {
        v.push(max_b);
        v.sort_unstable();
    }
    v
}

/// Which MTP buckets the boot captures eagerly.
pub(super) fn eager_mtp_policy(max_b: usize, multi: usize) -> GraphBucketPolicy {
    if multi >= 2 {
        GraphBucketPolicy::fixed_eager(&mtp_buckets(max_b, multi))
    } else {
        GraphBucketPolicy::priority_eager_with_lazy(max_b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_is_the_old_list() {
        for max_b in 0..=70 {
            let old: Vec<usize> = MTP_GRAPH_BUCKETS
                .into_iter()
                .filter(|&b| b <= max_b)
                .collect();
            assert_eq!(mtp_buckets(max_b, 1), old, "max_b {max_b}");
            let p = eager_mtp_policy(max_b, 1);
            let q = GraphBucketPolicy::priority_eager_with_lazy(max_b);
            assert_eq!(
                (p.eager_buckets, p.allow_lazy_capture, p.max_bucket),
                (q.eager_buckets, q.allow_lazy_capture, q.max_bucket)
            );
        }
    }

    #[test]
    fn multi_adds_the_exact_bucket_and_captures_all_at_boot() {
        assert_eq!(mtp_buckets(2, 2), vec![1, 2]);
        assert_eq!(mtp_buckets(3, 3), vec![1, 2, 3]);
        let all = mtp_buckets(3, 3);
        let p = eager_mtp_policy(3, 3);
        assert!(!p.allow_lazy_capture);
        assert_eq!(p.select_eager_buckets(&all), vec![1, 2, 3]);
        let p = eager_mtp_policy(2, 2);
        assert_eq!(p.select_eager_buckets(&mtp_buckets(2, 2)), vec![1, 2]);
        // Solo drafting (draft batch 1) with the switch on: the old single bucket.
        assert_eq!(mtp_buckets(1, 3), vec![1]);
    }
}
