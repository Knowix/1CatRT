// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22 (`ONECAT_GRAPH_EXACT_ROWS`, default off): decode graphs for row counts between the powers of two.
//
// Decode steps are padded to the next graph size (1, 2, 4, 8, ...): five requests run as eight rows, and the three
// dummy rows still pay for their sums, gathers and expert decodes. `ONECAT_GRAPH_EXACT_ROWS=5` (or a list, `3,5`)
// adds graphs of exactly these sizes. The scheduler side picks the smallest size that fits, so five requests then run
// as five rows; six to eight still use eight. The added sizes are captured at load, after 1, 2 and 4 (`graph_boot.rs`),
// in every graph set the model has (long chats, local copies). Drafting graphs keep their own sizes.

use anyhow::{Result, bail};
use tracing::{info, warn};

use crate::plan::DEFAULT_GRAPH_BUCKETS;

/// Comma-separated row counts; unset, empty, `0` or `off` = none.
pub const GRAPH_EXACT_ROWS_ENV: &str = "ONECAT_GRAPH_EXACT_ROWS";
/// Same bound as the largest default size.
const MAX_ROWS: usize = 128;

/// Sorted row counts without repeats; sizes that exist by default are allowed and change nothing.
pub fn parse_exact_rows(v: Option<&str>) -> Result<Vec<usize>> {
    let list = match v.map(str::trim) {
        None | Some("" | "0" | "off") => return Ok(Vec::new()),
        Some(x) => x,
    };
    let mut rows = Vec::new();
    for item in list.split(',') {
        match item.trim().parse::<usize>() {
            Ok(n @ 1..=MAX_ROWS) => rows.push(n),
            _ => {
                bail!("{GRAPH_EXACT_ROWS_ENV}={list}: expected 0/off or row counts 1..={MAX_ROWS}")
            }
        }
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

/// True for a size that only `ONECAT_GRAPH_EXACT_ROWS` can have added.
pub fn is_exact_rows_bucket(bucket: usize) -> bool {
    !DEFAULT_GRAPH_BUCKETS.contains(&bucket)
}

/// Graph sizes up to `max_concurrency`, ascending: the default ones and `exact`.
pub fn graph_buckets(exact: &[usize], max_concurrency: usize) -> Vec<usize> {
    let mut out: Vec<usize> = DEFAULT_GRAPH_BUCKETS
        .iter()
        .chain(exact)
        .copied()
        .filter(|&b| b <= max_concurrency.max(1))
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// Graph sizes of this load.
pub(crate) fn graph_buckets_from_env(max_concurrency: usize) -> Result<Vec<usize>> {
    let exact = parse_exact_rows(std::env::var(GRAPH_EXACT_ROWS_ENV).ok().as_deref())?;
    let buckets = graph_buckets(&exact, max_concurrency);
    if !exact.is_empty() {
        info!(
            ?exact,
            ?buckets,
            "{GRAPH_EXACT_ROWS_ENV}: exact decode graph sizes added"
        );
        let dropped: Vec<_> = exact.iter().filter(|b| !buckets.contains(b)).collect();
        if !dropped.is_empty() {
            warn!(
                ?dropped,
                max_concurrency,
                "{GRAPH_EXACT_ROWS_ENV}: sizes above the request limit are ignored"
            );
        }
    }
    Ok(buckets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unset_keeps_the_default_sizes() {
        for off in [None, Some(""), Some(" 0 "), Some("off")] {
            assert!(parse_exact_rows(off).unwrap().is_empty(), "{off:?}");
        }
        for max in 0..=200 {
            let old: Vec<usize> = DEFAULT_GRAPH_BUCKETS
                .into_iter()
                .filter(|&b| b <= max.max(1))
                .collect();
            assert_eq!(graph_buckets(&[], max), old);
        }
    }

    #[test]
    fn exact_sizes_are_merged_in_order() {
        let five = parse_exact_rows(Some("5")).unwrap();
        assert_eq!(graph_buckets(&five, 8), [1, 2, 4, 5, 8]);
        assert_eq!(graph_buckets(&five, 5), [1, 2, 4, 5]);
        assert_eq!(
            graph_buckets(&five, 4),
            [1, 2, 4],
            "above the request limit"
        );
        let list = parse_exact_rows(Some(" 6, 3,5,3 ,8")).unwrap();
        assert_eq!(list, [3, 5, 6, 8]);
        assert_eq!(graph_buckets(&list, 8), [1, 2, 3, 4, 5, 6, 8]);
    }

    #[test]
    fn every_request_count_gets_the_smallest_size_that_fits() {
        let sizes = graph_buckets(&[5], 8);
        let pick = |n: usize| sizes.iter().copied().find(|&b| b >= n);
        let got: Vec<_> = (1..=9).map(pick).collect();
        let want = [1, 2, 4, 4, 5, 8, 8, 8].map(Some);
        assert_eq!(got[..8], want);
        assert_eq!(got[8], None);
    }

    #[test]
    fn bad_lists_are_refused() {
        for bad in ["on", "5,", "5;6", "0,5", "-5", "129", "5 6"] {
            assert!(parse_exact_rows(Some(bad)).is_err(), "{bad}");
        }
    }

    #[test]
    fn only_added_sizes_count_as_exact() {
        assert!(is_exact_rows_bucket(5) && is_exact_rows_bucket(3));
        assert!(
            DEFAULT_GRAPH_BUCKETS
                .iter()
                .all(|&b| !is_exact_rows_bucket(b))
        );
    }
}
