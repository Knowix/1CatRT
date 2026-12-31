// SPDX-License-Identifier: Apache-2.0
//! Amendment 3b CPU checks (no GPU): the decode-graph capture length against the indexer's candidate-pruning switch,
//! the deterministic Layer-20 candidate-merge selector, and an order model of that merge feeding the Layers
//! 24/28/32/36 top-512 tie-break (why two graph runs of the 19-long-8k prompt differed, A3-1 / A3-1b).

use std::collections::BTreeSet;

use super::long_graph::{long_graph_kv_len, parse_long_graphs};
use super::types::{
    DSV41_CAND_PRUNE_MIN_COMP, DSV41_CAND_SOURCE_LAYER, DSV41_CAND_TOPK_BLOCKS,
    DSV41_GRAPH_MAX_KV_LEN, DSV41_INDEX_TOPK, DSV41_TOPK_FLAG_DETERMINISTIC,
    dsv41_cand_merge_sort_ascending, dsv41_cand_prune_active, dsv41_compress_ratio,
    dsv41_graph_max_kv_len, dsv41_is_index_source, dsv41_max_comp_len, dsv41_uses_cand_pruning,
};

/// Engine KV block size (tokens) of the M3 runs.
const BLOCK: i32 = 16;
const PRUNE_LAYERS: [usize; 5] = [DSV41_CAND_SOURCE_LAYER, 24, 28, 32, 36];

/// `max_blocks_per_seq_cap` of `init.rs` (the capture stride).
fn cap_stride(max_context: usize) -> i32 {
    (max_context.div_ceil(BLOCK as usize) + 1) as i32
}

/// The switch of `run_mla_indexer_dcp` for one layer and one step's dims: pruning layer or candidate source in
/// Mode B (`use_cand_prune || is_cand_source`).
fn mode_b_at(layer: usize, max_kv_len: i32, max_blocks_per_seq: i32) -> bool {
    let ratio = dsv41_compress_ratio(layer).max(1);
    let page_size_comp = BLOCK / ratio;
    let mc = dsv41_max_comp_len(max_kv_len, ratio, max_blocks_per_seq * page_size_comp);
    dsv41_cand_prune_active(mc)
        && (dsv41_uses_cand_pruning(layer) || layer == DSV41_CAND_SOURCE_LAYER)
}

#[test]
fn graph_capture_kv_len_is_capped_at_the_prune_threshold() {
    assert_eq!(DSV41_GRAPH_MAX_KV_LEN, DSV41_CAND_PRUNE_MIN_COMP as usize);
    for (max_context, want) in [
        (262_144, 16_384),
        (1_048_576, 16_384),
        (16_384, 16_384),
        (16_383, 16_383),
        (4_096, 4_096),
    ] {
        assert_eq!(
            dsv41_graph_max_kv_len(max_context),
            want,
            "MAX_CONTEXT {max_context}"
        );
    }
}

#[test]
fn captured_graph_never_runs_candidate_pruning() {
    // Premise of a cap equal to the threshold: the pruning layers and the candidate source compress 1:1.
    for layer in PRUNE_LAYERS {
        assert_eq!(dsv41_compress_ratio(layer), 1, "layer {layer}");
    }
    for max_context in [16_384usize, 65_536, 262_144, 1_048_576] {
        let cap = dsv41_graph_max_kv_len(max_context) as i32;
        for layer in (0..43).filter(|&l| dsv41_is_index_source(l)) {
            assert!(
                !mode_b_at(layer, cap, cap_stride(max_context)),
                "layer {layer}, MAX_CONTEXT {max_context}"
            );
        }
    }
    // Negative control: the a87123022 capture (max_kv_len = MAX_CONTEXT = 262,144) prunes on every graph step.
    for layer in PRUNE_LAYERS {
        assert!(
            mode_b_at(layer, 262_144, cap_stride(262_144)),
            "layer {layer}"
        );
    }
}

#[test]
fn graph_and_eager_switch_regime_at_the_same_kv_length() {
    // Engine rule (single_node_dispatch.rs pick_bucket): a pure-decode step replays the graph iff
    // kv_len <= graph_max_kv_len, else it runs eager. Eager dims are the real kv length and block-table width.
    let cap = dsv41_graph_max_kv_len(262_144) as i32;
    let kvs = (1..=70_000).filter(|k| k % 97 == 0 || (16_300..16_500).contains(k));
    for kv in kvs {
        let width = (kv + BLOCK - 1) / BLOCK;
        let in_graph = kv <= cap;
        for layer in PRUNE_LAYERS {
            let eager_b = mode_b_at(layer, kv, width);
            assert_eq!(eager_b, !in_graph, "layer {layer}, kv {kv}");
            if in_graph {
                assert!(
                    !mode_b_at(layer, cap, cap_stride(262_144)),
                    "layer {layer}, kv {kv}"
                );
            }
        }
    }
}

#[test]
fn long_graphs_are_off_by_default_and_plain_decode_only() {
    for v in [None, Some(""), Some("0"), Some(" off ")] {
        assert!(!parse_long_graphs(v).unwrap(), "{v:?}");
    }
    assert!(parse_long_graphs(Some("1")).unwrap() && parse_long_graphs(Some("on")).unwrap());
    for v in ["2", "true", "yes", "ON"] {
        assert!(parse_long_graphs(Some(v)).is_err(), "{v}");
    }
    for max_context in [4_096, 16_383, 16_384, 16_385, 65_536, 262_144] {
        assert_eq!(long_graph_kv_len(false, false, max_context), 0);
        assert_eq!(long_graph_kv_len(true, true, max_context), 0, "drafting on");
        let want = if max_context > 16_384 { max_context } else { 0 };
        assert_eq!(long_graph_kv_len(true, false, max_context), want);
    }
}

#[test]
fn long_graph_runs_the_regime_eager_runs_above_the_threshold() {
    // A long graph is captured at MAX_CONTEXT and replayed for 16,385..=MAX_CONTEXT tokens: on every index-source
    // layer it must hold the algorithm eager picks from the real length.
    let stride = cap_stride(262_144);
    let cap = long_graph_kv_len(true, false, 262_144) as i32;
    let kvs = (16_385..=262_144).filter(|k| k % 1_021 == 0 || *k < 16_500 || *k > 262_100);
    for kv in kvs {
        for layer in (0..43).filter(|&l| dsv41_is_index_source(l)) {
            assert_eq!(
                mode_b_at(layer, kv, (kv + BLOCK - 1) / BLOCK),
                mode_b_at(layer, cap, stride),
                "layer {layer}, kv {kv}"
            );
        }
    }
    // Negative control: at 16,384 the regimes differ, so the long graph must not run there.
    assert!(!mode_b_at(24, 16_384, 1_024) && mode_b_at(24, cap, stride));
}

/// `onecat_attn_mla_index_topk_merge` launcher (mla_indexer_topk.cu): the warp-atomic unsorted kernel runs iff this.
fn launcher_picks_unsorted(sort_ascending: i32, rows: i32, total_in: i64) -> bool {
    sort_ascending == 0 && rows <= 80 && total_in <= 8192
}

#[test]
fn deterministic_flag_routes_the_candidate_merge_to_the_sorted_kernel() {
    let hdr = include_str!("../../../../csrc/sm70/include/onecat/ops_attention_mla.h");
    let def =
        format!("#define ONECAT_MLA_TOPK_FLAG_DETERMINISTIC {DSV41_TOPK_FLAG_DETERMINISTIC}\n");
    assert!(hdr.contains(&def), "flag value differs from the C header");
    let cu = include_str!("../../../../csrc/sm70/kernels/attention/mla_indexer_topk.cu");
    let rule = "if (desc->sort_ascending == 0 && desc->num_rows <= 80 && total_in <= 8192) {";
    assert_eq!(
        cu.matches(rule).count(),
        1,
        "launcher rule changed: update launcher_picks_unsorted"
    );
    let src = include_str!("mla_dcp.rs");
    let call = "sort_ascending: dsv41_cand_merge_sort_ascending(self.idx_topk_flags),";
    assert_eq!(
        src.matches(call).count(),
        1,
        "the Layer-20 candidate merge must use the selector"
    );
    assert_eq!(
        src.matches("sort_ascending: 0").count(),
        0,
        "no other unsorted merge in this model"
    );

    let total_in = 4 * i64::from(DSV41_CAND_TOPK_BLOCKS);
    let on = dsv41_cand_merge_sort_ascending(DSV41_TOPK_FLAG_DETERMINISTIC);
    assert_eq!(on, 1);
    for rows in [1, 2, 80, 81, 512, 1024] {
        assert!(!launcher_picks_unsorted(on, rows, total_in), "rows {rows}");
    }
    // Flag off: unchanged (sort_ascending 0; a decode row takes the unsorted kernel as before).
    assert_eq!(dsv41_cand_merge_sort_ascending(0), 0);
    assert!(launcher_picks_unsorted(
        dsv41_cand_merge_sort_ascending(0),
        1,
        total_in
    ));
    assert_eq!(dsv41_cand_merge_sort_ascending(2), 0);
    assert_eq!(dsv41_cand_merge_sort_ascending(3), 1);
}

// ---- Order model: Layer-20 candidate merge -> Layers 24/28/32/36 DCP top-512 ----

const DCP: usize = 4;
/// 950 eight-key blocks = 7,600 keys: the 19-long-8k regime (about 1,900 keys per rank, more than 512).
const NBLK: i32 = 950;
const TOPK: usize = DSV41_INDEX_TOPK as usize;
const CAND: usize = DSV41_CAND_TOPK_BLOCKS as usize;

struct Lcg(u64);
impl Lcg {
    fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
}

/// DCP owner of an eight-key candidate block (two per 16-token page, pages round-robin).
fn owner(block: i32) -> usize {
    ((block / 2) as usize) % DCP
}

/// fp16 order key of a token's indexer score: 48 distinct values, so ties at every pivot.
fn key_of(gid: i32) -> u16 {
    ((gid as u32).wrapping_mul(2_654_435_761) >> 7) as u16 % 48
}

/// Single-CTA local top-k (`idx_local_radix_body`): every key above the pivot, then pivot ties in ascending column;
/// emitted above-pivot first, each part in column order. `cols` is (gid, key) in column order.
fn topk_emit(cols: &[(i32, u16)], k: usize) -> Vec<(i32, u16)> {
    if cols.len() <= k {
        return cols.to_vec();
    }
    let mut keys: Vec<u16> = cols.iter().map(|c| c.1).collect();
    keys.sort_unstable_by(|a, b| b.cmp(a));
    let pivot = keys[k - 1];
    let gt: Vec<(i32, u16)> = cols.iter().filter(|c| c.1 > pivot).copied().collect();
    let need = k - gt.len();
    let eq = cols.iter().filter(|c| c.1 == pivot).take(need).copied();
    gt.into_iter().chain(eq).collect()
}

/// Layer-20 merge input: rank r's local block top-k (all valid blocks, take_all) in its slots, ascending.
fn gathered_blocks() -> Vec<i32> {
    let mut g = vec![-1i32; DCP * CAND];
    for r in 0..DCP {
        for (s, b) in (0..NBLK).filter(|&b| owner(b) == r).enumerate() {
            g[r * CAND + s] = b;
        }
    }
    g
}

/// `mla_index_topk_merge_reg_unsorted_kernel` with every pair above the pivot (take_all): thread t holds slots
/// 2t and 2t+1 of every rank (ulonglong2 loads), warp w slots [64w, 64w+64); each warp's items go out together at a
/// base from `idx_warp_alloc` (shared-memory atomicAdd), so whole warps land in arrival order `warps`.
fn merge_unsorted(g: &[i32], warps: &[usize]) -> Vec<i32> {
    let mut out = Vec::new();
    for &w in warps {
        for lane in 0..32 {
            for r in 0..DCP {
                for k in 0..2 {
                    let b = g[r * CAND + 64 * w + 2 * lane + k];
                    if b >= 0 {
                        out.push(b);
                    }
                }
            }
        }
    }
    out
}

/// `mla_index_topk_merge_kernel` with sort_ascending 1: the same set, ascending.
fn merge_sorted(g: &[i32], warps: &[usize]) -> Vec<i32> {
    let mut v = merge_unsorted(g, warps);
    v.sort_unstable();
    v
}

/// Layers 24-36 with candidate pruning: each rank scores its own candidate blocks, columns in candidate order
/// (cand index * 8 + offset), takes its local top-512; the global merge (sort_ascending 1) keeps every pair above
/// the pivot and pivot ties in (rank, slot) order. Returns the selected token set.
fn mode_b_selection(cands: &[i32]) -> BTreeSet<i32> {
    let mut gathered = Vec::new();
    for r in 0..DCP {
        let cols: Vec<(i32, u16)> = cands
            .iter()
            .filter(|&&cb| owner(cb) == r)
            .flat_map(|&cb| (0..8).map(move |off| (cb * 8 + off, key_of(cb * 8 + off))))
            .collect();
        gathered.extend(topk_emit(&cols, TOPK));
    }
    topk_emit(&gathered, TOPK)
        .into_iter()
        .map(|p| p.0)
        .collect()
}

/// Same layers without pruning (Mode A, eager at <= 16,384 tokens): each rank's owned keys in position order.
fn mode_a_selection() -> BTreeSet<i32> {
    mode_b_selection(&(0..NBLK).collect::<Vec<i32>>())
}

fn warp_orders(n: usize) -> Vec<Vec<usize>> {
    let mut rng = Lcg(0x5eed_a3b0);
    (0..n)
        .map(|_| {
            let mut w: Vec<usize> = (0..32).collect();
            for i in (1..w.len()).rev() {
                w.swap(i, (rng.step() as usize) % (i + 1));
            }
            w
        })
        .collect()
}

#[test]
fn sorted_candidate_merge_makes_the_top512_order_invariant() {
    let g = gathered_blocks();
    let orders = warp_orders(24);
    let sorted: BTreeSet<BTreeSet<i32>> = orders
        .iter()
        .map(|w| mode_b_selection(&merge_sorted(&g, w)))
        .collect();
    assert_eq!(
        sorted.len(),
        1,
        "sorted merge: the selection must not depend on warp order"
    );
    // Model only: with ascending candidates each rank reads its keys in position order, as Mode A does.
    assert_eq!(sorted.iter().next(), Some(&mode_a_selection()));
}

#[test]
fn unsorted_candidate_merge_top512_depends_on_warp_order() {
    // Negative control: the a87123022 decode path. Same candidate SET every time, different top-512.
    let g = gathered_blocks();
    let orders = warp_orders(24);
    let sets: BTreeSet<BTreeSet<i32>> = orders
        .iter()
        .map(|w| merge_unsorted(&g, w).into_iter().collect())
        .collect();
    assert_eq!(sets.len(), 1, "the candidate set itself is order-free");
    let picks: BTreeSet<BTreeSet<i32>> = orders
        .iter()
        .map(|w| mode_b_selection(&merge_unsorted(&g, w)))
        .collect();
    assert!(
        picks.len() > 1,
        "expected warp-order-dependent selections, got {}",
        picks.len()
    );
}

/// W28 `ONECAT_DSV41_LONG_GRAPH_LENS`: unset = none; lengths at or above the long set dropped; bad lists refused.
#[test]
fn long_graph_lens_parse_and_drop_what_the_long_set_covers() {
    use super::long_graph::parse_mid_lens;
    let p = |v: Option<&str>, long: usize| parse_mid_lens(v, 16_384, long);
    for v in [None, Some(""), Some("  ")] {
        assert_eq!(p(v, 1_048_576).unwrap(), [0, 0], "{v:?}");
    }
    assert_eq!(p(Some("262144"), 1_048_576).unwrap(), [262_144, 0]);
    assert_eq!(
        p(Some(" 65536 , 262144 "), 1_048_576).unwrap(),
        [65_536, 262_144]
    );
    // the same list on a 262,144 load: 262,144 is the long set itself
    assert_eq!(p(Some("65536,262144"), 262_144).unwrap(), [65_536, 0]);
    assert_eq!(p(Some("262144"), 262_144).unwrap(), [0, 0]);
    // no long set (switch off, drafting on, short MAX_CONTEXT): nothing
    assert_eq!(p(Some("65536,262144"), 0).unwrap(), [0, 0]);
    for bad in [
        "16384",
        "100",
        "262144,65536",
        "65536,65536",
        "65536,131072,262144",
        "64k",
        "-1",
        "1,",
        "3000000000",
    ] {
        assert!(p(Some(bad), 1_048_576).is_err(), "{bad}");
    }
}
