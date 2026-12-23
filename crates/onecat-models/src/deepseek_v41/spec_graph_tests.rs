// SPDX-License-Identifier: Apache-2.0
// CPU tests of the DSV41 spec graph host side (no GPU): switch, bucket/key choice, kv cap, padding.

use std::collections::HashSet;

use super::*;
use crate::deepseek_v41::spec::{Dsv41Spec, SpecConfig};

fn keys(bucket: usize, k: usize, max_k: usize) -> HashSet<u64> {
    [
        MTP_DRAFT_GRAPH_BASE,
        MTP_VERIFY_GRAPH_BASE,
        MTP_SYNC_GRAPH_BASE,
    ]
    .iter()
    .map(|&base| spec_graph_key(base, bucket, k, max_k))
    .collect()
}

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let v: Vec<(String, String)> = pairs
        .iter()
        .map(|(a, b)| (a.to_string(), b.to_string()))
        .collect();
    move |k| v.iter().find(|(a, _)| a == k).map(|(_, b)| b.clone())
}

fn cfg(mode: &str) -> SpecConfig {
    SpecConfig::parse(env(&[("ONECAT_DSV41_SPEC", mode)])).expect("spec config")
}

#[test]
fn switch_parses_and_defaults_off() {
    assert!(!parse_spec_graphs(None).expect("unset"));
    for v in ["", "0", "off", " 0 "] {
        assert!(!parse_spec_graphs(Some(v)).expect("off"));
    }
    assert!(parse_spec_graphs(Some("1")).expect("on"));
    assert!(parse_spec_graphs(Some("yes")).is_err());
}

#[test]
fn build_allows_graphs_only_for_dspark_with_the_switch() {
    let allow = [("ONECAT_DSV41_SPEC_DSPARK_ALLOW", "1")];
    let on = [
        ("ONECAT_DSV41_SPEC_DSPARK_ALLOW", "1"),
        (ENV_SPEC_GRAPHS, "1"),
    ];
    // Graphs on without the switch: refused, as before.
    assert!(Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, true, env(&allow)).is_err());
    // n-gram with the switch and graphs: refused (its verify stays eager).
    let ngram_on = [(ENV_SPEC_GRAPHS, "1")];
    assert!(Dsv41Spec::build_with(cfg("ngram"), 0, 1, 76, true, true, env(&ngram_on)).is_err());
    // dspark + switch + graphs: graph state present.
    let s = Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, true, env(&on))
        .expect("build")
        .expect("on");
    assert!(s.graphs.is_some());
    // Switch with graphs off: eager rounds, no graph state.
    let s = Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, false, env(&on))
        .expect("build")
        .expect("on");
    assert!(s.graphs.is_none());
    // Switch unset, graphs off: unchanged eager path.
    let s = Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, false, env(&allow))
        .expect("build")
        .expect("on");
    assert!(s.graphs.is_none());
    // A bad value fails the load instead of silently running eager.
    let bad = [
        ("ONECAT_DSV41_SPEC_DSPARK_ALLOW", "1"),
        (ENV_SPEC_GRAPHS, "2"),
    ];
    assert!(Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, true, env(&bad)).is_err());
}

#[test]
fn kv_cap_is_engine_cap_at_most_16384() {
    assert_eq!(spec_graph_kv_cap(262_144), 16_384);
    assert_eq!(spec_graph_kv_cap(16_384), 16_384);
    assert_eq!(spec_graph_kv_cap(8_192), 8_192);
    assert_eq!(spec_graph_kv_cap(0), 1);
}

#[test]
fn round_replays_only_a_fully_captured_tier_under_the_cap() {
    let have = keys(1, 3, 3);
    let has = |key| have.contains(&key);
    let cap = 16_384;
    assert_eq!(plan_graph_round(Some(1), 1, 3, 3, 4_000, cap, has), Ok(1));
    // Exactly at the cap still replays; one past it runs eager.
    assert_eq!(plan_graph_round(Some(1), 1, 3, 3, cap, cap, has), Ok(1));
    assert_eq!(
        plan_graph_round(Some(1), 1, 3, 3, cap + 1, cap, has),
        Err(EagerWhy::OverCap)
    );
    assert_eq!(
        plan_graph_round(None, 1, 3, 3, 100, cap, has),
        Err(EagerWhy::NoBucket)
    );
    // A shorter K (scheduler trims near max_context) has no captured tier.
    assert_eq!(
        plan_graph_round(Some(1), 1, 2, 3, 100, cap, has),
        Err(EagerWhy::Width)
    );
    assert_eq!(
        plan_graph_round(Some(1), 2, 3, 3, 100, cap, has),
        Err(EagerWhy::Batch)
    );
    assert_eq!(
        plan_graph_round(Some(2), 2, 3, 3, 100, cap, has),
        Err(EagerWhy::NotCaptured)
    );
    // Draft and verify present but no sync graph: eager (all three or none).
    let partial: HashSet<u64> = [
        spec_graph_key(MTP_DRAFT_GRAPH_BASE, 1, 3, 3),
        spec_graph_key(MTP_VERIFY_GRAPH_BASE, 1, 3, 3),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        plan_graph_round(Some(1), 1, 3, 3, 100, cap, |key| partial.contains(&key)),
        Err(EagerWhy::NotCaptured)
    );
    // Buckets the drafter cannot hold never replay.
    let big = keys(32, 3, 3);
    assert_eq!(
        plan_graph_round(Some(32), 1, 3, 3, 100, cap, |key| big.contains(&key)),
        Err(EagerWhy::Batch)
    );
}

#[test]
fn round_pads_to_the_bucket() {
    let have = keys(4, 3, 3);
    assert_eq!(
        plan_graph_round(Some(4), 3, 3, 3, 900, 16_384, |key| have.contains(&key)),
        Ok(4)
    );
}

#[test]
fn ctx_rows_pad_with_skipped_rows() {
    let (s, p) = pad_ctx_rows(&[7, 7, -1, 7], &[10, 11, 12, 13], 8).expect("pad");
    assert_eq!(s, vec![7, 7, -1, 7, -1, -1, -1, -1]);
    assert_eq!(p, vec![10, 11, 12, 13, 0, 0, 0, 0]);
    assert!(pad_ctx_rows(&[1, 2], &[1], 4).is_err());
    assert!(pad_ctx_rows(&[1, 2, 3], &[1, 2, 3], 2).is_err());
    assert!(pad_ctx_rows(&[], &[], DSPARK_AUX_MAX_TOKS + 1).is_err());
}

#[test]
fn sync_rows_match_the_eager_commit_rows_then_padding() {
    use crate::deepseek_v41::spec::SpecCommit;
    let commit = SpecCommit {
        phys: vec![0, -1],
        accept_idx: vec![2, 0],
        base_pos: vec![100, 50],
        k1: 4,
        row_stride: 4,
        chat_rows: Vec::new(),
    };
    let (slots, pos) = dspark_commit_rows(&commit);
    let (s, p) = pad_ctx_rows(&slots, &pos, 4 * commit.k1).expect("pad");
    assert_eq!(&s[..8], &[0, 0, 0, -1, -1, -1, -1, -1]);
    assert_eq!(&p[..8], &[100, 101, 102, 103, 50, 51, 52, 53]);
    assert!(s[8..].iter().all(|&x| x == -1));
}

fn decode_step(positions: Vec<i32>, slots: Vec<i32>, num_tokens: i32) -> StepInput {
    let b = positions.len() as i32;
    StepInput {
        token_ids: vec![5; num_tokens.max(0) as usize],
        positions,
        slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        seq_lens: Vec::new(),
        query_start_loc: Vec::new(),
        state_slots: slots,
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: b,
        num_tokens,
        max_q_len: 1,
        max_kv_len: 0,
        is_pure_decode: true,
        prompt_skip: Default::default(),
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

#[test]
fn decode_rows_are_one_per_sequence() {
    let input = decode_step(vec![40, 9], vec![1, 0], 2);
    let (s, p) = decode_ctx_rows(&input, 4).expect("rows");
    assert_eq!(s, vec![1, 0, -1, -1]);
    assert_eq!(p, vec![40, 9, 0, 0]);
    // Not a pure decode step (more tokens than sequences): refused.
    assert!(decode_ctx_rows(&decode_step(vec![40, 9], vec![1, 0], 5), 4).is_err());
    // More sequences than the bucket: refused.
    assert!(decode_ctx_rows(&input, 1).is_err());
}
