// SPDX-License-Identifier: Apache-2.0
// CPU tests of the EXL3 DSpark drafter (optb/spec): ctx-commit row mask, a ring model over many
// rounds (no rejected position ever lands in the ring), the Col main_proj gather layout, and,
// with `MIA_EXL3_DIR` set, the loader's names and raw conversions against the real checkpoint.

use std::collections::BTreeMap;

use super::*;
use crate::deepseek_v41::types::DSPARK_RING_LEN;
use onecat_exl3::mtp::plan_mtp_rank;
use onecat_exl3::mtp_raw::read_raw_job;

fn commit(phys: &[i32], acc: &[i32], base: &[i32], k1: usize) -> SpecCommit {
    SpecCommit {
        phys: phys.to_vec(),
        accept_idx: acc.to_vec(),
        base_pos: base.to_vec(),
        k1,
    }
}

#[test]
fn commit_rows_keep_the_anchor_and_accepted_drafts_only() {
    // seq 0: 2 of 3 accepted; seq 1 finished (-1); seq 2: none accepted.
    let (slots, pos) = dspark_commit_rows(&commit(&[4, -1, 0], &[2, 3, 0], &[100, 7, 50], 4));
    assert_eq!(slots, vec![4, 4, 4, -1, -1, -1, -1, -1, 0, -1, -1, -1]);
    assert_eq!(pos, vec![100, 101, 102, 103, 7, 8, 9, 10, 50, 51, 52, 53]);
}

/// Ring of one slot: index `pos % 256` -> position written there.
type Ring = BTreeMap<(i32, i32), i32>;

fn apply(ring: &mut Ring, slots: &[i32], pos: &[i32]) {
    for (&s, &p) in slots.iter().zip(pos) {
        if s >= 0 {
            ring.insert((s, p % DSPARK_RING_LEN), p);
        }
    }
}

/// What the draft attention reads for anchor `a`: positions `[a - 256, a)`. Each present entry must
/// be exactly that position (a rejected one aliases an old position), and `a - 1` must be present.
fn ring_ok(ring: &Ring, slot: i32, anchor: i32) -> bool {
    let lo = (anchor - DSPARK_RING_LEN).max(0);
    for p in lo..anchor {
        match ring.get(&(slot, p % DSPARK_RING_LEN)) {
            Some(&q) if q != p => return false,
            None if p == anchor - 1 => return false,
            _ => {}
        }
    }
    true
}

fn run_rounds(mask: bool) -> bool {
    let (b, k) = (3usize, 5usize);
    let mut ring = Ring::new();
    let mut base: Vec<i32> = vec![300, 17, 1000];
    // Prefill: the last <= 128 prompt tokens (positions < base) of each sequence.
    for (s, &l) in base.iter().enumerate() {
        let pos: Vec<i32> = ((l - 128).max(0)..l).collect();
        apply(&mut ring, &vec![s as i32; pos.len()], &pos);
    }
    let mut x = 12345u64;
    for _ in 0..2000 {
        for (s, &a) in base.iter().enumerate() {
            if !ring_ok(&ring, s as i32, a) {
                return false;
            }
        }
        let acc: Vec<i32> = (0..b)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 33) % (k as u64 + 1)) as i32
            })
            .collect();
        let phys: Vec<i32> = (0..b as i32).collect();
        let c = commit(&phys, &acc, &base, k + 1);
        let (slots, pos) = if mask {
            dspark_commit_rows(&c)
        } else {
            // Negative control: every verify row committed.
            let all = commit(&phys, &[k as i32; 3], &base, k + 1);
            dspark_commit_rows(&all)
        };
        apply(&mut ring, &slots, &pos);
        for (i, a) in base.iter_mut().enumerate() {
            *a += acc[i] + 1; // accepted drafts + the verify's own (bonus) token
        }
    }
    true
}

#[test]
fn ring_never_holds_a_rejected_position_over_2000_rounds() {
    assert!(run_rounds(true));
    // Committing the rejected rows too breaks the ring (the check has teeth).
    assert!(!run_rounds(false));
}

#[test]
fn col_gather_lays_rank_slices_out_row_major() {
    let (tp, hidden, rows) = (4usize, 5120usize, 7usize);
    let cols = hidden / tp;
    let mut seen = vec![false; rows * hidden];
    for row in 0..rows {
        // all_gather of `cols` elements writes rank r at dst + r * cols elements.
        let dst = col_gather_dst_offset(row, 0, cols, tp);
        for r in 0..tp {
            assert_eq!(dst + r * cols * 2, col_gather_dst_offset(row, r, cols, tp));
            let e0 = col_gather_dst_offset(row, r, cols, tp) / 2;
            // Element e0 + c of row-major [rows, hidden] is output feature r * cols + c of `row`.
            assert_eq!(e0, row * hidden + r * cols);
            for c in 0..cols {
                assert!(!seen[e0 + c]);
                seen[e0 + c] = true;
            }
        }
    }
    assert!(seen.iter().all(|&v| v));
}

#[test]
fn expected_names_cover_every_drafter_layer_field() {
    let (raw, dense) = dspark_expected_names();
    assert_eq!(raw.len(), MTP_LAYERS * 13 + 4);
    assert_eq!(dense.len(), MTP_LAYERS * 7 + 1);
}

/// With `MIA_EXL3_DIR` (the Mia checkpoint): the plan of every TP4 rank produces exactly the names
/// the loader reads, markov_head is the lm_head vocab shard, and every raw tensor converts.
#[test]
fn real_checkpoint_plan_matches_the_loader() {
    let Some(dir) = std::env::var_os("MIA_EXL3_DIR") else {
        eprintln!("MIA_EXL3_DIR unset: skipped");
        return;
    };
    let st = onecat_exl3::dsv41::open_dsv41_text(Path::new(&dir)).unwrap();
    let (want_raw, want_dense) = dspark_expected_names();
    let (tp, vocab) = (4usize, 129_280usize);
    for rank in 0..tp {
        let plan = plan_mtp_rank(&st, tp, rank, MainProjSplit::Col).unwrap();
        let raw: BTreeSet<String> = plan.raw_jobs.iter().map(|j| j.canonical.clone()).collect();
        let dense: BTreeSet<String> = plan
            .dense_jobs
            .iter()
            .map(|j| j.canonical.clone())
            .collect();
        assert_eq!(raw, want_raw, "rank {rank} raw");
        assert_eq!(dense, want_dense, "rank {rank} dense");
        let head = plan
            .raw_jobs
            .iter()
            .find(|j| j.canonical == "markov_head.weight")
            .unwrap();
        assert_eq!(head.rows, rank * vocab / tp..(rank + 1) * vocab / tp);
        let mp = plan
            .dense_jobs
            .iter()
            .find(|j| j.canonical == "main_proj")
            .unwrap();
        assert_eq!(mp.dst_rows * tp, 5120, "main_proj Col rows");
        assert_eq!(mp.k, 3 * 5120);
        // Raw conversions (overflow is an error): every job on rank 0, the vocab shard elsewhere.
        for job in &plan.raw_jobs {
            if rank == 0 || job.canonical == "markov_head.weight" {
                let bytes = read_raw_job(&st, job)
                    .unwrap_or_else(|e| panic!("rank {rank} {}: {e:#}", job.canonical));
                assert_eq!(bytes.len() as u64, job.device_bytes);
            }
        }
    }
    eprintln!("real checkpoint: 4 ranks, names and raw conversions OK");
}
