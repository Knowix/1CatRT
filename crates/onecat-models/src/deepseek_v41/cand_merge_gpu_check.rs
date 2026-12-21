// SPDX-License-Identifier: Apache-2.0
//! Amendment 3b kernel test (CHECKPOINT-10 section 2): `onecat_attn_mla_index_topk_merge` with `sort_ascending = 1`
//! at the Layer-20 candidate size (DCP 4 x 2,048 pairs in, 2,048 out = the sorted path's buffer limit `kMaxSort`),
//! against an exact CPU reference of the merge contract, on one GPU. No model, no engine.
//!   * every key above the pivot, then pivot ties in (rank, slot) order, output ascending, `-1` padding at the end;
//!   * rows 1 (decode: with sort 0 this row count takes the warp-atomic unsorted kernel) and 81 (> 80: the
//!     streaming kernel either way), three launches each, bit-identical;
//!   * the unsorted kernel (sort 0, rows 1) selects the same SET (its order is not checked: it follows warp timing).
//!
//! Cases per row: take-all (950 blocks, fewer than 2,048 valid), full (8,192 valid, heavy key ties), exactly 2,048.
//! `#[ignore]`: needs a GPU (ONECAT_MERGE_GPU, default 0). Run: `cargo test --release -p onecat-models --lib
//! cand_merge_gpu -- --ignored --nocapture` under evalh gpu-cmd (perf/amend3b/kt-merge.sh).

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceMutPtr, DevicePtr, OnecatMlaTopkMergeDesc, Session};

use super::types::DSV41_CAND_TOPK_BLOCKS;

const DCP: usize = 4;
const TOPK: usize = DSV41_CAND_TOPK_BLOCKS as usize;

/// One row's gathered input, `[rank][slot]`, 0 = empty; a pair is `(key << 32) | id`, key in 1..65535.
fn row_pairs(row: usize) -> Vec<u64> {
    let mut g = vec![0u64; DCP * TOPK];
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ (row as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut rnd = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        s >> 33
    };
    let (per_rank, ties): (usize, u64) = match row % 3 {
        0 => (238, 64),  // take-all: 950 valid blocks over 4 ranks (the 19-long-8k regime)
        1 => (TOPK, 48), // full: 8,192 valid, 48 key values -> large tie group at the pivot
        _ => (512, 16),  // exactly 2,048 valid
    };
    let mut next_id = (row as u64) * 100_000;
    for r in 0..DCP {
        for slot in 0..per_rank {
            let key = 1 + (rnd() % ties) * 1000;
            next_id += 1 + rnd() % 3; // distinct ids, not in slot order
            g[r * TOPK + slot] = (key << 32) | (next_id & 0xFFFF_FFFF);
        }
    }
    g
}

/// The merge contract on the CPU: the selected ids, ascending, `-1`-padded to TOPK.
fn reference(g: &[u64]) -> Vec<i32> {
    let valid: Vec<u64> = g.iter().copied().filter(|&p| p != 0).collect();
    let mut ids: Vec<i32> = if valid.len() <= TOPK {
        valid.iter().map(|&p| p as u32 as i32).collect()
    } else {
        let mut keys: Vec<u32> = valid.iter().map(|&p| (p >> 32) as u32).collect();
        keys.sort_unstable_by(|a, b| b.cmp(a));
        let pivot = keys[TOPK - 1];
        let gt: Vec<i32> = valid
            .iter()
            .filter(|&&p| (p >> 32) as u32 > pivot)
            .map(|&p| p as u32 as i32)
            .collect();
        let need = TOPK - gt.len();
        let eq = valid
            .iter()
            .filter(|&&p| (p >> 32) as u32 == pivot)
            .take(need)
            .map(|&p| p as u32 as i32);
        gt.into_iter().chain(eq).collect()
    };
    ids.sort_unstable();
    ids.resize(TOPK, -1);
    ids
}

/// Gathered layout of the engine: `[rank][row][slot]`.
fn gather(rows: usize, row0: usize) -> Vec<u64> {
    let mut out = vec![0u64; DCP * rows * TOPK];
    for row in 0..rows {
        let g = row_pairs(row0 + row);
        for r in 0..DCP {
            out[(r * rows + row) * TOPK..(r * rows + row + 1) * TOPK]
                .copy_from_slice(&g[r * TOPK..(r + 1) * TOPK]);
        }
    }
    out
}

fn launch(sess: &Session, pairs: &[u64], rows: usize, sort_ascending: i32) -> Result<Vec<i32>> {
    let stream = sess.compute_stream();
    let d_in = sess.alloc_buffer(pairs.len() * 8)?;
    let d_out = sess.alloc_buffer(rows * TOPK * 4)?;
    d_in.copy_from_host_slice(pairs, stream)?;
    ops_mla::attn_mla_index_topk_merge(
        &OnecatMlaTopkMergeDesc {
            gathered_pairs_u64: DevicePtr::from_buf(&d_in).as_typed_ptr::<u64>(),
            out_topk_i32: DeviceMutPtr::from_buf(&d_out).as_typed_mut_ptr::<i32>(),
            num_rows: rows as i32,
            dcp_size: DCP as i32,
            topk: TOPK as i32,
            sort_ascending,
        },
        stream,
    )?;
    let mut out = vec![0i32; rows * TOPK];
    d_out.copy_to_host_slice(&mut out, stream)?;
    ops_mem::stream_sync(stream)?;
    Ok(out)
}

#[test]
#[ignore = "GPU: amendment 3b sorted candidate-merge kernel test (one GPU, seconds)"]
fn cand_merge_gpu_sorted_2048() -> Result<()> {
    let gpu: i32 = std::env::var("ONECAT_MERGE_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let sess = Session::new(gpu)?;
    for (rows, row0) in [(1usize, 0usize), (1, 1), (1, 2), (81, 3)] {
        let pairs = gather(rows, row0);
        let want: Vec<i32> = (0..rows)
            .flat_map(|row| reference(&row_pairs(row0 + row)))
            .collect();
        let runs: Vec<Vec<i32>> = (0..3)
            .map(|_| launch(&sess, &pairs, rows, 1))
            .collect::<Result<_>>()?;
        for (i, got) in runs.iter().enumerate() {
            let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!(
                "sorted rows {rows} (first case {}) launch {i}: {bad} of {} entries differ from the reference",
                row0 % 3,
                want.len()
            );
            ensure!(
                bad == 0,
                "sorted merge differs from the reference (rows {rows}, row0 {row0}, launch {i})"
            );
        }
        if rows == 1 {
            let mut un = launch(&sess, &pairs, 1, 0)?;
            un.sort_unstable();
            let n_valid = un.iter().filter(|&&x| x >= 0).count();
            let mut w: Vec<i32> = want.iter().copied().filter(|&x| x >= 0).collect();
            w.sort_unstable();
            let un_set: Vec<i32> = un.into_iter().filter(|&x| x >= 0).collect();
            println!(
                "unsorted rows 1 (case {}): {n_valid} valid, same set as sorted: {}",
                row0 % 3,
                un_set == w
            );
            ensure!(
                un_set == w,
                "unsorted merge selects a different set (row0 {row0})"
            );
        }
    }
    println!("cand_merge_gpu_sorted_2048: PASS");
    Ok(())
}
