// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w21-relax — one-GPU check of `onecat_spec_relax_stats_fp16` against the CPU
// reference (`spec_relax_tests.rs::ref_shard`).
//
// Opt-in (does nothing otherwise): `ONECAT_SPEC_RELAX_GPU=<device>`. Shards of 32,320 FP16 logits
// (DeepSeek-V4.1's TP4 vocab shard) and a few smaller ones; random, peaked, tied, with -inf and
// NaN entries; drafts inside and outside the shard at offsets 0 / 32,320 / 96,960:
//   - top-1 / top-2 (value, id) and the draft logit bit-identical to the reference;
//   - the two sums within 2e-5 relative (FP32 kernel vs f64 reference);
//   - two launches give the same bytes (deterministic).
// Prints one TSV line per case.

use anyhow::{Result, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::spec as ops_spec;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_weights::gguf_dequant::{f16_to_f32, f32_to_f16};

use super::tests::{Rng, ref_shard};
use super::*;

fn case_rows(rng: &mut Rng, kind: &str, v: usize, rows: usize) -> Vec<Vec<u16>> {
    (0..rows)
        .map(|r| {
            (0..v)
                .map(|j| {
                    let base = rng.unit() * 8.0 - 12.0;
                    let x = match kind {
                        "peaked" if j % 997 == 3 => base + rng.unit() * 14.0,
                        "tied" if j % 4093 == 7 => 9.5,
                        "special" if j == (r * 31) % v => f32::NEG_INFINITY,
                        "special" if j == (r * 17 + 5) % v => f32::NAN,
                        "special" if j == (r * 13 + 9) % v => 6.0,
                        _ => base,
                    };
                    f32_to_f16(x)
                })
                .collect()
        })
        .collect()
}

#[test]
fn spec_relax_stats_kernel_matches_the_cpu_reference() -> Result<()> {
    let Some(dev) = std::env::var("ONECAT_SPEC_RELAX_GPU")
        .ok()
        .and_then(|v| v.trim().parse::<i32>().ok())
    else {
        eprintln!("skip: ONECAT_SPEC_RELAX_GPU not set");
        return Ok(());
    };
    let sess = Session::new(dev)?;
    let stream = sess.compute_stream();
    let mut rng = Rng(0x5EED_0021_2112_2026);
    let mut cases = 0;
    for &(v, rows, offset) in &[
        (32_320usize, 5usize, 0i32),
        (32_320, 5, 32_320),
        (32_320, 20, 96_960),
        (32_320, 1, 64_640),
        (4096, 3, 0),
        (777, 2, 1000),
    ] {
        for kind in ["random", "peaked", "tied", "special"] {
            let data = case_rows(&mut rng, kind, v, rows);
            let flat: Vec<u16> = data.iter().flatten().copied().collect();
            let drafts: Vec<i32> = (0..rows)
                .map(|r| match r % 4 {
                    0 => -1,
                    1 => offset + (rng.next() % v as u64) as i32,
                    2 => offset + v as i32 + 3, // owned by another rank
                    _ => offset + ((r * 17 + 5) % v) as i32, // a NaN cell in "special"
                })
                .collect();
            let d_logits = sess.alloc_zeroed(flat.len() * 2, stream)?;
            let d_ids = sess.alloc_zeroed(rows * 4, stream)?;
            let d_out = sess.alloc_zeroed(rows * RELAX_STATS * 4, stream)?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_logits), &flat, stream)?;
            ops_mem::memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&d_ids), &drafts, stream)?;
            let mut runs = Vec::new();
            for _ in 0..2 {
                ops_spec::spec_relax_stats_fp16(
                    DevicePtr::from_buf(&d_logits),
                    DevicePtr::from_buf(&d_ids),
                    DeviceMutPtr::from_buf(&d_out),
                    rows as i32,
                    v as i32,
                    offset,
                    stream,
                )?;
                let mut out = vec![0f32; rows * RELAX_STATS];
                ops_mem::memcpy_d2h_slice_async(&mut out, DevicePtr::from_buf(&d_out), stream)?;
                ops_mem::stream_sync(stream)?;
                runs.push(out);
            }
            let bits = |o: &[f32]| o.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            ensure!(
                bits(&runs[0]) == bits(&runs[1]),
                "{kind} v={v}: two launches differ"
            );
            let mut worst = 0f64;
            for (r, row) in data.iter().enumerate() {
                let vals: Vec<f32> = row.iter().map(|&h| f16_to_f32(h)).collect();
                let want = ref_shard(&vals, offset, drafts[r]);
                let got = &runs[0][r * RELAX_STATS..(r + 1) * RELAX_STATS];
                for i in [0usize, 1, 2, 3, 6] {
                    ensure!(
                        got[i].to_bits() == want[i].to_bits(),
                        "{kind} v={v} off={offset} row {r} field {i}: gpu {:?} ({:#x}) cpu {:?} ({:#x})",
                        got[i],
                        got[i].to_bits(),
                        want[i],
                        want[i].to_bits()
                    );
                }
                for i in [4usize, 5] {
                    let (g, w) = (f64::from(got[i]), f64::from(want[i]));
                    let rel = (g - w).abs() / w.abs().max(1e-6);
                    worst = worst.max(rel);
                    ensure!(
                        rel < 2e-5,
                        "{kind} v={v} row {r} sum {i}: gpu {g} cpu {w} rel {rel:e}"
                    );
                }
            }
            cases += 1;
            println!(
                "relax_stats_gpu\t{kind}\tv={v}\trows={rows}\toffset={offset}\tok\tworst_sum_rel={worst:.3e}"
            );
        }
    }
    println!("relax_stats_gpu\tALL\tcases={cases}\tPASS");
    Ok(())
}
