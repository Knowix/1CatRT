// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29 — the DSpark drafter's real load into the loan's region (CPU, fake device library with VMM).
//
// Needs a checkpoint stand-in in `W29_DSPARK_CKPT` (the real `mtp-*` shard headers: names, dtypes, shapes,
// offsets; data zero, `mul1` set; lab-notes optb/lend-drafter/cp74-spill/mkckpt.py) and a device library whose
// VMM calls work on host memory; ignored otherwise. The loader runs exactly as on the cards (kernels are no-ops
// in the fake library), so the region sees the real sequence of allocations and frees.

use std::path::PathBuf;

use onecat_ops::{Session, SubAlloc, VmmRange, vmm_granularity, with_alloc_redirect};

use super::super::dense_fmt::Dsv41DenseFormat;
use super::super::spec_lend_vmm::LEND_REGION_SLACK_BYTES;
use super::dspark_exl3_device_load;

fn ckpt() -> Option<PathBuf> {
    std::env::var_os("W29_DSPARK_CKPT").map(PathBuf::from)
}

/// L0 2026-12-22 (CP-74): 70.3 MiB of the drafter per rank went to ordinary VRAM although the region was larger
/// than the weights. Every rank of TP4 must load into a region of exactly what the plan asks for (weights + slack,
/// rounded to the granularity) without a spilled byte.
#[test]
#[ignore = "needs W29_DSPARK_CKPT and a fake device library with VMM"]
fn the_drafter_loads_into_its_region_without_spilling() {
    let Some(dir) = ckpt() else {
        eprintln!("W29_DSPARK_CKPT unset: skipped");
        return;
    };
    let sess = Session::new(0).unwrap();
    let gran = vmm_granularity(0).expect("a device library with VMM");
    let st = onecat_exl3::dsv41::open_dsv41_text(&dir).unwrap();
    let format = Dsv41DenseFormat::select(true, None).unwrap();
    let mut report = Vec::new();
    for rank in 0..4 {
        let plan =
            onecat_exl3::mtp::plan_mtp_rank(&st, 4, rank, onecat_exl3::mtp::MainProjSplit::Col)
                .unwrap();
        let weights = plan.bytes.total() as usize;
        let need = weights + LEND_REGION_SLACK_BYTES as usize;
        let region_bytes = need.div_ceil(gran) * gran;
        let region = VmmRange::reserve(0, region_bytes).unwrap();
        let sub = SubAlloc::new(&region, 0, region_bytes).unwrap();
        let dev = with_alloc_redirect(&sub, || {
            dspark_exl3_device_load(&sess, &dir, (4, rank), format, false, sess.compute_stream())
        })
        .unwrap()
        .unwrap();
        // Name what lies outside the region.
        let (lo, hi) = (region.base_u64(), region.base_u64() + region_bytes as u64);
        let outside = |p: *const std::ffi::c_void| !(lo..hi).contains(&(p as u64));
        let mut out = Vec::new();
        for (l, ex) in dev.experts.iter().enumerate() {
            for (part, b) in &ex.parts {
                if !b.is_empty() && outside(b.as_ptr()) {
                    out.push(format!("layers.{l} experts {part:?} {} B", b.len()));
                }
            }
        }
        for b in dev.raw_bufs.iter().chain(dev.dense.owned_buffers()) {
            if !b.is_empty() && outside(b.as_ptr()) {
                out.push(format!("a dense or raw buffer of {} B", b.len()));
            }
        }
        let line = format!(
            "rank {rank}: weights {weights} region {region_bytes} used {} high {} spilled {} outside {out:?}",
            sub.used(),
            sub.high_water(),
            sub.spilled()
        );
        eprintln!("W29 {line}");
        report.push((
            rank,
            sub.spilled(),
            (sub.used(), sub.high_water()),
            weights,
            line,
        ));
        drop(dev);
        assert_eq!(sub.used(), 0, "everything given back");
    }
    for (rank, spilled, (used, high), weights, line) in &report {
        assert_eq!(*spilled, 0, "rank {rank} spilled: {line}");
        assert!(*used <= weights + 4 * 1024 * 1024, "{line}");
        // No load temporary ever took region room (high water = what stays).
        assert_eq!(high, used, "a temporary used the region: {line}");
    }
}
