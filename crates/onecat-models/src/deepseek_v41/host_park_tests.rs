// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — byte identity of the packed host copies, without a GPU: the device buffers are
// host vectors, the copies are the same `Segment` lists the rank runs.

use super::super::spec::SpecSlots;
use super::*;
use onecat_plan::LatentFormat;

/// Compressed caches of the 40-layer model: KV sources 2, 8, 14 (ratio 2) and 20 (ratio 1).
const RATIOS: [i32; 4] = [2, 2, 2, 1];
const LAYERS: usize = 40;
/// Every latent format, with the INT8 and the packed index key.
const FMTS: [Dsv41KvFormat; 6] = [
    Dsv41KvFormat::INT8,
    fmt(LatentFormat::Fp4, false),
    fmt(LatentFormat::Fp4RopeInt8, false),
    fmt(LatentFormat::Int8, true),
    fmt(LatentFormat::Fp4, true),
    fmt(LatentFormat::Fp4RopeInt8, true),
];

const fn fmt(latent: LatentFormat, key_fp4: bool) -> Dsv41KvFormat {
    Dsv41KvFormat { latent, key_fp4 }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn fill(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 32) as u8).collect()
    }
    /// `n` distinct values below `limit`.
    fn pick(&mut self, n: usize, limit: usize) -> Vec<usize> {
        let mut out = Vec::new();
        while out.len() < n {
            let v = self.next() as usize % limit;
            if !out.contains(&v) {
                out.push(v);
            }
        }
        out
    }
}

fn to_host(dev: &[Vec<u8>], host: &mut [u8], segments: &[Segment]) {
    for s in segments {
        host[s.host_off..s.host_off + s.bytes]
            .copy_from_slice(&dev[s.buf][s.device_off..s.device_off + s.bytes]);
    }
}

fn from_host(dev: &mut [Vec<u8>], host: &[u8], segments: &[Segment]) {
    for s in segments {
        dev[s.buf][s.device_off..s.device_off + s.bytes]
            .copy_from_slice(&host[s.host_off..s.host_off + s.bytes]);
    }
}

fn assert_packed(segments: &[Segment]) {
    let mut at = 0;
    for s in segments {
        assert_eq!(s.host_off, at, "no gap and no overlap in the host slot");
        assert!(s.bytes > 0);
        at += s.bytes;
    }
}

#[test]
fn sizes_match_the_load_log() {
    // `bytes_per_phys_block=27200` (sf9-r2 load log); 40 rings + 3 compressor states per snapshot.
    let bytes = [27_200, 16_960, 18_240, 24_480, 14_240, 15_520];
    for (fmt, bytes) in FMTS.into_iter().zip(bytes) {
        let kv = block_segments(&RATIOS, 16, fmt, 3);
        assert_packed(&kv);
        assert_eq!(total_bytes(&kv), bytes);
        assert_eq!(
            total_bytes(&kv),
            super::super::win_rings::kv_bytes_per_phys_block(&RATIOS, 16, fmt)
        );
    }
    let st = state_segments(LAYERS, 3, 1);
    assert_packed(&st);
    assert_eq!(total_bytes(&st), 40 * 147_456 + 3 * 4_096);
}

#[test]
fn device_ranges_tile_each_buffer_in_block_and_slot_order() {
    // KV row `block * 16 + i` lives at compressed row `(block * 16 + i) / ratio`: no gap, no overlap.
    for (fmt, n) in FMTS.into_iter().flat_map(|f| (0..5).map(move |n| (f, n))) {
        for (a, b) in block_segments(&RATIOS, 16, fmt, n)
            .iter()
            .zip(block_segments(&RATIOS, 16, fmt, n + 1))
            .chain(
                state_segments(LAYERS, 3, n)
                    .iter()
                    .zip(state_segments(LAYERS, 3, n + 1)),
            )
        {
            assert_eq!(a.device_off, n * a.bytes);
            assert_eq!((a.buf, a.bytes), (b.buf, b.bytes));
            assert_eq!(b.device_off, a.device_off + a.bytes);
        }
    }
}

#[test]
fn a_conversation_restored_into_other_blocks_is_byte_identical() {
    const POOL: usize = 48;
    const N: usize = 11;
    for (fmt, dcp) in FMTS.into_iter().flat_map(|f| [(f, 1usize), (f, 4)]) {
        let mut rng = Rng(0x9E37_79B9 + dcp as u64);
        let src = rng.pick(N, POOL);
        // Restores keep the shard of a block (`alloc_block_for_dcp_shard`).
        let mut dst: Vec<usize> = Vec::new();
        for &vb in &src {
            let v = (0..POOL)
                .rev()
                .find(|v| v % dcp == vb % dcp && !dst.contains(v))
                .unwrap();
            dst.push(v);
        }
        assert_ne!(src, dst);
        let mut owners = [0; N];
        for rank in 0..dcp {
            let mut dev: Vec<Vec<u8>> = block_segments(&RATIOS, 16, fmt, 0)
                .iter()
                .map(|s| rng.fill(s.bytes * POOL / dcp))
                .collect();
            let before = dev.clone();
            let mut host = vec![vec![0u8; 40 * fmt.comp_row_bytes()]; N];
            for (i, &vb) in src.iter().enumerate() {
                if let Some(p) = owned_block(vb, dcp, rank) {
                    to_host(&dev, &mut host[i], &block_segments(&RATIOS, 16, fmt, p));
                    owners[i] += 1;
                }
            }
            // Another conversation overwrites the whole pool.
            for b in &mut dev {
                *b = rng.fill(b.len());
            }
            let noise = dev.clone();
            for (i, &vb) in dst.iter().enumerate() {
                if let Some(p) = owned_block(vb, dcp, rank) {
                    from_host(&mut dev, &host[i], &block_segments(&RATIOS, 16, fmt, p));
                }
            }
            for phys in 0..POOL / dcp {
                let vb = phys * dcp + rank;
                let now = block_segments(&RATIOS, 16, fmt, phys);
                let (want, at) = match dst.iter().position(|&d| d == vb) {
                    Some(i) => (&before, src[i] / dcp),
                    None => (&noise, phys),
                };
                for (n, w) in now.iter().zip(block_segments(&RATIOS, 16, fmt, at)) {
                    assert_eq!(
                        dev[n.buf][n.device_off..n.device_off + n.bytes],
                        want[w.buf][w.device_off..w.device_off + w.bytes],
                        "dcp {dcp} rank {rank} block {vb} buffer {}",
                        n.buf
                    );
                }
            }
        }
        assert!(owners.iter().all(|&o| o == 1), "one owner per block");
    }
}

#[test]
fn a_snapshot_restored_into_another_slot_is_byte_identical_and_touches_no_other_slot() {
    const SLOTS: usize = 7;
    let (layers, c2) = (3, 2);
    let mut rng = Rng(42);
    let mut dev: Vec<Vec<u8>> = state_segments(layers, c2, 0)
        .iter()
        .map(|s| rng.fill(s.bytes * SLOTS))
        .collect();
    let before = dev.clone();
    let mut host = vec![0u8; total_bytes(&state_segments(layers, c2, 0))];
    to_host(&dev, &mut host, &state_segments(layers, c2, 5));
    from_host(&mut dev, &host, &state_segments(layers, c2, 2));
    for slot in 0..SLOTS {
        let from = if slot == 2 { 5 } else { slot };
        for (n, w) in state_segments(layers, c2, slot)
            .iter()
            .zip(state_segments(layers, c2, from))
        {
            assert_eq!(
                dev[n.buf][n.device_off..n.device_off + n.bytes],
                before[w.buf][w.device_off..w.device_off + w.bytes]
            );
        }
    }
}

#[test]
fn drafting_mode_slots_map_to_the_physical_snapshot_slots() {
    // M11: 1 request, K = 4, 5 snapshot slots. The sf9-r2 log shows scheduler slots 9..13.
    let logical = SpecSlots::new(1, 4, 5).logical_prefix_start() as usize;
    assert_eq!(logical, 9);
    let physical = 2; // 1 active + 1 dummy
    let map = |s| physical_snapshot_slot(s, logical, physical, 5);
    assert_eq!(map(9).unwrap(), 2);
    assert_eq!(map(13).unwrap(), 6);
    assert!(map(8).is_err(), "never an active or candidate slot");
    assert!(map(14).is_err());
    // Plain mode: the same numbers on both sides.
    assert_eq!(physical_snapshot_slot(3, 2, 2, 84).unwrap(), 3);
}

#[test]
fn refilled_blocks_are_reported_once() {
    assert!(take_kv_refilled().is_empty());
    KV_REFILLED.with_borrow_mut(|v| v.extend([7, 3]));
    assert_eq!(take_kv_refilled(), [7, 3]);
    assert!(take_kv_refilled().is_empty());
}

/// The body of `fn name` in `src`.
fn body<'a>(src: &'a str, name: &str) -> &'a str {
    let (_, rest) = src.split_once(&format!("fn {name}(")).unwrap();
    rest.split_once("\n    }\n").unwrap().0
}

/// Blocks refilled from host RAM are written outside a step, and also ahead of a step that restores no state,
/// so everything that tracks pool blocks by id must hear of them before any step. The tracks own device
/// buffers and cannot be built here, so this reads the source; `park_chat_tests.rs` of the engine crate runs
/// the scheduler.
#[test]
fn every_step_first_tells_the_block_tracks_what_was_refilled() {
    let note = body(include_str!("host_park.rs"), "park_note_refilled");
    assert!(note.contains("self.localkv.track = keep_after_refill("));
    assert!(note.contains("self.localcopy.pool_refilled("));
    let forward = include_str!("forward.rs");
    for (name, first_use) in [
        ("prepare_step", "self.prepare_step_phys("),
        ("prepare_graph_replay", "self.localcopy.plan_step("),
        ("restore_gdn_states", "self.copy_prefix_state_slots("),
    ] {
        let b = body(forward, name);
        let at = |s: &str| b.find(s).unwrap_or_else(|| panic!("{s} missing in {name}"));
        assert!(at("self.park_note_refilled()") < at(first_use), "{name}");
    }
}
