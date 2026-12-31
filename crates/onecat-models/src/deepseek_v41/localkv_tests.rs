// SPDX-License-Identifier: Apache-2.0
// CPU tests for the W13 lever-3 local-KV planner (`localkv_plan.rs`). No GPU.
//
// The address proof models the two kernels that touch the compressed cache, with the arithmetic copied
// from `csrc/sm70/kernels/attention/`:
//   - `mla_paged_latent_write_int8_kernel` (mla_dcp_int8.cu): row `pb * (bs / ratio) + (pos % bs) / ratio`
//     of block `pb = mla_dcp_filter_block(table[pos / bs], ...)`, only when `(pos + 1) % ratio == 0`;
//   - `mla_dcp_compact_keys` (mla_dcp_int8_common.cuh): for top-k index `tk < (pos + 1) / ratio`,
//     row `pb * comp_bs + tk % comp_bs` of `pb = mla_dcp_filter_block(table[tk / comp_bs], ...)`, kept in
//     top-k order.
// "Today" = shard s's own cache written and read with dcp_rank = s and the original table on rank s.
// "Emulated" = rank r: s == r on its main cache with the original table; s != r on the shared shadow
// with the remapped table. The test compares, for every rank r, shard s and query, the sequence of row
// contents the attention would read (0 differences required), and checks that two negative controls
// (plausible remap bugs) are caught.

use super::localkv_plan::*;
use onecat_plan::{Dsv41KvFormat, LatentFormat};

fn filter_block(vb: i32, mask: i32, shift: u32, rank: i32, vdummy: i32, pdummy: i32) -> i32 {
    if vb < 0 {
        return -1;
    }
    if vb == vdummy {
        return pdummy;
    }
    if mask == 0 {
        return vb;
    }
    if (vb & mask) == rank { vb >> shift } else { -1 }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Planner,
    /// Negative control 1: a separate `j` counter per foreign shard into the shared shadow (collides).
    PerShardCounter,
    /// Negative control 2: remap without the owner bits (the kernels then filter the block out).
    DropOwnerBits,
}

const BS: i32 = 16;
const DCP: i32 = 4;
const MASK: i32 = DCP - 1;
const SHIFT: u32 = 2;
const PHYS_PER_SHARD: i32 = 4096;
const VDUMMY: i32 = PHYS_PER_SHARD * DCP; // usable virtual blocks, as in init.rs
const PDUMMY: i32 = PHYS_PER_SHARD;

/// Write model: `cache[row] = pos` for every compressed position in [from, to) of the step.
#[allow(clippy::too_many_arguments)]
fn write_rows(
    cache: &mut Vec<i64>,
    collisions: &mut usize,
    table: &[i32],
    from: i32,
    to: i32,
    ratio: i32,
    rank: i32,
    pdummy: i32,
) {
    let comp_bs = BS / ratio;
    for pos in from..to {
        if (pos + 1) % ratio != 0 {
            continue;
        }
        let pb = filter_block(
            table[(pos / BS) as usize],
            MASK,
            SHIFT,
            rank,
            VDUMMY,
            pdummy,
        );
        if pb < 0 {
            continue;
        }
        let row = (pb * comp_bs + (pos % BS) / ratio) as usize;
        if row >= cache.len() {
            cache.resize(row + 1, -1);
        }
        if cache[row] >= 0 && cache[row] != pos as i64 {
            *collisions += 1;
        }
        cache[row] = pos as i64;
    }
}

/// Read model: the row contents shard `rank` gathers for one query, in top-k order.
fn read_rows(
    cache: &[i64],
    table: &[i32],
    qpos: i32,
    topk: &[i32],
    ratio: i32,
    rank: i32,
    pdummy: i32,
) -> Vec<i64> {
    let comp_bs = BS / ratio;
    let limit = (qpos + 1) / ratio;
    let mut out = Vec::new();
    for &tk in topk {
        if tk < 0 || tk >= limit {
            continue;
        }
        let lb = (tk / comp_bs) as usize;
        if lb >= table.len() {
            continue;
        }
        let pb = filter_block(table[lb], MASK, SHIFT, rank, VDUMMY, pdummy);
        if pb < 0 {
            continue;
        }
        let row = (pb * comp_bs + tk % comp_bs) as usize;
        out.push(cache.get(row).copied().unwrap_or(-1));
    }
    out
}

fn alt_remap(row: &[i32], nb: usize, rank: i32, mode: Mode) -> Vec<i32> {
    let mut out = row.to_vec();
    let mut per = [0i32; 4];
    let mut j = 0i32;
    for (lb, &vb) in row.iter().enumerate().take(nb) {
        let owner = vb & MASK;
        if owner == rank {
            continue;
        }
        out[lb] = match mode {
            Mode::PerShardCounter => {
                per[owner as usize] += 1;
                ((per[owner as usize] - 1) << SHIFT) | owner
            }
            _ => {
                j += 1;
                (j - 1) << SHIFT
            }
        };
    }
    out
}

/// One sequence prefilled in chunks; returns (keys compared, differing keys + write collisions).
fn simulate(seed: u64, ratio: i32, seq_len: i32, chunk: i32, mode: Mode) -> (usize, usize) {
    let mut rng = Rng(seed | 1);
    let nb = (seq_len as usize).div_ceil(BS as usize);
    let mbps = nb + 3;
    // Random owners; unique physical block per owner; tail entries are the virtual dummy.
    let mut used = vec![std::collections::HashSet::new(); DCP as usize];
    let mut table = vec![VDUMMY; mbps];
    for e in table.iter_mut().take(nb) {
        let owner = rng.below(DCP as u64) as i32;
        let phys = loop {
            let p = rng.below(PHYS_PER_SHARD as u64) as i32;
            if used[owner as usize].insert(p) {
                break p;
            }
        };
        *e = (phys << SHIFT) | owner;
    }
    let mut today: Vec<Vec<i64>> = vec![Vec::new(); DCP as usize];
    let mut main: Vec<Vec<i64>> = vec![Vec::new(); DCP as usize];
    let mut shadow: Vec<Vec<i64>> = vec![Vec::new(); DCP as usize];
    let mut tracks: Vec<Option<Track>> = vec![None; DCP as usize];
    let (mut checked, mut bad, mut short_chunks) = (0usize, 0usize, 0usize);
    let mut p0 = 0;
    while p0 < seq_len {
        let n = chunk.min(seq_len - p0);
        let positions: Vec<i32> = (p0..p0 + n).collect();
        let seq_lens = [p0 + n];
        let slots = [7];
        for s in 0..DCP {
            write_rows(
                &mut today[s as usize],
                &mut bad,
                &table,
                p0,
                p0 + n,
                ratio,
                s,
                PDUMMY,
            );
        }
        // Queries of this chunk: random top-k over the visible compressed rows.
        let mut queries = Vec::new();
        for _ in 0..8 {
            let q = p0 + rng.below(n as u64) as i32;
            let limit = (q + 1) / ratio;
            let k = 64.min(limit.max(1));
            let topk: Vec<i32> = (0..k)
                .map(|_| rng.below(limit.max(1) as u64) as i32)
                .collect();
            queries.push((q, topk));
        }
        for r in 0..DCP {
            let g = Geometry {
                block_size: BS,
                dcp_size: DCP,
                dcp_rank: r,
                virtual_dummy_block: VDUMMY,
                cap_blocks: 1 << 16,
            };
            let view = StepView {
                num_seqs: 1,
                num_tokens: n,
                max_q_len: n,
                is_pure_decode: false,
                positions: &positions,
                seq_lens: &seq_lens,
                state_slots: &slots,
                block_table: &table,
                max_blocks_per_seq: mbps as i32,
            };
            let remapped = match mode {
                Mode::Planner => match plan_step(&view, &g, tracks[r as usize].as_ref()) {
                    Plan::Use { table: t, next, .. } => {
                        tracks[r as usize] = Some(next);
                        t
                    }
                    // A chunk of < LOCALKV_MIN_Q_LEN tokens (e.g. 16,385 = 32 x 512 + 1) is decode-like:
                    // today's path (main cache only, nothing to compare), and the track is dropped.
                    Plan::NotPrefill { invalidate: true } if n < LOCALKV_MIN_Q_LEN => {
                        tracks[r as usize] = None;
                        write_rows(
                            &mut main[r as usize],
                            &mut bad,
                            &table,
                            p0,
                            p0 + n,
                            ratio,
                            r,
                            PDUMMY,
                        );
                        short_chunks += 1;
                        continue;
                    }
                    other => panic!("planner refused a clean prefill chunk: {other:?}"),
                },
                m => alt_remap(&table, nb, r, m),
            };
            write_rows(
                &mut main[r as usize],
                &mut bad,
                &table,
                p0,
                p0 + n,
                ratio,
                r,
                PDUMMY,
            );
            for s in (0..DCP).filter(|&s| s != r) {
                write_rows(
                    &mut shadow[r as usize],
                    &mut bad,
                    &remapped,
                    p0,
                    p0 + n,
                    ratio,
                    s,
                    1 << 20,
                );
            }
            for (q, topk) in &queries {
                for s in 0..DCP {
                    let want = read_rows(&today[s as usize], &table, *q, topk, ratio, s, PDUMMY);
                    let got = if s == r {
                        read_rows(&main[r as usize], &table, *q, topk, ratio, s, PDUMMY)
                    } else {
                        read_rows(&shadow[r as usize], &remapped, *q, topk, ratio, s, 1 << 20)
                    };
                    checked += want.len();
                    if want != got {
                        bad += want.len().max(got.len()).max(1);
                    }
                }
            }
        }
        p0 += n;
    }
    // Every rank plans a short chunk the same way (the step's path is the same on all ranks).
    assert_eq!(
        short_chunks % DCP as usize,
        0,
        "ranks disagree on a short chunk"
    );
    (checked, bad)
}

#[test]
fn localkv_remap_reads_the_four_shard_layout() {
    let mut total = 0usize;
    for (i, &(ratio, len, chunk)) in [
        (1, 3968, 512),
        (2, 3968, 512),
        (1, 4337, 512),
        (2, 16_385, 512),
        (1, 9000, 2048),
        (2, 777, 100),
    ]
    .iter()
    .enumerate()
    {
        for seed in 0..4u64 {
            let (checked, bad) = simulate(
                0x9E37_79B9 + seed * 131 + i as u64,
                ratio,
                len,
                chunk,
                Mode::Planner,
            );
            assert_eq!(
                bad, 0,
                "ratio {ratio} len {len} chunk {chunk} seed {seed}: {bad} differing keys"
            );
            assert!(checked > 0);
            total += checked;
        }
    }
    eprintln!("localkv address proof: {total} keys compared, 0 differ");
}

#[test]
fn localkv_negative_controls_are_caught() {
    for mode in [Mode::PerShardCounter, Mode::DropOwnerBits] {
        let mut bad_total = 0usize;
        for ratio in [1, 2] {
            let (checked, bad) = simulate(0xC0FFEE + ratio as u64, ratio, 3968, 512, mode);
            assert!(checked > 0);
            bad_total += bad;
        }
        assert!(bad_total > 0, "negative control not detected");
    }
}

fn geom(rank: i32, cap: usize) -> Geometry {
    Geometry {
        block_size: BS,
        dcp_size: DCP,
        dcp_rank: rank,
        virtual_dummy_block: VDUMMY,
        cap_blocks: cap,
    }
}

#[test]
fn localkv_planner_rules() {
    // 80 blocks: room for the second 512-token chunk (64 live blocks).
    let table: Vec<i32> = (0..80).map(|i| (i << SHIFT) | (i & MASK)).collect();
    let pos0: Vec<i32> = (0..512).collect();
    let view = |positions: &[i32], seq_len: i32, slot: i32, num_seqs: i32, q: i32, decode: bool| {
        (positions.to_vec(), seq_len, slot, num_seqs, q, decode)
    };
    let run =
        |v: &(Vec<i32>, i32, i32, i32, i32, bool), tbl: &[i32], g: &Geometry, t: Option<&Track>| {
            let seq_lens = [v.1];
            let slots = [v.2, 9];
            plan_step(
                &StepView {
                    num_seqs: v.3,
                    num_tokens: v.0.len() as i32,
                    max_q_len: v.4,
                    is_pure_decode: v.5,
                    positions: &v.0,
                    seq_lens: &seq_lens,
                    state_slots: &slots,
                    block_table: tbl,
                    max_blocks_per_seq: tbl.len() as i32,
                },
                g,
                t,
            )
        };
    // First chunk: used, 3 of every 4 blocks foreign for rank 0 (32 live blocks -> 24 foreign).
    let first = run(
        &view(&pos0, 512, 3, 1, 512, false),
        &table,
        &geom(0, 100),
        None,
    );
    let Plan::Use {
        next,
        foreign_blocks,
        table: t1,
    } = first
    else {
        panic!("first chunk: {first:?}")
    };
    assert_eq!(foreign_blocks, 24);
    assert_eq!(next.covered, 512);
    assert_eq!(t1[0], table[0], "own block unchanged");
    assert_eq!(t1[1], (0 << SHIFT) | 1);
    assert_eq!(t1[2], (1 << SHIFT) | 2);
    // Second chunk continues the track.
    let pos1: Vec<i32> = (512..1024).collect();
    assert!(matches!(
        run(
            &view(&pos1, 1024, 3, 1, 512, false),
            &table,
            &geom(0, 100),
            Some(&next)
        ),
        Plan::Use { .. }
    ));
    // Second chunk without a track (prefix hit / earlier fallback): fallback.
    assert_eq!(
        run(
            &view(&pos1, 1024, 3, 1, 512, false),
            &table,
            &geom(0, 100),
            None
        ),
        Plan::Fallback {
            reason: "no-shadow-for-prefix"
        }
    );
    // Track of another sequence, or a changed prefix: fallback.
    let mut other = next.clone();
    other.state_slot = 4;
    assert!(matches!(
        run(
            &view(&pos1, 1024, 3, 1, 512, false),
            &table,
            &geom(0, 100),
            Some(&other)
        ),
        Plan::Fallback { .. }
    ));
    let mut moved = table.clone();
    moved[5] = (37 << SHIFT) | 1;
    assert!(matches!(
        run(
            &view(&pos1, 1024, 3, 1, 512, false),
            &moved,
            &geom(0, 100),
            Some(&next)
        ),
        Plan::Fallback { .. }
    ));
    // Capacity: 23 foreign slots < 24 foreign blocks.
    assert_eq!(
        run(
            &view(&pos0, 512, 3, 1, 512, false),
            &table,
            &geom(0, 23),
            None
        ),
        Plan::Fallback {
            reason: "shadow-capacity"
        }
    );
    // Dummy or unset block inside the live range.
    let mut holed = table.clone();
    holed[7] = VDUMMY;
    assert_eq!(
        run(
            &view(&pos0, 512, 3, 1, 512, false),
            &holed,
            &geom(0, 100),
            None
        ),
        Plan::Fallback {
            reason: "dummy-or-unset-block-in-live-range"
        }
    );
    holed[7] = -1;
    assert!(matches!(
        run(
            &view(&pos0, 512, 3, 1, 512, false),
            &holed,
            &geom(0, 100),
            None
        ),
        Plan::Fallback { .. }
    ));
    // Decode / short steps / multi-sequence: today's path; drop the track only if it is in the step.
    let dec: Vec<i32> = vec![1024];
    assert_eq!(
        run(
            &view(&dec, 1025, 3, 1, 1, true),
            &table,
            &geom(0, 100),
            Some(&next)
        ),
        Plan::NotPrefill { invalidate: true }
    );
    assert_eq!(
        run(
            &view(&dec, 1025, 5, 1, 1, true),
            &table,
            &geom(0, 100),
            Some(&next)
        ),
        Plan::NotPrefill { invalidate: false }
    );
    let short: Vec<i32> = (0..16).collect();
    assert_eq!(
        run(
            &view(&short, 16, 3, 1, 16, false),
            &table,
            &geom(0, 100),
            None
        ),
        Plan::NotPrefill { invalidate: false }
    );
    assert_eq!(
        run(
            &view(&pos0, 512, 3, 2, 512, false),
            &table,
            &geom(0, 100),
            Some(&next)
        ),
        Plan::NotPrefill { invalidate: true }
    );
    // Non-contiguous positions / wrong seq_len.
    let mut gap = pos0.clone();
    gap[100] += 1;
    assert!(matches!(
        run(
            &view(&gap, 512, 3, 1, 512, false),
            &table,
            &geom(0, 100),
            None
        ),
        Plan::Fallback { .. }
    ));
    assert!(matches!(
        run(
            &view(&pos0, 600, 3, 1, 512, false),
            &table,
            &geom(0, 100),
            None
        ),
        Plan::Fallback { .. }
    ));
}

#[test]
fn localkv_sizing() {
    let ratios = [2, 2, 2, 1];
    let slot = shadow_slot_bytes(&ratios, 16, Dsv41KvFormat::INT8);
    assert_eq!(slot, 3 * 8 * 544 + 16 * 544);
    assert_eq!(slot, 21_760);
    // Packed latents (#89): 288 B per row, so the same MiB hold 1.9 times the blocks.
    let of = |latent| Dsv41KvFormat {
        latent,
        key_fp4: false,
    };
    let bytes = |latent| shadow_slot_bytes(&ratios, 16, of(latent));
    assert_eq!(bytes(LatentFormat::Fp4), 40 * 288);
    assert_eq!(bytes(LatentFormat::Fp4RopeInt8), 40 * 320);
    let cap = shadow_cap_blocks(LOCALKV_DEFAULT_MIB, slot);
    assert_eq!(cap, 4_914);
    // Balanced sequence: 3 of 4 blocks foreign -> tokens covered = cap * 4 / 3 * 16.
    let tokens = cap * 4 / 3 * 16;
    assert!(tokens >= 104_000, "{tokens}");
    assert!((cap + 1) * slot <= LOCALKV_DEFAULT_MIB << 20);
    assert_eq!(kv_full_ctx_slots(59_864, 16, 262_144), 3);
    assert_eq!(kv_full_ctx_slots(9_284, 16, 262_144), 0);
    assert!(remap_fits_below_dummy(cap, 2, 59_864));
    assert!(!remap_fits_below_dummy(cap, 2, 19_000));
}

#[test]
fn localkv_verify_helpers() {
    assert_eq!(parse_layer_list("2, 14,20,39"), Some(vec![2, 14, 20, 39]));
    assert_eq!(parse_layer_list(""), None);
    assert_eq!(parse_layer_list("2,x"), None);
    assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
    assert_eq!(fnv1a(b"a"), 0xaf63_dc4c_8601_ec8c);
    // Two recv layouts of 4 slots (slot 48 B = O 32 B + LSE 8 B + 8 B padding); padding never counts.
    let a = vec![0u8; 4 * 48];
    let mut b = a.clone();
    b[48 + 3] = 1; // slot 1, O
    b[2 * 48 + 33] = 1; // slot 2, LSE
    b[3 * 48 + 44] = 1; // slot 3, padding
    let d: Vec<(usize, usize)> = (0..4).map(|s| slot_diffs(&a, &b, 48, 32, 8, s)).collect();
    assert_eq!(d, vec![(0, 0), (1, 0), (0, 1), (0, 0)]);
}

/// A returning chat brings its blocks back from host RAM while another prompt is being read: that prompt keeps
/// its shadow. A shadow whose own blocks were refilled goes.
#[test]
fn a_refill_drops_only_the_shadow_of_those_blocks() {
    let track = Some(Track {
        state_slot: 1,
        prefix: vec![8, 5, 6],
        covered: 48,
    });
    assert_eq!(keep_after_refill(track.clone(), &[]), track);
    assert_eq!(keep_after_refill(track.clone(), &[7, 9, 0]), track);
    assert_eq!(keep_after_refill(track, &[7, 6]), None);
    assert_eq!(keep_after_refill(None, &[7]), None);
}

#[test]
fn w20_shadow_rows_for_the_scheduler_match_the_logged_capacity() {
    // step.log of F8n, MIB=17: localkv_cap_blocks=818, localkv_cap_tokens_balanced=17440.
    assert_eq!(
        super::localkv_rows::localkv_rows(17, 16, Dsv41KvFormat::INT8),
        17_440
    );
    assert_eq!(
        super::localkv_rows::localkv_rows(0, 16, Dsv41KvFormat::INT8),
        0
    );
    assert!(super::localkv_rows::localkv_rows(102, 16, Dsv41KvFormat::INT8) > 104_000);
}
