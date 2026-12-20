// SPDX-License-Identifier: Apache-2.0
// Real-checkpoint checks, enabled by environment variables (skipped otherwise):
//   MIA_HEADERS_DIR  dir with `headers/<shard>.json` (raw header bytes, fetched by HTTP range),
//                    `sizes.tsv` (<shard> <file bytes>) and `model.safetensors.index.json`
//   MIA_EXL3_DIR     the (possibly still downloading) checkpoint dir; only complete shards are read
//   ENGRAM_GGUF      a GGUF holding layers.{1,14}.engram.embed.weight as Q5_K

use std::collections::BTreeMap;
use std::path::PathBuf;

use onecat_exl3::dense::{DENSE_CHUNK_ELEMS, dense_chunks, job_cols};
use onecat_exl3::dsv41::{ExpertProj, Role, map_linear, map_tensor};
use onecat_exl3::engram_gguf::{EngramRowFile, QK_K, RowCache, dequant_q5k_block};
use onecat_exl3::exl3::{check_mul1, collect_linears};
use onecat_exl3::expert_pack::{CountSink, RankSlice, pack_layer, plan_layer};
use onecat_exl3::plan::{DenseMode, ExpertSplit, Topology, dense_jobs, rank_weight_bytes};
use onecat_exl3::st::ShardedSafetensors;

const GIB: f64 = (1u64 << 30) as f64;

fn env_dir(k: &str) -> Option<PathBuf> {
    std::env::var_os(k)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

#[test]
fn mia_metadata_inventory_and_budget() {
    let Some(dir) = env_dir("MIA_HEADERS_DIR") else {
        eprintln!("MIA_HEADERS_DIR not set: skipped");
        return;
    };
    let sizes: BTreeMap<String, u64> = std::fs::read_to_string(dir.join("sizes.tsv"))
        .unwrap()
        .lines()
        .filter_map(|l| {
            let (a, b) = l.split_once(char::is_whitespace)?;
            Some((a.to_string(), b.trim().parse().ok()?))
        })
        .collect();
    let mut dumps = Vec::new();
    for e in std::fs::read_dir(dir.join("headers")).unwrap() {
        let p = e.unwrap().path();
        let shard = p
            .file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .trim_end_matches(".json")
            .to_string();
        let len = sizes[&shard];
        dumps.push((shard, std::fs::read(&p).unwrap(), len));
    }
    let idx = std::fs::read(dir.join("model.safetensors.index.json")).unwrap();
    let st = ShardedSafetensors::from_header_dumps(&dir, dumps, Some(&idx)).unwrap();
    // Published facts: 88 shards, 192,495 tensors, 116,474,022,072 tensor bytes.
    assert_eq!(st.shards.len(), 88);
    assert_eq!(st.tensors.len(), 192_495);
    assert_eq!(st.total_tensor_bytes(), 116_474_022_072);
    for name in &st.order {
        map_tensor(name).unwrap_or_else(|e| panic!("{e}"));
    }
    let lins = collect_linears(&st).unwrap();
    let mut khist: BTreeMap<(String, u32), usize> = BTreeMap::new();
    let mut routed_per_layer = vec![0u64; 40];
    for (b, l) in &lins {
        if let Role::Routed { layer, proj, .. } = map_linear(b).unwrap().role {
            let p = match proj {
                ExpertProj::W1 => "w1",
                ExpertProj::W2 => "w2",
                ExpertProj::W3 => "w3",
            };
            *khist.entry((p.to_string(), l.k_x2)).or_default() += 1;
            assert!((2..=5).contains(&l.k_x2), "{b}: k_x2 {}", l.k_x2);
            routed_per_layer[layer] += l.stored_bytes();
        }
    }
    println!("routed (proj, 2K) histogram: {khist:?}");
    println!("routed stored bytes per layer: {routed_per_layer:?}");
    assert_eq!(khist.values().sum::<usize>(), 40 * 384 * 3);
    for (title, topo, modes) in [
        (
            "PP2xTP2 Inter 20/20",
            Topology::pp2_tp2(),
            vec![DenseMode::Fp16, DenseMode::Fp8Block32, DenseMode::Exl3],
        ),
        (
            "PP2xTP2 Inter 19/21",
            Topology::new(&[19, 21], 2, ExpertSplit::Inter).unwrap(),
            vec![DenseMode::Fp16, DenseMode::Fp8Block32],
        ),
        (
            "PP2xTP2 EP2 20/20",
            Topology::new(&[20, 20], 2, ExpertSplit::ExpertParallel).unwrap(),
            vec![DenseMode::Fp16, DenseMode::Fp8Block32],
        ),
        (
            "TP4 EP4",
            Topology::tp4(),
            vec![DenseMode::Fp16, DenseMode::Fp8Block32, DenseMode::Exl3],
        ),
    ] {
        for m in modes {
            let rb = rank_weight_bytes(&st, &topo, m, 384).unwrap();
            for (s, ranks) in rb.iter().enumerate() {
                for (r, b) in ranks.iter().enumerate() {
                    println!(
                        "BUDGET {title} dense={m:?} stage={s} rank={r} routed={:.3} tables={:.4} dense={:.3} raw={:.3} embed={:.3} head={:.3} norm={:.6} TOTAL_WEIGHTS={:.3} GiB",
                        b.routed as f64 / GIB,
                        b.routed_tables as f64 / GIB,
                        b.dense as f64 / GIB,
                        b.raw as f64 / GIB,
                        b.embed as f64 / GIB,
                        b.head as f64 / GIB,
                        b.final_norm as f64 / GIB,
                        b.total() as f64 / GIB
                    );
                }
            }
        }
    }
    // TP4 with the Inter split must be refused (576 is not a multiple of had128).
    let bad = Topology::new(&[40], 4, ExpertSplit::Inter).unwrap();
    assert!(rank_weight_bytes(&st, &bad, DenseMode::Fp16, 384).is_err());
    // W19 expert TP (InterBlocks, 640/640/512/512 rotating per layer): equal routed bytes on
    // every rank, = EP's mean + the replicated whole-length scales (suh1, suh3, svh2: 3 x 5120
    // FP16 per expert on 4 ranks instead of 1) = 40 x 384 x 23,040 B = 337.5 MiB per rank.
    let ep = rank_weight_bytes(&st, &Topology::tp4(), DenseMode::Fp8Block32, 384).unwrap();
    let tpb = Topology::new(&[40], 4, ExpertSplit::InterBlocks).unwrap();
    let w19 = rank_weight_bytes(&st, &tpb, DenseMode::Fp8Block32, 384).unwrap();
    let ep_sum: u64 = ep[0].iter().map(|b| b.routed).sum();
    let ep_max = ep[0].iter().map(|b| b.routed).max().unwrap();
    for (r, b) in w19[0].iter().enumerate() {
        println!(
            "W19 rank {r}: routed {} B (EP mean {} B, EP max {} B): +{:.1} MiB vs EP mean",
            b.routed,
            ep_sum / 4,
            ep_max,
            (b.routed - ep_sum / 4) as f64 / 1048576.0
        );
        assert_eq!(b.routed, w19[0][0].routed, "rank {r}");
        assert_eq!(b.routed * 4 - ep_sum, 4 * 40 * 384 * 23_040);
        assert_eq!(b.dense, ep[0][r].dense);
    }
    // Inter split moves each routed trellis byte exactly once across a stage's ranks.
    let rb = rank_weight_bytes(&st, &Topology::pp2_tp2(), DenseMode::Exl3, 384).unwrap();
    let trellis_total: u64 = lins
        .iter()
        .filter(|(b, _)| matches!(map_linear(b).unwrap().role, Role::Routed { .. }))
        .map(|(_, l)| l.trellis.nbytes)
        .sum();
    let routed_dev: u64 = rb.iter().flatten().map(|b| b.routed).sum();
    println!(
        "routed trellis total {trellis_total} B, routed device bytes over 4 GPUs {routed_dev} B"
    );
    assert!(routed_dev > trellis_total);
    // Dense FP16 hook: every (stage, rank)'s dense jobs cut into had128 chunks, and the FP16
    // tensors they fill add up to the planner's FP16 dense + head bytes.
    for (title, topo) in [("PP2xTP2", Topology::pp2_tp2()), ("TP4", Topology::tp4())] {
        let rb16 = rank_weight_bytes(&st, &topo, DenseMode::Fp16, 384).unwrap();
        let mut partial = 0usize;
        for (s, ranks16) in rb16.iter().enumerate() {
            for (r, b16) in ranks16.iter().enumerate() {
                let jobs = dense_jobs(&st, &topo, s, r).unwrap();
                let mut canon: BTreeMap<String, (usize, usize)> = BTreeMap::new();
                let (mut chunks, mut max_chunk, mut trellis) = (0usize, 0usize, 0u64);
                for j in &jobs {
                    let lin = &lins[&j.base];
                    canon.insert(j.canonical.clone(), (j.dst_rows, job_cols(j)));
                    // TP4 cuts the 2304-wide shared experts into 576 and the head into 32320
                    // rows: covering had128 windows, the rank keeps its sub-slice.
                    let ch = dense_chunks(lin, j, DENSE_CHUNK_ELEMS)
                        .unwrap_or_else(|e| panic!("{title} stage {s} rank {r}: {e}"));
                    partial += ch.iter().filter(|c| !c.keeps_all()).count();
                    for c in &ch {
                        max_chunk = max_chunk.max(c.k() * c.n());
                        trellis += (c.win.tiles() * lin.tile_bytes()) as u64;
                    }
                    chunks += ch.len();
                }
                let fp16: u64 = canon.values().map(|(r, c)| (r * c * 2) as u64).sum();
                let want = b16.dense + b16.engram + b16.head;
                println!(
                    "DENSE_HOOK {title} stage={s} rank={r} jobs={} tensors={} chunks={chunks} trellis={:.3} GiB max_chunk={:.2} Mi elems fp16={:.3} GiB planner_fp16={:.3} GiB",
                    jobs.len(),
                    canon.len(),
                    trellis as f64 / GIB,
                    max_chunk as f64 / (1u64 << 20) as f64,
                    fp16 as f64 / GIB,
                    want as f64 / GIB
                );
                assert_eq!(fp16, want, "{title} stage {s} rank {r}");
                assert!(max_chunk <= DENSE_CHUNK_ELEMS);
            }
        }
        println!("DENSE_HOOK {title} chunks keeping a sub-slice of a had128 window: {partial}");
        assert_eq!(partial == 0, title != "TP4");
    }
}

#[test]
fn mia_real_shards_parse_and_pack() {
    let Some(dir) = env_dir("MIA_EXL3_DIR") else {
        eprintln!("MIA_EXL3_DIR not set: skipped");
        return;
    };
    let st = ShardedSafetensors::open_partial(&dir).unwrap();
    println!(
        "complete shards: {} ({:?}), skipped (missing/incomplete): {}",
        st.shards.len(),
        st.shards
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>(),
        st.skipped.len()
    );
    for (name, why) in st
        .skipped
        .iter()
        .filter(|(_, w)| !matches!(w, onecat_exl3::st::ShardSkip::Missing))
    {
        println!("  not read: {name} {why:?}");
    }
    let lins = collect_linears(&st).unwrap();
    let mut checked = 0;
    for l in lins.values() {
        check_mul1(&st, l).unwrap();
        checked += 1;
    }
    println!("mul1 == 0x83DCD12D on {checked} EXL3 linears in complete shards");
    // Read every dense trellis fully once (pread path) and count bytes.
    let mut bytes = 0u64;
    for l in lins.values() {
        if matches!(
            map_linear(&l.base).unwrap().role,
            Role::LayerDense { .. } | Role::Head
        ) {
            let v = onecat_exl3::exl3::read_trellis(&st, l).unwrap();
            assert_eq!(v.len() as u64, l.trellis.nbytes);
            bytes += v.len() as u64;
        }
    }
    println!("read {bytes} B of dense trellis from complete shards");
    // Pack every routed layer whose shard is complete, for both TP2 ranks.
    for layer in 0..40 {
        if st
            .get(&format!("layers.{layer}.ffn.experts.0.w1.trellis"))
            .is_none()
        {
            continue;
        }
        for rank in 0..2 {
            let s = RankSlice {
                tp: 2,
                rank,
                split: ExpertSplit::Inter,
            };
            let (t, local) = plan_layer(&st, &lins, layer, 384, s).unwrap();
            let mut c = CountSink::default();
            pack_layer(&st, &t, &local, &mut c).unwrap();
            assert_eq!(c.bytes, t.part_bytes);
            println!(
                "layer {layer} rank {rank}: packed {} B (plan {} B)",
                c.bytes.values().sum::<u64>(),
                t.total_bytes()
            );
        }
        // TP4 EP4 (the layout V2 can run): whole experts, each expert on exactly one rank,
        // global -> local map consistent, packed bytes == plan.
        if layer == 0 {
            let mut owners = vec![0usize; 384];
            let mut total = 0u64;
            for rank in 0..4 {
                let s = RankSlice {
                    tp: 4,
                    rank,
                    split: ExpertSplit::ExpertParallel,
                };
                let (t, local) = plan_layer(&st, &lins, layer, 384, s).unwrap();
                for (j, &e) in t.local_experts.iter().enumerate() {
                    owners[e] += 1;
                    assert_eq!(t.global_to_local[e], j as i32);
                }
                let n_local = t.global_to_local.iter().filter(|&&x| x >= 0).count();
                assert_eq!(n_local, t.local_experts.len());
                assert_eq!(t.offs13_words.len(), n_local);
                let mut c = CountSink::default();
                pack_layer(&st, &t, &local, &mut c).unwrap();
                assert_eq!(c.bytes, t.part_bytes);
                total += t.total_bytes();
                println!(
                    "EP4 layer {layer} rank {rank}: {} experts, packed {} B (plan {} B)",
                    n_local,
                    c.bytes.values().sum::<u64>(),
                    t.total_bytes()
                );
            }
            assert!(
                owners.iter().all(|&o| o == 1),
                "every expert on exactly one rank"
            );
            println!("EP4 layer {layer}: {total} B over 4 ranks");
        }
    }
}

#[test]
fn engram_q5k_rows_from_gguf() {
    let Some(path) = env_dir("ENGRAM_GGUF") else {
        eprintln!("ENGRAM_GGUF not set: skipped");
        return;
    };
    for layer in [1usize, 14] {
        let f = EngramRowFile::open_q5k(&path, layer).unwrap();
        println!("layer {layer}: {} Q5_K rows at byte {}", f.rows, f.offset);
        let mut cache = RowCache::new(16, f.row_bytes);
        let mut row = vec![0u8; f.row_bytes];
        let mut vals = vec![0f32; QK_K];
        let mut absmax = 0f32;
        for i in 0..64u64 {
            let r = (i * 6_000_037) % f.rows;
            cache.fetch(&f, r, &mut row).unwrap();
            dequant_q5k_block(&row, &mut vals);
            assert!(vals.iter().all(|v| v.is_finite()));
            absmax = vals.iter().fold(absmax, |a, v| a.max(v.abs()));
        }
        for i in 0..64u64 {
            let r = (i * 6_000_037) % f.rows;
            cache.fetch(&f, r, &mut row).unwrap();
        }
        println!(
            "layer {layer}: absmax {absmax}, cache hits {} misses {}",
            cache.hits, cache.misses
        );
        assert!(cache.hits >= 60);
    }
}
