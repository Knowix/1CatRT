// SPDX-License-Identifier: Apache-2.0
// M3 validation V9a (auditor CHECKPOINT-4 B.3), CPU only: the routed-expert placement of all 40
// layers as the engine's loader builds it (`plan_layer` + `pack_layer`, the code
// `load_exl3_layer_experts` runs), TP4 expert-parallel:
//   1. each layer's four local sets partition 0..383 and `global_to_local` is their inverse;
//   2. every slot's packed bytes (trellis w1/w3/w2 and suh/svh of the three projections) equal the
//      raw safetensors bytes of the source expert it is mapped to, read by tensor NAME here
//      (independent of the packer's window code);
//   3. the slot offsets the kernel uses (`offs13`, `offs2`) point at that slot's bytes.
// Enabled by V9A_MIA_DIR (the Mia EXL3 dir); reads every routed byte once through the packer and once
// raw (~2 x 101 GB). Prints one line per layer.

use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{Result, bail, ensure};
use onecat_exl3::exl3::collect_linears;
use onecat_exl3::expert_pack::{PackPart, PackSink, RankSlice, pack_layer, plan_layer};
use onecat_exl3::plan::ExpertSplit;
use onecat_exl3::st::ShardedSafetensors;

/// Compares each appended slice with the expected raw tensor bytes, in the packer's order.
struct CheckSink<'a> {
    st: &'a ShardedSafetensors,
    expect: Vec<(PackPart, String)>,
    next: usize,
    bytes: BTreeMap<PackPart, u64>,
    /// (part, slot index within the part) -> byte offset where that slot starts.
    starts: BTreeMap<(PackPart, usize), u64>,
    buf: Vec<u8>,
}

impl PackSink for CheckSink<'_> {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()> {
        let Some((want_part, name)) = self.expect.get(self.next) else {
            bail!("packer appended more slices than expected");
        };
        ensure!(
            *want_part == part,
            "slice {}: part {part:?}, expected {want_part:?}",
            self.next
        );
        let t = self
            .st
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("{name} missing"))?;
        ensure!(
            t.nbytes as usize == bytes.len(),
            "{name}: packed {} B, raw {} B",
            bytes.len(),
            t.nbytes
        );
        self.buf.resize(bytes.len(), 0);
        self.st.read_at(t, 0, &mut self.buf)?;
        ensure!(
            self.buf == bytes,
            "{name}: packed bytes differ from the raw tensor"
        );
        let slot = self.starts.keys().filter(|(p, _)| *p == part).count();
        let at = self.bytes.entry(part).or_default();
        self.starts.insert((part, slot), *at);
        *at += bytes.len() as u64;
        self.next += 1;
        Ok(())
    }
}

#[test]
fn v9a_expert_placement_all_layers() -> Result<()> {
    let Some(dir) = std::env::var_os("V9A_MIA_DIR").map(PathBuf::from) else {
        eprintln!("V9A_MIA_DIR not set: skipped");
        return Ok(());
    };
    let st = onecat_exl3::dsv41::open_dsv41_text(&dir)?;
    let lins = collect_linears(&st)?;
    let (tp, num_experts, layers) = (4usize, 384usize, 40usize);
    let mut slots_total = 0usize;
    for layer in 0..layers {
        let mut owner = vec![usize::MAX; num_experts];
        let mut per_rank = Vec::new();
        for rank in 0..tp {
            let slice = RankSlice {
                tp,
                rank,
                split: ExpertSplit::ExpertParallel,
            };
            let (tables, local) = plan_layer(&st, &lins, layer, num_experts, slice)?;
            // 1. partition + inverse map
            for (j, &e) in tables.local_experts.iter().enumerate() {
                ensure!(
                    owner[e] == usize::MAX,
                    "layer {layer}: expert {e} on ranks {} and {rank}",
                    owner[e]
                );
                owner[e] = rank;
                ensure!(
                    tables.global_to_local[e] == j as i32,
                    "layer {layer} rank {rank}: g2l[{e}] = {}, slot {j}",
                    tables.global_to_local[e]
                );
            }
            let nonlocal = tables.global_to_local.iter().filter(|&&v| v < 0).count();
            ensure!(nonlocal + tables.local_experts.len() == num_experts);
            // 2. bytes per slot, in the packer's order (see `pack_layer`)
            let lp = format!("layers.{layer}.ffn.experts");
            let ids = &tables.local_experts;
            let mut expect = Vec::new();
            for (part, p) in [
                (PackPart::W1, "w1"),
                (PackPart::W3, "w3"),
                (PackPart::W2, "w2"),
            ] {
                for e in ids {
                    expect.push((part, format!("{lp}.{e}.{p}.trellis")));
                }
            }
            for e in ids {
                expect.push((PackPart::Suh1, format!("{lp}.{e}.w1.suh")));
                expect.push((PackPart::Suh3, format!("{lp}.{e}.w3.suh")));
            }
            for e in ids {
                expect.push((PackPart::Svh1, format!("{lp}.{e}.w1.svh")));
                expect.push((PackPart::Svh3, format!("{lp}.{e}.w3.svh")));
            }
            for e in ids {
                expect.push((PackPart::Suh2, format!("{lp}.{e}.w2.suh")));
                expect.push((PackPart::Svh2, format!("{lp}.{e}.w2.svh")));
            }
            let n_expect = expect.len();
            let mut sink = CheckSink {
                st: &st,
                expect,
                next: 0,
                bytes: BTreeMap::new(),
                starts: BTreeMap::new(),
                buf: Vec::new(),
            };
            pack_layer(&st, &tables, &local, &mut sink)?;
            ensure!(
                sink.next == n_expect,
                "layer {layer} rank {rank}: {} of {n_expect} slices",
                sink.next
            );
            for (p, b) in &sink.bytes {
                ensure!(
                    tables.part_bytes[p] == *b,
                    "layer {layer} rank {rank} {p:?}: {b} B packed, {} planned",
                    tables.part_bytes[p]
                );
            }
            // 3. kernel offsets (u32 words) = where the slot's bytes start
            for j in 0..ids.len() {
                for (part, offs) in [
                    (PackPart::W1, &tables.offs13_words),
                    (PackPart::W3, &tables.offs13_words),
                    (PackPart::W2, &tables.offs2_words),
                ] {
                    ensure!(
                        sink.starts[&(part, j)] == 4 * offs[j] as u64,
                        "layer {layer} rank {rank} slot {j} {part:?}: offset {} words, bytes start at {}",
                        offs[j],
                        sink.starts[&(part, j)]
                    );
                }
            }
            per_rank.push(ids.len());
            slots_total += ids.len();
        }
        ensure!(
            owner.iter().all(|&r| r < tp),
            "layer {layer}: experts without owner: {:?}",
            owner
                .iter()
                .enumerate()
                .filter(|(_, r)| **r >= tp)
                .map(|(e, _)| e)
                .collect::<Vec<_>>()
        );
        println!(
            "V9A layer {layer}: partition OK, local experts per rank {per_rank:?}, every slot's bytes == its source expert, offsets OK"
        );
    }
    ensure!(slots_total == layers * num_experts);
    println!("V9A PASS: {layers} layers x 4 ranks, {slots_total} expert slots");
    Ok(())
}
