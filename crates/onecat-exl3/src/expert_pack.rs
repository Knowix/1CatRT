// SPDX-License-Identifier: Apache-2.0
// 1CatRT — streams one layer's routed EXL3 experts into the rank-local flat buffers the SM70
// mixed-K EXL3 MoE kernels read, with bounded host RAM (one expert linear at a time).
//
// Device interface (what this packer produces; see PLAN.md "kernel interface"):
//   w1, w3 : u32 words, expert j's gate/up trellis window at word offs13[j]; both buffers use
//            the SAME offsets and K (gate/up share K in every Mia expert - checked).
//   w2     : u32 words, expert j's down trellis window at word offs2[j].
//   kx2_13[j], kx2_2[j] : i32, 2*K (2, 3, 4, 5 for K = 1, 1.5, 2, 2.5).
//   suh1/suh3 [E_local, hidden] fp16, svh1/svh3 [E_local, inter_local] fp16,
//   suh2 [E_local, inter_local] fp16, svh2 [E_local, hidden] fp16.
//   global_to_local [E] i32 (-1: expert owned by another rank -> the kernel skips the slot).
// Per expert: exllamav3's own tile order restricted to the rank's window,
// [k_local/16, n_local/16, 8*k_x2] int16 (no repack; what optb/m2's OnecatMoeExl3Desc reads).

use std::collections::BTreeMap;

use anyhow::{Result, ensure};

use crate::dsv41::ExpertProj;
use crate::exl3::{Exl3Linear, TileWindow, read_trellis, rowmajor_window};
use crate::plan::{ExpertSplit, check_inter_split, layer_experts, place_experts_lpt, whole_bytes};
use crate::st::ShardedSafetensors;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PackPart {
    W1,
    W3,
    W2,
    Suh1,
    Suh3,
    Svh1,
    Svh3,
    Suh2,
    Svh2,
}

pub const PACK_PARTS: [PackPart; 9] = [
    PackPart::W1,
    PackPart::W3,
    PackPart::W2,
    PackPart::Suh1,
    PackPart::Suh3,
    PackPart::Svh1,
    PackPart::Svh3,
    PackPart::Suh2,
    PackPart::Svh2,
];

/// Receives the packed bytes of each part, in order. Implementations: [`VecSink`] (tests),
/// a device sink in onecat-models (pinned staging -> H2D into preallocated buffers).
pub trait PackSink {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()>;
}

#[derive(Default, Debug)]
pub struct VecSink {
    pub parts: BTreeMap<PackPart, Vec<u8>>,
}

impl PackSink for VecSink {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()> {
        self.parts.entry(part).or_default().extend_from_slice(bytes);
        Ok(())
    }
}

/// Which slice of the layer this rank holds.
#[derive(Debug, Clone, Copy)]
pub struct RankSlice {
    pub tp: usize,
    pub rank: usize,
    pub split: ExpertSplit,
}

/// Everything the device side needs besides the bulk bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertLayerTables {
    pub layer: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub inter_local: usize,
    /// Global ids of the local experts, in local order.
    pub local_experts: Vec<usize>,
    pub global_to_local: Vec<i32>,
    pub offs13_words: Vec<i64>,
    pub kx2_13: Vec<i32>,
    pub offs2_words: Vec<i64>,
    pub kx2_2: Vec<i32>,
    /// Exact byte size of every part (for preallocation).
    pub part_bytes: BTreeMap<PackPart, u64>,
    /// Tile windows (k, n) of w13 and w2 inside each full expert linear.
    pub win13: TileWindow,
    pub win2: TileWindow,
}

impl ExpertLayerTables {
    pub fn total_bytes(&self) -> u64 {
        self.part_bytes.values().sum()
    }
}

/// Plans one layer for one rank from metadata only (EP: LPT placement by bytes).
pub fn plan_layer(
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
) -> Result<(ExpertLayerTables, Vec<[Exl3Linear; 3]>)> {
    plan_layer_placed(st, lins, layer, num_experts, slice, None)
}

/// [`plan_layer`] with an explicit EP placement (`owner[e]` = rank of expert e, from a
/// `placement::PlacementMap`); `None` keeps the LPT default. Ignored by the Inter split.
pub fn plan_layer_placed(
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
    slice: RankSlice,
    owner: Option<&[usize]>,
) -> Result<(ExpertLayerTables, Vec<[Exl3Linear; 3]>)> {
    let _ = st;
    let ex = layer_experts(lins, layer, num_experts)?;
    let (hidden, inter) = (ex[0][0].k, ex[0][0].n);
    let (tp, rank) = (slice.tp, slice.rank);
    ensure!(rank < tp, "rank {rank} >= tp {tp}");
    let (local_experts, inter_local, win13, win2) = match slice.split {
        ExpertSplit::Inter => {
            check_inter_split(inter, tp)?;
            let il = inter / tp;
            let (nt_l, k0) = (il / 16, rank * il / 16);
            (
                (0..num_experts).collect::<Vec<_>>(),
                il,
                TileWindow {
                    k_tile0: 0,
                    k_tiles: hidden / 16,
                    n_tile0: k0,
                    n_tiles: nt_l,
                },
                TileWindow {
                    k_tile0: k0,
                    k_tiles: nt_l,
                    n_tile0: 0,
                    n_tiles: hidden / 16,
                },
            )
        }
        ExpertSplit::ExpertParallel => {
            let owner = match owner {
                Some(o) => {
                    ensure!(
                        o.len() == num_experts && o.iter().all(|&r| r < tp),
                        "layer {layer}: placement has {} owners (need {num_experts}, each < {tp})",
                        o.len()
                    );
                    o.to_vec()
                }
                None => {
                    let bytes: Vec<u64> =
                        ex.iter().map(|t| t.iter().map(whole_bytes).sum()).collect();
                    place_experts_lpt(&bytes, tp)
                }
            };
            let mine: Vec<usize> = (0..num_experts).filter(|&e| owner[e] == rank).collect();
            ensure!(
                !mine.is_empty(),
                "layer {layer}: rank {rank} owns no expert"
            );
            (
                mine,
                inter,
                TileWindow {
                    k_tile0: 0,
                    k_tiles: hidden / 16,
                    n_tile0: 0,
                    n_tiles: inter / 16,
                },
                TileWindow {
                    k_tile0: 0,
                    k_tiles: inter / 16,
                    n_tile0: 0,
                    n_tiles: hidden / 16,
                },
            )
        }
    };
    let mut global_to_local = vec![-1i32; num_experts];
    let (mut offs13, mut kx13, mut offs2, mut kx2) = (vec![], vec![], vec![], vec![]);
    let (mut w13_words, mut w2_words) = (0i64, 0i64);
    let mut local = Vec::with_capacity(local_experts.len());
    for (j, &e) in local_experts.iter().enumerate() {
        global_to_local[e] = j as i32;
        let [w1, w2, w3] = &ex[e];
        for (w, d) in [(w1, hidden), (w2, inter), (w3, hidden)] {
            ensure!(w.k == d, "layer {layer} expert {e}: unexpected shape");
        }
        offs13.push(w13_words);
        kx13.push(w1.k_x2 as i32);
        w13_words += (win13.tiles() * w1.tile_words() / 2) as i64;
        offs2.push(w2_words);
        kx2.push(w2.k_x2 as i32);
        w2_words += (win2.tiles() * w2.tile_words() / 2) as i64;
        local.push(ex[e].clone());
    }
    let el = local_experts.len() as u64;
    let (h, il) = (hidden as u64, inter_local as u64);
    let part_bytes = BTreeMap::from([
        (PackPart::W1, 4 * w13_words as u64),
        (PackPart::W3, 4 * w13_words as u64),
        (PackPart::W2, 4 * w2_words as u64),
        (PackPart::Suh1, el * h * 2),
        (PackPart::Suh3, el * h * 2),
        (PackPart::Svh1, el * il * 2),
        (PackPart::Svh3, el * il * 2),
        (PackPart::Suh2, el * il * 2),
        (PackPart::Svh2, el * h * 2),
    ]);
    Ok((
        ExpertLayerTables {
            layer,
            num_experts,
            hidden,
            inter_local,
            local_experts,
            global_to_local,
            offs13_words: offs13,
            kx2_13: kx13,
            offs2_words: offs2,
            kx2_2: kx2,
            part_bytes,
            win13,
            win2,
        },
        local,
    ))
}

/// Streams the planned layer into `sink`. Host RAM: one full expert trellis (<= 3.7 MB for Mia)
/// plus its packed slice.
pub fn pack_layer(
    st: &ShardedSafetensors,
    tables: &ExpertLayerTables,
    local: &[[Exl3Linear; 3]],
    sink: &mut dyn PackSink,
) -> Result<()> {
    let mut packed = Vec::new();
    let mut fp16 = Vec::new();
    let il = tables.inter_local;
    let col0 = tables.win13.n_tile0 * 16; // first intermediate column of this rank
    for (proj, part) in [
        (ExpertProj::W1, PackPart::W1),
        (ExpertProj::W3, PackPart::W3),
        (ExpertProj::W2, PackPart::W2),
    ] {
        let win = if proj == ExpertProj::W2 {
            tables.win2
        } else {
            tables.win13
        };
        for lin3 in local {
            let lin = &lin3[match proj {
                ExpertProj::W1 => 0,
                ExpertProj::W2 => 1,
                ExpertProj::W3 => 2,
            }];
            let src = read_trellis(st, lin)?;
            packed.clear();
            rowmajor_window(
                &src,
                lin.k_tiles(),
                lin.n_tiles(),
                lin.tile_bytes(),
                win,
                &mut packed,
            )?;
            sink.append(part, &packed)?;
        }
    }
    let mut put = |part: PackPart, t: &crate::st::StTensor, e0: usize, len: usize| -> Result<()> {
        fp16.resize(len * 2, 0);
        st.read_at(t, (e0 * 2) as u64, &mut fp16)?;
        sink.append(part, &fp16)
    };
    for [w1, _, w3] in local {
        put(PackPart::Suh1, &w1.suh, 0, w1.k)?;
        put(PackPart::Suh3, &w3.suh, 0, w3.k)?;
    }
    for [w1, _, w3] in local {
        put(PackPart::Svh1, &w1.svh, col0, il)?;
        put(PackPart::Svh3, &w3.svh, col0, il)?;
    }
    for [_, w2, _] in local {
        put(PackPart::Suh2, &w2.suh, tables.win2.k_tile0 * 16, il)?;
        put(PackPart::Svh2, &w2.svh, 0, w2.n)?;
    }
    Ok(())
}

/// A [`PackSink`] that only counts bytes, to check a plan without allocating.
#[derive(Default, Debug)]
pub struct CountSink {
    pub bytes: BTreeMap<PackPart, u64>,
}

impl PackSink for CountSink {
    fn append(&mut self, part: PackPart, bytes: &[u8]) -> Result<()> {
        *self.bytes.entry(part).or_default() += bytes.len() as u64;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3::collect_linears;
    use crate::st::tests::make_safetensors;

    /// Synthetic layer: E experts, hidden=256, inter=256, per-expert K from `kx2`.
    pub(crate) fn synth_layer(dir: &std::path::Path, kx2: &[u32]) -> ShardedSafetensors {
        std::fs::create_dir_all(dir).unwrap();
        let (h, i) = (256usize, 256usize);
        let mut tensors: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        for (e, &k2) in kx2.iter().enumerate() {
            let w = 8 * k2 as usize;
            for (p, kin, nout) in [("w1", h, i), ("w3", h, i), ("w2", i, h)] {
                let b = format!("layers.0.ffn.experts.{e}.{p}");
                let tiles = (kin / 16) * (nout / 16);
                // every int16 word = (tile index & 0x7fff) so we can trace tiles
                let mut tr = Vec::with_capacity(tiles * w * 2);
                for t in 0..tiles {
                    for _ in 0..w {
                        tr.extend_from_slice(&((t as u16) ^ ((e as u16) << 12)).to_le_bytes());
                    }
                }
                tensors.push((
                    format!("{b}.trellis"),
                    "I16",
                    vec![kin / 16, nout / 16, w],
                    tr,
                ));
                tensors.push((
                    format!("{b}.suh"),
                    "F16",
                    vec![kin],
                    (0..kin * 2).map(|x| x as u8).collect(),
                ));
                tensors.push((
                    format!("{b}.svh"),
                    "F16",
                    vec![nout],
                    (0..nout * 2).map(|x| (x * 3) as u8).collect(),
                ));
                tensors.push((
                    format!("{b}.mul1"),
                    "I32",
                    vec![],
                    0x83DC_D12Du32.to_le_bytes().to_vec(),
                ));
            }
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        let bytes = make_safetensors(&refs);
        std::fs::write(dir.join("routed-00.safetensors"), &bytes).unwrap();
        let wm: serde_json::Map<String, serde_json::Value> = tensors
            .iter()
            .map(|(n, ..)| (n.clone(), serde_json::json!("routed-00.safetensors")))
            .collect();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": wm})).unwrap(),
        )
        .unwrap();
        ShardedSafetensors::open(dir).unwrap()
    }

    #[test]
    fn inter_and_ep_packs_match_plans() {
        let dir = std::env::temp_dir().join(format!("onecat_exl3_pack_{}", std::process::id()));
        // Mia uses k_x2 in {2,3,4,5}; inter=256 so TP2 slices are 128 = one had block.
        let kx2 = [3, 2, 5, 4, 3, 3];
        let st = synth_layer(&dir, &kx2);
        let lins = collect_linears(&st).unwrap();
        for lin in lins.values() {
            crate::exl3::check_mul1(&st, lin).unwrap();
        }
        let mut total_inter = 0u64;
        for split in [ExpertSplit::Inter, ExpertSplit::ExpertParallel] {
            let mut seen = vec![0usize; kx2.len()];
            for rank in 0..2 {
                let s = RankSlice { tp: 2, rank, split };
                let (t, local) = plan_layer(&st, &lins, 0, kx2.len(), s).unwrap();
                let mut c = CountSink::default();
                pack_layer(&st, &t, &local, &mut c).unwrap();
                assert_eq!(c.bytes, t.part_bytes, "{split:?} rank {rank}");
                assert_eq!(t.offs13_words.len(), t.local_experts.len());
                for &e in &t.local_experts {
                    seen[e] += 1;
                }
                if split == ExpertSplit::Inter {
                    total_inter += t.part_bytes[&PackPart::W1]
                        + t.part_bytes[&PackPart::W3]
                        + t.part_bytes[&PackPart::W2];
                    // offsets advance by tiles * 16K / 2 words
                    let w = t.win13.tiles() * 8 * kx2[0] as usize / 2;
                    assert_eq!(t.offs13_words[1], w as i64);
                }
            }
            let want = if split == ExpertSplit::Inter { 2 } else { 1 };
            assert!(seen.iter().all(|&n| n == want), "{split:?} {seen:?}");
        }
        // Inter split moves every trellis byte exactly once across the two ranks.
        let all: u64 = lins.values().map(|l| l.trellis.nbytes).sum();
        assert_eq!(total_inter, all);

        // Content check: rank 1 of Inter, expert 0 w1 = n-tiles 8..16 of every k-tile row.
        let s = RankSlice {
            tp: 2,
            rank: 1,
            split: ExpertSplit::Inter,
        };
        let (t, local) = plan_layer(&st, &lins, 0, kx2.len(), s).unwrap();
        let mut v = VecSink::default();
        pack_layer(&st, &t, &local, &mut v).unwrap();
        let w1 = &v.parts[&PackPart::W1];
        let tb = 2 * 8 * kx2[0] as usize;
        // first tile of rank 1, expert 0 = (tk 0, tn 8) -> tile index 0*16 + 8
        assert_eq!(u16::from_le_bytes([w1[0], w1[1]]), 8);
        // second tile (tn 9)
        assert_eq!(u16::from_le_bytes([w1[tb], w1[tb + 1]]), 9);
        // ninth tile = (tk 1, tn 8) -> 16 + 8
        assert_eq!(u16::from_le_bytes([w1[8 * tb], w1[8 * tb + 1]]), 24);
        // svh1 slice of rank 1 starts at column 128 -> bytes 256..
        let svh = &v.parts[&PackPart::Svh1];
        assert_eq!(svh[0], (256u32 * 3) as u8);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn placed_plan_follows_the_map() {
        let dir = std::env::temp_dir().join(format!("onecat_exl3_placed_{}", std::process::id()));
        let kx2 = [3, 2, 5, 4, 3, 3];
        let st = synth_layer(&dir, &kx2);
        let lins = collect_linears(&st).unwrap();
        let s = |rank| RankSlice {
            tp: 2,
            rank,
            split: ExpertSplit::ExpertParallel,
        };
        let owner = [1usize, 0, 0, 1, 1, 0];
        for rank in 0..2 {
            let (t, local) =
                plan_layer_placed(&st, &lins, 0, kx2.len(), s(rank), Some(&owner)).unwrap();
            let want: Vec<usize> = (0..6).filter(|&e| owner[e] == rank).collect();
            assert_eq!(t.local_experts, want);
            for (e, &g) in t.global_to_local.iter().enumerate() {
                let local_id = want.iter().position(|&x| x == e).map_or(-1, |j| j as i32);
                assert_eq!(g, local_id);
            }
            let mut c = CountSink::default();
            pack_layer(&st, &t, &local, &mut c).unwrap();
            assert_eq!(c.bytes, t.part_bytes);
        }
        // None is exactly the LPT plan.
        let a = plan_layer(&st, &lins, 0, kx2.len(), s(0)).unwrap().0;
        let b = plan_layer_placed(&st, &lins, 0, kx2.len(), s(0), None)
            .unwrap()
            .0;
        assert_eq!(a, b);
        // Bad maps are refused: wrong length, rank >= tp, a rank with no expert.
        for bad in [&[0usize, 1][..], &[0, 1, 2, 0, 1, 0], &[0, 0, 0, 0, 0, 0]] {
            assert!(plan_layer_placed(&st, &lins, 0, 6, s(1), Some(bad)).is_err());
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}
