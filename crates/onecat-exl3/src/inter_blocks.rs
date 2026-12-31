// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W19 "expert TP": every rank holds a slice of EVERY routed expert, cut along the FFN
// (intermediate) width in whole had128 blocks, instead of whole experts per rank (EP).
//
// exllamav3 stores a linear as W = diag(suh) H T H diag(svh) with H = blockwise had128 on both
// sides and T = independent tail-biting 16x16 trellis tiles (see `exl3`). So a cut of the
// intermediate dim at a multiple of 128:
//   - w1/w3 (out dim = intermediate): keeps the trellis n-tiles [c0/16, c1/16) of every k-row,
//     svh[c0..c1), the whole suh (input side);
//   - w2 (in dim = intermediate): keeps the trellis k-tiles [c0/16, c1/16), suh[c0..c1), the
//     whole svh (output side);
// byte for byte the checkpoint's own tiles and scales, no re-quantisation. exllamav3's own
// tensor-parallel loader cuts EXL3 linears the same way (`LinearEXL3.tp_import_split`).
//
// DeepSeek-V4.1 routed experts have inter = 2304 = 18 x 128, so TP4 cannot be even (576 is not a
// whole block): ranks get 5/5/4/4 blocks (640/640/512/512). Which two ranks are wide rotates with
// the layer, so over any multiple of `tp` consecutive layers every rank holds the same number of
// wide layers (equal routed bytes per GPU when the layers have equal bytes, as in Mia's pack).
// The w2 partial outputs of the ranks are summed by the MoE block's existing all-reduce.

use anyhow::{Result, bail, ensure};

use crate::dsv41::ExpertProj;
use crate::exl3::{Exl3Linear, HAD_BLOCK};
use crate::plan::ExpertSplit;

/// Number of had128 blocks rank `rank` holds at `layer` (`blocks` = inter / 128 in total).
/// The `blocks % tp` extra blocks go to ranks `layer % tp, layer % tp + 1, ...` (mod tp).
pub fn blocks_of_rank(blocks: usize, tp: usize, rank: usize, layer: usize) -> usize {
    let (base, extra) = (blocks / tp, blocks % tp);
    let pos = (rank + tp - layer % tp) % tp;
    base + usize::from(pos < extra)
}

/// `(first column, width)` of rank `rank`'s intermediate slice at `layer`: contiguous in rank
/// order, whole had128 blocks, every rank at least one block.
pub fn inter_block_range(
    inter: usize,
    tp: usize,
    rank: usize,
    layer: usize,
) -> Result<(usize, usize)> {
    ensure!(tp >= 1 && rank < tp, "rank {rank} of tp {tp}");
    ensure!(
        inter.is_multiple_of(HAD_BLOCK),
        "intermediate {inter} is not whole had128 blocks"
    );
    let blocks = inter / HAD_BLOCK;
    ensure!(
        blocks >= tp,
        "intermediate {inter} has {blocks} had128 blocks, fewer than tp {tp}"
    );
    let start: usize = (0..rank)
        .map(|r| blocks_of_rank(blocks, tp, r, layer))
        .sum();
    let len = blocks_of_rank(blocks, tp, rank, layer);
    Ok((start * HAD_BLOCK, len * HAD_BLOCK))
}

/// The routed-expert split from `ONECAT_EXL3_EXPERT_SPLIT` (`split`) and W19's opt-in
/// `ONECAT_EXL3_EXPERT_TP` (`expert_tp`): unset/`0` keeps the old rule (inter at TP <= 2, ep
/// above; an explicit `inter` at TP4 fails later in `check_inter_split`); `1` selects
/// [`ExpertSplit::InterBlocks`] whatever `split` says (the launchers pin `ep`).
pub fn expert_split_from_env(
    split: Option<&str>,
    expert_tp: Option<&str>,
    tp: usize,
) -> Result<ExpertSplit> {
    let base = match split {
        Some("ep") => ExpertSplit::ExpertParallel,
        Some("inter") => ExpertSplit::Inter,
        None if tp <= 2 => ExpertSplit::Inter,
        None => ExpertSplit::ExpertParallel,
        Some(other) => bail!("ONECAT_EXL3_EXPERT_SPLIT={other}: expected 'inter' or 'ep'"),
    };
    match expert_tp {
        None | Some("") | Some("0") => Ok(base),
        Some("1") => Ok(ExpertSplit::InterBlocks),
        Some(other) => bail!("ONECAT_EXL3_EXPERT_TP={other}: expected 0 or 1"),
    }
}

/// Device bytes of the rank-local slice `[c0, c0 + len)` of one routed expert linear
/// (trellis + suh + svh; `mul1` is a kernel constant). w1/w3: n-tiles of the slice, whole suh,
/// svh slice. w2: k-tiles of the slice, suh slice, whole svh.
pub fn block_slice_bytes(lin: &Exl3Linear, proj: ExpertProj, len: usize) -> u64 {
    let tile = lin.tile_bytes() as u64;
    let (l, h) = (len as u64, 2u64);
    match proj {
        ExpertProj::W1 | ExpertProj::W3 => {
            lin.k_tiles() as u64 * (l / 16) * tile + lin.suh.nbytes + l * h
        }
        ExpertProj::W2 => (l / 16) * lin.n_tiles() as u64 * tile + l * h + lin.svh.nbytes,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::exl3::collect_linears;
    use crate::expert_pack::{PackPart, RankSlice, VecSink, pack_layer, plan_layer};
    use crate::st::ShardedSafetensors;
    use crate::st::tests::make_safetensors;

    #[test]
    fn dsv41_tp4_is_5_5_4_4_rotating() {
        // 2304 = 18 blocks over 4 ranks.
        let w = |l: usize| -> Vec<usize> {
            (0..4)
                .map(|r| inter_block_range(2304, 4, r, l).unwrap().1)
                .collect()
        };
        assert_eq!(w(0), vec![640, 640, 512, 512]);
        assert_eq!(w(1), vec![512, 640, 640, 512]);
        assert_eq!(w(2), vec![512, 512, 640, 640]);
        assert_eq!(w(3), vec![640, 512, 512, 640]);
        assert_eq!(w(4), w(0));
        // Contiguous, covering [0, 2304) exactly, every cut on a had128 boundary.
        for l in 0..8 {
            let mut c = 0;
            for r in 0..4 {
                let (s, n) = inter_block_range(2304, 4, r, l).unwrap();
                assert_eq!(s, c, "layer {l} rank {r}");
                assert!(s.is_multiple_of(128) && n.is_multiple_of(128) && n > 0);
                c += n;
            }
            assert_eq!(c, 2304);
        }
        // Over 40 layers every rank is wide exactly 20 times (equal bytes per GPU).
        for r in 0..4 {
            let wide = (0..40)
                .filter(|&l| inter_block_range(2304, 4, r, l).unwrap().1 == 640)
                .count();
            assert_eq!(wide, 20, "rank {r}");
        }
    }

    #[test]
    fn even_splits_match_the_plain_inter_split() {
        // TP2: 9 + 9 blocks, independent of the layer (what ExpertSplit::Inter does).
        for l in 0..5 {
            assert_eq!(inter_block_range(2304, 2, 0, l).unwrap(), (0, 1152));
            assert_eq!(inter_block_range(2304, 2, 1, l).unwrap(), (1152, 1152));
        }
        assert_eq!(inter_block_range(512, 4, 3, 7).unwrap(), (384, 128));
        assert_eq!(inter_block_range(2304, 1, 0, 3).unwrap(), (0, 2304));
    }

    /// Synthetic layer 0: `kx2.len()` experts, hidden `h`, intermediate `i`; every trellis int16
    /// word = tile index ^ (expert << 12), suh/svh element j = j ^ (expert << 8) (as u16 bits).
    fn synth(dir: &std::path::Path, h: usize, i: usize, kx2: &[u32]) -> ShardedSafetensors {
        std::fs::create_dir_all(dir).unwrap();
        let mut t: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();
        let vec16 = |n: usize, e: usize| -> Vec<u8> {
            (0..n)
                .flat_map(|j| ((j as u16) ^ ((e as u16) << 8)).to_le_bytes())
                .collect()
        };
        for (e, &k2) in kx2.iter().enumerate() {
            let w = 8 * k2 as usize;
            for (p, kin, nout) in [("w1", h, i), ("w3", h, i), ("w2", i, h)] {
                let b = format!("layers.0.ffn.experts.{e}.{p}");
                let tiles = (kin / 16) * (nout / 16);
                let tr: Vec<u8> = (0..tiles)
                    .flat_map(|x| std::iter::repeat_n(x, w))
                    .flat_map(|x| ((x as u16) ^ ((e as u16) << 12)).to_le_bytes())
                    .collect();
                t.push((
                    format!("{b}.trellis"),
                    "I16",
                    vec![kin / 16, nout / 16, w],
                    tr,
                ));
                t.push((format!("{b}.suh"), "F16", vec![kin], vec16(kin, e)));
                t.push((format!("{b}.svh"), "F16", vec![nout], vec16(nout, e)));
                t.push((
                    format!("{b}.mul1"),
                    "I32",
                    vec![],
                    0x83DC_D12Du32.to_le_bytes().to_vec(),
                ));
            }
        }
        let refs: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = t
            .iter()
            .map(|(n, d, s, b)| (n.as_str(), *d, s.clone(), b.clone()))
            .collect();
        std::fs::write(dir.join("r.safetensors"), make_safetensors(&refs)).unwrap();
        let wm: serde_json::Map<String, serde_json::Value> = t
            .iter()
            .map(|(n, ..)| (n.clone(), serde_json::json!("r.safetensors")))
            .collect();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({ "weight_map": wm })).unwrap(),
        )
        .unwrap();
        ShardedSafetensors::open(dir).unwrap()
    }

    fn word(b: &[u8], i: usize) -> u16 {
        u16::from_le_bytes([b[2 * i], b[2 * i + 1]])
    }

    #[test]
    fn tp4_uneven_pack_is_the_checkpoint_bytes_once() {
        let dir = std::env::temp_dir().join(format!("onecat_exl3_w19_{}", std::process::id()));
        // h = 256, i = 768 = 6 blocks -> 2/2/1/1 (layer 0); Mia's K2 mix.
        let (h, i, kx2) = (256usize, 768usize, [3u32, 2, 5, 4, 3]);
        let st = synth(&dir, h, i, &kx2);
        let lins = collect_linears(&st).unwrap();
        let ne = kx2.len();
        let mut trellis = [0u64; 3];
        let mut col = 0usize;
        for rank in 0..4 {
            let s = RankSlice {
                tp: 4,
                rank,
                split: ExpertSplit::InterBlocks,
            };
            let (t, local) = plan_layer(&st, &lins, 0, ne, s).unwrap();
            let (c0, il) = inter_block_range(i, 4, rank, 0).unwrap();
            assert_eq!((c0, il), (col, if rank < 2 { 256 } else { 128 }));
            col += il;
            assert_eq!(t.inter_local, il);
            assert_eq!(t.local_experts, (0..ne).collect::<Vec<_>>());
            assert!(t.global_to_local.iter().all(|&g| g >= 0));
            let mut v = VecSink::default();
            pack_layer(&st, &t, &local, &mut v).unwrap();
            let got: BTreeMap<PackPart, u64> =
                v.parts.iter().map(|(p, b)| (*p, b.len() as u64)).collect();
            assert_eq!(got, t.part_bytes, "rank {rank}");
            // block_slice_bytes = what the pack moves, per projection.
            let sum = |pr: ExpertProj, w: usize| -> u64 {
                local.iter().map(|l| block_slice_bytes(&l[w], pr, il)).sum()
            };
            let p = |x: PackPart| t.part_bytes[&x];
            assert_eq!(
                sum(ExpertProj::W1, 0),
                p(PackPart::W1) + p(PackPart::Suh1) + p(PackPart::Svh1)
            );
            assert_eq!(
                sum(ExpertProj::W2, 1),
                p(PackPart::W2) + p(PackPart::Suh2) + p(PackPart::Svh2)
            );
            trellis[0] += p(PackPart::W1);
            trellis[1] += p(PackPart::W2);
            trellis[2] += p(PackPart::W3);
            // Contents, expert 1 (K2 = 2: 16 words per tile, tiles in exllamav3 order).
            let e = 1usize;
            let tw = 8 * kx2[e] as usize;
            let (nt, ktl, nl) = (i / 16, h / 16, il / 16);
            let w1 = &v.parts[&PackPart::W1][(t.offs13_words[e] * 4) as usize..];
            let tag = |tile: usize| (tile as u16) ^ ((e as u16) << 12);
            // w1 slice = n-tiles [c0/16, c0/16 + nl) of every k-row.
            for tk in [0, ktl - 1] {
                for tn in [0, nl - 1] {
                    assert_eq!(word(w1, (tk * nl + tn) * tw), tag(tk * nt + c0 / 16 + tn));
                }
            }
            // w2 slice = k-tiles [c0/16, c0/16 + nl), all h/16 n-tiles.
            let w2 = &v.parts[&PackPart::W2][(t.offs2_words[e] * 4) as usize..];
            let tw2 = 8 * kx2[e] as usize;
            assert_eq!(word(w2, 0), tag(c0 / 16 * (h / 16)));
            assert_eq!(
                word(w2, (nl * (h / 16) - 1) * tw2),
                tag((c0 / 16 + nl) * (h / 16) - 1)
            );
            // Scales: suh1 whole, svh1 / suh2 the slice, svh2 whole.
            let sc = |x: PackPart, len: usize, j: usize| word(&v.parts[&x][2 * e * len..], j);
            let tag8 = |j: usize| (j as u16) ^ ((e as u16) << 8);
            assert_eq!(sc(PackPart::Suh1, h, h - 1), tag8(h - 1));
            assert_eq!(sc(PackPart::Svh1, il, 0), tag8(c0));
            assert_eq!(sc(PackPart::Suh2, il, il - 1), tag8(c0 + il - 1));
            assert_eq!(sc(PackPart::Svh2, h, 0), tag8(0));
        }
        assert_eq!(col, i);
        // Every trellis byte of the layer moved exactly once over the 4 ranks.
        for (j, w) in ["w1", "w2", "w3"].iter().enumerate() {
            let all: u64 = lins
                .iter()
                .filter(|(k, _)| k.ends_with(w))
                .map(|(_, l)| l.trellis.nbytes)
                .sum();
            assert_eq!(trellis[j], all, "{w}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn env_rule_is_unchanged_unless_expert_tp_is_1() {
        use ExpertSplit::*;
        let f = expert_split_from_env;
        // Old behaviour, flag unset or 0.
        for tp_flag in [None, Some(""), Some("0")] {
            assert_eq!(f(None, tp_flag, 2).unwrap(), Inter);
            assert_eq!(f(None, tp_flag, 4).unwrap(), ExpertParallel);
            assert_eq!(f(Some("ep"), tp_flag, 4).unwrap(), ExpertParallel);
            assert_eq!(f(Some("inter"), tp_flag, 4).unwrap(), Inter);
        }
        // Opt-in wins over the launchers' pinned `ep`.
        assert_eq!(f(Some("ep"), Some("1"), 4).unwrap(), InterBlocks);
        assert_eq!(f(None, Some("1"), 4).unwrap(), InterBlocks);
        assert!(f(Some("ep"), Some("yes"), 4).is_err());
        assert!(f(Some("tp"), None, 4).is_err());
    }

    #[test]
    fn bad_shapes_are_refused() {
        assert!(inter_block_range(2300, 4, 0, 0).is_err()); // not whole blocks
        assert!(inter_block_range(384, 4, 0, 0).is_err()); // 3 blocks < 4 ranks
        assert!(inter_block_range(2304, 4, 4, 0).is_err()); // rank out of range
    }
}
