// SPDX-License-Identifier: Apache-2.0
// 1CatRT — CPU tests of the steps of two prompt chunks (microbatch_pair.rs): the order of the parts and the memory.

use super::*;

const LAYERS: usize = 40;

/// A 40-layer model as DeepSeek-V4.1: gates at 1 and 14, captures at 37..=39.
fn kinds() -> Vec<LayerKind> {
    let kind = |li| LayerKind {
        first: li == 0,
        engram: li == 1 || li == 14,
        capture: li >= 37,
        cut: false,
    };
    (0..LAYERS).map(kind).collect()
}

fn plan(cuts: [Option<usize>; 2], ahead: bool) -> Vec<(usize, usize, ChunkPart)> {
    let layers = pair_parts(&kinds(), cuts, ahead).into_iter().enumerate();
    layers
        .flat_map(|(li, parts)| parts.into_iter().map(move |(k, p)| (li, k, p)))
        .collect()
}

const CUTS: [[Option<usize>; 2]; 5] = [
    [Some(20), Some(20)],
    [Some(20), Some(29)],
    [Some(33), Some(38)],
    [Some(36), None],
    [Some(29), None],
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum At {
    Start,
    EmbedSum,
    /// Residual complete; `true` = mixes and attention input of this layer are there.
    Ready(bool),
    AttentionSum,
    MoeSum,
    Done,
}

#[test]
fn every_chunk_runs_the_parts_of_its_own_step_in_order() {
    for cuts in CUTS {
        for ahead in [false, true] {
            let mut at = [At::Start; 2];
            let mut layer = [0usize; 2];
            for (li, k, part) in plan(cuts, ahead) {
                let gate = li == 1 || li == 14;
                match part {
                    ChunkPart::Gather(_) => continue,
                    ChunkPart::Embed => {
                        assert_eq!(at[k], At::Start);
                        at[k] = At::EmbedSum;
                    }
                    ChunkPart::Ingress => {
                        assert_eq!(at[k], At::EmbedSum);
                        at[k] = At::Ready(false);
                    }
                    ChunkPart::Settle => {
                        assert_eq!(at[k], At::MoeSum, "layer {li}");
                        at[k] = At::Ready(li < LAYERS && !gate);
                    }
                    ChunkPart::Engram => {
                        assert!(gate);
                        assert_eq!(at[k], At::Ready(false), "the gate changes the mix input");
                    }
                    ChunkPart::Capture => {
                        assert_eq!(k, 1, "one chunk of a step may fill the drafter context");
                        assert!(matches!(at[k], At::Ready(_)));
                    }
                    ChunkPart::Mixes => {
                        assert_eq!(at[k], At::Ready(false), "layer {li}");
                        at[k] = At::Ready(true);
                    }
                    ChunkPart::KvOnly => {
                        assert_eq!((at[k], cuts[k]), (At::Ready(true), Some(li)));
                        at[k] = At::Done;
                    }
                    ChunkPart::Attention => {
                        assert_eq!(at[k], At::Ready(true), "layer {li}");
                        at[k] = At::AttentionSum;
                    }
                    ChunkPart::Moe => {
                        assert_eq!(at[k], At::AttentionSum, "layer {li}");
                        at[k] = At::MoeSum;
                    }
                }
                assert!(layer[k] <= li);
                layer[k] = li;
            }
            for k in 0..2 {
                let end = cuts[k].map_or(At::Ready(false), |_| At::Done);
                assert_eq!(at[k], end, "{cuts:?} chunk {k}");
                assert_eq!(layer[k], cuts[k].unwrap_or(LAYERS));
            }
        }
    }
}

/// Chunk 1 reads the KV, the window rings and the compressor state that chunk 0 leaves at a layer.
#[test]
fn chunk_0_writes_a_layer_before_chunk_1_reads_it() {
    for cuts in CUTS {
        let parts = plan(cuts, true);
        let writes = |li: usize, k: usize| {
            let kv = |p| matches!(p, ChunkPart::Attention | ChunkPart::KvOnly);
            parts
                .iter()
                .position(|&(l, c, p)| (l, c) == (li, k) && kv(p))
        };
        for li in 0..LAYERS {
            let (first, second) = (writes(li, 0), writes(li, 1));
            assert_eq!(first.is_some(), cuts[0].is_none_or(|c| li <= c));
            assert_eq!(second.is_some(), cuts[1].is_none_or(|c| li <= c));
            if let (Some(a), Some(b)) = (first, second) {
                assert!(a < b, "layer {li}");
            }
        }
    }
}

/// host_reduce.cpp has two slots; one gather is open at a time and ends before the next one starts.
#[test]
fn two_sums_at_most_are_open_and_every_gate_finds_its_rows() {
    for cuts in CUTS {
        let mut open = [false; 2];
        let (mut gather, mut landed) = (None, Vec::new());
        let mut gates = Vec::new();
        for (li, k, part) in plan(cuts, true) {
            match part {
                ChunkPart::Embed | ChunkPart::Attention => {
                    assert!(!open[k], "layer {li}");
                    open[k] = true;
                }
                ChunkPart::Moe => assert!(open[k], "layer {li}"), // ends one, starts the next
                ChunkPart::Ingress | ChunkPart::Settle => assert!(mem::take(&mut open[k])),
                ChunkPart::Gather(at) => {
                    landed.extend(gather.replace((k, at)));
                    // The chunk's own gather buffer: the gate that read it last is behind us.
                    let unread = landed
                        .iter()
                        .filter(|&&(c, l)| c == k && !gates.contains(&(c, l)));
                    assert_eq!(unread.count(), 0, "layer {li}");
                }
                ChunkPart::Engram => {
                    if gather == Some((k, li)) {
                        landed.extend(gather.take());
                    }
                    assert!(landed.contains(&(k, li)), "layer {li} chunk {k}");
                    gates.push((k, li));
                }
                _ => {}
            }
        }
        assert_eq!(open, [false; 2]);
        assert_eq!((gather, gates.len()), (None, 4));
    }
}

#[test]
fn the_gathers_start_ahead_of_their_gates() {
    let at = |layer, behind_gate, chunk, at| GatherStart {
        layer,
        behind_gate,
        chunk,
        at,
    };
    let starts = gather_starts(&kinds());
    assert_eq!(starts[..2], [at(0, false, 0, 1), at(1, true, 1, 1)]);
    let (a, b) = (starts[2], starts[3]);
    assert_eq!((a.chunk, a.at, b.chunk, b.at), (0, 14, 1, 14));
    assert!(1 < a.layer && a.layer < b.layer && b.layer < 14);
    assert!(!a.behind_gate && !b.behind_gate);
}

/// The buffers of chunk 1 of the 4-card model fit the index score buffer it has anyway.
#[test]
fn the_second_chunk_needs_no_memory_of_its_own() {
    let (hidden, hc, tp, blocks) = (5_120, 4, 4, 49_152);
    let bytes = side_bytes(hidden, hc, tp, blocks);
    assert!((100 << 20..120 << 20).contains(&bytes), "{bytes}");
    assert!(bytes + 2 * 2 * 786_432 < 96 * 786_432 * 2);
}
