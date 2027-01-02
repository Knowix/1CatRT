// SPDX-License-Identifier: Apache-2.0
// 1CatRT — CPU tests of the prompt steps in halves (microbatch.rs): where the rows are cut, and the order of the parts.

use super::*;

/// Row counts of the attention launches of `rows` rows (mla_dcp.rs).
fn attention_pieces(mut rows: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while rows > 0 {
        out.push(rows.min(DSV41_DCP_CHUNK_ROWS));
        rows -= out[out.len() - 1];
    }
    out
}

#[test]
fn halves_keep_the_attention_pieces_and_stay_above_the_small_row_kernels() {
    let mut split = 0;
    for rows in 1..=1024 {
        let Some(h) = halves(rows) else {
            assert!(!(384..=512).contains(&rows), "{rows}");
            continue;
        };
        split += 1;
        assert_eq!(h[0] + h[1], rows);
        assert!(h.iter().all(|&n| n > 128), "{h:?}");
        let pieces: Vec<usize> = h.iter().flat_map(|&n| attention_pieces(n)).collect();
        assert_eq!(pieces, attention_pieces(rows), "{rows} rows");
    }
    assert_eq!(split, 512 - 384 + 1);
    assert_eq!(halves(512), Some([240, 272]));
}

#[test]
fn the_kv_limit_keeps_one_scoring_piece_per_step() {
    for mib in [96usize, 160, 292] {
        let ws = mib << 20;
        let limit = kv_len_limit(ws);
        assert!(limit >= 65_536, "{mib} MiB: {limit}");
        // mla_dcp.rs: 2 bytes per key, block maxima of 2 bytes per 8 keys, 2,048 bytes of room for the alignment.
        let row = limit * 2 + limit / 8 * 2;
        assert!((ws - 2048) / row >= MAX_ROWS, "{mib} MiB");
        assert!(limit.is_multiple_of(64));
    }
    assert_eq!(kv_len_limit(0), 0);
}

/// A 40-layer model as DeepSeek-V4.1: gates at 1 and 14, captures at 37..=39.
fn step(cut: Option<usize>) -> Vec<(usize, Part)> {
    let mut out = Vec::new();
    for li in 0..40 {
        let kind = LayerKind {
            first: li == 0,
            engram: li == 1 || li == 14,
            capture: li >= 37,
            cut: cut == Some(li),
        };
        out.extend(layer_parts(kind).into_iter().map(|p| (li, p)));
        if kind.cut {
            return out;
        }
    }
    out.extend([(40, Part::Settle(0)), (40, Part::Settle(1))]);
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Half {
    /// Residual complete; `true` = mixes and attention input of this layer are there.
    Ready(bool),
    AttentionSum,
    MoeSum,
}

#[test]
fn every_part_finds_what_it_needs_and_two_sums_at_most_are_open() {
    for cut in [None, Some(20), Some(21), Some(38)] {
        let mut at = [Half::Ready(false); 2];
        let mut beside_compute = 0;
        let (mut gates, mut captures, mut kv_only) = (0, 0, 0);
        for (li, part) in step(cut) {
            match part {
                Part::Settle(k) => {
                    assert_eq!(at[k], Half::MoeSum, "layer {li}");
                    at[k] = Half::Ready(li < 40 && li != 1 && li != 14);
                }
                Part::Mixes(k) => {
                    for k in k.map_or(vec![0, 1], |k| vec![k]) {
                        assert_eq!(at[k], Half::Ready(false), "layer {li}");
                        at[k] = Half::Ready(true);
                    }
                }
                Part::Engram => {
                    assert_eq!(
                        at,
                        [Half::Ready(false); 2],
                        "the gate changes the mix input"
                    );
                    gates += 1;
                }
                Part::Capture => {
                    assert!(at.iter().all(|h| matches!(h, Half::Ready(_))));
                    captures += 1;
                }
                Part::KvOnly => {
                    assert_eq!(at, [Half::Ready(true); 2]);
                    kv_only += 1;
                }
                Part::Attention(k) => {
                    assert_eq!(at[k], Half::Ready(true), "layer {li}");
                    if k == 1 {
                        assert_eq!(at[0], Half::AttentionSum, "half 1 reads the KV of half 0");
                    }
                    at[k] = Half::AttentionSum;
                }
                Part::Moe(k) => {
                    assert_eq!(at[k], Half::AttentionSum, "layer {li}");
                    at[k] = Half::MoeSum;
                }
            }
            if matches!(part, Part::Attention(1) | Part::Moe(_)) {
                // While this part computed, the other half's sum was on its way.
                beside_compute += 1;
            }
        }
        assert!(at.iter().all(|h| matches!(h, Half::Ready(_))), "{at:?}");
        let layers = cut.unwrap_or(40);
        assert_eq!(beside_compute, 3 * layers);
        assert_eq!(kv_only, usize::from(cut.is_some()));
        assert_eq!(gates, 2);
        assert_eq!(
            captures,
            (layers + usize::from(cut.is_some()))
                .saturating_sub(37)
                .min(3)
        );
    }
}

#[test]
fn the_switch_takes_five_values() {
    for (v, want) in [
        (None, (Mode::Off, false)),
        (Some(""), (Mode::Off, false)),
        (Some("0"), (Mode::Off, false)),
        (Some("1"), (Mode::Halves, false)),
        (Some("idle"), (Mode::Halves, true)),
        (Some(" 2 "), (Mode::Chunks, false)),
        (Some("2-idle"), (Mode::Chunks, true)),
    ] {
        assert_eq!(parse_mode(v).ok(), Some(want), "{v:?}");
    }
    for v in ["3", "yes", "-1", "idle-2"] {
        assert!(parse_mode(Some(v)).is_err(), "{v}");
    }
}
