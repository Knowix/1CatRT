// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 prefill micro-batch planner (W13 OV-1), host side only.
//
// With `ONECAT_PREFILL_OVERLAP` set, an eligible prefill chunk runs each layer as two micro-batches
// (MB A = rows [0, s), MB B = rows [s, n), s = 64 * floor(n / 128)), A before B in every layer. The
// MBs must compute the same bits as the unsplit chunk, so every row-count-dependent choice of a
// micro-batch is made for the chunk ("plan rows", auditor CHECKPOINT-17 section 2):
//   - dense GEMMs: `plan_m` = chunk rows (`gemm_dispatch_plan.h`);
//   - DCP attention pieces (N1): the chunk's 240-row grid cut at the split row, every piece >= 16 rows
//     (a piece under 16 rows takes split-K attention and the 64-head launch);
//   - indexer layout (N2): the 240-row workspace / packed Q+W decisions use the chunk rows.
// Choices that follow the launch rows (mHC family at 128, router fused at <= 64, EXL3 grouped at >= 64,
// indexer top-k variants at <= 80) stay equal because both MBs have >= 128 rows.
// This file holds the pure planning logic (no GPU) and the per-row dispatch record the CPU test compares.

// The driver that calls `plan` is `overlap.rs` (OV-1b serial split).

use anyhow::{Result, bail};

use super::types::DSV41_DCP_CHUNK_ROWS;

/// `ONECAT_PREFILL_OVERLAP`: unset / `0` = off (default), `serial` = OV-1b (split, one stream),
/// `1` = OV-2 (split, collectives on the session comm stream).
pub(super) const OVERLAP_ENV: &str = "ONECAT_PREFILL_OVERLAP";
/// Both micro-batches need at least this many rows (mHC prefill family, CHECKPOINT-17 N3).
pub(super) const OV_MIN_MB_ROWS: usize = 128;
/// DCP attention pieces under this many rows take split-K attention (`onecat_attn_mla_dcp_int8`).
pub(super) const OV_MIN_PIECE_ROWS: usize = 16;
/// Chunk sizes with a ruling (CHECKPOINT-17 2b): 512-row chunks and prompt 19's 420-row tail, until a
/// tail-size identity run widens the list.
pub(super) const OV_CHUNK_ROWS: [usize; 2] = [420, 512];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OverlapMode {
    Off,
    Serial,
    Overlap,
}

impl OverlapMode {
    pub(super) fn parse(v: Option<&str>) -> Result<Self> {
        Ok(match v.map(str::trim) {
            None | Some("" | "0") => Self::Off,
            Some("serial") => Self::Serial,
            Some("1") => Self::Overlap,
            Some(other) => bail!("{OVERLAP_ENV}={other}: expected 0, serial or 1"),
        })
    }
}

/// Why a chunk takes today's unsplit path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum OvRefusal {
    ChunkSize,
    MultiSeq,
    OddStart,
    NoLocalKv,
    ShortMicroBatch,
    ShortPiece,
}

/// Rows `[row_start, row_start + rows)` of the chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct MicroBatch {
    pub row_start: usize,
    pub rows: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct OverlapPlan {
    pub chunk_rows: usize,
    pub mbs: [MicroBatch; 2],
}

/// What the planner needs to know about a prefill step.
#[derive(Clone, Copy, Debug)]
pub(super) struct OvStep<'a> {
    pub chunk_rows: usize,
    pub num_seqs: usize,
    /// Position of the chunk's first row in its sequence.
    pub first_pos: i64,
    pub localkv_attn: bool,
    pub sizes: &'a [usize],
}

#[inline]
pub(super) fn split_row(n: usize) -> usize {
    64 * (n / 128)
}

/// Rows of the attention piece that starts `chunk_off` rows into the chunk with `remaining` rows left
/// in the launch: the chunk's `DSV41_DCP_CHUNK_ROWS` grid. `chunk_off` = row within the launch for an
/// unsplit chunk, so today's pieces are unchanged.
#[inline]
pub(super) fn piece_rows(chunk_off: usize, remaining: usize) -> usize {
    remaining.min(DSV41_DCP_CHUNK_ROWS - chunk_off % DSV41_DCP_CHUNK_ROWS)
}

/// Pieces `(launch-relative start, rows)` of a launch of `rows` rows starting `start` rows into the chunk.
pub(super) fn pieces(start: usize, rows: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut r = 0;
    while r < rows {
        let p = piece_rows(start + r, rows - r);
        out.push((r, p));
        r += p;
    }
    out
}

pub(super) fn plan(step: &OvStep<'_>) -> std::result::Result<OverlapPlan, OvRefusal> {
    let n = step.chunk_rows;
    if !step.sizes.contains(&n) {
        return Err(OvRefusal::ChunkSize);
    }
    if step.num_seqs != 1 {
        return Err(OvRefusal::MultiSeq);
    }
    if step.first_pos % 2 != 0 {
        return Err(OvRefusal::OddStart);
    }
    if !step.localkv_attn {
        return Err(OvRefusal::NoLocalKv);
    }
    let s = split_row(n);
    let mbs = [
        MicroBatch {
            row_start: 0,
            rows: s,
        },
        MicroBatch {
            row_start: s,
            rows: n - s,
        },
    ];
    if mbs.iter().any(|mb| mb.rows < OV_MIN_MB_ROWS) {
        return Err(OvRefusal::ShortMicroBatch);
    }
    let short = |start: usize, rows: usize| {
        pieces(start, rows)
            .iter()
            .any(|&(_, p)| p < OV_MIN_PIECE_ROWS)
    };
    if short(0, n) || mbs.iter().any(|mb| short(mb.row_start, mb.rows)) {
        return Err(OvRefusal::ShortPiece);
    }
    Ok(OverlapPlan { chunk_rows: n, mbs })
}

#[cfg(test)] // the CPU dispatch-record test
/// DCP attention launch family of a piece (`onecat_attn_mla_dcp_int8` / lever 3.1 one-group launch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttnFamily {
    /// `num_tokens >= 16`, one split: the fused64 / one-group launch.
    Fused64,
    /// Split-K attention with this many splits (`base_ctas = rows * dcp < 64`).
    SplitK(u8),
}

#[cfg(test)]
pub(super) fn attn_family(piece_rows: usize, dcp: usize) -> AttnFamily {
    let base = piece_rows * dcp;
    if base < 64 {
        AttnFamily::SplitK(if base <= 8 {
            8
        } else if base <= 32 {
            4
        } else {
            2
        })
    } else {
        AttnFamily::Fused64
    }
}

#[cfg(test)] // the CPU dispatch-record test
/// Every row-count-dependent choice one row of a chunk meets (CHECKPOINT-17: "the per-row dispatch
/// record"). `launch_rows` = rows of the layer launch (chunk or MB), `plan_rows` = dispatch rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RowDispatch {
    pub gemm_rows: usize,
    pub idx_layout_rows: usize,
    pub attn: AttnFamily,
    pub one_group: bool,
    pub mhc_prefill: bool,
    pub router_fused: bool,
    pub exl3_grouped: bool,
    pub idx_topk_small: bool,
}

#[cfg(test)]
pub(super) fn row_dispatch(launch_rows: usize, plan_rows: usize, piece: usize) -> RowDispatch {
    let dispatch = launch_rows.max(plan_rows);
    RowDispatch {
        gemm_rows: dispatch,
        idx_layout_rows: dispatch,
        attn: attn_family(piece, 4),
        one_group: piece >= OV_MIN_PIECE_ROWS,
        mhc_prefill: launch_rows >= 128,
        router_fused: launch_rows <= 64,
        exl3_grouped: launch_rows >= 64,
        idx_topk_small: launch_rows <= 80,
    }
}

#[cfg(test)] // the CPU dispatch-record test
/// Per-row records of a chunk of `n` rows: unsplit, or split by `plan` (MB launches, chunk plan rows).
pub(super) fn chunk_records(n: usize, plan: Option<&OverlapPlan>) -> Vec<RowDispatch> {
    let mut out = Vec::with_capacity(n);
    let launches: Vec<(MicroBatch, usize)> = match plan {
        None => vec![(
            MicroBatch {
                row_start: 0,
                rows: n,
            },
            0,
        )],
        Some(p) => p.mbs.iter().map(|&mb| (mb, p.chunk_rows)).collect(),
    };
    for (mb, plan_rows) in launches {
        for (_, p) in pieces(mb.row_start, mb.rows) {
            out.extend(std::iter::repeat_n(row_dispatch(mb.rows, plan_rows, p), p));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(n: usize, sizes: &[usize]) -> OvStep<'_> {
        OvStep {
            chunk_rows: n,
            num_seqs: 1,
            first_pos: 0,
            localkv_attn: true,
            sizes,
        }
    }

    #[test]
    fn mode_parse() {
        assert_eq!(OverlapMode::parse(None).unwrap(), OverlapMode::Off);
        assert_eq!(OverlapMode::parse(Some("0")).unwrap(), OverlapMode::Off);
        assert_eq!(
            OverlapMode::parse(Some("serial")).unwrap(),
            OverlapMode::Serial
        );
        assert_eq!(OverlapMode::parse(Some("1")).unwrap(), OverlapMode::Overlap);
        assert!(OverlapMode::parse(Some("on")).is_err());
    }

    #[test]
    fn unsplit_pieces_are_today() {
        for n in 1..=4096 {
            let mut want = Vec::new();
            let mut r = 0;
            while r < n {
                let rows = (n - r).min(DSV41_DCP_CHUNK_ROWS);
                want.push((r, rows));
                r += rows;
            }
            assert_eq!(pieces(0, n), want, "n={n}");
        }
    }

    #[test]
    fn ruled_sizes() {
        let p = plan(&step(512, &OV_CHUNK_ROWS)).unwrap();
        assert_eq!(
            p.mbs[0],
            MicroBatch {
                row_start: 0,
                rows: 256
            }
        );
        assert_eq!(
            p.mbs[1],
            MicroBatch {
                row_start: 256,
                rows: 256
            }
        );
        assert_eq!(pieces(0, 256), vec![(0, 240), (240, 16)]);
        assert_eq!(pieces(256, 256), vec![(0, 224), (224, 32)]);
        let p = plan(&step(420, &OV_CHUNK_ROWS)).unwrap();
        assert_eq!(
            p.mbs[1],
            MicroBatch {
                row_start: 192,
                rows: 228
            }
        );
        assert_eq!(pieces(192, 228), vec![(0, 48), (48, 180)]);
        for n in [384, 433, 447, 448, 511, 2048] {
            assert_eq!(
                plan(&step(n, &OV_CHUNK_ROWS)),
                Err(OvRefusal::ChunkSize),
                "n={n}"
            );
        }
        let mut s = step(512, &OV_CHUNK_ROWS);
        s.first_pos = 7;
        assert_eq!(plan(&s), Err(OvRefusal::OddStart));
        s.first_pos = 0;
        s.num_seqs = 2;
        assert_eq!(plan(&s), Err(OvRefusal::MultiSeq));
        s.num_seqs = 1;
        s.localkv_attn = false;
        assert_eq!(plan(&s), Err(OvRefusal::NoLocalKv));
    }

    /// CHECKPOINT-17 2b CPU test: for every chunk size 384..=512 the split's per-row record equals the
    /// unsplit one whenever the planner accepts it (all sizes allowed here, to test the rules themselves).
    #[test]
    fn split_records_equal_unsplit() {
        let all: Vec<usize> = (1..=4096).collect();
        let mut accepted = 0;
        for n in 384..=512 {
            let unsplit = chunk_records(n, None);
            assert_eq!(unsplit.len(), n);
            match plan(&step(n, &all)) {
                Ok(p) => {
                    accepted += 1;
                    assert_eq!(chunk_records(n, Some(&p)), unsplit, "n={n}");
                }
                Err(e) => assert_eq!(e, OvRefusal::ShortPiece, "n={n}"),
            }
        }
        assert!(accepted > 100, "{accepted}");
        for n in OV_CHUNK_ROWS {
            let p = plan(&step(n, &OV_CHUNK_ROWS)).unwrap();
            assert_eq!(chunk_records(n, Some(&p)), chunk_records(n, None), "n={n}");
        }
    }

    /// Negative controls: without plan rows, or with pieces cut per MB launch (N1 at 433..447 rows),
    /// the records differ, so the test above can see a missing plan.
    #[test]
    fn negative_controls() {
        let p = plan(&step(512, &OV_CHUNK_ROWS)).unwrap();
        let no_plan: Vec<RowDispatch> = p
            .mbs
            .iter()
            .flat_map(|mb| {
                pieces(mb.row_start, mb.rows)
                    .into_iter()
                    .flat_map(move |(_, r)| std::iter::repeat_n(row_dispatch(mb.rows, 0, r), r))
            })
            .collect();
        assert_ne!(no_plan, chunk_records(512, None));
        for n in 433..=447 {
            let s = split_row(n);
            let b = n - s;
            let per_launch = pieces(0, b);
            assert!(
                per_launch.iter().any(|&(_, r)| r < OV_MIN_PIECE_ROWS),
                "n={n}"
            );
            assert!(
                pieces(s, b).iter().all(|&(_, r)| r >= OV_MIN_PIECE_ROWS),
                "n={n}"
            );
        }
        assert_eq!(attn_family(15, 4), AttnFamily::SplitK(2));
        assert_eq!(attn_family(16, 4), AttnFamily::Fused64);
    }
}
