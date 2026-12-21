// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 prefill "local KV" planner (W13 lever 3), host side only.
//
// With `ONECAT_PREFILL_LOCALKV=1` every rank keeps a local copy ("shadow") of the compressed-KV rows
// that the three other DCP shards own, for one prefilling sequence. The compressor already computes
// every row on every rank (only the INT8 write filters by owner), so the shadow is filled by three
// extra launches of the same write kernel. The DCP attention then runs the unchanged kernel once per
// shard on local data instead of exchanging Q (all_gather) and O+LSE (all_to_all).
//
// This file holds the pure planning logic (no GPU): which steps may use the shadow, and the remapped
// block table that points the unchanged kernels at the shadow. Remap rule: a live block `vb` owned by
// a foreign shard `s` becomes `(j << dcp_shift) | s`, `j` = its index among the sequence's foreign
// blocks in logical order, so the kernels' `vb >> dcp_shift` lands on shadow slot `j`. Own blocks stay
// unchanged (the own shard runs on the main cache with the original table). Owner bits never change,
// so every owner test in the kernels gives the same answer as today.

use std::collections::HashSet;

/// `ONECAT_PREFILL_LOCALKV` switch (default off).
pub(super) const LOCALKV_ENV: &str = "ONECAT_PREFILL_LOCALKV";
/// `ONECAT_PREFILL_LOCALKV_MIB` shadow buffer size per rank (default 102 MiB).
pub(super) const LOCALKV_MIB_ENV: &str = "ONECAT_PREFILL_LOCALKV_MIB";
pub(super) const LOCALKV_DEFAULT_MIB: usize = 102;
/// `ONECAT_PREFILL_LOCALKV_GROUP` (lever 3.1, default off): pieces of >= 16 rows run one 16-head launch
/// per shard straight into the recv slots instead of the 64-head launch on zero-padded Q + slot copies.
pub(super) const LOCALKV_GROUP_ENV: &str = "ONECAT_PREFILL_LOCALKV_GROUP";
/// Diagnostic (auditor L3-3): layers whose local-KV attention also runs today's path and compares.
pub(super) const LOCALKV_VERIFY_ENV: &str = "ONECAT_DSV41_L3_VERIFY_LAYERS";
/// Steps with `max_q_len <= 16` write the window ring directly (decode / verify path): never local KV.
pub(super) const LOCALKV_MIN_Q_LEN: i32 = 17;
/// INT8 compressed-KV row (512 B) + 8 FP32 group scales, per compressed row.
pub(super) const COMP_ROW_BYTES: usize = 512 + 8 * 4;

/// Bytes of one shadow block slot across all compressed caches of this rank.
pub(super) fn shadow_slot_bytes(comp_cache_ratios: &[i32], block_size: i32) -> usize {
    comp_cache_ratios
        .iter()
        .map(|&r| ((block_size / r.max(1)).max(1) as usize) * COMP_ROW_BYTES)
        .sum()
}

/// Foreign block slots that fit in `mib` (the last slot of the buffer is the shadow dummy block).
pub(super) fn shadow_cap_blocks(mib: usize, slot_bytes: usize) -> usize {
    (mib << 20)
        .checked_div(slot_bytes)
        .unwrap_or(0)
        .saturating_sub(1)
}

/// Full-length (`max_context`) sequences the KV pool holds.
pub(super) fn kv_full_ctx_slots(
    usable_kv_blocks: usize,
    block_size: usize,
    max_context: usize,
) -> usize {
    usable_kv_blocks
        .saturating_mul(block_size)
        .checked_div(max_context.max(1))
        .unwrap_or(0)
}

/// Remapped ids `(j << shift) | s` with `j < cap` must stay below the virtual dummy block id (the
/// kernels test `vb == virtual_dummy_block` before the owner test).
pub(super) fn remap_fits_below_dummy(
    cap_blocks: usize,
    dcp_shift: u32,
    virtual_dummy_block: i32,
) -> bool {
    let top = (cap_blocks as u64) << dcp_shift;
    virtual_dummy_block >= 0 && top <= virtual_dummy_block as u64
}

/// `"2,14,20,39"` -> `[2, 14, 20, 39]`; `None` on an empty or unparsable list.
pub(super) fn parse_layer_list(v: &str) -> Option<Vec<usize>> {
    let out: Option<Vec<usize>> = v
        .split(',')
        .map(|t| t.trim().parse::<usize>().ok())
        .collect();
    out.filter(|l| !l.is_empty())
}

/// FNV-1a 64 over bytes (diagnostic hashes compared across ranks).
pub(super) fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Byte differences of slot `s` (O part and LSE part, padding excluded) between two recv layouts.
pub(super) fn slot_diffs(
    a: &[u8],
    b: &[u8],
    slot_bytes: usize,
    o_bytes: usize,
    lse_bytes: usize,
    s: usize,
) -> (usize, usize) {
    let cnt = |off: usize, n: usize| {
        a.get(off..off + n)
            .zip(b.get(off..off + n))
            .map_or(n, |(x, y)| x.iter().zip(y).filter(|(p, q)| p != q).count())
    };
    (
        cnt(s * slot_bytes, o_bytes),
        cnt(s * slot_bytes + o_bytes, lse_bytes),
    )
}

/// The tracked sequence: its state slot, the block-table prefix whose rows the shadow holds, and the
/// number of positions [0, covered) whose compressed rows are in the shadow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Track {
    pub state_slot: i32,
    pub prefix: Vec<i32>,
    pub covered: i32,
}

/// Pool blocks `refilled` were written from host RAM: a track that names one of them describes old contents.
pub(super) fn keep_after_refill(track: Option<Track>, refilled: &[i32]) -> Option<Track> {
    let refilled: HashSet<i32> = refilled.iter().copied().collect();
    track.filter(|t| !t.prefix.iter().any(|b| refilled.contains(b)))
}

/// Host view of one step (`StepInput` fields).
pub(super) struct StepView<'a> {
    pub num_seqs: i32,
    pub num_tokens: i32,
    pub max_q_len: i32,
    pub is_pure_decode: bool,
    pub positions: &'a [i32],
    pub seq_lens: &'a [i32],
    pub state_slots: &'a [i32],
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: i32,
}

/// Rank geometry for the remap.
#[derive(Clone, Copy, Debug)]
pub(super) struct Geometry {
    pub block_size: i32,
    pub dcp_size: i32,
    pub dcp_rank: i32,
    pub virtual_dummy_block: i32,
    pub cap_blocks: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Plan {
    /// Not a single-sequence prefill step: today's path. `invalidate` when the step carries the tracked
    /// sequence (its KV then advances without the shadow).
    NotPrefill { invalidate: bool },
    /// A single-sequence prefill step that cannot use the shadow: today's path, shadow dropped.
    Fallback { reason: &'static str },
    /// Use the shadow. `table` is the remapped row (`max_blocks_per_seq` entries); `next` is the track
    /// once this step's forward completes.
    Use {
        table: Vec<i32>,
        next: Track,
        foreign_blocks: usize,
    },
}

/// Remap one block-table row for `nb` live blocks. `Err(reason)` on a dummy / unset entry in the live
/// range or when the foreign blocks exceed the shadow capacity.
pub(super) fn remap_row(
    row: &[i32],
    nb: usize,
    g: &Geometry,
) -> Result<(Vec<i32>, usize), &'static str> {
    if g.dcp_size < 2 || (g.dcp_size & (g.dcp_size - 1)) != 0 || nb > row.len() {
        return Err("geometry");
    }
    let mask = g.dcp_size - 1;
    let shift = g.dcp_size.trailing_zeros();
    let mut out = row.to_vec();
    let mut j = 0usize;
    for (lb, &vb) in row.iter().enumerate().take(nb) {
        if vb < 0 || vb == g.virtual_dummy_block {
            return Err("dummy-or-unset-block-in-live-range");
        }
        let owner = vb & mask;
        if owner == g.dcp_rank {
            continue;
        }
        if j >= g.cap_blocks {
            return Err("shadow-capacity");
        }
        out[lb] = ((j as i32) << shift) | owner;
        j += 1;
    }
    Ok((out, j))
}

/// Decide how a step runs. Deterministic in its inputs, which are identical on every rank, so all
/// ranks take the same path (the collectives of today's path stay matched).
pub(super) fn plan_step(v: &StepView<'_>, g: &Geometry, track: Option<&Track>) -> Plan {
    let carries_tracked = |t: Option<&Track>| {
        t.is_some_and(|t| {
            v.state_slots
                .iter()
                .take(v.num_seqs.max(0) as usize)
                .any(|&s| s == t.state_slot)
        })
    };
    if v.num_seqs != 1 || v.is_pure_decode || v.max_q_len < LOCALKV_MIN_Q_LEN {
        return Plan::NotPrefill {
            invalidate: carries_tracked(track),
        };
    }
    let n = v.num_tokens.max(0) as usize;
    if n == 0 || v.positions.len() < n || v.seq_lens.is_empty() || v.state_slots.is_empty() {
        return Plan::Fallback {
            reason: "step-shape",
        };
    }
    let p0 = v.positions[0];
    if v.positions
        .iter()
        .take(n)
        .enumerate()
        .any(|(i, &p)| p != p0 + i as i32)
    {
        return Plan::Fallback {
            reason: "positions-not-contiguous",
        };
    }
    let seq_len = v.seq_lens[0];
    if p0 < 0 || seq_len != p0 + v.num_tokens {
        return Plan::Fallback {
            reason: "seq-len-mismatch",
        };
    }
    let slot = v.state_slots[0];
    let mbps = v.max_blocks_per_seq.max(0) as usize;
    if v.block_table.len() < mbps || g.block_size <= 0 {
        return Plan::Fallback {
            reason: "step-shape",
        };
    }
    let row = &v.block_table[..mbps];
    if p0 > 0 {
        let ok = track.is_some_and(|t| {
            t.state_slot == slot
                && t.covered == p0
                && t.prefix.len() <= row.len()
                && row[..t.prefix.len()] == t.prefix[..]
        });
        if !ok {
            return Plan::Fallback {
                reason: "no-shadow-for-prefix",
            };
        }
    }
    let nb = (seq_len as usize).div_ceil(g.block_size as usize);
    if nb > mbps {
        return Plan::Fallback {
            reason: "block-table-too-short",
        };
    }
    match remap_row(row, nb, g) {
        Ok((table, foreign_blocks)) => Plan::Use {
            table,
            next: Track {
                state_slot: slot,
                prefix: row[..nb].to_vec(),
                covered: seq_len,
            },
            foreign_blocks,
        },
        Err(reason) => Plan::Fallback { reason },
    }
}
