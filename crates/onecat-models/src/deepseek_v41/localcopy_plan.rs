// SPDX-License-Identifier: Apache-2.0
// 1CatRT — `ONECAT_DSV41_LOCALCOPY=1` (default off), host side: which decode steps run on local KV copies.
//
// The DCP pool stores every conversation once, a quarter per card. With the switch on, each card also keeps
// the WHOLE compressed KV of the conversations it is decoding right now, in a small separate buffer of
// "copy blocks". A decode step whose rows all have an up-to-date copy runs the dcp_size-1 attention on the
// copy and needs no Q all_gather and no O/LSE all_to_all. The pool stays the only owner: a copy may be
// dropped at any time and is filled again from the pool.
//
// This file holds the pure logic (no GPU): copy-block allocation, how many positions of a conversation its
// copy covers, eviction, the blocks to fetch, and the copy block table. Every decision depends only on the
// step inputs, which are identical on every rank, so all ranks take the same path (the collectives match).

use std::ops::Range;

pub(super) const LOCALCOPY_ENV: &str = "ONECAT_DSV41_LOCALCOPY";
/// Copy buffer per rank in MiB. The default holds four 16,384-token conversations (21,760 B per 16 tokens).
pub(super) const LOCALCOPY_MIB_ENV: &str = "ONECAT_DSV41_LOCALCOPY_MIB";
pub(super) const LOCALCOPY_DEFAULT_MIB: usize = 86;
/// Diagnostic: every n-th copy step compares the copies with the pool, byte for byte (host syncs).
pub(super) const LOCALCOPY_VERIFY_ENV: &str = "ONECAT_DSV41_LOCALCOPY_VERIFY";
/// A copy is taken from a conversation only after it sat out this many decode steps (or was released).
pub(super) const EVICT_IDLE_STEPS: u64 = 32;
/// Blocks per rank and fetch round (one round fills a balanced 16,384-token conversation).
pub(super) const FETCH_MAX_BLOCKS: usize = 256;
/// Smallest fetch slice. 8 blocks are 174,080 B, above every P2P ceiling of the switch-aware gather
/// (20,480 B, multi-row 131,584 B per slice), so a fetch always takes the flat path.
pub(super) const FETCH_MIN_BLOCKS: usize = 8;
/// KV-pool bytes left free per decode bucket for the second graph set. Saved loads grew by 10 MiB for one
/// bucket and by 22 MiB for two.
const GRAPH_RESERVE_BYTES_PER_BUCKET: u64 = 12 << 20;

/// KV-pool bytes left free for the graph sets on top of the first one: the copy twin, and with long graphs
/// (`ONECAT_DSV41_LONG_GRAPHS`) also each long set (`long_sets`: 1, plus W28's mid sets) and its own twin.
pub(super) fn graph_reserve(buckets: usize, long_sets: usize) -> u64 {
    let sets = 1 + 2 * long_sets as u64;
    buckets as u64 * sets * GRAPH_RESERVE_BYTES_PER_BUCKET
}

/// `"1"` / `"on"` = on; unset, empty, `"0"`, `"off"` = off; anything else is refused.
pub(super) fn parse_switch(v: Option<&str>) -> Option<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Some(false),
        Some("1" | "on") => Some(true),
        Some(_) => None,
    }
}

/// One row of a pure-decode step: it writes position `pos` and reads `[0, pos)`. `blocks` is its live part
/// of the block table, `pos / block_size + 1` entries.
#[derive(Clone, Copy, Debug)]
pub(super) struct Row<'a> {
    pub state_slot: i32,
    pub pos: i32,
    pub blocks: &'a [i32],
}

/// The copy of one conversation: pool block `blocks[i]` is copied to copy block `copy[i]`, and positions
/// `[0, covered)` are up to date.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct CopyTrack {
    pub state_slot: i32,
    pub blocks: Vec<i32>,
    pub copy: Vec<i32>,
    pub covered: i32,
    last_used: u64,
    released: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Decision {
    /// Run on the copies after fetching `(pool block, copy block)` pairs.
    Copy { fetch: Vec<(i32, i32)> },
    /// Today's DCP path. No copy was given or taken.
    Dcp { reason: &'static str },
}

pub(super) struct Planner {
    block_size: i32,
    virtual_dummy: i32,
    cap: usize,
    free: Vec<i32>,
    tracks: Vec<CopyTrack>,
    step: u64,
}

impl Planner {
    pub(super) fn new(block_size: i32, virtual_dummy: i32, cap: usize) -> Self {
        Self {
            block_size: block_size.max(1),
            virtual_dummy,
            cap,
            free: (0..cap as i32).rev().collect(),
            tracks: Vec::new(),
            step: 0,
        }
    }

    pub(super) fn track(&self, state_slot: i32) -> Option<&CopyTrack> {
        self.tracks.iter().find(|t| t.state_slot == state_slot)
    }

    /// Forgets every copy.
    pub(super) fn reset(&mut self) {
        for t in std::mem::take(&mut self.tracks) {
            self.free.extend(t.copy);
        }
    }

    /// The scheduler gave these state slots back: their copies may go at once.
    pub(super) fn release(&mut self, slots: &[i32]) {
        for t in &mut self.tracks {
            t.released |= slots.contains(&t.state_slot);
        }
    }

    /// `n` positions from `p0` of a conversation (block-table row `row`) get new KV in the pool, not in any
    /// copy. Every copy of a rewritten block loses that block and all after it. This also covers a pool
    /// block that was freed and now belongs to another conversation.
    pub(super) fn note_write(&mut self, row: &[i32], p0: i32, n: i32) {
        if self.tracks.is_empty() || p0 < 0 || n <= 0 {
            return;
        }
        let bs = self.block_size;
        let (b0, b1) = ((p0 / bs) as usize, ((p0 + n - 1) / bs) as usize);
        let Some(written) = row.get(b0..row.len().min(b1 + 1)) else {
            return;
        };
        for t in &mut self.tracks {
            let live = (t.covered.max(0) as usize).div_ceil(bs as usize);
            let hit = t.blocks.iter().take(live).enumerate().find_map(|(i, vb)| {
                let lb = b0 + written.iter().position(|w| w == vb)?;
                Some((i, lb))
            });
            if let Some((i, lb)) = hit {
                let start = i as i32 * bs;
                // Same place in the conversation: positions of the block below `p0` stay valid.
                let keep = if i == lb { start.max(p0) } else { start };
                t.covered = t.covered.min(keep);
            }
        }
    }

    /// Plans one pure-decode graph step. On `Copy` the tracks already describe the state after the step
    /// (`covered = pos + 1`): the graph writes the new row into pool and copy. On `Dcp` nothing changed
    /// except that the written positions are no longer covered.
    pub(super) fn plan(&mut self, rows: &[Row<'_>]) -> Decision {
        self.step += 1;
        match self.try_plan(rows) {
            Ok(fetch) => Decision::Copy { fetch },
            Err(reason) => {
                for r in rows {
                    self.note_write(r.blocks, r.pos, 1);
                }
                Decision::Dcp { reason }
            }
        }
    }

    fn try_plan(&mut self, rows: &[Row<'_>]) -> Result<Vec<(i32, i32)>, &'static str> {
        let bs = self.block_size;
        if rows.is_empty() {
            return Err("no-rows");
        }
        for (i, r) in rows.iter().enumerate() {
            if r.pos < 0 || r.blocks.len() != (r.pos / bs) as usize + 1 {
                return Err("step-shape");
            }
            if r.blocks.iter().any(|&b| b < 0 || b == self.virtual_dummy) {
                return Err("dummy-or-unset-block");
            }
            if rows[..i].iter().any(|o| o.state_slot == r.state_slot) {
                return Err("state-slot-twice");
            }
        }
        let need: usize = rows.iter().map(|r| r.blocks.len()).sum();
        if need > self.cap {
            return Err("active-requests-larger-than-copy-space");
        }
        // Copy blocks each row keeps: the common prefix of its table row and its track.
        let keep: Vec<usize> = rows
            .iter()
            .map(|r| {
                self.track(r.state_slot).map_or(0, |t| {
                    let same = t.blocks.iter().zip(r.blocks).take_while(|(a, b)| a == b);
                    same.count()
                })
            })
            .collect();
        let in_step = |slot: i32| rows.iter().any(|r| r.state_slot == slot);
        let mut held_elsewhere = 0usize;
        let mut victims: Vec<(bool, u64, i32, usize)> = Vec::new();
        for t in self.tracks.iter().filter(|t| !in_step(t.state_slot)) {
            held_elsewhere += t.copy.len();
            if t.released || self.step - t.last_used > EVICT_IDLE_STEPS {
                victims.push((!t.released, t.last_used, t.state_slot, t.copy.len()));
            }
        }
        // Released copies first, then the longest unused ones.
        victims.sort_unstable();
        let mut missing = (need + held_elsewhere).saturating_sub(self.cap);
        let mut evict = Vec::new();
        for (_, _, slot, n) in victims {
            if missing == 0 {
                break;
            }
            missing = missing.saturating_sub(n);
            evict.push(slot);
        }
        if missing > 0 {
            return Err("no-free-copy-space");
        }

        // From here on nothing can fail.
        for slot in evict {
            self.drop_track(slot);
        }
        for (r, &k) in rows.iter().zip(&keep) {
            if let Some(t) = self
                .tracks
                .iter_mut()
                .find(|t| t.state_slot == r.state_slot)
            {
                self.free.extend(t.copy.drain(k..));
                t.blocks.truncate(k);
                t.covered = t.covered.min(k as i32 * bs);
            } else {
                self.tracks.push(CopyTrack {
                    state_slot: r.state_slot,
                    blocks: Vec::new(),
                    copy: Vec::new(),
                    covered: 0,
                    last_used: 0,
                    released: false,
                });
            }
        }
        let mut fetch = Vec::new();
        for r in rows {
            // The new row goes to pool and copy; other copies of this block (none in practice) lose it.
            self.note_write(r.blocks, r.pos, 1);
            let Some(t) = self
                .tracks
                .iter_mut()
                .find(|t| t.state_slot == r.state_slot)
            else {
                continue;
            };
            let from = t.blocks.len();
            t.blocks.extend_from_slice(&r.blocks[from..]);
            t.copy
                .extend(self.free.drain(self.free.len() - (r.blocks.len() - from)..));
            let first = (t.covered / bs) as usize;
            let end = (r.pos as usize).div_ceil(bs as usize);
            if t.covered < r.pos {
                fetch.extend((first..end).map(|b| (t.blocks[b], t.copy[b])));
            }
            t.covered = r.pos + 1;
            t.last_used = self.step;
            t.released = false;
        }
        Ok(fetch)
    }

    fn drop_track(&mut self, state_slot: i32) {
        if let Some(i) = self.tracks.iter().position(|t| t.state_slot == state_slot) {
            let t = self.tracks.swap_remove(i);
            self.free.extend(t.copy);
        }
    }

    /// Every full block below the rows' positions as `(pool block, copy block)` (verify mode).
    pub(super) fn settled_pairs(&self, rows: &[(i32, i32)]) -> Vec<(i32, i32)> {
        let mut out = Vec::new();
        for &(slot, pos) in rows {
            if let Some(t) = self.track(slot) {
                let n = (pos / self.block_size).max(0) as usize;
                out.extend(t.blocks.iter().copied().zip(t.copy.iter().copied()).take(n));
            }
        }
        out
    }

    #[cfg(test)]
    pub(super) fn check(&self) {
        let mut all: Vec<i32> = self.free.clone();
        for t in &self.tracks {
            assert_eq!(t.blocks.len(), t.copy.len());
            assert!(t.covered as usize <= t.blocks.len() * self.block_size as usize);
            all.extend(&t.copy);
        }
        all.sort_unstable();
        let want: Vec<i32> = (0..self.cap as i32).collect();
        assert_eq!(all, want, "every copy block has exactly one holder");
    }
}

/// One all_gather of a fetch: rank `r` contributes `per_rank[r]` = `(its physical block, copy block)`, in
/// slices of `slice_blocks` blocks (equal on every rank, as all_gather needs).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct FetchRound {
    pub per_rank: Vec<Vec<(i32, i32)>>,
    pub slice_blocks: usize,
}

/// Splits `(pool block, copy block)` pairs by owner (`vb % dcp`, physical block `vb / dcp`) into rounds.
pub(super) fn fetch_rounds(pairs: &[(i32, i32)], dcp: usize) -> Vec<FetchRound> {
    let dcp = dcp.max(1);
    let mut by_owner = vec![Vec::new(); dcp];
    for &(vb, cb) in pairs {
        by_owner[vb as usize % dcp].push((vb / dcp as i32, cb));
    }
    let longest = by_owner.iter().map(Vec::len).max().unwrap_or(0);
    (0..longest)
        .step_by(FETCH_MAX_BLOCKS)
        .map(|s| {
            let per_rank: Vec<Vec<(i32, i32)>> = by_owner
                .iter()
                .map(|v| v[s.min(v.len())..(s + FETCH_MAX_BLOCKS).min(v.len())].to_vec())
                .collect();
            let n = per_rank.iter().map(Vec::len).max().unwrap_or(0);
            FetchRound {
                per_rank,
                slice_blocks: n.max(FETCH_MIN_BLOCKS),
            }
        })
        .collect()
}

/// Host mirror of the copy block table `[rows, stride]`. Entries without a live block hold the virtual
/// dummy id, as in the step's own table.
pub(super) struct CopyTable {
    pub h: Vec<i32>,
    stride: usize,
    dummy: i32,
    len: Vec<usize>,
}

impl CopyTable {
    pub(super) fn new(rows: usize, stride: usize, dummy: i32) -> Self {
        Self {
            h: vec![dummy; rows * stride],
            stride,
            dummy,
            len: vec![0; rows],
        }
    }

    /// Sets row `i` to `copy` and returns the range of `h` that changed.
    pub(super) fn set_row(&mut self, i: usize, copy: &[i32]) -> Option<Range<usize>> {
        let (base, old) = (i * self.stride, self.len[i]);
        let row = &mut self.h[base..base + self.stride];
        let n = copy.len().min(row.len());
        let first = row[..n].iter().zip(copy).position(|(a, b)| a != b);
        let start = first.unwrap_or(n);
        row[start..n].copy_from_slice(&copy[start..n]);
        if old > n {
            row[n..old].fill(self.dummy);
        }
        self.len[i] = n;
        let end = if first.is_some() {
            n.max(old)
        } else {
            old.max(n)
        };
        (start < end).then(|| base + start..base + end)
    }
}
