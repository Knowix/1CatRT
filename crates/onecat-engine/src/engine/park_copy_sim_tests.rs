// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the local-KV-copy planner (`localcopy_plan.rs`, compiled in as it is) inside the parking
// simulation. `CopyMem` stands for `LocalCopy` of one rank: the same calls in the same places, with a
// simulated copy buffer. Every rank reads a whole conversation from its copy.

use super::chat_sim::{BS, Block, Fault, NO_BLOCK};

#[allow(dead_code)]
#[path = "../../../onecat-models/src/deepseek_v41/localcopy_plan.rs"]
mod localcopy_plan;
use localcopy_plan::{Decision, Planner, Row};

const DUMMY: i32 = 1 << 30;

/// One row of a decode step: state slot, position, block-table row.
#[derive(Clone, Copy)]
pub(super) struct DecodeRow<'a> {
    pub(super) slot: i32,
    pub(super) pos: usize,
    pub(super) table: &'a [i32],
}

pub(super) struct CopyMem {
    planner: Planner,
    copy: Vec<Block>,
    /// `KV_REFILLED` of `host_park.rs`: blocks came from host RAM and the copies do not know it yet.
    pub(super) kv_refilled: bool,
}

impl CopyMem {
    pub(super) fn new(cap: usize) -> Self {
        Self {
            planner: Planner::new(BS as i32, DUMMY, cap),
            copy: vec![NO_BLOCK; cap],
            kv_refilled: false,
        }
    }

    pub(super) fn release(&mut self, slots: &[i32]) {
        self.planner.release(slots);
    }

    /// `park_note_refilled`, before a state restore and before every step. Returns whether a wrong copy may
    /// stay because of `fault`.
    pub(super) fn note_refilled(&mut self, at_restore: bool, fault: Fault) -> bool {
        if !self.kv_refilled {
            return false;
        }
        if fault == Fault::NoPoolRefill || (fault == Fault::RefillNotedAtRestore && !at_restore) {
            return true;
        }
        self.kv_refilled = false;
        self.planner.reset();
        false
    }

    /// Prefill and eager steps: `LocalCopy::note_step`.
    pub(super) fn note(&mut self, table: &[i32], first: usize, n: usize) {
        self.planner.note_write(table, first as i32, n as i32);
    }

    /// Decode-graph steps: `LocalCopy::plan_step`. `Ok`: the `(pool block, copy block)` pairs to fetch.
    pub(super) fn plan(&mut self, rows: &[DecodeRow<'_>]) -> Result<Vec<(i32, i32)>, &'static str> {
        let rows: Vec<Row<'_>> = rows
            .iter()
            .map(|r| Row {
                state_slot: r.slot,
                pos: r.pos as i32,
                blocks: &r.table[..=r.pos / BS],
            })
            .collect();
        let d = self.planner.plan(&rows);
        self.planner.check();
        match d {
            Decision::Copy { fetch } => Ok(fetch),
            Decision::Dcp { reason } => Err(reason),
        }
    }

    pub(super) fn fill(&mut self, copy_block: i32, b: Block) {
        self.copy[copy_block as usize] = b;
    }

    /// Rows `0..want.len()` of the conversation in `slot`, read through its copy.
    pub(super) fn wrong_rows(&self, slot: i32, want: &[u64]) -> usize {
        let t = self.planner.track(slot).unwrap();
        let read = |p: usize| self.copy[t.copy[p / BS] as usize].rows[p % BS];
        want.iter()
            .enumerate()
            .filter(|&(p, w)| read(p) != *w)
            .count()
    }

    /// The step writes its row into the copy too.
    pub(super) fn write(&mut self, slot: i32, pos: usize, hash: u64) {
        let b = self.planner.track(slot).unwrap().copy[pos / BS] as usize;
        self.copy[b].rows[pos % BS] = hash;
    }
}
