// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — the prefill KV shadow (`ONECAT_PREFILL_LOCALKV`, planner `localkv_plan.rs`, compiled
// in as it is) inside the parking simulation. `ShadowMem` stands for `LocalKv` of one rank: rows of a prompt
// that other DCP ranks own are read from the shadow, so a shadow kept wrongly gives another chat's rows.

use super::chat_sim::{BS, Block, NO_BLOCK, StepRow, owns};

#[allow(dead_code)]
#[path = "../../../onecat-models/src/deepseek_v41/localkv_plan.rs"]
mod localkv_plan;
use localkv_plan::{Geometry, Plan, StepView, Track, keep_after_refill, plan_step};

const DCP: usize = 4;
const CAP: usize = 256;

pub(super) struct ShadowMem {
    track: Option<Track>,
    rows: Vec<Block>,
}

/// One prefill step on the shadow: the remapped block table and the track after it.
pub(super) struct ShadowStep {
    table: Vec<i32>,
    next: Track,
}

impl ShadowMem {
    pub(super) fn new() -> Self {
        Self {
            track: None,
            rows: vec![NO_BLOCK; CAP],
        }
    }

    /// `park_note_refilled`.
    pub(super) fn note_refilled(&mut self, blocks: &[i32]) {
        self.track = keep_after_refill(self.track.take(), blocks);
    }

    /// `Fault::OtherChatShadow`: the rows left by an earlier prompt pass for those of `w`.
    pub(super) fn take_over(&mut self, w: &StepRow<'_>) -> bool {
        let prefix = &w.table[..w.first.div_ceil(BS)];
        if w.first == 0 || self.track.as_ref().is_some_and(|t| t.prefix == prefix) {
            return false;
        }
        self.track = Some(Track {
            state_slot: w.slot,
            prefix: prefix.to_vec(),
            covered: w.first as i32,
        });
        true
    }

    /// `localkv_prepare` of rank `rank`. `Some`: the step reads the shadow.
    pub(super) fn prepare(
        &mut self,
        rank: usize,
        steps: &[StepRow<'_>],
        decode: bool,
    ) -> Option<ShadowStep> {
        let len = |w: &StepRow<'_>| w.tokens.len() as i32;
        let positions: Vec<i32> = steps
            .iter()
            .flat_map(|w| (w.first..w.first + w.tokens.len()).map(|p| p as i32))
            .collect();
        let seq_lens: Vec<i32> = steps.iter().map(|w| w.first as i32 + len(w)).collect();
        let state_slots: Vec<i32> = steps.iter().map(|w| w.slot).collect();
        let view = StepView {
            num_seqs: steps.len() as i32,
            num_tokens: positions.len() as i32,
            max_q_len: steps.iter().map(len).max().unwrap(),
            is_pure_decode: decode,
            positions: &positions,
            seq_lens: &seq_lens,
            state_slots: &state_slots,
            block_table: &steps
                .iter()
                .flat_map(|w| w.table)
                .copied()
                .collect::<Vec<_>>(),
            max_blocks_per_seq: steps[0].table.len() as i32,
        };
        let geometry = Geometry {
            block_size: BS as i32,
            dcp_size: DCP as i32,
            dcp_rank: rank as i32,
            virtual_dummy_block: 1 << 30,
            cap_blocks: CAP,
        };
        match plan_step(&view, &geometry, self.track.as_ref()) {
            Plan::NotPrefill { invalidate } => {
                self.track = self.track.take().filter(|_| !invalidate);
                None
            }
            Plan::Fallback { .. } => {
                self.track = None;
                None
            }
            Plan::Use { table, next, .. } => Some(ShadowStep { table, next }),
        }
    }

    /// The step on the shadow: rows `[0, first)` that another rank owns are read and compared with `hashes`,
    /// the new ones are written. Returns the wrong rows. `half`: it stops in the middle.
    pub(super) fn run(
        &mut self,
        rank: usize,
        w: &StepRow<'_>,
        s: ShadowStep,
        hashes: &[u64],
        half: bool,
    ) -> usize {
        let mut wrong = 0;
        for (p, &hash) in hashes.iter().enumerate() {
            if owns(DCP, rank, w.table[p / BS] as usize) {
                continue;
            }
            let row = &mut self.rows[s.table[p / BS] as usize / DCP].rows[p % BS];
            if p < w.first {
                wrong += usize::from(*row != hash);
            } else {
                *row = hash;
            }
        }
        self.track = (!half).then_some(s.next);
        wrong
    }
}
