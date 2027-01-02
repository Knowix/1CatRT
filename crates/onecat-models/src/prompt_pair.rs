// SPDX-License-Identifier: Apache-2.0
// 1CatRT — two prompt chunks of one request in one step (`ONECAT_PREFILL_MICROBATCH=2`).
//
// The scheduler plans the same chunks as without the switch and puts two of them into one step. `StepInput::split_lead`
// gives back the two steps it would have sent one after the other, so a model that runs both side by side issues the same
// launches on the same inputs.

use anyhow::{Result, ensure};

use crate::{PromptSkipHint, StepInput};

/// The first of the two chunks of a step: its rows, and its own `PromptSkipHint::cut`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LeadChunk {
    pub rows: u32,
    pub cut: u8,
}

/// Which two chunks a runner takes in one step. The same on every rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PromptPairCaps {
    /// Rows of either chunk.
    pub min_rows: usize,
    pub max_rows: usize,
    /// Longest KV length after the step.
    pub max_kv_len: usize,
    /// The first chunk must stop at this layer or below it.
    pub max_lead_cut: u8,
}

impl StepInput {
    /// The two steps of a step with `prompt_skip.lead`. Each has the block table up to its own last row.
    pub fn split_lead(&self, block_size: i32) -> Result<[StepInput; 2]> {
        let total = self.num_tokens.max(0) as usize;
        let lead = self.prompt_skip.lead;
        let (cut, mid) = lead.map_or((0, 0), |l| (l.cut, l.rows as usize));
        ensure!(
            self.num_seqs == 1
                && !self.is_pure_decode
                && (3..total).contains(&mid)
                && self.token_ids.len() == total
                && self.positions.len() == total
                && self.seq_lens.len() == 1
                && self.vision_inputs.is_empty()
                && self.mrope_positions.is_none()
                && self.logit_token_indices.iter().all(|&i| i as usize >= mid)
                && block_size > 0,
            "a step of two prompt chunks needs rows of one text prompt ({total} rows, first chunk {mid}, {} requests)",
            self.num_seqs
        );
        let t = &self.token_ids;
        let part = |from: usize, to: usize, skip: PromptSkipHint| {
            let (first, rows) = (from == 0, (to - from) as i32);
            let kv_len = self.seq_lens[0] - (total - to) as i32;
            let blocks = ((kv_len + block_size - 1) / block_size).min(self.max_blocks_per_seq);
            let slice = |v: &[i32]| v.get(from..to).unwrap_or_default().to_vec();
            StepInput {
                token_ids: slice(t),
                positions: slice(&self.positions),
                slot_mapping: slice(&self.slot_mapping),
                block_table: self.block_table[..blocks.max(0) as usize].to_vec(),
                max_blocks_per_seq: blocks,
                seq_lens: vec![kv_len],
                query_start_loc: vec![0, rows],
                state_slots: self.state_slots.clone(),
                reset_state_slots: if first {
                    self.reset_state_slots.clone()
                } else {
                    Vec::new()
                },
                logit_token_indices: if first {
                    Vec::new()
                } else {
                    let own = |&i: &i32| i - mid as i32;
                    self.logit_token_indices.iter().map(own).collect()
                },
                num_seqs: 1,
                num_tokens: rows,
                max_q_len: rows,
                max_kv_len: kv_len,
                is_pure_decode: false,
                prompt_skip: PromptSkipHint { lead: None, ..skip },
                mtp_shifted_tokens: slice(&self.mtp_shifted_tokens),
                mtp_seq_slots: self.mtp_seq_slots.clone(),
                mtp_produces_output: if first {
                    vec![false; self.mtp_produces_output.len()]
                } else {
                    self.mtp_produces_output.clone()
                },
                engram_prefix_seeds: if first {
                    self.engram_prefix_seeds.clone()
                } else {
                    vec![[t[from - 3], t[from - 2], t[from - 1]]]
                },
                vision_inputs: Vec::new(),
                mrope_positions: None,
                rope_pos_deltas: self.rope_pos_deltas.clone(),
                lora_adapter_ids: self.lora_adapter_ids.clone(),
            }
        };
        ensure!(
            self.block_table.len() == self.max_blocks_per_seq.max(0) as usize,
            "a step of two prompt chunks: {} block ids for {} blocks",
            self.block_table.len(),
            self.max_blocks_per_seq
        );
        let second_rows = (total - mid) as u32;
        let first = PromptSkipHint {
            cut,
            state_gap: self.prompt_skip.state_gap.map(|gap| gap + second_rows),
            ..self.prompt_skip
        };
        Ok([part(0, mid, first), part(mid, total, self.prompt_skip)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(start: usize, end: usize, skip: PromptSkipHint) -> StepInput {
        let n = (end - start) as i32;
        let blocks = end.div_ceil(16) as i32;
        let before = |at: usize| {
            at.checked_sub(3)
                .map_or([-1; 3], |a| [a, a + 1, a + 2].map(|t| 7 + t as i32))
        };
        StepInput {
            token_ids: (start..end).map(|t| 7 + t as i32).collect(),
            positions: (start as i32..end as i32).collect(),
            block_table: (100..100 + blocks).collect(),
            max_blocks_per_seq: blocks,
            seq_lens: vec![end as i32],
            query_start_loc: vec![0, n],
            state_slots: vec![3],
            num_seqs: 1,
            num_tokens: n,
            max_q_len: n,
            max_kv_len: end as i32,
            prompt_skip: skip,
            engram_prefix_seeds: vec![before(start)],
            slot_mapping: Vec::new(),
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            is_pure_decode: false,
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        }
    }

    fn hint(cut: u8, gap: Option<u32>, lead: Option<LeadChunk>) -> PromptSkipHint {
        PromptSkipHint {
            cut,
            state_gap: gap,
            prompt_rows: true,
            beside_chats: false,
            lead,
        }
    }

    #[test]
    fn a_split_step_is_the_two_steps_in_a_row() {
        for (start, mid, end) in [(0, 512, 1_024), (1_536, 2_048, 2_433)] {
            let lead = LeadChunk {
                rows: (mid - start) as u32,
                cut: 20,
            };
            let second = (end - mid) as u32;
            let mut both = rows(start, end, hint(0, Some(9), Some(lead)));
            let mut a = rows(start, mid, hint(20, Some(9 + second), None));
            let mut b = rows(mid, end, hint(0, Some(9), None));
            both.logit_token_indices = vec![(end - start - 1) as i32];
            b.logit_token_indices = vec![(end - mid - 1) as i32];
            both.reset_state_slots = vec![3];
            a.reset_state_slots = vec![3];
            let split = both.split_lead(16).unwrap();
            assert_eq!(format!("{split:?}"), format!("{:?}", [a, b]));
        }
    }

    #[test]
    fn only_rows_of_one_text_prompt_split() {
        let good = || {
            rows(
                0,
                1_024,
                hint(20, None, Some(LeadChunk { rows: 512, cut: 20 })),
            )
        };
        assert!(good().split_lead(16).is_ok());
        let breaks: [fn(&mut StepInput); 6] = [
            |s| s.prompt_skip.lead = None,
            |s| s.num_seqs = 2,
            |s| s.is_pure_decode = true,
            |s| s.logit_token_indices = vec![511],
            |s| {
                s.prompt_skip.lead = Some(LeadChunk {
                    rows: 1_024,
                    cut: 20,
                })
            },
            |s| s.block_table.truncate(10),
        ];
        for (i, f) in breaks.iter().enumerate() {
            let mut s = good();
            f(&mut s);
            assert!(s.split_lead(16).is_err(), "case {i}");
        }
    }
}
