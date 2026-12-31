// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w30-b1-widths — verify step metadata with a different number of rows per chat (W30 B1, off by default).
//
// Used only by DeepSeek-V4.1 with `ONECAT_DSV41_SPEC_MULTI_WIDTHS=1` (deepseek_v41/spec_widths.rs). The uniform verify
// metadata of `step_io.rs` puts chat `s` at rows `s * verify_k ..`; here chat `s` owns rows `query_start_loc[s] ..
// query_start_loc[s + 1]`, every chat is real (bucket == chats) and nothing else changes: the attention, compressor,
// indexer and Engram paths already read each chat's rows from `d_query_start_loc` / `d_token_to_seq`.

use anyhow::{Result, bail, ensure};
use onecat_ops::OnecatStream;

use crate::blocks::step_io::StepDeviceStaging;
use crate::{GraphCaptureDims, StepInput};

/// Rows per chat of a capture of `total` rows over `b` chats: as even as possible, the first chats one row more.
pub fn balanced_rows(b: usize, total: usize) -> Vec<usize> {
    let b1 = b.max(1);
    (0..b)
        .map(|s| total / b1 + usize::from(s < total % b1))
        .collect()
}

/// Checks a ragged verify layout: `b + 1` row starts from 0, every chat at least one row, the last start = `total`.
pub fn check_row_starts(starts: &[i32], b: usize, total: usize) -> Result<()> {
    ensure!(
        starts.len() == b + 1
            && starts.first() == Some(&0)
            && starts.last().copied() == Some(total as i32)
            && starts.windows(2).all(|w| w[1] > w[0]),
        "ragged verify layout: {b} chats, {total} rows, starts {starts:?}"
    );
    Ok(())
}

impl StepDeviceStaging {
    /// Dummy metadata for capturing a verify graph of `rows[s]` rows for chat `s` (no padded chats). `max_q_len` is
    /// the most rows one chat may have at replay (the kernels size their row tiles from it).
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_verify_graph_capture_rows(
        &mut self,
        rows: &[usize],
        max_q_len: usize,
        dummy_kv_block: i32,
        block_size: i32,
        dummy_state_slot: i32,
        graph_max_kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        let b = rows.len();
        let total: usize = rows.iter().sum();
        if b == 0
            || b > self.max_batch
            || total > self.max_pad_tokens
            || rows.iter().any(|&r| r == 0 || r > max_q_len)
        {
            bail!(
                "ragged capture {rows:?} (max q {max_q_len}) > ({},{})",
                self.max_batch,
                self.max_pad_tokens
            );
        }
        self.begin_padded_prep(true)?;
        let (stride, flags) = (self.max_blocks_per_seq_cap, self.opt_flags());
        let [has_slots, has_t2s, has_state] = flags;
        let dummy_slot = dummy_kv_block * block_size;
        let mut start = 0usize;
        for (s, &q_len) in rows.iter().enumerate() {
            let pad_sl = (q_len as i32).min(block_size.max(1));
            self.h_pad_seq_lens[s] = pad_sl;
            self.h_pad_q_start[s] = start as i32;
            if has_state {
                self.h_pad_state_slots[s] = dummy_state_slot;
            }
            self.h_pad_block_table[s * stride] = dummy_kv_block;
            if stride > 1 {
                self.h_pad_block_table[s * stride + 1..(s + 1) * stride].fill(-1);
            }
            for j in 0..q_len {
                let idx = start + j;
                self.h_pad_tokens[idx] = 0;
                self.h_pad_positions[idx] = (j as i32).min(pad_sl - 1);
                if has_slots {
                    self.h_pad_slots[idx] = dummy_slot + (j as i32).min(block_size - 1);
                }
                if has_t2s {
                    self.h_pad_token_to_seq[idx] = s as i32;
                }
            }
            start += q_len;
        }
        self.h_pad_q_start[b] = total as i32;
        self.row_cached_slot.fill(-1);
        self.flush_padded_h2d(total, b, b * stride, flags, stream)?;
        self.last_row_bt_len[..b].fill(1);
        self.bt_shadow_valid.fill(false);
        Ok(GraphCaptureDims {
            num_seqs: b as i32,
            num_tokens: total as i32,
            max_q_len: max_q_len as i32,
            max_kv_len: graph_max_kv_len,
            max_blocks_per_seq: stride as i32,
        })
    }

    /// Real verify metadata with each chat's own number of rows (`input.query_start_loc`), for the replay of a graph
    /// captured by `prepare_verify_graph_capture_rows` with the same chats and total rows. Mirrors the real-chat part
    /// of `prepare_verify_step_replay` (same block-table paths); there are no padded chats.
    pub fn prepare_verify_step_replay_rows(
        &mut self,
        input: &StepInput,
        dummy_state_slot: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let b = input.num_seqs.max(0) as usize;
        let total = input.num_tokens.max(0) as usize;
        check_row_starts(&input.query_start_loc, b, total)?;
        ensure!(
            b <= self.max_batch
                && total <= self.max_pad_tokens
                && input.token_ids.len() == total
                && input.positions.len() == total
                && input.seq_lens.len() == b,
            "ragged verify replay: {b} chats, {total} rows (max {}, {})",
            self.max_batch,
            self.max_pad_tokens
        );
        self.begin_padded_prep(true)?;
        let (dst_stride, src_stride) = (
            self.max_blocks_per_seq_cap,
            input.max_blocks_per_seq.max(0) as usize,
        );
        let active_len = src_stride.min(dst_stride);
        let sparse_bt = active_len > 0 && active_len * 2 < dst_stride;
        let flags = [
            false,
            !self.d_token_to_seq.is_empty(),
            !self.d_state_slots.is_empty(),
        ];
        for s in 0..b {
            self.h_pad_seq_lens[s] = input.seq_lens[s];
            self.h_pad_q_start[s] = input.query_start_loc[s];
            if flags[2] {
                self.h_pad_state_slots[s] = input
                    .state_slots
                    .get(s)
                    .copied()
                    .unwrap_or(dummy_state_slot);
            }
            if sparse_bt {
                let s0 = s * src_stride;
                let copy_len = input.block_table.len().saturating_sub(s0).min(active_len);
                let slot = if flags[2] {
                    self.h_pad_state_slots[s]
                } else {
                    -1
                };
                if self.d_slot_block_table.is_some()
                    && slot >= 0
                    && (slot as usize) < self.max_batch
                {
                    self.stage_slot_bt_row(
                        s,
                        slot as usize,
                        &input.block_table[s0..s0 + copy_len],
                        dst_stride,
                    );
                } else {
                    self.stage_sparse_bt_row(s, &input.block_table[s0..s0 + copy_len], dst_stride);
                }
            } else {
                self.copy_bt_row(s, &input.block_table, src_stride, dst_stride);
            }
            let (r0, r1) = (
                input.query_start_loc[s] as usize,
                input.query_start_loc[s + 1] as usize,
            );
            for idx in r0..r1 {
                self.h_pad_tokens[idx] = input.token_ids[idx];
                self.h_pad_positions[idx] = input.positions[idx];
                if flags[1] {
                    self.h_pad_token_to_seq[idx] = s as i32;
                }
            }
        }
        self.h_pad_q_start[b] = total as i32;
        if sparse_bt {
            self.flush_padded_h2d_sparse_bt(total, b, dst_stride, flags, stream)
        } else {
            self.bt_shadow_valid.fill(false);
            self.row_cached_slot.fill(-1);
            self.flush_padded_h2d(total, b, b * dst_stride, flags, stream)?;
            self.last_row_bt_len[..b].fill(active_len);
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balanced_split_puts_the_extra_rows_first() {
        assert_eq!(balanced_rows(2, 3), vec![2, 1]);
        assert_eq!(balanced_rows(3, 8), vec![3, 3, 2]);
        assert_eq!(balanced_rows(3, 6), vec![2, 2, 2]);
        assert_eq!(balanced_rows(2, 8), vec![4, 4]);
        for b in 2..=3 {
            for total in b + 1..=8 {
                let r = balanced_rows(b, total);
                assert_eq!(r.iter().sum::<usize>(), total);
                assert!(r.iter().all(|&x| x >= 1));
            }
        }
    }

    #[test]
    fn row_starts_must_cover_every_chat() {
        assert!(check_row_starts(&[0, 3, 4, 8], 3, 8).is_ok());
        assert!(check_row_starts(&[0, 3, 3, 8], 3, 8).is_err(), "empty chat");
        assert!(check_row_starts(&[0, 3, 4, 7], 3, 8).is_err(), "short");
        assert!(check_row_starts(&[1, 3, 4, 8], 3, 8).is_err(), "not from 0");
        assert!(check_row_starts(&[0, 4, 8], 3, 8).is_err(), "wrong count");
    }
}
