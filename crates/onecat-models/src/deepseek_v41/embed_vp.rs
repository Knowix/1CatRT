// SPDX-License-Identifier: Apache-2.0
// 1CatRT — DeepSeek-V4.1 vocab-parallel token embedding (optb/integ prototype, off by default).
//
// Used only when the pack holds `embed_tokens.vp.weight` (`ONECAT_PACK_DSV41_VOCAB_PARALLEL_EMBED=1`,
// `onecat_weights::pack_dsv41_exl3`): rank r keeps rows [r*V/tp, (r+1)*V/tp) plus a zero row, instead of
// the whole [V, hidden] FP16 table (1.23 GiB -> 0.31 GiB per rank at TP4). Lookup per step:
//   1. copy the step's token ids, 2. remap them in place with a [V] i32 table (own id -> local row,
//   other ranks' ids -> the zero row; the existing `onecat_remap_ids_i32`), 3. the existing FP16
//   embedding lookup on the local table, 4. one FP16 all-reduce (sum) over the TP group.
// Exactly one rank contributes a non-zero row per token, so the sum equals the replicated lookup
// (a -0.0 value comes back as +0.0). Cost: one hidden-size FP16 all-reduce per step (decode: 10 KiB).

use anyhow::{Result, ensure};
use onecat_ops::comm as ops_comm;
use onecat_ops::lm_head as ops_lm_head;
use onecat_ops::mem as ops_mem;
use onecat_ops::tensor as ops_tensor;
use onecat_ops::{Comm, DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream, Session};

/// `[vocab]` id -> row of rank `tp_rank`'s table: own ids -> `id - rank * V/tp`, every other id -> the
/// zero row `V/tp`.
pub(super) fn local_row_map(vocab_size: usize, tp_size: usize, tp_rank: usize) -> Vec<i32> {
    let local = vocab_size / tp_size;
    let lo = tp_rank * local;
    (0..vocab_size)
        .map(|id| {
            if (lo..lo + local).contains(&id) {
                (id - lo) as i32
            } else {
                local as i32
            }
        })
        .collect()
}

pub(super) struct EmbedVocabParallel {
    table: DevicePtr,
    rows: i32,
    map: DeviceBuffer,
    ids: DeviceBuffer,
}

impl EmbedVocabParallel {
    /// `table_rows` = vocab / tp + 1 (zero row last).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        sess: &Session,
        table: DevicePtr,
        table_rows: usize,
        vocab_size: usize,
        tp_size: usize,
        tp_rank: usize,
        max_step_tokens: usize,
        stream: OnecatStream,
    ) -> Result<Self> {
        let local = vocab_size / tp_size;
        ensure!(
            tp_size > 1 && local * tp_size == vocab_size && table_rows == local + 1,
            "embed_tokens.vp.weight has {table_rows} rows; expected vocab {vocab_size} / tp {tp_size} + 1"
        );
        let host = local_row_map(vocab_size, tp_size, tp_rank);
        let map = sess.alloc_buffer(vocab_size * 4)?;
        map.copy_from_host_slice(&host, stream)?;
        let ids = sess.alloc_buffer(max_step_tokens * 4)?;
        ops_mem::stream_sync(stream)?;
        Ok(Self {
            table,
            rows: super::vram_fit::embed_lookup_rows(table_rows)? as i32,
            map,
            ids,
        })
    }

    /// Writes the FP16 embeddings of `num_tokens` ids into `out` ([num_tokens, hidden]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lookup(
        &self,
        comm: Option<&Comm>,
        token_ids: DevicePtr,
        out: DeviceMutPtr,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let comm = comm.ok_or_else(|| anyhow::anyhow!("vocab-parallel embed needs the TP comm"))?;
        self.lookup_own(token_ids, out, num_tokens, hidden_size, stream)?;
        ops_comm::all_reduce(
            comm,
            DevicePtr::from(out),
            out,
            num_tokens.max(0) as usize * hidden_size as usize,
            OnecatDtype::ONECAT_DTYPE_FP16,
            stream,
        )?;
        Ok(())
    }

    /// Steps 1 to 3: the rows of this rank's ids, zeros for all others. The caller sums them over the ranks.
    pub(super) fn lookup_own(
        &self,
        token_ids: DevicePtr,
        out: DeviceMutPtr,
        num_tokens: i32,
        hidden_size: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let n = num_tokens.max(0) as usize;
        ensure!(
            n * 4 <= self.ids.len(),
            "vocab-parallel embed: {n} tokens > step capacity"
        );
        ops_mem::memcpy_d2d_async(DeviceMutPtr::from_buf(&self.ids), token_ids, n * 4, stream)?;
        ops_lm_head::remap_ids_i32(
            DeviceMutPtr::from_buf(&self.ids),
            DevicePtr::from_buf(&self.map),
            num_tokens,
            stream,
        )?;
        ops_tensor::embedding_lookup_fp16(
            DevicePtr::from_buf(&self.ids),
            self.table,
            out,
            num_tokens,
            hidden_size,
            self.rows,
            stream,
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::local_row_map;

    #[test]
    fn every_id_has_exactly_one_owning_rank() {
        let (v, tp) = (129_280usize, 4usize);
        let maps: Vec<Vec<i32>> = (0..tp).map(|r| local_row_map(v, tp, r)).collect();
        let zero = (v / tp) as i32;
        for id in [0usize, 1, 32_319, 32_320, 64_639, 64_640, 129_279] {
            let owners: Vec<usize> = (0..tp).filter(|&r| maps[r][id] != zero).collect();
            assert_eq!(owners, vec![id / (v / tp)], "id {id}");
            assert_eq!(maps[owners[0]][id] as usize, id % (v / tp));
        }
        for m in &maps {
            assert_eq!(m.iter().filter(|&&x| x != zero).count(), v / tp);
        }
    }
}
