// DIAGNOSTIC ONLY (branch optb/diag-4k, never merged): per-layer / per-op hashes of device buffers to find the
// first op whose output differs run to run past 4,096 context tokens (M3 V4(i), coordinator approval 2026-12-19).
// ONECAT_DSV41_DIAG_HASH_POS=P turns it on: a step is dumped when it has <= 4 tokens and one of them sits at
// position P (P = 4096 -> context 4,097). Each hash = stream sync + D2H copy + FNV-1a 64 over the bytes; logged as
// `DIAG` lines (target dsv41_diag) with rank, layer, op, bytes. `*_sorted` hashes sort each row's ids first (the
// selected SET, independent of its order). Costs nothing when the variable is unset (one OnceLock read per step).

use std::cell::Cell;
use std::sync::OnceLock;

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, OnecatStream};
use tracing::info;

use super::DeepseekV41Rank;

thread_local! {
    static DIAG_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static DIAG_SEQ: Cell<u64> = const { Cell::new(0) };
}

fn diag_pos() -> Option<i32> {
    static P: OnceLock<Option<i32>> = OnceLock::new();
    *P.get_or_init(|| {
        std::env::var("ONECAT_DSV41_DIAG_HASH_POS")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
    })
}

fn fnv1a64(b: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in b {
        h ^= x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl DeepseekV41Rank {
    /// Called once at the start of every forward on this rank's thread: arms the dump for this step or not.
    pub(super) fn diag_begin_step(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        let Some(p) = diag_pos() else {
            DIAG_ACTIVE.with(|c| c.set(false));
            return Ok(());
        };
        let mut on = false;
        if (1..=4).contains(&num_tokens) {
            let mut pos = vec![0i32; num_tokens as usize];
            ops_mem::memcpy_d2h_slice_async(&mut pos, DevicePtr::from_buf(&self.step_io.d_positions), stream)?;
            ops_mem::stream_sync(stream)?;
            on = pos.contains(&p);
        }
        DIAG_ACTIVE.with(|c| c.set(on));
        if on {
            let seq = DIAG_SEQ.with(|c| {
                c.set(c.get() + 1);
                c.get()
            });
            info!(target: "dsv41_diag", rank = self.rank, num_tokens, pos = p, seq, "DIAG step begin");
        }
        Ok(())
    }

    pub(super) fn diag_on(&self) -> bool {
        DIAG_ACTIVE.with(|c| c.get())
    }

    fn diag_bytes(&self, src: DevicePtr, bytes: usize, stream: OnecatStream) -> Result<Vec<u8>> {
        let mut v = vec![0u8; bytes];
        ops_mem::stream_sync(stream)?;
        ops_mem::memcpy_d2h_slice_async(&mut v, src, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(v)
    }

    /// Hash `bytes` at `src` (after all queued work on `stream`).
    pub(super) fn diag_hash(&self, layer: i64, op: &str, src: DevicePtr, bytes: usize, stream: OnecatStream) -> Result<()> {
        if !self.diag_on() || bytes == 0 {
            return Ok(());
        }
        let v = self.diag_bytes(src, bytes, stream)?;
        let seq = DIAG_SEQ.with(|c| c.get());
        info!(target: "dsv41_diag", rank = self.rank, seq, layer, op, bytes, hash = %format!("{:016x}", fnv1a64(&v)), "DIAG");
        Ok(())
    }

    /// Hash rows of `row_elems` elements of `elem` bytes (4 = i32 ids, 8 = u64 key|id pairs): raw order and with
    /// each row sorted (the selected set). For pairs, the sorted hash uses the low 32 bits (the id) only as well.
    pub(super) fn diag_hash_ids(
        &self,
        layer: i64,
        op: &str,
        src: DevicePtr,
        rows: usize,
        row_elems: usize,
        elem: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.diag_on() || rows == 0 || row_elems == 0 {
            return Ok(());
        }
        let v = self.diag_bytes(src, rows * row_elems * elem, stream)?;
        let seq = DIAG_SEQ.with(|c| c.get());
        let raw = fnv1a64(&v);
        let mut ids_sorted: Vec<u8> = Vec::with_capacity(rows * row_elems * 4);
        let mut n_valid = 0usize;
        for r in 0..rows {
            let row = &v[r * row_elems * elem..(r + 1) * row_elems * elem];
            let mut ids: Vec<i64> = row
                .chunks_exact(elem)
                .map(|c| {
                    if elem == 8 {
                        let x = u64::from_le_bytes(c.try_into().unwrap());
                        if x == 0 { -1 } else { (x & 0xffff_ffff) as u32 as i64 }
                    } else {
                        i32::from_le_bytes(c.try_into().unwrap()) as i64
                    }
                })
                .collect();
            ids.sort_unstable();
            n_valid += ids.iter().filter(|&&x| x >= 0).count();
            for x in ids {
                ids_sorted.extend_from_slice(&(x as i32).to_le_bytes());
            }
        }
        info!(
            target: "dsv41_diag",
            rank = self.rank, seq, layer, op, rows, row_elems, n_valid,
            hash_raw = %format!("{:016x}", raw),
            hash_set = %format!("{:016x}", fnv1a64(&ids_sorted)),
            "DIAG ids"
        );
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// CHECKPOINT-5 A1 class evidence at a DCP merge (row 0 of the step): candidates = the gathered (key|gid)
    /// pairs of all ranks, selected = the merged top-k ids. Logs: hash of the selected id SET, hash of the
    /// selected keys as a MULTISET, ids out of range (>= comp_len, or not among the candidates), lowest selected
    /// key vs highest unselected key (ordered fp16 keys, hex), and the tie counts at the lowest selected key.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn diag_topk_class(
        &self,
        layer: i64,
        pairs: DevicePtr,
        topk_ids: DevicePtr,
        rows: usize,
        dcp: usize,
        topk: usize,
        comp_len: i64,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.diag_on() || rows == 0 || topk == 0 {
            return Ok(());
        }
        let pv = self.diag_bytes(pairs, rows * dcp * topk * 8, stream)?;
        let iv = self.diag_bytes(topk_ids, rows * topk * 4, stream)?;
        let seq = DIAG_SEQ.with(|c| c.get());
        let row = 0usize;
        let mut cands: Vec<(u32, i64)> = Vec::with_capacity(dcp * topk);
        for r in 0..dcp {
            for j in 0..topk {
                let o = ((r * rows + row) * topk + j) * 8;
                let x = u64::from_le_bytes(pv[o..o + 8].try_into().unwrap());
                if x != 0 {
                    cands.push(((x >> 32) as u32, (x & 0xffff_ffff) as u32 as i32 as i64));
                }
            }
        }
        let mut sel: Vec<i64> = iv[row * topk * 4..(row + 1) * topk * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
            .filter(|&g| g >= 0)
            .collect();
        sel.sort_unstable();
        let key_of: std::collections::HashMap<i64, u32> = cands.iter().map(|&(k, g)| (g, k)).collect();
        let n_oob = sel.iter().filter(|g| **g >= comp_len || !key_of.contains_key(g)).count();
        let mut sel_keys: Vec<u32> = sel.iter().filter_map(|g| key_of.get(g).copied()).collect();
        sel_keys.sort_unstable();
        let selset: std::collections::HashSet<i64> = sel.iter().copied().collect();
        let min_sel = sel_keys.first().copied().unwrap_or(0);
        let max_unsel = cands.iter().filter(|(_, g)| !selset.contains(g)).map(|(k, _)| *k).max().unwrap_or(0);
        let tie_cands = cands.iter().filter(|(k, _)| *k == min_sel).count();
        let tie_sel = sel_keys.iter().filter(|k| **k == min_sel).count();
        let hb = |v: &[u8]| format!("{:016x}", fnv1a64(v));
        let set_b: Vec<u8> = sel.iter().flat_map(|g| (*g as i32).to_le_bytes()).collect();
        let key_b: Vec<u8> = sel_keys.iter().flat_map(|k| k.to_le_bytes()).collect();
        info!(
            target: "dsv41_diag",
            rank = self.rank, seq, layer, op = "topk_class", n_cands = cands.len(), n_sel = sel.len(), n_oob,
            comp_len, sel_set = %hb(&set_b), sel_keys_multiset = %hb(&key_b),
            min_sel_key = %format!("{:08x}", min_sel), max_unsel_key = %format!("{:08x}", max_unsel),
            unsel_above_sel = max_unsel > min_sel, tie_cands, tie_sel,
            "DIAG class"
        );
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Hash only the first `valid_bytes` of each of `rows` rows laid out every `stride_bytes` (skips row padding).
    pub(super) fn diag_hash_rows(
        &self,
        layer: i64,
        op: &str,
        src: DevicePtr,
        rows: usize,
        stride_bytes: usize,
        valid_bytes: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        if !self.diag_on() || rows == 0 || valid_bytes == 0 {
            return Ok(());
        }
        let v = self.diag_bytes(src, rows * stride_bytes, stream)?;
        let mut w: Vec<u8> = Vec::with_capacity(rows * valid_bytes);
        for r in 0..rows {
            w.extend_from_slice(&v[r * stride_bytes..r * stride_bytes + valid_bytes.min(stride_bytes)]);
        }
        let seq = DIAG_SEQ.with(|c| c.get());
        info!(target: "dsv41_diag", rank = self.rank, seq, layer, op, bytes = w.len(), hash = %format!("{:016x}", fnv1a64(&w)), "DIAG");
        Ok(())
    }
}
