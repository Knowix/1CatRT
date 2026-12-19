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
