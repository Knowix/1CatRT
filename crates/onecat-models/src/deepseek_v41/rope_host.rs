// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the two RoPE position tables of DeepSeek-V4.1 in pinned host RAM instead of VRAM.
//
// `ONECAT_DSV41_ROPE_HOST=1` (default off): the window (base 10k) and compressed (base 160k YaRN) tables,
// `[max(MAX_CONTEXT, 16384), 64]` FP32 each (128 MiB together per card at MAX_CONTEXT 262,144), are written by the
// same kernel (`rope_init_cache`) into host-mapped memory, and every RoPE kernel reads the rows of its step's
// positions through the mapped pointer: the same bytes, so the same results. The ranks of one process share one copy
// of each table (host RAM: 128 MiB per table at 262K, not per card). Cost: the rows a step needs cross PCIe
// (256 B per token per table read).
//
// Every attention launch of every layer waits for host memory that way, so a step of up to `STAGE_ROWS`
// rows (decode, draft verify) first copies its own rows into a small buffer on the card (`stage_rope_rows`, inside the
// step's CUDA graph: a replay copies the rows of its own positions), and the attention reads those. Same bytes, same
// results. Longer steps (prompt chunks) and the drafter's own positions keep reading the host table.

use std::sync::{Arc, Mutex, Weak};

use anyhow::Result;
use onecat_ops::engram_late::HostMapped;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_weights::loader_host::parse_switch;
use tracing::info;

use super::DeepseekV41Rank;
use super::types::DeepseekV41Layer;

const ENV: &str = "ONECAT_DSV41_ROPE_HOST";
/// FP32 values per position (32 cos + 32 sin of the 64-wide RoPE tail).
const ROW_FLOATS: usize = 64;
/// Longest step whose rows are copied to the card (3 chats x 5 verify rows = 15; 16 KiB per table).
const STAGE_ROWS: usize = 64;

/// One table: rows `[max_pos, 64]` FP32, on the card or in host RAM.
pub(super) enum RopeTable {
    Device(DeviceBuffer),
    Host(Arc<HostMapped>, RopeStage),
}

/// The running step's rows of a host table, on the card.
pub(super) struct RopeStage {
    rows: DeviceBuffer,    // [STAGE_ROWS, 64] FP32: row t = the table row of token t
    row_ids: DeviceBuffer, // 0..STAGE_ROWS, the "positions" of the tokens in `rows`
}

impl RopeStage {
    fn new(sess: &Session, stream: OnecatStream) -> Result<Self> {
        let rows = sess.alloc_zeroed(STAGE_ROWS * ROW_FLOATS * 4, stream)?;
        let row_ids = sess.alloc_zeroed(STAGE_ROWS * 4, stream)?;
        let ids: Vec<i32> = (0..STAGE_ROWS as i32).collect();
        row_ids.copy_from_host_slice(&ids, stream)?;
        onecat_ops::mem::stream_sync(stream)?;
        Ok(Self { rows, row_ids })
    }

    fn holds(num_tokens: i32) -> bool {
        usize::try_from(num_tokens).is_ok_and(|n| n <= STAGE_ROWS)
    }
}

/// Where the RoPE kernels of one step find the rows of its tokens.
#[derive(Clone, Copy)]
pub(super) struct RopeRows {
    pub(super) table: DevicePtr,
    positions: DevicePtr,
    /// `table` holds one row per token of the step instead of one per position.
    pub(super) per_token: bool,
}

impl RopeRows {
    /// Index into `table` of every token from `row` on (`[i32]`).
    pub(super) fn positions_at(&self, row: usize) -> DevicePtr {
        self.positions.byte_add(row * 4)
    }
}

/// Host tables of this process, by (positions, compressed). Weak: the memory goes with the last rank holding it.
type Shared = Vec<(i32, bool, Weak<HostMapped>)>;
static SHARED: Mutex<Shared> = Mutex::new(Vec::new());

impl RopeTable {
    /// The table of `max_pos` positions (`compressed`: the 160k YaRN one), filled by `rope_init_cache`. `host`:
    /// in host RAM, shared with the other ranks of the process (the first rank fills it, under the lock).
    pub(super) fn build(
        sess: &Session,
        max_pos: i32,
        compressed: bool,
        host: bool,
        stream: OnecatStream,
    ) -> Result<Self> {
        let bytes = (max_pos.max(1) as usize) * ROW_FLOATS * 4;
        if !host {
            let buf = sess.alloc_buffer(bytes)?;
            ops_mla::rope_init_cache(DeviceMutPtr::from_buf(&buf), max_pos, compressed, stream)?;
            return Ok(Self::Device(buf));
        }
        let mut shared = SHARED
            .lock()
            .map_err(|_| anyhow::anyhow!("RoPE host tables: lock poisoned"))?;
        shared.retain(|(.., w)| w.strong_count() > 0);
        let found = shared
            .iter()
            .find(|(n, c, _)| *n == max_pos && *c == compressed)
            .and_then(|(.., w)| w.upgrade());
        if let Some(t) = found {
            return Ok(Self::Host(t, RopeStage::new(sess, stream)?));
        }
        let t = Arc::new(HostMapped::new(bytes)?);
        let ptr = DeviceMutPtr::from_raw(t.dev_ptr().cast());
        ops_mla::rope_init_cache(ptr, max_pos, compressed, stream)?;
        onecat_ops::mem::stream_sync(stream)?; // the other ranks read it as soon as the lock is free
        shared.push((max_pos, compressed, Arc::downgrade(&t)));
        Ok(Self::Host(t, RopeStage::new(sess, stream)?))
    }

    #[inline]
    pub(super) fn ptr(&self) -> DevicePtr {
        match self {
            Self::Device(b) => DevicePtr::from_buf(b),
            Self::Host(h, _) => DevicePtr::from_raw(h.dev_ptr().cast_const().cast()),
        }
    }

    /// Copies the step's rows to the card (host tables, steps of up to `STAGE_ROWS` rows; otherwise nothing).
    fn stage(
        &self,
        positions: DevicePtr,
        num_tokens: i32,
        max_pos: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        match self {
            Self::Host(_, s) if RopeStage::holds(num_tokens) => ops_mla::rope_gather_rows_fp32(
                self.ptr(),
                positions,
                DeviceMutPtr::from_buf(&s.rows),
                num_tokens,
                max_pos,
                stream,
            ),
            _ => Ok(()),
        }
    }

    /// The rows of a step of `num_tokens` tokens at `positions`: the staged ones whenever `stage` copied them.
    fn rows(&self, positions: DevicePtr, num_tokens: i32) -> RopeRows {
        match self {
            Self::Host(_, s) if RopeStage::holds(num_tokens) => RopeRows {
                table: DevicePtr::from_buf(&s.rows),
                positions: DevicePtr::from_buf(&s.row_ids),
                per_token: true,
            },
            _ => RopeRows {
                table: self.ptr(),
                positions,
                per_token: false,
            },
        }
    }

    fn on_card_bytes(&self) -> usize {
        match self {
            Self::Device(b) => b.len(),
            Self::Host(_, s) => s.rows.len() + s.row_ids.len(),
        }
    }
}

impl DeepseekV41Rank {
    /// First launch of every forward: both tables' rows of the step (see the file header).
    pub(super) fn stage_rope_rows(&self, num_tokens: i32, stream: OnecatStream) -> Result<()> {
        let pos = DevicePtr::from_buf(&self.step_io.d_positions);
        let max = self.max_rope_pos;
        self.window_rope_cache.stage(pos, num_tokens, max, stream)?;
        self.compressed_rope_cache
            .stage(pos, num_tokens, max, stream)
    }

    /// RoPE rows of the step's tokens for `layer`'s attention.
    pub(super) fn layer_rope_rows(&self, layer: &DeepseekV41Layer, num_tokens: i32) -> RopeRows {
        let table = if layer.ratio > 0 {
            &self.compressed_rope_cache
        } else {
            &self.window_rope_cache
        };
        table.rows(DevicePtr::from_buf(&self.step_io.d_positions), num_tokens)
    }

    /// Compressed-table rows of the step's tokens, each at its position + `pos_offset`. The staged rows are those of
    /// offset 0, so any other offset reads the full table.
    pub(super) fn compressed_rope_rows(&self, num_tokens: i32, pos_offset: i32) -> RopeRows {
        let pos = DevicePtr::from_buf(&self.step_io.d_positions);
        let t = &self.compressed_rope_cache;
        t.rows(
            pos,
            if pos_offset == 0 {
                num_tokens
            } else {
                i32::MAX
            },
        )
    }
}

/// `ONECAT_DSV41_ROPE_HOST`: unset / empty / 0 = off, 1 = on, anything else is refused.
pub(super) fn rope_host_on() -> Result<bool> {
    parse_switch(ENV, std::env::var(ENV).ok().as_deref())
}

/// Both tables of a rank: `(window, compressed)`, and one log line.
pub(super) fn build_rope_tables(
    sess: &Session,
    rank: usize,
    max_pos: i32,
    stream: OnecatStream,
) -> Result<(RopeTable, RopeTable)> {
    let host = rope_host_on()?;
    let window = RopeTable::build(sess, max_pos, false, host, stream)?;
    let compressed = RopeTable::build(sess, max_pos, true, host, stream)?;
    let table_mib = (max_pos.max(1) as usize * ROW_FLOATS * 4) >> 20;
    info!(
        rank,
        rope_host = host,
        positions = max_pos,
        table_mib,
        on_card_kib = (window.on_card_bytes() + compressed.on_card_bytes()) >> 10,
        stage_rows = if host { STAGE_ROWS } else { 0 },
        "DeepSeek-V4.1 RoPE position tables ({ENV})"
    );
    Ok((window, compressed))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn switch_values() {
        for (v, want) in [
            (None, Some(false)),
            (Some("0"), Some(false)),
            (Some("1"), Some(true)),
            (Some("on"), None),
        ] {
            assert_eq!(parse_switch(ENV, v).ok(), want, "{v:?}");
        }
    }

    /// Decode and draft-verify steps fit the staged rows; longer steps and "any other offset" (`i32::MAX`) do not.
    #[test]
    fn staged_step_sizes() {
        for (n, want) in [
            (1, true),
            (15, true),
            (64, true),
            (65, false),
            (i32::MAX, false),
        ] {
            assert_eq!(RopeStage::holds(n), want, "{n} tokens");
        }
    }

    /// Needs a card (`ONECAT_INTEG_GPU`, default 0): the host tables equal the card tables byte for byte, and two
    /// ranks of the process get the same host copy.
    #[test]
    #[ignore = "GPU: RoPE tables in host RAM equal the VRAM tables"]
    fn host_tables_equal_card_tables() -> Result<()> {
        let dev = std::env::var("ONECAT_INTEG_GPU").map_or(0, |v| v.parse().unwrap());
        let sess = Session::new(dev)?;
        let stream = sess.compute_stream();
        for (max_pos, compressed) in [
            (16384, false),
            (16384, true),
            (262_144, false),
            (262_144, true),
        ] {
            let card = RopeTable::build(&sess, max_pos, compressed, false, stream)?;
            let host = RopeTable::build(&sess, max_pos, compressed, true, stream)?;
            let again = RopeTable::build(&sess, max_pos, compressed, true, stream)?;
            assert_eq!(host.ptr().as_u64(), again.ptr().as_u64(), "one shared copy");
            let n = max_pos as usize * ROW_FLOATS;
            let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
            onecat_ops::mem::memcpy_d2h_slice_async(&mut a, card.ptr(), stream)?;
            onecat_ops::mem::memcpy_d2h_slice_async(&mut b, host.ptr(), stream)?;
            onecat_ops::mem::stream_sync(stream)?;
            let same = a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits());
            assert!(same, "{max_pos} compressed={compressed}");
            assert!(a.iter().any(|x| *x != 0.0), "table filled");
        }
        Ok(())
    }
}
