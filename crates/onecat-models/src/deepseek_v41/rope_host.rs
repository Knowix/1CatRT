// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the two RoPE position tables of DeepSeek-V4.1 in pinned host RAM instead of VRAM.
//
// `ONECAT_DSV41_ROPE_HOST=1` (default off): the window (base 10k) and compressed (base 160k YaRN) tables,
// `[max(MAX_CONTEXT, 16384), 64]` FP32 each (128 MiB together per card at MAX_CONTEXT 262,144), are written by the
// same kernel (`rope_init_cache`) into host-mapped memory, and every RoPE kernel reads the rows of its step's
// positions through the mapped pointer: the same bytes, so the same results. The ranks of one process share one copy
// of each table (host RAM: 128 MiB per table at 262K, not per card). Cost: the rows a step needs cross PCIe
// (256 B per token per table read); a decode step's RoPE launches wait for host memory instead of VRAM.

use std::sync::{Arc, Mutex, Weak};

use anyhow::Result;
use onecat_ops::engram_late::HostMapped;
use onecat_ops::mla as ops_mla;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use onecat_weights::loader_host::parse_switch;
use tracing::info;

const ENV: &str = "ONECAT_DSV41_ROPE_HOST";
/// FP32 values per position (32 cos + 32 sin of the 64-wide RoPE tail).
const ROW_FLOATS: usize = 64;

/// One table: rows `[max_pos, 64]` FP32, on the card or in host RAM.
pub(super) enum RopeTable {
    Device(DeviceBuffer),
    Host(Arc<HostMapped>),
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
            return Ok(Self::Host(t));
        }
        let t = Arc::new(HostMapped::new(bytes)?);
        let ptr = DeviceMutPtr::from_raw(t.dev_ptr().cast());
        ops_mla::rope_init_cache(ptr, max_pos, compressed, stream)?;
        onecat_ops::mem::stream_sync(stream)?; // the other ranks read it as soon as the lock is free
        shared.push((max_pos, compressed, Arc::downgrade(&t)));
        Ok(Self::Host(t))
    }

    #[inline]
    pub(super) fn ptr(&self) -> DevicePtr {
        match self {
            Self::Device(b) => DevicePtr::from_buf(b),
            Self::Host(h) => DevicePtr::from_raw(h.dev_ptr().cast_const().cast()),
        }
    }

    fn on_card_bytes(&self) -> usize {
        match self {
            Self::Device(b) => b.len(),
            Self::Host(_) => 0,
        }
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
        on_card_mib = (window.on_card_bytes() + compressed.on_card_bytes()) >> 20,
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
