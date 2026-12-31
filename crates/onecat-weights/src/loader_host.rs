// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/m11-vram — one rank-local `.1cw` tensor in pinned host memory instead of VRAM.
//
// `ONECAT_DSV41_EMBED_HOST=1` (default off): the vocab-parallel token embedding
// (`embed_tokens.vp.weight`, 315.6 MiB per rank at TP4) is read from the file straight into
// host-mapped memory, and the arena is allocated without it. Tensors behind it move down by the cut,
// in the file manifest too, so every later reader sees one shorter contiguous arena. Kernels read the
// same bytes through the mapped pointer.

use std::fs::File;

use anyhow::{Result, bail, ensure};
use onecat_ops::PinnedRing;
use onecat_ops::engram_late::HostMapped;

use crate::format::{OnecwManifest, OnecwTensorMeta};
use crate::loader_io::pread_parallel;

pub const ENV_EMBED_HOST: &str = "ONECAT_DSV41_EMBED_HOST";
pub const EMBED_VP_TENSOR: &str = "embed_tokens.vp.weight";

/// `ONECAT_DSV41_EMBED_HOST`: unset / empty / 0 = off, 1 = on, anything else is refused.
pub fn embed_host_on() -> Result<bool> {
    parse_switch(
        ENV_EMBED_HOST,
        std::env::var(ENV_EMBED_HOST).ok().as_deref(),
    )
}

/// Strict on/off value of a default-off switch.
pub fn parse_switch(name: &str, v: Option<&str>) -> Result<bool> {
    match v {
        None | Some("" | "0") => Ok(false),
        Some("1") => Ok(true),
        Some(o) => bail!("{name}={o}: expected 0 or 1"),
    }
}

/// Where the next bytes of the file payload go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Place {
    /// Byte offset in the (shortened) VRAM arena.
    Arena(usize),
    /// Byte offset in the host tensor.
    Host(usize),
}

/// The arena range `[start, start + len)` (packed offsets) that goes to host memory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct HostCut {
    pub name: String,
    pub start: usize,
    pub len: usize,
}

impl HostCut {
    /// Finds `name` and checks that it can leave the arena. `None`: this file does not hold it.
    pub(crate) fn plan(m: &OnecwManifest, name: &str) -> Result<Option<Self>> {
        let Some(t) = m.tensors.iter().find(|t| t.name == name) else {
            return Ok(None);
        };
        let end = m
            .tensors
            .iter()
            .map(|o| o.offset)
            .filter(|&o| o > t.offset)
            .min()
            .unwrap_or(m.arena_bytes);
        ensure!(
            !t.replicated && t.offset >= m.replicated_bytes.max(m.file_data_offset_in_arena),
            "{name} lies in the replicated part of the pack; it cannot move to host memory"
        );
        ensure!(
            t.offset.is_multiple_of(256)
                && end.is_multiple_of(256)
                && end <= m.arena_bytes
                && t.offset + t.nbytes <= end,
            "{name}: arena range {}+{} (next tensor at {end}) is not a whole 256-byte aligned range",
            t.offset,
            t.nbytes
        );
        Ok(Some(Self {
            name: name.to_string(),
            start: t.offset as usize,
            len: (end - t.offset) as usize,
        }))
    }

    /// Takes the range out of the manifest: shorter arena, later tensors moved down. The host
    /// tensor leaves the list (the caller keeps its metadata).
    pub(crate) fn apply(&self, m: &mut OnecwManifest) {
        m.tensors.retain(|t| t.name != self.name);
        for t in &mut m.tensors {
            if t.offset as usize > self.start {
                t.offset -= self.len as u64;
            }
        }
        m.arena_bytes -= self.len as u64;
    }

    /// Longest run (at most `want` bytes) of the payload at packed arena offset `off` that has one
    /// destination.
    pub(crate) fn place(&self, off: usize, want: usize) -> (usize, Place) {
        let end = self.start + self.len;
        if off < self.start {
            (want.min(self.start - off), Place::Arena(off))
        } else if off < end {
            (want.min(end - off), Place::Host(off - self.start))
        } else {
            (want, Place::Arena(off - self.len))
        }
    }
}

/// The host tensor of a loaded arena.
pub(crate) struct HostTensor {
    pub cut: HostCut,
    /// Manifest entry with offset 0 (the start of `mem`).
    pub meta: OnecwTensorMeta,
    pub mem: HostMapped,
}

impl HostTensor {
    /// When the switch is on and this file holds the tensor: allocates the host memory and takes
    /// the tensor out of the manifest.
    pub(crate) fn from_env(m: &mut OnecwManifest) -> Result<Option<Self>> {
        if !embed_host_on()? {
            return Ok(None);
        }
        let Some(cut) = HostCut::plan(m, EMBED_VP_TENSOR)? else {
            return Ok(None);
        };
        let Some(mut meta) = m.tensors.iter().find(|t| t.name == cut.name).cloned() else {
            bail!("{EMBED_VP_TENSOR} left the manifest");
        };
        meta.offset = 0;
        let mem = HostMapped::new(cut.len)?;
        cut.apply(m);
        Ok(Some(Self { cut, meta, mem }))
    }
}

/// Reads the next (at most `want`) payload bytes, packed arena offset `at`: into the host tensor
/// (`None`: nothing to upload) or into a ring slot (`Some((slot, arena offset))`). Returns the length.
pub(crate) fn read_chunk(
    file: &File,
    ring: &PinnedRing,
    host: Option<&HostTensor>,
    at: usize,
    file_off: u64,
    want: usize,
    threads: usize,
) -> Result<(usize, Option<(u32, usize)>)> {
    let (len, place) = host.map_or((want, Place::Arena(at)), |h| h.cut.place(at, want));
    match (place, host) {
        (Place::Host(o), Some(h)) => {
            ensure!(o + len <= h.mem.len(), "host tensor overrun at {o}+{len}");
            pread_parallel(
                file,
                h.mem.host_ptr().wrapping_add(o),
                file_off,
                len,
                threads,
            )?;
            Ok((len, None))
        }
        (Place::Arena(o) | Place::Host(o), _) => {
            let (slot, ptr) = ring.acquire()?;
            pread_parallel(file, ptr, file_off, len, threads)?;
            Ok((len, Some((slot, o))))
        }
    }
}

#[cfg(test)]
#[path = "loader_host_tests.rs"]
mod tests;
