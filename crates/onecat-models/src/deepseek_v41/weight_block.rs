// SPDX-License-Identifier: Apache-2.0
// 1CatRT — the DeepSeek-V4.1 weights of one rank in a few shared allocations.
//
// `cudaMalloc` gives every buffer above ~1 MiB its own whole 2 MiB pages, so a rank loses the rest of the last
// page of each of its ~400 large weight buffers. Here the dense weights and the routed experts lie next to each
// other in blocks of whole pages; a small tensor goes into the free end of an earlier block first.
//
//   ONECAT_DSV41_WEIGHT_BLOCK=0      off (default): one allocation per tensor
//   ONECAT_DSV41_WEIGHT_BLOCK=1      on; the same bytes at other addresses, the KV pool takes the freed VRAM
//   ONECAT_DSV41_WEIGHT_BLOCK=check  on, and at the end of the load every tensor is read back and compared with
//                                    its source. Slower start, for tests
//
// Not in a block: the `.1cw` arena (one allocation already), Engram and drafter weights, small expert tables,
// every buffer the steps write or the cards exchange, and everything freed during the load.

use std::sync::Arc;

use anyhow::{Result, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, Session};
use tracing::info;

const ENV: &str = "ONECAT_DSV41_WEIGHT_BLOCK";
/// Page of a large `cudaMalloc`.
const PAGE: usize = 2 << 20;
/// Buffers up to this size share pages when allocated one by one.
const SMALL: usize = 1 << 20;
/// Start of a tensor inside a block: the rule of the `.1cw` arena (`ONECW_TENSOR_ALIGN`).
const ALIGN: usize = onecat_weights::ONECW_TENSOR_ALIGN as usize;
/// The dense weights move in portions of at least this size, so this much (plus one tensor) exists twice for a
/// moment, at the start of the load.
pub(super) const DENSE_PORTION: usize = 256 << 20;
const READ_BACK: usize = 64 << 20;

pub(super) const FNV_START: u64 = 14695981039346656037;

/// FNV-1a over a tensor that arrives in pieces: any single changed byte changes the result.
pub(super) fn fnv1a(sum: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(sum, |h, &b| (h ^ u64::from(b)).wrapping_mul(1099511628211))
}

/// `Some(check)` when the switch is on.
fn parse(v: Option<&str>) -> Result<Option<bool>> {
    Ok(match v.map(str::trim) {
        None | Some("" | "0") => None,
        Some("1") => Some(false),
        Some("check") => Some(true),
        Some(o) => bail!("{ENV}={o}: expected 0, 1 or check"),
    })
}

/// Places `sizes` (none is 0): into the free end of a block of `blocks` (`(used, len)`) where one fits, the rest
/// one after the other into a new block. Largest first. Returns `(block, offset)` per size (`blocks.len()` = the
/// new block) and the bytes the new block needs.
fn place(blocks: &[(usize, usize)], sizes: &[usize]) -> (Vec<(usize, usize)>, usize) {
    let mut used: Vec<usize> = blocks.iter().map(|b| b.0).collect();
    let mut at = vec![(0, 0); sizes.len()];
    let mut new_used = 0usize;
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(sizes[i]));
    for i in order {
        let fits = |b: &usize| used[*b].next_multiple_of(ALIGN) + sizes[i] <= blocks[*b].1;
        let block = (0..blocks.len()).find(fits);
        let end = match block {
            Some(b) => &mut used[b],
            None => &mut new_used,
        };
        let off = end.next_multiple_of(ALIGN);
        *end = off + sizes[i];
        at[i] = (block.unwrap_or(blocks.len()), off);
    }
    (at, new_used)
}

/// What the tensors would hold with an allocation each: whole pages for a large one, shared pages for the rest.
#[derive(Default)]
struct Separate {
    pages: usize,
    small: usize,
}

impl Separate {
    fn add(&mut self, n: usize) {
        if n > SMALL {
            self.pages += n.div_ceil(PAGE);
        } else {
            self.small += n;
        }
    }
    fn bytes(&self) -> usize {
        (self.pages + self.small.div_ceil(PAGE)) * PAGE
    }
}

/// One tensor to compare at the end of the load.
struct Expected {
    name: String,
    ptr: DevicePtr,
    len: usize,
    sum: u64,
}

pub(super) struct WeightBlocks {
    check: bool,
    /// Each block and the bytes used from its start.
    blocks: Vec<(Arc<DeviceBuffer>, usize)>,
    tensors: usize,
    bytes: usize,
    separate: Separate,
    expected: Vec<Expected>,
}

impl WeightBlocks {
    pub(super) fn from_env() -> Result<Option<Self>> {
        let check = parse(std::env::var(ENV).ok().as_deref())?;
        Ok(check.map(Self::new))
    }

    fn new(check: bool) -> Self {
        Self {
            check,
            blocks: Vec::new(),
            tensors: 0,
            bytes: 0,
            separate: Separate::default(),
            expected: Vec::new(),
        }
    }

    pub(super) fn checks(&self) -> bool {
        self.check
    }

    /// One buffer per size, cut out of the blocks. The contents are undefined, as after an allocation.
    pub(super) fn carve(&mut self, sess: &Session, sizes: &[usize]) -> Result<Vec<DeviceBuffer>> {
        let wanted: Vec<usize> = sizes.iter().copied().filter(|&n| n > 0).collect();
        let room: Vec<_> = self
            .blocks
            .iter()
            .map(|(b, used)| (*used, b.len()))
            .collect();
        let (at, new_bytes) = place(&room, &wanted);
        if new_bytes > 0 {
            let block = sess.alloc_buffer(new_bytes.next_multiple_of(PAGE))?;
            self.blocks.push((Arc::new(block), 0));
        }
        let mut at = at.into_iter();
        let mut out = Vec::with_capacity(sizes.len());
        for &n in sizes {
            if n == 0 {
                out.push(sess.alloc_buffer(0)?);
                continue;
            }
            let Some((block, off)) = at.next() else {
                bail!("weight block: no place for {n} bytes");
            };
            let (parent, used) = &mut self.blocks[block];
            out.push(DeviceBuffer::carve(parent, off, n)?);
            *used = (*used).max(off + n);
            self.tensors += 1;
            self.bytes += n;
            self.separate.add(n);
        }
        Ok(out)
    }

    /// Copies finished buffers into the blocks and frees them.
    pub(super) fn move_in(
        &mut self,
        sess: &Session,
        names: &[&str],
        old: Vec<DeviceBuffer>,
        stream: OnecatStream,
    ) -> Result<Vec<DeviceBuffer>> {
        let sizes: Vec<usize> = old.iter().map(DeviceBuffer::len).collect();
        let new = self.carve(sess, &sizes)?;
        for ((src, dst), name) in old.iter().zip(&new).zip(names) {
            if self.check {
                let sum = checksum(DevicePtr::from_buf(src), src.len(), stream)?;
                self.expect_sum((*name).to_string(), dst, sum);
            }
            let (to, from) = (DeviceMutPtr::from_buf(dst), DevicePtr::from_buf(src));
            ops_mem::memcpy_d2d_async(to, from, src.len(), stream)?;
        }
        ops_mem::stream_sync(stream)?; // `old` is freed here
        Ok(new)
    }

    /// Check mode: `buf` must hold bytes with this checksum when the load is done.
    pub(super) fn expect_sum(&mut self, name: String, buf: &DeviceBuffer, sum: u64) {
        if self.check {
            self.expected.push(Expected {
                name,
                ptr: DevicePtr::from_buf(buf),
                len: buf.len(),
                sum,
            });
        }
    }

    fn saved_bytes(&self) -> i64 {
        let held: usize = self.blocks.iter().map(|(b, _)| b.len()).sum();
        self.separate.bytes() as i64 - held as i64
    }

    /// End of the load: the line per card, then the check (`=check`). Call after everything else of the load has
    /// written to the card, while the weights are alive.
    pub(super) fn finish(this: Option<&Self>, rank: usize, stream: OnecatStream) -> Result<()> {
        let Some(this) = this else {
            return Ok(());
        };
        this.log_line(rank);
        match this.check {
            true => this.verify_all(rank, stream),
            false => Ok(()),
        }
    }

    fn log_line(&self, rank: usize) {
        let held: usize = self.blocks.iter().map(|(b, _)| b.len()).sum();
        info!(
            rank,
            buffers = self.tensors,
            bytes = self.bytes,
            blocks = self.blocks.len(),
            block_mib = held >> 20,
            separate_mib = self.separate.bytes() >> 20,
            saved_mib = self.saved_bytes() >> 20,
            check = self.check,
            "DeepSeek-V4.1 weight block (saved_mib by the 2 MiB page rule)"
        );
    }

    /// Reads every tensor back and compares it with its source.
    fn verify_all(&self, rank: usize, stream: OnecatStream) -> Result<()> {
        let t0 = std::time::Instant::now();
        if self.expected.len() != self.tensors {
            bail!(
                "weight block check: {} of {} tensors have a source checksum",
                self.expected.len(),
                self.tensors
            );
        }
        let mut wrong = Vec::new();
        for e in &self.expected {
            if checksum(e.ptr, e.len, stream)? != e.sum {
                wrong.push(e.name.as_str());
            }
        }
        if !wrong.is_empty() {
            bail!(
                "weight block check: rank {rank}: {} of {} tensors differ from their source: {}",
                wrong.len(),
                self.expected.len(),
                wrong[..wrong.len().min(8)].join(", ")
            );
        }
        info!(
            rank,
            tensors = self.expected.len(),
            bytes = self.bytes,
            seconds = t0.elapsed().as_secs_f32(),
            "DeepSeek-V4.1 weight block check: every tensor equals its source"
        );
        Ok(())
    }
}

fn checksum(ptr: DevicePtr, len: usize, stream: OnecatStream) -> Result<u64> {
    let mut host = vec![0u8; len.min(READ_BACK)];
    let mut sum = FNV_START;
    let mut off = 0;
    while off < len {
        let n = (len - off).min(READ_BACK);
        ops_mem::memcpy_d2h_slice_async(&mut host[..n], ptr.byte_add(off), stream)?;
        ops_mem::stream_sync(stream)?;
        sum = fnv1a(sum, &host[..n]);
        off += n;
    }
    Ok(sum)
}

#[cfg(test)]
#[path = "weight_block_tests.rs"]
mod tests;
