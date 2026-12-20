// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — decode and verify graphs launched before their Engram rows land.
//
// Off by default. `ONECAT_DSV41_ENGRAM_LATE=1` (needs `ONECAT_DSV41_HOSTGAP=1`) changes where the
// Engram rows of a graph replay (decode `prepare_graph_replay`, DSpark `spec_verify_upload`) go:
//
// - The step's fetch (same rows, same history update, same ticket queue) writes the rows into a
//   slot of a host-mapped ring shared by the TP ranks of the channel, then publishes the slot's
//   `ready` word = step seq. Each rank writes a 32-byte arm record `[seq, slot, bytes, 0]` to its
//   device and launches the graph at once: no host wait for the rows.
// - Graphs captured with the flag on hold one more kernel at each Engram layer (1 and 14), in
//   front of `engram_decode_rows`: it waits until `ready[slot] == seq`, copies the slot into
//   `channel.raw` (the bytes the H2D copy would have written), marks the slot consumed for its rank
//   and disarms the record (seq -1). Layer 0 runs while the rows are still being read.
// - A step whose rows do not fit a slot arms seq 0 (the kernel does nothing) and uploads its rows
//   before the launch as before. Eager steps never launch the kernel.
// - Errors: a failed fetch publishes `seq | 1 << 63`; a wait over 5 s, a malformed record or a
//   replay without a fresh record set the rank's error word. The kernel then copies nothing and
//   the next step's Engram prepare fails with the error (that step's token is already out).
//
// Bit-identical by construction: the kernel copies the bytes the H2D copy would have copied, on the
// same stream, before the same consumer kernel.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use onecat_ops::engram_late::{
    EngramLateWaitArgs, HostMapped, engram_late_wait_copy, stream_is_capturing,
};
use onecat_ops::mem::{event_record, memcpy_h2d_slice_async};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, Event, OnecatStream, PinnedBuf, Session};
use tracing::info;

use crate::StepInput;

use super::engram_host::{EngramTicket, EngramTicketState};
use super::types::DSV41_ENGRAM_HEADS;
use super::{DeepseekV41Rank, EngramChannel};

pub const ENV_ENGRAM_LATE: &str = "ONECAT_DSV41_ENGRAM_LATE";

pub(super) const LATE_SLOTS: usize = 8;
pub(super) const LATE_MAX_TOKENS: usize = 64;
pub(super) const LATE_ERR_BIT: u64 = 1 << 63;
const LATE_MAX_RANKS: usize = 8;
const LATE_TIMEOUT: Duration = Duration::from_secs(5);
const ARM_STAGES: usize = 8;
const ARM_WORDS: usize = 4;

/// `None`, empty, `0` or `off` = off; `1` or `on` = on.
pub fn parse_engram_late(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{ENV_ENGRAM_LATE}={v}: expected 0 or 1"),
    }
}

/// Ring memory: host-mapped (engine) or a zeroed heap block (CPU tests). Host and device
/// addresses are equal in both (`HostMapped` checks unified addressing).
enum LateMem {
    Mapped(HostMapped),
    Heap(NonNull<u8>, Layout),
}

// SAFETY: plain bytes; access ordering is the ring protocol (atomics on the words).
unsafe impl Send for LateMem {}
unsafe impl Sync for LateMem {}

impl LateMem {
    fn new(bytes: usize, mapped: bool) -> Result<Self> {
        if mapped {
            return Ok(Self::Mapped(HostMapped::new(bytes)?));
        }
        let layout = Layout::from_size_align(bytes.max(1), 4096)?;
        let p = NonNull::new(unsafe { alloc_zeroed(layout) })
            .ok_or_else(|| anyhow::anyhow!("late ring heap alloc failed"))?;
        Ok(Self::Heap(p, layout))
    }

    #[inline]
    fn ptr(&self) -> *mut u8 {
        match self {
            Self::Mapped(m) => m.host_ptr(),
            Self::Heap(p, _) => p.as_ptr(),
        }
    }
}

impl Drop for LateMem {
    fn drop(&mut self) {
        if let Self::Heap(p, layout) = self {
            unsafe { dealloc(p.as_ptr(), *layout) };
        }
    }
}

/// One use of a ring slot: the rows of step `seq` (`bytes` long) in `slot`; `prev` is the seq
/// of the slot's previous use (0: none), which every rank must have consumed before the refill.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct LateArm {
    pub(super) seq: u64,
    pub(super) slot: usize,
    pub(super) bytes: usize,
    pub(super) prev: u64,
}

impl LateArm {
    #[inline]
    fn record(self) -> [i64; ARM_WORDS] {
        [self.seq as i64, self.slot as i64, self.bytes as i64, 0]
    }
}

/// The host-mapped slot ring of one Engram channel, shared by its TP ranks. Words (u64):
/// `ready[S]`, then `consumed[R][S]`, then `err[R]` (the kernel writes the low 32 bits).
pub(super) struct LateRing {
    slots: LateMem,
    words: LateMem,
    slot_bytes: usize,
    tp_size: usize,
    assign: Mutex<(usize, [u64; LATE_SLOTS])>,
}

impl LateRing {
    pub(super) fn new(row_bytes: usize, tp_size: usize, mapped: bool) -> Result<Self> {
        ensure!(
            (1..=LATE_MAX_RANKS).contains(&tp_size),
            "late ring: tp_size {tp_size}"
        );
        let slot_bytes = (LATE_MAX_TOKENS * DSV41_ENGRAM_HEADS * row_bytes).next_multiple_of(16);
        let words = LATE_SLOTS * (1 + LATE_MAX_RANKS) + LATE_MAX_RANKS;
        Ok(Self {
            slots: LateMem::new(LATE_SLOTS * slot_bytes, mapped)?,
            words: LateMem::new(words * 8, mapped)?,
            slot_bytes,
            tp_size,
            assign: Mutex::new((0, [0; LATE_SLOTS])),
        })
    }

    #[inline]
    fn word(&self, i: usize) -> &AtomicU64 {
        debug_assert!(i < LATE_SLOTS * (1 + LATE_MAX_RANKS) + LATE_MAX_RANKS);
        // SAFETY: in bounds, 8-byte aligned (page-aligned base), lives as long as `self`.
        unsafe { &*self.words.ptr().cast::<AtomicU64>().add(i) }
    }

    #[inline]
    fn consumed_idx(rank: usize, slot: usize) -> usize {
        LATE_SLOTS + rank * LATE_SLOTS + slot
    }

    #[inline]
    fn err_idx(rank: usize) -> usize {
        LATE_SLOTS * (1 + LATE_MAX_RANKS) + rank
    }

    /// Next slot (round robin) for step `seq` (>= 1), or `None` when `bytes` does not fit.
    /// Called once per step, by the rank that creates the step's ticket.
    pub(super) fn assign(&self, seq: u64, bytes: usize) -> Option<LateArm> {
        if seq == 0 || bytes == 0 || bytes > self.slot_bytes || !bytes.is_multiple_of(16) {
            return None;
        }
        let mut g = self.assign.lock().ok()?;
        let slot = g.0;
        g.0 = (slot + 1) % LATE_SLOTS;
        let prev = std::mem::replace(&mut g.1[slot], seq);
        Some(LateArm {
            seq,
            slot,
            bytes,
            prev,
        })
    }

    /// Waits (fill thread, no lock held) until every rank consumed the slot's previous use.
    fn wait_free(&self, arm: LateArm) -> Result<()> {
        if arm.prev == 0 {
            return Ok(());
        }
        let deadline = Instant::now() + LATE_TIMEOUT;
        for r in 0..self.tp_size {
            let w = self.word(Self::consumed_idx(r, arm.slot));
            let mut spins = 0u32;
            while w.load(Ordering::Acquire) < arm.prev {
                ensure!(
                    Instant::now() < deadline,
                    "Engram late slot {} not consumed by rank {r} (seq {})",
                    arm.slot,
                    arm.prev
                );
                spins += 1;
                if spins < 256 {
                    std::hint::spin_loop();
                } else {
                    std::thread::sleep(Duration::from_micros(20));
                }
            }
        }
        Ok(())
    }

    /// Fill thread: waits for the slot, lets `fill` write the step's `arm.bytes`, publishes.
    /// A failed wait or fill publishes the error bit (the kernels then copy nothing).
    pub(super) fn fill(
        &self,
        arm: LateArm,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let res = self.wait_free(arm).and_then(|()| {
            // SAFETY: `assign` hands each (slot, seq) to one ticket, whose single fill runs here
            // after every rank's kernel finished reading the slot's previous use.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.slots.ptr().add(arm.slot * self.slot_bytes),
                    arm.bytes,
                )
            };
            fill(dst)
        });
        fence(Ordering::Release);
        let word = if res.is_ok() { arm.seq } else { arm.seq | LATE_ERR_BIT };
        self.word(arm.slot).store(word, Ordering::Release);
        res
    }

    fn wait_args(&self, rank: usize, arm_dev: DeviceMutPtr) -> EngramLateWaitArgs {
        let w = self.words.ptr();
        EngramLateWaitArgs {
            arm: arm_dev,
            ring: self.slots.ptr(),
            slot_bytes: self.slot_bytes as i64,
            num_slots: LATE_SLOTS as i64,
            ready: w.cast::<u64>(),
            consumed: unsafe { w.cast::<u64>().add(Self::consumed_idx(rank, 0)) },
            err: unsafe { w.cast::<u64>().add(Self::err_idx(rank)).cast::<u32>() },
            timeout_ns: LATE_TIMEOUT.as_nanos() as i64,
        }
    }

    /// Takes (and clears) the error code the rank's kernel left: 0 = none.
    pub(super) fn take_err(&self, rank: usize) -> u32 {
        // SAFETY: low half of the rank's aligned error word; the kernel writes it as a u32.
        let w = unsafe { &*self.word(Self::err_idx(rank)).as_ptr().cast::<AtomicU32>() };
        w.swap(0, Ordering::AcqRel)
    }

    #[cfg(test)]
    pub(super) fn ready_word(&self, slot: usize) -> u64 {
        self.word(slot).load(Ordering::Acquire)
    }

    /// Test stand-in for the kernel: reads the published slot and marks it consumed.
    #[cfg(test)]
    pub(super) fn gpu_consume(&self, rank: usize, arm: LateArm) -> Option<Vec<u8>> {
        if self.ready_word(arm.slot) != arm.seq {
            return None;
        }
        let off = arm.slot * self.slot_bytes;
        let out = unsafe { std::slice::from_raw_parts(self.slots.ptr().add(off), arm.bytes) };
        let out = out.to_vec();
        self.word(Self::consumed_idx(rank, arm.slot))
            .store(arm.seq, Ordering::Release);
        Some(out)
    }
}

struct LateChan {
    ring: Arc<LateRing>,
    arm_dev: DeviceBuffer,
    stage: PinnedBuf<i64>,
    done: Vec<Event>,
    used: [bool; ARM_STAGES],
    next: usize,
    last: Option<EngramTicket>,
}

impl LateChan {
    /// Stream-ordered H2D of the arm record; a staging entry is reused only after its copy ran.
    fn write_arm(&mut self, rec: [i64; ARM_WORDS], stream: OnecatStream) -> Result<()> {
        let i = self.next;
        self.next = (i + 1) % ARM_STAGES;
        if self.used[i] {
            self.done[i].sync()?;
        }
        let at = i * ARM_WORDS;
        self.stage.as_mut_slice()[at..at + ARM_WORDS].copy_from_slice(&rec);
        let src = &self.stage.as_slice()[at..at + ARM_WORDS];
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&self.arm_dev), src, stream)?;
        event_record(&self.done[i], stream)?;
        self.used[i] = true;
        Ok(())
    }
}

/// Per-rank state of `ONECAT_DSV41_ENGRAM_LATE=1`, one entry per Engram channel of the stage.
pub(super) struct EngramLateRank {
    rank: usize,
    chans: Vec<LateChan>,
}

impl EngramLateRank {
    /// Reads the flag once; `None` when off (allocates nothing).
    pub(super) fn init(
        sess: &Session,
        rank: usize,
        tp_size: usize,
        hostgap: bool,
        channels: &[EngramChannel],
    ) -> Result<Option<Self>> {
        let on = parse_engram_late(std::env::var(ENV_ENGRAM_LATE).ok().as_deref())?;
        info!(rank, on, "DeepSeek-V4.1 Engram late rows ({ENV_ENGRAM_LATE})");
        if !on {
            return Ok(None);
        }
        ensure!(hostgap, "{ENV_ENGRAM_LATE}=1 needs ONECAT_DSV41_HOSTGAP=1");
        let stream = sess.compute_stream();
        let mut chans = Vec::with_capacity(channels.len());
        for ch in channels {
            chans.push(LateChan {
                ring: ch.host.enable_late(tp_size)?,
                arm_dev: sess.alloc_zeroed(ARM_WORDS * 8, stream)?,
                stage: PinnedBuf::filled(ARM_STAGES * ARM_WORDS, 0i64)?,
                done: (0..ARM_STAGES)
                    .map(|_| Event::new(sess, false))
                    .collect::<Result<_, _>>()?,
                used: [false; ARM_STAGES],
                next: 0,
                last: None,
            });
        }
        Ok(Some(Self { rank, chans }))
    }

    /// Fails on an error a late step left: the kernel's code or the fetch's message.
    pub(super) fn check(&self) -> Result<()> {
        for (i, c) in self.chans.iter().enumerate() {
            if let Some(t) = &c.last
                && let Ok(st) = t.0.lock()
                && let EngramTicketState::Err(msg) = &*st
            {
                bail!("Engram late fetch failed (channel {i}): {msg}");
            }
            match c.ring.take_err(self.rank) {
                0 => {}
                1 => bail!("Engram late rows: fetch error flag (channel {i})"),
                2 => bail!("Engram late rows: GPU wait over {LATE_TIMEOUT:?} (channel {i})"),
                4 => bail!("Engram late rows: graph replayed without an arm record (channel {i})"),
                e => bail!("Engram late rows: bad arm record, code {e} (channel {i})"),
            }
        }
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Engram rows of a graph replay (decode, DSpark verify). Off: `prepare_engram_rows` async,
    /// uploaded by `finish_engram_upload` before the launch (unchanged). On: rows go to the late
    /// ring and each channel gets its arm record; steps too big for a slot arm seq 0 and upload.
    pub(super) fn engram_rows_start(
        &mut self,
        input: &StepInput,
        padded_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(late) = self.engram_late.as_mut() else {
            return self.prepare_engram_rows(input, padded_tokens, true, stream);
        };
        late.check()?;
        for (channel, lc) in self.engram_channels.iter().zip(&mut late.chans) {
            channel.dma_ring.drain_ready()?;
            let (ticket, arm) =
                channel
                    .host
                    .start_fetch(self.rank, self.tp_size, input, padded_tokens, true, true)?;
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            if let Some(a) = arm {
                ensure!(a.bytes <= channel.raw.len(), "Engram late rows exceed channel.raw");
            }
            *pending = arm.is_none().then(|| Arc::clone(&ticket));
            lc.write_arm(arm.map_or([0; ARM_WORDS], LateArm::record), stream)?;
            lc.last = Some(ticket);
        }
        Ok(())
    }

    /// `run_engram`, while a graph is captured with the flag on: the wait + copy into `channel.raw`.
    pub(super) fn engram_late_wait(&self, ch: usize, stream: OnecatStream) -> Result<()> {
        let Some(late) = &self.engram_late else {
            return Ok(());
        };
        if !stream_is_capturing(stream)? {
            return Ok(());
        }
        let lc = &late.chans[ch];
        let args = lc
            .ring
            .wait_args(self.rank, DeviceMutPtr::from_buf(&lc.arm_dev));
        engram_late_wait_copy(
            &args,
            DeviceMutPtr::from_buf(&self.engram_channels[ch].raw),
            stream,
        )
    }

    /// Any prepare of Engram rows first fails on an error a late step left.
    pub(super) fn engram_late_check(&self) -> Result<()> {
        self.engram_late.as_ref().map_or(Ok(()), EngramLateRank::check)
    }
}

#[cfg(test)]
#[path = "engram_late_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "engram_late_gpu_check.rs"]
mod gpu_check;
