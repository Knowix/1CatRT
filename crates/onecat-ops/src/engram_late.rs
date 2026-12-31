// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — host-mapped memory, the late-row slot ring and its wait + copy kernel.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering, fence};
use std::time::{Duration, Instant};

use anyhow::{Result, bail, ensure};
use onecat_sys::ffi::OnecatStream;
use onecat_sys::{check, ffi};

use crate::mem::DeviceMutPtr;

/// Pinned host memory mapped into every device (`cudaHostAllocMapped | cudaHostAllocPortable`),
/// zeroed at allocation. The host writes through `host_ptr`, kernels read through `dev_ptr`.
pub struct HostMapped {
    host: NonNull<u8>,
    dev: NonNull<u8>,
    bytes: usize,
}

// SAFETY: plain pinned bytes owned by this value; access ordering is the users' protocol
// (atomics on the host side, volatile / fenced accesses on the device side).
unsafe impl Send for HostMapped {}
unsafe impl Sync for HostMapped {}

impl HostMapped {
    /// Needs unified addressing (host and device pointers equal), so one allocation serves
    /// every device of the process.
    pub fn new(bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "HostMapped::new: zero bytes");
        let mut h: *mut c_void = std::ptr::null_mut();
        let mut d: *mut c_void = std::ptr::null_mut();
        check(unsafe { ffi::onecat_host_mapped_alloc(bytes, &mut h, &mut d) })?;
        let host = NonNull::new(h.cast::<u8>()).ok_or_else(|| anyhow::anyhow!("null host map"))?;
        let Some(dev) = NonNull::new(d.cast::<u8>()) else {
            unsafe { ffi::onecat_host_mapped_free(h) };
            anyhow::bail!("null device pointer for host-mapped memory");
        };
        let out = Self { host, dev, bytes };
        ensure!(
            out.host == out.dev,
            "host-mapped memory without unified addressing ({:p} vs {:p})",
            out.host,
            out.dev
        );
        Ok(out)
    }

    /// A mapped copy of `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let m = Self::new(bytes.len())?;
        // SAFETY: a fresh allocation of exactly this length; no kernel reads it yet.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), m.host_ptr(), bytes.len()) };
        Ok(m)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    #[inline]
    pub fn host_ptr(&self) -> *mut u8 {
        self.host.as_ptr()
    }

    #[inline]
    pub fn dev_ptr(&self) -> *mut u8 {
        self.dev.as_ptr()
    }
}

impl Drop for HostMapped {
    fn drop(&mut self) {
        unsafe { ffi::onecat_host_mapped_free(self.host.as_ptr().cast::<c_void>()) };
    }
}

/// Device pointers of one Engram late-row wait + copy (see `onecat_engram_late_wait_copy`).
#[derive(Clone, Copy, Debug)]
pub struct EngramLateWaitArgs {
    /// Device `[seq, slot, bytes, 0]` i64 record, written by the host before each launch; the
    /// kernel sets seq to -1 after use.
    pub arm: DeviceMutPtr,
    /// Device view of the host-mapped slot ring.
    pub ring: *const u8,
    pub slot_bytes: i64,
    pub num_slots: i64,
    /// Device views of the host-mapped `ready[slots]` and this rank's `consumed[slots]` words.
    pub ready: *const u64,
    pub consumed: *mut u64,
    /// Device view of this rank's host-mapped error word.
    pub err: *mut u32,
    pub timeout_ns: i64,
}

/// One block: waits for `ready[slot] == seq`, copies the slot into `dst`, marks it consumed.
#[inline]
pub fn engram_late_wait_copy(
    a: &EngramLateWaitArgs,
    dst: DeviceMutPtr,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_engram_late_wait_copy(
            a.arm.as_typed_mut_ptr::<i64>(),
            a.ring,
            a.slot_bytes,
            a.num_slots,
            a.ready,
            a.consumed,
            a.err,
            dst.as_mut_ptr().cast::<u8>(),
            a.timeout_ns,
            stream,
        )
    })?;
    Ok(())
}

/// True while `stream` is being captured into a CUDA graph.
#[inline]
pub fn stream_is_capturing(stream: OnecatStream) -> Result<bool> {
    let mut out = 0i32;
    check(unsafe { ffi::onecat_stream_is_capturing(stream, &mut out) })?;
    Ok(out != 0)
}

/// Error bit of a ring `ready` word: the host fill of that seq failed.
pub const LATE_ERR_BIT: u64 = 1 << 63;
/// Most ranks one ring serves (one `consumed` row and one error word each).
pub const LATE_MAX_RANKS: usize = 8;
/// Words of one arm record: `[seq, slot, bytes, 0]` (i64).
pub const LATE_ARM_WORDS: usize = 4;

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
pub struct LateArm {
    pub seq: u64,
    pub slot: usize,
    pub bytes: usize,
    pub prev: u64,
}

impl LateArm {
    /// The device arm record of this use.
    #[inline]
    pub fn record(self) -> [i64; LATE_ARM_WORDS] {
        [self.seq as i64, self.slot as i64, self.bytes as i64, 0]
    }
}

/// Host-mapped slot ring shared by the TP ranks of one producer. Words (u64): `ready[S]`, then
/// `consumed[LATE_MAX_RANKS][S]`, then `err[LATE_MAX_RANKS]` (the kernel writes the low 32 bits).
/// Protocol: `assign` (one caller per seq) -> `fill` (waits until every rank consumed the slot's
/// previous use, writes, publishes `ready[slot] = seq`) -> each rank's kernel waits for it, copies,
/// writes `consumed[rank][slot] = seq`.
pub struct LateRing {
    slots: LateMem,
    words: LateMem,
    slot_bytes: usize,
    num_slots: usize,
    tp_size: usize,
    timeout: Duration,
    assign: Mutex<(usize, Vec<u64>)>,
}

impl LateRing {
    /// `mapped = false`: heap memory, for CPU tests only (no device can read it).
    pub fn new(
        slot_bytes: usize,
        num_slots: usize,
        tp_size: usize,
        timeout: Duration,
        mapped: bool,
    ) -> Result<Self> {
        ensure!(
            (1..=LATE_MAX_RANKS).contains(&tp_size) && num_slots > 0,
            "late ring: tp_size {tp_size}, slots {num_slots}"
        );
        let slot_bytes = slot_bytes.next_multiple_of(16);
        let words = num_slots * (1 + LATE_MAX_RANKS) + LATE_MAX_RANKS;
        Ok(Self {
            slots: LateMem::new(num_slots * slot_bytes, mapped)?,
            words: LateMem::new(words * 8, mapped)?,
            slot_bytes,
            num_slots,
            tp_size,
            timeout,
            assign: Mutex::new((0, vec![0; num_slots])),
        })
    }

    #[inline]
    pub fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    #[inline]
    fn word(&self, i: usize) -> &AtomicU64 {
        assert!(i < self.num_slots * (1 + LATE_MAX_RANKS) + LATE_MAX_RANKS);
        // SAFETY: in bounds (checked), 8-byte aligned (page-aligned base), lives as long as `self`.
        unsafe { &*self.words.ptr().cast::<AtomicU64>().add(i) }
    }

    #[inline]
    fn consumed_idx(&self, rank: usize, slot: usize) -> usize {
        self.num_slots * (1 + rank) + slot
    }

    #[inline]
    fn err_idx(&self, rank: usize) -> usize {
        self.num_slots * (1 + LATE_MAX_RANKS) + rank
    }

    /// Next slot (round robin) for `seq` (>= 1), or `None` when `bytes` does not fit or is not
    /// a multiple of 16. Called once per seq, by the rank that creates the step's fetch.
    pub fn assign(&self, seq: u64, bytes: usize) -> Option<LateArm> {
        if seq == 0 || bytes == 0 || bytes > self.slot_bytes || !bytes.is_multiple_of(16) {
            return None;
        }
        let mut g = self.assign.lock().ok()?;
        let slot = g.0;
        g.0 = (slot + 1) % self.num_slots;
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
        let deadline = Instant::now() + self.timeout;
        for r in 0..self.tp_size {
            let w = self.word(self.consumed_idx(r, arm.slot));
            let mut spins = 0u32;
            while w.load(Ordering::Acquire) < arm.prev {
                if Instant::now() >= deadline {
                    bail!(
                        "late slot {} not consumed by rank {r} (seq {})",
                        arm.slot,
                        arm.prev
                    );
                }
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

    /// Fill thread: waits for the slot, lets `fill` write the `arm.bytes` of the step, publishes.
    /// A failed wait or fill publishes the error bit (the kernels then copy nothing).
    pub fn fill(&self, arm: LateArm, fill: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        ensure!(
            arm.slot < self.num_slots && arm.bytes <= self.slot_bytes,
            "late arm out of range: {arm:?}"
        );
        let res = self.wait_free(arm).and_then(|()| {
            // SAFETY: in bounds (checked above); `assign` hands each (slot, seq) to one fetch,
            // whose single fill runs here after every rank's kernel finished reading the slot's
            // previous use.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    self.slots.ptr().add(arm.slot * self.slot_bytes),
                    arm.bytes,
                )
            };
            fill(dst)
        });
        fence(Ordering::Release);
        let word = if res.is_ok() {
            arm.seq
        } else {
            arm.seq | LATE_ERR_BIT
        };
        self.word(arm.slot).store(word, Ordering::Release);
        res
    }

    /// Kernel arguments of `rank` (`arm_dev`: its device arm record).
    pub fn wait_args(
        &self,
        rank: usize,
        arm_dev: DeviceMutPtr,
        timeout_ns: i64,
    ) -> EngramLateWaitArgs {
        let w = self.words.ptr().cast::<u64>();
        EngramLateWaitArgs {
            arm: arm_dev,
            ring: self.slots.ptr(),
            slot_bytes: self.slot_bytes as i64,
            num_slots: self.num_slots as i64,
            ready: w,
            consumed: w.wrapping_add(self.consumed_idx(rank, 0)),
            err: w.wrapping_add(self.err_idx(rank)).cast::<u32>(),
            timeout_ns,
        }
    }

    /// Takes (and clears) the error code `rank`'s kernel left: 0 = none.
    pub fn take_err(&self, rank: usize) -> u32 {
        let w = self.word(self.err_idx(rank));
        // SAFETY: the low half of an aligned, live u64 word; the kernel writes it as a u32.
        let lo = unsafe { &*w.as_ptr().cast::<AtomicU32>() };
        lo.swap(0, Ordering::AcqRel)
    }

    /// The `ready` word of `slot`.
    pub fn ready_word(&self, slot: usize) -> u64 {
        self.word(slot).load(Ordering::Acquire)
    }

    /// Host stand-in for `rank`'s kernel (CPU tests): the slot bytes once `ready == seq`, and
    /// `consumed[rank][slot] = seq`; `None` before that or on an error.
    pub fn host_consume(&self, rank: usize, arm: LateArm) -> Option<Vec<u8>> {
        if arm.slot >= self.num_slots || arm.bytes > self.slot_bytes {
            return None;
        }
        if self.ready_word(arm.slot) != arm.seq {
            return None;
        }
        // SAFETY: in bounds (checked); the slot is published and not refilled before this
        // rank's consumed word moves past `arm.seq` (written below).
        let out = unsafe {
            std::slice::from_raw_parts(self.slots.ptr().add(arm.slot * self.slot_bytes), arm.bytes)
        }
        .to_vec();
        self.word(self.consumed_idx(rank, arm.slot))
            .store(arm.seq, Ordering::Release);
        Some(out)
    }
}

#[cfg(test)]
#[path = "engram_late_tests.rs"]
mod tests;
