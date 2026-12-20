// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — host-mapped memory and the Engram late-row wait + copy kernel.

use std::ffi::c_void;
use std::ptr::NonNull;

use anyhow::{Result, ensure};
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
