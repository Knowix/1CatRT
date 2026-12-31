// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — safe wrappers of the VMM C ABI (runtime.h): fixed virtual ranges whose physical
// 2 MiB chunks can be unmapped and mapped again elsewhere. Addresses inside a range never change, so CUDA graphs
// captured over it stay valid; the caller syncs every stream before an unmap.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex};

use crate::{DeviceBuffer, OnecatError, Result, Session, check, ffi};

/// Mapping granularity of `device_id` (2 MiB on a V100); an error when the device has no VMM.
pub fn vmm_granularity(device_id: i32) -> Result<usize> {
    let mut g = 0usize;
    check(unsafe { ffi::onecat_vmm_granularity(device_id, &mut g) })?;
    Ok(g)
}

/// One physical allocation of `bytes` on a device, mappable into any [`VmmRange`] of that device.
pub struct VmmChunk {
    handle: u64,
    bytes: usize,
}

impl VmmChunk {
    pub fn create(device_id: i32, bytes: usize) -> Result<Self> {
        let mut handle = 0u64;
        check(unsafe { ffi::onecat_vmm_chunk_create(device_id, bytes, &mut handle) })?;
        Ok(Self { handle, bytes })
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for VmmChunk {
    fn drop(&mut self) {
        // The driver frees the memory once the last mapping of it is gone.
        unsafe { ffi::onecat_vmm_chunk_release(self.handle) };
    }
}

/// A reserved virtual address range of one device. Unmap everything mapped in it before dropping it.
pub struct VmmRange {
    va: *mut c_void,
    bytes: usize,
    device_id: i32,
}

// SAFETY: the range is an address and a length; mapping calls go to the driver, which serialises them.
unsafe impl Send for VmmRange {}
unsafe impl Sync for VmmRange {}

impl VmmRange {
    /// Reserves `bytes` (a multiple of [`vmm_granularity`]) of address space; nothing is mapped yet.
    pub fn reserve(device_id: i32, bytes: usize) -> Result<Arc<Self>> {
        let mut va: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_vmm_reserve(device_id, bytes, &mut va) })?;
        Ok(Arc::new(Self {
            va,
            bytes,
            device_id,
        }))
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn base_u64(&self) -> u64 {
        self.va as u64
    }

    fn at(&self, offset: usize, len: usize) -> Result<*mut c_void> {
        if offset.checked_add(len).is_none_or(|end| end > self.bytes) || len == 0 {
            return Err(OnecatError::InvalidArg(format!(
                "vmm: {len} bytes at {offset} outside a range of {}",
                self.bytes
            )));
        }
        Ok(self.va.cast::<u8>().wrapping_add(offset).cast())
    }

    /// Maps `chunk` at `offset` (read/write for this device only).
    pub fn map(&self, offset: usize, chunk: &VmmChunk) -> Result<()> {
        let va = self.at(offset, chunk.bytes)?;
        check(unsafe { ffi::onecat_vmm_map(self.device_id, va, chunk.bytes, chunk.handle) })
    }

    /// Unmaps `[offset, offset + len)`; every byte of it must be mapped.
    pub fn unmap(&self, offset: usize, len: usize) -> Result<()> {
        let va = self.at(offset, len)?;
        check(unsafe { ffi::onecat_vmm_unmap(va, len) })
    }
}

impl Drop for VmmRange {
    fn drop(&mut self) {
        unsafe { ffi::onecat_vmm_unreserve(self.va, self.bytes) };
    }
}

impl DeviceBuffer {
    /// `nbytes` of `range` from `offset` on, used like a buffer of its own; frees nothing (the range and the
    /// chunks behind it belong to their owner) and is not counted in the live bytes.
    pub fn vmm_view(
        sess: &Session,
        range: &Arc<VmmRange>,
        offset: usize,
        nbytes: usize,
    ) -> Result<Self> {
        let ptr = range.at(offset, nbytes)?;
        Ok(Self {
            sess_raw: sess.raw(),
            ptr,
            nbytes,
            device_id: range.device_id,
            parent: None,
            vmm: Some(VmmHold::View(Arc::clone(range))),
        })
    }
}

/// What a [`DeviceBuffer`] inside a [`VmmRange`] holds: the range, or a lease from a [`SubAlloc`].
pub enum VmmHold {
    View(Arc<VmmRange>),
    Sub(SubLease),
}

/// Sub-allocation alignment (`ONECW_TENSOR_ALIGN`, the same as the best-fit VRAM pool).
pub const SUB_ALIGN: usize = 256;

/// Best-fit allocator over `[0, size)` with neighbour coalescing; pure bookkeeping, no device memory.
#[derive(Debug)]
pub struct BestFit {
    size: usize,
    free: BTreeMap<usize, usize>,
    used: usize,
    high: usize,
}

impl BestFit {
    pub fn new(size: usize) -> Self {
        let mut free = BTreeMap::new();
        if size > 0 {
            free.insert(0, size);
        }
        Self {
            size,
            free,
            used: 0,
            high: 0,
        }
    }

    /// Bytes `n` takes (rounded up to [`SUB_ALIGN`]); `None` on overflow.
    pub fn rounded(n: usize) -> Option<usize> {
        n.checked_add(SUB_ALIGN - 1).map(|v| v & !(SUB_ALIGN - 1))
    }

    /// Offset of `n` bytes in the smallest free run that holds them; `None` when none does.
    pub fn alloc(&mut self, n: usize) -> Option<usize> {
        let n = Self::rounded(n.max(1))?;
        let (&off, &len) = self
            .free
            .iter()
            .filter(|(_, len)| **len >= n)
            .min_by_key(|(off, len)| (**len, **off))?;
        self.free.remove(&off);
        if len > n {
            self.free.insert(off + n, len - n);
        }
        self.used += n;
        self.high = self.high.max(off + n);
        Some(off)
    }

    /// Gives `[off, off + rounded(n))` back and joins it with free neighbours.
    pub fn free(&mut self, off: usize, n: usize) {
        let Some(r) = Self::rounded(n.max(1)) else {
            return;
        };
        debug_assert!(off + r <= self.size, "BestFit::free outside the range");
        self.used = self.used.saturating_sub(r);
        let (mut start, mut len) = (off, r);
        if let Some((&p, &plen)) = self.free.range(..off).next_back()
            && p + plen == off
        {
            self.free.remove(&p);
            start = p;
            len += plen;
        }
        if let Some(nlen) = self.free.remove(&(off + r)) {
            len += nlen;
        }
        self.free.insert(start, len);
    }

    pub fn used(&self) -> usize {
        self.used
    }

    /// End of the highest byte ever handed out: what a copy of everything live must cover.
    pub fn high_water(&self) -> usize {
        self.high
    }

    pub fn size(&self) -> usize {
        self.size
    }

    /// Free runs as `(offset, len)` in address order (tests).
    pub fn free_runs(&self) -> Vec<(usize, usize)> {
        self.free.iter().map(|(&o, &l)| (o, l)).collect()
    }
}

/// `[base, base + size)` of a [`VmmRange`] handed out as [`DeviceBuffer`]s (best fit, [`SUB_ALIGN`]).
pub struct SubAlloc {
    range: Arc<VmmRange>,
    base: usize,
    fit: Mutex<BestFit>,
    spilled: std::sync::atomic::AtomicUsize,
}

impl SubAlloc {
    pub fn new(range: &Arc<VmmRange>, base: usize, size: usize) -> Result<Arc<Self>> {
        range.at(base, size)?;
        Ok(Arc::new(Self {
            range: Arc::clone(range),
            base,
            fit: Mutex::new(BestFit::new(size)),
            spilled: std::sync::atomic::AtomicUsize::new(0),
        }))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BestFit> {
        self.fit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Live bytes handed out (rounded).
    pub fn used(&self) -> usize {
        self.lock().used()
    }

    /// Bytes from `base` that hold every live buffer.
    pub fn high_water(&self) -> usize {
        self.lock().high_water()
    }

    /// Bytes of redirected requests that did not fit and went to ordinary VRAM instead.
    pub fn spilled(&self) -> usize {
        self.spilled.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn take(self: &Arc<Self>, sess: &Session, nbytes: usize) -> Result<Option<DeviceBuffer>> {
        let Some(off) = self.lock().alloc(nbytes) else {
            self.spilled
                .fetch_add(nbytes, std::sync::atomic::Ordering::Relaxed);
            return Ok(None);
        };
        let ptr = self.range.at(self.base + off, nbytes)?;
        Ok(Some(DeviceBuffer {
            sess_raw: sess.raw(),
            ptr,
            nbytes,
            device_id: self.range.device_id,
            parent: None,
            vmm: Some(VmmHold::Sub(SubLease {
                sub: Arc::clone(self),
                offset: off,
                len: nbytes,
            })),
        }))
    }
}

/// One live sub-allocation; gives its bytes back on drop.
pub struct SubLease {
    sub: Arc<SubAlloc>,
    offset: usize,
    len: usize,
}

impl Drop for SubLease {
    fn drop(&mut self) {
        self.sub.lock().free(self.offset, self.len);
    }
}

thread_local! {
    static REDIRECT: RefCell<Option<Arc<SubAlloc>>> = const { RefCell::new(None) };
}

/// Runs `f` with every [`DeviceBuffer::alloc`] of this thread taken from `sub` (a request that does not fit
/// falls back to ordinary VRAM and counts in [`SubAlloc::spilled`]). Nested calls are refused.
pub fn with_alloc_redirect<R>(sub: &Arc<SubAlloc>, f: impl FnOnce() -> R) -> Result<R> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            REDIRECT.with(|r| r.borrow_mut().take());
        }
    }
    REDIRECT.with(|r| {
        let mut r = r.borrow_mut();
        if r.is_some() {
            return Err(OnecatError::InvalidArg(
                "vmm: allocation redirect already set on this thread".into(),
            ));
        }
        *r = Some(Arc::clone(sub));
        Ok(())
    })?;
    let _reset = Reset;
    Ok(f())
}

/// Runs `f` with this thread's redirect (if any) paused: its allocations take ordinary VRAM. For load
/// temporaries that are freed again: in the region their holes would split the room the kept buffers need.
pub fn without_alloc_redirect<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(Option<Arc<SubAlloc>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let sub = self.0.take();
            REDIRECT.with(|r| *r.borrow_mut() = sub);
        }
    }
    let _restore = Restore(REDIRECT.with(|r| r.borrow_mut().take()));
    f()
}

/// Whether this thread's allocations go to a region now.
pub fn alloc_redirect_active() -> bool {
    REDIRECT.with(|r| r.borrow().is_some())
}

/// The redirected buffer for `nbytes`, or `None` (no redirect on this thread, or it did not fit).
pub(crate) fn redirect_alloc(sess: &Session, nbytes: usize) -> Result<Option<DeviceBuffer>> {
    let Some(sub) = REDIRECT.with(|r| r.borrow().clone()) else {
        return Ok(None);
    };
    if sub.range.device_id != sess.device_id() {
        return Ok(None);
    }
    sub.take(sess, nbytes)
}

#[cfg(test)]
mod tests {
    use super::BestFit;

    #[test]
    fn a_device_without_vmm_is_refused() {
        // Risk 12: the stub library answers like a driver without VMM; the load stops with an error.
        if std::env::var_os("ONECAT_SM70_LIB_DIR")
            .is_some_and(|d| d.to_string_lossy().contains("stub"))
        {
            assert!(super::vmm_granularity(0).is_err());
        }
    }

    #[test]
    fn best_fit_coalesces_and_reuses_holes() {
        let mut b = BestFit::new(4096);
        let a = b.alloc(100).unwrap();
        let c = b.alloc(300).unwrap();
        let d = b.alloc(256).unwrap();
        assert_eq!((a, c, d), (0, 256, 768));
        assert_eq!(b.used(), 1024);
        b.free(c, 300);
        // The 512-byte hole is the best fit for 400 bytes, not the 3 KiB tail.
        assert_eq!(b.alloc(400), Some(256));
        b.free(256, 400);
        b.free(a, 100);
        b.free(d, 256);
        assert_eq!(b.free_runs(), vec![(0, 4096)]);
        assert_eq!(b.used(), 0);
        assert_eq!(b.high_water(), 1024);
        assert_eq!(b.alloc(4097), None);
    }

    #[test]
    fn best_fit_random_never_overlaps() {
        let mut b = BestFit::new(1 << 20);
        let mut live: Vec<(usize, usize)> = Vec::new();
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        for _ in 0..20_000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if x.is_multiple_of(3) && !live.is_empty() {
                let (o, n) = live.swap_remove((x as usize / 3) % live.len());
                b.free(o, n);
            } else {
                let n = 1 + (x as usize >> 8) % 40_000;
                if let Some(o) = b.alloc(n) {
                    let r = BestFit::rounded(n).unwrap();
                    assert_eq!(o % super::SUB_ALIGN, 0);
                    assert!(o + r <= 1 << 20);
                    // The host image of `[0, high_water)` covers every live buffer (risk 5).
                    assert!(o + r <= b.high_water());
                    for &(lo, ln) in &live {
                        let lr = BestFit::rounded(ln).unwrap();
                        assert!(o + r <= lo || lo + lr <= o, "overlap");
                    }
                    live.push((o, n));
                }
            }
            let sum: usize = live
                .iter()
                .map(|&(_, n)| BestFit::rounded(n).unwrap())
                .sum();
            assert_eq!(sum, b.used());
        }
        for (o, n) in live.drain(..) {
            b.free(o, n);
        }
        assert_eq!(b.free_runs(), vec![(0, 1 << 20)]);
    }
}
