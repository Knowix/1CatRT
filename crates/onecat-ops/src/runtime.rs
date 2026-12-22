// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — Safe runtime handles, device probing, ABI checks & backend capability query.

//! Safe runtime handles, device probing, ABI version checks, backend identity queries,
//! and stream synchronization re-exported from `onecat-sys` so upper crates never depend
//! directly on `onecat-sys`.

pub use onecat_sys::vmm::{
    SubAlloc, VmmChunk, VmmRange, alloc_redirect_active, vmm_granularity, with_alloc_redirect,
    without_alloc_redirect,
};
pub use onecat_sys::{
    AbortCoord, BackendInfo, Comm, DeviceBuffer, DeviceInfo, Event, GraphCache, ONECAT_ABI_VERSION,
    OnecatBackendCaps, OnecatBackendInfo, OnecatError, OnecatSmPartitionInfo, OnecatVramPoolStats,
    PinnedRing, Session, SmPartition, SmPartitionSupport, Stream, Tracer, VramPool, abi_version,
    device_count, device_query, last_error_message, live_device_buffer_bytes,
    peak_device_buffer_bytes, probe_all_devices, reset_peak_device_buffer_bytes, stream_sync,
    stream_wait_event, verify_abi_version,
};

/// Query the loaded native backend library's architecture range and capability bitmask.
#[inline]
pub fn query_backend_info() -> onecat_sys::Result<BackendInfo> {
    onecat_sys::query_backend_info()
}
