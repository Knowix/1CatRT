// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Safe wrappers for NVLink P2P, DirectPush, P2P-LL, and NCCL collectives.

use std::ffi::c_void;
use std::ptr;

use anyhow::Result;
use onecat_sys::ffi::{
    ONECAT_NCCL_ID_BYTES, OnecatCommRmsNormDesc, OnecatDtype, OnecatP2pArConvRmsNormDesc,
    OnecatStatus, OnecatStream,
};
use onecat_sys::{Comm, check, ffi};

use crate::mem::{DeviceMutPtr, DevicePtr};

pub use onecat_sys::ffi::{OnecatCommMoeRouteSumRmsNormDesc, OnecatCommWideResDesc};

// ============================================================================
// DirectPushMailbox (NVLink 1-stage DirectPush mailbox metadata)
// ============================================================================

/// Safe `Send + Sync` descriptor for NVLink DirectPush peer mailbox pointers.
#[derive(Copy, Clone, Debug)]
pub struct DirectPushMailbox {
    pub slot0: [DeviceMutPtr; 3],
    pub slot1: [DeviceMutPtr; 3],
    pub push_gen: DevicePtr,
    pub world_size: i32,
    pub rank: i32,
    pub max_elems: i64,
}

impl DirectPushMailbox {
    /// Queries NVLink DirectPush mailbox pointers; returns `None` if unavailable on this `Comm`.
    pub fn query(comm: &Comm) -> Option<Self> {
        let mut slot0 = [ptr::null_mut(); 3];
        let mut slot1 = [ptr::null_mut(); 3];
        let mut push_gen: *mut u32 = ptr::null_mut();
        let mut world_size: i32 = 0;
        let mut rank: i32 = 0;
        let mut max_elems: i64 = 0;
        let st = unsafe {
            ffi::onecat_comm_get_direct_push_mailbox(
                comm.raw(),
                slot0.as_mut_ptr(),
                slot1.as_mut_ptr(),
                &mut push_gen,
                &mut world_size,
                &mut rank,
                &mut max_elems,
            )
        };
        if st == OnecatStatus::ONECAT_OK && !push_gen.is_null() {
            Some(Self {
                slot0: [
                    DeviceMutPtr::from_raw(slot0[0]),
                    DeviceMutPtr::from_raw(slot0[1]),
                    DeviceMutPtr::from_raw(slot0[2]),
                ],
                slot1: [
                    DeviceMutPtr::from_raw(slot1[0]),
                    DeviceMutPtr::from_raw(slot1[1]),
                    DeviceMutPtr::from_raw(slot1[2]),
                ],
                push_gen: DevicePtr::from_typed(push_gen as *const u32),
                world_size,
                rank,
                max_elems,
            })
        } else {
            None
        }
    }
}

/// Queries NVLink DirectPush mailbox pointers, returning a `Result` error if unsupported.
pub fn get_direct_push_mailbox(comm: &Comm) -> Result<DirectPushMailbox> {
    let mut slot0 = [ptr::null_mut(); 3];
    let mut slot1 = [ptr::null_mut(); 3];
    let mut push_gen: *mut u32 = ptr::null_mut();
    let mut world_size: i32 = 0;
    let mut rank: i32 = 0;
    let mut max_elems: i64 = 0;
    check(unsafe {
        ffi::onecat_comm_get_direct_push_mailbox(
            comm.raw(),
            slot0.as_mut_ptr(),
            slot1.as_mut_ptr(),
            &mut push_gen,
            &mut world_size,
            &mut rank,
            &mut max_elems,
        )
    })?;
    Ok(DirectPushMailbox {
        slot0: [
            DeviceMutPtr::from_raw(slot0[0]),
            DeviceMutPtr::from_raw(slot0[1]),
            DeviceMutPtr::from_raw(slot0[2]),
        ],
        slot1: [
            DeviceMutPtr::from_raw(slot1[0]),
            DeviceMutPtr::from_raw(slot1[1]),
            DeviceMutPtr::from_raw(slot1[2]),
        ],
        push_gen: DevicePtr::from_typed(push_gen as *const u32),
        world_size,
        rank,
        max_elems,
    })
}

// ============================================================================
// P2pLlHandle (RAII Low-Latency NVLink P2P Handle)
// ============================================================================

/// RAII handle for SM70 low-latency NVLink P2P fused collectives (`onecat_p2p_ll_*`).
pub struct P2pLlHandle {
    raw: *mut c_void,
}

unsafe impl Send for P2pLlHandle {}
unsafe impl Sync for P2pLlHandle {}

impl P2pLlHandle {
    pub fn init(comm: &Comm) -> Result<Self> {
        let mut raw: *mut c_void = ptr::null_mut();
        check(unsafe { ffi::onecat_p2p_ll_init(comm.raw(), &mut raw) })?;
        Ok(Self { raw })
    }

    #[inline]
    pub fn is_valid(&self) -> bool {
        !self.raw.is_null()
    }

    #[inline]
    pub fn raw(&self) -> *mut c_void {
        self.raw
    }

    #[inline]
    pub(crate) fn as_raw(&self) -> *mut c_void {
        self.raw
    }

    pub fn get_bufs(&self, out_bufs: DeviceMutPtr) -> Result<()> {
        check(unsafe { ffi::onecat_p2p_ll_get_bufs(self.raw, out_bufs.as_mut_ptr()) })?;
        Ok(())
    }
}

impl Drop for P2pLlHandle {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe { ffi::onecat_p2p_ll_release(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

// ============================================================================
// Standard Collectives & P2P Send/Recv
// ============================================================================

pub fn get_nccl_unique_id() -> Result<[u8; ONECAT_NCCL_ID_BYTES]> {
    let mut id = [0u8; ONECAT_NCCL_ID_BYTES];
    check(unsafe { ffi::onecat_comm_get_nccl_unique_id(id.as_mut_ptr()) })?;
    Ok(id)
}

/// Fails when the switch-aware pair-first TP4 all_gather / all_to_all has
/// aborted on any rank (a bounded spin timed out). From then on its outputs are
/// 0xFF bytes, so the caller must fail the step. Reads one pinned host word;
/// `Ok` when the path is off or there is no communicator.
pub fn hier_gather_check(comm: Option<&Comm>) -> Result<()> {
    if let Some(c) = comm {
        let (mode, _, aborted) = c.hier_gather_status()?;
        if mode != 0 && aborted {
            anyhow::bail!(
                "hierarchical TP4 gather aborted (spin timeout on a peer GPU); \
                 outputs since then are invalid, restart the engine"
            );
        }
    }
    Ok(())
}

/// Fails when the switch-aware hierarchical TP4 all-reduce has aborted on any
/// rank (a bounded spin timed out). From then on its outputs are NaN, so the
/// caller must fail the step. Reads one pinned host word; `Ok` when the path is
/// off or there is no communicator.
pub fn hier_check(comm: Option<&Comm>) -> Result<()> {
    if let Some(c) = comm {
        let (mode, _, _, aborted) = c.hier_status()?;
        if mode != 0 && aborted {
            anyhow::bail!(
                "hierarchical TP4 all-reduce aborted (spin timeout on a peer GPU); \
                 outputs since then are invalid, restart the engine"
            );
        }
    }
    Ok(())
}

/// Logs one stderr line with the pair-first gather state of this rank (`when` =
/// "start" / "alive" / "end"); silent when the path is off or there is no comm.
pub fn hier_gather_log(comm: Option<&Comm>, rank: usize, when: &str) {
    let Some(c) = comm else { return };
    match c.hier_gather_status() {
        Ok((0, ..)) => {}
        Ok((mode, pos, aborted)) => eprintln!(
            "[1cat-comm] hier_gather_status {when} rank={rank} mode={} position={pos} aborted={}",
            if mode == 1 { "host" } else { "p2p" },
            u8::from(aborted)
        ),
        Err(e) => eprintln!("[1cat-comm] hier_gather_status {when} rank={rank} query failed: {e}"),
    }
}

/// At most one "alive" hier_gather_status line per 30 s (checked when a worker
/// command arrives), so a run killed before its "end" line still shows the
/// abort word close to its end.
pub fn hier_gather_heartbeat(comm: Option<&Comm>, rank: usize, last: &mut std::time::Instant) {
    if last.elapsed() >= std::time::Duration::from_secs(30) {
        *last = std::time::Instant::now();
        hier_gather_log(comm, rank, "alive");
    }
}

/// Fails when the pipelined pair-first TP4 prefill collectives have aborted on
/// any rank (a bounded spin timed out). From then on their outputs are 0xFF
/// bytes, so the caller must fail the step. Reads one pinned host word; `Ok`
/// when the path is off or there is no communicator.
pub fn prefill_comm_check(comm: Option<&Comm>) -> Result<()> {
    if let Some(c) = comm {
        let (mode, _, aborted) = c.prefill_comm_status()?;
        if mode != 0 && aborted {
            anyhow::bail!(
                "prefill bulk comm aborted (spin timeout on a peer GPU); \
                 outputs since then are invalid, restart the engine"
            );
        }
    }
    Ok(())
}

/// Logs one stderr line with the prefill bulk comm state of this rank (`when` =
/// "start" / "alive" / "end"); silent when the path is off or there is no comm.
pub fn prefill_comm_log(comm: Option<&Comm>, rank: usize, when: &str) {
    let Some(c) = comm else { return };
    match c.prefill_comm_status() {
        Ok((0, ..)) => {}
        Ok((mode, piece, aborted)) => eprintln!(
            "[1cat-comm] prefill_comm_status {when} rank={rank} mode={} piece={piece} aborted={}",
            if mode == 1 { "host" } else { "pair" },
            u8::from(aborted)
        ),
        Err(e) => eprintln!("[1cat-comm] prefill_comm_status {when} rank={rank} query failed: {e}"),
    }
}

/// At most one "alive" prefill_comm_status line per 30 s (checked when a worker
/// command arrives), so a run killed before its "end" line still shows the abort
/// word close to its end.
pub fn prefill_comm_heartbeat(comm: Option<&Comm>, rank: usize, last: &mut std::time::Instant) {
    if last.elapsed() >= std::time::Duration::from_secs(30) {
        *last = std::time::Instant::now();
        prefill_comm_log(comm, rank, "alive");
    }
}

/// Logs one stderr line with the hierarchical TP4 all-reduce state of this
/// rank (`when` = "start" / "end"); silent when the path is off or there is no
/// comm. A/B runs read the "end" line for `aborted=0`.
pub fn hier_log(comm: Option<&Comm>, rank: usize, when: &str) {
    let Some(c) = comm else { return };
    match c.hier_status() {
        Ok((0, ..)) => {}
        Ok((mode, exact, pos, aborted)) => eprintln!(
            "[1cat-comm] hier_status {when} rank={rank} mode={} exact={} position={pos} aborted={}",
            if mode == 1 { "host" } else { "p2p" },
            u8::from(exact),
            u8::from(aborted)
        ),
        Err(e) => eprintln!("[1cat-comm] hier_status {when} rank={rank} query failed: {e}"),
    }
}

/// At most one "alive" hier_status line per 30 s (checked when a worker command
/// arrives), so a run whose server is killed before the "end" line still shows
/// the abort word close to its end.
pub fn hier_heartbeat(comm: Option<&Comm>, rank: usize, last: &mut std::time::Instant) {
    if last.elapsed() >= std::time::Duration::from_secs(30) {
        *last = std::time::Instant::now();
        hier_log(comm, rank, "alive");
    }
}

#[inline]
pub fn all_reduce(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_reduce(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

/// `recv` = sum over the ranks of (`send_fp32` + `add_fp16`) in one call (see
/// `onecat_comm_hier_all_reduce_add_fp32`). `Ok(false)` = not taken (`ONECAT_HIER_TP4_F32PACK`
/// off or call not eligible, nothing launched): the caller keeps the add and [`all_reduce`].
#[inline]
pub fn hier_all_reduce_add_fp32(
    comm: &Comm,
    send_fp32: DevicePtr,
    add_fp16: DevicePtr,
    recv_fp32: DeviceMutPtr,
    count: usize,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe {
        ffi::onecat_comm_hier_all_reduce_add_fp32(
            comm.raw(),
            send_fp32.as_typed_ptr::<f32>(),
            add_fp16.as_ptr(),
            recv_fp32.as_typed_mut_ptr::<f32>(),
            count,
            stream,
        )
    };
    if st == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}

#[inline]
pub fn broadcast(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    root_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_broadcast(comm.raw(), buf.as_mut_ptr(), nbytes, root_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_gather(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    send_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_gather(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            send_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn all_to_all(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    slice_count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_to_all(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            slice_count,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

/// A sum [`host_reduce_begin`] started and nobody waits for yet.
#[derive(Debug)]
#[must_use = "the stream must wait for the sum (host_reduce_finish)"]
pub struct OpenReduce(i32);

/// Starts the all-reduce of `count` values (a multiple of 8) on the copy engines, after the work already on `stream`. At
/// most two may be open. The caller touches neither buffer before [`host_reduce_finish`] (see `onecat/comm.h`).
pub fn host_reduce_begin(
    comm: &Comm,
    send: DevicePtr,
    recv: DeviceMutPtr,
    count: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<OpenReduce> {
    let mut slot = 0i32;
    check(unsafe {
        ffi::onecat_comm_host_reduce_begin(
            comm.raw(),
            send.as_ptr(),
            recv.as_mut_ptr(),
            count,
            dtype,
            stream,
            &mut slot,
        )
    })?;
    Ok(OpenReduce(slot))
}

/// Makes `stream` wait for the sum [`host_reduce_begin`] started.
pub fn host_reduce_finish(comm: &Comm, open: OpenReduce, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_host_reduce_finish(comm.raw(), open.0, stream) })?;
    Ok(())
}

/// Largest slice [`host_gather_begin`] takes on this communicator; 0 = the path is off (`ONECAT_HOST_REDUCE`).
pub fn host_gather_max_bytes(comm: &Comm) -> Result<usize> {
    let mut bytes = 0usize;
    check(unsafe { ffi::onecat_comm_host_gather_max_bytes(comm.raw(), &mut bytes) })?;
    Ok(bytes)
}

/// Starts an all-gather of `slice_bytes` per rank on the copy engines, after the work already on `stream`. The caller
/// touches neither buffer before [`host_gather_finish`] (see `onecat/comm.h`).
pub fn host_gather_begin(
    comm: &Comm,
    send: DevicePtr,
    recv: DeviceMutPtr,
    slice_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_host_gather_begin(
            comm.raw(),
            send.as_ptr(),
            recv.as_mut_ptr(),
            slice_bytes,
            stream,
        )
    })?;
    Ok(())
}

/// Makes `stream` wait for the gather [`host_gather_begin`] started.
pub fn host_gather_finish(comm: &Comm, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_host_gather_finish(comm.raw(), stream) })?;
    Ok(())
}

/// Whether the row-owned residual transports can run on this communicator (TP4 over host-mapped PCIe, flat path).
/// Also loads their kernels, so call it before the first collective of a run.
pub fn row_owned_ready(comm: &Comm) -> Result<bool> {
    let mut ready = 0i32;
    check(unsafe { ffi::onecat_comm_row_owned_ready(comm.raw(), &mut ready) })?;
    Ok(ready != 0)
}

/// Sums the step's rows `step_rows` over the four ranks and writes the ones this rank owns, packed (groups of 16 rows are
/// dealt out in turn, see `onecat/comm.h`). `rows` points at row `step_rows.start`. Same bits as [`all_reduce`] of the whole
/// step, which ends at `step_rows.end`. The buffers must not overlap.
pub fn reduce_scatter_rows(
    comm: &Comm,
    rows: DevicePtr,
    packed: DeviceMutPtr,
    step_rows: &std::ops::Range<usize>,
    row_elems: usize,
    dtype: OnecatDtype,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_reduce_scatter_rows(
            comm.raw(),
            rows.as_ptr(),
            packed.as_mut_ptr(),
            step_rows.start as i64,
            step_rows.end as i64,
            row_elems as i64,
            dtype,
            stream,
        )
    })?;
    Ok(())
}

/// Writes every rank's packed rows of `step_rows` into `rows` (row `step_rows.start` first), in step order.
pub fn all_gather_rows(
    comm: &Comm,
    packed: DevicePtr,
    rows: DeviceMutPtr,
    step_rows: &std::ops::Range<usize>,
    row_bytes: usize,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_all_gather_rows(
            comm.raw(),
            packed.as_ptr(),
            rows.as_mut_ptr(),
            step_rows.start as i64,
            step_rows.end as i64,
            row_bytes as i64,
            stream,
        )
    })?;
    Ok(())
}

/// Pair-first DCP O+LSE hop on the switch-aware gather path (see
/// `onecat_comm_hier_pf_exchange`). `Ok(false)` = not taken (path off or call not
/// eligible, nothing launched): the caller keeps its all_to_all path.
#[inline]
pub fn hier_pf_exchange(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    slice_bytes: usize,
    stride_bytes: usize,
    cross: bool,
    stream: OnecatStream,
) -> Result<bool> {
    let st = unsafe {
        ffi::onecat_comm_hier_pf_exchange(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            slice_bytes,
            stride_bytes,
            i32::from(cross),
            stream,
        )
    };
    if st == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(false);
    }
    check(st)?;
    Ok(true)
}

/// `(in-pair partner, cross partner, diagonal)` ranks for the pair-first hops;
/// `None` when the switch-aware gather path is off.
pub fn hier_pf_peers(comm: &Comm) -> Result<Option<(i32, i32, i32)>> {
    let (mut q, mut x, mut y) = (-1i32, -1i32, -1i32);
    let st = unsafe { ffi::onecat_comm_hier_pf_peers(comm.raw(), &mut q, &mut x, &mut y) };
    if st == ffi::OnecatStatus::ONECAT_ERR_UNSUPPORTED {
        return Ok(None);
    }
    check(st)?;
    Ok(Some((q, x, y)))
}

#[inline]
pub fn pair_exchange(
    comm: &Comm,
    send_buf: DevicePtr,
    recv_buf: DeviceMutPtr,
    self_dst: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_pair_exchange(
            comm.raw(),
            send_buf.as_ptr(),
            recv_buf.as_mut_ptr(),
            self_dst.as_mut_ptr(),
            nbytes,
            peer_rank,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn send(
    comm: &Comm,
    buf: DevicePtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_send(comm.raw(), buf.as_ptr(), nbytes, peer_rank, stream) })?;
    Ok(())
}

#[inline]
pub fn recv(
    comm: &Comm,
    buf: DeviceMutPtr,
    nbytes: usize,
    peer_rank: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_recv(comm.raw(), buf.as_mut_ptr(), nbytes, peer_rank, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_all_reduce_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn barrier(comm: &Comm, stream: OnecatStream) -> Result<()> {
    check(unsafe { ffi::onecat_comm_barrier(comm.raw(), stream) })?;
    Ok(())
}

// ============================================================================
// NVLink DirectPush & P2P-LL Fused Collectives
// ============================================================================

#[inline]
pub fn push_1stage_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_rms_norm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn prefill_push_rs_rms_norm_ag_fp16(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_prefill_push_rs_rms_norm_ag_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn push_1stage_rms_norm_fp16_overwrite_res(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn all_reduce_1stage_push_rms_norm_fp16_overwrite_res(
    comm: &Comm,
    desc: &OnecatCommRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    push_1stage_rms_norm_fp16_overwrite_res(comm, desc, stream)
}

#[inline]
pub fn push_1stage_wide_res_rmsnorm_fp16(
    comm: &Comm,
    desc: &OnecatCommWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_comm_1stage_push_wide_res_rmsnorm_fp16(comm.raw(), desc, stream) })?;
    Ok(())
}

#[inline]
pub fn all_reduce_1stage_push_wide_res_rmsnorm_fp16(
    comm: &Comm,
    desc: &OnecatCommWideResDesc,
    stream: OnecatStream,
) -> Result<()> {
    push_1stage_wide_res_rmsnorm_fp16(comm, desc, stream)
}

#[inline]
pub fn push_1stage_moe_route_sum_rms_norm_fp16(
    comm: &Comm,
    desc: &OnecatCommMoeRouteSumRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(comm.raw(), desc, stream)
    })?;
    Ok(())
}

#[inline]
pub fn top1x_argmax(
    comm: &Comm,
    local_packed: DevicePtr,
    out_ids: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_comm_top1x_argmax(
            comm.raw(),
            local_packed.as_ptr(),
            out_ids.as_typed_mut_ptr::<i32>(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_top1x(
    handle: &P2pLlHandle,
    local_vals_or_packed: DevicePtr,
    local_ids: DevicePtr,
    out_ids: DeviceMutPtr,
    out_gather_packed: DeviceMutPtr,
    num_rows: i32,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe {
        ffi::onecat_p2p_ll_top1x(
            handle.as_raw(),
            local_vals_or_packed.as_ptr(),
            local_ids.as_typed_ptr::<i32>(),
            out_ids.as_typed_mut_ptr::<i32>(),
            out_gather_packed.as_mut_ptr(),
            num_rows,
            stream,
        )
    })?;
    Ok(())
}

#[inline]
pub fn p2p_ll_ar_conv_rmsnorm(
    handle: &P2pLlHandle,
    desc: &OnecatP2pArConvRmsNormDesc,
    stream: OnecatStream,
) -> Result<()> {
    check(unsafe { ffi::onecat_p2p_ll_ar_conv_rmsnorm(handle.as_raw(), desc, stream) })?;
    Ok(())
}
