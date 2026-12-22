// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — the device side of `ONECAT_DSV41_SPEC_LEND` (spec_lend.rs): KV tensors on CUDA VMM
// ranges whose tail chunks move between the KV pool and the drafter's weights.
//
// Every KV tensor is one reserved virtual range of `(pool + 1)` blocks. Its head (blocks below the lent range) and
// its last chunk (the dummy block) are backed for good. The chunks between them ("movable") are mapped either
// behind the KV tensor (`LoanTo::Pool`) or, at fixed offsets, behind one drafter region whose sub-allocator held
// every drafter weight while it loaded (`LoanTo::Drafter`). No address ever changes, so the CUDA graphs captured
// over the KV tensors or the drafter stay valid; nothing is freed until the runner drops.
//
// Hand-over (all ranks at the same safe point, nothing in flight; the engine checks the answers), `hand_over_steps`:
//   to Pool:    device sync, unmap from the region, map behind the KV tensors, zero them, sync.
//   to Drafter: device sync, copy the scheduler's moves (cached history in the lent range -> free ids below it)
//               and sync, unmap from the KV tensors, map into the region, copy the host image back, sync.
// While the pool holds the chunks the runner refuses draft rounds and writes no drafter context.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::mla as ops_mla;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream, PinnedBuf, Session, SubAlloc, VmmChunk,
    VmmRange, vmm_granularity,
};
use tracing::{info, warn};

use super::dspark_reserve::DsparkReserve;
use super::spec::{SpecConfig, SpecMode};
use super::spec_lend::{LendMode, LendNeeds, LendPlan, spec_lend_from_env};
use super::spec_solo::{SoloMode, spec_solo_from_env};
use crate::{DrafterLoan, LoanTo};

/// Region bytes over the planned drafter weights: sub-allocation alignment and load temporaries (a request that
/// does not fit goes to ordinary VRAM and is logged as spilled).
pub const LEND_REGION_SLACK_BYTES: u64 = 16 << 20;

/// The four KV tensor lists of `DeepseekV41Rank` (per KV source, in `comp_cache_ratios` order).
pub(super) struct KvTensors {
    pub comp_kv_i8: Vec<DeviceBuffer>,
    pub comp_kv_scales: Vec<DeviceBuffer>,
    pub k_idx_i8: Vec<DeviceBuffer>,
    pub k_idx_scales: Vec<DeviceBuffer>,
}

/// Bytes per block of the four tensors of one KV source (`comp_bs` rows of 512 + 8x4 + 128 + 2x4 bytes).
fn source_block_bytes(comp_bs: usize) -> [usize; 4] {
    [
        comp_bs * 512,
        comp_bs * 8 * 4,
        comp_bs * 128,
        comp_bs * 2 * 4,
    ]
}

/// The switch for this load (`None` = off; refused without dspark + `SPEC_SOLO=lean`, with DCP or stages).
pub(super) fn lend_mode(dcp_size: usize, pp_size: usize) -> Result<Option<LendMode>> {
    let needs = LendNeeds {
        dspark: SpecConfig::from_env()?.mode == SpecMode::Dspark,
        solo_lean: matches!(spec_solo_from_env(), Ok(Some(SoloMode::Lean))),
        dcp_size,
        pp_size,
    };
    spec_lend_from_env(needs)
}

/// With the loan on, the drafter's weights leave the fixed reserve (they load into the KV pool's movable chunks);
/// returns the reserve still taken out of the KV budget and the bytes the drafter region must hold.
pub(super) fn split_reserve(lend: Option<LendMode>, r: DsparkReserve) -> (DsparkReserve, u64) {
    match lend {
        None => (r, 0),
        Some(_) => (
            DsparkReserve {
                weights: 0,
                scratch: r.scratch,
                slack: r.slack,
            },
            r.weights + LEND_REGION_SLACK_BYTES,
        ),
    }
}

struct Movable {
    tensor: usize,
    kv_off: usize,
    region_off: usize,
    chunk: VmmChunk,
}

/// Block moves copied per kernel batch at a lend-back (two pinned + two device lists of i32, 64 KiB per rank).
pub const LEND_MOVE_BATCH: usize = 8192;

/// Where one movable chunk is mapped. The teardown unmaps exactly this (CP-73 F-h).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Home {
    /// Behind the drafter region.
    Region,
    /// Behind its KV tensor.
    Kv,
    /// Nowhere (between an unmap and a map, or after a failed call).
    Unmapped,
}

/// The device side of one hand-over. `LendState::set` drives the CUDA one; the tests drive a stand-in that faults
/// the way the card would (`spec_lend_steps_tests.rs`).
pub(super) trait HandOverDev {
    /// Waits for every stream of the device.
    fn sync(&mut self) -> Result<()>;
    /// Unmaps movable chunk `m` from `from` (`Region` or `Kv`).
    fn unmap(&mut self, m: usize, from: Home) -> Result<()>;
    /// Maps movable chunk `m` behind `to` (`Region` or `Kv`).
    fn map(&mut self, m: usize, to: Home) -> Result<()>;
    /// Zeroes the movable part of every KV tensor (all chunks behind the KV).
    fn zero_kv_tail(&mut self) -> Result<()>;
    /// Copies the drafter's host image back into the region (all chunks behind the region).
    fn restore_drafter(&mut self) -> Result<()>;
    /// Copies KV block `src` to block `dst` in every KV tensor, for each move (queued on the device).
    fn copy_blocks(&mut self, moves: &[(i32, i32)]) -> Result<()>;
}

/// The steps of one hand-over to `to` over the movable chunks whose places are `home` (kept exact after every
/// call, also when one fails). `moves` only at a lend-back (to the drafter).
pub(super) fn hand_over_steps(
    dev: &mut impl HandOverDev,
    home: &mut [Home],
    to: LoanTo,
    moves: &[(i32, i32)],
) -> Result<()> {
    let (from_h, to_h) = match to {
        LoanTo::Pool => (Home::Region, Home::Kv),
        LoanTo::Drafter => (Home::Kv, Home::Region),
    };
    ensure!(
        home.iter().all(|&h| h == from_h),
        "drafter loan: hand-over to {to:?} with chunks not all behind {from_h:?}"
    );
    ensure!(
        to == LoanTo::Drafter || moves.is_empty(),
        "drafter loan: block moves at a take-back"
    );
    // The last step's kernels may still run: nothing may read or write a chunk while it moves.
    dev.sync()?;
    if !moves.is_empty() {
        // History in the lent range goes down while the tail is still the KV's, and is done before the unmap.
        dev.copy_blocks(moves)?;
        dev.sync()?;
    }
    for (m, h) in home.iter_mut().enumerate() {
        dev.unmap(m, from_h)?;
        *h = Home::Unmapped;
    }
    for (m, h) in home.iter_mut().enumerate() {
        dev.map(m, to_h)?;
        *h = to_h;
    }
    match to {
        // Drafter bytes read as INT8 KV and FP32 scales could be NaN/Inf; a fresh pool is zeroed too.
        LoanTo::Pool => dev.zero_kv_tail()?,
        LoanTo::Drafter => dev.restore_drafter()?,
    }
    dev.sync()
}

/// Pinned + device lists of one move batch.
struct MoveLists {
    h_src: PinnedBuf<i32>,
    h_dst: PinnedBuf<i32>,
    d_src: DeviceBuffer,
    d_dst: DeviceBuffer,
}

/// One rank's loan: the KV ranges, their chunks, the drafter region and its host image.
pub(super) struct LendState {
    mode: LendMode,
    plan: LendPlan,
    kv: Vec<Arc<VmmRange>>,
    /// (tensor, offset, chunk): always mapped behind the KV tensor.
    fixed: Vec<(usize, usize, VmmChunk)>,
    movable: Vec<Movable>,
    /// Where each movable chunk is mapped now.
    home: Vec<Home>,
    region: Arc<VmmRange>,
    sub: Arc<SubAlloc>,
    image: Option<PinnedBuf<u8>>,
    lists: MoveLists,
    to: LoanTo,
    epoch: u64,
}

/// The CUDA side of `HandOverDev` for one rank.
struct VmmDev<'a> {
    sess: &'a Session,
    stream: OnecatStream,
    plan: &'a LendPlan,
    kv: &'a [Arc<VmmRange>],
    movable: &'a [Movable],
    region: &'a Arc<VmmRange>,
    image: Option<&'a PinnedBuf<u8>>,
    lists: &'a mut MoveLists,
}

impl HandOverDev for VmmDev<'_> {
    fn sync(&mut self) -> Result<()> {
        self.sess.sync()?;
        Ok(())
    }

    fn unmap(&mut self, m: usize, from: Home) -> Result<()> {
        let c = &self.movable[m];
        let gran = self.plan.gran;
        match from {
            Home::Region => self.region.unmap(c.region_off, gran)?,
            Home::Kv => self.kv[c.tensor].unmap(c.kv_off, gran)?,
            Home::Unmapped => bail!("drafter loan: unmap of chunk {m} from nowhere"),
        }
        Ok(())
    }

    fn map(&mut self, m: usize, to: Home) -> Result<()> {
        let c = &self.movable[m];
        match to {
            Home::Region => self.region.map(c.region_off, &c.chunk)?,
            Home::Kv => self.kv[c.tensor].map(c.kv_off, &c.chunk)?,
            Home::Unmapped => bail!("drafter loan: map of chunk {m} to nowhere"),
        }
        Ok(())
    }

    fn zero_kv_tail(&mut self) -> Result<()> {
        for (t, range) in self.plan.tensors.iter().zip(self.kv) {
            if t.movable > 0 {
                DeviceBuffer::vmm_view(self.sess, range, t.head_end, t.movable * self.plan.gran)?
                    .memset(0, self.stream)?;
            }
        }
        Ok(())
    }

    fn restore_drafter(&mut self) -> Result<()> {
        let Some(image) = self.image else {
            bail!("drafter loan: no host image of the drafter");
        };
        DeviceBuffer::vmm_view(self.sess, self.region, 0, image.len())?
            .copy_from_host_slice(image.as_slice(), self.stream)?;
        Ok(())
    }

    fn copy_blocks(&mut self, moves: &[(i32, i32)]) -> Result<()> {
        check_moves(self.plan, moves)?;
        let total = self.plan.pool_blocks + 1;
        let views = self
            .plan
            .tensors
            .iter()
            .zip(self.kv)
            .map(|(t, r)| {
                Ok((
                    DeviceBuffer::vmm_view(self.sess, r, 0, total * t.block_bytes)?,
                    t.block_bytes,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let dummy = self.plan.pool_blocks as i32;
        for batch in moves.chunks(LEND_MOVE_BATCH) {
            let n = batch.len();
            let l = &mut *self.lists;
            for (i, &(s, d)) in batch.iter().enumerate() {
                l.h_src[i] = s;
                l.h_dst[i] = d;
            }
            l.d_src.copy_from_host_slice(&l.h_src[..n], self.stream)?;
            l.d_dst.copy_from_host_slice(&l.h_dst[..n], self.stream)?;
            for (view, bytes) in &views {
                ops_mla::kv_block_copy_bytes(
                    &ops_mla::KvBlockCopyBytesArgs {
                        cache_bytes: DeviceMutPtr::from_buf(view),
                        src_vblocks: DevicePtr::from_buf(&l.d_src),
                        dst_vblocks: DevicePtr::from_buf(&l.d_dst),
                        num_pairs: n as i32,
                        bytes_per_block: i32::try_from(*bytes)?,
                        dcp_size: 1,
                        dcp_rank: 0,
                        virtual_dummy_block: dummy,
                        phys_dummy_block: dummy,
                    },
                    self.stream,
                )?;
            }
            // The pinned lists are refilled for the next batch only after this one ran.
            ops_mem::stream_sync(self.stream)?;
        }
        Ok(())
    }
}

/// A move reads a block of the pool (below the dummy) and writes a block below the lent range; no block is written
/// twice or both read and written.
pub(super) fn check_moves(plan: &LendPlan, moves: &[(i32, i32)]) -> Result<()> {
    let (lo, pool) = (plan.lent_lo(), plan.pool_blocks);
    let mut dst = std::collections::HashSet::with_capacity(moves.len());
    let mut src = std::collections::HashSet::with_capacity(moves.len());
    for &(s, d) in moves {
        ensure!(
            s >= 0 && (s as usize) < pool && d >= 0 && (d as usize) < lo,
            "drafter loan: move {s} -> {d} outside the pool or into the lent range (lent from {lo}, pool {pool})"
        );
        ensure!(
            dst.insert(d) && src.insert(s),
            "drafter loan: block {s} or {d} moved twice"
        );
    }
    ensure!(
        moves.iter().all(|(_, d)| !src.contains(d)),
        "drafter loan: a move writes a block another move reads"
    );
    Ok(())
}

/// The KV tensors of `pool_blocks` usable blocks (+1 dummy): plain zeroed buffers when `lend` is `None`
/// (today's allocation, same calls in the same order), else VMM ranges with the drafter region mapped.
#[allow(clippy::too_many_arguments)]
pub(super) fn alloc_kv(
    sess: &Session,
    rank: usize,
    lend: Option<LendMode>,
    need_bytes: u64,
    comp_cache_ratios: &[i32],
    block_size: usize,
    pool_blocks: usize,
    stream: OnecatStream,
) -> Result<(KvTensors, Option<LendState>)> {
    let total_phys_blocks = pool_blocks + 1;
    let n = comp_cache_ratios.len();
    let mut kv = KvTensors {
        comp_kv_i8: Vec::with_capacity(n),
        comp_kv_scales: Vec::with_capacity(n),
        k_idx_i8: Vec::with_capacity(n),
        k_idx_scales: Vec::with_capacity(n),
    };
    let Some(mode) = lend else {
        for &r in comp_cache_ratios {
            let comp_bs = block_size / (r.max(1) as usize);
            kv.comp_kv_i8
                .push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 512, stream)?);
            kv.comp_kv_scales
                .push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 8 * 4, stream)?);
            kv.k_idx_i8
                .push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 128, stream)?);
            kv.k_idx_scales
                .push(sess.alloc_zeroed(total_phys_blocks * comp_bs * 2 * 4, stream)?);
        }
        return Ok((kv, None));
    };
    let dev = sess.device_id();
    let gran = vmm_granularity(dev)?;
    let sizes: Vec<usize> = comp_cache_ratios
        .iter()
        .flat_map(|&r| source_block_bytes(block_size / (r.max(1) as usize)))
        .collect();
    let plan = LendPlan::new(&sizes, pool_blocks, gran, usize::try_from(need_bytes)?)?;
    let region = VmmRange::reserve(dev, plan.region_bytes)?;
    let (mut ranges, mut fixed, mut movable) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in plan.tensors.iter().enumerate() {
        let va = VmmRange::reserve(dev, t.va_bytes)?;
        for (off, len) in [(0, t.head_end), (t.tail_start, t.va_bytes - t.tail_start)] {
            if len > 0 {
                let c = VmmChunk::create(dev, len)?;
                va.map(off, &c)?;
                DeviceBuffer::vmm_view(sess, &va, off, len)?.memset(0, stream)?;
                fixed.push((i, off, c));
            }
        }
        for j in 0..t.movable {
            let c = VmmChunk::create(dev, gran)?;
            let region_off = t.region_offset + j * gran;
            region.map(region_off, &c)?;
            movable.push(Movable {
                tensor: i,
                kv_off: t.head_end + j * gran,
                region_off,
                chunk: c,
            });
        }
        let view = DeviceBuffer::vmm_view(sess, &va, 0, total_phys_blocks * t.block_bytes)?;
        match i % 4 {
            0 => kv.comp_kv_i8.push(view),
            1 => kv.comp_kv_scales.push(view),
            2 => kv.k_idx_i8.push(view),
            _ => kv.k_idx_scales.push(view),
        }
        ranges.push(va);
    }
    let sub = SubAlloc::new(&region, 0, plan.region_bytes)?;
    info!(
        rank,
        keep_s = ?mode.keep_s,
        pool_blocks,
        lent_blocks = plan.lent_blocks,
        lent_lo = plan.lent_lo(),
        region_mib = plan.region_bytes >> 20,
        need_mib = need_bytes >> 20,
        fixed_chunks = plan.fixed_chunks(),
        movable_chunks = plan.movable_chunks(),
        gran,
        "DSV41 drafter loan: KV on VMM ranges, tail chunks behind the drafter (ONECAT_DSV41_SPEC_LEND)"
    );
    let lists = MoveLists {
        h_src: PinnedBuf::zeroed(LEND_MOVE_BATCH)?,
        h_dst: PinnedBuf::zeroed(LEND_MOVE_BATCH)?,
        d_src: sess.alloc_zeroed(LEND_MOVE_BATCH * 4, stream)?,
        d_dst: sess.alloc_zeroed(LEND_MOVE_BATCH * 4, stream)?,
    };
    let home = vec![Home::Region; movable.len()];
    Ok((
        kv,
        Some(LendState {
            mode,
            plan,
            kv: ranges,
            fixed,
            movable,
            home,
            region,
            sub,
            image: None,
            lists,
            to: LoanTo::Drafter,
            epoch: 0,
        }),
    ))
}

impl LendState {
    /// The allocator the drafter's weights load from (`onecat_ops::with_alloc_redirect`).
    pub(super) fn sub(&self) -> Arc<SubAlloc> {
        Arc::clone(&self.sub)
    }

    pub(super) fn drafter_mapped(&self) -> bool {
        self.to == LoanTo::Drafter
    }

    /// After the drafter loaded: the host image of everything it put in the region (restored at each lend-back).
    pub(super) fn finish_load(&mut self, sess: &Session, rank: usize) -> Result<()> {
        let bytes = self.sub.high_water();
        let spilled = self.sub.spilled();
        ensure!(
            bytes > 0,
            "drafter loan: the drafter put nothing in its region"
        );
        let mut image = PinnedBuf::<u8>::zeroed(bytes)?;
        let stream = sess.compute_stream();
        DeviceBuffer::vmm_view(sess, &self.region, 0, bytes)?
            .copy_to_host_slice(image.as_mut_slice(), stream)?;
        sess.sync()?;
        self.image = Some(image);
        info!(
            rank,
            used_mib = self.sub.used() as f64 / f64::from(1u32 << 20),
            image_mib = bytes as f64 / f64::from(1u32 << 20),
            region_mib = self.plan.region_bytes >> 20,
            spilled_mib = spilled as f64 / f64::from(1u32 << 20),
            "DSV41 drafter loan: drafter weights in the region, host image taken"
        );
        if spilled > 0 {
            warn!(
                rank,
                spilled,
                "DSV41 drafter loan: drafter bytes outside the region (ordinary VRAM, never lent)"
            );
        }
        Ok(())
    }

    pub(super) fn loan(&self) -> DrafterLoan {
        DrafterLoan {
            pool_blocks: self.plan.pool_blocks,
            lent_blocks: self.plan.lent_blocks,
            keep_s: self.mode.keep_s,
            epoch: self.epoch,
            to: self.to,
        }
    }

    /// Moves the movable chunks to `to` as hand-over `epoch` (must be the next one); at a lend-back first copies
    /// `moves` (cached history in the lent range -> free ids below it, decided by the scheduler).
    pub(super) fn set(
        &mut self,
        sess: &Session,
        epoch: u64,
        to: LoanTo,
        moves: &[(i32, i32)],
    ) -> Result<DrafterLoan> {
        ensure!(
            epoch == self.epoch + 1,
            "drafter loan: hand-over {epoch} after {}",
            self.epoch
        );
        if to == self.to {
            bail!("drafter loan: hand-over {epoch} to {to:?}, already there");
        }
        let mut dev = VmmDev {
            sess,
            stream: sess.compute_stream(),
            plan: &self.plan,
            kv: &self.kv,
            movable: &self.movable,
            region: &self.region,
            image: self.image.as_ref(),
            lists: &mut self.lists,
        };
        hand_over_steps(&mut dev, &mut self.home, to, moves)?;
        self.to = to;
        self.epoch = epoch;
        Ok(self.loan())
    }
}

impl Drop for LendState {
    fn drop(&mut self) {
        // The runner drops after its streams are idle. Unmap what is mapped (also after a failed hand-over,
        // CP-73 F-h); a range that cannot be cleared is never given back (its address space leaks with the process).
        let gran = self.plan.gran;
        let mut stuck = false;
        for (m, h) in self.movable.iter().zip(&self.home) {
            let r = match h {
                Home::Region => self.region.unmap(m.region_off, gran),
                Home::Kv => self.kv[m.tensor].unmap(m.kv_off, gran),
                Home::Unmapped => Ok(()),
            };
            stuck |= r.is_err();
        }
        for (t, off, c) in &self.fixed {
            stuck |= self.kv[*t].unmap(*off, c.bytes()).is_err();
        }
        if stuck {
            warn!(
                "DSV41 drafter loan: a chunk could not be unmapped at teardown; its ranges stay reserved"
            );
            for r in self.kv.iter().chain(std::iter::once(&self.region)) {
                std::mem::forget(Arc::clone(r));
            }
        }
    }
}

impl super::DeepseekV41Rank {
    /// Refuses drafter work while the KV pool holds the drafter's memory (the engine never asks for it then).
    pub(super) fn lend_check_drafter(&self, what: &str) -> Result<()> {
        if self.lend.as_ref().is_some_and(|l| !l.drafter_mapped()) {
            bail!("drafter loan: spec {what} while the KV pool holds the drafter's memory");
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "spec_lend_steps_tests.rs"]
mod steps_tests;
