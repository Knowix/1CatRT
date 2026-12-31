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
// Hand-over (all ranks at the same safe point, nothing in flight; the engine checks the answers):
//   to Pool:    device sync, unmap from the region, map behind the KV tensors, zero them, sync.
//   to Drafter: device sync, unmap from the KV tensors, map into the region, copy the host image back, sync.
// While the pool holds the chunks the runner refuses draft rounds and writes no drafter context.

use std::sync::Arc;

use anyhow::{Result, bail, ensure};
use onecat_ops::{
    DeviceBuffer, OnecatStream, PinnedBuf, Session, SubAlloc, VmmChunk, VmmRange, vmm_granularity,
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

/// One rank's loan: the KV ranges, their chunks, the drafter region and its host image.
pub(super) struct LendState {
    mode: LendMode,
    plan: LendPlan,
    kv: Vec<Arc<VmmRange>>,
    /// (tensor, offset, chunk): always mapped behind the KV tensor.
    fixed: Vec<(usize, usize, VmmChunk)>,
    movable: Vec<Movable>,
    region: Arc<VmmRange>,
    sub: Arc<SubAlloc>,
    image: Option<PinnedBuf<u8>>,
    to: LoanTo,
    epoch: u64,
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
    Ok((
        kv,
        Some(LendState {
            mode,
            plan,
            kv: ranges,
            fixed,
            movable,
            region,
            sub,
            image: None,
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

    /// Moves the movable chunks to `to` as hand-over `epoch` (must be the next one).
    pub(super) fn set(&mut self, sess: &Session, epoch: u64, to: LoanTo) -> Result<DrafterLoan> {
        ensure!(
            epoch == self.epoch + 1,
            "drafter loan: hand-over {epoch} after {}",
            self.epoch
        );
        if to == self.to {
            bail!("drafter loan: hand-over {epoch} to {to:?}, already there");
        }
        let gran = self.plan.gran;
        let stream = sess.compute_stream();
        sess.sync()?;
        match to {
            LoanTo::Pool => {
                for m in &self.movable {
                    self.region.unmap(m.region_off, gran)?;
                }
                for m in &self.movable {
                    self.kv[m.tensor].map(m.kv_off, &m.chunk)?;
                }
                for (t, range) in self.plan.tensors.iter().zip(&self.kv) {
                    if t.movable > 0 {
                        DeviceBuffer::vmm_view(sess, range, t.head_end, t.movable * gran)?
                            .memset(0, stream)?;
                    }
                }
            }
            LoanTo::Drafter => {
                let Some(image) = self.image.as_ref() else {
                    bail!("drafter loan: no host image of the drafter");
                };
                for m in &self.movable {
                    self.kv[m.tensor].unmap(m.kv_off, gran)?;
                }
                for m in &self.movable {
                    self.region.map(m.region_off, &m.chunk)?;
                }
                DeviceBuffer::vmm_view(sess, &self.region, 0, image.len())?
                    .copy_from_host_slice(image.as_slice(), stream)?;
            }
        }
        sess.sync()?;
        self.to = to;
        self.epoch = epoch;
        Ok(self.loan())
    }
}

impl Drop for LendState {
    fn drop(&mut self) {
        // The runner drops after its streams are idle. Unmap before the ranges are given back.
        let gran = self.plan.gran;
        for m in &self.movable {
            let _ = match self.to {
                LoanTo::Drafter => self.region.unmap(m.region_off, gran),
                LoanTo::Pool => self.kv[m.tensor].unmap(m.kv_off, gran),
            };
        }
        for (t, off, c) in &self.fixed {
            let _ = self.kv[*t].unmap(*off, c.bytes());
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
