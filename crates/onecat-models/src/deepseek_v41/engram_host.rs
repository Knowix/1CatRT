// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Node-shared CPU Engram host (TP4 deduped async prefetch & DSpark5 history rollback).

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, Weak};

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::engram_late::{LateArm, LateRing};
use onecat_ops::{DeviceBuffer, OnecatStream, PinnedBuf};
use onecat_plan::model_config::ModelSources;
use onecat_weights::{SafetensorsSource, WeightSource};
use tracing::info;

use crate::StepInput;

use super::engram_io::{
    EngramPreadPool, EngramRowRamCache, EngramRows, engram_cache_bits, engram_paths,
    fill_engram_rows_cached, open_engram_rows,
};
use super::engram_late::new_late_ring;
use super::engram_peer::EngramRamPool;
use super::types::{
    DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PAD_TOKEN_ID, DSV41_ENGRAM_PREAD_THREADS,
    DSV41_IMAGE_TOKEN_ID, EngramRowCodec,
};

pub(super) mod order;
pub(super) mod readahead;

const DSV41_ENGRAM_PINNED_TOKENS: usize = 4096;
const DSV41_ENGRAM_PINNED_SLOTS: usize = 6;
const DSV41_ENGRAM_DMA_SLOTS: usize = 4;

pub(super) struct EngramDmaRing {
    dma_done: [onecat_ops::Event; DSV41_ENGRAM_DMA_SLOTS],
    in_flight: Mutex<(usize, VecDeque<(usize, EngramPayload)>)>,
}

impl EngramDmaRing {
    pub(super) fn new(sess: &onecat_ops::Session) -> Result<Self> {
        Ok(Self {
            dma_done: [
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
                onecat_ops::Event::new(sess, false)?,
            ],
            in_flight: Mutex::new((0, VecDeque::with_capacity(DSV41_ENGRAM_DMA_SLOTS))),
        })
    }

    pub(super) fn drain_ready(&self) -> Result<()> {
        let Ok(mut guard) = self.in_flight.lock() else {
            return Ok(());
        };
        while let Some(&(slot, _)) = guard.1.front() {
            if onecat_ops::mem::event_is_ready(&self.dma_done[slot])? {
                guard.1.pop_front();
            } else {
                break;
            }
        }
        Ok(())
    }

    pub(super) fn record_pinned(
        &self,
        payload: &EngramPayload,
        stream: OnecatStream,
    ) -> Result<()> {
        let Ok(mut guard) = self.in_flight.lock() else {
            return Ok(());
        };
        while let Some(&(slot, _)) = guard.1.front() {
            if onecat_ops::mem::event_is_ready(&self.dma_done[slot])? {
                guard.1.pop_front();
            } else {
                break;
            }
        }
        while guard.1.len() >= DSV41_ENGRAM_DMA_SLOTS {
            if let Some((slot, _old)) = guard.1.pop_front() {
                self.dma_done[slot].sync()?;
            }
        }
        let slot = guard.0;
        guard.0 = (slot + 1) % DSV41_ENGRAM_DMA_SLOTS;
        onecat_ops::mem::event_record(&self.dma_done[slot], stream)?;
        guard.1.push_back((slot, payload.clone()));
        Ok(())
    }
}

#[derive(Clone)]
pub(super) enum EngramPayload {
    Pinned {
        buf: Arc<PinnedBuf<u8>>,
        len: usize,
    },
    Heap(Arc<Vec<u8>>),
    /// `ONECAT_DSV41_ENGRAM_LATE=1`: the rows are in the late ring; nothing to upload.
    Late,
}

impl EngramPayload {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            EngramPayload::Pinned { buf, len } => &buf.as_slice()[..*len],
            EngramPayload::Heap(v) => v.as_slice(),
            EngramPayload::Late => &[],
        }
    }
}

pub(super) enum EngramTicketState {
    Pending,
    Ready(EngramPayload),
    Err(String),
}

pub(super) type EngramTicket = Arc<(Mutex<EngramTicketState>, Condvar)>;

struct PendingEngramTicket {
    seen_ranks_mask: u8,
    ticket: EngramTicket,
    late: Option<LateArm>,
}

struct EngramChannelCache {
    base_seq: u64,
    rank_seq: [u64; 8],
    commit_seq: u64,
    rank_commit_seq: [u64; 8],
    pending: VecDeque<PendingEngramTicket>,
    histories: Vec<[i64; 3]>,
    // Saved pre-verify history & compressed tokens per slot for exact DSpark5 rollback.
    verify_prev_hist: Vec<[i64; 3]>,
    verify_comp: Vec<[i64; 8]>,
    verify_len: Vec<usize>,
    next_pinned_slot: usize,
    pinned_slots: Vec<Arc<PinnedBuf<u8>>>,
}

pub(super) struct SharedEngramHost {
    token_map: Vec<i32>,
    primes: [i64; DSV41_ENGRAM_HEADS],
    offsets: [i64; DSV41_ENGRAM_HEADS],
    multipliers: [i64; 4],
    pad_compressed: i64,
    sources: Arc<ModelSources>,
    channel: usize,
    rows: Arc<EngramRows>,
    pub(super) codec: EngramRowCodec,
    pub(super) row_bias: i32,
    pub(super) small_path: PathBuf,
    pread_pool: Arc<EngramPreadPool>,
    ram_cache: Arc<Mutex<EngramRowRamCache>>,
    ram_pool: Arc<EngramRamPool>,
    cache: Mutex<EngramChannelCache>,
    late: Mutex<Option<Arc<LateRing>>>, // ONECAT_DSV41_ENGRAM_LATE=1 (engram_late.rs)
    readahead: Mutex<Option<readahead::EngramReadahead>>, // ONECAT_DSV41_ENGRAM_READAHEAD=1
}

/// Ranks of one engine share a host. Dropping the last rank releases the
/// row cache, pinned buffers and I/O workers. Failed loads never poison a retry.
pub(super) fn load_shared_engram_host(
    sources: &Arc<ModelSources>,
    channel: usize,
    max_slots: usize,
) -> Result<Arc<SharedEngramHost>> {
    static HOSTS: Mutex<Vec<Weak<SharedEngramHost>>> = Mutex::new(Vec::new());
    let mut hosts = HOSTS
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram registry poisoned"))?;
    hosts.retain(|host| host.strong_count() > 0);
    if let Some(host) = hosts
        .iter()
        .filter_map(Weak::upgrade)
        .find(|h| h.channel == channel && Arc::ptr_eq(&h.sources, sources))
    {
        return Ok(host);
    }
    let layer = [1, 14][channel];
    let (hash_path, small_path, row_path) = engram_paths(sources, layer)?;
    let hf = SafetensorsSource::open(&hash_path)?;
    let tm_bytes = hf.read_tensor_vec("model.engram_token_map")?;
    ensure!(
        tm_bytes.len().is_multiple_of(4) && tm_bytes.len() / 4 > DSV41_ENGRAM_PAD_TOKEN_ID,
        "invalid Engram token map in {}",
        hash_path.display()
    );
    let mut token_map: Vec<i32> = tm_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(i32::from_le_bytes)
        .collect();
    // DeepSeek-V4.1 vision contract: image token positions block Engram n-grams (`-1`).
    if (DSV41_IMAGE_TOKEN_ID as usize) < token_map.len() {
        token_map[DSV41_IMAGE_TOKEN_ID as usize] = -1;
    }
    fn channel_vector<const N: usize>(
        hf: &SafetensorsSource,
        name: &str,
        channel: usize,
    ) -> Result<[i64; N]> {
        let raw = hf.read_row_slice(name, channel, 1)?;
        ensure!(raw.len() == 8 * N, "invalid {name} row width");
        let (bytes, _) = raw.as_chunks::<8>();
        Ok(std::array::from_fn(|i| i64::from_le_bytes(bytes[i])))
    }
    let primes = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_primes", channel)?;
    let offsets = channel_vector::<DSV41_ENGRAM_HEADS>(&hf, "model.engram_offsets", channel)?;
    let multipliers = channel_vector(&hf, "model.engram_multipliers", channel)?;
    let pad_compressed = token_map[DSV41_ENGRAM_PAD_TOKEN_ID] as i64;
    let mut rows = 0i64;
    for (&offset, &prime) in offsets.iter().zip(&primes) {
        ensure!(
            prime > 0 && offset >= 0,
            "invalid Engram offset or prime for layer {layer}"
        );
        rows = rows.max(
            offset
                .checked_add(prime)
                .context("Engram row count overflow")?,
        );
    }
    let row_src = open_engram_rows(&row_path, layer, rows as u64)?;
    let (codec, row_bias) = (row_src.codec, row_src.row_bias);
    let slots_cap = max_slots.max(128) + 8;
    let pinned_bytes = DSV41_ENGRAM_PINNED_TOKENS * DSV41_ENGRAM_HEADS * codec.row_bytes();
    let mut pinned_slots = Vec::with_capacity(DSV41_ENGRAM_PINNED_SLOTS);
    for _ in 0..DSV41_ENGRAM_PINNED_SLOTS {
        if let Ok(b) = PinnedBuf::filled(pinned_bytes, 0u8) {
            pinned_slots.push(Arc::new(b));
        }
    }
    let cache = Mutex::new(EngramChannelCache {
        base_seq: 0,
        rank_seq: [0u64; 8],
        commit_seq: 0,
        rank_commit_seq: [0u64; 8],
        pending: VecDeque::new(),
        histories: vec![[-1i64; 3]; slots_cap],
        verify_prev_hist: vec![[-1i64; 3]; slots_cap],
        verify_comp: vec![[-1i64; 8]; slots_cap],
        verify_len: vec![0usize; slots_cap],
        next_pinned_slot: 0,
        pinned_slots,
    });
    let ram_pool = Arc::new(EngramRamPool::from_env(layer, &row_src, rows as u64));
    let cache_bits = engram_cache_bits();
    info!(
        layer,
        row_bias,
        rows,
        ?codec,
        cache_bits,
        path = %row_src.path.display(),
        offset = row_src.base,
        "loaded DeepSeek-V4.1 Engram"
    );
    let host = Arc::new(SharedEngramHost {
        token_map,
        primes,
        offsets,
        multipliers,
        pad_compressed,
        sources: Arc::clone(sources),
        channel,
        rows: Arc::new(row_src),
        codec,
        row_bias,
        small_path,
        cache,
        pread_pool: Arc::new(EngramPreadPool::new(DSV41_ENGRAM_PREAD_THREADS)?),
        ram_cache: Arc::new(Mutex::new(EngramRowRamCache::new(
            codec.row_bytes(),
            cache_bits,
        ))),
        ram_pool,
        late: Mutex::new(None),
        readahead: Mutex::new(None),
    });
    host.start_readahead_from_env()?;
    order::check_env(channel)?;
    hosts.push(Arc::downgrade(&host));
    Ok(host)
}

/// Rows (in the layer's own table) of the 24 Engram heads for each token of one sequence
/// chunk, as DeepSeek's `inference/engram.py` (`NgramHashState.forward`) computes them:
/// head `8 * (n - 2) + j` hashes the n-gram ending at the token (n = 2, 3, 4) as the XOR of
/// `compressed_id * multiplier[lag]` over its tokens, `% primes[h] + offsets[h]`.
/// `comp` holds the chunk's compressed ids, `hist` the three before it (oldest first); `-1`
/// (sequence start, image token) blocks the look-back there and in front of it, and blocked
/// tokens hash as `pad_c`. Writes `comp.len() * 24` rows into `out`.
pub(super) fn engram_row_ids(
    comp: &[i64],
    hist: [i64; 3],
    pad_c: i64,
    mults: &[i64; 4],
    primes: &[i64; DSV41_ENGRAM_HEADS],
    offsets: &[i64; DSV41_ENGRAM_HEADS],
    out: &mut [u64],
) {
    debug_assert_eq!(out.len(), comp.len() * DSV41_ENGRAM_HEADS);
    for (i, tok_out) in out.chunks_exact_mut(DSV41_ENGRAM_HEADS).enumerate() {
        let mut blocked = false;
        let mut prods = [0i64; 4];
        for lag in 0..4usize {
            let at = (i as isize) - (lag as isize);
            let cur = if at >= 0 {
                comp[at as usize]
            } else if at >= -3 {
                hist[(at + 3) as usize]
            } else {
                -1
            };
            if cur == -1 {
                blocked = true;
            }
            let eff = if blocked { pad_c } else { cur };
            prods[lag] = eff.wrapping_mul(mults[lag]);
        }
        for (h, r) in tok_out.iter_mut().enumerate() {
            let mut val = prods[0] ^ prods[1];
            if h >= 8 {
                val ^= prods[2];
            }
            if h >= 16 {
                val ^= prods[3];
            }
            *r = (val.rem_euclid(primes[h]) + offsets[h]) as u64;
        }
    }
}

impl SharedEngramHost {
    #[cfg(test)]
    pub(super) fn start_fetch_for_step(
        &self,
        rank: usize,
        tp_size: usize,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
    ) -> Result<EngramTicket> {
        Ok(self
            .start_fetch(rank, tp_size, input, padded_tokens, async_bg, false, None)?
            .0)
    }

    /// The channel's late ring (created by the first rank that asks).
    pub(super) fn enable_late(&self, tp_size: usize) -> Result<Arc<LateRing>> {
        let mut g = self
            .late
            .lock()
            .map_err(|_| anyhow::anyhow!("late ring mutex"))?;
        if let Some(r) = g.as_ref() {
            return Ok(Arc::clone(r));
        }
        let r = Arc::new(new_late_ring(self.codec.row_bytes(), tp_size, true)?);
        *g = Some(Arc::clone(&r));
        Ok(r)
    }

    /// `late`: the step's rows go to a late ring slot when it fits (returned arm, same for every
    /// rank of the step); otherwise, and with `late` off, to the ticket's payload as before.
    /// `after`: read once that fetch of the same step is done (`order.rs`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn start_fetch(
        &self,
        rank: usize,
        tp_size: usize,
        input: &StepInput,
        padded_tokens: usize,
        async_bg: bool,
        late: bool,
        after: Option<&order::FetchAfter<'_>>,
    ) -> Result<(EngramTicket, Option<LateArm>)> {
        ensure!(
            (1..=8).contains(&tp_size) && rank < tp_size,
            "invalid Engram TP rank/size: rank={rank}, tp_size={tp_size}"
        );
        let mut guard = self
            .cache
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram channel mutex poisoned"))?;
        let full_mask: u8 = if tp_size >= 8 {
            0xFF
        } else {
            ((1u16 << tp_size) - 1) as u8
        };
        let seq = guard.rank_seq[rank];
        let idx = seq.checked_sub(guard.base_seq).ok_or_else(|| {
            anyhow::anyhow!(
                "Engram rank {rank} step seq {seq} behind queue base_seq {}",
                guard.base_seq
            )
        })? as usize;
        ensure!(
            idx <= guard.pending.len(),
            "Engram rank {rank} step seq {seq} skipped ahead (base={}, pending={})",
            guard.base_seq,
            guard.pending.len()
        );

        if idx == guard.pending.len() {
            for &slot in &input.reset_state_slots {
                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    guard.histories[slot as usize] = [-1i64; 3];
                }
            }

            let num_tokens = input.num_tokens as usize;
            let total_tokens = padded_tokens.max(num_tokens);
            let mut row_ids = vec![0u64; num_tokens * DSV41_ENGRAM_HEADS];
            let vocab = self.token_map.len();
            let primes = &self.primes;
            let offsets = &self.offsets;
            let mults = &self.multipliers;
            let pad_c = self.pad_compressed;

            for s in 0..(input.num_seqs as usize) {
                let first = input.query_start_loc[s] as usize;
                let end = input.query_start_loc[s + 1] as usize;
                if end <= first {
                    continue;
                }
                let slot = input.state_slots.get(s).copied().unwrap_or(-1);
                let start_pos = input.positions[first];
                let hist = if start_pos <= 0 || slot < 0 || (slot as usize) >= guard.histories.len()
                {
                    [-1i64; 3]
                } else if let Some(&seed_toks) = input.engram_prefix_seeds.get(s)
                    && seed_toks.iter().any(|&t| t >= 0)
                {
                    // Always honor scheduler-provided prefix-tail seeds so prefix-cache hits
                    // reusing a previously occupied state_slot never inherit stale Engram history.
                    let map_tok = |tid: i32| -> i64 {
                        if tid < 0 {
                            -1i64
                        } else if (tid as usize) < vocab {
                            self.token_map[tid as usize] as i64
                        } else {
                            pad_c
                        }
                    };
                    [
                        map_tok(seed_toks[0]),
                        map_tok(seed_toks[1]),
                        map_tok(seed_toks[2]),
                    ]
                } else {
                    guard.histories[slot as usize]
                };

                let seq_n = end - first;
                let mut comp = Vec::with_capacity(seq_n);
                for &tid in &input.token_ids[first..end] {
                    let c = if tid >= 0 && (tid as usize) < vocab {
                        self.token_map[tid as usize] as i64
                    } else {
                        pad_c
                    };
                    comp.push(c);
                }

                // Save pre-verify history & compressed tokens for exact DSpark5 rollback (seq_n <= 8).
                if slot >= 0 && (slot as usize) < guard.histories.len() && seq_n <= 8 {
                    let su = slot as usize;
                    guard.verify_prev_hist[su] = hist;
                    guard.verify_len[su] = seq_n;
                    guard.verify_comp[su][..seq_n].copy_from_slice(&comp[..seq_n]);
                }

                engram_row_ids(
                    &comp,
                    hist,
                    pad_c,
                    mults,
                    primes,
                    offsets,
                    &mut row_ids[first * DSV41_ENGRAM_HEADS..end * DSV41_ENGRAM_HEADS],
                );

                if slot >= 0 && (slot as usize) < guard.histories.len() {
                    let new_hist: [i64; 3] = std::array::from_fn(|col| {
                        let at = (seq_n as isize) - 3 + (col as isize);
                        if at >= 0 {
                            comp[at as usize]
                        } else if at >= -3 {
                            hist[(at + 3) as usize]
                        } else {
                            -1
                        }
                    });
                    guard.histories[slot as usize] = new_hist;
                }
            }

            let total_bytes = total_tokens * DSV41_ENGRAM_HEADS * self.codec.row_bytes();
            let ring = late
                .then(|| self.late.lock().ok().and_then(|g| g.clone()))
                .flatten();
            let late_arm = ring.as_ref().and_then(|r| r.assign(seq + 1, total_bytes));
            let pinned_slot = if late_arm.is_none()
                && !guard.pinned_slots.is_empty()
                && total_bytes <= guard.pinned_slots[0].len()
            {
                let n_slots = guard.pinned_slots.len();
                let chosen = (0..n_slots).find_map(|off| {
                    let slot_idx = (guard.next_pinned_slot + off) % n_slots;
                    (Arc::strong_count(&guard.pinned_slots[slot_idx]) == 1).then_some(slot_idx)
                });
                if let Some(slot_idx) = chosen {
                    guard.next_pinned_slot = (slot_idx + 1) % n_slots;
                    Some(Arc::clone(&guard.pinned_slots[slot_idx]))
                } else {
                    None
                }
            } else {
                None
            };

            let ticket: EngramTicket =
                Arc::new((Mutex::new(EngramTicketState::Pending), Condvar::new()));
            let pread_pool = Arc::clone(&self.pread_pool);
            let ram_cache = Arc::clone(&self.ram_cache);
            let ram_pool = Arc::clone(&self.ram_pool);
            let rows_c = Arc::clone(&self.rows);
            let ticket_c = Arc::clone(&ticket);

            let step_fetch = self.readahead_step_fetch(); // stops a running read-ahead; None when off
            let held = after.map(order::FetchAfter::hold);
            let run_fill = move || {
                let (_step_fetch, held) = (step_fetch, held);
                if let Some(first) = &held {
                    first.wait(num_tokens);
                }
                let res = if let (Some(arm), Some(ring)) = (late_arm, ring) {
                    ring.fill(arm, |dst| {
                        fill_engram_rows_cached(
                            &pread_pool,
                            &ram_cache,
                            &ram_pool,
                            &rows_c,
                            &row_ids,
                            dst,
                        )
                    })
                    .map(|()| EngramPayload::Late)
                } else if let Some(pbuf) = pinned_slot {
                    // Rotating 4-slot pinned ring guarantees disjoint slot ownership.
                    let dst = pbuf.as_host_mut_ptr().write_slice::<u8>(total_bytes);
                    fill_engram_rows_cached(
                        &pread_pool,
                        &ram_cache,
                        &ram_pool,
                        &rows_c,
                        &row_ids,
                        dst,
                    )
                    .map(|()| EngramPayload::Pinned {
                        buf: pbuf,
                        len: total_bytes,
                    })
                } else {
                    let mut raw = vec![0u8; total_bytes];
                    fill_engram_rows_cached(
                        &pread_pool,
                        &ram_cache,
                        &ram_pool,
                        &rows_c,
                        &row_ids,
                        &mut raw,
                    )
                    .map(|()| EngramPayload::Heap(Arc::new(raw)))
                };
                let (mu, cv) = &*ticket_c;
                if let Ok(mut st) = mu.lock() {
                    *st = match res {
                        Ok(p) => EngramTicketState::Ready(p),
                        Err(e) => EngramTicketState::Err(e.to_string()),
                    };
                    cv.notify_all();
                }
            };

            if async_bg {
                self.pread_pool.spawn(run_fill);
            } else {
                run_fill();
            }

            guard.pending.push_back(PendingEngramTicket {
                seen_ranks_mask: 0,
                ticket,
                late: late_arm,
            });
        }

        let entry = guard
            .pending
            .get_mut(idx)
            .ok_or_else(|| anyhow::anyhow!("missing Engram prefetch ticket at queue idx {idx}"))?;
        let rank_bit = 1u8 << rank;
        ensure!(
            (entry.seen_ranks_mask & rank_bit) == 0,
            "Engram rank {rank} already consumed step seq {seq}"
        );
        entry.seen_ranks_mask |= rank_bit;
        let out = (Arc::clone(&entry.ticket), entry.late);
        guard.rank_seq[rank] = seq + 1;
        while guard
            .pending
            .front()
            .is_some_and(|front| (front.seen_ranks_mask & full_mask) == full_mask)
        {
            guard.pending.pop_front();
            guard.base_seq += 1;
        }
        Ok(out)
    }

    pub(super) fn commit_verify_accept(
        &self,
        rank: usize,
        state_slots: &[i32],
        accept_lens: &[usize],
    ) {
        let Ok(mut guard) = self.cache.lock() else {
            return;
        };
        if rank >= guard.rank_commit_seq.len() {
            return;
        }
        let seq = guard.rank_commit_seq[rank];
        guard.rank_commit_seq[rank] = seq + 1;
        // Deduplicate across all TP ranks: whichever rank reaches commit `seq` first
        // applies the rollback exactly once before advancing `commit_seq`.
        if seq < guard.commit_seq {
            return;
        }
        guard.commit_seq = seq + 1;
        for (&slot, &acc_len) in state_slots.iter().zip(accept_lens.iter()) {
            if slot < 0 || (slot as usize) >= guard.histories.len() {
                continue;
            }
            let su = slot as usize;
            let eff = acc_len.min(guard.verify_len[su]);
            let prev = guard.verify_prev_hist[su];
            let new_hist: [i64; 3] = std::array::from_fn(|col| {
                let at = (eff as isize) - 3 + (col as isize);
                if at >= 0 {
                    guard.verify_comp[su][at as usize]
                } else if at >= -3 {
                    prev[(at + 3) as usize]
                } else {
                    -1
                }
            });
            guard.histories[su] = new_hist;
        }
    }
}

impl SharedEngramHost {
    /// Rows of `tokens[s]` as the first token of the next step on state slot `slots[s]`, from
    /// the slot's committed history: the spec verify's row 0 (the last accepted token). Read-only;
    /// slots out of range are skipped.
    pub(super) fn first_row_ids(&self, slots: &[i32], tokens: &[i32]) -> Vec<u64> {
        let Ok(guard) = self.cache.lock() else {
            return Vec::new();
        };
        let mut ids = Vec::with_capacity(tokens.len() * DSV41_ENGRAM_HEADS);
        for (&slot, &tid) in slots.iter().zip(tokens) {
            if slot < 0 || (slot as usize) >= guard.histories.len() {
                continue;
            }
            let c = match usize::try_from(tid) {
                Ok(t) if t < self.token_map.len() => i64::from(self.token_map[t]),
                _ => self.pad_compressed,
            };
            let mut out = [0u64; DSV41_ENGRAM_HEADS];
            engram_row_ids(
                &[c],
                guard.histories[slot as usize],
                self.pad_compressed,
                &self.multipliers,
                &self.primes,
                &self.offsets,
                &mut out,
            );
            ids.extend_from_slice(&out);
        }
        ids
    }

    /// `ONECAT_DSV41_SPEC_ENGRAM_PREFETCH=1`: warms the RAM row cache with [`Self::first_row_ids`]
    /// on the pread pool and returns at once. Only the cache changes (exact rows read from the
    /// table); no ticket, history or step row is touched, so a step's rows are the same bytes.
    pub(super) fn prewarm_first_rows(&self, slots: &[i32], tokens: &[i32]) {
        let ids = self.first_row_ids(slots, tokens);
        if ids.is_empty() {
            return;
        }
        let pool = Arc::clone(&self.pread_pool);
        let (ram_cache, ram_pool) = (Arc::clone(&self.ram_cache), Arc::clone(&self.ram_pool));
        let rows = Arc::clone(&self.rows);
        self.pread_pool.spawn(move || {
            let _ = warm_engram_rows(&pool, &ram_cache, &ram_pool, &rows, &ids);
        });
    }
}

/// Reads `ids` through the cached fill into a scratch buffer: disk-read rows land in the RAM cache.
pub(super) fn warm_engram_rows(
    pool: &EngramPreadPool,
    ram_cache: &Mutex<EngramRowRamCache>,
    ram_pool: &EngramRamPool,
    rows: &EngramRows,
    ids: &[u64],
) -> Result<()> {
    let mut scratch = vec![0u8; ids.len() * rows.row_bytes()];
    fill_engram_rows_cached(pool, ram_cache, ram_pool, rows, ids, &mut scratch)
}

/// `unlock_before_copy` (ONECAT_DSV41_HOSTGAP=1): clone the ready payload (an `Arc`) and release the ticket lock
/// before the H2D copy, so the TP ranks sharing one ticket upload in parallel instead of one after another.
pub(super) fn wait_engram_ticket_and_upload(
    ticket: &EngramTicket,
    d_engram_raw: &DeviceBuffer,
    dma_ring: &EngramDmaRing,
    unlock_before_copy: bool,
    stream: OnecatStream,
) -> Result<()> {
    // Non-blockingly release completed pinned host payloads without stalling CPU behind GPU compute.
    dma_ring.drain_ready()?;
    let (mu, cv) = &**ticket;
    let mut guard = mu
        .lock()
        .map_err(|_| anyhow::anyhow!("Engram ticket mutex poisoned"))?;
    loop {
        match &*guard {
            EngramTicketState::Pending => {
                guard = cv
                    .wait(guard)
                    .map_err(|_| anyhow::anyhow!("Engram ticket condvar poisoned"))?;
            }
            EngramTicketState::Ready(payload) => {
                if unlock_before_copy {
                    let payload = payload.clone();
                    drop(guard);
                    return upload_engram_payload(&payload, d_engram_raw, dma_ring, stream);
                }
                return upload_engram_payload(payload, d_engram_raw, dma_ring, stream);
            }
            EngramTicketState::Err(msg) => {
                bail!("Engram async fetch failed: {msg}");
            }
        }
    }
}

fn upload_engram_payload(
    payload: &EngramPayload,
    d_engram_raw: &DeviceBuffer,
    dma_ring: &EngramDmaRing,
    stream: OnecatStream,
) -> Result<()> {
    ensure!(
        !matches!(payload, EngramPayload::Late),
        "Engram late rows have no host upload"
    );
    d_engram_raw.copy_from_host_slice(payload.as_slice(), stream)?;
    if matches!(payload, EngramPayload::Pinned { .. }) {
        dma_ring.record_pinned(payload, stream)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests;
