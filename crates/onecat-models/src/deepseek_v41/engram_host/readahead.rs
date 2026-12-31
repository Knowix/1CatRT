// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-readahead — Engram rows of the next prompt chunks, read while this chunk computes.
//
// Off by default. With `ONECAT_DSV41_ENGRAM_READAHEAD=1` every eager prefill step carries the next
// prompt tokens (`PromptLookahead`, at most 1,024 in all). After the step's own fetch was started, rank 0
// hands them to each Engram channel, and one background thread with its own read pool fills the shared
// RAM row cache with their rows. The next chunk's fetch then finds them there.
//
// - Exact bytes: rows are read by the same `EngramRows::read_row` and stored by the same cache `put` as
//   a step's own misses. A step still looks up every row itself and reads what is missing, so a wrong,
//   late or dropped read-ahead only costs time. No ticket, history or step row is touched.
// - Steps first: a step's fetch cancels the running read-ahead and none starts before that fetch is done.
//   What a fetch can still meet is at most one read per pool thread that the drive already has, and
//   cache lock holds of `LOCK_ROWS` rows. The scheduler sends no tokens while a request decodes, unless
//   `ONECAT_DSV41_ENGRAM_READAHEAD_WRITERS=1`: then a decode step's fetch stops what the chunk left, and the
//   next chunk reads the rest itself.
// - Cancellation: each request's cancel flag is checked before every read; a new step replaces the job.
// - Memory: one job (<= 1,024 tokens) and one scratch block (`BLOCK_TOKENS` x 24 rows) per channel.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use anyhow::{Result, bail};
use rayon::prelude::*;

use super::super::DeepseekV41Rank;
use super::super::engram_io::{EngramRowRamCache, EngramRows};
use super::super::engram_peer::EngramRamPool;
use super::super::types::{DSV41_ENGRAM_HEADS, DSV41_ENGRAM_PREAD_THREADS};
use super::{SharedEngramHost, engram_row_ids};

pub const ENV_ENGRAM_READAHEAD: &str = "ONECAT_DSV41_ENGRAM_READAHEAD";
/// Read ahead also while other requests decode (default off, needs [`ENV_ENGRAM_READAHEAD`]).
pub const ENV_ENGRAM_READAHEAD_WRITERS: &str = "ONECAT_DSV41_ENGRAM_READAHEAD_WRITERS";
/// Prompt tokens after the running chunk whose rows are read ahead (two 512-token chunks).
pub const DSV41_ENGRAM_READAHEAD_TOKENS: usize = 1_024;
/// Tokens per read block: the unit between two cache lookups.
const BLOCK_TOKENS: usize = 64;
/// Rows handled per hold of the shared cache lock.
const LOCK_ROWS: usize = 64;

/// The next prompt tokens of one sequence, after the rows of the step that carries them.
#[derive(Debug, Clone)]
pub struct PromptLookahead {
    /// The three tokens before `tokens` (oldest first, `-1` before the prompt start).
    pub before: [i32; 3],
    pub tokens: Vec<i32>,
    /// The request's cancel flag.
    pub cancel: Arc<AtomicBool>,
}

/// `None`, empty, `0` or `off` = off; `1` or `on` = on.
pub fn parse_engram_readahead(v: Option<&str>) -> Result<bool> {
    parse_switch(ENV_ENGRAM_READAHEAD, v)
}

fn parse_switch(name: &str, v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{name}={v}: expected 0 or 1"),
    }
}

/// `ONECAT_DSV41_ENGRAM_READAHEAD_WRITERS=1` (a bad value fails the model load when the read-ahead is on).
pub fn engram_readahead_writers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var(ENV_ENGRAM_READAHEAD_WRITERS).ok();
        parse_switch(ENV_ENGRAM_READAHEAD_WRITERS, v.as_deref()).unwrap_or(false)
    })
}

/// Tokens the scheduler sends with a prefill step: 0 = off (a bad value fails the model load).
pub fn engram_readahead_tokens() -> usize {
    static TOKENS: OnceLock<usize> = OnceLock::new();
    *TOKENS.get_or_init(|| {
        let v = std::env::var(ENV_ENGRAM_READAHEAD).ok();
        match parse_engram_readahead(v.as_deref()) {
            Ok(true) => DSV41_ENGRAM_READAHEAD_TOKENS,
            _ => 0,
        }
    })
}

/// Compressed token ids of one sequence's window.
struct Span {
    hist: [i64; 3],
    comp: Vec<i64>,
    cancel: Arc<AtomicBool>,
}

struct Job {
    spans: Vec<Span>,
    stop: AtomicBool,
}

impl Job {
    fn stopped(&self, span: &Span) -> bool {
        self.stop.load(Ordering::Acquire) || span.cancel.load(Ordering::Acquire)
    }
}

/// What the background thread did so far (evidence for the log and the tests).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ReadaheadStats {
    pub(super) jobs: u64,
    pub(super) stopped: u64,
    /// Rows read from the table and put into the cache.
    pub(super) rows: u64,
    pub(super) already_cached: u64,
    pub(super) read_errors: u64,
}

#[derive(Default)]
struct State {
    queued: Option<Arc<Job>>,
    active: Option<Arc<Job>>,
    /// Step fetches running now.
    fetches: usize,
    shutdown: bool,
    stats: ReadaheadStats,
}

impl State {
    fn stop_jobs(&mut self) {
        self.queued = None;
        if let Some(job) = &self.active {
            job.stop.store(true, Ordering::Release);
        }
    }
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// Held for as long as a step's fetch runs; read-ahead waits for the last one to drop.
pub(super) struct StepFetchGuard(Arc<Shared>);

impl Drop for StepFetchGuard {
    fn drop(&mut self) {
        self.0.lock().fetches -= 1;
        self.0.changed.notify_all();
    }
}

/// One channel's read-ahead thread. Dropping it stops the job and joins the thread.
pub(super) struct EngramReadahead {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Drop for EngramReadahead {
    fn drop(&mut self) {
        {
            let mut st = self.shared.lock();
            st.shutdown = true;
            st.stop_jobs();
        }
        self.shared.changed.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl EngramReadahead {
    fn spawn(reader: Reader) -> Result<Self> {
        let shared = Arc::new(Shared::default());
        let for_thread = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("engram-ahead".into())
            .spawn(move || run_jobs(&for_thread, &reader))?;
        Ok(Self {
            shared,
            thread: Some(thread),
        })
    }

    /// A step's fetch begins: cancels the read-ahead and holds back the next one until the guard drops.
    pub(super) fn step_fetch(&self) -> StepFetchGuard {
        let mut st = self.shared.lock();
        st.stop_jobs();
        st.fetches += 1;
        StepFetchGuard(Arc::clone(&self.shared))
    }

    /// Replaces the current job; no spans = cancel only.
    fn post(&self, spans: Vec<Span>) {
        let mut st = self.shared.lock();
        st.stop_jobs();
        if !spans.is_empty() {
            st.queued = Some(Arc::new(Job {
                spans,
                stop: AtomicBool::new(false),
            }));
        }
        drop(st);
        self.shared.changed.notify_all();
    }

    #[cfg(test)]
    pub(super) fn stats(&self) -> ReadaheadStats {
        self.shared.lock().stats
    }

    /// Waits until no job is queued or running.
    #[cfg(test)]
    pub(super) fn wait_idle(&self) -> ReadaheadStats {
        let mut st = self.shared.lock();
        while st.queued.is_some() || st.active.is_some() {
            st = self
                .shared
                .changed
                .wait(st)
                .unwrap_or_else(PoisonError::into_inner);
        }
        st.stats
    }
}

fn run_jobs(shared: &Shared, reader: &Reader) {
    let mut scratch = Vec::new();
    loop {
        let job = {
            let mut st = shared.lock();
            loop {
                if st.shutdown {
                    return;
                }
                if st.fetches == 0
                    && let Some(job) = st.queued.take()
                {
                    st.active = Some(Arc::clone(&job));
                    break job;
                }
                st = shared
                    .changed
                    .wait(st)
                    .unwrap_or_else(PoisonError::into_inner);
            }
        };
        let done = reader.run(&job, &mut scratch);
        let mut st = shared.lock();
        st.active = None;
        let s = &mut st.stats;
        s.jobs += 1;
        s.stopped += done.stopped;
        s.rows += done.rows;
        s.already_cached += done.already_cached;
        s.read_errors += done.read_errors;
        drop(st);
        shared.changed.notify_all();
        tracing::info!(
            channel = reader.channel,
            tokens = job.spans.iter().map(|s| s.comp.len()).sum::<usize>(),
            rows = done.rows,
            already_cached = done.already_cached,
            read_errors = done.read_errors,
            stopped = done.stopped != 0,
            "Engram read-ahead"
        );
    }
}

/// What the thread needs of the host (no reference back to it).
struct Reader {
    channel: usize,
    primes: [i64; DSV41_ENGRAM_HEADS],
    offsets: [i64; DSV41_ENGRAM_HEADS],
    multipliers: [i64; 4],
    pad_compressed: i64,
    pool: rayon::ThreadPool,
    rows: Arc<EngramRows>,
    ram_cache: Arc<Mutex<EngramRowRamCache>>,
    ram_pool: Arc<EngramRamPool>,
}

impl Reader {
    fn run(&self, job: &Job, scratch: &mut Vec<u8>) -> ReadaheadStats {
        let mut done = ReadaheadStats::default();
        for span in &job.spans {
            for at in (0..span.comp.len()).step_by(BLOCK_TOKENS) {
                if job.stopped(span) {
                    done.stopped = 1;
                    break;
                }
                let mut ids = self.block_ids(span, at);
                let wanted = ids.len();
                self.drop_cached(&mut ids);
                done.already_cached += (wanted - ids.len()) as u64;
                let (read, failed) = self.read_block(job, span, &ids, scratch);
                done.rows += read;
                done.read_errors += failed;
            }
        }
        if job.stop.load(Ordering::Acquire) {
            done.stopped = 1;
        }
        done
    }

    /// Unique rows of the block's tokens in table order.
    fn block_ids(&self, span: &Span, at: usize) -> Vec<u64> {
        let end = (at + BLOCK_TOKENS).min(span.comp.len());
        let hist = std::array::from_fn(|i| match (at + i).checked_sub(3) {
            Some(j) => span.comp[j],
            None => span.hist[at + i],
        });
        let mut ids = vec![0u64; (end - at) * DSV41_ENGRAM_HEADS];
        engram_row_ids(
            &span.comp[at..end],
            hist,
            self.pad_compressed,
            &self.multipliers,
            &self.primes,
            &self.offsets,
            &mut ids,
        );
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    fn drop_cached(&self, ids: &mut Vec<u64>) {
        let slab = self.ram_pool.local_slab.as_deref();
        let mut missing = Vec::with_capacity(ids.len());
        for part in ids.chunks(LOCK_ROWS) {
            let Ok(cache) = self.ram_cache.lock() else {
                break;
            };
            missing.extend(
                part.iter().copied().filter(|&r| {
                    cache.get(r).is_none() && slab.and_then(|s| s.get_row(r)).is_none()
                }),
            );
        }
        *ids = missing;
    }

    /// Reads `ids` and caches every row that arrived before a stop. Returns (rows cached, read errors).
    fn read_block(&self, job: &Job, span: &Span, ids: &[u64], scratch: &mut Vec<u8>) -> (u64, u64) {
        let rb = self.rows.row_bytes();
        scratch.resize(ids.len() * rb, 0);
        // `None` = not read (stopped), `Some(ok)` = read finished.
        let got: Vec<Option<bool>> = self.pool.install(|| {
            scratch
                .par_chunks_mut(rb)
                .zip(ids)
                .map(|(dst, &id)| (!job.stopped(span)).then(|| self.rows.read_row(id, dst).is_ok()))
                .collect()
        });
        let mut cached = 0;
        for (k, part) in ids.chunks(LOCK_ROWS).enumerate() {
            let Ok(mut cache) = self.ram_cache.lock() else {
                break;
            };
            for (i, &id) in part.iter().enumerate() {
                let at = k * LOCK_ROWS + i;
                if got[at] == Some(true) {
                    cache.put(id, &scratch[at * rb..(at + 1) * rb]);
                    cached += 1;
                }
            }
        }
        let failed = got.iter().filter(|g| **g == Some(false)).count() as u64;
        (cached, failed)
    }
}

impl SharedEngramHost {
    /// Host load: starts the channel's read-ahead thread when the flag is on (the ranks share the host).
    pub(super) fn start_readahead_from_env(&self) -> Result<()> {
        let v = std::env::var(ENV_ENGRAM_READAHEAD).ok();
        if parse_engram_readahead(v.as_deref())? {
            let w = std::env::var(ENV_ENGRAM_READAHEAD_WRITERS).ok();
            let writers = parse_switch(ENV_ENGRAM_READAHEAD_WRITERS, w.as_deref())?;
            self.start_readahead(DSV41_ENGRAM_PREAD_THREADS)?;
            tracing::info!(
                channel = self.channel,
                tokens = DSV41_ENGRAM_READAHEAD_TOKENS,
                threads = DSV41_ENGRAM_PREAD_THREADS,
                writers,
                "DeepSeek-V4.1 Engram read-ahead armed ({ENV_ENGRAM_READAHEAD})"
            );
        }
        Ok(())
    }

    pub(super) fn start_readahead(&self, threads: usize) -> Result<()> {
        let mut slot = self
            .readahead
            .lock()
            .map_err(|_| anyhow::anyhow!("Engram read-ahead mutex poisoned"))?;
        if slot.is_some() {
            return Ok(());
        }
        if self.ram_pool.peer.is_some() {
            bail!(
                "{ENV_ENGRAM_READAHEAD}=1 reads rows from the local table only (Engram peer is set)"
            );
        }
        *slot = Some(EngramReadahead::spawn(self.reader(threads)?)?);
        Ok(())
    }

    fn reader(&self, threads: usize) -> Result<Reader> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|tid| format!("engram-ahead-{tid}"))
            .build()?;
        Ok(Reader {
            channel: self.channel,
            primes: self.primes,
            offsets: self.offsets,
            multipliers: self.multipliers,
            pad_compressed: self.pad_compressed,
            pool,
            rows: Arc::clone(&self.rows),
            ram_cache: Arc::clone(&self.ram_cache),
            ram_pool: Arc::clone(&self.ram_pool),
        })
    }

    /// `None` with the read-ahead off: the step's fetch is the same as without this file.
    pub(super) fn readahead_step_fetch(&self) -> Option<StepFetchGuard> {
        let slot = self.readahead.lock().ok()?;
        slot.as_ref().map(EngramReadahead::step_fetch)
    }

    /// Replaces the read-ahead job with the rows of `next` (none = stop). No-op when off.
    pub(super) fn read_ahead(&self, next: &[PromptLookahead]) {
        let Ok(slot) = self.readahead.lock() else {
            return;
        };
        let Some(ra) = slot.as_ref() else {
            return;
        };
        ra.post(self.spans(next));
    }

    /// Compressed ids as a step maps its prefix seed and its tokens (`start_fetch`).
    fn spans(&self, next: &[PromptLookahead]) -> Vec<Span> {
        let known = |t: i32| usize::try_from(t).ok().and_then(|t| self.token_map.get(t));
        next.iter()
            .filter(|s| !s.tokens.is_empty() && !s.cancel.load(Ordering::Acquire))
            .map(|s| Span {
                hist: s.before.map(|t| match known(t) {
                    Some(&c) => i64::from(c),
                    None if t < 0 => -1,
                    None => self.pad_compressed,
                }),
                comp: s
                    .tokens
                    .iter()
                    .map(|&t| known(t).map_or(self.pad_compressed, |&c| i64::from(c)))
                    .collect(),
                cancel: Arc::clone(&s.cancel),
            })
            .collect()
    }
}

impl DeepseekV41Rank {
    /// Rank 0, right after `prepare_step` started the step's own fetches. The other ranks cannot finish
    /// the step without rank 0's forward, so no later step's fetch can come before this job.
    pub(in super::super) fn engram_read_ahead(&self, next: &[PromptLookahead]) {
        if self.rank != 0 {
            return;
        }
        for channel in &self.engram_channels {
            channel.host.read_ahead(next);
        }
    }
}

#[cfg(test)]
#[path = "readahead_race_tests.rs"]
mod readahead_race_tests;
#[cfg(test)]
#[path = "readahead_tests.rs"]
mod readahead_tests;
