// SPDX-License-Identifier: Apache-2.0
// 1CatRT V2 — DeepSeek-V4.1 W15 #1: mHC Sinkhorn on a side stream (`ONECAT_DSV41_MHC_SINK_ASYNC=1`).
//
// The proj80 decode transition (H = 5120, 1 <= M <= 64, no LL-AR fusion) normally ends with one
// reduce kernel whose warp 0 runs the 20-iteration Sinkhorn (~10 us) while warps 1..7 write the
// collapse output. Only the collapse output (`d_block_in`) is needed at once; the Sinkhorn outputs
// (`pre`, `post`, `comb`) are read by the NEXT mHC op, one attention or MoE block later. With the
// flag on, the transition runs as three kernels (`onecat_hc_transition80_part_fp32`):
//
//   main: part 0 (expand/collapse/projection) -> record FORK -> part 2 (collapse scale) -> block...
//   side:                 wait FORK -> part 1 (Sinkhorn) -> record DONE
//   main: ... -> JOIN (wait DONE) before the next mHC op / the head / the end of the forward
//
// Parts 1 + 2 are the fused reduce split value for value (same bits). Ordering rules, all kept by
// `transition` + `join` below (CPU-checked by the happens-before test at the end of this file):
//   - part 1 starts after part 0 (it reads part 0's partials);
//   - every reader of pre/post/comb and every later writer of the partials workspace is a later
//     mHC op on the main stream, and each of them calls `join` first;
//   - the forward joins before it returns (graph capture must end with the side stream joined).
//
// W15 #2 (`ONECAT_DSV41_MHC_FUSE_COLLAPSE=N`, only with #1): for M <= N, part 0 and part 2 run as
// one launch (`onecat_hc_transition80_tail_fp32`, "part 3"): the last of each tile's 80 CTAs
// writes the collapse output with part 2's statements. One launch less on the main stream per
// transition; same ordering rules (part 3 = part 0 + part 2 in the model below).
// Default (flags unset): `None`, no stream, no events, the fused kernel path is unchanged.

use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::Result;
use onecat_ops::mem as ops_mem;
use onecat_ops::mhc as ops_mhc;
use onecat_ops::{
    DeviceBuffer, DeviceMutPtr, Event, OnecatHcTransitionDesc, OnecatStream, Session, Stream,
};

/// Which stream an operation is issued on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Lane {
    Main,
    Side,
}

/// The two events of the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Ev {
    Fork,
    Done,
}

/// What `transition` / `join` issue. The CUDA executor below and the CPU test model both implement it.
pub(super) trait SinkExec {
    /// Launch transition part 0/1/2 (3 = 0 + 2 in one launch) on `lane`. `Ok(false)` = shape
    /// unsupported, nothing launched (only possible for the first part, checked before anything
    /// else is issued).
    fn part(&mut self, part: i32, lane: Lane) -> Result<bool>;
    fn record(&mut self, ev: Ev, lane: Lane) -> Result<()>;
    fn wait(&mut self, lane: Lane, ev: Ev) -> Result<()>;
}

/// Main stream waits for the last side-stream Sinkhorn, if one is outstanding.
pub(super) fn join<E: SinkExec>(ex: &mut E, pending: &AtomicBool) -> Result<()> {
    if pending.swap(false, Ordering::AcqRel) {
        ex.wait(Lane::Main, Ev::Done)?;
    }
    Ok(())
}

/// One decode transition with the Sinkhorn forked to the side stream. Joins any earlier Sinkhorn
/// first (part 0 reads the previous post/comb/pre and overwrites the partials). `tail` = part 0 and
/// part 2 as one launch (part 3, W15 #2). `Ok(false)` = unsupported shape: nothing issued except
/// the join; the caller runs the fused path.
pub(super) fn transition<E: SinkExec>(
    ex: &mut E,
    pending: &AtomicBool,
    tail: bool,
) -> Result<bool> {
    join(ex, pending)?;
    if !ex.part(if tail { 3 } else { 0 }, Lane::Main)? {
        return Ok(false);
    }
    ex.record(Ev::Fork, Lane::Main)?;
    ex.wait(Lane::Side, Ev::Fork)?;
    ex.part(1, Lane::Side)?;
    ex.record(Ev::Done, Lane::Side)?;
    pending.store(true, Ordering::Release);
    if !tail {
        ex.part(2, Lane::Main)?;
    }
    Ok(true)
}

/// Per-rank state of `ONECAT_DSV41_MHC_SINK_ASYNC=1`.
pub(super) struct MhcSinkAsync {
    stream: Stream,
    ev_fork: Event,
    ev_done: Event,
    pending: AtomicBool,
    /// W15 #2: 8 zeroed u32 tile counters of the tail kernel (`None` = #2 off).
    tail_counters: Option<DeviceBuffer>,
    /// W15 #2: largest step (tokens) that uses the tail kernel.
    tail_max_tokens: i32,
}

impl MhcSinkAsync {
    /// `Some` only when `ONECAT_DSV41_MHC_SINK_ASYNC=1`. `ONECAT_DSV41_MHC_FUSE_COLLAPSE=N`
    /// (1..=64, default unset = off) adds W15 #2 for steps of at most N tokens.
    pub(super) fn from_env(sess: &Session) -> Result<Option<Self>> {
        if std::env::var("ONECAT_DSV41_MHC_SINK_ASYNC").as_deref() != Ok("1") {
            return Ok(None);
        }
        let tail = std::env::var("ONECAT_DSV41_MHC_FUSE_COLLAPSE")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .filter(|v| (1..=64).contains(v));
        Self::new(sess, tail).map(Some)
    }

    /// Side stream (high priority: its one-CTA Sinkhorn should not queue behind the next block's
    /// GEMV CTAs) + fork/done events (no timing), nothing outstanding. `tail_max_tokens`: W15 #2.
    pub(super) fn new(sess: &Session, tail_max_tokens: Option<i32>) -> Result<Self> {
        let stream = Stream::new(sess, true)?;
        let tail_counters = match tail_max_tokens {
            Some(_) => {
                let b = sess.alloc_buffer(256)?;
                ops_mem::memset_async(DeviceMutPtr::from_buf(&b), 0, 256, stream.raw())?;
                stream.sync()?;
                Some(b)
            }
            None => None,
        };
        Ok(Self {
            stream,
            ev_fork: Event::new(sess, false)?,
            ev_done: Event::new(sess, false)?,
            pending: AtomicBool::new(false),
            tail_counters,
            tail_max_tokens: tail_max_tokens.unwrap_or(0),
        })
    }

    fn exec<'a>(
        &'a self,
        desc: Option<&'a OnecatHcTransitionDesc>,
        main: OnecatStream,
    ) -> CudaExec<'a> {
        CudaExec {
            st: self,
            desc,
            main,
        }
    }

    /// See [`transition`]. `Ok(false)`: the caller runs the fused transition (already joined).
    pub(super) fn transition(
        &self,
        desc: &OnecatHcTransitionDesc,
        main: OnecatStream,
    ) -> Result<bool> {
        let tail = self.tail_counters.is_some() && desc.num_tokens <= self.tail_max_tokens;
        transition(&mut self.exec(Some(desc), main), &self.pending, tail)
    }

    /// See [`join`]. Call before every mHC op that is not a `transition`, before the head / PP
    /// egress / drafter, and before the forward returns.
    pub(super) fn join(&self, main: OnecatStream) -> Result<()> {
        join(&mut self.exec(None, main), &self.pending)
    }

    /// Start of a forward: an outstanding Sinkhorn here means an earlier forward failed before its
    /// final join. Wait for it on the host (never a cross-capture stream wait).
    pub(super) fn reset(&self) -> Result<()> {
        if self.pending.swap(false, Ordering::AcqRel) {
            self.ev_done.sync()?;
        }
        Ok(())
    }
}

struct CudaExec<'a> {
    st: &'a MhcSinkAsync,
    desc: Option<&'a OnecatHcTransitionDesc>,
    main: OnecatStream,
}

impl CudaExec<'_> {
    fn raw(&self, lane: Lane) -> OnecatStream {
        match lane {
            Lane::Main => self.main,
            Lane::Side => self.st.stream.raw(),
        }
    }
    fn event(&self, ev: Ev) -> &Event {
        match ev {
            Ev::Fork => &self.st.ev_fork,
            Ev::Done => &self.st.ev_done,
        }
    }
}

impl SinkExec for CudaExec<'_> {
    fn part(&mut self, part: i32, lane: Lane) -> Result<bool> {
        let desc = self
            .desc
            .ok_or_else(|| anyhow::anyhow!("mhc_async: transition part without a desc"))?;
        let ok = match (part, &self.st.tail_counters) {
            (3, Some(c)) => {
                ops_mhc::hc_transition80_tail_fp32(desc, DeviceMutPtr::from_buf(c), self.raw(lane))?
            }
            (3, None) => anyhow::bail!("mhc_async: tail part without counters"),
            _ => ops_mhc::hc_transition80_part_fp32(desc, part, self.raw(lane))?,
        };
        anyhow::ensure!(
            ok || part == 0 || part == 3,
            "mhc_async: part {part} unsupported after the first part"
        );
        Ok(ok)
    }
    fn record(&mut self, ev: Ev, lane: Lane) -> Result<()> {
        ops_mem::event_record(self.event(ev), self.raw(lane))
    }
    fn wait(&mut self, lane: Lane, ev: Ev) -> Result<()> {
        ops_mem::stream_wait_event(self.raw(lane), self.event(ev))
    }
}

#[cfg(test)]
mod tests {
    //! CPU model of the two streams: vector clocks per stream, events carry the clock of their
    //! record, a wait merges it. Two kernels touching the same buffer, at least one writing, must
    //! be ordered by happens-before; the test fails on any unordered pair.
    use super::*;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum Buf {
        Partials,
        Hidden,
        Cbuf,
        BlockIn,
        BlockOut,
        PrePostComb,
    }

    struct Kernel {
        name: String,
        lane: Lane,
        vc: [u64; 2],
        reads: Vec<Buf>,
        writes: Vec<Buf>,
    }

    #[derive(Default)]
    struct Model {
        vc: [[u64; 2]; 2],
        ev: [Option<[u64; 2]>; 2],
        kernels: Vec<Kernel>,
        unsupported: bool,
        /// W15 #2: transitions use part 3 (0 + 2 in one launch).
        tail: bool,
        tag: String,
    }

    fn li(l: Lane) -> usize {
        match l {
            Lane::Main => 0,
            Lane::Side => 1,
        }
    }
    fn ei(e: Ev) -> usize {
        match e {
            Ev::Fork => 0,
            Ev::Done => 1,
        }
    }

    impl Model {
        fn kernel(&mut self, name: &str, lane: Lane, reads: &[Buf], writes: &[Buf]) {
            let l = li(lane);
            self.vc[l][l] += 1;
            self.kernels.push(Kernel {
                name: format!("{}{}", self.tag, name),
                lane,
                vc: self.vc[l],
                reads: reads.to_vec(),
                writes: writes.to_vec(),
            });
        }
        /// A whole attention or MoE block on the main stream (reads the collapse output, writes the block output).
        fn block(&mut self, name: &str) {
            self.kernel(name, Lane::Main, &[Buf::BlockIn], &[Buf::BlockOut]);
        }
        /// Any other mHC op (mixes, expand, collapse_norm, head): reads/writes everything mHC owns.
        fn other_mhc(&mut self, name: &str) {
            use Buf::*;
            self.kernel(
                name,
                Lane::Main,
                &[Hidden, PrePostComb, BlockOut],
                &[Hidden, Partials, PrePostComb, BlockIn],
            );
        }
        fn check(&self) {
            for (i, a) in self.kernels.iter().enumerate() {
                for b in &self.kernels[i + 1..] {
                    let conflict = a
                        .writes
                        .iter()
                        .any(|w| b.reads.contains(w) || b.writes.contains(w))
                        || b.writes.iter().any(|w| a.reads.contains(w));
                    if !conflict {
                        continue;
                    }
                    let la = li(a.lane);
                    let ordered = a.vc[la] <= b.vc[la];
                    assert!(
                        ordered,
                        "race: {} ({:?}) vs {} ({:?})",
                        a.name, a.lane, b.name, b.lane
                    );
                }
            }
        }
    }

    impl SinkExec for Model {
        fn part(&mut self, part: i32, lane: Lane) -> Result<bool> {
            use Buf::*;
            match part {
                0 if self.unsupported => return Ok(false),
                0 => self.kernel(
                    "part0",
                    lane,
                    &[BlockOut, Hidden, PrePostComb],
                    &[Hidden, Cbuf, Partials],
                ),
                1 => self.kernel("part1", lane, &[Partials], &[PrePostComb]),
                3 if self.unsupported => return Ok(false),
                3 => self.kernel(
                    "part3",
                    lane,
                    &[BlockOut, Hidden, PrePostComb],
                    &[Hidden, Cbuf, Partials, BlockIn],
                ),
                _ => self.kernel("part2", lane, &[Partials, Cbuf], &[BlockIn]),
            }
            Ok(true)
        }
        fn record(&mut self, ev: Ev, lane: Lane) -> Result<()> {
            let l = li(lane);
            self.vc[l][l] += 1;
            self.ev[ei(ev)] = Some(self.vc[l]);
            Ok(())
        }
        fn wait(&mut self, lane: Lane, ev: Ev) -> Result<()> {
            let l = li(lane);
            let e = self.ev[ei(ev)].expect("wait on an event never recorded");
            for (v, ek) in self.vc[l].iter_mut().zip(e) {
                *v = (*v).max(ek);
            }
            self.vc[l][l] += 1;
            Ok(())
        }
    }

    /// The decode forward's mHC sequence (forward.rs): per layer attention transition, MoE,
    /// post-FFN transition (or expand + next mixes at engram/last layers), then the head.
    fn forward(m: &mut Model, layers: usize, engram_every: usize) {
        let pending = AtomicBool::new(false);
        let mut precomputed = false;
        for l in 0..layers {
            m.tag = format!("L{l}.");
            if !precomputed {
                join(m, &pending).unwrap();
                m.other_mhc("mixes+collapse_norm");
            }
            m.block("attention");
            let tail = m.tail;
            assert!(transition(m, &pending, tail).unwrap() || m.unsupported);
            if m.unsupported {
                m.other_mhc("fused_transition_attn");
            }
            m.block("moe");
            let fuse_next = l + 1 < layers && (l + 1) % engram_every != 0;
            if fuse_next {
                assert!(transition(m, &pending, tail).unwrap() || m.unsupported);
                if m.unsupported {
                    m.other_mhc("fused_transition_ffn");
                }
                precomputed = true;
            } else {
                join(m, &pending).unwrap();
                m.other_mhc("expand");
                precomputed = false;
            }
        }
        m.tag = "head.".into();
        join(m, &pending).unwrap();
        m.other_mhc("final_collapse+lm_head");
        assert!(
            !pending.load(Ordering::Acquire),
            "forward ended with the side stream unjoined"
        );
    }

    #[test]
    fn mhc_sink_async_join_orders_every_reader() {
        for tail in [false, true] {
            for (layers, engram_every) in [(1, 99), (2, 99), (6, 3), (40, 13)] {
                let mut m = Model {
                    tail,
                    ..Default::default()
                };
                forward(&mut m, layers, engram_every);
                m.check();
                assert!(m.kernels.iter().any(|k| k.lane == Lane::Side));
                let p2 = m.kernels.iter().any(|k| k.name.ends_with("part2"));
                let p3 = m.kernels.iter().any(|k| k.name.ends_with("part3"));
                assert_eq!((p2, p3), (!tail, tail));
            }
        }
    }

    #[test]
    fn mhc_sink_async_unsupported_shape_issues_nothing_on_side() {
        for tail in [false, true] {
            let mut m = Model {
                unsupported: true,
                tail,
                ..Default::default()
            };
            forward(&mut m, 4, 99);
            m.check();
            assert!(m.kernels.iter().all(|k| k.lane == Lane::Main));
        }
    }

    /// The checker itself must catch a missing join: part 1's pre/post/comb vs the next part 0.
    #[test]
    #[should_panic(expected = "race")]
    fn mhc_sink_async_checker_catches_missing_join() {
        let mut m = Model::default();
        let pending = AtomicBool::new(false);
        transition(&mut m, &pending, false).unwrap();
        m.block("moe");
        pending.store(false, Ordering::Release); // drop the join on purpose
        transition(&mut m, &pending, false).unwrap();
        m.check();
    }

    /// Every mHC call site in the forward paths must be preceded by a join. `run_mhc_transition`
    /// and `run_mhc_mixes` join inside (moe.rs), so they are not scanned here; the end of the test
    /// checks that they still do. Source scan so a later edit cannot add an unjoined call silently.
    #[test]
    fn mhc_sink_async_call_sites_join_first() {
        for (file, src) in [
            ("forward.rs", include_str!("forward.rs")),
            ("dspark.rs", include_str!("dspark.rs")),
        ] {
            let lines: Vec<&str> = src.lines().collect();
            for (i, l) in lines.iter().enumerate() {
                let t = l.trim_start();
                let is_site = t.starts_with("ops_mhc::")
                    || t.contains("self.run_final_stage_lm_head(")
                    || t.contains("self.pack_pp_egress(");
                if !is_site {
                    continue;
                }
                let lo = i.saturating_sub(12);
                let joined = lines[lo..i].iter().any(|p| p.contains("self.mhc_join("));
                assert!(
                    joined,
                    "{file}:{}: mHC call without a preceding self.mhc_join(",
                    i + 1
                );
            }
        }
        let moe = include_str!("moe.rs");
        for f in ["fn run_mhc_mixes(", "fn run_mhc_transition("] {
            let body = &moe[moe.find(f).expect(f)..];
            let body = &body[..body.find("\n    }\n").expect("fn end")];
            assert!(
                body.contains("self.mhc_join(stream)?;"),
                "moe.rs {f} no longer joins"
            );
        }
        let body = &moe[moe.find("fn run_mhc_transition(").unwrap()..];
        assert!(
            body.contains("m.transition(&desc, stream)?"),
            "transition path missing"
        );
    }
}
