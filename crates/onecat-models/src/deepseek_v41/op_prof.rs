// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 decode op-class timers (diagnostic, off by default).
//
// `ONECAT_DSV41_OP_PROF=N` (read once at load, never on the hot path) records CUDA timing events on the compute
// stream at op-class boundaries of every eager single-token decode step and logs, every N decode steps and per
// rank, the mean GPU time per class and the host time spent issuing the step. Events only read the stream
// timeline; no kernel, buffer or launch order changes, so the output is bit-identical with it on or off.
// The timer switches itself off for good when the engine captures a CUDA graph (event records inside a capture
// would become graph nodes) and for prefill / multi-token steps.

use std::sync::Mutex;
use std::time::Instant;

use anyhow::Result;
use onecat_ops::{Event, OnecatStream, Session};
use tracing::{info, warn};

/// Op classes. A mark closes the interval since the previous mark and books it to the given class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum OpClass {
    Ingress = 0,
    Engram,
    MhcPre,
    AttnProj,
    AttnCompressor,
    AttnIndexer,
    CommIdxGather,
    CommDcpQGather,
    AttnDcpKernel,
    CommDcpA2a,
    AttnCombineWo,
    CommArAttn,
    MhcMid,
    MoeRouter,
    MoeRouted,
    MoeSharedJoin,
    CommArMoe,
    MhcPost,
    Head,
}

const NUM_CLASSES: usize = OpClass::Head as usize + 1;
const CLASS_NAMES: [&str; NUM_CLASSES] = [
    "ingress",
    "engram",
    "mhc_pre",
    "attn_proj",
    "attn_compressor",
    "attn_indexer",
    "comm_idx_gather",
    "comm_dcp_q_gather",
    "attn_dcp_kernel",
    "comm_dcp_a2a",
    "attn_combine_wo",
    "comm_ar_attn",
    "mhc_mid",
    "moe_router",
    "moe_routed",
    "moe_shared_join",
    "comm_ar_moe",
    "mhc_post",
    "head",
];
/// 40 layers x at most 17 marks + ingress/head; steps that need more stop recording (counted as overflow).
const MAX_EVENTS: usize = 1024;

struct Inner {
    every: u64,
    disabled: bool,
    events: Vec<Event>,
    labels: Vec<OpClass>,
    used: usize,
    recording: bool,
    overflow: bool,
    host_t0: Option<Instant>,
    pending_host_us: f64,
    // accumulators since the last summary
    sum_us: [f64; NUM_CLASSES],
    calls: [u64; NUM_CLASSES],
    span_us: f64,
    host_us: f64,
    steps: u64,
    overflows: u64,
    total_steps: u64,
}

pub(super) struct OpProf {
    rank: usize,
    inner: Mutex<Inner>,
}

impl OpProf {
    /// Reads `ONECAT_DSV41_OP_PROF` once (load time). `None` when unset, empty, `0` or not a number.
    pub(super) fn from_env(sess: &Session, rank: usize) -> Result<Option<Self>> {
        let every = match std::env::var("ONECAT_DSV41_OP_PROF") {
            Ok(v) => v.trim().parse::<u64>().unwrap_or(0),
            Err(_) => 0,
        };
        if every == 0 {
            return Ok(None);
        }
        let mut events = Vec::with_capacity(MAX_EVENTS);
        for _ in 0..MAX_EVENTS {
            events.push(Event::new(sess, true)?);
        }
        info!(
            rank,
            every,
            max_events = MAX_EVENTS,
            "DeepSeek-V4.1 op-class decode timers ON (ONECAT_DSV41_OP_PROF)"
        );
        Ok(Some(Self {
            rank,
            inner: Mutex::new(Inner {
                every,
                disabled: false,
                events,
                labels: vec![OpClass::Ingress; MAX_EVENTS],
                used: 0,
                recording: false,
                overflow: false,
                host_t0: None,
                pending_host_us: 0.0,
                sum_us: [0.0; NUM_CLASSES],
                calls: [0; NUM_CLASSES],
                span_us: 0.0,
                host_us: 0.0,
                steps: 0,
                overflows: 0,
                total_steps: 0,
            }),
        }))
    }

    /// Graph capture started: switch off for the rest of the process.
    pub(super) fn disable(&self, why: &str) {
        if let Ok(mut g) = self.inner.lock()
            && !g.disabled
        {
            g.disabled = true;
            g.recording = false;
            warn!(
                rank = self.rank,
                why, "DeepSeek-V4.1 op-class timers switched OFF"
            );
        }
    }

    /// Start of a forward call. Harvests the previous step, then starts recording when this call is a whole
    /// single-token decode step.
    pub(super) fn begin(&self, whole_decode_step: bool, stream: OnecatStream) -> Result<()> {
        let Ok(mut g) = self.inner.lock() else {
            return Ok(());
        };
        g.harvest(self.rank)?;
        if g.disabled || !whole_decode_step {
            g.recording = false;
            return Ok(());
        }
        g.recording = true;
        g.overflow = false;
        g.used = 0;
        g.host_t0 = Some(Instant::now());
        g.record(OpClass::Ingress, stream)
    }

    /// Closes the interval since the previous mark and books it to `class`.
    #[inline]
    pub(super) fn mark(&self, class: OpClass, stream: OnecatStream) -> Result<()> {
        let Ok(mut g) = self.inner.lock() else {
            return Ok(());
        };
        if !g.recording {
            return Ok(());
        }
        g.record(class, stream)
    }

    /// End of the step's launches (after the head). Booked by the next `begin`.
    pub(super) fn end(&self, stream: OnecatStream) -> Result<()> {
        let Ok(mut g) = self.inner.lock() else {
            return Ok(());
        };
        if !g.recording {
            return Ok(());
        }
        g.record(OpClass::Head, stream)?;
        if let Some(t0) = g.host_t0.take() {
            g.pending_host_us = t0.elapsed().as_secs_f64() * 1e6;
        }
        g.recording = false;
        Ok(())
    }
}

impl Inner {
    fn record(&mut self, class: OpClass, stream: OnecatStream) -> Result<()> {
        if self.used >= MAX_EVENTS {
            self.overflow = true;
            return Ok(());
        }
        let i = self.used;
        self.events[i].record(stream)?;
        self.labels[i] = class;
        self.used += 1;
        Ok(())
    }

    /// Books the last finished step (its events are complete by the time the next step starts; `sync` makes sure).
    fn harvest(&mut self, rank: usize) -> Result<()> {
        if self.recording || self.used < 2 {
            self.used = 0;
            return Ok(());
        }
        let n = self.used;
        self.used = 0;
        if self.overflow {
            self.overflows += 1;
            return Ok(());
        }
        self.events[n - 1].sync()?;
        for i in 1..n {
            let us = f64::from(Event::elapsed_us(&self.events[i - 1], &self.events[i])?);
            let c = self.labels[i] as usize;
            self.sum_us[c] += us;
            self.calls[c] += 1;
        }
        self.span_us += f64::from(Event::elapsed_us(&self.events[0], &self.events[n - 1])?);
        self.host_us += self.pending_host_us;
        self.steps += 1;
        self.total_steps += 1;
        if self.steps >= self.every {
            self.report(rank);
        }
        Ok(())
    }

    fn report(&mut self, rank: usize) {
        let s = self.steps.max(1) as f64;
        let mut parts = String::new();
        for ((name, &sum), &calls) in CLASS_NAMES.iter().zip(&self.sum_us).zip(&self.calls) {
            if calls == 0 {
                continue;
            }
            parts.push_str(&format!(
                " {}={:.1}us/{:.0}",
                name,
                sum / s,
                calls as f64 / s
            ));
        }
        info!(
            target: "dsv41_op_prof",
            "DSV41 OP_PROF rank={} steps={} total_steps={} overflow_steps={} gpu_span_us={:.1} host_issue_us={:.1} |{}",
            rank,
            self.steps,
            self.total_steps,
            self.overflows,
            self.span_us / s,
            self.host_us / s,
            parts
        );
        self.sum_us = [0.0; NUM_CLASSES];
        self.calls = [0; NUM_CLASSES];
        self.span_us = 0.0;
        self.host_us = 0.0;
        self.steps = 0;
        self.overflows = 0;
    }
}
