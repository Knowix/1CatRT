// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-late — decode and verify graphs launched before their Engram rows land.
//
// Off by default. `ONECAT_DSV41_ENGRAM_LATE=1` (needs `ONECAT_DSV41_HOSTGAP=1`) changes where the
// Engram rows of a graph replay (decode `prepare_graph_replay`, DSpark `spec_verify_upload`) go:
//
// - The step's fetch (same rows, same history update, same ticket queue) writes the rows into a
//   slot of a host-mapped ring shared by the TP ranks of the channel, then publishes the slot's
//   `ready` word = step seq. Each rank writes a 32-byte arm record `[seq, slot, bytes, 0]` to its
//   device and launches the graph at once: no host wait for the rows.
// - Graphs captured with the flag on hold one more kernel at each Engram layer (1 and 14), in
//   front of `engram_decode_rows`: it waits until `ready[slot] == seq`, copies the slot into
//   `channel.raw` (the bytes the H2D copy would have written), marks the slot consumed for its rank
//   and disarms the record (seq -1). Layer 0 runs while the rows are still being read.
// - A step whose rows do not fit a slot arms seq 0 (the kernel does nothing) and uploads its rows
//   before the launch as before. Eager steps never launch the kernel.
// - Errors: a failed fetch publishes `seq | 1 << 63`; a wait over 5 s, a malformed record or a
//   replay without a fresh record set the rank's error word. The kernel then copies nothing and
//   the next step's Engram prepare fails with the error (that step's token is already out).
//
// Bit-identical by construction: the kernel copies the bytes the H2D copy would have copied, on the
// same stream, before the same consumer kernel.

use std::sync::Arc;
use std::time::Duration;

use anyhow::{Result, bail, ensure};
use onecat_ops::engram_late::{
    LATE_ARM_WORDS, LateArm, LateRing, engram_late_wait_copy, stream_is_capturing,
};
use onecat_ops::mem::{event_record, memcpy_h2d_slice_async};
use onecat_ops::{DeviceBuffer, DeviceMutPtr, Event, OnecatStream, PinnedBuf, Session};
use tracing::info;

use crate::StepInput;

use super::engram_host::{EngramTicket, EngramTicketState};
use super::types::DSV41_ENGRAM_HEADS;
use super::{DeepseekV41Rank, EngramChannel};

pub const ENV_ENGRAM_LATE: &str = "ONECAT_DSV41_ENGRAM_LATE";

/// Ring slots per channel; a slot holds the rows of up to `LATE_MAX_TOKENS` tokens.
const LATE_SLOTS: usize = 8;
const LATE_MAX_TOKENS: usize = 64;
/// Fill-side wait for a slot and GPU-side wait for its rows.
const LATE_TIMEOUT: Duration = Duration::from_secs(5);
/// Staged arm records per channel (a staging entry is reused once its H2D copy ran).
const ARM_STAGES: usize = 8;

/// `None`, empty, `0` or `off` = off; `1` or `on` = on.
pub fn parse_engram_late(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{ENV_ENGRAM_LATE}={v}: expected 0 or 1"),
    }
}

/// The late ring of one Engram channel (`mapped = false`: heap memory, CPU tests).
pub(super) fn new_late_ring(row_bytes: usize, tp_size: usize, mapped: bool) -> Result<LateRing> {
    let slot_bytes = LATE_MAX_TOKENS * DSV41_ENGRAM_HEADS * row_bytes;
    LateRing::new(slot_bytes, LATE_SLOTS, tp_size, LATE_TIMEOUT, mapped)
}

struct LateChan {
    ring: Arc<LateRing>,
    arm_dev: DeviceBuffer,
    stage: PinnedBuf<i64>,
    done: Vec<Event>,
    used: [bool; ARM_STAGES],
    next: usize,
    last: Option<EngramTicket>,
}

impl LateChan {
    /// Stream-ordered H2D of the arm record; a staging entry is reused only after its copy ran.
    fn write_arm(&mut self, rec: [i64; LATE_ARM_WORDS], stream: OnecatStream) -> Result<()> {
        let i = self.next;
        self.next = (i + 1) % ARM_STAGES;
        if self.used[i] {
            self.done[i].sync()?;
        }
        let at = i * LATE_ARM_WORDS;
        self.stage.as_mut_slice()[at..at + LATE_ARM_WORDS].copy_from_slice(&rec);
        let src = &self.stage.as_slice()[at..at + LATE_ARM_WORDS];
        memcpy_h2d_slice_async(DeviceMutPtr::from_buf(&self.arm_dev), src, stream)?;
        event_record(&self.done[i], stream)?;
        self.used[i] = true;
        Ok(())
    }
}

/// Per-rank state of `ONECAT_DSV41_ENGRAM_LATE=1`, one entry per Engram channel of the stage.
pub(super) struct EngramLateRank {
    rank: usize,
    chans: Vec<LateChan>,
}

impl EngramLateRank {
    /// Reads the flag once; `None` when off (allocates nothing).
    pub(super) fn init(
        sess: &Session,
        rank: usize,
        tp_size: usize,
        hostgap: bool,
        channels: &[EngramChannel],
    ) -> Result<Option<Self>> {
        let on = parse_engram_late(std::env::var(ENV_ENGRAM_LATE).ok().as_deref())?;
        info!(
            rank,
            on, "DeepSeek-V4.1 Engram late rows ({ENV_ENGRAM_LATE})"
        );
        if !on {
            return Ok(None);
        }
        ensure!(hostgap, "{ENV_ENGRAM_LATE}=1 needs ONECAT_DSV41_HOSTGAP=1");
        let stream = sess.compute_stream();
        let mut chans = Vec::with_capacity(channels.len());
        for ch in channels {
            chans.push(LateChan {
                ring: ch.host.enable_late(tp_size)?,
                arm_dev: sess.alloc_zeroed(LATE_ARM_WORDS * 8, stream)?,
                stage: PinnedBuf::filled(ARM_STAGES * LATE_ARM_WORDS, 0i64)?,
                done: (0..ARM_STAGES)
                    .map(|_| Event::new(sess, false))
                    .collect::<Result<_, _>>()?,
                used: [false; ARM_STAGES],
                next: 0,
                last: None,
            });
        }
        Ok(Some(Self { rank, chans }))
    }

    /// Fails on an error a late step left: the kernel's code or the fetch's message.
    pub(super) fn check(&self) -> Result<()> {
        for (i, c) in self.chans.iter().enumerate() {
            if let Some(t) = &c.last
                && let Ok(st) = t.0.lock()
                && let EngramTicketState::Err(msg) = &*st
            {
                bail!("Engram late fetch failed (channel {i}): {msg}");
            }
            match c.ring.take_err(self.rank) {
                0 => {}
                1 => bail!("Engram late rows: fetch error flag (channel {i})"),
                2 => bail!("Engram late rows: GPU wait over {LATE_TIMEOUT:?} (channel {i})"),
                4 => bail!("Engram late rows: graph replayed without an arm record (channel {i})"),
                e => bail!("Engram late rows: bad arm record, code {e} (channel {i})"),
            }
        }
        Ok(())
    }
}

impl DeepseekV41Rank {
    /// Engram rows of a graph replay (decode, DSpark verify). Off: `prepare_engram_rows` async,
    /// uploaded by `finish_engram_upload` before the launch (unchanged). On: rows go to the late
    /// ring and each channel gets its arm record; steps too big for a slot arm seq 0 and upload.
    pub(super) fn engram_rows_start(
        &mut self,
        input: &StepInput,
        padded_tokens: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(late) = self.engram_late.as_mut() else {
            return self.prepare_engram_rows(input, padded_tokens, true, stream);
        };
        late.check()?;
        for (channel, lc) in self.engram_channels.iter().zip(&mut late.chans) {
            channel.dma_ring.drain_ready()?;
            let (ticket, arm) = channel.host.start_fetch(
                self.rank,
                self.tp_size,
                input,
                padded_tokens,
                true,
                true,
                None,
            )?;
            let mut pending = channel
                .pending
                .lock()
                .map_err(|_| anyhow::anyhow!("Engram transfer mutex poisoned"))?;
            if let Some(a) = arm {
                ensure!(
                    a.bytes <= channel.raw.len(),
                    "Engram late rows exceed channel.raw"
                );
            }
            *pending = arm.is_none().then(|| Arc::clone(&ticket));
            lc.write_arm(arm.map_or([0; LATE_ARM_WORDS], LateArm::record), stream)?;
            lc.last = Some(ticket);
        }
        Ok(())
    }

    /// `run_engram`, while a graph is captured with the flag on: the wait + copy into `channel.raw`.
    pub(super) fn engram_late_wait(&self, ch: usize, stream: OnecatStream) -> Result<()> {
        let Some(late) = &self.engram_late else {
            return Ok(());
        };
        if !stream_is_capturing(stream)? {
            return Ok(());
        }
        let lc = &late.chans[ch];
        let arm_dev = DeviceMutPtr::from_buf(&lc.arm_dev);
        let timeout_ns = LATE_TIMEOUT.as_nanos() as i64;
        let args = lc.ring.wait_args(self.rank, arm_dev, timeout_ns);
        engram_late_wait_copy(
            &args,
            DeviceMutPtr::from_buf(&self.engram_channels[ch].raw),
            stream,
        )
    }

    /// Any prepare of Engram rows first fails on an error a late step left.
    pub(super) fn engram_late_check(&self) -> Result<()> {
        self.engram_late
            .as_ref()
            .map_or(Ok(()), EngramLateRank::check)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flag_is_off_by_default_and_strict() {
        for v in [None, Some(""), Some("0"), Some(" off ")] {
            assert!(!parse_engram_late(v).unwrap(), "{v:?}");
        }
        for v in [Some("1"), Some(" on")] {
            assert!(parse_engram_late(v).unwrap(), "{v:?}");
        }
        assert!(parse_engram_late(Some("yes")).is_err());
    }

    #[test]
    fn a_slot_holds_the_largest_late_step() {
        let ring = new_late_ring(176, 4, false).unwrap();
        assert_eq!(ring.slot_bytes(), 64 * 24 * 176);
        assert!(ring.assign(1, 64 * 24 * 176).is_some());
        assert!(
            ring.assign(2, 65 * 24 * 176).is_none(),
            "65 tokens: H2D path"
        );
    }
}

#[cfg(test)]
#[path = "engram_late_gpu_check.rs"]
mod gpu_check;
