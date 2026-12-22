// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/engram-l1first — a prefill chunk reads the Engram rows of layer 1 before those of layer 14.
//
// Off by default. Both channels of a step are fetched at once, so on a cold prompt they share the drive
// and layer 1 waits until the rows of both have arrived. With `ONECAT_DSV41_ENGRAM_L1_FIRST=1` the fetch
// of the second channel starts when the first one's ticket is done: layer 1 gets the whole drive, and the
// rows of layer 14 are read while layers 1..13 compute.
//
// - Exact bytes: only the start time of a fetch moves. Row ids, history, ticket queue, reads, cache and the
//   upload in front of the Engram layer are unchanged.
// - Eager prefill steps of more than 32 tokens only. Decode, verify and graph steps upload both channels
//   before their launch and stay as they are.
// - The first channel's read-ahead waits for the second channel's fetch too (same rule as within a channel:
//   steps first), else it would take half of the drive from it.
// - The wait has a limit (`MAX_WAIT`): it is an order, not a dependency. A failed or stuck first fetch only
//   means that the second one starts anyway.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Result, bail};

use super::readahead::StepFetchGuard;
use super::{EngramTicket, EngramTicketState, SharedEngramHost};
use crate::StepInput;

pub const ENV_ENGRAM_L1_FIRST: &str = "ONECAT_DSV41_ENGRAM_L1_FIRST";
/// Longest hold of the second channel's fetch (a cold 512-token chunk reads one channel in about 0.2 s).
const MAX_WAIT: Duration = Duration::from_secs(1);
/// Smaller steps read few rows and have too little compute in front of layer 14 to hide them.
const MIN_TOKENS: i32 = 33;

/// `None`, empty, `0` or `off` = off; `1` or `on` = on.
pub fn parse_engram_l1_first(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(v) => bail!("{ENV_ENGRAM_L1_FIRST}={v}: expected 0 or 1"),
    }
}

/// Host load: a bad value fails the load; the armed line names the channel.
pub(super) fn check_env(channel: usize) -> Result<()> {
    if parse_engram_l1_first(std::env::var(ENV_ENGRAM_L1_FIRST).ok().as_deref())? {
        tracing::info!(
            channel,
            "DeepSeek-V4.1 Engram layer 1 first armed ({ENV_ENGRAM_L1_FIRST})"
        );
    }
    Ok(())
}

fn l1_first_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let v = std::env::var(ENV_ENGRAM_L1_FIRST).ok();
        parse_engram_l1_first(v.as_deref()).unwrap_or(false)
    })
}

/// Whether this eager step fetches its channels one after the other.
pub(in super::super) fn l1_first(input: &StepInput) -> bool {
    l1_first_on() && is_prefill_chunk(input)
}

fn is_prefill_chunk(input: &StepInput) -> bool {
    !input.is_pure_decode && input.num_tokens >= MIN_TOKENS
}

/// The same step's fetch on the channel before this one.
pub(in super::super) struct FetchAfter<'a> {
    host: &'a SharedEngramHost,
    ticket: EngramTicket,
    max_wait: Duration,
}

impl<'a> FetchAfter<'a> {
    pub(in super::super) fn new(host: &'a SharedEngramHost, ticket: EngramTicket) -> Self {
        Self {
            host,
            ticket,
            max_wait: MAX_WAIT,
        }
    }

    /// Taken by the rank that creates the second channel's ticket. That is before rank 0 posts the step's
    /// read-ahead, so the guard never stops a job of this step.
    pub(super) fn hold(&self) -> HeldFetch {
        HeldFetch {
            ticket: EngramTicket::clone(&self.ticket),
            max_wait: self.max_wait,
            _ahead: self.host.readahead_step_fetch(),
        }
    }
}

/// Owned by the second channel's fill until it is done.
pub(super) struct HeldFetch {
    ticket: EngramTicket,
    max_wait: Duration,
    _ahead: Option<StepFetchGuard>,
}

impl HeldFetch {
    /// Returns when the first fetch is done (or failed) or after the limit.
    pub(super) fn wait(&self, tokens: usize) {
        let t0 = Instant::now();
        let (mu, cv) = &*self.ticket;
        let in_time = mu.lock().ok().and_then(|st| {
            cv.wait_timeout_while(st, self.max_wait, |st| {
                matches!(st, EngramTicketState::Pending)
            })
            .ok()
            .map(|(_, t)| !t.timed_out())
        });
        tracing::info!(
            tokens,
            waited_ms = t0.elapsed().as_millis() as u64,
            in_time = in_time == Some(true),
            "Engram layer 1 first"
        );
    }
}

#[cfg(test)]
#[path = "order_tests.rs"]
mod order_tests;
