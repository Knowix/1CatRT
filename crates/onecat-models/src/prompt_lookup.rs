// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — what a model runner tells the engine about prompt-lookup rounds (`ONECAT_PROMPT_LOOKUP`).
//
// The scheduler drafts on the host from each chat's own tokens and puts the drafts into `MtpRoundInput::host_drafts`
// (row-major `[num_seqs, mtp_steps]`; empty = no lookup, the round is as before). A runner answers
// `ModelRunner::prompt_lookup` with one of two kinds:
//   own rounds   it verifies any `(chats, drafts)` shape of `tiers`, with or without a drafter loaded. Every row of
//                `host_drafts` holds token ids (a chat without a match gets harmless fillers);
//   overrides    its rounds are fused with its own device drafter: the round keeps that drafter's shape, and a chat's
//                row in `host_drafts` replaces the device draft before the verify step (`-1` = keep the device draft).

use anyhow::{Result, ensure};
use onecat_ops::mem::memcpy_h2d_slice_async;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, OnecatStream};

use crate::{MTP_VERIFY_GRAPH_BASE, MtpRoundInput, spec_graph_key};

/// Most chats in one lookup round; with more writers the engine decodes as without the switch.
pub const LOOKUP_MAX_CHATS: usize = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LookupCaps {
    pub own_rounds: bool,
    /// The runner also drafts by itself (`mtp_steps() > 0`).
    pub drafter: bool,
    /// Own rounds: the `(chats, drafts)` shapes, each captured as one verify graph.
    pub tiers: Vec<(usize, usize)>,
    /// Own rounds: a round must fit in this KV length (`base + drafts + 1`).
    pub max_kv: usize,
    /// Own rounds: further lengths (ascending) at which every shape is captured once more.
    pub long_kv: Vec<i32>,
}

impl LookupCaps {
    /// A runner whose rounds belong to its device drafter.
    pub fn overrides() -> Self {
        Self {
            own_rounds: false,
            drafter: true,
            tiers: Vec::new(),
            max_kv: usize::MAX,
            long_kv: Vec::new(),
        }
    }
}

/// Verify shapes for up to `max_chats` chats: 1, 2, 4, 8 and `max_chats` itself, each with the two widest of `draft`,
/// 3 and 1 drafts whose rows fit in `max_rows`.
pub fn lookup_tiers(max_chats: usize, draft: usize, max_rows: usize) -> Vec<(usize, usize)> {
    let top = max_chats.min(LOOKUP_MAX_CHATS);
    let mut chats: Vec<usize> = [1, 2, 4, 8, top]
        .into_iter()
        .filter(|&b| (1..=top).contains(&b))
        .collect();
    chats.sort_unstable();
    chats.dedup();
    let mut tiers = Vec::new();
    for b in chats {
        let mut widths = vec![draft];
        widths.extend([3, 1].into_iter().filter(|&w| w < draft));
        widths.retain(|&w| w > 0 && b * (w + 1) <= max_rows);
        tiers.extend(widths.into_iter().take(2).map(|w| (b, w)));
    }
    tiers
}

/// The smallest captured shape that holds `chats` chats with exactly `drafts` drafts.
pub fn lookup_bucket(tiers: &[(usize, usize)], chats: usize, drafts: usize) -> Option<usize> {
    tiers
        .iter()
        .filter(|&&(b, w)| w == drafts && b >= chats)
        .map(|&(b, _)| b)
        .min()
}

/// Graph key of a lookup verify shape. `max_k` = the runner's `mtp_steps()` (0 without a drafter), so a shape its own
/// drafter already verifies is shared with it.
pub fn lookup_graph_key(chats: usize, drafts: usize, max_k: usize) -> u64 {
    spec_graph_key(MTP_VERIFY_GRAPH_BASE, chats, drafts, max_k)
}

/// The rows of `round` drafted on the host: `(row, drafts)`.
pub fn host_draft_rows(round: &MtpRoundInput) -> impl Iterator<Item = (usize, &[i32])> {
    let k = round.mtp_steps.max(1) as usize;
    round
        .host_drafts
        .chunks_exact(k)
        .take(round.num_seqs.max(0) as usize)
        .enumerate()
        .filter(|(_, d)| d.iter().all(|&t| t >= 0))
}

/// Puts the host-drafted rows of `round` over the device drafter's `drafts` (`[rows, mtp_steps]`, host memory).
pub(crate) fn splice_host_rows(round: &MtpRoundInput, drafts: &mut [i32]) {
    let k = round.mtp_steps.max(1) as usize;
    for (row, host) in host_draft_rows(round) {
        if let Some(dst) = drafts.get_mut(row * k..(row + 1) * k) {
            dst.copy_from_slice(host);
        }
    }
}

/// The same between a device drafter and its verify step, in `stream` order: `drafts` is the drafter's
/// `[rows, mtp_steps]` output; `verify_tokens` is the `[rows, mtp_steps + 1]` input of the verify step, given when the
/// drafter has already written it. A no-op without host drafts, so rounds of other chats cost nothing.
pub(crate) fn splice_device_rows(
    round: &MtpRoundInput,
    drafts: &DeviceBuffer,
    verify_tokens: Option<&DeviceBuffer>,
    stream: OnecatStream,
) -> Result<()> {
    let k = round.mtp_steps.max(1) as usize;
    for (row, host) in host_draft_rows(round) {
        let put = |buf: &DeviceBuffer, at: usize| {
            ensure!(
                (at + k) * 4 <= buf.len(),
                "prompt lookup: row {row} outside the draft buffer"
            );
            memcpy_h2d_slice_async(DeviceMutPtr::from_buf_offset(buf, at * 4), host, stream)
        };
        put(drafts, row * k)?;
        if let Some(tokens) = verify_tokens {
            put(tokens, row * (k + 1) + 1)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_follow_the_row_limit() {
        assert_eq!(
            lookup_tiers(4, 7, 8),
            vec![(1, 7), (1, 3), (2, 3), (2, 1), (4, 1)]
        );
        assert_eq!(
            lookup_tiers(3, 7, 8),
            vec![(1, 7), (1, 3), (2, 3), (2, 1), (3, 1)]
        );
        assert_eq!(
            lookup_tiers(4, 7, 64),
            vec![(1, 7), (1, 3), (2, 7), (2, 3), (4, 7), (4, 3)]
        );
        assert_eq!(lookup_tiers(1, 1, 64), vec![(1, 1)]);
        assert_eq!(
            lookup_tiers(64, 2, 8),
            vec![(1, 2), (1, 1), (2, 2), (2, 1), (4, 1)]
        );
        assert!(lookup_tiers(0, 7, 8).is_empty());
    }

    #[test]
    fn buckets_and_keys() {
        let t = lookup_tiers(4, 7, 8);
        assert_eq!(lookup_bucket(&t, 1, 7), Some(1));
        assert_eq!(lookup_bucket(&t, 3, 1), Some(4));
        assert_eq!(lookup_bucket(&t, 2, 7), None);
        // Distinct keys per shape, and the drafter's own full width is shared.
        let mut keys: Vec<u64> = t.iter().map(|&(b, w)| lookup_graph_key(b, w, 0)).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), t.len());
        assert_eq!(lookup_graph_key(2, 4, 4), MTP_VERIFY_GRAPH_BASE + 2);
    }
}
