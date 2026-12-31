// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.0 — DeepSeek-V4.1 DCP O+LSE exchange before the LSE combine: the all_to_all, or (switch
// ONECAT_DSV41_DCP_PAIRFIRST=1, TP4 on a two-switch PCIe box with the switch-aware gather path on) the
// pair-first variant that sends one merged partial across the switch instead of two.

use std::sync::OnceLock;

use anyhow::Result;
use onecat_ops::comm as ops_comm;
use onecat_ops::mla as ops_mla;
use onecat_ops::{Comm, DeviceMutPtr, DevicePtr, OnecatDtype, OnecatStream};

use crate::blocks::require_comm;

use super::DeepseekV41Rank;

/// Environment switch of the pair-first DCP O+LSE exchange (off by default).
pub const ENV_DCP_PAIRFIRST: &str = "ONECAT_DSV41_DCP_PAIRFIRST";

/// `"1"` (after trimming) turns the switch on; anything else, or unset, leaves it off.
pub(super) fn parse_pairfirst(v: Option<&str>) -> bool {
    v.is_some_and(|s| s.trim() == "1")
}

/// Read once per process; logged once when on.
fn pairfirst_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_pairfirst(std::env::var(ENV_DCP_PAIRFIRST).ok().as_deref());
        if on {
            tracing::info!(
                "DCP O+LSE pair-first exchange requested ({ENV_DCP_PAIRFIRST}=1): in-pair hop, \
                 pair merge, cross hop, 2-shard combine (falls back to all_to_all per call when \
                 the switch-aware gather path is off or a call does not fit)"
            );
        }
        on
    })
}

/// Slot indices (into the 4-slot receive buffer) used by the pair-first variant:
/// 0 = partner's partial for me, then the merged pair partial for me (in place);
/// 1 = partner's partial for my cross partner, then the merged partial sent across;
/// 2 = the cross pair's merged partial for me. The final combine reads slots 0 and 2.
pub(super) const PF_SLOT_MINE: usize = 0;
pub(super) const PF_SLOT_SEND_X: usize = 1;
pub(super) const PF_SLOT_FROM_X: usize = 2;
// The receive buffer holds one slot per DCP rank (4); the combine reads slots 0 and 2 (stride 2 slots).
const _: () = assert!(PF_SLOT_MINE < PF_SLOT_SEND_X && PF_SLOT_SEND_X < PF_SLOT_FROM_X);
const _: () = assert!(PF_SLOT_FROM_X < 4 && PF_SLOT_FROM_X - PF_SLOT_MINE == 2);

/// Combine inputs: `(O base, LSE base, stride between shards, number of shards)`.
pub(super) type CombineIn = (DevicePtr, DevicePtr, i64, i32);

impl DeepseekV41Rank {
    /// Moves the per-shard O+LSE partials (send buffer: one slot per destination rank) so the
    /// combine can run, and returns where the combine reads them.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dcp_exchange_o_lse(
        &self,
        comm: Option<&Comm>,
        use_dcp: bool,
        active_dcp: usize,
        active_rank: usize,
        rows: usize,
        o_slice_bytes: usize,
        slot_bytes: usize,
        stream: OnecatStream,
    ) -> Result<CombineIn> {
        let send = DevicePtr::from_buf(&self.d_dcp_o_lse_send);
        let recv = DevicePtr::from_buf(&self.d_dcp_o_lse_recv);
        if !use_dcp {
            let lse = DevicePtr::from_buf_offset(&self.d_dcp_o_lse_send, o_slice_bytes);
            return Ok((send, lse, slot_bytes as i64, active_dcp as i32));
        }
        let tp_comm = require_comm(comm, "DCP MLA O+LSE all_to_all")?;
        if active_dcp == 4
            && pairfirst_on()
            && let Some(r) = self.dcp_pairfirst(
                tp_comm,
                active_rank,
                rows,
                o_slice_bytes,
                slot_bytes,
                stream,
            )?
        {
            return Ok(r);
        }
        ops_comm::all_to_all(
            tp_comm,
            send,
            DeviceMutPtr::from_buf(&self.d_dcp_o_lse_recv),
            slot_bytes,
            OnecatDtype::ONECAT_DTYPE_UINT8,
            stream,
        )?;
        let lse = DevicePtr::from_buf_offset(&self.d_dcp_o_lse_recv, o_slice_bytes);
        Ok((recv, lse, slot_bytes as i64, active_dcp as i32))
    }

    /// Pair-first: in-pair hop (2 slots each way), merge (my heads, my cross partner's heads),
    /// cross hop (1 slot each way). `None` = not taken before anything was launched.
    fn dcp_pairfirst(
        &self,
        comm: &Comm,
        rank: usize,
        rows: usize,
        o_slice_bytes: usize,
        slot_bytes: usize,
        stream: OnecatStream,
    ) -> Result<Option<CombineIn>> {
        let Some((_, x, _)) = ops_comm::hier_pf_peers(comm)? else {
            return Ok(None);
        };
        anyhow::ensure!(
            (0..4).contains(&x) && x as usize != rank,
            "DCP pair-first: bad cross partner {x} for rank {rank}"
        );
        anyhow::ensure!(
            self.d_dcp_o_lse_recv.len() >= 3 * slot_bytes,
            "DCP pair-first: receive buffer {} B < 3 slots of {slot_bytes} B",
            self.d_dcp_o_lse_recv.len()
        );
        let send = DevicePtr::from_buf(&self.d_dcp_o_lse_send);
        let slot = |i: usize| DeviceMutPtr::from_buf_offset(&self.d_dcp_o_lse_recv, i * slot_bytes);
        let slot_ro = |i: usize| DevicePtr::from_buf_offset(&self.d_dcp_o_lse_recv, i * slot_bytes);
        // 1. In-pair hop: partner's partials for me -> slot 0, for my cross partner -> slot 1.
        if !ops_comm::hier_pf_exchange(comm, send, slot(0), slot_bytes, slot_bytes, false, stream)?
        {
            return Ok(None);
        }
        // 2. Merge in place: slot 0 = (mine for me, partner's for me); slot 1 = (mine for x, partner's for x).
        ops_mla::attn_mla_dcp_pair_merge(
            &[
                (
                    send.byte_add(rank * slot_bytes),
                    slot_ro(PF_SLOT_MINE),
                    slot(PF_SLOT_MINE),
                ),
                (
                    send.byte_add(x as usize * slot_bytes),
                    slot_ro(PF_SLOT_SEND_X),
                    slot(PF_SLOT_SEND_X),
                ),
            ],
            o_slice_bytes as i64,
            rows as i32,
            self.local_q_heads,
            stream,
        )?;
        // 3. Cross hop: my pair's partial for x goes across; x's pair's partial for me -> slot 2.
        anyhow::ensure!(
            ops_comm::hier_pf_exchange(
                comm,
                slot_ro(PF_SLOT_SEND_X),
                slot(PF_SLOT_FROM_X),
                slot_bytes,
                slot_bytes,
                true,
                stream,
            )?,
            "DCP pair-first: cross hop refused after the in-pair hop was taken (slot {slot_bytes} B)"
        );
        let lse = DevicePtr::from_buf_offset(&self.d_dcp_o_lse_recv, o_slice_bytes);
        Ok(Some((
            slot_ro(PF_SLOT_MINE),
            lse,
            ((PF_SLOT_FROM_X - PF_SLOT_MINE) * slot_bytes) as i64,
            2,
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairfirst_switch_parsing() {
        assert!(!parse_pairfirst(None));
        assert!(!parse_pairfirst(Some("")));
        assert!(!parse_pairfirst(Some("0")));
        assert!(!parse_pairfirst(Some("on")));
        assert!(!parse_pairfirst(Some("true")));
        assert!(parse_pairfirst(Some("1")));
        assert!(parse_pairfirst(Some(" 1\n")));
    }
}
