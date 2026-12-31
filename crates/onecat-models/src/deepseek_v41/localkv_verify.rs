// SPDX-License-Identifier: Apache-2.0
// 1CatRT — verify mode of the prefill local KV (`ONECAT_DSV41_L3_VERIFY_LAYERS`, diagnostic): the KV hashes.

use anyhow::Result;
use onecat_ops::{DevicePtr, OnecatStream};
use tracing::info;

use super::super::DeepseekV41Rank;
use super::fnv1a;

impl DeepseekV41Rank {
    /// Verify mode, source layers: hash of each shard's compressed rows of the sequence in logical order,
    /// own shard from the main cache, foreign shards from the shadow. The checker requires rank s's own
    /// hash to equal every other rank's shadow hash of shard s.
    pub(super) fn localkv_kv_hash(
        &self,
        layer_id: usize,
        cslot: usize,
        ratio: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(a) = self.localkv.active.as_ref() else {
            return Ok(());
        };
        let (Some(sh_i8), Some(sh_sc)) = (
            self.localkv.shadow_i8.get(cslot),
            self.localkv.shadow_sc.get(cslot),
        ) else {
            return Ok(());
        };
        let comp_bs = (self.block_size / ratio.max(1)).max(1) as usize;
        let total_rows = (a.next.covered / ratio.max(1)).max(0) as usize;
        let rank = self.dcp_rank as i32;
        let [code_b, scale_b, ..] = self.kv_fmt.row_bytes();
        for s in 0..4i32 {
            let (mut h_i8, mut h_sc, mut rows) = (Vec::new(), Vec::new(), 0usize);
            for (lb, &vb) in a.next.prefix.iter().enumerate() {
                if (vb & 3) != s || lb * comp_bs >= total_rows {
                    continue;
                }
                let n = comp_bs.min(total_rows - lb * comp_bs);
                let (blk, i8_buf, sc_buf) = if s == rank {
                    (
                        (vb >> 2) as usize,
                        &self.comp_kv_i8[cslot],
                        &self.comp_kv_scales[cslot],
                    )
                } else {
                    ((self.localkv.h_table[lb] >> 2) as usize, sh_i8, sh_sc)
                };
                h_i8.extend(self.d2h_bytes(
                    DevicePtr::from_buf_offset(i8_buf, blk * comp_bs * code_b),
                    n * code_b,
                    stream,
                )?);
                h_sc.extend(self.d2h_bytes(
                    DevicePtr::from_buf_offset(sc_buf, blk * comp_bs * scale_b),
                    n * scale_b,
                    stream,
                )?);
                rows += n;
            }
            info!(
                capture = "l3-kvhash",
                layer = layer_id,
                rank,
                shard = s,
                source = if s == rank { "main" } else { "shadow" },
                rows,
                kv_hash = format!("{:016x}", fnv1a(&h_i8)),
                scale_hash = format!("{:016x}", fnv1a(&h_sc)),
                "prefill local KV verify"
            );
        }
        Ok(())
    }
}
