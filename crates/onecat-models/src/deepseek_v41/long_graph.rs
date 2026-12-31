// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W22 (`ONECAT_DSV41_LONG_GRAPHS=1`, default off): decode graphs for chats longer than 16,384 tokens.
//
// The decode graphs are captured at min(MAX_CONTEXT, 16,384) because Layers 20/24/28/32/36 switch to candidate-block
// pruning above that length (A3-1): one captured graph holds one of the two algorithms. With the switch on, a second
// graph per bucket is captured at MAX_CONTEXT, so it holds the pruning algorithm, and the engine replays it for steps
// above 16,384 tokens, where eager prunes too. Same kernels and weights as eager; no new device buffers (the score
// buffer already fits MAX_CONTEXT). Plain decode only: with drafting on the switch is ignored and logged, because the
// verify graphs are still limited to 16,384 tokens (`spec_graph.rs`). Exception (W27): with `ONECAT_DSV41_SPEC_SOLO`
// the scheduler runs no round above the verify graphs' length, so those steps are plain and the long graphs stay on.

use anyhow::{Result, bail};
use onecat_ops::{DeviceMutPtr, OnecatStream, mem as ops_mem};
use tracing::info;

use super::DeepseekV41Rank;
use super::spec::SpecConfig;
use super::types::{
    DSV41_CAND_PRUNE_MIN_COMP, DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES, dsv41_graph_max_kv_len,
};
use crate::GraphCaptureDims;

pub const ENV_LONG_GRAPHS: &str = "ONECAT_DSV41_LONG_GRAPHS";

/// Unset, empty, `0` or `off` = off; `1` or `on` = on; anything else is refused.
pub(super) fn parse_long_graphs(v: Option<&str>) -> Result<bool> {
    match v.map(str::trim) {
        None | Some("" | "0" | "off") => Ok(false),
        Some("1" | "on") => Ok(true),
        Some(x) => bail!("{ENV_LONG_GRAPHS}={x}: expected 0/off or 1/on"),
    }
}

/// Capture length of the long decode graphs; 0 = none (switch off, drafting on, or MAX_CONTEXT already covered).
pub(super) fn long_graph_kv_len(on: bool, drafting: bool, max_context: usize) -> usize {
    if on && !drafting && max_context > dsv41_graph_max_kv_len(max_context) {
        max_context
    } else {
        0
    }
}

/// `(graph_max_kv_len, long_graph_max_kv_len)` of this load, with their log lines.
pub(super) fn resolve_capture_lens(rank: usize, max_context: usize) -> Result<(i32, i32)> {
    // Decode/verify graphs are captured at `DSV41_GRAPH_MAX_KV_LEN`, not MAX_CONTEXT: a capture at MAX_CONTEXT
    // switched Layers 24/28/32/36 to candidate pruning on every graph step, which eager uses only above 16,384
    // tokens (A3-1). Longer decode steps run eager or, with the switch, in the long graphs.
    let short = dsv41_graph_max_kv_len(max_context);
    info!(
        rank,
        max_context,
        cand_prune_above = DSV41_CAND_PRUNE_MIN_COMP,
        "DeepSeek-V4.1 graph capture kv_len={short} (decode steps above it run eager)"
    );
    let on = parse_long_graphs(std::env::var(ENV_LONG_GRAPHS).ok().as_deref())?;
    // W27: solo drafting runs no round above the verify-graph length; long steps are plain (spec_solo.rs).
    let drafting = on
        && super::spec_solo::drafting_blocks_long_graphs(
            SpecConfig::from_env()?.mode,
            super::spec_solo::spec_solo_from_env()?,
        );
    let long = long_graph_kv_len(on, drafting, max_context);
    if long > 0 {
        info!(
            rank,
            "DeepSeek-V4.1 long decode graphs ({ENV_LONG_GRAPHS}): second capture kv_len={long}, \
             replayed for decode steps of {}..={long} tokens instead of eager",
            short + 1
        );
    } else if on {
        info!(
            rank,
            drafting,
            max_context,
            "{ENV_LONG_GRAPHS}=1 ignored: it needs drafting off and MAX_CONTEXT above {short}"
        );
    }
    Ok((short as i32, long as i32))
}

impl DeepseekV41Rank {
    /// Dummy inputs for capturing one decode bucket at `kv_len` (first set: `graph_max_kv_len`).
    pub(super) fn prepare_decode_capture(
        &mut self,
        bucket_size: usize,
        kv_len: i32,
        stream: OnecatStream,
    ) -> Result<GraphCaptureDims> {
        // Diagnostic dumps sync the stream: none may arm once a graph capture is prepared.
        super::engram_dump::note_graph_capture();
        self.localkv.reset_step();
        self.localcopy.prepare_capture(bucket_size, stream)?;
        let dims = self.step_io.prepare_decode_graph_capture(
            bucket_size,
            self.dummy_kv_block,
            self.block_size,
            self.dummy_state_slot,
            kv_len,
            stream,
        )?;
        for channel in &self.engram_channels {
            ops_mem::memset_async(
                DeviceMutPtr::from_buf(&channel.raw),
                0,
                bucket_size * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
                stream,
            )?;
        }
        self.spec_graph_decode_capture(bucket_size, stream)?;
        Ok(dims)
    }
}
