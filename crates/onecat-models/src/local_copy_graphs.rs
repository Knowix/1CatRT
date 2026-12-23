// SPDX-License-Identifier: Apache-2.0
// 1CatRT — local-KV-copy decode graphs: key base and the runner trait (moved from lib.rs unchanged, stack-fast17,
// so lib.rs stays under the 800-line gate after #66 + #67).

use anyhow::Result;
use onecat_ops::{Comm, OnecatStream};

/// Key base of the decode graphs that read local KV copies (`LocalCopyGraphs`): `base | key` of the decode
/// graph they replace. Above every other key of the shared `GraphCache` (the range below it, from
/// `0x40000`, is left to other decode-graph sets).
pub const LOCAL_COPY_GRAPH_BASE: usize = 0x80000;

/// A second set of decode graphs that a runner picks per step after `prepare_graph_replay`. The choice must
/// be the same on every rank.
pub trait LocalCopyGraphs {
    /// While on, `prepare_graph_capture` + `forward_prepared` record the local-copy graph.
    fn set_capturing(&mut self, on: bool);
    fn capturing(&self) -> bool;
    /// Key to launch for the step just prepared: `key`, or `LOCAL_COPY_GRAPH_BASE | key` with the copies
    /// brought up to date on `stream`.
    fn launch_key(
        &mut self,
        comm: Option<&Comm>,
        key: usize,
        stream: OnecatStream,
    ) -> Result<usize>;
}
