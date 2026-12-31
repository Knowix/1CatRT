// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — DeepSeek-V4.1 router-id log for EP expert placement (W9). Off by default.
//
// `ONECAT_DSV41_ROUTE_LOG_DIR=<dir>` arms it: every rank (or only `ONECAT_DSV41_ROUTE_LOG_RANKS`,
// e.g. `0,2`) writes `<dir>/route_r<rank>.bin` in the `onecat_exl3::route_log` format: per step the
// token ids and positions, per main-model layer the expert ids the router chose and their
// combine weights. An existing file
// is never overwritten. `dsv41_ep_place` turns the logs into a placement map.
// Eager only: refused at load when CUDA graphs are on (the D2H copy and stream sync after each
// MoE block cannot be captured). Off: one cached env read per call, no device work.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use onecat_exl3::route_log::{encode_header, encode_layer, encode_step};
use onecat_ops::OnecatStream;
use onecat_ops::mem as ops_mem;

use super::DeepseekV41Rank;

struct Cfg {
    dir: PathBuf,
    ranks: Option<Vec<usize>>,
}

fn cfg() -> &'static std::result::Result<Option<Cfg>, String> {
    static C: OnceLock<std::result::Result<Option<Cfg>, String>> = OnceLock::new();
    C.get_or_init(|| {
        let Some(dir) = std::env::var_os("ONECAT_DSV41_ROUTE_LOG_DIR").filter(|v| !v.is_empty())
        else {
            return Ok(None);
        };
        let ranks = match std::env::var("ONECAT_DSV41_ROUTE_LOG_RANKS") {
            Err(_) => None,
            Ok(v) => Some(
                v.split(',')
                    .map(|x| x.trim().parse::<usize>())
                    .collect::<std::result::Result<Vec<_>, _>>()
                    .map_err(|e| format!("ONECAT_DSV41_ROUTE_LOG_RANKS={v}: {e}"))?,
            ),
        };
        Ok(Some(Cfg {
            dir: dir.into(),
            ranks,
        }))
    })
}

struct RankLog {
    out: BufWriter<File>,
    step: u64,
    step_tokens: usize,
}

fn logs() -> Result<MutexGuard<'static, HashMap<usize, RankLog>>> {
    static L: OnceLock<Mutex<HashMap<usize, RankLog>>> = OnceLock::new();
    L.get_or_init(Default::default)
        .lock()
        .map_err(|_| anyhow!("route log lock poisoned"))
}

fn armed(rank: usize) -> bool {
    matches!(cfg(), Ok(Some(c)) if c.ranks.as_ref().is_none_or(|r| r.contains(&rank)))
}

/// Called once per rank before any step. Refuses graphs and bad settings; opens the rank's file.
pub(super) fn check_at_load(enable_cudagraph: bool, rank: usize, tp: usize) -> Result<()> {
    let c = match cfg() {
        Ok(None) => return Ok(()),
        Ok(Some(c)) => c,
        Err(e) => bail!("{e}"),
    };
    if enable_cudagraph {
        bail!(
            "ONECAT_DSV41_ROUTE_LOG_DIR needs eager mode: CUDA graphs are on (the router-id copy \
             after each MoE block cannot be captured)"
        );
    }
    if !armed(rank) {
        return Ok(());
    }
    std::fs::create_dir_all(&c.dir).with_context(|| format!("{}", c.dir.display()))?;
    let path = c.dir.join(format!("route_r{rank}.bin"));
    let f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .with_context(|| format!("route log {} (must not exist)", path.display()))?;
    let mut out = BufWriter::new(f);
    out.write_all(&encode_header(rank as u32, tp as u32))?;
    out.flush()?;
    logs()?.insert(
        rank,
        RankLog {
            out,
            step: 0,
            step_tokens: 0,
        },
    );
    tracing::warn!(rank, path = %path.display(), "router-id log ARMED (W9 diagnostics, eager only)");
    Ok(())
}

/// Step record: the tokens and positions of this step (from `prepare_step`).
pub(super) fn note_step(rank: usize, tok: &[i32], pos: &[i32]) -> Result<()> {
    if !armed(rank) {
        return Ok(());
    }
    if let Some(l) = logs()?.get_mut(&rank) {
        l.step += 1;
        l.step_tokens = tok.len().min(pos.len());
        l.out.write_all(&encode_step(
            l.step,
            &tok[..l.step_tokens],
            &pos[..l.step_tokens],
        ))?;
    }
    Ok(())
}

impl DeepseekV41Rank {
    /// Layer record: the router's expert ids of this step (after `run_moe_block`).
    pub(super) fn maybe_log_routes(
        &self,
        layer: usize,
        num_tokens: i32,
        stream: OnecatStream,
    ) -> Result<()> {
        if !armed(self.rank) {
            return Ok(());
        }
        let k = self.top_k as usize;
        let rows = num_tokens.max(0) as usize;
        let mut ids = vec![0i32; rows * k];
        let mut w = vec![0f32; rows * k];
        self.d_expert_ids.copy_to_host_slice(&mut ids, stream)?;
        self.d_expert_weights.copy_to_host_slice(&mut w, stream)?;
        ops_mem::stream_sync(stream)?;
        if let Some(l) = logs()?.get_mut(&self.rank) {
            // Rows past the step's tokens (padding, if any) are not routed tokens.
            let n = l.step_tokens.min(rows) * k;
            ids.truncate(n);
            w.truncate(n);
            l.out
                .write_all(&encode_layer(layer as u32, l.step, k as u32, &ids, &w))?;
            l.out.flush()?;
        }
        Ok(())
    }
}
