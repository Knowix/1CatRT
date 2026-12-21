// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb W18 diagnostic: per-layer probe of the LAST row of chosen steps (DCP vs no-DCP split).
//
// The W18 tripwire (no-DCP vs DCP, same tokens, logprob drift growing over decode steps) needs the
// first layer / op where the two runs part. This hook (off unless `ONECAT_DSV41_PROBE_DIR` is set)
// copies, for the step's last row only, per layer and per rank:
//   hid  d_hidden_fp32      [4*H] f32   residual (mHC) state entering the layer
//   bin  d_block_in         [H]   f16   attention input (after collapse + RMSNorm)
//   ao   d_attn_out         [heads_local*head_dim] f16  attention output after the LSE merge
//   tk   d_idx_topk         [idx_topk] i32  indexer top-512 (indexer layers only)
//   bo   d_block_out_fp16   [H]   f16   wo_b output (rank partial when the AR is fused, see meta)
//   mx   d_block_in         [H]   f16   MoE input (after the post-attention mHC transition)
//   rl   d_router_logits    [E]   f32   router logits
//   ids  d_expert_ids       [top_k] i32, w d_expert_weights [top_k] f32
//   mo   d_block_out_fp32   [H]   f32   MoE block output (rank partial when the AR is fused)
// Files: <dir>/p<last_pos>/L<layer:02>/<name>_r<rank>.bin, plus <dir>/p<last_pos>/meta_r<rank>.json.
//
// Environment:
//   ONECAT_DSV41_PROBE_DIR       output dir; unset or empty = off
//   ONECAT_DSV41_PROBE_LAST_POS  comma list: a step is probed when its last row has one of these
//                                positions (prefill of an N-token prompt: N-1; decode step k: N+k-1)
// One probe per (rank, position) per process; files are create_new (never overwritten).
// Eager only (host copies + stream syncs): the load fails with CUDA graphs on.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DevicePtr, OnecatStream};

use super::DeepseekV41Rank;
use super::diag_capture::{le, parse_layers, write_new};
use super::types::DeepseekV41Layer;

const PREFIX: &str = "ONECAT_DSV41_PROBE";

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ProbeCfg {
    pub dir: PathBuf,
    pub last_pos: Vec<usize>,
}

pub(super) fn cfg_from(get: impl Fn(&str) -> Option<String>) -> Result<Option<ProbeCfg>> {
    let var = |s: &str| {
        get(&format!("{PREFIX}_{s}"))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let Some(dir) = var("DIR") else {
        return Ok(None);
    };
    let pos = var("LAST_POS").ok_or_else(|| anyhow!("{PREFIX}_LAST_POS must be set"))?;
    let last_pos = parse_layers(&pos).with_context(|| format!("{PREFIX}_LAST_POS"))?;
    Ok(Some(ProbeCfg {
        dir: PathBuf::from(dir),
        last_pos,
    }))
}

fn cfg() -> Option<&'static ProbeCfg> {
    static C: OnceLock<Option<ProbeCfg>> = OnceLock::new();
    C.get_or_init(|| cfg_from(|k| std::env::var(k).ok()).ok().flatten())
        .as_ref()
}

pub(super) fn check(enable_cudagraph: bool, get: impl Fn(&str) -> Option<String>) -> Result<()> {
    let c = cfg_from(get).context("diagnostic probe ONECAT_DSV41_PROBE_*: bad value")?;
    if c.is_some() && enable_cudagraph {
        bail!("{PREFIX}_DIR is set but CUDA graphs are on: the probe is eager only (GRAPHS=0)");
    }
    Ok(())
}

pub(super) fn check_at_load(enable_cudagraph: bool, rank: usize) -> Result<()> {
    check(enable_cudagraph, |k| std::env::var(k).ok())?;
    if let Some(c) = cfg() {
        tracing::warn!(rank, dir = %c.dir.display(), last_pos = ?c.last_pos,
            "diagnostic layer probe ARMED (eager only, {PREFIX}_* set)");
    }
    Ok(())
}

/// (row, position, token, num_tokens) of the step being probed.
type Probed = (usize, i32, i32, i32);

/// Per rank: the step being probed, or absent.
static ACTIVE: Mutex<Vec<Option<Probed>>> = Mutex::new(Vec::new());
static DONE: Mutex<Option<HashSet<(usize, i32)>>> = Mutex::new(None);

/// prepare_step hook (via diag_capture::note_step): arms the probe for this rank's step when its
/// last row's position is listed.
pub(super) fn note_step(rank: usize, token_ids: &[i32], positions: &[i32]) {
    let Some(c) = cfg() else {
        return;
    };
    let n = positions.len().min(token_ids.len());
    let mut hit = None;
    if n > 0 {
        let p = positions[n - 1];
        if p >= 0 && c.last_pos.contains(&(p as usize)) {
            let fresh = DONE
                .lock()
                .map(|mut g| g.get_or_insert_with(HashSet::new).insert((rank, p)))
                .unwrap_or(false);
            if fresh {
                hit = Some((n - 1, p, token_ids[n - 1], n as i32));
            }
        }
    }
    if let Ok(mut g) = ACTIVE.lock() {
        if g.len() <= rank {
            g.resize(rank + 1, None);
        }
        g[rank] = hit;
    }
}

fn active(rank: usize) -> Option<Probed> {
    cfg()?;
    ACTIVE.lock().ok()?.get(rank).copied().flatten()
}

impl DeepseekV41Rank {
    fn probe_row<T: Copy + Default>(
        &self,
        buf: &DeviceBuffer,
        row: usize,
        width: usize,
        stream: OnecatStream,
    ) -> Result<Vec<T>> {
        let mut v = vec![T::default(); width];
        let off = row * width * std::mem::size_of::<T>();
        if off + width * std::mem::size_of::<T>() > buf.len() {
            bail!("probe: row {row} x {width} is outside the buffer");
        }
        ops_mem::memcpy_d2h_slice_async(&mut v, DevicePtr::from_buf_offset(buf, off), stream)?;
        Ok(v)
    }

    /// Syncs and writes `out` under <dir>/p<pos>/L<layer>/ for the probed step.
    fn probe_write(
        &self,
        layer: usize,
        pos: i32,
        out: Vec<(&str, Vec<u8>)>,
        s: OnecatStream,
    ) -> Result<()> {
        ops_mem::stream_sync(s)?;
        let c = cfg().ok_or_else(|| anyhow!("probe: armed without a config"))?;
        let ld = c.dir.join(format!("p{pos}")).join(format!("L{layer:02}"));
        std::fs::create_dir_all(&ld).with_context(|| format!("mkdir {}", ld.display()))?;
        for (name, bytes) in out {
            write_new(&ld.join(format!("{name}_r{}.bin", self.rank)), &bytes)?;
        }
        Ok(())
    }

    /// Before attention: residual state (`hid`) and attention input (`bin`); meta once per step.
    pub(super) fn probe_attn_in(&self, layer: &DeepseekV41Layer, s: OnecatStream) -> Result<()> {
        let Some((row, pos, tok, nt)) = active(self.rank) else {
            return Ok(());
        };
        let h = self.hidden_size as usize;
        let hid: Vec<f32> = self.probe_row(&self.d_hidden_fp32, row, 4 * h, s)?;
        let bin: Vec<u16> = self.probe_row(&self.d_block_in, row, h, s)?;
        let out = vec![
            ("hid", le(&hid, f32::to_le_bytes)),
            ("bin", le(&bin, u16::to_le_bytes)),
        ];
        self.probe_write(layer.global_id, pos, out, s)?;
        let c = cfg().ok_or_else(|| anyhow!("probe: armed without a config"))?;
        let meta = c
            .dir
            .join(format!("p{pos}"))
            .join(format!("meta_r{}.json", self.rank));
        if !meta.exists() {
            let m = format!(
                "{{\"rank\":{},\"pos\":{pos},\"tok\":{tok},\"num_tokens\":{nt},\"row\":{row},\
                 \"hidden\":{h},\"local_q_heads\":{},\"head_dim\":{},\"idx_topk\":{},\
                 \"num_experts\":{},\"top_k\":{},\"tp\":{},\"dcp_size\":{}}}\n",
                self.rank,
                self.local_q_heads,
                self.head_dim,
                self.idx_topk,
                self.num_experts,
                self.top_k,
                self.tp_size,
                self.dcp_size
            );
            write_new(&meta, m.as_bytes())?;
        }
        Ok(())
    }

    /// After attention: output after the LSE merge (`ao`), wo_b output (`bo`, or `bo_partial` when
    /// the AR is fused into the next mHC transition) and the indexer top-512 (`tk`).
    pub(super) fn probe_attn_out(
        &self,
        layer: &DeepseekV41Layer,
        fused: bool,
        s: OnecatStream,
    ) -> Result<()> {
        let Some((row, pos, ..)) = active(self.rank) else {
            return Ok(());
        };
        let h = self.hidden_size as usize;
        let aw = (self.local_q_heads * self.head_dim) as usize;
        let ao: Vec<u16> = self.probe_row(&self.d_attn_out, row, aw, s)?;
        let bo: Vec<u16> = self.probe_row(&self.d_block_out_fp16, row, h, s)?;
        let bo_name = if fused && self.tp_size > 1 {
            "bo_partial"
        } else {
            "bo"
        };
        let mut out = vec![
            ("ao", le(&ao, u16::to_le_bytes)),
            (bo_name, le(&bo, u16::to_le_bytes)),
        ];
        if layer.indexer.is_some() {
            let tk: Vec<i32> = self.probe_row(&self.d_idx_topk, row, self.idx_topk as usize, s)?;
            out.push(("tk", le(&tk, i32::to_le_bytes)));
        }
        self.probe_write(layer.global_id, pos, out, s)
    }

    /// After the MoE block: its input (`mx`), router logits (`rl`), top-k ids / weights and the
    /// block output (`mo`, or `mo_partial` when the AR is fused into the next transition).
    pub(super) fn probe_moe(
        &self,
        layer: &DeepseekV41Layer,
        fused: bool,
        s: OnecatStream,
    ) -> Result<()> {
        let Some((row, pos, ..)) = active(self.rank) else {
            return Ok(());
        };
        let (h, e, k) = (
            self.hidden_size as usize,
            self.num_experts as usize,
            self.top_k as usize,
        );
        let mx: Vec<u16> = self.probe_row(&self.d_block_in, row, h, s)?;
        let rl: Vec<f32> = self.probe_row(&self.d_router_logits, row, e, s)?;
        let ids: Vec<i32> = self.probe_row(&self.d_expert_ids, row, k, s)?;
        let w: Vec<f32> = self.probe_row(&self.d_expert_weights, row, k, s)?;
        let mo: Vec<f32> = self.probe_row(&self.d_block_out_fp32, row, h, s)?;
        let mo_name = if fused && self.tp_size > 1 {
            "mo_partial"
        } else {
            "mo"
        };
        let out = vec![
            ("mx", le(&mx, u16::to_le_bytes)),
            ("rl", le(&rl, f32::to_le_bytes)),
            ("ids", le(&ids, i32::to_le_bytes)),
            ("w", le(&w, f32::to_le_bytes)),
            (mo_name, le(&mo, f32::to_le_bytes)),
        ];
        self.probe_write(layer.global_id, pos, out, s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn vars(kv: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let m: HashMap<String, String> = kv
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    #[test]
    fn probe_cfg_parse_and_graph_refusal() {
        assert_eq!(cfg_from(vars(&[])).unwrap(), None);
        assert_eq!(
            cfg_from(vars(&[("ONECAT_DSV41_PROBE_DIR", " ")])).unwrap(),
            None
        );
        assert!(cfg_from(vars(&[("ONECAT_DSV41_PROBE_DIR", "/x")])).is_err());
        let c = cfg_from(vars(&[
            ("ONECAT_DSV41_PROBE_DIR", "/x"),
            ("ONECAT_DSV41_PROBE_LAST_POS", "24, 25,64"),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(c.last_pos, vec![24, 25, 64]);
        let armed = vars(&[
            ("ONECAT_DSV41_PROBE_DIR", "/x"),
            ("ONECAT_DSV41_PROBE_LAST_POS", "3"),
        ]);
        assert!(check(true, &armed).is_err());
        assert!(check(false, &armed).is_ok());
        assert!(check(true, vars(&[])).is_ok());
        assert!(
            check(
                false,
                vars(&[
                    ("ONECAT_DSV41_PROBE_DIR", "/x"),
                    ("ONECAT_DSV41_PROBE_LAST_POS", "a")
                ])
            )
            .is_err()
        );
    }
}
