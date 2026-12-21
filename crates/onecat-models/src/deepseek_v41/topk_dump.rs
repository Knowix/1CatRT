// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb W24 diagnostic: indexer top-512 ids of every decode step, for hot-pool studies of
// a "latents in host RAM" design (lab-notes optb/research/VRAM-EFFICIENCY.md, test T2a).
//
// Off unless `ONECAT_DSV41_TOPK_DUMP_DIR` is set. When armed, ONE rank (default 0) copies, for each
// pure-decode step with at most `MAX_ROWS` rows, the top-512 ids of all rows at each of the 8
// indexer layers (2, 8, 14, 20, 24, 28, 32, 36) into pinned host memory.
//
// Results do not change when it is on:
//   * it only READS `d_idx_topk` (async device-to-host copies on the layer's own stream, enqueued
//     after the layer's attention), writes no device memory and allocates no VRAM (pinned host only,
//     allocated at load);
//   * steps being captured into a CUDA graph are skipped (no copy enqueued), and graph replays never
//     reach the hook, so it may ride along with graph-mode loads: it then records the steps that run
//     eager (for example chats above the graph length when long graphs are off).
// Timing does change slightly: see `host_us` in each record and the cost note in the doc.
//
// Data flow: copies of step k are enqueued during step k; one event is recorded after the last
// indexer layer; step k is written to disk in step k+1's `note_step` (the event has long completed
// by then, so `Event::sync` does not stall). The run's last dumped step is therefore not written.
//
// Files in `<dir>` (create_new, never overwritten):
//   topk_r<rank>.json  one line: format, groups, ratios, idx_topk, settings
//   topk_r<rank>.bin   records, little-endian:
//       u32 magic 'TKD1' | u32 rows | u32 group_mask | u32 host_us | u64 step_seq
//       rows x (i32 position, i32 token, i32 state_slot)
//       for each group g with bit g in group_mask: rows x idx_topk i32 (global compressed ids, -1 pad)
//
// Environment:
//   ONECAT_DSV41_TOPK_DUMP_DIR       output dir; unset or empty = off
//   ONECAT_DSV41_TOPK_DUMP_RANK      rank that dumps (default 0)
//   ONECAT_DSV41_TOPK_DUMP_MAX_ROWS  largest decode step dumped, 1..=64 (default 8)
//   ONECAT_DSV41_TOPK_DUMP_MIN_POS   dump a step only if its largest position is at least this (default 0)
//   ONECAT_DSV41_TOPK_DUMP_MAX_MIB   stop after the .bin reaches this size (default 512)

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow, bail};
use onecat_ops::engram_late::stream_is_capturing;
use onecat_ops::mem as ops_mem;
use onecat_ops::{DevicePtr, Event, OnecatStream, PinnedBuf, Session};

use super::DeepseekV41Rank;
use super::types::DeepseekV41Layer;
use crate::StepInput;

const PREFIX: &str = "ONECAT_DSV41_TOPK_DUMP";
pub(super) const MAGIC: u32 = u32::from_le_bytes(*b"TKD1");
/// Indexer layers in group order (`types.rs` `dsv41_is_index_source`).
pub(super) const GROUP_LAYERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// Compression ratio of the cache each group's ids point into (groups 3..7 share layer 20's cache).
pub(super) const GROUP_RATIOS: [i32; 8] = [2, 2, 2, 1, 1, 1, 1, 1];
const TOPK_MAX: usize = 512;

#[derive(Debug, Clone, PartialEq)]
pub(super) struct DumpCfg {
    pub dir: PathBuf,
    pub rank: usize,
    pub max_rows: usize,
    pub min_pos: i64,
    pub max_bytes: u64,
}

pub(super) fn cfg_from(get: impl Fn(&str) -> Option<String>) -> Result<Option<DumpCfg>> {
    let var = |s: &str| {
        get(&format!("{PREFIX}_{s}"))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let Some(dir) = var("DIR") else {
        return Ok(None);
    };
    let num = |s: &str, d: i64| -> Result<i64> {
        var(s).map_or(Ok(d), |v| {
            v.parse::<i64>()
                .with_context(|| format!("{PREFIX}_{s}={v}: not an integer"))
        })
    };
    let rank = num("RANK", 0)?;
    let max_rows = num("MAX_ROWS", 8)?;
    let min_pos = num("MIN_POS", 0)?;
    let max_mib = num("MAX_MIB", 512)?;
    if rank < 0 {
        bail!("{PREFIX}_RANK={rank}: must be >= 0");
    }
    if !(1..=64).contains(&max_rows) {
        bail!("{PREFIX}_MAX_ROWS={max_rows}: must be 1..=64");
    }
    if min_pos < 0 {
        bail!("{PREFIX}_MIN_POS={min_pos}: must be >= 0");
    }
    if !(1..=65_536).contains(&max_mib) {
        bail!("{PREFIX}_MAX_MIB={max_mib}: must be 1..=65536");
    }
    Ok(Some(DumpCfg {
        dir: PathBuf::from(dir),
        rank: rank as usize,
        max_rows: max_rows as usize,
        min_pos,
        max_bytes: (max_mib as u64) << 20,
    }))
}

fn cfg() -> Option<&'static DumpCfg> {
    static C: OnceLock<Option<DumpCfg>> = OnceLock::new();
    C.get_or_init(|| cfg_from(|k| std::env::var(k).ok()).ok().flatten())
        .as_ref()
}

/// Rows of one dumped step: (position, token, state slot).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct StepRows {
    pub pos: Vec<i32>,
    pub tok: Vec<i32>,
    pub slot: Vec<i32>,
}

/// The step-selection rule, separate from CUDA so it can be unit-tested.
pub(super) fn select_step(c: &DumpCfg, input: &StepInput) -> Option<StepRows> {
    let n = input.num_tokens.max(0) as usize;
    if !input.is_pure_decode || n == 0 || n > c.max_rows || input.num_seqs as usize != n {
        return None;
    }
    if input.positions.len() < n || input.token_ids.len() < n || input.state_slots.len() < n {
        return None;
    }
    let max_pos = input.positions[..n].iter().copied().max().unwrap_or(-1) as i64;
    if max_pos < c.min_pos {
        return None;
    }
    Some(StepRows {
        pos: input.positions[..n].to_vec(),
        tok: input.token_ids[..n].to_vec(),
        slot: input.state_slots[..n].to_vec(),
    })
}

/// Group index of an indexer layer, if it is one of the 8.
pub(super) fn group_of(layer: usize) -> Option<usize> {
    GROUP_LAYERS.iter().position(|&l| l == layer)
}

/// One record in the `.bin` format above. `topk` holds 8 x `max_rows` x `idx_topk` ids (group-major).
pub(super) fn encode_record(
    rows: &StepRows,
    mask: u32,
    host_us: u32,
    step_seq: u64,
    topk: &[i32],
    max_rows: usize,
    idx_topk: usize,
) -> Vec<u8> {
    let n = rows.pos.len();
    let groups = mask.count_ones() as usize;
    let mut v = Vec::with_capacity(24 + n * 12 + groups * n * idx_topk * 4);
    v.extend_from_slice(&MAGIC.to_le_bytes());
    v.extend_from_slice(&(n as u32).to_le_bytes());
    v.extend_from_slice(&mask.to_le_bytes());
    v.extend_from_slice(&host_us.to_le_bytes());
    v.extend_from_slice(&step_seq.to_le_bytes());
    for i in 0..n {
        v.extend_from_slice(&rows.pos[i].to_le_bytes());
        v.extend_from_slice(&rows.tok[i].to_le_bytes());
        v.extend_from_slice(&rows.slot[i].to_le_bytes());
    }
    for g in 0..GROUP_LAYERS.len() {
        if mask & (1 << g) == 0 {
            continue;
        }
        let base = g * max_rows * idx_topk;
        for &id in &topk[base..base + n * idx_topk] {
            v.extend_from_slice(&id.to_le_bytes());
        }
    }
    v
}

struct Armed {
    rows: StepRows,
    mask: u32,
    capture_seen: bool,
    host_ns: u128,
    step_seq: u64,
}

struct State {
    cfg: DumpCfg,
    idx_topk: usize,
    pinned: PinnedBuf<i32>,
    event: Option<Event>,
    out: BufWriter<File>,
    bytes: u64,
    step_seq: u64,
    armed: Option<Armed>,
    pending: Option<Armed>,
    written: u64,
    skipped_capture: u64,
    skipped_partial: u64,
    full: bool,
}

// SAFETY: the pinned buffer and the event are only touched under the mutex.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn open_new(path: &Path) -> Result<File> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {} (old dump? use a new dir)", path.display()))
}

/// Load hook: on the dumping rank, opens the files and allocates the pinned staging buffer.
/// Allowed with CUDA graphs on (captured steps are skipped). Bad settings fail the load.
pub(super) fn check_at_load(rank: usize, idx_topk: i32) -> Result<()> {
    let c = cfg_from(|k| std::env::var(k).ok())
        .context("diagnostic top-k dump ONECAT_DSV41_TOPK_DUMP_*: bad value")?;
    let Some(c) = c else {
        return Ok(());
    };
    if rank != c.rank {
        return Ok(());
    }
    let k = idx_topk.max(0) as usize;
    if k == 0 || k > TOPK_MAX {
        bail!("{PREFIX}: idx_topk {idx_topk} outside 1..={TOPK_MAX}");
    }
    std::fs::create_dir_all(&c.dir).with_context(|| format!("mkdir {}", c.dir.display()))?;
    let meta = format!(
        "{{\"format\":\"w24-topk-v1\",\"rank\":{rank},\"idx_topk\":{k},\"groups\":{:?},\
         \"ratios\":{:?},\"max_rows\":{},\"min_pos\":{},\"max_bytes\":{}}}\n",
        GROUP_LAYERS, GROUP_RATIOS, c.max_rows, c.min_pos, c.max_bytes
    );
    open_new(&c.dir.join(format!("topk_r{rank}.json")))?.write_all(meta.as_bytes())?;
    let out = BufWriter::new(open_new(&c.dir.join(format!("topk_r{rank}.bin")))?);
    let pinned = PinnedBuf::<i32>::filled(GROUP_LAYERS.len() * c.max_rows * k, -2)?;
    tracing::warn!(rank, dir = %c.dir.display(), max_rows = c.max_rows, min_pos = c.min_pos,
        "diagnostic top-k dump ARMED ({PREFIX}_*): reads d_idx_topk only, pinned host staging");
    let mut g = STATE
        .lock()
        .map_err(|_| anyhow!("top-k dump: lock poisoned"))?;
    *g = Some(State {
        cfg: c,
        idx_topk: k,
        pinned,
        event: None,
        out,
        bytes: 0,
        step_seq: 0,
        armed: None,
        pending: None,
        written: 0,
        skipped_capture: 0,
        skipped_partial: 0,
        full: false,
    });
    Ok(())
}

/// Writes the pending step (its copies have completed by the time this is called).
fn flush_pending(s: &mut State) -> Result<()> {
    let Some(p) = s.pending.take() else {
        return Ok(());
    };
    let t = Instant::now();
    if let Some(ev) = s.event.as_ref() {
        ev.sync()?;
    }
    let host_us = ((p.host_ns + t.elapsed().as_nanos()) / 1_000).min(u32::MAX as u128) as u32;
    let rec = encode_record(
        &p.rows,
        p.mask,
        host_us,
        p.step_seq,
        &s.pinned,
        s.cfg.max_rows,
        s.idx_topk,
    );
    s.out.write_all(&rec)?;
    s.bytes += rec.len() as u64;
    s.written += 1;
    if s.bytes >= s.cfg.max_bytes {
        s.out.flush()?;
        s.full = true;
        tracing::warn!(
            written = s.written,
            bytes = s.bytes,
            "top-k dump reached MAX_MIB; stopped"
        );
    } else if s.written.is_multiple_of(256) {
        s.out.flush()?;
    }
    Ok(())
}

/// prepare_step hook: writes the previous step, then arms this step if it qualifies.
pub(super) fn note_step(rank: usize, input: &StepInput) -> Result<()> {
    let Some(c) = cfg() else {
        return Ok(());
    };
    if rank != c.rank {
        return Ok(());
    }
    let mut g = STATE
        .lock()
        .map_err(|_| anyhow!("top-k dump: lock poisoned"))?;
    let Some(s) = g.as_mut() else {
        return Ok(());
    };
    flush_pending(s)?;
    if let Some(a) = s.armed.take() {
        // Armed but never completed: captured, replayed from a graph, or cut short.
        if a.capture_seen {
            s.skipped_capture += 1;
        } else {
            s.skipped_partial += 1;
        }
    }
    if s.full {
        return Ok(());
    }
    s.step_seq += 1;
    s.armed = select_step(&s.cfg, input).map(|rows| Armed {
        rows,
        mask: 0,
        capture_seen: false,
        host_ns: 0,
        step_seq: s.step_seq,
    });
    Ok(())
}

impl DeepseekV41Rank {
    /// After an indexer layer's attention: enqueue the copy of this step's top-512 rows.
    pub(super) fn topk_dump_layer(
        &self,
        sess: &Session,
        layer: &DeepseekV41Layer,
        stream: OnecatStream,
    ) -> Result<()> {
        let Some(c) = cfg() else {
            return Ok(());
        };
        if self.rank != c.rank || layer.indexer.is_none() {
            return Ok(());
        }
        let Some(grp) = group_of(layer.global_id) else {
            return Ok(());
        };
        let mut g = STATE
            .lock()
            .map_err(|_| anyhow!("top-k dump: lock poisoned"))?;
        let Some(s) = g.as_mut() else {
            return Ok(());
        };
        let Some(a) = s.armed.as_mut() else {
            return Ok(());
        };
        let t = Instant::now();
        if stream_is_capturing(stream)? {
            a.capture_seen = true;
            return Ok(());
        }
        let n = a.rows.pos.len();
        let k = s.idx_topk;
        let bytes = n * k * 4;
        if bytes > self.d_idx_topk.len() {
            bail!("top-k dump: {n} rows x {k} ids exceed d_idx_topk");
        }
        let dst = s
            .pinned
            .as_host_mut_ptr()
            .byte_add(grp * c.max_rows * k * 4);
        ops_mem::memcpy_d2h_host_async(dst, DevicePtr::from_buf(&self.d_idx_topk), bytes, stream)?;
        a.mask |= 1 << grp;
        a.host_ns += t.elapsed().as_nanos();
        if grp + 1 == GROUP_LAYERS.len() {
            if s.event.is_none() {
                s.event = Some(Event::new(sess, false)?);
            }
            if let Some(ev) = s.event.as_ref() {
                ev.record(stream)?;
            }
            let mut done = s
                .armed
                .take()
                .ok_or_else(|| anyhow!("top-k dump: lost step"))?;
            if done.capture_seen {
                s.skipped_capture += 1;
            } else {
                done.host_ns += t.elapsed().as_nanos();
                s.pending = Some(done);
            }
        }
        Ok(())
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

    fn step(n: usize, decode: bool, base_pos: i32) -> StepInput {
        StepInput {
            token_ids: (0..n as i32).map(|i| 100 + i).collect(),
            positions: (0..n as i32).map(|i| base_pos + 1000 * i).collect(),
            slot_mapping: Vec::new(),
            block_table: Vec::new(),
            max_blocks_per_seq: 0,
            seq_lens: Vec::new(),
            query_start_loc: Vec::new(),
            state_slots: (0..n as i32).collect(),
            reset_state_slots: Vec::new(),
            logit_token_indices: Vec::new(),
            num_seqs: if decode { n as i32 } else { 1 },
            num_tokens: n as i32,
            max_q_len: 1,
            max_kv_len: 0,
            is_pure_decode: decode,
            prompt_skip: Default::default(),
            mtp_shifted_tokens: Vec::new(),
            mtp_seq_slots: Vec::new(),
            mtp_produces_output: Vec::new(),
            engram_prefix_seeds: Vec::new(),
            vision_inputs: Vec::new(),
            mrope_positions: None,
            rope_pos_deltas: Vec::new(),
            lora_adapter_ids: Vec::new(),
        }
    }

    #[test]
    fn cfg_parse_and_limits() {
        assert_eq!(cfg_from(vars(&[])).unwrap(), None);
        assert_eq!(
            cfg_from(vars(&[("ONECAT_DSV41_TOPK_DUMP_DIR", "  ")])).unwrap(),
            None
        );
        let c = cfg_from(vars(&[("ONECAT_DSV41_TOPK_DUMP_DIR", "/x")]))
            .unwrap()
            .unwrap();
        assert_eq!(
            (c.rank, c.max_rows, c.min_pos, c.max_bytes),
            (0, 8, 0, 512 << 20)
        );
        let c = cfg_from(vars(&[
            ("ONECAT_DSV41_TOPK_DUMP_DIR", "/x"),
            ("ONECAT_DSV41_TOPK_DUMP_RANK", "2"),
            ("ONECAT_DSV41_TOPK_DUMP_MAX_ROWS", "5"),
            ("ONECAT_DSV41_TOPK_DUMP_MIN_POS", "16384"),
            ("ONECAT_DSV41_TOPK_DUMP_MAX_MIB", "64"),
        ]))
        .unwrap()
        .unwrap();
        assert_eq!(
            (c.rank, c.max_rows, c.min_pos, c.max_bytes),
            (2, 5, 16384, 64 << 20)
        );
        for (k, v) in [
            ("MAX_ROWS", "0"),
            ("MAX_ROWS", "65"),
            ("MIN_POS", "-1"),
            ("RANK", "x"),
            ("MAX_MIB", "0"),
        ] {
            let key = format!("ONECAT_DSV41_TOPK_DUMP_{k}");
            assert!(
                cfg_from(vars(&[
                    ("ONECAT_DSV41_TOPK_DUMP_DIR", "/x"),
                    (key.as_str(), v)
                ]))
                .is_err(),
                "{k}={v}"
            );
        }
    }

    #[test]
    fn step_selection() {
        let c = cfg_from(vars(&[
            ("ONECAT_DSV41_TOPK_DUMP_DIR", "/x"),
            ("ONECAT_DSV41_TOPK_DUMP_MAX_ROWS", "5"),
            ("ONECAT_DSV41_TOPK_DUMP_MIN_POS", "20000"),
        ]))
        .unwrap()
        .unwrap();
        // prefill chunk: never
        assert!(select_step(&c, &step(512, false, 30000)).is_none());
        // decode below MIN_POS (largest position 19,999 + 1000): no
        assert!(select_step(&c, &step(1, true, 19_999)).is_none());
        // decode, one row past MIN_POS: yes, rows kept in order
        let r = select_step(&c, &step(5, true, 16_000)).unwrap();
        assert_eq!(r.pos, vec![16_000, 17_000, 18_000, 19_000, 20_000]);
        assert_eq!(r.slot, vec![0, 1, 2, 3, 4]);
        // more rows than MAX_ROWS: no
        assert!(select_step(&c, &step(6, true, 30_000)).is_none());
        // a verify-like step (several rows of one sequence): no
        let mut v = step(4, true, 30_000);
        v.num_seqs = 1;
        assert!(select_step(&c, &v).is_none());
    }

    #[test]
    fn groups_and_record_roundtrip() {
        assert_eq!(group_of(2), Some(0));
        assert_eq!(group_of(36), Some(7));
        assert_eq!(group_of(3), None);
        assert_eq!(group_of(40), None);
        let (max_rows, k) = (3usize, 4usize);
        let mut topk = vec![-2i32; 8 * max_rows * k];
        for g in 0..8 {
            for r in 0..2 {
                for j in 0..k {
                    topk[g * max_rows * k + r * k + j] = (g * 1000 + r * 100 + j) as i32;
                }
            }
        }
        let rows = StepRows {
            pos: vec![7, 9],
            tok: vec![1, 2],
            slot: vec![4, 5],
        };
        let mask = 0b1000_0101u32;
        let rec = encode_record(&rows, mask, 33, 12, &topk, max_rows, k);
        let rd = |o: usize| u32::from_le_bytes(rec[o..o + 4].try_into().unwrap());
        assert_eq!(rd(0), MAGIC);
        assert_eq!((rd(4), rd(8), rd(12)), (2, mask, 33));
        assert_eq!(u64::from_le_bytes(rec[16..24].try_into().unwrap()), 12);
        assert_eq!(rec.len(), 24 + 2 * 12 + 3 * 2 * k * 4);
        let ids: Vec<i32> = rec[48..]
            .chunks(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        // groups 0, 2, 7 in order, 2 rows each, the -2 padding of row 2 never written
        assert_eq!(&ids[..4], &[0, 1, 2, 3]);
        assert_eq!(&ids[4..8], &[100, 101, 102, 103]);
        assert_eq!(&ids[8..12], &[2000, 2001, 2002, 2003]);
        assert_eq!(&ids[16..20], &[7000, 7001, 7002, 7003]);
        assert!(!ids.contains(&-2));
        // Golden bytes, shared with research/t2/test_topk_sim.py (the Python reader's twin encoder).
        let hex: String = rec.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, GOLDEN_HEX);
    }

    const GOLDEN_HEX: &str = "544b44310200000085000000210000000c0000000000000007000000010000000400000009000000020000000500000000000000010000000200000003000000640000006500000066000000670000\
        00d0070000d1070000d2070000d307000034080000350800003608000037080000581b0000591b00005a1b00005b1b0000bc1b0000bd1b0000be1b0000bf1b0000";
}
