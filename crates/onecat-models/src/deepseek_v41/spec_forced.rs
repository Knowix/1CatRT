// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w20-rollback — debug switch: scripted DSpark rounds with a per-row dump.
//
// Off by default. `ONECAT_DSV41_SPEC_FORCED=<script.json>` with
// `ONECAT_DSV41_SPEC_FORCED_DUMP=<dir>` (both or neither) replaces, in chosen graph rounds, the
// drafter's tokens and the committed tokens by the ones of a script. The verify forward, the c2
// snapshot, the accept commit and every rollback are the production path, so the question "does a
// rejected draft leave state behind" can be asked with the same text and the same row positions in
// two runs that differ only in the rejected rows. Never for serving: the answer is the script's.
//
// Script: `{"requests": [{"name", "prompt_len", "first", "rounds": [{"pos", "last", "drafts",
// "out", "poison"}]}]}`. Requests are taken in order: a round at `pos == prompt_len` whose last
// token is `first` starts the next one. A round runs scripted when its position and last token
// match; else it runs as usual (rank 0 warns, and the dump has no line for it).
//   drafts  0..=K tokens to verify (fewer than K needs the window's narrower verify graphs; 0 = a
//           true 1-row round, needs ONECAT_DSV41_SPEC_WINDOW_MIN=0 so that its graph is captured)
//   out     1..=drafts+1 tokens to commit; the engine accepts `out.len() - 1` drafts
//   poison  overwrite before the verify: 0 nothing; 1 finite garbage / 2 NaN on the window ring,
//           compressed KV and index-key entries of positions `pos..=pos+K` (what a rejected row may
//           have left: a clean rollback never reads them); 3 = positive control, garbage on the
//           last VALID entries (the logits must change)
//
// Dump: `<dir>/forced_r<rank>.jsonl`, one line per scripted round: the state entering the round
// (hashes per layer / cache over valid positions, the c2 partial states as bytes in
// `c2_r<rank>.bin`; `*_last`: the newest `LAST` positions one by one, oldest first, so that two
// runs with other round widths can be compared at one position; compressed entries as KV and index
// key), then per verify row the rank's logits hash, top-20 FP16 bit patterns with ids, log-sum-exp,
// final hidden hash, Engram row hashes, and the model's own argmax.

use std::collections::{HashMap, hash_map::DefaultHasher};
use std::fs::{File, OpenOptions};
use std::hash::Hasher;
use std::io::Write;
use std::path::PathBuf;

use anyhow::{Context, Result, anyhow, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceBuffer, DeviceMutPtr, DevicePtr, OnecatStream};
use serde_json::{Value, json};
use tracing::warn;

use crate::MtpRoundInput;
use crate::blocks::f16_to_f32;

use super::DeepseekV41Rank;
use super::spec_window::{DRAFT_PAD, VERIFY_PAD};
use super::types::{DSV41_ENGRAM_HEADS, DSV41_WIN_RING_LEN};

pub const ENV_SPEC_FORCED: &str = "ONECAT_DSV41_SPEC_FORCED";
pub const ENV_SPEC_FORCED_DUMP: &str = "ONECAT_DSV41_SPEC_FORCED_DUMP";

const TOP: usize = 20;
/// Newest positions (and compressed entries) hashed one by one.
const LAST: i32 = 6;
const RING_ROW_BYTES: usize = 512 * 2;
const C2_SLOT_BYTES: usize = 2 * 512 * 4;
/// Positions the window attention of a row can read: `pos - 127 ..= pos`.
const WINDOW: i32 = 128;
/// 0x42 bytes: FP16 3.13, INT8 66, FP32 48.6 (loud but finite); 0xFF bytes: NaN.
const GARBAGE: i32 = 0x42;
const NAN_BYTES: i32 = 0xFF;

#[derive(Debug, Clone, PartialEq)]
pub struct ForcedRound {
    pub pos: i32,
    pub last: i32,
    pub drafts: Vec<i32>,
    pub out: Vec<i32>,
    pub poison: u8,
}

impl ForcedRound {
    /// Drafts to verify.
    pub fn w(&self) -> usize {
        self.drafts.len()
    }

    /// What the engine gets: it accepts exactly `out.len() - 1` drafts and commits `out`.
    pub fn outputs(&self, k: usize) -> (Vec<i32>, Vec<i32>) {
        let n = self.out.len();
        let mut d = self.out[..(n - 1).min(k)].to_vec();
        d.resize(k, DRAFT_PAD);
        let mut v = self.out.clone();
        v.resize(k + 1, VERIFY_PAD);
        (d, v)
    }
}

#[derive(Debug, Clone, PartialEq)]
struct ForcedReq {
    name: String,
    prompt_len: i32,
    first: i32,
    rounds: HashMap<i32, ForcedRound>,
}

fn int(v: &Value, key: &str) -> Result<i32> {
    v.get(key)
        .and_then(Value::as_i64)
        .and_then(|x| i32::try_from(x).ok())
        .ok_or_else(|| anyhow!("forced script: missing or bad number {key}"))
}

fn ints(v: &Value, key: &str) -> Result<Vec<i32>> {
    v.get(key)
        .and_then(Value::as_array)
        .and_then(|a| {
            a.iter()
                .map(|x| x.as_i64().and_then(|x| i32::try_from(x).ok()))
                .collect()
        })
        .ok_or_else(|| anyhow!("forced script: missing or bad token list {key}"))
}

fn parse_script(text: &str, k: usize) -> Result<Vec<ForcedReq>> {
    let root: Value = serde_json::from_str(text).context("forced script: not JSON")?;
    let list = |v: &Value, key: &str| -> Result<Vec<Value>> {
        v.get(key)
            .and_then(Value::as_array)
            .cloned()
            .ok_or_else(|| anyhow!("forced script: missing list {key}"))
    };
    let mut reqs = Vec::new();
    for r in list(&root, "requests")? {
        let name = r.get("name").and_then(Value::as_str).unwrap_or("").into();
        let mut rounds = HashMap::new();
        for x in list(&r, "rounds")? {
            let f = ForcedRound {
                pos: int(&x, "pos")?,
                last: int(&x, "last")?,
                drafts: ints(&x, "drafts")?,
                out: ints(&x, "out")?,
                poison: x.get("poison").and_then(Value::as_u64).unwrap_or(0) as u8,
            };
            ensure!(
                f.w() <= k
                    && (1..=f.w() + 1).contains(&f.out.len())
                    && f.drafts.iter().chain(&f.out).all(|&t| t >= 0)
                    && f.pos > 0
                    && f.poison <= 3,
                "forced script {name}: bad round at {} (K = {k})",
                f.pos
            );
            ensure!(
                rounds.insert(f.pos, f).is_none(),
                "forced script {name}: two rounds at one position"
            );
        }
        reqs.push(ForcedReq {
            name,
            prompt_len: int(&r, "prompt_len")?,
            first: int(&r, "first")?,
            rounds,
        });
    }
    ensure!(!reqs.is_empty(), "forced script: no requests");
    Ok(reqs)
}

/// Script position of one rank (`SpecGraphState::forced`); every rank reads the same script and
/// the same rounds, so all ranks take the same decisions.
#[derive(Debug)]
pub struct SpecForced {
    reqs: Vec<ForcedReq>,
    next: usize,
    rows: File,
    c2: File,
    c2_at: usize,
    lines: usize,
}

impl SpecForced {
    /// `None` when both variables are unset or empty.
    pub fn build(
        get: impl Fn(&str) -> Option<String>,
        k: usize,
        rank: usize,
    ) -> Result<Option<Self>> {
        let var = |key: &str| get(key).filter(|v| !v.trim().is_empty());
        let (script, dir) = match (var(ENV_SPEC_FORCED), var(ENV_SPEC_FORCED_DUMP)) {
            (None, None) => return Ok(None),
            (Some(s), Some(d)) => (s, PathBuf::from(d)),
            _ => anyhow::bail!("{ENV_SPEC_FORCED} and {ENV_SPEC_FORCED_DUMP} go together"),
        };
        let text = std::fs::read_to_string(&script).with_context(|| script.clone())?;
        let reqs = parse_script(&text, k)?;
        std::fs::create_dir_all(&dir)?;
        let open = |name: String| -> Result<File> {
            let p = dir.join(name);
            let f = OpenOptions::new().write(true).create_new(true).open(&p);
            f.with_context(|| p.display().to_string())
        };
        let (rows, c2) = (
            open(format!("forced_r{rank}.jsonl"))?,
            open(format!("c2_r{rank}.bin"))?,
        );
        if rank == 0 {
            warn!(script = %script, requests = reqs.len(), dir = %dir.display(),
                "DSV41 spec FORCED: scripted rounds, answers come from the script (debug only)");
        }
        Ok(Some(Self {
            reqs,
            next: 0,
            rows,
            c2,
            c2_at: 0,
            lines: 0,
        }))
    }

    /// The scripted round for `(pos, last)`, moving to the next request when it starts there.
    fn take(&mut self, pos: i32, last: i32) -> Option<(String, ForcedRound)> {
        if let Some(r) = self.reqs.get(self.next)
            && r.prompt_len == pos
            && r.first == last
        {
            self.next += 1;
        }
        let r = self.reqs.get(self.next.checked_sub(1)?)?;
        let f = r.rounds.get(&pos).filter(|f| f.last == last)?;
        Some((r.name.clone(), f.clone()))
    }
}

/// A scripted round in flight: its script entry and the state part of its dump line.
#[derive(Debug)]
pub struct ForcedNow {
    pub round: ForcedRound,
    name: String,
    state: Value,
}

fn hash(bytes: &[u8]) -> String {
    let mut h = DefaultHasher::new();
    h.write(bytes);
    format!("{:016x}", h.finish())
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `(top-20 as [local id, FP16 bits], log-sum-exp)` of one rank's logits row.
fn row_summary(row: &[u16]) -> (Vec<[u32; 2]>, f64) {
    let vals: Vec<f32> = row.iter().map(|&b| f16_to_f32(b)).collect();
    let mut ids: Vec<u32> = (0..row.len() as u32).collect();
    let by = |a: &u32, b: &u32| {
        vals[*b as usize]
            .total_cmp(&vals[*a as usize])
            .then(a.cmp(b))
    };
    if ids.len() > TOP {
        ids.select_nth_unstable_by(TOP - 1, by);
        ids.truncate(TOP);
    }
    ids.sort_unstable_by(by);
    let max = ids.first().map_or(0.0, |&i| f64::from(vals[i as usize]));
    let sum: f64 = vals.iter().map(|&v| (f64::from(v) - max).exp()).sum();
    let top = ids
        .iter()
        .map(|&i| [i, u32::from(row[i as usize])])
        .collect();
    (top, max + sum.ln())
}

/// Compressed entries of `ratio` complete before position `pos` is processed.
fn valid_entries(pos: i32, ratio: i32) -> i32 {
    pos.max(0) / ratio.max(1)
}

/// Entries a verify of `pos..=pos + k` may have written past the accepted length `pos`.
fn stale_entries(pos: i32, k: i32, ratio: i32) -> std::ops::RangeInclusive<i32> {
    valid_entries(pos, ratio)..=(pos + k) / ratio.max(1)
}

impl DeepseekV41Rank {
    /// Reads the switch once, while the draft graph is captured: a bad script fails start-up.
    pub(super) fn spec_forced_init(&mut self) -> Result<()> {
        let rank = self.rank;
        let k = self.spec_mut()?.cfg.k;
        if let Some(g) = self.spec_mut()?.graphs.as_mut()
            && g.forced.is_none()
        {
            g.forced = SpecForced::build(|k| std::env::var(k).ok(), k, rank)?;
        }
        Ok(())
    }

    /// The device bytes of compressed entry `e` in the four buffers of cache `i`.
    fn comp_entry(
        &self,
        i: usize,
        e: i32,
        table: &[i32],
    ) -> Option<[(&DeviceBuffer, usize, usize); 4]> {
        let per_block = self.block_size / self.comp_cache_ratios[i].max(1);
        let block = *table.get((e / per_block) as usize)?;
        if block < 0 {
            return None;
        }
        let at = block as usize * per_block as usize + (e % per_block) as usize;
        Some([
            (&self.comp_kv_i8[i], at * 512, 512),
            (&self.comp_kv_scales[i], at * 32, 32),
            (&self.k_idx_i8[i], at * 128, 128),
            (&self.k_idx_scales[i], at * 8, 8),
        ])
    }

    fn read_bytes(&self, p: DevicePtr, n: usize, s: OnecatStream) -> Result<Vec<u8>> {
        let mut v = vec![0u8; n];
        ops_mem::memcpy_d2h_slice_async(&mut v, p, s)?;
        ops_mem::stream_sync(s)?;
        Ok(v)
    }

    /// The state the round starts from, over positions `< pos` only.
    fn forced_state(
        &self,
        pos: i32,
        slot: i32,
        table: &[i32],
        s: OnecatStream,
    ) -> Result<(Value, Vec<u8>)> {
        let ring_bytes = DSV41_WIN_RING_LEN as usize * RING_ROW_BYTES;
        let (mut ring, mut ring_last) = (Vec::new(), Vec::new());
        let row = |p: i32| {
            let o = (p % DSV41_WIN_RING_LEN) as usize * RING_ROW_BYTES;
            o..o + RING_ROW_BYTES
        };
        for layer in 0..self.win_ring_caches.len() {
            let at = self.win_ring_caches.dev(layer, slot as usize * ring_bytes);
            let raw = self.read_bytes(at, ring_bytes, s)?;
            let mut h = DefaultHasher::new();
            for p in (pos - WINDOW + 1).max(0)..pos {
                h.write(&raw[row(p)]);
            }
            ring.push(format!("{:016x}", h.finish()));
            let last: Vec<_> = ((pos - LAST).max(0)..pos)
                .map(|p| hash(&raw[row(p)]))
                .collect();
            ring_last.push(last);
        }
        let (mut kv, mut kv_last) = (Vec::new(), Vec::new());
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let per_block = self.block_size / ratio.max(1);
            let (n, mut e) = (valid_entries(pos, ratio), 0);
            let mut hs: [DefaultHasher; 4] = std::array::from_fn(|_| DefaultHasher::new());
            while e < n {
                // One read per block: its entries are contiguous in every buffer.
                let run = (n - e).min(per_block) as usize;
                let parts = self
                    .comp_entry(i, e, table)
                    .ok_or_else(|| anyhow!("forced round: entry {e} has no KV block"))?;
                for (h, (buf, off, len)) in hs.iter_mut().zip(parts) {
                    h.write(&self.read_bytes(
                        DevicePtr::from_buf_offset(buf, off),
                        run * len,
                        s,
                    )?);
                }
                e += run as i32;
            }
            kv.push(hs.map(|h| format!("{:016x}", h.finish())).join("."));
            let mut last = Vec::new();
            for e in (n - LAST).max(0)..n {
                let parts = self
                    .comp_entry(i, e, table)
                    .ok_or_else(|| anyhow!("forced round: entry {e} has no KV block"))?;
                let mut each = Vec::new();
                for (buf, off, len) in parts {
                    each.push(self.read_bytes(DevicePtr::from_buf_offset(buf, off), len, s)?);
                }
                // [compressed KV, index key], each codes + scales.
                last.push([hash(&each[..2].concat()), hash(&each[2..].concat())]);
            }
            kv_last.push(last);
        }
        let mut c2 = Vec::new();
        for buf in &self.c2_partial_states {
            let at = DevicePtr::from_buf_offset(buf, slot as usize * C2_SLOT_BYTES);
            c2.extend(self.read_bytes(at, C2_SLOT_BYTES, s)?);
        }
        let v = json!({"ring": ring, "kv": kv, "c2": hash(&c2), "c2_bytes": c2.len(),
            "c2_each": c2.chunks(C2_SLOT_BYTES).map(hash).collect::<Vec<_>>(),
            "ring_last": ring_last, "kv_last": kv_last, "ratios": self.comp_cache_ratios});
        Ok((v, c2))
    }

    /// Overwrites the entries the script's `poison` names (see the file header).
    fn forced_poison(
        &self,
        f: &ForcedRound,
        k: i32,
        slot: i32,
        table: &[i32],
        s: OnecatStream,
    ) -> Result<()> {
        let byte = match f.poison {
            0 => return Ok(()),
            2 => NAN_BYTES,
            _ => GARBAGE,
        };
        let valid = f.poison == 3;
        let set = |buf: DeviceMutPtr, n: usize| ops_mem::memset_async(buf, byte, n, s);
        let positions = if valid {
            f.pos - 1..=f.pos - 1
        } else {
            f.pos..=f.pos + k
        };
        let ring_bytes = DSV41_WIN_RING_LEN as usize * RING_ROW_BYTES;
        for layer in 0..self.win_ring_caches.len() {
            for p in positions.clone() {
                let o = (p % DSV41_WIN_RING_LEN) as usize * RING_ROW_BYTES;
                let at = slot as usize * ring_bytes + o;
                set(self.win_ring_caches.dev_mut(layer, at), RING_ROW_BYTES)?;
            }
        }
        for (i, &ratio) in self.comp_cache_ratios.iter().enumerate() {
            let last = valid_entries(f.pos, ratio) - 1;
            let entries = if valid {
                last..=last
            } else {
                stale_entries(f.pos, k, ratio)
            };
            for e in entries.filter(|&e| e >= 0) {
                for (buf, off, len) in self.comp_entry(i, e, table).into_iter().flatten() {
                    set(DeviceMutPtr::from_buf_offset(buf, off), len)?;
                }
            }
        }
        Ok(())
    }

    /// Before the verify of a graph round: the script entry for it, with the state dumped and the
    /// poison applied. `None` when the switch is off or the round is not scripted.
    pub(super) fn spec_forced_take(
        &mut self,
        round: &MtpRoundInput,
        phys: &[i32],
        has_width: impl Fn(usize) -> bool,
        stream: OnecatStream,
    ) -> Result<Option<ForcedNow>> {
        let k = round.mtp_steps;
        let rank = self.rank;
        let Some(g) = self.spec_mut()?.graphs.as_mut() else {
            return Ok(None);
        };
        let Some(forced) = g.forced.as_mut() else {
            return Ok(None);
        };
        let (pos, last) = (round.base_kv_lens[0], round.last_accepted_tokens[0]);
        let hit = if phys.len() == 1 {
            forced.take(pos, last)
        } else {
            None
        };
        let Some((name, f)) = hit.filter(|(_, f)| has_width(f.w())) else {
            if rank == 0 {
                warn!(
                    pos,
                    last,
                    seqs = phys.len(),
                    "DSV41 spec FORCED: round not in the script"
                );
            }
            return Ok(None);
        };
        let (state, c2) = self.forced_state(pos, phys[0], &round.block_table, stream)?;
        self.forced_poison(&f, k, phys[0], &round.block_table, stream)?;
        if let Some(d) = self
            .spec_mut()?
            .graphs
            .as_mut()
            .and_then(|g| g.forced.as_mut())
        {
            d.c2.write_all(&c2)?;
            d.c2_at += c2.len();
        }
        Ok(Some(ForcedNow {
            round: f,
            name,
            state,
        }))
    }

    /// After the verify (stream synced): one dump line; returns the script's `(drafts, verify)`.
    pub(super) fn spec_forced_finish(
        &mut self,
        now: ForcedNow,
        k: usize,
        argmax: &[i32],
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let f = &now.round;
        let (vocab, h) = (self.lm_head.vocab_local as usize, self.hidden_size as usize);
        ensure!(
            self.lm_head.is_sharded(),
            "forced rounds: LM head not sharded"
        );
        let mut rows = Vec::new();
        for (r, &arg) in argmax.iter().enumerate() {
            let mut lg = vec![0u16; vocab];
            let at = DevicePtr::from_buf_offset(&self.lm_head.d_logits, r * vocab * 2);
            ops_mem::memcpy_d2h_slice_async(&mut lg, at, stream)?;
            let at = DevicePtr::from_buf_offset(&self.d_block_out_fp16, r * h * 2);
            let hid = self.read_bytes(at, h * 2, stream)?;
            let mut eng = Vec::new();
            for ch in &self.engram_channels {
                let n = DSV41_ENGRAM_HEADS * ch.host.codec.row_bytes();
                eng.push(hash(&self.read_bytes(
                    DevicePtr::from_buf_offset(&ch.raw, r * n),
                    n,
                    stream,
                )?));
            }
            let (top, lse) = row_summary(&lg);
            rows.push(
                json!({"logits": hash(&u16_bytes(&lg)), "hid": hash(&hid), "eng": eng,
                "argmax": arg, "lse": lse, "top": top}),
            );
        }
        let vocab_offset = self.lm_head.vocab_offset;
        let out = f.outputs(k);
        let g = self.spec_mut()?.graphs.as_mut();
        let d = g
            .and_then(|g| g.forced.as_mut())
            .ok_or_else(|| anyhow!("forced round without its script"))?;
        let line = json!({"n": d.lines, "req": now.name, "pos": f.pos, "last": f.last,
            "drafts": f.drafts, "out": f.out, "poison": f.poison, "vocab_offset": vocab_offset,
            "state": now.state, "rows": rows});
        writeln!(d.rows, "{line}")?;
        d.lines += 1;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "spec_forced_tests.rs"]
mod tests;
