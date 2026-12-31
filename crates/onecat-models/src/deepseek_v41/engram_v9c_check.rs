// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb V9c / E2 Engram dump (auditor CHECKPOINT-4 V9c, CHECKPOINT-5 E2), GPU side.
//
// Runs the engine's own Engram path for layers 1 and 14 on ONE GPU for given token ids and dumps
// what it produces, so `tools/optb/v9c/engram_v9c_ref.py` (DeepSeek's inference/model.py `Engram`
// + inference/engram.py hashing, on CPU) and `engram_v9c_compare.py` can check it. No reference
// is computed here. The code under test is the engine's, not a copy:
//   * row ids, table reads and RAM cache: `load_shared_engram_host` + `start_fetch_for_step` for
//     every TP rank (one shared ticket per step, as in the engine) + `wait_engram_ticket_and_upload`;
//   * weights: `load_engram_gpu_weights` per TP rank + `engram_prepack_wkv_qpn8` (as at load);
//   * compute: `engram_decode_rows`, `engram_wkv_gemm` per rank, `engram_gate` — the three steps
//     `run_engram` calls. The TP all-gather (comm, not Engram) is replaced by writing each rank's
//     GEMM output straight into its slot of the gathered layout `[rank][rows][local_cols]` that the
//     all-gather produces; the gate reads that layout exactly as in the engine. The engine splits a
//     long step into gate spans of <= 320 rows; the gate is per token, so one span gives the same bits.
// The hidden state fed to the Engram block is synthetic (the block's input `h` is not reachable
// without the full model on 4 GPUs): deterministic noise per (layer, position, hc copy, dim), dumped
// so the CPU reference uses the same values.
//
// Passes (each in its own state slot, history reset at its first step):
//   prefill  steps of ONECAT_V9C_CHUNK tokens (default 512 = PREFILL_CHUNK of the M3 config)
//   decode   the first N - ONECAT_V9C_TAIL tokens as prefill steps, then TAIL single-token steps
//            (default 8): the M <= 16 GEMM path and the decode history path
// Output (ONECAT_V9C_OUT): <pass>/layer{01,14}/{raw.u8, emb.f16, kv.f16, h_in.f32, h_out.f32} with
// ONECAT_V9C_DUMP=full (default), and meta.json (tokens, steps, settings, FNV-1a 64 digests of every
// stream) in both modes; ONECAT_V9C_DUMP=digest writes only meta.json (long prompts, cache-size A/B).
// `#[ignore]`: needs a GPU (ONECAT_V9C_GPU, default 0), ONECAT_ENGRAM_DIR, ONECAT_V9C_IDS.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail, ensure};
use onecat_ops::mem as ops_mem;
use onecat_ops::{DeviceMutPtr, DevicePtr, Session};
use onecat_plan::model_config::ModelSources;

use super::engram::{
    DSV41_ENGRAM_WKV_IN, EngramGpuWeights, engram_decode_rows, engram_gate,
    engram_prepack_wkv_qpn8, engram_wkv_gemm, load_engram_gpu_weights,
};
use super::engram_host::{EngramDmaRing, load_shared_engram_host, wait_engram_ticket_and_upload};
use super::types::{DSV41_ENGRAM_HEADS, DSV41_ENGRAM_ROW_BYTES};
use crate::StepInput;

const HIDDEN: usize = 5120;
const HC: usize = 4;
const CHANNELS: [(usize, usize); 2] = [(0, 1), (1, 14)];

fn env_usize(key: &str, default: usize) -> Result<usize> {
    match std::env::var(key) {
        Ok(v) if !v.is_empty() => v.parse().with_context(|| format!("{key}={v}")),
        _ => Ok(default),
    }
}

/// Token ids: comma / whitespace separated, one sequence per line (eval prompts/*.ids, ppl.ids).
fn read_ids(path: &Path, line: usize, ntok: usize) -> Result<Vec<i32>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let l = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .nth(line)
        .with_context(|| format!("{}: no line {line}", path.display()))?;
    let ids: Vec<i32> = l
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i32>().with_context(|| format!("token id {t:?}")))
        .collect::<Result<_>>()?;
    let n = if ntok == 0 { ids.len() } else { ntok };
    ensure!(
        n >= 1 && n <= ids.len(),
        "{}: line {line} has {} ids, asked for {n}",
        path.display(),
        ids.len()
    );
    Ok(ids[..n].to_vec())
}

/// Deterministic ~N(0, sigma): sum of 4 uniforms from a splitmix64 of (layer, position, copy, dim).
/// The CPU side reads the dumped values; it does not need to regenerate them.
fn h_value(layer: usize, pos: usize, hc: usize, d: usize, sigma: f32) -> f32 {
    let mut s = ((layer as u64) << 56) ^ ((pos as u64) << 24) ^ ((hc as u64) << 16) ^ (d as u64);
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f32 / (1u64 << 53) as f32
    };
    (next() + next() + next() + next() - 2.0) * sigma * 1.732_050_8
}

fn step_input(tokens: &[i32], t0: usize, t1: usize, slot: i32, first: bool) -> StepInput {
    let n = (t1 - t0) as i32;
    StepInput {
        token_ids: tokens[t0..t1].to_vec(),
        positions: (t0 as i32..t1 as i32).collect(),
        slot_mapping: vec![0; n as usize],
        block_table: vec![0],
        max_blocks_per_seq: 1,
        seq_lens: vec![t1 as i32],
        query_start_loc: vec![0, n],
        state_slots: vec![slot],
        reset_state_slots: if first { vec![slot] } else { Vec::new() },
        logit_token_indices: vec![n - 1],
        num_seqs: 1,
        num_tokens: n,
        max_q_len: n,
        max_kv_len: t1 as i32,
        is_pure_decode: n == 1 && t0 > 0,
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

#[derive(Clone, Copy)]
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn feed(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0 ^ x as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

/// One layer's streams over a pass, in token order.
struct LayerOut {
    raw: Vec<u8>,
    emb: Vec<u8>,
    kv: Vec<u8>,
    h_in: Vec<u8>,
    h_out: Vec<u8>,
    dig: [Fnv; 5],
}

#[test]
#[ignore = "GPU + Engram sidecar: optb V9c / E2 Engram dump (one GPU)"]
fn engram_v9c_dump() -> Result<()> {
    let (Some(side), Some(ids_path), Some(out)) = (
        std::env::var_os("ONECAT_ENGRAM_DIR"),
        std::env::var_os("ONECAT_V9C_IDS"),
        std::env::var_os("ONECAT_V9C_OUT"),
    ) else {
        bail!("needs ONECAT_ENGRAM_DIR, ONECAT_V9C_IDS and ONECAT_V9C_OUT");
    };
    let out = PathBuf::from(out);
    let gpu = env_usize("ONECAT_V9C_GPU", 0)? as i32;
    let tp = env_usize("ONECAT_V9C_TP", 4)?;
    let chunk = env_usize("ONECAT_V9C_CHUNK", 512)?.max(1);
    let tail = env_usize("ONECAT_V9C_TAIL", 8)?;
    let qpn8 = env_usize("ONECAT_V9C_QPN8", 1)? == 1;
    let ws_mib = env_usize("ONECAT_V9C_WS_MIB", 160)?;
    let sigma: f32 = std::env::var("ONECAT_V9C_HSIGMA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let full = match std::env::var("ONECAT_V9C_DUMP").as_deref() {
        Ok("digest") => false,
        Ok("full") | Err(_) => true,
        Ok(other) => bail!("ONECAT_V9C_DUMP={other}: expected full | digest"),
    };
    let passes: Vec<String> = std::env::var("ONECAT_V9C_PASSES")
        .unwrap_or_else(|_| "prefill,decode".into())
        .split(',')
        .map(str::to_owned)
        .collect();
    let line = env_usize("ONECAT_V9C_LINE", 0)?;
    let ntok = env_usize("ONECAT_V9C_NTOK", 0)?;
    let tokens = read_ids(Path::new(&ids_path), line, ntok)?;
    let n = tokens.len();
    ensure!((1..=8).contains(&tp), "ONECAT_V9C_TP={tp}: expected 1..=8");
    std::fs::create_dir_all(&out)?;

    let sess = Session::new(gpu)?;
    let stream = sess.compute_stream();
    let side = PathBuf::from(side);
    let sources = Arc::new(ModelSources {
        model_dir: side.clone(),
        pack_dir: side.clone(),
    });
    let ws = sess.alloc_buffer(ws_mib << 20)?;

    // Hosts and the per-rank weights of both layers, as at engine load.
    let mut hosts = Vec::new();
    let mut weights: Vec<Vec<EngramGpuWeights>> = Vec::new();
    for (ch, layer) in CHANNELS {
        let host = load_shared_engram_host(&sources, ch, passes.len().max(2))?;
        let mut ranks = Vec::new();
        for r in 0..tp {
            let mut w = load_engram_gpu_weights(
                &sess,
                &host.small_path,
                layer,
                ch,
                host.codec,
                host.row_bias,
                r,
                tp,
                HIDDEN,
                stream,
            )?;
            if qpn8 {
                ensure!(
                    engram_prepack_wkv_qpn8(&mut w, &ws, stream)?,
                    "QPN8 prepack refused (workspace {ws_mib} MiB)"
                );
            }
            ranks.push(w);
        }
        hosts.push(host);
        weights.push(ranks);
    }
    let lc = weights[0][0].local_cols as usize;
    ensure!(
        lc * tp == 5 * HIDDEN,
        "local_cols {lc} x TP{tp} != {}",
        5 * HIDDEN
    );
    let codec = hosts[0].codec;
    let rb = codec.row_bytes();

    let max_step = chunk.min(n).max(1);
    let d_raw = sess.alloc_zeroed(
        max_step * DSV41_ENGRAM_HEADS * DSV41_ENGRAM_ROW_BYTES,
        stream,
    )?;
    let d_emb = sess.alloc_buffer(max_step * DSV41_ENGRAM_WKV_IN * 2)?;
    let d_kv = sess.alloc_buffer(tp * max_step * lc * 2)?;
    let d_h = sess.alloc_buffer(max_step * HC * HIDDEN * 4)?;
    let dma = EngramDmaRing::new(&sess)?;

    let mut meta = String::new();
    writeln!(
        meta,
        "{{\n \"test\": \"engram_v9c_dump\",\n \"ids_file\": {:?},\n \"line\": {line},\n \"tokens\": {:?},\n \
         \"gpu\": {gpu},\n \"tp\": {tp},\n \"local_cols\": {lc},\n \"qpn8\": {qpn8},\n \"workspace_mib\": {ws_mib},\n \
         \"codec\": {:?},\n \"row_bias\": {},\n \"cache_bits_env\": {:?},\n \"h_sigma\": {sigma},\n \"dump\": {:?},\n \"passes\": {{",
        ids_path.to_string_lossy(),
        tokens,
        format!("{codec:?}"),
        hosts[0].row_bias,
        std::env::var("ONECAT_ENGRAM_CACHE_BITS").unwrap_or_default(),
        if full { "full" } else { "digest" },
    )?;

    for (pi, pass) in passes.iter().enumerate() {
        let mut steps: Vec<(usize, usize)> = Vec::new();
        let prefill_end = match pass.as_str() {
            "prefill" => n,
            "decode" => n.saturating_sub(tail).max(1),
            other => bail!("pass {other}: expected prefill | decode"),
        };
        let mut t = 0;
        while t < prefill_end {
            let e = (t + chunk).min(prefill_end);
            steps.push((t, e));
            t = e;
        }
        while t < n {
            steps.push((t, t + 1));
            t += 1;
        }
        let slot = pi as i32;
        let mut outs: Vec<LayerOut> = (0..2)
            .map(|_| LayerOut {
                raw: Vec::new(),
                emb: Vec::new(),
                kv: Vec::new(),
                h_in: Vec::new(),
                h_out: Vec::new(),
                dig: [Fnv::new(); 5],
            })
            .collect();
        for (si, &(t0, t1)) in steps.iter().enumerate() {
            let m = t1 - t0;
            let input = step_input(&tokens, t0, t1, slot, si == 0);
            for (ci, (ch, layer)) in CHANNELS.into_iter().enumerate() {
                let host = &hosts[ch];
                // Every TP rank asks for the step; the engine's FIFO hands all of them one ticket.
                let ticket = host.start_fetch_for_step(0, tp, &input, m, false)?;
                for r in 1..tp {
                    let tr = host.start_fetch_for_step(r, tp, &input, m, false)?;
                    ensure!(
                        Arc::ptr_eq(&tr, &ticket),
                        "rank {r} got another Engram ticket"
                    );
                }
                wait_engram_ticket_and_upload(&ticket, &d_raw, &dma, false, stream)?;
                let w = &weights[ch];
                engram_decode_rows(
                    &w[0],
                    DevicePtr::from_buf(&d_raw),
                    DeviceMutPtr::from_buf(&d_emb),
                    (m * DSV41_ENGRAM_HEADS) as i32,
                    stream,
                )?;
                for (r, wr) in w.iter().enumerate() {
                    engram_wkv_gemm(
                        &sess,
                        wr,
                        DevicePtr::from_buf(&d_emb),
                        DeviceMutPtr::from_buf_offset(&d_kv, r * m * lc * 2),
                        &ws,
                        m as i32,
                        stream,
                    )?;
                }
                let mut h = Vec::with_capacity(m * HC * HIDDEN);
                for p in t0..t1 {
                    for c in 0..HC {
                        for d in 0..HIDDEN {
                            h.push(h_value(layer, p, c, d, sigma));
                        }
                    }
                }
                d_h.copy_from_host_slice(&h, stream)?;
                engram_gate(
                    &w[0],
                    DevicePtr::from_buf(&d_kv),
                    DeviceMutPtr::from_buf(&d_h),
                    m as i32,
                    HIDDEN as i32,
                    tp,
                    stream,
                )?;
                let mut raw = vec![0u8; m * DSV41_ENGRAM_HEADS * rb];
                let mut emb = vec![0u8; m * DSV41_ENGRAM_WKV_IN * 2];
                let mut kv_g = vec![0u8; tp * m * lc * 2];
                let mut h_out = vec![0f32; m * HC * HIDDEN];
                d_raw.copy_to_host_slice(&mut raw, stream)?;
                d_emb.copy_to_host_slice(&mut emb, stream)?;
                d_kv.copy_to_host_slice(&mut kv_g, stream)?;
                d_h.copy_to_host_slice(&mut h_out, stream)?;
                ops_mem::stream_sync(stream)?;
                // [rank][m][lc] -> token-major [m][5H] (the engine's logical key/value order).
                let mut kv = vec![0u8; m * tp * lc * 2];
                for tok in 0..m {
                    for r in 0..tp {
                        let src = (r * m + tok) * lc * 2;
                        let dst = (tok * tp + r) * lc * 2;
                        kv[dst..dst + lc * 2].copy_from_slice(&kv_g[src..src + lc * 2]);
                    }
                }
                let h_in_b: Vec<u8> = h.iter().flat_map(|x| x.to_le_bytes()).collect();
                let h_out_b: Vec<u8> = h_out.iter().flat_map(|x| x.to_le_bytes()).collect();
                let o = &mut outs[ci];
                for (k, b) in [&raw, &emb, &kv, &h_in_b, &h_out_b].into_iter().enumerate() {
                    o.dig[k].feed(b);
                }
                if full {
                    o.raw.extend_from_slice(&raw);
                    o.emb.extend_from_slice(&emb);
                    o.kv.extend_from_slice(&kv);
                    o.h_in.extend_from_slice(&h_in_b);
                    o.h_out.extend_from_slice(&h_out_b);
                }
            }
        }
        let pdir = out.join(pass);
        write!(
            meta,
            "{}\n  {pass:?}: {{\"slot\": {slot}, \"steps\": {:?}, \"layers\": {{",
            if pi == 0 { "" } else { "," },
            steps.iter().map(|&(a, b)| [a, b]).collect::<Vec<_>>()
        )?;
        for (ci, (_, layer)) in CHANNELS.into_iter().enumerate() {
            let o = &outs[ci];
            let names = ["raw.u8", "emb.f16", "kv.f16", "h_in.f32", "h_out.f32"];
            if full {
                let ldir = pdir.join(format!("layer{layer:02}"));
                std::fs::create_dir_all(&ldir)?;
                for (name, b) in names.iter().zip([&o.raw, &o.emb, &o.kv, &o.h_in, &o.h_out]) {
                    std::fs::write(ldir.join(name), b)?;
                }
            }
            write!(
                meta,
                "{}\"{layer:02}\": {{{}}}",
                if ci == 0 { "" } else { ", " },
                names
                    .iter()
                    .zip(o.dig)
                    .map(|(nm, d)| format!("\"{nm}\": \"{:016x}\"", d.0))
                    .collect::<Vec<_>>()
                    .join(", ")
            )?;
        }
        write!(meta, "}}}}")?;
        eprintln!("pass {pass}: {} steps over {n} tokens done", steps.len());
    }
    writeln!(meta, "\n }}\n}}")?;
    std::fs::write(out.join("meta.json"), &meta)?;
    eprintln!("wrote {}", out.join("meta.json").display());
    Ok(())
}
