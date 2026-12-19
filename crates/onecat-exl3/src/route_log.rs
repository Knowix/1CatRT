// SPDX-License-Identifier: Apache-2.0
// 1CatRT — binary format of the DeepSeek-V4.1 router-id log (W9, EP placement by routing
// frequency). The engine writes it (`ONECAT_DSV41_ROUTE_LOG_DIR`, eager only); the placement
// optimizer (`dsv41_ep_place`) reads it. All integers little-endian.
//
//   file   : b"RLG1" | u32 version (1) | u32 rank | u32 tp
//   step   : b"STP1" | u64 step | u32 n | i32 token_ids[n] | i32 positions[n]
//   layer  : b"LYR1" | u32 layer | u64 step | u32 n | u32 top_k | i32 expert_ids[n * top_k]
//
// A step record precedes the layer records of that step. A log cut short by a crash keeps every
// whole record before the cut (`RouteLog::truncated` says so).

use anyhow::{Result, bail, ensure};

pub const FILE_MAGIC: [u8; 4] = *b"RLG1";
pub const STEP_TAG: [u8; 4] = *b"STP1";
pub const LAYER_TAG: [u8; 4] = *b"LYR1";
pub const VERSION: u32 = 1;

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_i32s(out: &mut Vec<u8>, v: &[i32]) {
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn encode_header(rank: u32, tp: u32) -> Vec<u8> {
    let mut out = FILE_MAGIC.to_vec();
    put_u32(&mut out, VERSION);
    put_u32(&mut out, rank);
    put_u32(&mut out, tp);
    out
}

pub fn encode_step(step: u64, tok: &[i32], pos: &[i32]) -> Vec<u8> {
    debug_assert_eq!(tok.len(), pos.len());
    let mut out = Vec::with_capacity(16 + 8 * tok.len());
    out.extend_from_slice(&STEP_TAG);
    out.extend_from_slice(&step.to_le_bytes());
    put_u32(&mut out, tok.len() as u32);
    put_i32s(&mut out, tok);
    put_i32s(&mut out, pos);
    out
}

pub fn encode_layer(layer: u32, step: u64, top_k: u32, ids: &[i32]) -> Vec<u8> {
    let n = ids.len() / top_k.max(1) as usize;
    let mut out = Vec::with_capacity(24 + 4 * ids.len());
    out.extend_from_slice(&LAYER_TAG);
    put_u32(&mut out, layer);
    out.extend_from_slice(&step.to_le_bytes());
    put_u32(&mut out, n as u32);
    put_u32(&mut out, top_k);
    put_i32s(&mut out, ids);
    out
}

/// One engine step: its tokens and the expert ids each layer chose for them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepRecord {
    pub step: u64,
    pub tok: Vec<i32>,
    pub pos: Vec<i32>,
    /// `(layer, ids[n * top_k])`, in log order.
    pub layers: Vec<(u32, Vec<i32>)>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct RouteLog {
    pub rank: u32,
    pub tp: u32,
    pub top_k: u32,
    pub steps: Vec<StepRecord>,
    /// The file ended inside a record (e.g. the run was stopped); whole records are kept.
    pub truncated: bool,
}

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let s = self.b.get(self.at..self.at.checked_add(n)?)?;
        self.at += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Option<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Some(u64::from_le_bytes(a))
    }
    fn i32s(&mut self, n: usize) -> Option<Vec<i32>> {
        let s = self.take(n.checked_mul(4)?)?;
        Some(
            s.chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }
}

/// Parses a whole log. Layer records must follow a step record with the same step and size.
pub fn parse_log(bytes: &[u8]) -> Result<RouteLog> {
    let mut r = Rd { b: bytes, at: 0 };
    ensure!(
        r.take(4) == Some(&FILE_MAGIC[..]),
        "not a route log (magic)"
    );
    let (Some(ver), Some(rank), Some(tp)) = (r.u32(), r.u32(), r.u32()) else {
        bail!("route log header cut short");
    };
    ensure!(
        ver == VERSION,
        "route log version {ver}, expected {VERSION}"
    );
    let mut log = RouteLog {
        rank,
        tp,
        ..Default::default()
    };
    while r.at < bytes.len() {
        let start = r.at;
        let rec = (|| -> Option<Result<()>> {
            let tag = r.take(4)?;
            if tag == STEP_TAG {
                let step = r.u64()?;
                let n = r.u32()? as usize;
                let tok = r.i32s(n)?;
                let pos = r.i32s(n)?;
                log.steps.push(StepRecord {
                    step,
                    tok,
                    pos,
                    layers: Vec::new(),
                });
                Some(Ok(()))
            } else if tag == LAYER_TAG {
                let (layer, step, n, k) = (r.u32()?, r.u64()?, r.u32()? as usize, r.u32()?);
                let ids = r.i32s(n.checked_mul(k as usize)?)?;
                Some((|| {
                    let Some(s) = log.steps.last_mut() else {
                        bail!("layer record before any step record");
                    };
                    ensure!(
                        s.step == step && s.tok.len() == n,
                        "layer {layer} record (step {step}, {n} tokens) does not match step {} \
                         ({} tokens)",
                        s.step,
                        s.tok.len()
                    );
                    ensure!(
                        log.top_k == 0 || log.top_k == k,
                        "top_k changed {} -> {k}",
                        log.top_k
                    );
                    log.top_k = k;
                    s.layers.push((layer, ids));
                    Ok(())
                })())
            } else {
                Some(Err(anyhow::anyhow!("bad record tag at byte {start}")))
            }
        })();
        match rec {
            Some(res) => res?,
            None => {
                log.truncated = true;
                break;
            }
        }
    }
    Ok(log)
}

/// Per-layer routed tokens: `ids[t * top_k ..]` are token t's experts, `seg[t]` its prompt
/// (a new prompt starts at every token with position 0), `step[t]` the index of its step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LayerRoutes {
    pub top_k: usize,
    pub ids: Vec<u16>,
    pub seg: Vec<u32>,
    pub step: Vec<u32>,
}

impl LayerRoutes {
    pub fn tokens(&self) -> usize {
        self.seg.len()
    }
    pub fn token(&self, t: usize) -> &[u16] {
        &self.ids[t * self.top_k..(t + 1) * self.top_k]
    }
}

/// Splits a log into per-layer routes. Prompts are told apart by position 0, which is exact for
/// one request at a time (the logging plan); steps mixing prompts get the newest prompt's id.
pub fn layer_routes(
    log: &RouteLog,
    num_layers: usize,
    num_experts: usize,
) -> Result<Vec<LayerRoutes>> {
    let k = log.top_k as usize;
    let mut out = vec![
        LayerRoutes {
            top_k: k,
            ..Default::default()
        };
        num_layers
    ];
    let mut seg: u32 = 0;
    let mut seen_any = false;
    for (si, s) in log.steps.iter().enumerate() {
        let mut segs = Vec::with_capacity(s.pos.len());
        for &p in &s.pos {
            if p == 0 && seen_any {
                seg += 1;
            }
            seen_any = true;
            segs.push(seg);
        }
        for (layer, ids) in &s.layers {
            let l = *layer as usize;
            ensure!(l < num_layers, "layer {l} >= {num_layers}");
            let lr = &mut out[l];
            for (t, chunk) in ids.chunks_exact(k).enumerate() {
                for &e in chunk {
                    ensure!(
                        e >= 0 && (e as usize) < num_experts,
                        "step {} layer {l}: expert id {e} out of range",
                        s.step
                    );
                    lr.ids.push(e as u16);
                }
                lr.seg.push(segs[t]);
                lr.step.push(si as u32);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_truncation() {
        let mut b = encode_header(2, 4);
        b.extend(encode_step(1, &[5, 6], &[0, 1]));
        b.extend(encode_layer(0, 1, 2, &[1, 2, 3, 4]));
        b.extend(encode_layer(1, 1, 2, &[7, 8, 9, 10]));
        b.extend(encode_step(2, &[7], &[0]));
        b.extend(encode_layer(0, 2, 2, &[11, 12]));
        let log = parse_log(&b).unwrap();
        assert_eq!(
            (log.rank, log.tp, log.top_k, log.truncated),
            (2, 4, 2, false)
        );
        assert_eq!(log.steps.len(), 2);
        assert_eq!(log.steps[0].layers[1], (1, vec![7, 8, 9, 10]));
        let r = layer_routes(&log, 2, 16).unwrap();
        assert_eq!(r[0].ids, vec![1, 2, 3, 4, 11, 12]);
        assert_eq!(r[0].seg, vec![0, 0, 1]);
        assert_eq!(r[0].step, vec![0, 0, 1]);
        assert_eq!(r[1].tokens(), 2);
        let cut = parse_log(&b[..b.len() - 3]).unwrap();
        assert!(cut.truncated);
        assert_eq!(cut.steps[1].layers.len(), 0);
    }

    #[test]
    fn rejects_mismatched_layer_record() {
        let mut b = encode_header(0, 4);
        b.extend(encode_step(1, &[5, 6], &[0, 1]));
        b.extend(encode_layer(0, 9, 2, &[1, 2, 3, 4]));
        assert!(parse_log(&b).is_err());
        let mut c = encode_header(0, 4);
        c.extend(encode_step(1, &[5], &[0]));
        c.extend(encode_layer(0, 1, 2, &[1, 400]));
        let log = parse_log(&c).unwrap();
        assert!(layer_routes(&log, 1, 384).is_err());
    }
}
