// SPDX-License-Identifier: Apache-2.0
// Diffs two `ONECAT_DEBUG_LAYER_DUMP` directories: `layer_dump_diff <reference> <candidate> [req:pos]`.
// An optional third argument `<request>:<pos>` also prints every op of that step.
// Sharded ops are concatenated and partial ops summed over ranks before they are compared.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use onecat_models::blocks::f16_to_f32;
use serde_json::Value;

const SHARDED: [&str; 6] = ["q", "k", "v", "attn_out", "mlp_mid", "logits"];
const SUMMED: [&str; 2] = ["o_partial", "down_partial"];

/// (request, position) of a step, then (layer, op) within it.
type Step = (u64, u64);
type Op = (u64, String);

#[derive(Default)]
struct Dump {
    ranks: Vec<File>,
    /// Per step: input token, whether it was a decode, and the ops in execution order.
    steps: BTreeMap<Step, (i64, bool, Vec<Op>)>,
    rows: HashMap<(Step, Op), Vec<(u64, usize)>>,
}

impl Dump {
    fn open(dir: &Path) -> Result<Self> {
        let mut d = Self::default();
        for rank in 0.. {
            let Ok(index) = std::fs::read_to_string(dir.join(format!("rank{rank}.jsonl"))) else {
                break;
            };
            d.ranks
                .push(File::open(dir.join(format!("rank{rank}.bin")))?);
            for line in index.lines() {
                let r: Value = serde_json::from_str(line)?;
                let num = |k: &str| r[k].as_u64().with_context(|| format!("bad '{k}': {line}"));
                let step = (num("request")?, num("pos")?);
                let op = (num("layer")?, r["op"].as_str().unwrap_or("").to_string());
                if rank == 0 {
                    let decode = r["decode"] == true;
                    let token = r["token"].as_i64().unwrap_or(-1);
                    let entry = d.steps.entry(step).or_insert((token, decode, Vec::new()));
                    entry.2.push(op.clone());
                }
                let row = (num("offset")?, num("cols")? as usize);
                d.rows.entry((step, op)).or_default().push(row);
            }
        }
        ensure!(!d.ranks.is_empty(), "no rank0.jsonl in {}", dir.display());
        Ok(d)
    }

    fn values(&self, step: Step, op: &Op) -> Result<Vec<f64>> {
        let rows = self.rows.get(&(step, op.clone()));
        let rows = rows.with_context(|| format!("{op:?} missing at {step:?}"))?;
        let mut out: Vec<f64> = Vec::new();
        for (rank, &(offset, cols)) in rows.iter().enumerate() {
            let mut raw = vec![0u8; cols * 2];
            self.ranks[rank].read_exact_at(&mut raw, offset)?;
            let vals = raw.chunks_exact(2);
            let vals = vals.map(|b| f64::from(f16_to_f32(u16::from_le_bytes([b[0], b[1]]))));
            if rank == 0 || SHARDED.contains(&op.1.as_str()) {
                out.extend(vals);
            } else if SUMMED.contains(&op.1.as_str()) {
                out.iter_mut().zip(vals).for_each(|(a, b)| *a += b);
            }
        }
        Ok(out)
    }
}

/// (max abs diff, L2 diff, L2 diff / L2 reference)
fn diff(a: &[f64], b: &[f64]) -> (f64, f64, f64) {
    let max = a.iter().zip(b).map(|(x, y)| (x - y).abs());
    let max = max.fold(0.0, f64::max);
    let l2 = a.iter().zip(b).map(|(x, y)| (x - y).powi(2)).sum::<f64>();
    let norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    (max, l2.sqrt(), l2.sqrt() / norm.max(f64::MIN_POSITIVE))
}

fn log_softmax(x: &[f64]) -> Vec<f64> {
    let max = x.iter().copied().fold(f64::MIN, f64::max);
    let lse = max + x.iter().map(|v| (v - max).exp()).sum::<f64>().ln();
    x.iter().map(|v| v - lse).collect()
}

/// Returns (argmax, top-1 minus top-2).
fn top(x: &[f64]) -> (usize, f64) {
    let (mut id, mut best, mut next) = (0, f64::MIN, f64::MIN);
    for (i, &v) in x.iter().enumerate() {
        if v > best {
            (id, next, best) = (i, best, v);
        } else {
            next = next.max(v);
        }
    }
    (id, best - next)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(
        matches!(args.len(), 2 | 3),
        "usage: layer_dump_diff <reference> <candidate> [req:pos]"
    );
    let (a, b) = (Dump::open(args[0].as_ref())?, Dump::open(args[1].as_ref())?);

    let mut first = true;
    let mut split = None;
    let mut by_op: BTreeMap<(bool, String), (f64, f64, u32)> = BTreeMap::new();
    let (mut kls, mut worst_logit) = (Vec::new(), 0f64);
    for (&step, (token, decode, ops)) in &a.steps {
        // Once the generated tokens differ, later positions of the request are not comparable.
        if split == Some(step.0) {
            continue;
        }
        if b.steps.get(&step).is_none_or(|s| s.0 != *token) {
            println!("request {} pos {}: input token differs", step.0, step.1);
            split = Some(step.0);
            continue;
        }
        for op in ops {
            let (x, y) = (a.values(step, op)?, b.values(step, op)?);
            ensure!(
                x.len() == y.len(),
                "{op:?}: {} vs {} values",
                x.len(),
                y.len()
            );
            let (max, l2, rel) = diff(&x, &y);
            if std::mem::take(&mut first) || (max > 0.0 && by_op.values().all(|s| s.1 == 0.0)) {
                println!(
                    "first compared/differing op: request {} pos {} token {token} decode={decode} layer {} {}: max_abs={max:.6} l2={l2:.6} rel={rel:.3e}",
                    step.0, step.1, op.0, op.1
                );
            }
            if args.get(2) == Some(&format!("{}:{}", step.0, step.1)) {
                println!(
                    "  layer {:>2} {:<13} max_abs={max:.6} l2={l2:.6} rel={rel:.3e}",
                    op.0, op.1
                );
            }
            let s = by_op.entry((*decode, op.1.clone())).or_default();
            *s = (s.0 + rel, s.1.max(rel), s.2 + 1);
            if op.1 == "logits" {
                let (p, q) = (log_softmax(&x), log_softmax(&y));
                let kl: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
                let ((ta, ma), (tb, mb)) = (top(&x), top(&y));
                worst_logit = worst_logit.max(max);
                kls.push(kl);
                if ta != tb {
                    println!(
                        "argmax flip: request {} pos {}: {ta} (margin {ma:.4}) vs {tb} (margin {mb:.4}), max logit diff {max:.4}, KL {kl:.3e}",
                        step.0, step.1
                    );
                }
            }
        }
    }
    println!("decode op            mean_rel   max_rel    rows");
    for ((decode, op), (sum, max, n)) in &by_op {
        println!(
            "{decode:<6} {op:<13} {:.3e}  {max:.3e}  {n}",
            sum / f64::from(*n)
        );
    }
    if !kls.is_empty() {
        let mean = kls.iter().sum::<f64>() / kls.len() as f64;
        let max = kls.iter().copied().fold(0.0, f64::max);
        println!(
            "logits: rows={} mean_KL={mean:.3e} max_KL={max:.3e} max_abs_diff={worst_logit:.4}",
            kls.len()
        );
    }
    Ok(())
}
