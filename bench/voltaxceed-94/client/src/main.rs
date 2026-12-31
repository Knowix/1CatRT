// SPDX-License-Identifier: Apache-2.0
//! Engine-neutral benchmark client. The same binary, the same token IDs and the same
//! `/v1/completions` request body go to every engine; all times are taken here, on the client.
//!
//!   ggufbench corpus   <host:port> <text-file> <max-ids> <out.json>       tokenize a text via llama-server
//!   ggufbench render   <host:port> <prompts.txt> <out.json>               tokenize the 20 chat prompts
//!   ggufbench retok    <host:port> <correct.jsonl>                        add token IDs to saved texts
//!   ggufbench cell     <engine> <host:port> <cells.json> <cell> <run> <out.jsonl>
//!   ggufbench correct  <engine> <host:port> <correct.json> <max-tokens> <out.jsonl>
//!   ggufbench probe    <engine> <host:port> <cells.json> <out.jsonl>      next-token top-20 on a fixed slice
//!   ggufbench summary  <results-dir> <cells.json>
mod http;
mod report;

use serde_json::{Value, json};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::sync::{Arc, Barrier};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub type Res<T> = Result<T, String>;

pub fn load(path: &str) -> Res<Value> {
    let s = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    serde_json::from_str(&s).map_err(|e| format!("{path}: {e}"))
}

fn save(path: &str, v: &Value) -> Res<()> {
    fs::write(path, v.to_string() + "\n").map_err(|e| format!("{path}: {e}"))
}

fn appender(path: &str) -> Res<File> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{path}: {e}"))
}

fn line(f: &mut File, v: &Value) -> Res<()> {
    writeln!(f, "{v}").map_err(|e| e.to_string())
}

fn epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

fn ids_of(v: &Value) -> Vec<i64> {
    v.as_array()
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn body(ids: &[i64], max_tokens: usize, stream: bool) -> Value {
    json!({
        "model": "bench", "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0,
        "repetition_penalty": 1.0, "stream": stream, "stream_options": {"include_usage": true},
    })
}

/// One streamed completion. Token times come from the arrival of each SSE text event.
fn stream_one(addr: &str, ids: &[i64], max_tokens: usize, t0: Instant) -> Value {
    let sent = t0.elapsed().as_secs_f64();
    let (mut first, mut last, mut events) = (None::<f64>, 0.0f64, 0usize);
    let (mut text, mut finish, mut usage, mut meta) =
        (String::new(), Value::Null, Value::Null, Value::Null);
    let mut err = None::<String>;
    let r = http::post_sse(
        addr,
        "/v1/completions",
        &body(ids, max_tokens, true),
        |ev| {
            let now = t0.elapsed().as_secs_f64();
            if ev.get("error").is_some_and(|e| !e.is_null()) {
                err = Some(ev.to_string());
            }
            if let Some(c) = ev.pointer("/choices/0") {
                if let Some(s) = c
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    first.get_or_insert(now);
                    last = now;
                    events += 1;
                    text.push_str(s);
                }
                if c.get("finish_reason").is_some_and(|f| !f.is_null()) {
                    finish = c["finish_reason"].clone();
                }
            }
            if ev.get("usage").is_some_and(|u| !u.is_null()) {
                usage = ev["usage"].clone();
            }
            for k in ["timings", "meta_info"] {
                if ev.get(k).is_some_and(|m| !m.is_null()) {
                    meta = ev[k].clone();
                }
            }
        },
    );
    if let Err(e) = r {
        err = Some(e);
    }
    let n_out = usage["completion_tokens"].as_u64().unwrap_or(0) as usize;
    let n_in = usage["prompt_tokens"].as_u64().unwrap_or(0) as usize;
    if err.is_none() && n_in != ids.len() {
        err = Some(format!("prompt_tokens {n_in} != {} sent", ids.len()));
    }
    json!({
        "prompt_tokens": n_in, "completion_tokens": n_out, "events": events,
        "t_sent": sent, "t_first": first, "t_last": last, "finish": finish, "text": text,
        "cached": usage.pointer("/prompt_tokens_details/cached_tokens"), "server": meta, "error": err,
    })
}

fn window(cells: &Value, w: &Value) -> Vec<i64> {
    let (o, n) = (
        w[0].as_u64().unwrap_or(0) as usize,
        w[1].as_u64().unwrap_or(0) as usize,
    );
    ids_of(&cells["ids"]).get(o..o + n).unwrap_or(&[]).to_vec()
}

fn cmd_cell(engine: &str, addr: &str, cells: &str, cell: &str, run: usize, out: &str) -> Res<()> {
    let c = load(cells)?;
    let spec = &c["cells"][cell];
    let max_tokens = spec["max_tokens"].as_u64().ok_or("unknown cell")? as usize;
    let prompts: Vec<Vec<i64>> = spec["runs"][run]
        .as_array()
        .ok_or("unknown run")?
        .iter()
        .map(|w| window(&c, w))
        .collect();
    let n = prompts.len();
    let gate = Arc::new(Barrier::new(n));
    let (e0, t0) = (epoch(), Instant::now());
    let handles: Vec<_> = prompts
        .into_iter()
        .map(|p| {
            let (a, g) = (addr.to_string(), Arc::clone(&gate));
            std::thread::spawn(move || {
                g.wait();
                stream_one(&a, &p, max_tokens, t0)
            })
        })
        .collect();
    let mut reqs = Vec::new();
    for h in handles {
        reqs.push(h.join().map_err(|_| "client thread panicked")?);
    }
    for r in &mut reqs {
        let short = r["completion_tokens"].as_u64() != Some(max_tokens as u64);
        if r["error"].is_null() && short {
            r["error"] = json!(format!("{} of {max_tokens} tokens", r["completion_tokens"]));
        }
    }
    let f = |r: &Value, k: &str| r[k].as_f64().unwrap_or(f64::NAN);
    let t_first = reqs
        .iter()
        .map(|r| f(r, "t_first"))
        .fold(f64::INFINITY, f64::min);
    let t_last = reqs.iter().map(|r| f(r, "t_last")).fold(0.0, f64::max);
    let t_sent = reqs
        .iter()
        .map(|r| f(r, "t_sent"))
        .fold(f64::INFINITY, f64::min);
    let toks: f64 = reqs.iter().map(|r| f(r, "completion_tokens")).sum();
    let prompt: f64 = reqs.iter().map(|r| f(r, "prompt_tokens")).sum();
    let ttft_max = reqs
        .iter()
        .map(|r| f(r, "t_first") - f(r, "t_sent"))
        .fold(0.0, f64::max);
    let errors = reqs.iter().filter(|r| !r["error"].is_null()).count();
    let row = json!({
        "engine": engine, "cell": cell, "run": run, "conc": n, "epoch_start": e0, "epoch_end": epoch(),
        // Decode: tokens after each stream's first one, over first-token-to-last-token wall time.
        "decode_tps": (toks - n as f64) / (t_last - t_first),
        "output_tps_incl_prefill": toks / (t_last - t_sent),
        "ttft_ms": ttft_max * 1e3, "prefill_tps": prompt / ttft_max, "errors": errors, "requests": reqs,
    });
    println!(
        "{engine} {cell} run {run}: decode {:.1} tok/s, prefill {:.0} tok/s, ttft {:.1} ms, errors {errors}",
        row["decode_tps"].as_f64().unwrap_or(0.0),
        row["prefill_tps"].as_f64().unwrap_or(0.0),
        ttft_max * 1e3
    );
    line(&mut appender(out)?, &row)
}

fn cmd_correct(engine: &str, addr: &str, file: &str, max_tokens: usize, out: &str) -> Res<()> {
    let c = load(file)?;
    let mut f = appender(out)?;
    let t0 = Instant::now();
    for p in c["prompts"].as_array().ok_or("no prompts")? {
        let mut r = stream_one(addr, &ids_of(&p["ids"]), max_tokens, t0);
        r["engine"] = json!(engine);
        r["name"] = p["name"].clone();
        if !r["error"].is_null() {
            println!("{engine} {}: {}", p["name"], r["error"]);
        }
        line(&mut f, &r)?;
    }
    Ok(())
}

/// Top-20 next-token distribution after every prefix of a fixed text slice (teacher forcing).
fn cmd_probe(engine: &str, addr: &str, cells: &str, out: &str) -> Res<()> {
    let c = load(cells)?;
    let all = window(&c, &c["probe"]["window"]);
    let start = c["probe"]["start"].as_u64().unwrap_or(1) as usize;
    let mut f = appender(out)?;
    for n in start..all.len() {
        let mut b = body(&all[..n], 1, false);
        b["logprobs"] = json!(20);
        if let Some(o) = b.as_object_mut() {
            o.remove("stream_options");
        }
        let v = http::post_json(addr, "/v1/completions", &b)?;
        line(
            &mut f,
            &json!({"engine": engine, "pos": n, "next": all[n], "logprobs": v.pointer("/choices/0/logprobs")}),
        )?;
    }
    Ok(())
}

fn tokenize(addr: &str, text: &str, special: bool) -> Res<Vec<i64>> {
    let b = json!({"content": text, "add_special": false, "parse_special": special});
    Ok(ids_of(&http::post_json(addr, "/tokenize", &b)?["tokens"]))
}

fn cmd_corpus(addr: &str, text: &str, max_ids: usize, out: &str) -> Res<()> {
    let s = fs::read_to_string(text).map_err(|e| e.to_string())?;
    let mut ids = tokenize(addr, &s, false)?;
    ids.truncate(max_ids);
    let (p0, pn) = (47500, 769);
    let mut strs = Vec::new();
    for id in ids.get(p0..p0 + pn).ok_or("text too short")? {
        let v = http::post_json(addr, "/detokenize", &json!({"tokens": [id]}))?;
        strs.push(v["content"].clone());
    }
    // Overlapping windows start at different offsets, so no two prompts share a prefix.
    let w = |o: usize, n: usize| json!([o, n]);
    let runs = |base: usize, conc: usize, n: usize| -> Vec<Vec<Value>> {
        (0..6)
            .map(|r| {
                (0..conc)
                    .map(|k| w(base + (r * conc + k) * 611, n))
                    .collect()
            })
            .collect()
    };
    // Run index 5 is the warm-up prompt set; runs 0..=4 are measured.
    let v = json!({
        "ids": ids,
        "cells": {
            "single-512": {"max_tokens": 256, "runs": runs(0, 1, 512)},
            "single-16384": {"max_tokens": 256, "runs": runs(4000, 1, 16384)},
            "conc-2": {"max_tokens": 256, "runs": runs(24000, 2, 512)},
            "conc-4": {"max_tokens": 256, "runs": runs(32000, 4, 512)},
        },
        "probe": {"window": [p0, pn], "start": 257, "strs": strs},
    });
    println!("{} ids", v["ids"].as_array().map_or(0, Vec::len));
    save(out, &v)
}

fn cmd_render(addr: &str, prompts: &str, out: &str) -> Res<()> {
    let s = fs::read_to_string(prompts).map_err(|e| e.to_string())?;
    let mut v = Vec::new();
    for l in s.lines().filter(|l| !l.trim().is_empty()) {
        let (name, q) = l.split_once('\t').ok_or("expected name<TAB>prompt")?;
        let chat = format!(
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
        );
        v.push(json!({"name": name, "prompt": q, "ids": tokenize(addr, &chat, true)?}));
    }
    save(out, &json!({"prompts": v}))
}

/// Adds token IDs to saved correctness texts so divergence can be given as a token position.
fn cmd_retok(addr: &str, file: &str) -> Res<()> {
    let mut rows = report::jsonl(file)?;
    for r in &mut rows {
        let ids = tokenize(addr, r["text"].as_str().unwrap_or(""), true)?;
        r["ids"] = json!(ids);
    }
    fs::write(
        file,
        rows.iter().map(|r| format!("{r}\n")).collect::<String>(),
    )
    .map_err(|e| e.to_string())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let s: Vec<&str> = a.iter().map(String::as_str).collect();
    let num = |x: &str| x.parse::<usize>().map_err(|e| format!("{x}: {e}"));
    let r = match s.as_slice() {
        ["corpus", h, t, n, o] => num(n).and_then(|n| cmd_corpus(h, t, n, o)),
        ["render", h, p, o] => cmd_render(h, p, o),
        ["retok", h, f] => cmd_retok(h, f),
        ["cell", e, h, c, cell, run, o] => num(run).and_then(|n| cmd_cell(e, h, c, cell, n, o)),
        ["correct", e, h, c, n, o] => num(n).and_then(|n| cmd_correct(e, h, c, n, o)),
        ["probe", e, h, c, o] => cmd_probe(e, h, c, o),
        ["summary", d, c] => report::summary(d, c),
        _ => Err("usage: see the top of src/main.rs".into()),
    };
    if let Err(e) = r {
        eprintln!("ggufbench: {e}");
        std::process::exit(1);
    }
}
