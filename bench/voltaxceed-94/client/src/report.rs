// SPDX-License-Identifier: Apache-2.0
//! Turns one results directory into Markdown tables: speed, correctness, power.
use crate::Res;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;

const A: &str = "1catrt";
const B: &str = "voltaxceed";
const REF: &str = "llamacpp";
const CELLS: [&str; 4] = ["single-512", "single-16384", "conc-2", "conc-4"];

pub fn jsonl(path: &str) -> Res<Vec<Value>> {
    let s = fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    s.lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).map_err(|e| format!("{path}: {e}")))
        .collect()
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    match s.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => s[n / 2],
        n => (s[n / 2 - 1] + s[n / 2]) / 2.0,
    }
}

fn lo(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::INFINITY, f64::min)
}
fn hi(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

fn measured<'a>(rows: &'a [Value], e: &str, c: &str) -> Vec<&'a Value> {
    rows.iter()
        .filter(|r| r["engine"] == e && r["cell"] == c && r["run"].as_u64() < Some(5))
        .collect()
}

fn speed(rows: &[Value]) {
    println!(
        "| Cell | Metric | 1CatRT median [range] | VoltaXceed median [range] | 1CatRT / VoltaXceed | runs | errors |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: |");
    for c in CELLS {
        let (ra, rb) = (measured(rows, A, c), measured(rows, B, c));
        if ra.is_empty() && rb.is_empty() {
            continue;
        }
        let errs = |r: &[&Value]| r.iter().filter_map(|x| x["errors"].as_u64()).sum::<u64>();
        for (k, name, p) in [
            ("decode_tps", "decode tok/s", 1),
            ("prefill_tps", "prefill tok/s", 0),
            ("ttft_ms", "TTFT ms", 1),
            ("output_tps_incl_prefill", "output tok/s incl. prefill", 1),
        ] {
            let get = |r: &[&Value]| r.iter().filter_map(|x| x[k].as_f64()).collect::<Vec<_>>();
            let (va, vb) = (get(&ra), get(&rb));
            let show = |v: &[f64]| format!("{:.p$} [{:.p$}–{:.p$}]", median(v), lo(v), hi(v));
            println!(
                "| {c} | {name} | {} | {} | {:.2}× | {}+{} | {}+{} |",
                show(&va),
                show(&vb),
                median(&va) / median(&vb),
                va.len(),
                vb.len(),
                errs(&ra),
                errs(&rb)
            );
        }
    }
}

fn ids(v: &Value) -> Vec<i64> {
    v.as_array()
        .map(|a| a.iter().filter_map(Value::as_i64).collect())
        .unwrap_or_default()
}

fn correctness(rows: &[Value]) {
    let of = |e: &str| -> BTreeMap<String, &Value> {
        rows.iter()
            .filter(|r| r["engine"] == e)
            .map(|r| (r["name"].as_str().unwrap_or("").to_string(), r))
            .collect()
    };
    println!(
        "\n| Pair | identical outputs | first divergence, token position per differing prompt | median position |"
    );
    println!("| --- | ---: | --- | ---: |");
    for (x, y) in [(A, B), (A, REF), (B, REF)] {
        let (mx, my) = (of(x), of(y));
        let (mut same, mut total, mut div) = (0, 0, Vec::new());
        for (n, r) in &mx {
            let Some(q) = my.get(n) else { continue };
            total += 1;
            if r["text"] == q["text"] {
                same += 1;
                continue;
            }
            let (p, q) = (ids(&r["ids"]), ids(&q["ids"]));
            let at = p
                .iter()
                .zip(&q)
                .position(|(a, b)| a != b)
                .unwrap_or(p.len().min(q.len()));
            div.push((n.clone(), at));
        }
        if total == 0 {
            continue; // llama.cpp runs on one GPU only
        }
        let list: Vec<_> = div.iter().map(|(n, p)| format!("{n} {p}")).collect();
        let pos: Vec<f64> = div.iter().map(|d| d.1 as f64).collect();
        println!(
            "| {x} vs {y} | {same}/{total} | {} | {:.0} |",
            list.join(", "),
            median(&pos)
        );
    }
}

/// token string -> logprob, from either the legacy or the llama.cpp logprobs layout.
fn top20(v: &Value) -> BTreeMap<String, f64> {
    let mut m = BTreeMap::new();
    if let Some(o) = v.pointer("/top_logprobs/0").and_then(Value::as_object) {
        m.extend(o.iter().filter_map(|(k, x)| Some((k.clone(), x.as_f64()?))));
    }
    if let Some(l) = v
        .pointer("/content/0/top_logprobs")
        .and_then(Value::as_array)
    {
        m.extend(
            l.iter()
                .filter_map(|t| Some((t["token"].as_str()?.to_string(), t["logprob"].as_f64()?))),
        );
    }
    m
}

fn probe(rows: &[Value], strs: &Value) {
    type Dist = BTreeMap<u64, BTreeMap<String, f64>>;
    let of = |e: &str| -> Dist {
        rows.iter()
            .filter(|r| r["engine"] == e)
            .map(|r| (r["pos"].as_u64().unwrap_or(0), top20(&r["logprobs"])))
            .collect()
    };
    let all = [(A, of(A)), (B, of(B)), (REF, of(REF))];
    let target = |p: u64| strs[p as usize].as_str().unwrap_or("").to_string();
    let argmax = |m: &BTreeMap<String, f64>| {
        m.iter()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|t| t.0.clone())
            .unwrap_or_default()
    };
    // Only positions where every engine lists the true next token, so all three use the same set.
    let common: Vec<u64> = all[2]
        .1
        .keys()
        .copied()
        .filter(|p| {
            all.iter()
                .all(|(_, d)| d.get(p).is_some_and(|m| m.contains_key(&target(*p))))
        })
        .collect();
    println!(
        "\n| Engine | positions | true token in top 20 | perplexity over the {} common positions | top-1 agreement with llama.cpp | mean abs. logprob difference to llama.cpp |",
        common.len()
    );
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    for (e, d) in &all {
        let hit = d
            .iter()
            .filter(|(p, m)| m.contains_key(&target(**p)))
            .count();
        let n = common.len() as f64;
        let nll: f64 = common.iter().map(|p| -d[p][&target(*p)]).sum::<f64>() / n;
        let diff: f64 = common
            .iter()
            .map(|p| (d[p][&target(*p)] - all[2].1[p][&target(*p)]).abs())
            .sum::<f64>()
            / n;
        let agree = d
            .iter()
            .filter(|(p, m)| all[2].1.get(p).is_some_and(|r| argmax(m) == argmax(r)))
            .count();
        println!(
            "| {e} | {} | {hit} | {:.4} | {agree}/{} | {diff:.4} |",
            d.len(),
            nll.exp(),
            d.len()
        );
    }
}

fn reasons(bits: u64) -> String {
    let names = [
        (0x1, "idle"),
        (0x2, "app clocks"),
        (0x4, "SW power cap"),
        (0x8, "HW slowdown"),
        (0x10, "sync boost"),
        (0x20, "SW thermal"),
        (0x40, "HW thermal"),
        (0x80, "HW power brake"),
    ];
    let l: Vec<_> = names
        .iter()
        .filter(|(b, _)| bits & b != 0)
        .map(|x| x.1)
        .collect();
    if l.is_empty() {
        "none".into()
    } else {
        l.join("+")
    }
}

/// telemetry.csv: epoch, gpu, sm MHz, mem MHz, temp, power W, limit W, util %, throttle bits, MiB used
fn power(rows: &[Value], csv: &str, gpus: usize) {
    let s: Vec<Vec<String>> = csv
        .lines()
        .map(|l| {
            l.split(',')
                .map(|f| f.trim().to_string())
                .collect::<Vec<_>>()
        })
        .filter(|f| f.len() == 10)
        .collect();
    println!(
        "\n| Cell | Engine | GPU | power W mean / max | limit W | SM MHz median [range] | max °C | throttle reasons, share of samples |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |");
    for c in CELLS {
        for e in [A, B] {
            let w: Vec<(f64, f64)> = measured(rows, e, c)
                .iter()
                .filter_map(|r| Some((r["epoch_start"].as_f64()?, r["epoch_end"].as_f64()?)))
                .collect();
            for g in 0..gpus {
                let hit: Vec<&Vec<String>> = s
                    .iter()
                    .filter(|f| f[1] == g.to_string())
                    .filter(|f| {
                        f[0].parse::<f64>()
                            .is_ok_and(|t| w.iter().any(|(a, b)| t >= *a && t <= *b))
                    })
                    .collect();
                if hit.is_empty() {
                    continue;
                }
                let col = |i: usize| {
                    hit.iter()
                        .filter_map(|f| f[i].parse::<f64>().ok())
                        .collect::<Vec<_>>()
                };
                let (p, sm, t) = (col(5), col(2), col(4));
                let lim: BTreeSet<_> = hit.iter().map(|f| f[6].clone()).collect();
                let mut why: BTreeMap<String, usize> = BTreeMap::new();
                for f in &hit {
                    let b = u64::from_str_radix(f[8].trim_start_matches("0x"), 16).unwrap_or(0);
                    *why.entry(reasons(b)).or_default() += 1;
                }
                let why: Vec<_> = why
                    .iter()
                    .map(|(k, n)| format!("{k} {}%", n * 100 / hit.len()))
                    .collect();
                println!(
                    "| {c} | {e} | {g} | {:.0} / {:.0} | {} | {:.0} [{:.0}–{:.0}] | {:.0} | {} |",
                    p.iter().sum::<f64>() / p.len() as f64,
                    hi(&p),
                    lim.into_iter().collect::<Vec<_>>().join("/"),
                    median(&sm),
                    lo(&sm),
                    hi(&sm),
                    hi(&t),
                    why.join(", ")
                );
            }
        }
    }
}

pub fn summary(dir: &str, cells: &str) -> Res<()> {
    for g in [1usize, 4] {
        let Ok(rows) = jsonl(&format!("{dir}/cells-{g}gpu.jsonl")) else {
            continue;
        };
        println!("\n### {g} GPU{}\n", if g > 1 { "s" } else { "" });
        speed(&rows);
        if let Ok(t) = fs::read_to_string(format!("{dir}/telemetry-{g}gpu.csv")) {
            power(&rows, &t, g);
        }
    }
    for g in [1usize, 4] {
        let Ok(rows) = jsonl(&format!("{dir}/correct-{g}gpu.jsonl")) else {
            continue;
        };
        println!("\n### Greedy agreement, {g} GPU\n");
        correctness(&rows);
    }
    if let Ok(rows) = jsonl(&format!("{dir}/probe.jsonl")) {
        println!("\n### Next-token probe\n");
        probe(&rows, &crate::load(cells)?["probe"]["strs"]);
    }
    Ok(())
}
