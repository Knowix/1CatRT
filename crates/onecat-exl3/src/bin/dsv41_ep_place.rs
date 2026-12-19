// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W9: EP expert placement from logged router ids (CPU only, reads checkpoint metadata).
//
//   dsv41_ep_place --exl3-dir /srv/models/.../mia-exl3 [--emit-lpt lpt.map]
//                  [--log-dir RUN_DIR]... [--out opt.map] [--report report.txt]
//                  [--tp 4] [--experts 384] [--layers 40] [--holdout 4] [--skip-prompts 0]
//                  [--batch 1] [--slack-mib 0] [--restarts 8] [--passes 30] [--refine 16]
//                  [--seed 1] [--threads 4] [--cost-us 16.4,103.8,...]
//
// RUN_DIR holds the engine's `route_r<rank>.bin` (ONECAT_DSV41_ROUTE_LOG_DIR). Every rank's log is
// compared with the lowest rank's (the router runs on every rank: ids must match); the lowest
// rank's is used. Several --log-dir are concatenated.
//
// Two fits: (1) on the training prompts (every `holdout`-th prompt held out), scored on the
// held-out prompts against LPT: the honest estimate; (2) on all prompts: the map written to --out.
// Times use the THEORETICAL bench_ep cost fit unless --cost-us gives a measured table.
// With no --slack-mib, only experts of identical bytes swap: every rank keeps its LPT bytes.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::ep_opt::{
    Budget, CostModel, LayerEval, OptConfig, evaluate, optimize_layer, par_layers,
};
use onecat_exl3::exl3::collect_linears;
use onecat_exl3::placement::{PlacementMap, layer_expert_bytes, lpt_map, placement_bytes};
use onecat_exl3::route_log::{LayerRoutes, parse_log};

const MIB: f64 = (1u64 << 20) as f64;

struct Args {
    exl3_dir: PathBuf,
    log_dirs: Vec<PathBuf>,
    out: Option<PathBuf>,
    emit_lpt: Option<PathBuf>,
    report: Option<PathBuf>,
    tp: usize,
    experts: usize,
    layers: usize,
    holdout: u32,
    skip_prompts: u32,
    threads: usize,
    slack_mib: Option<u64>,
    cfg: OptConfig,
    cost: CostModel,
}

fn parse_args() -> Result<Args> {
    let mut kv: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut it = std::env::args().skip(1);
    while let Some(k) = it.next() {
        let key = k
            .strip_prefix("--")
            .with_context(|| format!("unexpected argument '{k}'"))?
            .to_string();
        let v = it
            .next()
            .with_context(|| format!("--{key} needs a value"))?;
        kv.entry(key).or_default().push(v);
    }
    let one = |k: &str| kv.get(k).and_then(|v| v.last()).cloned();
    let num = |k: &str, d: u64| -> Result<u64> {
        one(k).map_or(Ok(d), |v| v.parse().with_context(|| format!("--{k} {v}")))
    };
    let known = [
        "exl3-dir",
        "log-dir",
        "out",
        "emit-lpt",
        "report",
        "tp",
        "experts",
        "layers",
        "holdout",
        "skip-prompts",
        "batch",
        "slack-mib",
        "restarts",
        "passes",
        "refine",
        "seed",
        "threads",
        "cost-us",
    ];
    if let Some(k) = kv.keys().find(|k| !known.contains(&k.as_str())) {
        bail!("unknown option --{k}");
    }
    let top_k = 6;
    let cost = match one("cost-us") {
        Some(v) => CostModel {
            us: v
                .split(',')
                .map(|x| x.trim().parse::<f64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("--cost-us")?,
        },
        None => CostModel::bench_ep_fit(top_k),
    };
    ensure!(!cost.us.is_empty(), "--cost-us is empty");
    let slack_mib = one("slack-mib").map(|v| v.parse::<u64>()).transpose()?;
    let layers = num("layers", 40)? as usize;
    let cfg = OptConfig {
        budget: match slack_mib {
            None => Budget::Exact,
            // A total per-rank slack, spread evenly over the layers.
            Some(s) => Budget::Slack(s * (1 << 20) / layers.max(1) as u64),
        },
        batch: one("batch")
            .map_or(Ok(1.0), |v| v.parse::<f64>())
            .context("--batch")?,
        restarts: num("restarts", 8)? as usize,
        max_passes: num("passes", 30)? as usize,
        refine_candidates: num("refine", 16)? as usize,
        seed: num("seed", 1)?,
    };
    Ok(Args {
        exl3_dir: one("exl3-dir").context("--exl3-dir is required")?.into(),
        log_dirs: kv
            .get("log-dir")
            .map(|v| v.iter().map(PathBuf::from).collect())
            .unwrap_or_default(),
        out: one("out").map(PathBuf::from),
        emit_lpt: one("emit-lpt").map(PathBuf::from),
        report: one("report").map(PathBuf::from),
        tp: num("tp", 4)? as usize,
        experts: num("experts", 384)? as usize,
        layers,
        holdout: num("holdout", 4)? as u32,
        skip_prompts: num("skip-prompts", 0)? as u32,
        threads: num("threads", 4)? as usize,
        slack_mib,
        cfg,
        cost,
    })
}

/// Reads one run directory: checks that every rank logged the same ids, returns the lowest
/// rank's routes and a line for the report.
fn read_run(dir: &PathBuf, layers: usize, experts: usize) -> Result<(Vec<LayerRoutes>, String)> {
    let mut files: Vec<(u32, PathBuf)> = Vec::new();
    for ent in std::fs::read_dir(dir).with_context(|| format!("{}", dir.display()))? {
        let p = ent?.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if let Some(r) = name
            .strip_prefix("route_r")
            .and_then(|s| s.strip_suffix(".bin"))
            .and_then(|s| s.parse::<u32>().ok())
        {
            files.push((r, p));
        }
    }
    files.sort();
    ensure!(!files.is_empty(), "{}: no route_r<rank>.bin", dir.display());
    let mut logs = Vec::new();
    for (_, p) in &files {
        let b = std::fs::read(p).with_context(|| format!("{}", p.display()))?;
        logs.push(parse_log(&b).with_context(|| format!("{}", p.display()))?);
    }
    let base = &logs[0];
    let mut line = format!(
        "{}: ranks {:?}, {} steps, top_k {}{}",
        dir.display(),
        files.iter().map(|f| f.0).collect::<Vec<_>>(),
        base.steps.len(),
        base.top_k,
        if base.truncated { ", TRUNCATED" } else { "" }
    );
    for l in &logs[1..] {
        let n = base.steps.len().min(l.steps.len());
        let diff = (0..n)
            .filter(|&i| base.steps[i].layers != l.steps[i].layers)
            .count();
        let _ = write!(
            line,
            "; rank {} vs {}: {} of {n} steps differ{}",
            l.rank,
            base.rank,
            diff,
            if l.steps.len() != base.steps.len() {
                format!(" (step counts {} vs {})", l.steps.len(), base.steps.len())
            } else {
                String::new()
            }
        );
    }
    let routes = onecat_exl3::route_log::layer_routes(base, layers, experts)?;
    Ok((routes, line))
}

fn append(dst: &mut LayerRoutes, src: &LayerRoutes) {
    let seg0 = dst.seg.last().map_or(0, |&s| s + 1);
    let step0 = dst.step.last().map_or(0, |&s| s + 1);
    dst.top_k = src.top_k;
    dst.ids.extend_from_slice(&src.ids);
    dst.seg.extend(src.seg.iter().map(|s| s + seg0));
    dst.step.extend(src.step.iter().map(|s| s + step0));
}

fn filter(r: &LayerRoutes, keep: impl Fn(u32) -> bool) -> LayerRoutes {
    let mut out = LayerRoutes {
        top_k: r.top_k,
        ..Default::default()
    };
    for t in 0..r.tokens() {
        if keep(r.seg[t]) {
            out.ids.extend_from_slice(r.token(t));
            out.seg.push(r.seg[t]);
            out.step.push(r.step[t]);
        }
    }
    out
}

fn sum_cost(ev: &[LayerEval]) -> f64 {
    ev.iter().map(|e| e.mean_cost_us).sum()
}

fn mean_of(ev: &[LayerEval], f: impl Fn(&LayerEval) -> Option<f64>) -> f64 {
    let v: Vec<f64> = ev.iter().filter_map(f).collect();
    if v.is_empty() {
        f64::NAN
    } else {
        v.iter().sum::<f64>() / v.len() as f64
    }
}

fn summary(rep: &mut String, title: &str, lpt: &[LayerEval], opt: &[LayerEval]) {
    let (cl, co) = (sum_cost(lpt), sum_cost(opt));
    let _ = writeln!(rep, "\n## {title}");
    let _ = writeln!(
        rep,
        "tokens per layer: {}",
        lpt.first().map_or(0, |e| e.tokens)
    );
    let _ = writeln!(
        rep,
        "T=1 busiest-rank slots, mean over layers: LPT {:.4} -> opt {:.4} (uniform routing: 2.8066, floor 2)",
        mean_of(lpt, |e| Some(e.mean_max)),
        mean_of(opt, |e| Some(e.mean_max))
    );
    let _ = writeln!(
        rep,
        "T=1 routed MoE, busiest rank summed over layers: LPT {:.0} us -> opt {:.0} us, gain {:.0} us/token \
         (THEORETICAL cost model)",
        cl,
        co,
        cl - co
    );
    for (i, b) in lpt
        .first()
        .map(|e| e.batch_max.clone())
        .unwrap_or_default()
        .iter()
        .enumerate()
    {
        let _ = writeln!(
            rep,
            "B={} streams, busiest-rank slots (ideal {:.1}): LPT {:.3} -> opt {:.3}",
            b.0,
            (6 * b.0) as f64 / 4.0,
            mean_of(lpt, |e| e.batch_max.get(i).map(|x| x.1)),
            mean_of(opt, |e| e.batch_max.get(i).map(|x| x.1))
        );
    }
    let _ = writeln!(
        rep,
        "prefill steps (>= 64 tokens), busiest rank / even share: LPT {:.3} -> opt {:.3}",
        mean_of(lpt, |e| e.prefill_ratio),
        mean_of(opt, |e| e.prefill_ratio)
    );
    let _ = writeln!(
        rep,
        "layer  tokens  LPT_max  opt_max  LPT_us  opt_us  P(max>=3) LPT->opt"
    );
    for (l, (a, b)) in lpt.iter().zip(opt).enumerate() {
        let p3 = |e: &LayerEval| e.hist.iter().skip(3).sum::<f64>();
        let _ = writeln!(
            rep,
            "{l:>5} {:>7} {:>8.4} {:>8.4} {:>7.1} {:>7.1}  {:.3} -> {:.3}",
            a.tokens,
            a.mean_max,
            b.mean_max,
            a.mean_cost_us,
            b.mean_cost_us,
            p3(a),
            p3(b)
        );
    }
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let st = onecat_exl3::dsv41::open_dsv41_text(&a.exl3_dir)?;
    let lins = collect_linears(&st)?;
    let lpt = lpt_map(&lins, a.layers, a.experts, a.tp)?;
    let bytes: Vec<Vec<u64>> = (0..a.layers)
        .map(|l| layer_expert_bytes(&lins, l, a.experts))
        .collect::<Result<_>>()?;
    if let Some(p) = &a.emit_lpt {
        std::fs::write(p, lpt.to_text()).with_context(|| format!("{}", p.display()))?;
        println!("wrote LPT map {}", p.display());
    }
    if a.log_dirs.is_empty() {
        return Ok(());
    }
    let mut rep = String::from("# dsv41_ep_place report\n");
    let mut routes = vec![LayerRoutes::default(); a.layers];
    for d in &a.log_dirs {
        let (r, line) = read_run(d, a.layers, a.experts)?;
        let _ = writeln!(rep, "log {line}");
        for (dst, src) in routes.iter_mut().zip(&r) {
            append(dst, src);
        }
    }
    let skip = a.skip_prompts;
    let routes: Vec<LayerRoutes> = routes.iter().map(|r| filter(r, |s| s >= skip)).collect();
    let prompts = routes
        .iter()
        .filter_map(|r| r.seg.last())
        .max()
        .map_or(0, |&s| s + 1 - skip);
    ensure!(
        routes.iter().all(|r| r.tokens() > 0),
        "a layer has no logged token"
    );
    let _ = writeln!(
        rep,
        "prompts used: {prompts} (skipped {skip}); held out: every {}th; budget {:?}; batch {}; \
         restarts {}; refine {}; cost us by slot count [{}]",
        a.holdout,
        a.cfg.budget,
        a.cfg.batch,
        a.cfg.restarts,
        a.cfg.refine_candidates,
        a.cost
            .us
            .iter()
            .map(|v| format!("{v:.1}"))
            .collect::<Vec<_>>()
            .join(", ")
    );
    let h = a.holdout;
    let held = move |s: u32| h > 0 && (s - skip) % h == h - 1;
    let batches = [4usize, 8];
    let fit = |train: &[LayerRoutes]| {
        par_layers(a.layers, a.threads, |l| {
            optimize_layer(
                &train[l],
                a.experts,
                a.tp,
                &bytes[l],
                &lpt.owners[l],
                &a.cost,
                &a.cfg,
            )
        })
    };
    let eval_all = |set: &[LayerRoutes], owners: &[Vec<usize>]| {
        par_layers(a.layers, a.threads, |l| {
            evaluate(&set[l], &owners[l], a.tp, &a.cost, &batches, 7 + l as u64)
        })
    };
    if h > 0 {
        let train: Vec<LayerRoutes> = routes.iter().map(|r| filter(r, |s| !held(s))).collect();
        let test: Vec<LayerRoutes> = routes.iter().map(|r| filter(r, held)).collect();
        if test.iter().all(|r| r.tokens() > 0) && train.iter().all(|r| r.tokens() > 0) {
            let o = fit(&train);
            summary(
                &mut rep,
                "Held-out prompts (fit on the others): the estimate",
                &eval_all(&test, &lpt.owners),
                &eval_all(&test, &o),
            );
        } else {
            let _ = writeln!(rep, "\n(too few prompts for a held-out split)");
        }
    }
    let owners = fit(&routes);
    summary(
        &mut rep,
        "All prompts, fit on all (in-sample: optimistic)",
        &eval_all(&routes, &lpt.owners),
        &eval_all(&routes, &owners),
    );
    let map = PlacementMap {
        tp: a.tp,
        num_experts: a.experts,
        owners,
    };
    map.validate()?;
    let pb = placement_bytes(&lins, &map, 0..a.layers)?;
    let moved: usize = (0..a.layers)
        .map(|l| {
            (0..a.experts)
                .filter(|&e| map.owners[l][e] != lpt.owners[l][e])
                .count()
        })
        .sum();
    let _ = writeln!(
        rep,
        "\nmap: {moved} of {} expert placements differ from LPT; routed MiB per rank: map {:?} vs \
         LPT {:?}; above the fullest LPT rank: {:.1} MiB (slack {:?} MiB)",
        a.layers * a.experts,
        pb.map
            .iter()
            .map(|&b| (b as f64 / MIB * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        pb.lpt
            .iter()
            .map(|&b| (b as f64 / MIB * 10.0).round() / 10.0)
            .collect::<Vec<_>>(),
        pb.excess_over_lpt() as f64 / MIB,
        a.slack_mib
    );
    if let Some(p) = &a.out {
        std::fs::write(p, map.to_text()).with_context(|| format!("{}", p.display()))?;
        let _ = writeln!(rep, "wrote {}", p.display());
    }
    print!("{rep}");
    if let Some(p) = &a.report {
        std::fs::write(p, &rep).with_context(|| format!("{}", p.display()))?;
    }
    Ok(())
}
