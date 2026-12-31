// SPDX-License-Identifier: Apache-2.0
// 1CatRT — W9: EP expert placement from logged router ids (CPU only, reads checkpoint metadata).
//
//   dsv41_ep_place --exl3-dir /srv/models/.../mia-exl3 [--emit-lpt lpt.map]
//                  [--log-dir RUN_DIR]... [--out opt.map] [--report report.txt]
//                  [--tp 4] [--experts 384] [--layers 40] [--holdout 4] [--skip-prompts 0]
//                  [--batch 1] [--slack-mib 0] [--restarts 8] [--passes 30] [--refine 16]
//                  [--seed 1] [--threads 4] [--cost-us 16.4,103.8,...]
//                  [--placement in.map] [--freq-csv freq.csv]
//                  [--objective slots|barrier] [--folds 8] [--same-text 16-21,22-25]
//                  [--gate-prior 0.5] [--min-cut-pct 0]
//
// --objective barrier (#90, `ep_balance`): places experts for the shortest predicted wait in the
// MoE all-reduce at 1-4 rows per step, for any --tp, always with every rank's LPT bytes. Every
// prompt is scored once by a map fitted without it (--folds; --same-text names inclusive ranges
// of logged prompts that share text, which stay in one fold). --out is refused unless the
// held-out cut is at least --min-cut-pct at every row count under both cost models. Uses
// --restarts (default 100 here), --passes and --seed; --holdout, --batch, --refine, --cost-us
// and --slack-mib belong to the default objective (slots of single tokens).
//
// RUN_DIR holds the engine's `route_r<rank>.bin` (ONECAT_DSV41_ROUTE_LOG_DIR). Every rank's log is
// compared with the lowest rank's (the router runs on every rank: ids must match); the lowest
// rank's is used. Several --log-dir are concatenated.
//
// Two fits: (1) on the training prompts (every `holdout`-th prompt held out), scored on the
// held-out prompts against LPT: the honest estimate; (2) on all prompts: the map written to --out.
// Times use the THEORETICAL bench_ep cost fit unless --cost-us gives a measured table.
// With no --slack-mib, only experts of identical bytes swap: every rank keeps its LPT bytes.
//
// --placement in.map (W10): keep that map's `source` / `X` lines (experts read from other EXL3
// packs, e.g. 2.5-bit copies of hot experts), size each expert from its own source, start from
// LPT over those bytes and re-optimise the owners; the output map carries the same sources. The
// engine refuses a map whose ranks exceed the fullest all-main LPT rank + its slack, so pair it
// with --slack-mib and ONECAT_EXL3_PLACEMENT_SLACK_MIB.
// --freq-csv: per layer and expert, how often the router picked it in the logs (all prompts after
// --skip-prompts): layer,expert,tokens,picks,picks_prefill,picks_decode,share,w_sum,w2_sum,
// lpt_owner,k13_x2,k2_x2,bytes_1p55 (decode = 1-token steps; w = router combine weight, empty in
// v1 logs; k*_x2 and bytes from the main checkpoint).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::ep_opt::{
    Budget, CostModel, LayerEval, OptConfig, evaluate, optimize_layer, par_layers,
};
use onecat_exl3::exl3::collect_linears;
use onecat_exl3::placement::{
    PlacementMap, SourcePack, Sources, layer_expert_bytes, lpt_map, open_sources, placement_bytes,
};
use onecat_exl3::plan::{expert_linears, place_experts_lpt};
use onecat_exl3::route_log::{LayerRoutes, parse_log};

#[path = "dsv41_ep_place/barrier.rs"]
mod barrier;
use barrier::{Barrier, fit_barrier};

const MIB: f64 = (1u64 << 20) as f64;

struct Args {
    exl3_dir: PathBuf,
    log_dirs: Vec<PathBuf>,
    out: Option<PathBuf>,
    emit_lpt: Option<PathBuf>,
    report: Option<PathBuf>,
    placement: Option<PathBuf>,
    freq_csv: Option<PathBuf>,
    tp: usize,
    experts: usize,
    layers: usize,
    holdout: u32,
    skip_prompts: u32,
    threads: usize,
    slack_mib: Option<u64>,
    cfg: OptConfig,
    cost: CostModel,
    barrier: Option<Barrier>,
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
        "placement",
        "freq-csv",
        "objective",
        "folds",
        "same-text",
        "gate-prior",
        "min-cut-pct",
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
    let only = |bad: &[&str], why: &str| match bad.iter().find(|k| kv.contains_key(**k)) {
        Some(k) => bail!("--{k} {why}"),
        None => Ok(()),
    };
    let barrier = match one("objective").as_deref() {
        None | Some("slots") => {
            only(
                &["folds", "same-text", "gate-prior", "min-cut-pct"],
                "needs --objective barrier",
            )?;
            None
        }
        Some("barrier") => {
            only(
                &[
                    "holdout",
                    "batch",
                    "refine",
                    "cost-us",
                    "slack-mib",
                    "placement",
                ],
                "does not apply to --objective barrier",
            )?;
            Some(Barrier::parse(&one)?)
        }
        Some(o) => bail!("--objective {o}: expected 'slots' or 'barrier'"),
    };
    Ok(Args {
        barrier,
        exl3_dir: one("exl3-dir").context("--exl3-dir is required")?.into(),
        log_dirs: kv
            .get("log-dir")
            .map(|v| v.iter().map(PathBuf::from).collect())
            .unwrap_or_default(),
        out: one("out").map(PathBuf::from),
        emit_lpt: one("emit-lpt").map(PathBuf::from),
        report: one("report").map(PathBuf::from),
        placement: one("placement").map(PathBuf::from),
        freq_csv: one("freq-csv").map(PathBuf::from),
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
    // Weights only if every appended run has them.
    if src.w.len() == src.ids.len() && dst.w.len() == dst.ids.len() {
        dst.w.extend_from_slice(&src.w);
    } else {
        dst.w.clear();
    }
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
            if r.w.len() == r.ids.len() {
                out.w
                    .extend_from_slice(&r.w[t * r.top_k..(t + 1) * r.top_k]);
            }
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

/// Per-expert pick counts of every layer as CSV (see the header comment for the columns).
fn freq_csv(
    routes: &[LayerRoutes],
    lins: &BTreeMap<String, onecat_exl3::exl3::Exl3Linear>,
    lpt: &PlacementMap,
    experts: usize,
) -> Result<String> {
    let mut out = String::from(
        "layer,expert,tokens,picks,picks_prefill,picks_decode,share,w_sum,w2_sum,lpt_owner,\
         k13_x2,k2_x2,bytes_1p55\n",
    );
    for (l, r) in routes.iter().enumerate() {
        let n = r.tokens();
        // Tokens per step: a 1-token step is decode.
        let mut step_len: BTreeMap<u32, usize> = BTreeMap::new();
        for &s in &r.step {
            *step_len.entry(s).or_default() += 1;
        }
        let has_w = r.w.len() == r.ids.len();
        let (mut pre, mut dec) = (vec![0u64; experts], vec![0u64; experts]);
        let (mut ws, mut w2) = (vec![0f64; experts], vec![0f64; experts]);
        for t in 0..n {
            let decode = step_len.get(&r.step[t]) == Some(&1);
            for (j, &e) in r.token(t).iter().enumerate() {
                let e = e as usize;
                if decode {
                    dec[e] += 1;
                } else {
                    pre[e] += 1;
                }
                if has_w {
                    let w = f64::from(r.w[t * r.top_k + j]);
                    ws[e] += w;
                    w2[e] += w * w;
                }
            }
        }
        for e in 0..experts {
            let [w1, w2l, w3] = expert_linears(lins, l, e)?;
            let b = onecat_exl3::plan::whole_bytes(&w1)
                + onecat_exl3::plan::whole_bytes(&w2l)
                + onecat_exl3::plan::whole_bytes(&w3);
            let picks = pre[e] + dec[e];
            let (wsum, w2sum) = if has_w {
                (format!("{:.6}", ws[e]), format!("{:.6}", w2[e]))
            } else {
                (String::new(), String::new())
            };
            let _ = writeln!(
                out,
                "{l},{e},{n},{picks},{},{},{:.6},{wsum},{w2sum},{},{},{},{b}",
                pre[e],
                dec[e],
                picks as f64 / n.max(1) as f64,
                lpt.owners[l][e],
                w1.k_x2,
                w2l.k_x2
            );
        }
    }
    Ok(out)
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let st = onecat_exl3::dsv41::open_dsv41_text(&a.exl3_dir)?;
    let lins = collect_linears(&st)?;
    let lpt = lpt_map(&lins, a.layers, a.experts, a.tp)?;
    // Sources (W10): experts named by the input map's X lines come from other EXL3 packs.
    let (inmap, packs): (Option<PlacementMap>, Vec<SourcePack>) = match &a.placement {
        Some(p) => {
            let text = std::fs::read_to_string(p).with_context(|| format!("{}", p.display()))?;
            let m = PlacementMap::parse(&text)?;
            ensure!(
                m.tp == a.tp && m.num_experts == a.experts && m.num_layers() == a.layers,
                "--placement {} is tp {} / {} experts / {} layers",
                p.display(),
                m.tp,
                m.num_experts,
                m.num_layers()
            );
            let packs = open_sources(&m, p.parent().unwrap_or(std::path::Path::new(".")))?;
            (Some(m), packs)
        }
        None => (None, Vec::new()),
    };
    let src = Sources {
        main_st: &st,
        main_lins: &lins,
        packs: &packs,
    };
    let bytes: Vec<Vec<u64>> = (0..a.layers)
        .map(|l| match &inmap {
            Some(m) => src.layer(Some(m), l, a.experts).bytes(l),
            None => layer_expert_bytes(&lins, l, a.experts),
        })
        .collect::<Result<_>>()?;
    // Search start: LPT over each expert's own bytes (= the engine default without sources).
    let init: Vec<Vec<usize>> = bytes.iter().map(|b| place_experts_lpt(b, a.tp)).collect();
    if let Some(p) = &a.emit_lpt {
        std::fs::write(p, lpt.to_text()).with_context(|| format!("{}", p.display()))?;
        println!("wrote LPT map {}", p.display());
    }
    if a.log_dirs.is_empty() {
        ensure!(
            a.freq_csv.is_none() && a.out.is_none(),
            "--freq-csv / --out need --log-dir"
        );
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
    if a.barrier.is_none() {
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
    }
    let h = a.holdout;
    let held = move |s: u32| h > 0 && (s - skip) % h == h - 1;
    let batches = [4usize, 8];
    let fit = |train: &[LayerRoutes]| {
        par_layers(a.layers, a.threads, |l| {
            optimize_layer(
                &train[l], a.experts, a.tp, &bytes[l], &init[l], &a.cost, &a.cfg,
            )
        })
    };
    let eval_all = |set: &[LayerRoutes], owners: &[Vec<usize>]| {
        par_layers(a.layers, a.threads, |l| {
            evaluate(&set[l], &owners[l], a.tp, &a.cost, &batches, 7 + l as u64)
        })
    };
    if let Some(p) = &a.freq_csv {
        std::fs::write(p, freq_csv(&routes, &lins, &lpt, a.experts)?)
            .with_context(|| format!("{}", p.display()))?;
        let _ = writeln!(rep, "wrote {}", p.display());
    }
    let mut cut = None;
    let owners = if let Some(b) = &a.barrier {
        let (o, c) = fit_barrier(&a, b, &st, &lins, &routes, (&bytes, &init), &mut rep)?;
        cut = Some((c, b.min_cut_pct));
        o
    } else {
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
        owners
    };
    let map = PlacementMap {
        tp: a.tp,
        num_experts: a.experts,
        owners,
        sources: inmap
            .as_ref()
            .map(|m| m.sources.clone())
            .unwrap_or_default(),
        upgrades: inmap
            .as_ref()
            .map(|m| m.upgrades.clone())
            .unwrap_or_default(),
    };
    map.validate()?;
    let pb = placement_bytes(&src, &map, 0..a.layers)?;
    if !map.upgrades.is_empty() {
        let _ = writeln!(
            rep,
            "\nsources: {} experts from {} other pack(s) (input map {})",
            map.upgrades.len(),
            map.sources.len(),
            a.placement
                .as_ref()
                .map_or(String::new(), |p| p.display().to_string())
        );
    }
    let _ = writeln!(
        rep,
        "\nmap: {} of {} expert placements differ from LPT; routed MiB per rank: map {:?} vs \
         LPT {:?}; above the fullest LPT rank: {:.1} MiB (slack {:?} MiB)",
        pb.moved,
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
    if cut.is_some() {
        ensure!(
            pb.excess_over_own_lpt() == 0,
            "a rank holds more than its LPT bytes"
        );
        let _ = writeln!(
            rep,
            "every rank holds exactly its LPT bytes: {}",
            pb.map == pb.lpt
        );
    }
    // No map without a predicted gain, unless a negative --min-cut-pct asks for one.
    let refused = cut.filter(|&(c, min)| c < min || (c <= 0.0 && min >= 0.0));
    if let (Some(p), None) = (&a.out, refused) {
        std::fs::write(p, map.to_text()).with_context(|| format!("{}", p.display()))?;
        let _ = writeln!(rep, "wrote {}", p.display());
    }
    print!("{rep}");
    if let Some(p) = &a.report {
        std::fs::write(p, &rep).with_context(|| format!("{}", p.display()))?;
    }
    if let Some((c, min)) = refused {
        bail!("no map written: held-out cut {c:.1} % does not reach --min-cut-pct {min}");
    }
    Ok(())
}
