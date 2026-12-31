// SPDX-License-Identifier: Apache-2.0
// 1CatRT — `dsv41_ep_place --objective barrier` (#90): options, held-out scores and the final fit.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::str::FromStr;

use anyhow::{Context, Result, bail, ensure};
use onecat_exl3::ep_balance::{
    BalanceConfig, ExpertBits, LayerInput, RowEval, balance_layer, evaluate_rows, gate_cosine,
    prompt_folds,
};
use onecat_exl3::ep_opt::par_layers;
use onecat_exl3::plan::expert_linears;
use onecat_exl3::route_log::LayerRoutes;
use onecat_exl3::st::{ShardedSafetensors, StDtype};

use super::{Args, filter};

/// Options of `--objective barrier`.
pub struct Barrier {
    pub cfg: BalanceConfig,
    pub folds: usize,
    pub same_text: Vec<(usize, usize)>,
    pub min_cut_pct: f64,
}

impl Barrier {
    /// `one` returns the last value given for an option.
    pub fn parse(one: &dyn Fn(&str) -> Option<String>) -> Result<Self> {
        fn get<T: FromStr>(v: Option<String>, k: &str, d: T) -> Result<T>
        where
            T::Err: std::error::Error + Send + Sync + 'static,
        {
            v.map_or(Ok(d), |v| v.parse().with_context(|| format!("--{k} {v}")))
        }
        let d = BalanceConfig::default();
        let gate_prior = get(one("gate-prior"), "gate-prior", d.gate_prior)?;
        ensure!(
            (0.0..=1.0).contains(&gate_prior),
            "--gate-prior must be within 0..1"
        );
        let same_text = one("same-text")
            .unwrap_or_default()
            .split(',')
            .filter(|x| !x.is_empty())
            .map(|x| {
                let (a, b) = x.split_once('-').unwrap_or((x, x));
                Ok((a.parse()?, b.parse()?))
            })
            .collect::<Result<_>>()
            .context("--same-text")?;
        Ok(Self {
            folds: get(one("folds"), "folds", 8)?,
            min_cut_pct: get(one("min-cut-pct"), "min-cut-pct", 0.0)?,
            same_text,
            cfg: BalanceConfig {
                gate_prior,
                restarts: get(one("restarts"), "restarts", d.restarts)?,
                max_passes: get(one("passes"), "passes", d.max_passes)?,
                seed: get(one("seed"), "seed", d.seed)?,
                ..d
            },
        })
    }
}

/// Router gate of a layer as f32, `None` when the checkpoint has none under the known name.
fn read_gate(st: &ShardedSafetensors, layer: usize, experts: usize) -> Result<Option<Vec<f32>>> {
    let name = format!("layers.{layer}.ffn.gate.weight");
    let Some(t) = st.get(&name) else {
        return Ok(None);
    };
    ensure!(
        t.shape.len() == 2 && t.shape[0] == experts,
        "{name} is {:?}, expected [{experts}, hidden]",
        t.shape
    );
    let b = st.read_vec(&name)?;
    Ok(Some(match t.dtype {
        StDtype::Bf16 => b
            .chunks_exact(2)
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
            .collect(),
        StDtype::F32 => b
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
        d => bail!("{name}: dtype {d:?}, expected BF16 or F32"),
    }))
}

/// `--objective barrier`: cross-validated scores, then the fit on every prompt. Returns the
/// owners and the smallest held-out cut in percent over the row counts and cost models.
pub fn fit_barrier(
    a: &Args,
    b: &Barrier,
    st: &ShardedSafetensors,
    lins: &BTreeMap<String, onecat_exl3::exl3::Exl3Linear>,
    routes: &[LayerRoutes],
    (bytes, lpt): (&[Vec<u64>], &[Vec<usize>]),
    rep: &mut String,
) -> Result<(Vec<Vec<usize>>, f64)> {
    let mut bits = Vec::new();
    let mut cos = Vec::new();
    for l in 0..a.layers {
        let mut x = ExpertBits::default();
        for e in 0..a.experts {
            let [w1, w2, w3] = expert_linears(lins, l, e)?;
            x.k13.push(0.5 * (w1.k_x2 + w3.k_x2) as f64);
            x.k2.push(w2.k_x2 as f64);
        }
        bits.push(x);
        cos.push(match read_gate(st, l, a.experts)? {
            Some(g) if b.cfg.gate_prior > 0.0 => Some(gate_cosine(&g, a.experts)?),
            _ => None,
        });
    }
    let base = a.skip_prompts;
    let prompts = routes
        .iter()
        .filter_map(|r| r.seg.last())
        .max()
        .map_or(0, |&s| (s + 1 - base) as usize);
    let fold = prompt_folds(prompts, &b.same_text, b.folds, b.cfg.seed)?;
    let fit = |l: usize, train: &LayerRoutes| {
        let x = LayerInput {
            tp: a.tp,
            bytes: &bytes[l],
            init: &lpt[l],
            bits: &bits[l],
            cos: cos[l].as_deref(),
        };
        balance_layer(train, x, &b.cfg)
    };
    let rows: Vec<usize> = b.cfg.mix.iter().map(|m| m.0).collect();
    // One job per (fold, layer): [LPT, fitted without the fold] per row count, on the fold.
    let scores = par_layers(b.folds * a.layers, a.threads, |job| {
        let (f, l) = (job / a.layers, job % a.layers);
        let held = |s: u32| fold[(s - base) as usize] == f;
        let own = fit(l, &filter(&routes[l], |s| !held(s)));
        let test = filter(&routes[l], held);
        rows.iter()
            .map(|&r| [&lpt[l], &own].map(|o| evaluate_rows(&test, o, a.tp, &bits[l], r)))
            .collect::<Vec<_>>()
    });
    let _ = writeln!(
        rep,
        "\n## Barrier objective, tp {}: held-out prompts ({} folds over {prompts} prompts, same text {:?}, \
         {} restarts, gate prior {}, {} of {} layers with a router gate)\n\
         Predicted routed GEMV wait = busiest rank - mean rank, summed over layers. Two cost fits \
         (smooth / floor), see ep_balance::GemvModel.\n\
         rows windows  LPT wait us      map wait us      wait cut %      busiest rank us (LPT -> map)          excess experts",
        a.tp,
        b.folds,
        b.same_text,
        b.cfg.restarts,
        b.cfg.gate_prior,
        cos.iter().flatten().count(),
        a.layers,
    );
    let mut worst = f64::INFINITY;
    for (i, r) in rows.iter().enumerate() {
        let mut sum = [RowEval::default(); 2];
        for s in &scores {
            sum[0].merge(&s[i][0]);
            sum[1].merge(&s[i][1]);
        }
        if sum[0].windows == 0 {
            let _ = writeln!(rep, "{r:>4} no decode window of this size in the log");
            continue;
        }
        // Means over layers -> sums over layers.
        let n = a.layers as f64;
        let [p, q] = sum;
        let cut = |m: usize| 100.0 * (1.0 - q.wait_us[m] / p.wait_us[m].max(1e-9));
        worst = worst.min(cut(0)).min(cut(1));
        let _ = writeln!(
            rep,
            "{r:>4} {:>7}  {:>6.0} / {:<6.0}  {:>6.0} / {:<6.0}  {:>5.1} / {:<5.1}  {:>6.0} -> {:<6.0} / {:>6.0} -> {:<6.0}  {:.3} -> {:.3}",
            p.windows / a.layers,
            n * p.wait_us[0],
            n * p.wait_us[1],
            n * q.wait_us[0],
            n * q.wait_us[1],
            cut(0),
            cut(1),
            n * p.busiest_us[0],
            n * q.busiest_us[0],
            n * p.busiest_us[1],
            n * q.busiest_us[1],
            p.excess_slots,
            q.excess_slots
        );
    }
    ensure!(worst.is_finite(), "the log has no decode step to score");
    let _ = writeln!(rep, "smallest held-out cut: {worst:.1} %");
    Ok((
        par_layers(a.layers, a.threads, |l| fit(l, &routes[l])),
        worst,
    ))
}
