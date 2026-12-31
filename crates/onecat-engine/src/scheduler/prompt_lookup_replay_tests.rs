// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — what prompt lookup should gain on saved answers: a CPU estimate, not a benchmark.
//
//   ONECAT_LOOKUP_REPLAY=<dir> cargo test -p onecat-engine --release -- --ignored --nocapture lookup_replay
//
// Every `*.json` in <dir> is one setup: a model's saved answers as token ids, step times for its machine, and, with a
// drafter, the drafter's logged rounds. The real scheduler decodes each group of 1, 2 and 4 chats twice, without and
// with lookup, on that price list (prompt_lookup_sim_tests.rs). `ONECAT_LOOKUP_REPLAY_CFG` = settings other than `on`.
//
//   { "model": "..", "k": 4, "multi": 3, "max_rows": 8, "not_ahead_us": 500,
//     "plain": [[chats, us], ..], "lookup": {"<chats>": [[rows, us], ..]}, "drafter": {"<chats>": [[rows, us], ..]},
//     "chats": [{"name": "..", "cls": "..", "prompt": [..], "answer": [..], "drafter": [[position, drafts, hits], ..]}] }

use std::collections::BTreeMap;

use onecat_models::{LookupCaps, SpecSolo, lookup_tiers};
use onecat_plan::PromptLookupConfig;
use serde::Deserialize;

use super::sim::{Chat, Outcome, Prices, run, scheduler};

type Table = Vec<(usize, f64)>;

#[derive(Deserialize)]
struct Saved {
    name: String,
    cls: String,
    prompt: Vec<i32>,
    answer: Vec<i32>,
    #[serde(default)]
    drafter: Vec<(usize, usize, usize)>,
}

#[derive(Deserialize)]
struct Setup {
    model: String,
    k: usize,
    #[serde(default)]
    multi: usize,
    max_rows: usize,
    not_ahead_us: f64,
    plain: Table,
    lookup: BTreeMap<String, Table>,
    drafter: BTreeMap<String, Table>,
    chats: Vec<Saved>,
}

/// Straight lines between the given points, and on from the last two; one point alone holds everywhere.
fn at(table: &Table, x: usize) -> f64 {
    if let [only] = table[..] {
        return only.1;
    }
    let i = table
        .iter()
        .position(|p| p.0 >= x)
        .unwrap_or(table.len() - 1);
    let (a, b) = (table[i.max(1) - 1], table[i.max(1)]);
    a.1 + (b.1 - a.1) * (x as f64 - a.0 as f64) / (b.0 - a.0) as f64
}

/// The table for `chats`, or the nearest one.
fn table(tables: &BTreeMap<String, Table>, chats: usize) -> Table {
    let near = |k: &&String| k.parse::<usize>().unwrap().abs_diff(chats);
    let key = tables.keys().min_by_key(near);
    key.map_or_else(|| vec![(1, 1.0), (2, 1.0)], |k| tables[k].clone())
}

impl Setup {
    fn prices(&self) -> Prices {
        let by_chats =
            |t: &BTreeMap<String, Table>| -> Vec<Table> { (0..=8).map(|c| table(t, c)).collect() };
        let (plain, lookup) = (self.plain.clone(), by_chats(&self.lookup));
        let drafter = by_chats(&self.drafter);
        Prices {
            plain: Box::new(move |chats| at(&plain, chats)),
            lookup: Box::new(move |chats, rows| at(&lookup[chats], rows)),
            drafter: Box::new(move |chats, rows| at(&drafter[chats], rows)),
            drafter_rows: self.max_rows,
            not_ahead: self.not_ahead_us,
        }
    }

    fn decode(&self, chats: &[Chat], cfg: Option<PromptLookupConfig>) -> Outcome {
        let caps = LookupCaps {
            own_rounds: true,
            drafter: self.k > 0,
            tiers: lookup_tiers(4, 7, self.max_rows),
            max_kv: usize::MAX,
            long_kv: Vec::new(),
        };
        let solo = (self.multi > 0).then_some(SpecSolo {
            lean: true,
            max_kv: 1 << 20,
            multi: self.multi,
        });
        let mut s = scheduler(chats.len(), self.k, cfg.map(|c| (c, caps))).with_spec_solo(solo);
        let out = run(&mut s, 1, chats, 0.0, &self.prices());
        for (i, c) in chats.iter().enumerate() {
            assert_eq!(out.tokens[&(i as u64 + 1)], c.answer);
        }
        out
    }
}

/// Groups of `n` different chats of `of`, every chat first in one of them (fewer than `n` chats: they repeat).
fn groups(of: &[&Saved], n: usize) -> Vec<Vec<Chat>> {
    let chat = |s: &Saved| Chat {
        prompt: s.prompt.clone(),
        answer: s.answer.clone(),
        drafter: s.drafter.iter().map(|&(p, w, a)| (p, (w, a))).collect(),
    };
    (0..of.len())
        .map(|i| (0..n).map(|j| chat(of[(i + j) % of.len()])).collect())
        .collect()
}

#[test]
#[ignore = "needs saved answers: ONECAT_LOOKUP_REPLAY=<dir>"]
fn lookup_replay() {
    let dir = std::env::var("ONECAT_LOOKUP_REPLAY").expect("ONECAT_LOOKUP_REPLAY=<dir>");
    let cfg = std::env::var("ONECAT_LOOKUP_REPLAY_CFG").unwrap_or("on".into());
    let cfg = PromptLookupConfig::parse(Some(&cfg)).unwrap();
    let verbose = std::env::var("ONECAT_LOOKUP_REPLAY_ALL").is_ok();
    let mut files: Vec<_> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    files.sort();
    let mut worst: f64 = 0.0;
    for f in files {
        let setup: Setup = serde_json::from_slice(&std::fs::read(f).unwrap()).unwrap();
        println!("\n### {}\n", setup.model);
        println!(
            "| Answers | Chats | Groups | tok/s off | tok/s on | Gain (pooled) | Worst group | Lookup rounds | Copied tokens \
             kept | Pauses |\n|---|---|---|---|---|---|---|---|---|---|"
        );
        let mut classes: BTreeMap<&str, Vec<&Saved>> = BTreeMap::new();
        for c in &setup.chats {
            classes.entry(&c.cls).or_default().push(c);
        }
        let copy = classes.iter().find(|c| c.0.starts_with("copy"));
        let prose = classes.iter().find(|c| c.0.starts_with("prose"));
        let mixed: Vec<&Saved> = match (copy, prose) {
            (Some((_, a)), Some((_, b))) => a.iter().zip(b).flat_map(|(a, b)| [*a, *b]).collect(),
            _ => Vec::new(),
        };
        let mut rows: Vec<(&str, &[&Saved])> = classes.iter().map(|(n, c)| (*n, &c[..])).collect();
        rows.push(("half copying, half prose", &mixed));
        for (name, of) in rows {
            for n in [1, 2, 4] {
                if of.is_empty() || (n == 1 && name.starts_with("half")) {
                    continue;
                }
                let (mut us, mut made, mut low) = ([0.0; 2], 0, f64::MAX);
                let (mut rounds, mut steps, mut kept, mut tried, mut pauses) = (0, 0, 0, 0, 0);
                let all = groups(of, n);
                for (i, g) in all.iter().enumerate() {
                    let (off, on) = (setup.decode(g, None), setup.decode(g, cfg));
                    assert_eq!(off.made, on.made);
                    let gain = off.us / on.us - 1.0;
                    if verbose {
                        println!(
                            "    {} x{n}: {:+.1} % {:?}",
                            of[i].name,
                            100.0 * gain,
                            on.lookup
                        );
                    }
                    low = low.min(gain);
                    us = [us[0] + off.us, us[1] + on.us];
                    made += on.made;
                    rounds += on.lookup.rounds;
                    steps += on.steps;
                    kept += on.lookup.accepted;
                    tried += on.lookup.proposed;
                    pauses += on.lookup.cooldowns;
                }
                let gain = us[0] / us[1] - 1.0;
                worst = worst.min(gain);
                println!(
                    "| {name} | {n} | {} | {:.1} | {:.1} | {:+.1} % | {:+.1} % | {:.0} % | {:.0} % | {pauses} |",
                    all.len(),
                    made as f64 / us[0] * 1e6,
                    made as f64 / us[1] * 1e6,
                    100.0 * gain,
                    100.0 * low,
                    100.0 * rounds as f64 / steps as f64,
                    100.0 * kept as f64 / tried.max(1) as f64,
                );
            }
        }
    }
    println!("\nworst class: {:+.2} %", 100.0 * worst);
    assert!(worst > -0.02, "a class loses more than 2 %");
}
