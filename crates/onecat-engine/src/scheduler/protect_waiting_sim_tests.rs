// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29 — simulation of `ONECAT_PREFIX_PROTECT_WAITING` (protect_waiting.rs) on multi-turn traces.
//
// The real ContinuousScheduler (DSV41, prefix reuse with state snapshots, 32 snapshot slots, solo drafting with
// the DSpark drafter resident on its fixed reserve) runs multi-turn chats on a fake clock. Nothing here is
// MEASURED; the clock advances by a time model from earlier lab numbers: reading 803 tok/s (MEASURED F5T, FP16
// sums, up to 261K), plain decode 15.6 + 4.4 b ms per step of b rows (MEASURED 50 tok/s one row, 133 five),
// drafting alone 96.6 tok/s at 16K and 82.7 at 94K of context (MEASURED W27 L27A, n = 1; linear, flat outside).
// Target (coordinator 22:4xZ): three chats of up to 250K, fixed drafter reserve, pool ~950,000 tokens
// (`W29_SIM_POOL` blocks, default 59,375 = 950,000 / 16, COMPUTED by the coordinator), with sub-agents.
// Reported per trace and switch: returning turns, turns that read the whole chat again (cached under 1 % of the
// history), partial misses, tokens read again, longest wait in the queue, wall time.
//
// Run: cargo test -p onecat-engine protect_waiting_sim -- --ignored --nocapture
// (W29_SIM_ONLY=<trace prefix>; W29_SIM_CONC=<rows> (default 5); W29_SIM_OUT=<file> also writes the table.)

use std::collections::VecDeque;

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_plan::ModelFamily;
use tokio::sync::mpsc;

use super::super::spec_solo_tests::{dummy_tokenizer, lean, req};
use super::super::{ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, ScheduledWork};
use crate::request::TokenOutput;

const K: usize = 4;
const EOS: i32 = 127;
const MAX_CTX: usize = 262_144;
const READ_TPS: f64 = 803.0;
const IDLE_TICK_S: f64 = 0.25;
const SNAPSHOT_SLOTS: usize = 32;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().unwrap())
}

fn sched(protect: bool) -> ContinuousScheduler {
    let conc = env_usize("W29_SIM_CONC", 5);
    let gdn = conc + 2 + conc * (K + 1);
    let kv = PagedKvPool::new(env_usize("W29_SIM_POOL", 59_375), 16, true);
    ContinuousScheduler::new(kv, gdn, conc, 4_096, MAX_CTX, true, K, 1, vec![EOS])
        .with_model_family(ModelFamily::DeepseekV41)
        .with_spec_dynamic(false)
        .with_hybrid_prefix_cache(gdn as i32, SNAPSHOT_SLOTS)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_spec_solo(lean(MAX_CTX))
        .with_protect_waiting(protect)
}

fn draft_tok_s(depth: usize) -> f64 {
    let (d0, r0, d1, r1) = (16_384.0, 96.55, 94_208.0, 82.65);
    let d = (depth as f64).clamp(d0, d1);
    r0 + (r1 - r0) * (d - d0) / (d1 - d0)
}

fn decode_step_s(rows: usize) -> f64 {
    (15.6 + 4.4 * rows as f64) / 1_000.0
}

fn chat_tokens(chat: u64, from: usize, n: usize) -> Vec<i32> {
    (from..from + n)
        .map(|i| ((chat as usize * 37 + i * 7 + i / 89) % 100) as i32 + 1)
        .collect()
}

/// A chat: when it starts, then per turn (tokens added to the prompt, answer tokens, seconds until the next).
#[derive(Clone, Debug)]
struct ChatPlan {
    start_s: f64,
    turns: Vec<(usize, usize, f64)>,
}

#[derive(Default, Debug)]
struct Res {
    returning: usize,
    whole: usize,
    partial: usize,
    reread: usize,
    history: usize,
    max_wait_s: f64,
    wall_s: f64,
}

struct Live {
    chat: usize,
    turn: usize,
    rx: mpsc::UnboundedReceiver<TokenOutput>,
    out: Vec<i32>,
    cached: usize,
    history: usize,
    id: u64,
    sent_s: f64,
    admitted_s: Option<f64>,
    /// Diagnosis (W29_SIM_TURNS): history blocks resident at send, lowest seen while waiting.
    resident: (usize, usize),
}

fn resident_blocks(s: &ContinuousScheduler, prompt: &[i32]) -> usize {
    s.peek_resident_hashes(prompt, &[], 0).len()
}

fn run(protect: bool, plans: &[ChatPlan]) -> Res {
    let tok = dummy_tokenizer();
    let mut s = sched(protect);
    let mut t = 0.0f64;
    let mut r = Res::default();
    let mut hist: Vec<Vec<i32>> = vec![Vec::new(); plans.len()];
    let mut next_turn = vec![0usize; plans.len()];
    let mut prev_prompt = vec![0usize; plans.len()];
    let mut ready_at: Vec<f64> = plans.iter().map(|p| p.start_s).collect();
    let mut live: Vec<Live> = Vec::new();
    let mut next_id = 1u64;
    let diag = std::env::var_os("W29_SIM_TURNS").is_some();
    let mut next_probe = 0.0f64;
    loop {
        let mut due: VecDeque<usize> = (0..plans.len())
            .filter(|&c| {
                next_turn[c] < plans[c].turns.len()
                    && ready_at[c] <= t
                    && !live.iter().any(|l| l.chat == c)
            })
            .collect();
        while let Some(c) = due.pop_front() {
            let (add, out, _) = plans[c].turns[next_turn[c]];
            let history = prev_prompt[c];
            prev_prompt[c] = hist[c].len() + add;
            let new = chat_tokens(c as u64 + 1, 1_000_000 * next_turn[c] + hist[c].len(), add);
            hist[c].extend(new);
            let (mut q, rx) = req(next_id, 0, out);
            q.prompt_tokens = hist[c].clone();
            let at_send = if diag {
                resident_blocks(&s, &q.prompt_tokens)
            } else {
                0
            };
            s.enqueue(q);
            live.push(Live {
                chat: c,
                turn: next_turn[c],
                rx,
                out: Vec::new(),
                cached: 0,
                history,
                id: next_id,
                sent_s: t,
                admitted_s: None,
                resident: (at_send, at_send),
            });
            next_id += 1;
        }
        if live.is_empty() && (0..plans.len()).all(|c| next_turn[c] >= plans[c].turns.len()) {
            break;
        }
        match s.schedule_next() {
            Some(ScheduledWork::Standard(st)) => {
                let rows = st.seqs.len();
                let dt = if st.input.is_pure_decode {
                    decode_step_s(rows)
                } else {
                    (st.input.num_tokens as f64 / READ_TPS).max(decode_step_s(rows))
                };
                s.commit_step(&st, &vec![10; rows], &tok);
                t += dt;
            }
            Some(ScheduledWork::MtpRound(m)) => {
                let b = m.seq_ids.len();
                let depth = s
                    .running
                    .iter()
                    .find(|x| Some(&x.req.id) == m.seq_ids.first())
                    .map_or(0, |x| x.kv_len);
                s.commit_mtp_round(&m, &vec![20; b * K], &vec![20; b * (K + 1)], Some(b), &tok);
                t += (K + 1) as f64 / draft_tok_s(depth);
            }
            None => {
                let next = (0..plans.len())
                    .filter(|&c| {
                        next_turn[c] < plans[c].turns.len() && !live.iter().any(|l| l.chat == c)
                    })
                    .map(|c| ready_at[c])
                    .fold(f64::INFINITY, f64::min);
                t = (t + IDLE_TICK_S).min(next.max(t + 0.001));
            }
        }
        let probe = diag && t >= next_probe;
        if probe {
            next_probe = t + 10.0;
        }
        for l in live.iter_mut().filter(|l| l.admitted_s.is_none()) {
            if s.running.iter().any(|x| x.req.id == l.id) {
                l.admitted_s = Some(t);
            } else if probe && let Some(w) = s.waiting.iter().find(|w| w.req.id == l.id) {
                let n = resident_blocks(&s, &w.req.prompt_tokens);
                l.resident.1 = l.resident.1.min(n);
            }
        }
        let mut i = 0;
        while i < live.len() {
            let mut fin = false;
            while let Ok(o) = live[i].rx.try_recv() {
                live[i].cached = live[i].cached.max(o.cached_tokens);
                if o.token_id >= 0 {
                    live[i].out.push(o.token_id);
                }
                fin |= o.finish_reason.is_some();
            }
            if !fin {
                i += 1;
                continue;
            }
            let l = live.swap_remove(i);
            let c = l.chat;
            let expect = (l.history.saturating_sub(1) / 16) * 16;
            if expect > 0 {
                r.returning += 1;
                r.history += expect;
                let miss = expect.saturating_sub(l.cached);
                r.reread += miss;
                if l.cached * 100 < expect {
                    r.whole += 1;
                } else if miss > 4_096 {
                    r.partial += 1;
                }
                if std::env::var_os("W29_SIM_TURNS").is_some() && miss > 4_096 {
                    eprintln!(
                        "turn t={t:.0} chat {c} #{} waited {:.0} s history {} cached {} \
                         resident at send {} lowest while waiting {} (blocks) \
                         now unused {} evictable {} running {} waiting {}",
                        l.turn,
                        l.admitted_s.map_or(-1.0, |a| a - l.sent_s),
                        l.history,
                        l.cached,
                        l.resident.0,
                        l.resident.1,
                        s.kv_pool.free_blocks() - s.kv_pool.radix_evictable_blocks(),
                        s.kv_pool.radix_evictable_blocks(),
                        s.running.len(),
                        s.waiting.len()
                    );
                }
            }
            r.max_wait_s = r.max_wait_s.max(l.admitted_s.map_or(0.0, |a| a - l.sent_s));
            hist[c].extend(l.out);
            next_turn[c] = l.turn + 1;
            ready_at[c] = t + plans[c].turns[l.turn].2;
        }
        assert!(t < 86_400.0 * 2.0, "the trace did not end");
    }
    r.wall_s = t;
    r
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * (self.next() % 10_000) as f64 / 10_000.0
    }
}

/// A big chat: `first` tokens, then `turns` more of `add` each (answers of `out`), gaps in `gap`.
fn big(
    rng: &mut Rng,
    start_s: f64,
    first: usize,
    turns: usize,
    add: usize,
    out: usize,
    gap: (f64, f64),
) -> ChatPlan {
    let mut v = vec![(first, out, rng.range(gap.0, gap.1))];
    v.extend((0..turns).map(|_| (add, out, rng.range(gap.0, gap.1))));
    ChatPlan { start_s, turns: v }
}

/// Sub-agents: `n` of them, one every `every` s from `from` (`burst` at a time), `len` tokens, `turns` turns.
fn subs(
    rng: &mut Rng,
    from: f64,
    every: f64,
    n: usize,
    burst: usize,
    len: usize,
    turns: usize,
) -> Vec<ChatPlan> {
    (0..n)
        .map(|i| {
            let start_s = from + (i / burst) as f64 * every + rng.range(0.0, 5.0);
            let mut v = vec![(len, 300, rng.range(3.0, 10.0))];
            v.extend((1..turns).map(|_| (1_500, 300, rng.range(3.0, 10.0))));
            ChatPlan { start_s, turns: v }
        })
        .collect()
}

fn traces() -> Vec<(&'static str, Vec<ChatPlan>)> {
    let mut rng = Rng(29);
    let mut out = Vec::new();
    // T1: three chats from 200K to ~250K (12 turns of +4K), 20-60 s apart: the target alone.
    let t1: Vec<ChatPlan> = (0..3)
        .map(|c| {
            big(
                &mut rng,
                c as f64 * 30.0,
                200_000,
                12,
                4_000,
                400,
                (20.0, 60.0),
            )
        })
        .collect();
    out.push(("T1 three chats 200K-250K", t1.clone()));
    // T2: the same three plus a sub-agent every 2 min (20K, 4 turns), 16 of them.
    let mut t2 = t1.clone();
    t2.extend(subs(&mut rng, 600.0, 120.0, 16, 1, 20_000, 4));
    out.push(("T2 three chats + a sub-agent every 2 min", t2));
    // T3: the three plus bursts of 4 sub-agents (30K, 6 turns) every 5 min, 16 in all.
    let mut t3 = t1.clone();
    t3.extend(subs(&mut rng, 600.0, 300.0, 16, 4, 30_000, 6));
    out.push(("T3 three chats + 4 sub-agents at once every 5 min", t3));
    // T4: one main chat 250K, two 100K chats, a sub-agent every minute (20K, 4 turns), 30 of them.
    let mut t4 = vec![
        big(&mut rng, 0.0, 230_000, 10, 2_000, 400, (15.0, 40.0)),
        big(&mut rng, 20.0, 80_000, 10, 2_000, 400, (30.0, 90.0)),
        big(&mut rng, 40.0, 80_000, 10, 2_000, 400, (30.0, 90.0)),
    ];
    t4.extend(subs(&mut rng, 300.0, 60.0, 30, 1, 20_000, 4));
    out.push(("T4 main 250K + two 100K + a sub-agent every minute", t4));
    // T5, the card test in ~6 min (W29_SIM_CONC=3, W29_SIM_POOL 9,000-11,250 blocks = 144K-180K tokens): three
    // chats of 32K; a first burst of 4 sub-agents (12K, 2 turns) leaves idle history; the chats come back at
    // ~235 s while a second burst (8K, 3 turns) holds the rows. Off: the chats' history is the oldest and goes;
    // on: the idle sub-agents' goes.
    let mut t5: Vec<ChatPlan> = (0..3)
        .map(|c| ChatPlan {
            start_s: c as f64 * 2.0,
            turns: vec![(32_000, 256, 105.0), (1_000, 256, 30.0), (1_000, 256, 0.0)],
        })
        .collect();
    let burst = |at: f64, len: usize, turns: usize| ChatPlan {
        start_s: at,
        turns: (0..turns)
            .map(|t| (if t == 0 { len } else { 1_500 }, 300, 3.0))
            .collect(),
    };
    t5.extend((0..4).map(|i| burst(130.0 + i as f64, 12_000, 2)));
    t5.extend((0..4).map(|i| burst(230.0 + i as f64, 8_000, 3)));
    out.push((
        "T5 card test: three 32K chats + two bursts of 4 sub-agents",
        t5,
    ));
    out
}

#[test]
#[ignore = "simulation (minutes); run by hand"]
fn protect_waiting_sim() {
    let only = std::env::var("W29_SIM_ONLY").ok();
    let mut lines = vec![format!(
        "| trace | switch | returning turns | whole chat read again | partial (> 4,096) | tokens read again | longest wait | wall |\n|---|---|---|---|---|---|---|---|"
    )];
    for (name, plans) in traces() {
        if only.as_ref().is_some_and(|o| !name.starts_with(o.as_str())) {
            continue;
        }
        for protect in [false, true] {
            let r = run(protect, &plans);
            let line = format!(
                "| {name} | {} | {} | {} | {} | {} ({:.2} %) | {:.0} s | {:.0} s |",
                if protect { "on" } else { "off" },
                r.returning,
                r.whole,
                r.partial,
                r.reread,
                100.0 * r.reread as f64 / r.history.max(1) as f64,
                r.max_wait_s,
                r.wall_s
            );
            eprintln!("{line}");
            lines.push(line);
        }
    }
    let table = lines.join("\n");
    eprintln!("{table}");
    if let Ok(p) = std::env::var("W29_SIM_OUT") {
        std::fs::write(p, table + "\n").unwrap();
    }
}
