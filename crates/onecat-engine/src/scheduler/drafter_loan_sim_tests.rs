// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — policy simulation of the drafter loan on multi-turn traces (CP-73 item F-i).
//
// The real ContinuousScheduler (DSV41, prefix reuse with state snapshots, solo drafting) runs multi-turn chats on a
// fake clock. Nothing here is MEASURED: the clock advances by a time model built from earlier lab numbers:
//   reading 803 tok/s (MEASURED F5T, FP16 sums, up to 261K), plain decode one row 50 tok/s and five rows 133 tok/s
//   (MEASURED; linear in between: 15.6 + 4.4 b ms per step), drafting alone 96.6 tok/s at 16K and 82.7 tok/s at 94K
//   of context (MEASURED W27 L27A, mean of code and prose, n = 1; linear in between, flat outside),
//   hand-over pauses: to the pool 0.11 s, to the drafter 0.40 s (MEASURED one-card VMM probe), plus the block moves
//   at 27,200 B per block per card at 200 GB/s (THEORETICAL).
// Arms:
//   loan     W29 loan, pool 81,812 blocks, 36,756 lent (LAB-UNIT2 L0 prediction, INFERRED), keep as given, or
//            `auto` (ski rental, scheduler/drafter_loan.rs);
//   fixed    the fixed reserve: pool 48,224 blocks (81,812 minus 871 MiB of drafter at 617 tokens per MiB,
//            INFERRED), the drafter always resident;
//   none     no drafter: the whole pool, never drafting (re-read floor).
// Reported per trace and arm: share of solo decode time spent drafting, take-backs, lend-backs, tokens re-read
// (the part of a turn's previous prompt that was not cached when the chat came back; answers are not cached by
// this scheduler in any arm), turns refused, wall time. Re-reads beyond the "no drafter" arm are the drafter's.
//
// Run: cargo test -p onecat-engine --offline drafter_loan_sim -- --ignored --nocapture
// (W29_SIM_OUT=<file> also writes the table there; W29_SIM_ONLY=<trace prefix> runs some traces only;
// W29_SIM_KEEPS=1800,300,auto sets the loan arms. The trace-C fix, ONECAT_PREFIX_PROTECT_WAITING, is its own
// branch optb/w29-protect-waiting.)

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use onecat_kv::{PagedKvPool, PoolLoanState, SparseCheckpointPolicy};
use onecat_models::{AgreedLoan, LoanKeep, LoanTo};
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::spec_solo_tests::{dummy_tokenizer, lean, req};
use super::{ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, ScheduledWork};
use crate::request::TokenOutput;

const K: usize = 4;
const EOS: i32 = 127;
const CONC: usize = 5;
const POOL: usize = 81_812;
const LENT: usize = 36_756;
const FIXED_POOL: usize = 48_224;
const MAX_CTX: usize = 1_048_576;
const READ_TPS: f64 = 803.0;
const TAKE_BACK_S: f64 = 0.11;
const LEND_BACK_S: f64 = 0.40;
const MOVE_BPS: f64 = 200e9;
const BLOCK_BYTES: f64 = 27_200.0;
const IDLE_TICK_S: f64 = 0.25;
/// Prefix snapshot slots as in the lab setups (`ONECAT_PREFIX_SNAPSHOT_SLOTS=32`).
const SNAPSHOT_SLOTS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Loan(u64),
    Auto,
    Fixed,
    None,
    /// No drafter on a pool of this many blocks (diagnostics).
    Plain(usize),
}

impl Arm {
    fn name(self) -> String {
        match self {
            Arm::Loan(k) => format!("loan keep {k} s"),
            Arm::Auto => "loan auto".into(),
            Arm::Fixed => "fixed reserve".into(),
            Arm::None => "no drafter".into(),
            Arm::Plain(b) => format!("no drafter, {b} blocks"),
        }
    }
}

/// One chat: its turns, each `(add, out, gap_s)`: `add` new tokens appended to the history, `out` tokens answered,
/// then `gap_s` seconds of thinking or tool time before the next turn.
#[derive(Clone, Debug)]
struct ChatPlan {
    start_s: f64,
    turns: Vec<(usize, usize, f64)>,
}

fn sched(arm: Arm) -> ContinuousScheduler {
    let gdn = CONC + 2 + CONC * (K + 1);
    let (blocks, plain) = match arm {
        Arm::Fixed => (FIXED_POOL, false),
        Arm::Plain(b) => (b, true),
        Arm::None => (POOL, true),
        Arm::Loan(_) | Arm::Auto => (POOL, false),
    };
    let kv = PagedKvPool::new(blocks, 16, true);
    let k = if plain { 0 } else { K };
    let slots = std::env::var("W29_SIM_SLOTS").map_or(SNAPSHOT_SLOTS, |v| v.parse().unwrap());
    let s = ContinuousScheduler::new(kv, gdn, CONC, 4_096, MAX_CTX, true, k, 1, vec![EOS])
        .with_model_family(ModelFamily::DeepseekV41)
        .with_spec_dynamic(false)
        .with_hybrid_prefix_cache(gdn as i32, slots)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
        )
        .with_spec_solo(if plain { None } else { lean(MAX_CTX) });
    let loan = match arm {
        Arm::Loan(k) => Some(AgreedLoan {
            lo: POOL - LENT,
            keep: LoanKeep::Secs(k),
            epoch: 0,
            to: LoanTo::Drafter,
        }),
        Arm::Auto => Some(AgreedLoan {
            lo: POOL - LENT,
            keep: LoanKeep::Auto { fallback_s: 300 },
            epoch: 0,
            to: LoanTo::Drafter,
        }),
        _ => None,
    };
    s.with_drafter_loan(loan).unwrap()
}

fn chat_tokens(chat: u64, from: usize, n: usize) -> Vec<i32> {
    (from..from + n)
        .map(|i| ((chat as usize * 37 + i * 7 + i / 89) % 100) as i32 + 1)
        .collect()
}

#[derive(Default, Debug, Clone)]
struct Res {
    solo_plain_s: f64,
    solo_draft_s: f64,
    solo_plain_tok: usize,
    solo_draft_tok: usize,
    take_backs: u64,
    lend_backs: u64,
    moved_blocks: usize,
    pause_s: f64,
    reread: usize,
    history: usize,
    turns: usize,
    refused: usize,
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
    /// (admitted at, resident blocks of its prompt at the last look while it waited)
    admitted_s: Option<f64>,
    resident_waiting: usize,
}

fn decode_step_s(rows: usize) -> f64 {
    (15.6 + 4.4 * rows as f64) / 1_000.0
}

fn run(arm: Arm, plans: &[ChatPlan]) -> Res {
    let tok: Tokenizer = dummy_tokenizer();
    let mut s = sched(arm);
    let t0 = Instant::now();
    let mut t = 0.0f64;
    let at = |t: f64| t0 + Duration::from_secs_f64(t);
    let mut r = Res::default();
    // Per chat: its token history, the next turn index, when it may send it.
    let mut hist: Vec<Vec<i32>> = vec![Vec::new(); plans.len()];
    let mut next_turn = vec![0usize; plans.len()];
    let mut prev_prompt = vec![0usize; plans.len()];
    let mut ready_at: Vec<f64> = plans.iter().map(|p| p.start_s).collect();
    let mut live: Vec<Live> = Vec::new();
    let mut next_id = 1u64;
    let mut pending: VecDeque<usize> = VecDeque::new();
    let mut passes = 0u64;
    loop {
        // Chats whose next turn is due send it.
        for c in 0..plans.len() {
            if next_turn[c] < plans[c].turns.len()
                && ready_at[c] <= t
                && !live.iter().any(|l| l.chat == c)
                && !pending.contains(&c)
            {
                pending.push_back(c);
            }
        }
        while let Some(c) = pending.pop_front() {
            let (add, out, _) = plans[c].turns[next_turn[c]];
            // What a full cache gives back: the previous prompt (answers are not cached in this scheduler).
            let history = prev_prompt[c];
            prev_prompt[c] = hist[c].len() + add;
            let new = chat_tokens(c as u64 + 1, 1_000_000 * next_turn[c] + hist[c].len(), add);
            hist[c].extend(new);
            let (mut q, rx) = req(next_id, 0, out);
            q.prompt_tokens = hist[c].clone();
            if std::env::var_os("W29_SIM_TURNS").is_some() && history > 0 {
                let res = s.peek_resident_hashes(&q.prompt_tokens, &[], 0);
                let marks: Vec<usize> = s.hybrid_cache.as_ref().map_or(Vec::new(), |hc| {
                    (1..=res.len())
                        .filter(|&m| hc.contains(res[m - 1]))
                        .collect()
                });
                eprintln!(
                    "send t={t:.0} chat {c} #{} prompt {} resident {} blocks, restore points at blocks {marks:?}",
                    next_turn[c],
                    q.prompt_tokens.len(),
                    res.len()
                );
            }
            next_id += 1;
            s.enqueue(q);
            live.push(Live {
                chat: c,
                turn: next_turn[c],
                rx,
                out: Vec::new(),
                cached: 0,
                history,
                id: next_id - 1,
                sent_s: t,
                admitted_s: None,
                resident_waiting: usize::MAX,
            });
        }
        if live.is_empty() && (0..plans.len()).all(|c| next_turn[c] >= plans[c].turns.len()) {
            break;
        }
        // The safe point: a due hand-over runs first (its pause on the clock).
        if s.drafter_loan_due(at(t))
            && let Some((epoch, to, moves)) = s.drafter_loan_begin().unwrap()
        {
            t += match to {
                LoanTo::Pool => TAKE_BACK_S,
                LoanTo::Drafter => LEND_BACK_S + moves.len() as f64 * BLOCK_BYTES / MOVE_BPS,
            };
            r.pause_s += match to {
                LoanTo::Pool => TAKE_BACK_S,
                LoanTo::Drafter => LEND_BACK_S,
            };
            r.moved_blocks += moves.len();
            s.drafter_loan_done(epoch, to, at(t)).unwrap();
        }
        let solo = s.running.len() == 1 && s.waiting.is_empty();
        match s.schedule_next() {
            Some(ScheduledWork::Standard(st)) => {
                let rows = st.seqs.len();
                let dt = if st.input.is_pure_decode {
                    decode_step_s(rows)
                } else {
                    (st.input.num_tokens as f64 / READ_TPS).max(decode_step_s(rows))
                };
                if st.input.is_pure_decode && solo && rows == 1 {
                    r.solo_plain_s += dt;
                    r.solo_plain_tok += 1;
                }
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
                let dt = (K + 1) as f64 / super::drafter_loan::loan_auto_draft_tok_s(depth);
                if solo && b == 1 {
                    r.solo_draft_s += dt;
                    r.solo_draft_tok += K + 1;
                }
                t += dt;
            }
            None => {
                // Idle: tick to the next due turn (the engine's loan point runs while idle too).
                let next = (0..plans.len())
                    .filter(|&c| {
                        next_turn[c] < plans[c].turns.len() && !live.iter().any(|l| l.chat == c)
                    })
                    .map(|c| ready_at[c])
                    .fold(f64::INFINITY, f64::min);
                t = (t + IDLE_TICK_S).min(next.max(t + 0.001));
            }
        }
        passes += 1;
        if std::env::var_os("W29_SIM_TURNS").is_some() {
            for l in live.iter_mut().filter(|l| l.admitted_s.is_none()) {
                if s.running.iter().any(|x| x.req.id == l.id) {
                    l.admitted_s = Some(t);
                } else if passes.is_multiple_of(50) {
                    let w = s.waiting.iter().find(|w| w.req.id == l.id);
                    if let Some(w) = w {
                        l.resident_waiting =
                            s.peek_resident_hashes(&w.req.prompt_tokens, &[], 0).len();
                    }
                }
            }
        }
        if matches!(arm, Arm::Loan(_) | Arm::Auto)
            && passes.is_multiple_of(256)
            && s.kv_pool.loan_state() == Some(PoolLoanState::Drafter)
        {
            assert_eq!(
                s.kv_pool.loan_tail_usage(),
                (0, 0),
                "lent id in use while lent"
            );
        }
        // Collect outputs; a finished turn schedules the chat's next one.
        let mut i = 0;
        while i < live.len() {
            let mut fin = false;
            let mut refused = false;
            while let Ok(o) = live[i].rx.try_recv() {
                live[i].cached = live[i].cached.max(o.cached_tokens);
                if o.token_id >= 0 {
                    live[i].out.push(o.token_id);
                }
                if let Some(f) = o.finish_reason {
                    fin = true;
                    refused = live[i].out.is_empty()
                        && !matches!(f, crate::request::FinishReason::Length);
                }
            }
            if fin {
                let l = live.swap_remove(i);
                let c = l.chat;
                r.turns += 1;
                if refused {
                    r.refused += 1;
                    // The chat ends: its next turns are dropped.
                    next_turn[c] = plans[c].turns.len();
                    continue;
                }
                // History before this turn, block-rounded (a match stops one token short of the prompt).
                let expect = (l.history.saturating_sub(1) / 16) * 16;
                r.history += expect;
                let miss = expect.saturating_sub(l.cached);
                r.reread += miss;
                if std::env::var_os("W29_SIM_TURNS").is_some() {
                    eprintln!(
                        "turn t={t:.0} chat {c} #{} waited {:.0} s (resident while waiting {}) history {} cached {} miss {miss} \
                         unused {} cached-evictable {} running {}",
                        l.turn,
                        l.admitted_s.map_or(-1.0, |a| a - l.sent_s),
                        l.resident_waiting,
                        l.history,
                        l.cached,
                        s.kv_pool.free_blocks() - s.kv_pool.radix_evictable_blocks(),
                        s.kv_pool.radix_evictable_blocks(),
                        s.running.len()
                    );
                }
                hist[c].extend(l.out);
                next_turn[c] = l.turn + 1;
                ready_at[c] = t + plans[c].turns[l.turn].2;
            } else {
                i += 1;
            }
        }
        assert!(t < 86_400.0 * 2.0, "the trace did not end");
    }
    let (tb, lb) = s.drafter_loan_counts();
    r.take_backs = tb;
    r.lend_backs = lb;
    r.wall_s = t;
    r
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One chat of `turns` turns from `first` tokens, each turn `add` new tokens and `out` answered, `gap` s apart.
fn steady(start_s: f64, first: usize, turns: usize, add: usize, out: usize, gap: f64) -> ChatPlan {
    let mut v = vec![(first, out, gap)];
    v.extend((1..turns).map(|_| (add, out, gap)));
    ChatPlan { start_s, turns: v }
}

fn traces() -> Vec<(String, Vec<ChatPlan>)> {
    let mut v = Vec::new();
    // A: one chat, 60 turns, 20K growing to ~400K (agent tool calls ~15 s apart).
    v.push((
        "A one chat 60 turns to 400K".to_string(),
        vec![steady(0.0, 20_000, 60, 5_830, 600, 15.0)],
    ));
    // B: five chats of 8 turns, then chat 0 goes on alone for 32 more turns. Small: from 30K (+4K a turn, ~65K
    // each); big: from 60K (+18K a turn, ~190K each, five together past the non-lent part).
    for (tag, first, add) in [("small", 30_000, 4_000), ("big", 60_000, 18_000)] {
        let mut b: Vec<ChatPlan> = (0..5)
            .map(|i| steady(2.0 * i as f64, first, 8, add, 400, 10.0))
            .collect();
        b[0] = steady(0.0, first, 40, 4_000, 400, 10.0);
        v.push((format!("B five chats ({tag}), then one alone"), b));
    }
    // C: a main chat (40 turns from 60K, +6K, 20 s apart) and every 4 minutes four sub-agents at once (8 turns
    // from 20K, +4K, 3 s apart; their history is young for the keep time after they end).
    let mut c = vec![steady(0.0, 60_000, 40, 6_000, 500, 20.0)];
    for k in 0..6 {
        for j in 0..4 {
            c.push(steady(
                60.0 + 240.0 * k as f64 + j as f64,
                20_000,
                8,
                4_000,
                400,
                3.0,
            ));
        }
    }
    v.push(("C main chat + 4 sub-agents every 4 min".to_string(), c));
    // D: one chat to 900K (9 turns of +100K).
    v.push((
        "D one chat to 900K".to_string(),
        vec![steady(0.0, 100_000, 9, 100_000, 300, 20.0)],
    ));
    // R: random mixes (1-5 chats, 3-30 turns, gaps: agent 2-30 s, user 30-300 s, break 10-60 min).
    for seed in 1..=10u64 {
        let mut g = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let n = g.range(1, 5) as usize;
        let mut chats = Vec::new();
        for _ in 0..n {
            let start = g.range(0, 1_200) as f64;
            let turns = g.range(3, 30) as usize;
            let mut tv = Vec::new();
            for j in 0..turns {
                let add = if j == 0 {
                    g.range(2_000, 60_000)
                } else {
                    g.range(500, 12_000)
                } as usize;
                let out = g.range(100, 1_500) as usize;
                let p = g.unit();
                let gap = if p < 0.70 {
                    g.range(2, 30) as f64
                } else if p < 0.95 {
                    g.range(30, 300) as f64
                } else {
                    g.range(600, 3_600) as f64
                };
                tv.push((add, out, gap));
            }
            chats.push(ChatPlan {
                start_s: start,
                turns: tv,
            });
        }
        v.push((format!("R{seed} random, {n} chats"), chats));
    }
    // E: the price of a short keep. A main chat runs alone (40 turns from 60K, 20 s apart) while two big chats
    // (200K) come back every 10 minutes: their history is room for the drafter once older than the keep.
    let mut e = vec![steady(0.0, 60_000, 40, 6_000, 500, 20.0)];
    for j in 0..2 {
        e.push(steady(30.0 + 5.0 * j as f64, 200_000, 3, 3_000, 300, 600.0));
    }
    v.push((
        "E main chat + two big chats back every 10 min".to_string(),
        e,
    ));
    // E2: as E with two 300K chats: with them the cached history passes the non-lent part.
    let mut e2 = vec![steady(0.0, 60_000, 40, 6_000, 500, 20.0)];
    for j in 0..2 {
        e2.push(steady(30.0 + 5.0 * j as f64, 300_000, 3, 3_000, 300, 600.0));
    }
    v.push((
        "E2 main chat + two 300K chats back every 10 min".to_string(),
        e2,
    ));
    // F: five chats filled to ~260K each (the pool's full 5 x 261K), then chat 0 goes on alone for 20 more turns.
    let mut f: Vec<ChatPlan> = (0..5)
        .map(|i| steady(3.0 * i as f64, 248_000, 4, 3_500, 300, 10.0))
        .collect();
    f[0] = steady(0.0, 248_000, 24, 3_500, 300, 15.0);
    v.push(("F five chats of ~260K, then one alone".to_string(), f));
    // M: the main setup's question (coordinator 21:00Z): five big chats (~240K each, the pool nearly full) and
    // sub-agents every 2 minutes, more requests than the five rows: do waiting chats lose their history?
    let mut m: Vec<ChatPlan> = (0..5)
        .map(|i| {
            steady(
                2.0 * i as f64,
                200_000,
                12,
                4_000,
                300,
                20.0 + 5.0 * i as f64,
            )
        })
        .collect();
    for k in 0..8 {
        for j in 0..2 {
            m.push(steady(
                300.0 + 120.0 * k as f64 + j as f64,
                20_000,
                4,
                3_000,
                300,
                3.0,
            ));
        }
    }
    v.push(("M five big chats + sub-agents every 2 min".to_string(), m));
    // H: heavy random mixes: 2-5 chats from 20K-150K, +2K-20K a turn (the pool fills past the non-lent part).
    for seed in 1..=10u64 {
        let mut g = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
        let n = g.range(2, 5) as usize;
        let mut chats = Vec::new();
        for _ in 0..n {
            let start = g.range(0, 900) as f64;
            let turns = g.range(4, 25) as usize;
            let mut tv = Vec::new();
            for j in 0..turns {
                let add = if j == 0 {
                    g.range(20_000, 150_000)
                } else {
                    g.range(2_000, 20_000)
                } as usize;
                let out = g.range(100, 1_500) as usize;
                let p = g.unit();
                let gap = if p < 0.70 {
                    g.range(2, 30) as f64
                } else if p < 0.95 {
                    g.range(30, 300) as f64
                } else {
                    g.range(600, 3_600) as f64
                };
                tv.push((add, out, gap));
            }
            chats.push(ChatPlan {
                start_s: start,
                turns: tv,
            });
        }
        v.push((format!("H{seed} heavy random, {n} chats"), chats));
    }
    v
}

fn row(trace: &str, arm: Arm, r: &Res) -> String {
    let solo = r.solo_plain_s + r.solo_draft_s;
    let share = if solo > 0.0 {
        100.0 * r.solo_draft_s / solo
    } else {
        0.0
    };
    let rr = if r.history > 0 {
        100.0 * r.reread as f64 / r.history as f64
    } else {
        0.0
    };
    format!(
        "| {trace} | {} | {share:.1} % | {:.0} s | {} | {} | {} | {:.1} s | {} ({rr:.2} %) | {} | {}/{} | {:.0} s |",
        arm.name(),
        solo,
        r.take_backs,
        r.lend_backs,
        r.moved_blocks,
        r.pause_s,
        r.reread,
        r.history,
        r.refused,
        r.turns,
        r.wall_s
    )
}

#[test]
#[ignore = "policy simulation (minutes); run by hand, see the header"]
fn drafter_loan_sim() {
    let only = std::env::var("W29_SIM_ONLY").ok();
    let mut out = String::new();
    out.push_str(
        "| trace | arm | solo decode time drafting | solo decode time | take-backs | lend-backs | blocks moved | \
         hand-over pauses | tokens re-read (of history) | history tokens | refused/turns | wall |\n\
         |---|---|---|---|---|---|---|---|---|---|---|---|\n",
    );
    for (name, plans) in traces() {
        if only
            .as_ref()
            .is_some_and(|o| !o.split(',').any(|x| name.starts_with(x)))
        {
            continue;
        }
        let keeps = std::env::var("W29_SIM_KEEPS").unwrap_or_else(|_| "1800,300".into());
        let mut arms: Vec<Arm> = keeps
            .split(',')
            .map(|k| match k.trim() {
                "auto" => Arm::Auto,
                k => Arm::Loan(k.parse().unwrap()),
            })
            .collect();
        arms.extend([Arm::Fixed, Arm::None]);
        for arm in arms {
            let r = run(arm, &plans);
            let line = row(&name, arm, &r);
            eprintln!("{line}");
            out.push_str(&line);
            out.push('\n');
        }
    }
    if let Ok(p) = std::env::var("W29_SIM_OUT") {
        std::fs::write(p, &out).unwrap();
    }
}

/// Diagnostics for the 0-cached turns of trace C (CP-73 fix, coordinator 21:00Z): a chat X of 100K, then one-shot
/// sub-agents, then X's next turn. Pools and slot counts from the environment (`W29_DIAG_POOL`, `W29_SIM_SLOTS`).
#[test]
#[ignore = "diagnostics; run by hand"]
fn drafter_loan_sim_diag() {
    let pool: usize = std::env::var("W29_DIAG_POOL").map_or(POOL, |v| v.parse().unwrap());
    let subs: usize = std::env::var("W29_DIAG_SUBS").map_or(16, |v| v.parse().unwrap());
    let sub_len: usize = std::env::var("W29_DIAG_SUB_LEN").map_or(20_000, |v| v.parse().unwrap());
    let sub_turns: usize = std::env::var("W29_DIAG_SUB_TURNS").map_or(1, |v| v.parse().unwrap());
    let mut plans = vec![ChatPlan {
        start_s: 0.0,
        turns: vec![(100_000, 300, 3_000.0), (2_000, 300, 1.0)],
    }];
    for j in 0..subs {
        plans.push(steady(
            400.0 + 60.0 * j as f64,
            sub_len,
            sub_turns,
            2_000,
            300,
            3.0,
        ));
    }
    let r = run(Arm::Plain(pool), &plans);
    eprintln!("{}", row("diag", Arm::Plain(pool), &r));
}
