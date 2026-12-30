// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — 600-case scheduler simulation: the same traffic gives the same schedule in every run.
//
// Port of the CP-84 audit simulation (`cp84_e1_off_trace` / `cp84_e5_same_case_twice`, finding O-1) that showed
// restore-point eviction ties resolved in hash-map order. Random multi-turn chats run on the real
// `ContinuousScheduler` with prefix reuse, a few snapshot slots, small KV pools, 1-3 rows and cancels. The trace
// holds every work item, the pool figures after every pass and every answer; no GPU or model is involved.
//
// Every map has its own hash seed, so runs in one process already differ when hash-map order leaks into the
// schedule. The full simulation takes about a minute in a debug build and is run by hand; to compare two
// processes, diff the `SIMTRACE` lines of
//   cargo test -p onecat-engine --lib scheduler_simulation_repeats -- --ignored --nocapture

use onecat_kv::{PagedKvPool, RadixEvictionPolicy, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::prefix::DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS;
use super::{ContinuousScheduler, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};

const CASES: u64 = 600;
/// The cases of the 600 whose schedule meets an eviction tie (both under the LRU policy).
const TIE_CASES: [u64; 2] = [377, 433];
const EOS: i32 = 127;
const BLOCK: usize = 16;
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }
}

struct Turn {
    add: Vec<i32>,
    out: usize,
    eos_at: Option<usize>,
    /// Passes between the end of the turn before and this turn's arrival.
    gap: usize,
    /// Cancel this many passes after the turn was sent.
    cancel_after: Option<usize>,
}

struct Chat {
    start: usize,
    turns: Vec<Turn>,
}

struct Opts {
    rows: usize,
    blocks: usize,
    slots: usize,
    chunk: usize,
    policy: RadixEvictionPolicy,
}

struct Live {
    chat: usize,
    turn: usize,
    id: u64,
    rx: mpsc::UnboundedReceiver<TokenOutput>,
    out: Vec<i32>,
    cached: usize,
    cancel: CancellationToken,
    cancel_at: Option<usize>,
}

/// FNV-1a over the trace lines.
struct Trace {
    hash: u64,
    lines: usize,
}

impl Trace {
    fn push(&mut self, line: &str) {
        for b in line.bytes().chain(std::iter::once(b'\n')) {
            self.hash = (self.hash ^ u64::from(b)).wrapping_mul(FNV_PRIME);
        }
        self.lines += 1;
    }
}

fn dummy_tokenizer() -> Tokenizer {
    let entries: Vec<String> = (0..128u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        entries.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

/// The model's token for chat `c`, turn `t`, answer index `g`.
fn model_token(c: usize, t: usize, g: usize, eos_at: Option<usize>) -> i32 {
    if eos_at == Some(g) {
        EOS
    } else {
        1 + ((c * 31 + t * 53 + g * 17 + (g / 7) * 5) % 120) as i32
    }
}

fn make_case(case: u64) -> (Vec<Chat>, Opts) {
    let mut rng = Rng(0x84_e000 + case);
    let opts = Opts {
        rows: [1, 2, 3, 3][(case % 4) as usize],
        blocks: [48, 72, 110, 160, 240][(case % 5) as usize],
        slots: [3, 5, 8, 16][((case / 2) % 4) as usize],
        chunk: [32, 64, 128][((case / 3) % 3) as usize],
        policy: if case % 7 == 6 {
            RadixEvictionPolicy::Lru
        } else {
            RadixEvictionPolicy::StateCost
        },
    };
    let n_chats = 2 + rng.below(5);
    let sys: Vec<i32> = (0..32 + rng.below(8) * 16)
        .map(|i| ((i * 11 + case * 3) % 97) as i32 + 1)
        .collect();
    let mut chats = Vec::new();
    for c in 0..n_chats {
        // Two chats in three share a system prompt.
        let mut first = if rng.below(3) != 0 {
            sys.clone()
        } else {
            Vec::new()
        };
        first.extend((0..20 + rng.below(360)).map(|i| ((c * 13 + i * 7 + i / 5) % 100) as i32 + 1));
        let turns = (0..1 + rng.below(5))
            .map(|t| {
                let add = if t == 0 {
                    std::mem::take(&mut first)
                } else {
                    (0..8 + rng.below(120))
                        .map(|i| ((c * 29 + t * 41 + i * 3) % 100) as i32 + 1)
                        .collect()
                };
                // One answer in five is long, so that writing chats outgrow a small pool (preemption).
                let out = if rng.below(5) == 0 {
                    100 + rng.below(500)
                } else {
                    1 + rng.below(60)
                };
                Turn {
                    add,
                    out: out as usize,
                    eos_at: (rng.below(4) == 0).then(|| rng.below(out) as usize),
                    gap: [0, 3, 20, 80, 300][rng.below(5) as usize],
                    cancel_after: (rng.below(14) == 0).then(|| 1 + rng.below(60) as usize),
                }
            })
            .collect();
        let start = if c == 0 { 0 } else { rng.below(120) as usize };
        chats.push(Chat { start, turns });
    }
    (chats, opts)
}

/// Runs one case; returns its trace and the restore points evicted.
fn run(case: u64, tokenizer: &Tokenizer) -> (Trace, u64) {
    let (chats, o) = make_case(case);
    let state_slots = o.rows + 2;
    let mut s = ContinuousScheduler::new(
        PagedKvPool::new(o.blocks, BLOCK, true),
        state_slots,
        o.rows,
        o.chunk,
        8_192,
        true,
        0,
        0,
        vec![EOS],
    )
    .with_hybrid_prefix_cache(state_slots as i32, o.slots)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    )
    .with_radix_eviction_policy(o.policy);
    let mut trace = Trace {
        hash: FNV_OFFSET,
        lines: 0,
    };
    let mut hist: Vec<Vec<i32>> = vec![Vec::new(); chats.len()];
    let mut next_turn = vec![0usize; chats.len()];
    let mut ready: Vec<usize> = chats.iter().map(|c| c.start).collect();
    let mut live: Vec<Live> = Vec::new();
    let mut next_id = 1u64;
    for clock in 0.. {
        assert!(clock < 200_000, "case {case} did not end");
        for (c, chat) in chats.iter().enumerate() {
            let t = next_turn[c];
            if t >= chat.turns.len() || ready[c] > clock || live.iter().any(|l| l.chat == c) {
                continue;
            }
            let turn = &chat.turns[t];
            hist[c].extend(&turn.add);
            let (tx, rx) = mpsc::unbounded_channel();
            let cancel = CancellationToken::new();
            s.enqueue(GenerateRequest {
                lora_adapter: None,
                id: next_id,
                prompt_tokens: hist[c].clone(),
                vision_images: Vec::new(),
                mrope_positions: None,
                mrope_position_delta: 0,
                sampling: SamplingParams {
                    temperature: 0.0,
                    max_tokens: turn.out,
                    ..SamplingParams::default()
                },
                token_mask: None,
                prefix_leader_id: None,
                cancel: cancel.clone(),
                tx,
            });
            live.push(Live {
                chat: c,
                turn: t,
                id: next_id,
                rx,
                out: Vec::new(),
                cached: 0,
                cancel,
                cancel_at: turn.cancel_after.map(|a| clock + a),
            });
            next_id += 1;
        }
        if live.is_empty() && (0..chats.len()).all(|c| next_turn[c] >= chats[c].turns.len()) {
            break;
        }
        for l in live.iter().filter(|l| l.cancel_at == Some(clock)) {
            l.cancel.cancel();
        }
        match s.schedule_next() {
            Some(ScheduledWork::Standard(st)) => {
                let ids: Vec<u64> = st.seqs.iter().map(|m| m.seq_id).collect();
                trace.push(&format!(
                    "S {} {ids:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
                    u8::from(st.input.is_pure_decode),
                    st.input.positions,
                    st.input.slot_mapping,
                    st.input.block_table,
                    st.input.state_slots,
                    st.input.reset_state_slots,
                    st.restore_gdn_copies,
                    st.save_gdn_copies,
                    st.released_gdn_slots
                ));
                let tokens: Vec<i32> = ids
                    .iter()
                    .map(|id| {
                        let q = s.running.iter().find(|q| q.req.id == *id).unwrap();
                        let l = live.iter().find(|l| l.id == *id).unwrap();
                        let eos_at = chats[l.chat].turns[l.turn].eos_at;
                        model_token(l.chat, l.turn, q.generated_tokens.len(), eos_at)
                    })
                    .collect();
                s.commit_step(&st, &tokens, tokenizer);
            }
            Some(ScheduledWork::MtpRound(_)) => panic!("case {case}: no drafting here"),
            None => {
                if s.running_count() == 0 && s.waiting_count() > 0 {
                    s.reject_unadmittable_waiting();
                }
            }
        }
        let u = s.unit_eviction_stats();
        trace.push(&format!(
            "P {} {} {} {:?} {:?} {:?} {:?}",
            s.kv_pool.free_blocks(),
            s.kv_pool.radix_evictable_blocks(),
            s.kv_pool.radix_cached_blocks(),
            (
                u.unit_evictions,
                u.unit_kv_blocks_reclaimed,
                u.orphan_kv_blocks_reclaimed
            ),
            s.hybrid_cache_tier_metrics().map(|m| (
                m.free_slots,
                m.endpoint_count,
                m.fork_count,
                m.periodic_count,
                m.superseded_count,
                m.evictions
            )),
            s.running.iter().map(|q| q.req.id).collect::<Vec<_>>(),
            s.waiting.iter().map(|w| w.req.id).collect::<Vec<_>>(),
        ));
        let mut i = 0;
        while i < live.len() {
            let l = &mut live[i];
            let mut finish = None;
            while let Ok(x) = l.rx.try_recv() {
                l.cached = l.cached.max(x.cached_tokens);
                if x.token_id >= 0 {
                    l.out.push(x.token_id);
                }
                finish = x.finish_reason.or(finish);
            }
            // A request cancelled while it waits leaves the queue without a last message.
            if finish.is_none()
                && l.cancel.is_cancelled()
                && !s.running.iter().any(|q| q.req.id == l.id)
                && !s.waiting.iter().any(|w| w.req.id == l.id)
            {
                finish = Some(FinishReason::Cancelled);
            }
            let Some(finish) = finish else {
                i += 1;
                continue;
            };
            let l = live.swap_remove(i);
            let (c, t) = (l.chat, l.turn);
            trace.push(&format!("O {c} {t} {:?} {finish:?} {}", l.out, l.cached));
            // The next turn continues what the chat got (an end token is not part of the history); a turn that
            // was cancelled or did not fit ends the chat.
            hist[c].extend(l.out.iter().filter(|x| **x != EOS));
            ready[c] = clock + 1 + chats[c].turns[t].gap;
            next_turn[c] = match finish {
                FinishReason::Cancelled | FinishReason::CapacityExceeded => chats[c].turns.len(),
                _ => t + 1,
            };
        }
    }
    assert!(!s.has_work(), "case {case}: work left");
    let evictions = s.hybrid_cache_tier_metrics().map_or(0, |m| m.evictions);
    (trace, evictions)
}

#[test]
fn schedules_with_eviction_ties_repeat() {
    let tokenizer = dummy_tokenizer();
    for case in TIE_CASES {
        let first = run(case, &tokenizer).0.hash;
        for _ in 0..15 {
            assert_eq!(run(case, &tokenizer).0.hash, first, "case {case}");
        }
    }
}

#[test]
#[ignore = "CPU-only simulation, about a minute in a debug build; run by hand"]
fn scheduler_simulation_repeats() {
    let tokenizer = dummy_tokenizer();
    let (mut all, mut lines, mut evictions) = (FNV_OFFSET, 0, 0);
    let mut unstable = Vec::new();
    println!();
    for case in 0..CASES {
        let (first, evicted) = run(case, &tokenizer);
        println!(
            "SIMTRACE {case} {:016x} lines {} point-evictions {evicted}",
            first.hash, first.lines
        );
        if run(case, &tokenizer).0.hash != first.hash {
            unstable.push(case);
        }
        all = (all ^ first.hash).wrapping_mul(FNV_PRIME);
        lines += first.lines;
        evictions += evicted;
    }
    println!("SIMTRACE-ALL {CASES} cases {all:016x} lines {lines} point-evictions {evictions}");
    assert!(evictions > 500, "too few evictions to test: {evictions}");
    assert!(
        unstable.is_empty(),
        "cases whose schedule differs between two runs: {unstable:?}"
    );
}
