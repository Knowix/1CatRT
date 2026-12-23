// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w27-solo-spec — random join/leave cases on the real scheduler with a fake model (W27 sim check).
//
// The fake model's greedy token at answer index g of chat `id` is `f(id, g)`. A round's drafts are right for a random
// number of positions and wrong after; its verify rows are the model's tokens up to the first wrong draft and garbage
// after it (what an exact greedy verify gives). So whatever the schedule, every chat must deliver `f(id, 0..)`: the
// same tokens as a plain run without drafting. Chats join and leave in the middle of answers. Case options:
//   small pool  a KV pool too small for all chats: preemption back to the waiting queue (and re-reading);
//   prefix      prefix reuse with state snapshots; later chats are second turns of earlier ones (restores);
//   cancel      one chat is cancelled at a random step, mid-answer or mid-prompt.
// Checked on every work item with solo drafting on:
//   R1  a round holds one chat, that chat is the only writer, and its round fits `max_kv`;
//   R2  a plain decode step holds every writer (no turn-taking);
//   R3  (big pool) a lone writer that can draft gets a round, never a plain step;
//   R4  (every arm) each row of a pure decode step and of a round reads position / KV length prompt + written - 1,
//       feeds the chat's last token and writes the KV slots of its own blocks (CP-50 F-5: the model checks inputs);
// and at the end: every chat's tokens are `f(id, 0..n)`; finished chats deliver all `out` tokens, as in the plain
// run; no draft slot or state slot is lost or doubled; and over all cases there were rounds, shared plain steps,
// re-entries (a round after shared plain steps), preemptions, restores and cancels.

use std::collections::HashMap;

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_models::SpecSolo;
use onecat_plan::ModelFamily;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::spec_solo_tests::dummy_tokenizer;
use super::{ContinuousScheduler, DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS, ScheduledWork};
use crate::request::{
    CancellationToken, FinishReason, GenerateRequest, SamplingParams, TokenOutput,
};

const K: usize = 4;
const EOS: i32 = 127;
const CONC: usize = 5;

fn f(id: u64, g: usize) -> i32 {
    1 + ((id as usize * 31 + g * 17 + (g / 7) * 5) % 120) as i32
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
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

#[derive(Clone)]
struct Chat {
    id: u64,
    at: usize,
    prompt: Vec<i32>,
    out: usize,
}

#[derive(Clone, Copy)]
struct Opts {
    small_pool: bool,
    prefix: bool,
    /// `(clock, chat index)`: cancel that chat at that step.
    cancel: Option<(usize, usize)>,
}

#[derive(Default)]
struct Counts {
    steps: usize,
    rounds: usize,
    shared: usize,
    reentries: usize,
    preempted: usize,
    restored: usize,
    cancelled: usize,
}

fn generated(s: &ContinuousScheduler, id: u64) -> usize {
    s.running
        .iter()
        .find(|q| q.req.id == id)
        .map_or(0, |q| q.generated_tokens.len())
}

/// F-5 (CP-50): the model checks its own inputs. A row of chat `id` with `g` tokens written must read position
/// `plen + g - 1`, feed its last token and write the KV slots of its own blocks; `slots[t]` is position `pos + t`.
fn check_row(
    name: &str,
    id: u64,
    (g, plen): (usize, usize),
    (pos, last): (i32, i32),
    slots: &[i32],
    table: &[i32],
) {
    assert!(g >= 1, "{name}: chat {id} decodes before its first token");
    assert_eq!(
        pos as usize,
        plen + g - 1,
        "{name}: chat {id} KV length / position"
    );
    assert_eq!(last, f(id, g - 1), "{name}: chat {id} input token");
    for (t, &slot) in slots.iter().enumerate() {
        let p = pos as usize + t;
        assert_eq!(
            slot,
            table[p / 16] * 16 + (p % 16) as i32,
            "{name}: chat {id} KV slot of {p}"
        );
    }
}

fn scheduler(mtp: bool, solo: Option<SpecSolo>, o: Opts) -> ContinuousScheduler {
    let blocks = if o.small_pool { 24 } else { 8_192 };
    let kv = PagedKvPool::new(blocks, 16, true);
    let (gdn, k, batch) = if mtp {
        (CONC + 2 + CONC * (K + 1), K, 1)
    } else {
        (CONC + 2, 0, 0)
    };
    let s = ContinuousScheduler::new(kv, gdn, CONC, 64, 4_096, o.prefix, k, batch, vec![EOS])
        .with_model_family(ModelFamily::DeepseekV41)
        .with_spec_dynamic(false);
    let s = if o.prefix {
        s.with_hybrid_prefix_cache(gdn as i32, 16)
            .with_sparse_checkpoint_policy(
                SparseCheckpointPolicy::sparse_default()
                    .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
            )
    } else {
        s
    };
    s.with_spec_solo(solo)
}

fn request(c: &Chat) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let r = GenerateRequest {
        lora_adapter: None,
        id: c.id,
        prompt_tokens: c.prompt.clone(),
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling: SamplingParams {
            temperature: 0.0,
            max_tokens: c.out,
            ..SamplingParams::default()
        },
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (r, rx)
}

struct Outcome {
    tokens: Vec<i32>,
    finish: Option<FinishReason>,
}

/// Runs one case; `mtp` = false is the plain reference (no drafting at all).
#[allow(clippy::too_many_arguments)]
fn run(
    chats: &[Chat],
    mtp: bool,
    solo: Option<SpecSolo>,
    o: Opts,
    rng: &mut Rng,
    tok: &Tokenizer,
    n: &mut Counts,
    name: &str,
) -> HashMap<u64, Outcome> {
    let mut s = scheduler(mtp, solo, o);
    let gdn0 = s.free_gdn_slots.len();
    let mtp0 = s.free_mtp_slots.len();
    let max_kv = solo.map_or(usize::MAX, |x| x.max_kv);
    let mut todo: Vec<Chat> = chats.to_vec();
    let mut rx: Vec<(u64, mpsc::UnboundedReceiver<TokenOutput>)> = Vec::new();
    let mut cancels: HashMap<u64, CancellationToken> = HashMap::new();
    // Chats that were in a plain step of 2+ rows since their last round.
    let mut shared_since: HashMap<u64, bool> = HashMap::new();
    let plen: HashMap<u64, usize> = chats.iter().map(|c| (c.id, c.prompt.len())).collect();
    let mut clock = 0usize;
    for _ in 0..400_000 {
        if todo.is_empty() && !s.has_work() {
            break;
        }
        if !s.has_work() {
            clock = clock.max(todo.iter().map(|c| c.at).min().unwrap());
        }
        while let Some(i) = todo.iter().position(|c| c.at <= clock) {
            let c = todo.remove(i);
            let (r, x) = request(&c);
            cancels.insert(c.id, r.cancel.clone());
            rx.push((c.id, x));
            s.enqueue(r);
        }
        if let Some((at, i)) = o.cancel
            && at == clock
            && let Some(t) = cancels.get(&chats[i].id)
        {
            t.cancel();
            n.cancelled += usize::from(mtp);
        }
        let writers: Vec<u64> = s
            .running
            .iter()
            .filter(|q| !q.is_prefilling())
            .map(|q| q.req.id)
            .collect();
        let lone_can_draft = !o.small_pool
            && writers.len() == 1
            && s.running.iter().any(|q| {
                q.req.id == writers[0]
                    && q.mtp_ready
                    && q.mtp_slot >= 0
                    && !q.req.cancel.is_cancelled()
                    && q.kv_len + K < max_kv
                    && q.req.sampling.max_tokens - q.generated_tokens.len() >= 2
            });
        let before: Vec<u64> = s.running.iter().map(|q| q.req.id).collect();
        match s.schedule_next() {
            Some(ScheduledWork::Standard(st)) => {
                let ids: Vec<u64> = st.seqs.iter().map(|m| m.seq_id).collect();
                if mtp && st.input.is_pure_decode && !st.restore_gdn_copies.is_empty() {
                    panic!("{name}: a restore in a pure decode step");
                }
                n.restored += usize::from(mtp && !st.restore_gdn_copies.is_empty());
                if mtp && solo.is_some() && st.input.is_pure_decode {
                    let mut w: Vec<u64> = writers
                        .iter()
                        .copied()
                        .filter(|id| s.running.iter().any(|q| q.req.id == *id))
                        .collect();
                    w.sort_unstable();
                    let mut got = ids.clone();
                    got.sort_unstable();
                    assert_eq!(
                        got, w,
                        "{name}: R2 plain step {ids:?} vs writers {writers:?}"
                    );
                    assert!(
                        !lone_can_draft,
                        "{name}: R3 lone writer {ids:?} got a plain step"
                    );
                    if ids.len() > 1 {
                        n.shared += 1;
                        for id in &ids {
                            shared_since.insert(*id, true);
                        }
                    }
                }
                if st.input.is_pure_decode {
                    let w = st.input.max_blocks_per_seq as usize;
                    for (i, &id) in ids.iter().enumerate() {
                        let (pos, last) = (st.input.positions[i], st.input.token_ids[i]);
                        let slot = &st.input.slot_mapping[i..=i];
                        let table = &st.input.block_table[i * w..(i + 1) * w];
                        check_row(
                            name,
                            id,
                            (generated(&s, id), plen[&id]),
                            (pos, last),
                            slot,
                            table,
                        );
                    }
                }
                let toks: Vec<i32> = ids.iter().map(|&id| f(id, generated(&s, id))).collect();
                s.commit_step(&st, &toks, tok);
            }
            Some(ScheduledWork::MtpRound(r)) => {
                assert!(mtp, "{name}: round without MTP");
                if solo.is_some() {
                    let w: Vec<u64> = writers
                        .iter()
                        .copied()
                        .filter(|id| s.running.iter().any(|q| q.req.id == *id))
                        .collect();
                    assert_eq!(r.seq_ids.len(), 1, "{name}: R1 round of {:?}", r.seq_ids);
                    assert_eq!(w, r.seq_ids, "{name}: R1 round while {writers:?} write");
                    assert!(
                        r.round.max_kv_len as usize <= max_kv,
                        "{name}: R1 above max_kv"
                    );
                }
                let (w, x) = (r.round.max_blocks_per_seq as usize, &r.round);
                for (i, &id) in r.seq_ids.iter().enumerate() {
                    let slots = &x.verify_slot_mapping[i * (K + 1)..(i + 1) * (K + 1)];
                    let table = &x.block_table[i * w..(i + 1) * w];
                    let (pos, last) = (x.base_kv_lens[i], x.last_accepted_tokens[i]);
                    check_row(
                        name,
                        id,
                        (generated(&s, id), plen[&id]),
                        (pos, last),
                        slots,
                        table,
                    );
                }
                let mut drafts = Vec::new();
                let mut verify = Vec::new();
                for &id in &r.seq_ids {
                    let g = generated(&s, id);
                    let right = rng.below(K as u64 + 1) as usize;
                    for t in 0..K {
                        drafts.push(if t < right {
                            f(id, g + t)
                        } else {
                            121 + (t as i32)
                        });
                    }
                    for t in 0..=K {
                        verify.push(if t <= right { f(id, g + t) } else { 126 });
                    }
                    if shared_since.remove(&id) == Some(true) {
                        n.reentries += 1;
                    }
                }
                n.rounds += 1;
                s.commit_mtp_round(&r, &drafts, &verify, Some(r.seq_ids.len()), tok);
            }
            None => {}
        }
        if mtp {
            n.preempted += before
                .iter()
                .filter(|id| s.waiting.iter().any(|w| w.req.id == **id))
                .count();
        }
        n.steps += 1;
        clock += 1;
    }
    assert!(todo.is_empty() && !s.has_work(), "{name}: work left");
    let mut free: Vec<i32> = s.free_gdn_slots.iter().copied().collect();
    free.sort_unstable();
    free.dedup();
    assert_eq!(free.len(), gdn0, "{name}: state slots lost or doubled");
    assert_eq!(
        s.free_gdn_slots.len(),
        gdn0,
        "{name}: state slot listed twice"
    );
    assert_eq!(
        s.free_mtp_slots.len(),
        mtp0,
        "{name}: draft slots lost or doubled"
    );
    let mut out = HashMap::new();
    for (id, mut x) in rx {
        let mut o = Outcome {
            tokens: Vec::new(),
            finish: None,
        };
        while let Ok(t) = x.try_recv() {
            if t.finish_reason.is_none() || t.completion_tokens > o.tokens.len() {
                o.tokens.push(t.token_id);
            }
            o.finish = t.finish_reason.or(o.finish);
        }
        out.insert(id, o);
    }
    out
}

fn make_case(case: u64, rng: &mut Rng) -> (Vec<Chat>, Opts) {
    let o = Opts {
        small_pool: case % 5 == 3,
        prefix: case % 3 == 1,
        cancel: None,
    };
    let mut chats: Vec<Chat> = Vec::new();
    for i in 0..1 + rng.below(7) {
        let id = i + 1;
        let own: Vec<i32> = (0..1 + rng.below(90))
            .map(|j| ((id * 13 + j * 7) % 100) as i32 + 1)
            .collect();
        // A second turn: an earlier chat's prompt + answer + new text, arriving after it.
        let base = (o.prefix && i > 0 && rng.below(2) == 0)
            .then(|| chats[rng.below(chats.len() as u64) as usize].clone());
        let (prompt, at) = match base {
            Some(b) => {
                let mut p = b.prompt.clone();
                p.extend((0..b.out).map(|g| f(b.id, g)));
                p.extend(own.iter().take(40));
                (p, b.at + rng.below(400) as usize)
            }
            None => {
                let spread = if o.small_pool { 20 } else { 160 };
                (
                    own,
                    if i == 0 {
                        0
                    } else {
                        rng.below(spread) as usize
                    },
                )
            }
        };
        chats.push(Chat {
            id,
            at,
            prompt,
            out: 1 + rng.below(150) as usize,
        });
    }
    let cancel = (rng.below(4) == 0).then(|| {
        let i = rng.below(chats.len() as u64) as usize;
        (chats[i].at + 1 + rng.below(80) as usize, i)
    });
    (chats, Opts { cancel, ..o })
}

#[test]
fn join_and_leave_cases_give_the_plain_tokens() {
    let tok = dummy_tokenizer();
    let cases: u64 = std::env::var("ONECAT_W27_SIM_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(300);
    let mut n = Counts::default();
    for case in 0..cases {
        let mut rng = Rng(0x5eed_0000 + case);
        let (chats, o) = make_case(case, &mut rng);
        let max_kv = [4_096, 40, 90, 160][rng.below(4) as usize];
        let solo = Some(SpecSolo {
            lean: case % 2 == 0,
            max_kv,
            multi: 1,
            widths: false,
            widths_pin: 0,
        });
        let name = format!(
            "case {case} max_kv {max_kv} small {} prefix {} cancel {:?}",
            o.small_pool, o.prefix, o.cancel
        );
        let mut plain_n = Counts::default();
        let plain = run(&chats, false, None, o, &mut rng, &tok, &mut plain_n, &name);
        let got = run(&chats, true, solo, o, &mut rng, &tok, &mut n, &name);
        for c in &chats {
            let cancelled = o.cancel.is_some_and(|(_, i)| chats[i].id == c.id);
            // A chat that does not fit the pool alone (prompt + answer + one round) may be cut by KV exhaustion.
            let pool = if o.small_pool { 24 * 16 } else { 8_192 * 16 };
            let fits = c.prompt.len() + c.out + K < pool;
            for (arm, r) in [("plain", &plain[&c.id]), ("solo", &got[&c.id])] {
                let want: Vec<i32> = (0..r.tokens.len()).map(|g| f(c.id, g)).collect();
                assert_eq!(
                    r.tokens, want,
                    "{name}: {arm} run, chat {} wrong tokens",
                    c.id
                );
                if !cancelled && fits {
                    assert_eq!(r.tokens.len(), c.out, "{name}: {arm} chat {} length", c.id);
                }
            }
        }
    }
    println!(
        "{cases} cases, {} steps equal ({} rounds, {} shared plain steps, {} re-entries, {} preemptions, \
         {} restores, {} cancels)",
        n.steps, n.rounds, n.shared, n.reentries, n.preempted, n.restored, n.cancelled
    );
    assert!(
        n.rounds > 1_000 && n.shared > 1_000 && n.reentries > 50,
        "coverage"
    );
    assert!(
        n.preempted > 10 && n.restored > 10 && n.cancelled > 10,
        "coverage"
    );
}
