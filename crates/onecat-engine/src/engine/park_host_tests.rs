// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — layout arithmetic, copy plan, and whole conversations through the real
// scheduler against simulated GPU and host memory (no GPU).

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::*;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledMtpRound, ScheduledStep, ScheduledWork};

const BLOCK: usize = 27_200;
const STATE: usize = 40 * 147_456 + 3 * 4_096;

#[test]
fn layout_splits_the_budget_and_never_exceeds_it() {
    let per_rank = 2usize << 30; // --hicache-gb 8 on four ranks
    for (dcp, snapshots) in [(1, 108), (4, 228)] {
        let l = park_layout(ModelFamily::DeepseekV41, per_rank, BLOCK, STATE, 16, dcp).unwrap();
        assert_eq!(l.state_slots, snapshots, "dcp {dcp}");
        let used = l.kv_slots_per_shard * BLOCK + l.state_slots * STATE;
        assert!(used <= per_rank && per_rank - used < BLOCK);
        assert!(l.total_kv_slots() * 16 >= snapshots * 8_192);
    }
    let one = 512 * BLOCK + STATE;
    let f = |bytes, state| park_layout(ModelFamily::DeepseekV41, bytes, BLOCK, state, 16, 1);
    assert_eq!(f(one, STATE).unwrap().state_slots, 1);
    assert!(f(one - 1, STATE).is_none(), "no room for one snapshot");
    assert!(f(per_rank, 0).is_none(), "no snapshot slots on the GPU");
    assert!(park_layout(ModelFamily::Qwen35Dense, per_rank, BLOCK, STATE, 16, 1).is_none());
}

#[test]
fn a_rank_refuses_to_pin_the_last_host_ram() {
    let avail = parse_mem_available("MemTotal: 65733976 kB\nMemAvailable:   63611540 kB\n");
    assert_eq!(avail, Some(63_611_540 * 1024));
    assert_eq!(parse_mem_available("MemFree: 1 kB\n"), None);
    assert!(check_host_ram(2 << 30, avail).is_ok());
    assert!(check_host_ram(2 << 30, Some(10 << 30)).is_ok());
    assert!(check_host_ram(2 << 30, Some((10 << 30) - 1)).is_err());
    assert!(
        check_host_ram(2 << 30, None).is_ok(),
        "unknown: do not block"
    );
}

fn evict(l1: usize, l2: usize, state: Option<usize>) -> HiCacheEvictOp {
    HiCacheEvictOp {
        block_hash: 0,
        l1_block_id: l1,
        l2_slot_id: l2,
        gdn_snapshot_slot: state,
    }
}

fn restore(l2: usize, l1: usize, state: Option<usize>) -> HiCachePrefetchOp {
    HiCachePrefetchOp {
        block_hash: 0,
        l2_slot_id: l2,
        dst_l1_block_id: l1,
        dst_gdn_snapshot_slot: state,
    }
}

#[test]
fn plan_orders_parks_before_restores_and_reports_broken_ops() {
    const SKIP: usize = HICACHE_SKIP_KV_EVICT_L1_BLOCK;
    let layout = ParkLayout {
        kv_slots_per_shard: 2,
        state_slots: 1,
        shards: 4,
    };
    let mut p = ParkSlots::new(layout);
    let got = p
        .plan(
            &[
                evict(5, 1, None),
                evict(SKIP, 1, Some(9)),
                evict(1, 5, None),
            ],
            &[restore(1, 9, Some(10))],
        )
        .unwrap();
    assert_eq!(
        got,
        vec![
            ParkCopy::KvOut { block: 5, kv: 0 },
            ParkCopy::StateOut { slot: 9, buf: 0 },
            ParkCopy::KvOut { block: 1, kv: 1 },
            ParkCopy::KvIn { kv: 0, block: 9 },
            ParkCopy::StateIn { buf: 0, slot: 10 },
        ]
    );
    assert!(
        p.plan(&[evict(SKIP, 5, Some(9))], &[]).is_err(),
        "buffers full"
    );
    // The release returns the buffer; the next snapshot takes it.
    let ops = [evict(SKIP, 1, None), evict(SKIP, 5, Some(9))];
    assert_eq!(
        p.plan(&ops, &[]).unwrap(),
        vec![ParkCopy::StateOut { slot: 9, buf: 0 }]
    );
    assert!(p.plan(&[], &[restore(1, 9, Some(10))]).is_err(), "released");
    assert!(p.plan(&[evict(4, 1, None)], &[]).is_err(), "wrong shard");
    assert!(p.plan(&[evict(0, 8, None)], &[]).is_err(), "slot too large");
}

// ---- Whole conversations -------------------------------------------------------------------------

const BS: usize = 16;
const EMPTY: u64 = 0xCBF2_9CE4_8422_2325;
const GARBAGE: u64 = 0xDEAD_DEAD_DEAD_DEAD;

/// Stands for everything the model computed up to a token: equal only for equal token prefixes.
fn mix(state: u64, token: i32) -> u64 {
    (state ^ (token as u64 + 1))
        .wrapping_mul(0x0000_0100_0000_01B3)
        .rotate_left(17)
}

/// Memory of one rank: KV rows by physical block, state slots, and the two pinned slabs.
struct RankMem {
    kv: Vec<[u64; BS]>,
    states: Vec<u64>,
    slots: ParkSlots,
    host_kv: Vec<[u64; BS]>,
    host_states: Vec<u64>,
}

struct Sim {
    s: ContinuousScheduler,
    ranks: Vec<RankMem>,
    dcp: usize,
    tok: Tokenizer,
    parked: usize,
    restored: usize,
    rounds: usize,
    next_id: u64,
}

impl RankMem {
    fn copy_host(
        &mut self,
        owns: impl Fn(usize) -> bool,
        evict: &[HiCacheEvictOp],
        prefetch: &[HiCachePrefetchOp],
    ) -> (usize, usize) {
        let (mut parked, mut restored) = (0, 0);
        for c in self.slots.plan(evict, prefetch).unwrap() {
            match c {
                ParkCopy::KvOut { block, kv } if owns(block) => self.host_kv[kv] = self.kv[block],
                ParkCopy::KvIn { kv, block } if owns(block) => self.kv[block] = self.host_kv[kv],
                ParkCopy::StateOut { slot, buf } => {
                    self.host_states[buf] = self.states[slot];
                    parked += 1;
                }
                ParkCopy::StateIn { buf, slot } => {
                    self.states[slot] = self.host_states[buf];
                    restored += 1;
                }
                _ => {}
            }
        }
        (parked, restored)
    }

    /// What attention and the compressors read must be exactly this conversation's past.
    fn check_past(&self, owns: impl Fn(usize) -> bool, past: &[i32], table: &[i32], slot: i32) {
        let mut want = EMPTY;
        for (p, &t) in past.iter().enumerate() {
            want = mix(want, t);
            let block = table[p / BS] as usize;
            if owns(block) {
                assert_eq!(self.kv[block][p % BS], want, "KV row {p} of {}", past.len());
            }
        }
        assert_eq!(self.states[slot as usize], want, "state at {}", past.len());
    }
}

/// The token the model gives after a text of `len` tokens in request `id`.
fn answer_token(id: u64, len: usize) -> i32 {
    ((id as usize * 13 + len * 5) % 59 + 1) as i32
}

impl Sim {
    fn new(
        blocks: usize,
        snapshots: usize,
        layout: Option<ParkLayout>,
        dcp: usize,
        k: usize,
    ) -> Self {
        const FIRST_SNAPSHOT: usize = 9;
        let kv = PagedKvPool::new(blocks, BS, true).with_dcp_size(dcp);
        let mut s =
            ContinuousScheduler::new(kv, 8, 1, 32, 4_096, true, k, usize::from(k > 0), vec![63])
                .with_hybrid_prefix_cache(FIRST_SNAPSHOT as i32, snapshots)
                .with_sparse_checkpoint_policy(
                    SparseCheckpointPolicy::sparse_default()
                        .with_retention_interval(TOKENS_PER_PARKED_STATE),
                );
        let shape = layout.unwrap_or(ParkLayout {
            kv_slots_per_shard: 0,
            state_slots: 0,
            shards: dcp,
        });
        if layout.is_some() {
            s.enable_park(shape, 100);
        }
        let ranks = (0..4)
            .map(|_| RankMem {
                kv: vec![[GARBAGE; BS]; blocks],
                states: vec![GARBAGE; FIRST_SNAPSHOT + snapshots],
                slots: ParkSlots::new(shape),
                host_kv: vec![[GARBAGE; BS]; shape.kv_slots_per_shard],
                host_states: vec![GARBAGE; shape.state_slots],
            })
            .collect();
        let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
        let json = format!(
            r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
            vocab.join(",")
        );
        Self {
            s,
            ranks,
            dcp,
            tok: Tokenizer::from_bytes(json.as_bytes()).unwrap(),
            parked: 0,
            restored: 0,
            rounds: 0,
            next_id: 1,
        }
    }

    /// Same order as `execute_rank_step`: host copies, snapshot restore, resets, forward, save.
    fn execute(&mut self, step: &ScheduledStep, text: &[i32]) {
        let inp = &step.input;
        let dcp = self.dcp;
        for (r, m) in self.ranks.iter_mut().enumerate() {
            let owns = |block: usize| dcp == 1 || block % dcp == r;
            let (out, back) =
                m.copy_host(owns, &step.hicache_evict_ops, &step.hicache_prefetch_ops);
            self.parked += out;
            self.restored += back;
            for &(src, dst) in &step.restore_gdn_copies {
                m.states[dst as usize] = m.states[src as usize];
            }
            for &slot in &inp.reset_state_slots {
                m.states[slot as usize] = EMPTY;
            }
            let active = inp.state_slots[0] as usize;
            let first = inp.positions[0] as usize;
            m.check_past(owns, &text[..first], &inp.block_table, inp.state_slots[0]);
            for (i, &t) in inp.token_ids.iter().enumerate() {
                let p = first + i;
                assert_eq!((inp.positions[i] as usize, t), (p, text[p]));
                m.states[active] = mix(m.states[active], t);
                let block = inp.block_table[p / BS] as usize;
                if owns(block) {
                    m.kv[block][p % BS] = m.states[active];
                }
            }
            for &(src, dst) in &step.save_gdn_copies {
                m.states[dst as usize] = m.states[src as usize];
            }
        }
    }

    /// One drafting round: `K + 1` verify rows, each with its own output state slot.
    fn execute_round(&mut self, w: &ScheduledMtpRound, text: &[i32], drafts: &[i32]) {
        let r0 = &w.round;
        let base = r0.base_kv_lens[0] as usize;
        assert_eq!(base + 1, text.len());
        assert_eq!(r0.last_accepted_tokens[0], text[base]);
        let dcp = self.dcp;
        for (r, m) in self.ranks.iter_mut().enumerate() {
            let owns = |block: usize| dcp == 1 || block % dcp == r;
            let (out, back) = m.copy_host(owns, &w.hicache_evict_ops, &w.hicache_prefetch_ops);
            self.parked += out;
            self.restored += back;
            m.check_past(owns, &text[..base], &r0.block_table, r0.state_slots[0]);
            let mut state = m.states[r0.state_slots[0] as usize];
            for i in 0..=drafts.len() {
                state = mix(state, if i == 0 { text[base] } else { drafts[i - 1] });
                m.states[r0.out_state_slots[i] as usize] = state;
                let block = r0.block_table[(base + i) / BS] as usize;
                if owns(block) {
                    m.kv[block][(base + i) % BS] = state;
                }
            }
        }
        self.rounds += 1;
    }

    /// One turn: the answer is appended to `text`. Returns the position where the turn started.
    fn turn(&mut self, text: &mut Vec<i32>, answer: usize) -> usize {
        let (tx, _rx) = mpsc::unbounded_channel::<TokenOutput>();
        let id = self.next_id;
        self.next_id += 1;
        self.s.enqueue(GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: text.clone(),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: answer,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        });
        let prompt = text.len();
        let mut start = None;
        while let Some(work) = self.s.schedule_next() {
            match work {
                ScheduledWork::Standard(step) => {
                    assert_eq!(step.seqs.len(), 1);
                    start.get_or_insert(step.input.positions[0] as usize);
                    self.execute(&step, text);
                    let end = step.input.positions[0] as usize + step.input.token_ids.len();
                    let next = answer_token(id, end);
                    if end >= prompt {
                        text.push(next);
                    }
                    self.s.commit_step(&step, &[next], &self.tok);
                }
                ScheduledWork::MtpRound(w) => {
                    // The first `good` drafts are right, the others are rejected.
                    let k = w.round.mtp_steps as usize;
                    let len = text.len();
                    let good = (len + id as usize) % (k + 1);
                    let verify: Vec<i32> = (0..=k).map(|i| answer_token(id, len + i)).collect();
                    let drafts: Vec<i32> =
                        (0..k).map(|i| verify[i] + i32::from(i >= good)).collect();
                    self.execute_round(&w, text, &drafts);
                    self.s
                        .commit_mtp_round(&w, &drafts, &verify, None, &self.tok);
                    let left = prompt + answer - len;
                    text.extend(&verify[..(good + 1).min(left)]);
                }
            }
        }
        assert_eq!(text.len(), prompt + answer);
        start.unwrap()
    }
}

fn message(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * 31 + seed * 7 + i * i * seed) % 59 + 1) as i32)
        .collect()
}

/// Rotates `chats` conversations for `rounds` turns. Returns (cold restarts after the first turn,
/// snapshot parks, snapshot restores, tokens read again after the first turn).
fn rotate(sim: &mut Sim, chats: usize, rounds: usize) -> (usize, usize, usize, usize) {
    let mut texts: Vec<Vec<i32>> = (0..chats).map(|c| message(c + 1, 200 + 11 * c)).collect();
    let (mut cold, mut reread) = (0, 0);
    for round in 0..rounds {
        for (c, text) in texts.iter_mut().enumerate() {
            if round > 0 {
                text.extend(message(100 * round + c, 30));
            }
            let start = sim.turn(text, 9);
            if round > 0 {
                cold += usize::from(start == 0);
                reread += text.len() - start;
            }
        }
    }
    (cold, sim.parked / 4, sim.restored / 4, reread)
}

fn layout(kv: usize, states: usize, shards: usize) -> Option<ParkLayout> {
    Some(ParkLayout {
        kv_slots_per_shard: kv / shards,
        state_slots: states,
        shards,
    })
}

#[test]
fn idle_conversations_return_from_host_ram_with_exactly_their_own_state() {
    // The GPU pool holds one conversation (40 blocks of 16 tokens), six take turns.
    // K = 4 is the M11 fast mode: drafting rounds, rejected drafts, one request.
    for (dcp, k) in [(1, 0), (4, 0), (1, 4), (4, 4)] {
        let mut off = Sim::new(40, 5, None, dcp, k);
        let (cold, parked, restored, reread_off) = rotate(&mut off, 6, 6);
        assert_eq!(
            (cold, parked, restored),
            (30, 0, 0),
            "today: always re-read"
        );
        let mut on = Sim::new(40, 5, layout(400, 48, dcp), dcp, k);
        let (cold, parked, restored, reread_on) = rotate(&mut on, 6, 6);
        assert_eq!(cold, 0, "dcp {dcp}: every turn continues");
        assert_eq!(on.rounds > 0, k > 0);
        assert!(parked >= 30 && restored >= 25, "{parked} {restored}");
        assert!(
            reread_on * 4 < reread_off,
            "dcp {dcp}: {reread_on} of {reread_off} tokens read again"
        );
    }
}

#[test]
fn a_host_tier_that_is_too_small_only_loses_reuse() {
    // `Sim::execute` checks every row and state of every step; here most parked data is dropped.
    for (kv, states) in [(60, 2), (60, 48), (400, 1), (16, 1)] {
        for dcp in [1, 4] {
            for snapshots in [1, 2, 5] {
                for k in [0, 4] {
                    let mut sim = Sim::new(40, snapshots, layout(kv, states, dcp), dcp, k);
                    rotate(&mut sim, 5, 5);
                }
            }
        }
    }
}
