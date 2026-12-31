// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — whole conversations through the real scheduler, against simulated memory of four
// ranks (GPU blocks, state slots, pinned slabs). No GPU. Tests: `park_chat_tests.rs`.
//
// Every KV row and state holds a hash of the token prefix it stands for; memory starts as garbage. Before
// every step each rank checks all rows and the state it reads. A `Fault` puts one wrong copy in on purpose:
// a test is worth something only if its checks then report wrong rows.

use std::collections::BTreeMap;

use onecat_kv::{PagedKvPool, SparseCheckpointPolicy};
use onecat_models::StepInput;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::copy_sim::{CopyMem, DecodeRow};
use super::shadow_sim::ShadowMem;
use super::*;
use crate::engine::single_node_control::requeue_unexecuted_step_ops;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};
use crate::scheduler::{ContinuousScheduler, ScheduledMtpRound, ScheduledStep, ScheduledWork};

pub(super) const BS: usize = 16;
const EMPTY: u64 = 0xCBF2_9CE4_8422_2325;
const GARBAGE: u64 = 0xDEAD_DEAD_DEAD_DEAD;
/// Snapshot slots follow the (at most 8) slots of running requests and the dummy slot.
const FIRST_SNAPSHOT: usize = 9;
/// No conversation.
const NOBODY: usize = usize::MAX;

/// Stands for everything the model computed up to a token: equal only for equal token prefixes.
fn mix(state: u64, token: i32) -> u64 {
    (state ^ (token as u64 + 1))
        .wrapping_mul(0x0000_0100_0000_01B3)
        .rotate_left(17)
}

/// Which wrong copy the simulation makes on purpose.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Fault {
    None,
    /// A restored KV block comes from another conversation (same place in the text).
    OtherChatKv,
    /// A restored snapshot belongs to another conversation.
    OtherChatState,
    /// A restored snapshot is an older one of the same conversation.
    OlderState,
    /// A step stopped half-way by a cancellation is committed as if it had finished.
    CommitAborted,
    /// A prompt that starts at a snapshot takes over the prefill shadow of the prompt before it.
    OtherChatShadow,
    /// The local copies are not dropped when blocks come back from host RAM.
    NoPoolRefill,
    /// They are dropped only by a step that restores a snapshot; blocks may come back ahead of it.
    RefillNotedAtRestore,
    /// A local copy is filled from another conversation's block.
    OtherChatCopy,
}

/// One KV block: its place in the text, who wrote it, its rows.
#[derive(Clone, Copy)]
pub(super) struct Block {
    pub(super) at: usize,
    pub(super) who: usize,
    pub(super) rows: [u64; BS],
}

pub(super) const NO_BLOCK: Block = Block {
    at: usize::MAX,
    who: NOBODY,
    rows: [GARBAGE; BS],
};

#[derive(Clone, Copy)]
struct State {
    who: usize,
    len: usize,
    hash: u64,
}

const NO_STATE: State = State {
    who: NOBODY,
    len: 0,
    hash: GARBAGE,
};

/// Memory of one rank: KV rows by block, state slots, and the two pinned slabs.
pub(super) struct RankMem {
    pub(super) kv: Vec<Block>,
    states: Vec<State>,
    slots: ParkSlots,
    host_kv: Vec<Block>,
    host_states: Vec<State>,
    shadow: Option<ShadowMem>,
    pub(super) copy: Option<CopyMem>,
}

/// One request. `text` = prompt and answer so far.
pub(super) struct Live {
    pub(super) chat: usize,
    pub(super) text: Vec<i32>,
    until: usize,
    cancel: CancellationToken,
    _rx: mpsc::UnboundedReceiver<TokenOutput>,
    reached: usize,
    /// First position computed (0 = the whole text was read again).
    pub(super) start: Option<usize>,
}

pub(super) struct Finished {
    pub(super) text: Vec<i32>,
    pub(super) start: Option<usize>,
}

#[derive(Debug, Default, Clone, Copy)]
pub(super) struct Counts {
    /// Rows or states that were not this conversation's own past.
    pub(super) wrong: usize,
    /// Wrong copies made on purpose.
    pub(super) faults: usize,
    pub(super) parked: usize,
    pub(super) restored: usize,
    pub(super) rounds: usize,
    pub(super) aborted: usize,
    pub(super) lookahead: usize,
    /// Steps that restored a snapshot while another request was running too.
    pub(super) beside: usize,
    /// Requests that lost their place on the GPU and were computed again.
    pub(super) preempted: usize,
    /// Lookahead steps whose ops had to go to a later step.
    pub(super) deferred: usize,
    /// Most rows in one step.
    pub(super) widest: usize,
    /// Prefill steps that read earlier rows from the shadow (times ranks), and wrong rows among those.
    pub(super) shadow_reads: usize,
    pub(super) shadow_wrong: usize,
    /// Decode steps on local copies, on the pool, and blocks fetched for the former.
    pub(super) copy_steps: usize,
    pub(super) pool_steps: usize,
    pub(super) fetched: usize,
    /// KV blocks to and from host RAM (each once, whoever owns it).
    pub(super) kv_out: usize,
    pub(super) kv_in: usize,
    /// Restored blocks that rank 0 owns.
    pub(super) kv_in_rank0: usize,
}

pub(super) struct Setup {
    pub(super) blocks: usize,
    pub(super) snapshots: usize,
    pub(super) layout: Option<ParkLayout>,
    pub(super) dcp: usize,
    pub(super) k: usize,
    pub(super) max_conc: usize,
    /// State slots of running requests, prefill chunk, longest context.
    pub(super) state_slots: usize,
    pub(super) chunk: usize,
    pub(super) context: usize,
    /// Blocks of the local-copy buffer (`None`: switched off) and the longest KV of a decode graph.
    pub(super) copy_blocks: Option<usize>,
    pub(super) graph_max: usize,
    pub(super) fault: Fault,
}

pub(super) struct Sim {
    pub(super) s: ContinuousScheduler,
    pub(super) ranks: Vec<RankMem>,
    pub(super) dcp: usize,
    k: usize,
    fault: Fault,
    graph_max: usize,
    /// One line per decode step on copies that fetched, or that changed the path.
    pub(super) log: Vec<String>,
    last_path: Option<&'static str>,
    tok: Tokenizer,
    next_id: u64,
    pub(super) live: BTreeMap<u64, Live>,
    pub(super) done: BTreeMap<u64, Finished>,
    pub(super) n: Counts,
}

pub(super) fn owns(dcp: usize, rank: usize, block: usize) -> bool {
    dcp == 1 || block % dcp == rank
}

impl RankMem {
    fn copy_host(
        &mut self,
        owns: impl Fn(usize) -> bool,
        evict: &[HiCacheEvictOp],
        prefetch: &[HiCachePrefetchOp],
        fault: Fault,
        n: &mut Counts,
    ) {
        if let Some(c) = self.copy.as_mut().filter(|_| !prefetch.is_empty()) {
            c.kv_refilled = true;
        }
        for c in self.slots.plan(evict, prefetch).unwrap() {
            match c {
                ParkCopy::KvOut { block, kv } if owns(block) => self.host_kv[kv] = self.kv[block],
                ParkCopy::KvIn { kv, block } if owns(block) => {
                    let mut b = self.host_kv[kv];
                    if fault == Fault::OtherChatKv {
                        let other = self.host_kv.iter().find(|o| {
                            o.at == b.at && o.who != NOBODY && o.who != b.who && o.rows != b.rows
                        });
                        n.faults += usize::from(other.is_some());
                        b = *other.unwrap_or(&b);
                    }
                    self.kv[block] = b;
                }
                ParkCopy::StateOut { slot, buf } => {
                    self.host_states[buf] = self.states[slot];
                    n.parked += 1;
                }
                ParkCopy::StateIn { buf, slot } => {
                    let mut s = self.host_states[buf];
                    let other = self.host_states.iter().find(|o| match fault {
                        Fault::OtherChatState => {
                            o.who != NOBODY && o.who != s.who && o.hash != s.hash
                        }
                        Fault::OlderState => o.who == s.who && o.len < s.len,
                        _ => false,
                    });
                    n.faults += usize::from(other.is_some());
                    s = *other.unwrap_or(&s);
                    self.states[slot] = s;
                    n.restored += 1;
                }
                _ => {}
            }
        }
    }

    /// Rows and state that a step reads must be exactly this conversation's past.
    fn wrong_past(
        &self,
        owns: impl Fn(usize) -> bool,
        past: &[i32],
        table: &[i32],
        slot: i32,
    ) -> usize {
        let (mut want, mut wrong) = (EMPTY, 0);
        for (p, &t) in past.iter().enumerate() {
            want = mix(want, t);
            let block = table[p / BS] as usize;
            wrong += usize::from(owns(block) && self.kv[block].rows[p % BS] != want);
        }
        wrong + usize::from(self.states[slot as usize].hash != want)
    }
}

/// The token the model gives after a text of `len` tokens in request `id`.
fn answer_token(id: u64, len: usize) -> i32 {
    ((id as usize * 13 + len * 5) % 59 + 1) as i32
}

fn test_tokenizer() -> Tokenizer {
    let vocab: Vec<String> = (0..64u32).map(|i| format!("\"t{i}\":{i}")).collect();
    let json = format!(
        r#"{{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{{"type":"WordLevel","vocab":{{{}}},"unk_token":"t0"}}}}"#,
        vocab.join(",")
    );
    Tokenizer::from_bytes(json.as_bytes()).unwrap()
}

/// One row of a step: request, first position, tokens, block-table row, state slot.
pub(super) struct StepRow<'a> {
    id: u64,
    pub(super) first: usize,
    pub(super) tokens: &'a [i32],
    pub(super) table: &'a [i32],
    pub(super) slot: i32,
}

fn step_rows<'a>(inp: &'a StepInput, step: &ScheduledStep) -> Vec<StepRow<'a>> {
    let stride = inp.max_blocks_per_seq as usize;
    (0..inp.num_seqs as usize)
        .map(|i| {
            let (a, b) = (
                inp.query_start_loc[i] as usize,
                inp.query_start_loc[i + 1] as usize,
            );
            let first = inp.positions[a] as usize;
            for (j, &p) in inp.positions[a..b].iter().enumerate() {
                assert_eq!(p as usize, first + j);
            }
            StepRow {
                id: step.seqs[i].seq_id,
                first,
                tokens: &inp.token_ids[a..b],
                table: &inp.block_table[i * stride..(i + 1) * stride],
                slot: inp.state_slots[i],
            }
        })
        .collect()
}

impl Sim {
    pub(super) fn new(p: Setup) -> Self {
        let kv = PagedKvPool::new(p.blocks, BS, true).with_dcp_size(p.dcp);
        let (k, conc) = (p.k, p.max_conc);
        let mut s = ContinuousScheduler::new(
            kv,
            p.state_slots,
            conc,
            p.chunk,
            p.context,
            true,
            k,
            usize::from(k > 0),
            vec![63],
        )
        .with_model_family(ModelFamily::DeepseekV41)
        .with_answer_snapshots(0, None) // CP-46 F-6: the tests set it, never the environment
        .with_hybrid_prefix_cache(FIRST_SNAPSHOT as i32, p.snapshots)
        .with_sparse_checkpoint_policy(
            SparseCheckpointPolicy::sparse_default()
                .with_retention_interval(TOKENS_PER_PARKED_STATE),
        );
        let shape = p.layout.unwrap_or(ParkLayout {
            kv_slots_per_shard: 0,
            state_slots: 0,
            shards: p.dcp,
        });
        if p.layout.is_some() {
            s.enable_park(shape, 100);
        }
        let ranks = (0..4)
            .map(|_| RankMem {
                kv: vec![NO_BLOCK; p.blocks],
                states: vec![NO_STATE; FIRST_SNAPSHOT + p.snapshots],
                slots: ParkSlots::new(shape),
                host_kv: vec![NO_BLOCK; shape.kv_slots_per_shard],
                host_states: vec![NO_STATE; shape.state_slots],
                shadow: (p.dcp == 4 && p.k == 0).then(ShadowMem::new),
                copy: p.copy_blocks.map(CopyMem::new),
            })
            .collect();
        Self {
            s,
            ranks,
            dcp: p.dcp,
            k,
            fault: p.fault,
            graph_max: p.graph_max,
            log: Vec::new(),
            last_path: None,
            tok: test_tokenizer(),
            next_id: 1,
            live: BTreeMap::new(),
            done: BTreeMap::new(),
            n: Counts::default(),
        }
    }

    pub(super) fn submit(&mut self, chat: usize, text: Vec<i32>, answer: usize) -> u64 {
        let (tx, rx) = mpsc::unbounded_channel::<TokenOutput>();
        let id = self.next_id;
        self.next_id += 1;
        let cancel = CancellationToken::new();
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
            cancel: cancel.clone(),
            tx,
        });
        let live = Live {
            chat,
            until: text.len() + answer,
            text,
            cancel,
            _rx: rx,
            reached: 0,
            start: None,
        };
        self.live.insert(id, live);
        id
    }

    /// The user stops request `id`. Its text so far stays in `done`.
    pub(super) fn cancel(&mut self, id: u64) {
        if let Some(l) = self.live.get(&id) {
            l.cancel.cancel();
        }
    }

    fn finish(&mut self) {
        let over = |l: &Live| l.text.len() == l.until || l.cancel.is_cancelled();
        let ids: Vec<u64> = self
            .live
            .iter()
            .filter(|(_, l)| over(l))
            .map(|(&i, _)| i)
            .collect();
        for id in ids {
            let l = self.live.remove(&id).unwrap();
            let (text, start) = (l.text, l.start);
            self.done.insert(id, Finished { text, start });
        }
    }

    fn report(&mut self, wrong: usize, what: &str) {
        assert!(
            wrong == 0 || self.fault != Fault::None,
            "{wrong} wrong rows or states in {what}"
        );
        self.n.wrong += wrong;
    }

    /// Same order as `execute_rank_step` up to the forward: host copies, snapshot restores, resets.
    fn before_forward(&mut self, step: &ScheduledStep) {
        let (dcp, fault) = (self.dcp, self.fault);
        let (evict, prefetch) = (&step.hicache_evict_ops, &step.hicache_prefetch_ops);
        let refilled: Vec<i32> = prefetch.iter().map(|o| o.dst_l1_block_id as i32).collect();
        self.n.kv_out += evict
            .iter()
            .filter(|o| o.l1_block_id != HICACHE_SKIP_KV_EVICT_L1_BLOCK)
            .count();
        self.n.kv_in += prefetch.len();
        let rank0 = |o: &&HiCachePrefetchOp| owns(dcp, 0, o.dst_l1_block_id);
        self.n.kv_in_rank0 += prefetch.iter().filter(rank0).count();
        for (r, m) in self.ranks.iter_mut().enumerate() {
            if let Some(c) = m.copy.as_mut() {
                c.release(&step.released_gdn_slots);
            }
            m.copy_host(|b| owns(dcp, r, b), evict, prefetch, fault, &mut self.n);
            if let Some(s) = m.shadow.as_mut() {
                s.note_refilled(&refilled);
            }
            if let Some(c) = m.copy.as_mut() {
                let at_restore = !step.restore_gdn_copies.is_empty();
                self.n.faults += usize::from(c.note_refilled(at_restore, fault));
            }
            for &(src, dst) in &step.restore_gdn_copies {
                m.states[dst as usize] = m.states[src as usize];
            }
            for &slot in &step.input.reset_state_slots {
                m.states[slot as usize] = State {
                    hash: EMPTY,
                    ..NO_STATE
                };
            }
        }
    }

    /// `half`: the step stops in the middle and leaves garbage in all it was writing.
    fn forward(&mut self, rows: &[StepRow<'_>], decode: bool, half: bool) {
        let dcp = self.dcp;
        self.n.widest = self.n.widest.max(rows.len());
        let on_copies = self.plan_copies(rows, decode);
        let mut wrong = 0;
        for (r, m) in self.ranks.iter_mut().enumerate() {
            if let (Fault::OtherChatShadow, Some(s)) = (self.fault, m.shadow.as_mut()) {
                self.n.faults += usize::from(s.take_over(&rows[0]));
            }
            let shadow = m.shadow.as_mut().and_then(|s| s.prepare(r, rows, decode));
            if let (Some(s), Some(step), [w]) = (m.shadow.as_mut(), shadow, rows) {
                let text = &self.live[&w.id].text[..w.first + w.tokens.len()];
                let hashes: Vec<u64> = text
                    .iter()
                    .scan(EMPTY, |h, &t| {
                        *h = mix(*h, t);
                        Some(*h)
                    })
                    .collect();
                let bad = s.run(r, w, step, &hashes, half);
                self.n.shadow_reads += usize::from(w.first > 0);
                self.n.shadow_wrong += bad;
                wrong += bad;
            }
            for w in rows {
                let l = &self.live[&w.id];
                let (past, slot) = (&l.text[..w.first], w.slot as usize);
                assert_eq!(w.tokens, &l.text[w.first..w.first + w.tokens.len()]);
                wrong += m.wrong_past(|b| owns(dcp, r, b), past, w.table, w.slot);
                if on_copies {
                    let want: Vec<u64> = past
                        .iter()
                        .scan(EMPTY, |h, &t| {
                            *h = mix(*h, t);
                            Some(*h)
                        })
                        .collect();
                    let c = m.copy.as_mut().unwrap();
                    wrong += c.wrong_rows(w.slot, &want);
                    c.write(w.slot, w.first, mix(m.states[slot].hash, w.tokens[0]));
                }
                for (i, &t) in w.tokens.iter().enumerate() {
                    let p = w.first + i;
                    let hash = if half {
                        GARBAGE
                    } else {
                        mix(m.states[slot].hash, t)
                    };
                    m.states[slot] = State {
                        who: l.chat,
                        len: p + 1,
                        hash,
                    };
                    write_row(m, |b| owns(dcp, r, b), w.table, p, l.chat, hash);
                }
            }
        }
        self.report(wrong, "a step");
    }

    /// Every rank plans the copies of the step and takes the same path; then the missing blocks are
    /// fetched from the ranks that own them. Returns whether the step reads the copies.
    fn plan_copies(&mut self, rows: &[StepRow<'_>], decode: bool) -> bool {
        if self.ranks[0].copy.is_none() {
            return false;
        }
        if !decode || rows.iter().any(|w| w.first >= self.graph_max) {
            for c in self.ranks.iter_mut().filter_map(|m| m.copy.as_mut()) {
                rows.iter()
                    .for_each(|w| c.note(w.table, w.first, w.tokens.len()));
            }
            return false;
        }
        let rows: Vec<DecodeRow<'_>> = rows
            .iter()
            .map(|w| DecodeRow {
                slot: w.slot,
                pos: w.first,
                table: w.table,
            })
            .collect();
        let mut plans: Vec<_> = self
            .ranks
            .iter_mut()
            .filter_map(|m| m.copy.as_mut())
            .map(|c| c.plan(&rows))
            .collect();
        let plan = plans.pop().unwrap();
        assert!(plans.iter().all(|p| *p == plan), "one path on all ranks");
        let pos: Vec<usize> = rows.iter().map(|r| r.pos).collect();
        let slots: Vec<i32> = rows.iter().map(|r| r.slot).collect();
        let path = plan.as_ref().err().copied();
        let blocks = plan.as_ref().map_or(0, Vec::len);
        if path != self.last_path || blocks > 0 {
            let how = path.unwrap_or("copies");
            self.log.push(format!(
                "{how}: fetch {blocks}, slots {slots:?}, positions {pos:?}"
            ));
        }
        self.last_path = path;
        let Ok(fetch) = plan else {
            self.n.pool_steps += 1;
            return false;
        };
        self.n.copy_steps += 1;
        self.n.fetched += fetch.len();
        for (vb, cb) in fetch {
            let owner = &self.ranks[vb as usize % self.dcp];
            let mut b = owner.kv[vb as usize];
            if self.fault == Fault::OtherChatCopy {
                let other = owner
                    .kv
                    .iter()
                    .find(|o| o.at == b.at && o.who != b.who && o.rows != b.rows);
                self.n.faults += usize::from(other.is_some());
                b = *other.unwrap_or(&b);
            }
            for c in self.ranks.iter_mut().filter_map(|m| m.copy.as_mut()) {
                c.fill(cb, b);
            }
        }
        true
    }

    fn after_forward(&mut self, step: &ScheduledStep) {
        for m in &mut self.ranks {
            for &(src, dst) in &step.save_gdn_copies {
                m.states[dst as usize] = m.states[src as usize];
            }
        }
    }

    /// One drafting round: `K + 1` verify rows per request, each with its own output state slot.
    fn round(&mut self, w: &ScheduledMtpRound) {
        let r0 = &w.round;
        let (rows, stride) = (r0.num_seqs as usize, r0.max_blocks_per_seq as usize);
        let (k, dcp, fault) = (r0.mtp_steps as usize, self.dcp, self.fault);
        self.n.widest = self.n.widest.max(rows);
        let (mut drafts, mut verify, mut good) = (Vec::new(), Vec::new(), Vec::new());
        for (i, id) in w.seq_ids.iter().enumerate() {
            let len = self.live[id].text.len();
            assert_eq!(r0.base_kv_lens[i] as usize + 1, len);
            assert_eq!(r0.last_accepted_tokens[i], self.live[id].text[len - 1]);
            // The first `g` drafts are right, the others are rejected.
            let g = (len + *id as usize) % (k + 1);
            let v: Vec<i32> = (0..=k).map(|j| answer_token(*id, len + j)).collect();
            drafts.extend((0..k).map(|j| v[j] + i32::from(j >= g)));
            verify.extend(v);
            good.push(g);
        }
        let mut wrong = 0;
        for (r, m) in self.ranks.iter_mut().enumerate() {
            let own = |b: usize| owns(dcp, r, b);
            let (evict, prefetch) = (&w.hicache_evict_ops, &w.hicache_prefetch_ops);
            m.copy_host(own, evict, prefetch, fault, &mut self.n);
            for (i, id) in w.seq_ids.iter().enumerate() {
                let l = &self.live[id];
                let table = &r0.block_table[i * stride..(i + 1) * stride];
                let base = r0.base_kv_lens[i] as usize;
                wrong += m.wrong_past(own, &l.text[..base], table, r0.state_slots[i]);
                let mut state = m.states[r0.state_slots[i] as usize].hash;
                for j in 0..=k {
                    let t = if j == 0 {
                        l.text[base]
                    } else {
                        drafts[i * k + j - 1]
                    };
                    state = mix(state, t);
                    let out = r0.out_state_slots[i * (k + 1) + j] as usize;
                    m.states[out] = State {
                        who: l.chat,
                        len: base + j + 1,
                        hash: state,
                    };
                    write_row(m, own, table, base + j, l.chat, state);
                }
            }
        }
        self.report(wrong, "a drafting round");
        self.n.rounds += 1;
        self.s
            .commit_mtp_round(w, &drafts, &verify, None, &self.tok);
        for (i, id) in w.seq_ids.iter().enumerate() {
            let l = self.live.get_mut(id).unwrap();
            let n = (good[i] + 1).min(l.until - l.text.len());
            l.text.extend(&verify[i * (k + 1)..i * (k + 1) + n]);
        }
    }

    /// Tokens the step gives; appended to the texts of the requests that answer.
    fn sample(&mut self, step: &ScheduledStep) -> Vec<i32> {
        let rows = step_rows(&step.input, step);
        let mut out = Vec::new();
        for (w, meta) in rows.iter().zip(&step.seqs) {
            let next = answer_token(w.id, w.first + w.tokens.len());
            out.push(next);
            if meta.produces_output {
                self.live.get_mut(&w.id).unwrap().text.push(next);
            }
        }
        out
    }

    /// `plan_lookahead`: may the GPU start the next decode step before this one is committed?
    fn runs_ahead(&self, step: &ScheduledStep) -> bool {
        self.k == 0
            && step.input.is_pure_decode
            && step.restore_gdn_copies.is_empty()
            && step.save_gdn_copies.is_empty()
            && step.hicache_evict_ops.is_empty()
            && step.hicache_prefetch_ops.is_empty()
            && self.s.running_count() == step.seqs.len()
            && self.s.waiting_count() == 0
            && step.input.seq_lens.iter().all(|&l| {
                !(l as usize).is_multiple_of(BS) && !self.s.answer_snapshot_due(l as usize + 1)
            })
            && step.seqs.iter().all(|m| {
                let l = &self.live[&m.seq_id];
                l.until - l.text.len() >= 2
            })
    }

    /// Schedules and runs one step. `stop`: requests the user stops while this step runs; a prefill step
    /// all of whose requests are stopped ends half-way. `false`: nothing left to do.
    pub(super) fn step(&mut self, stop: &[u64]) -> bool {
        let Some(work) = self.s.schedule_next() else {
            assert_eq!(self.s.running_count() + self.s.waiting_count(), 0);
            stop.iter().for_each(|&id| self.cancel(id));
            self.finish();
            return false;
        };
        let mut step = match work {
            ScheduledWork::MtpRound(w) => {
                stop.iter().for_each(|&id| self.cancel(id));
                self.round(&w);
                self.finish();
                return true;
            }
            ScheduledWork::Standard(step) => step,
        };
        self.before_forward(&step);
        let back = step
            .hicache_prefetch_ops
            .iter()
            .any(|o| o.dst_gdn_snapshot_slot.is_some());
        self.n.beside += usize::from(back && self.s.running_count() > 1);
        for w in step_rows(&step.input, &step) {
            let l = self.live.get_mut(&w.id).unwrap();
            l.start.get_or_insert(w.first);
            self.n.preempted += usize::from(w.first < l.reached);
            l.reached = w.first + w.tokens.len();
        }
        stop.iter().for_each(|&id| self.cancel(id));
        if !step.input.is_pure_decode && self.s.all_step_seqs_cancelled(&step) {
            let rows = step_rows(&step.input, &step);
            self.forward(&rows, false, true);
            self.n.aborted += 1;
            if self.fault == Fault::CommitAborted {
                self.n.faults += 1;
                self.after_forward(&step);
                let tokens = self.sample(&step);
                self.s.commit_step(&step, &tokens, &self.tok);
            } else {
                self.s.commit_aborted_step(&step);
            }
            self.finish();
            return true;
        }
        let rows = step_rows(&step.input, &step);
        self.forward(&rows, step.input.is_pure_decode, false);
        self.after_forward(&step);
        // The GPU runs ahead: it computes the next decode step before the scheduler knows it. The ops of
        // that step (`requeue_unexecuted_step_ops`) go to the step after it.
        loop {
            let ahead = self.runs_ahead(&step);
            let tokens = self.sample(&step);
            if ahead {
                let next: Vec<StepRow<'_>> = step_rows(&step.input, &step)
                    .into_iter()
                    .zip(tokens.chunks(1))
                    .map(|(w, t)| StepRow {
                        first: w.first + 1,
                        tokens: t,
                        ..w
                    })
                    .collect();
                self.forward(&next, true, false);
                self.n.lookahead += 1;
            }
            self.s.commit_step(&step, &tokens, &self.tok);
            if !ahead {
                break;
            }
            let ran: Vec<u64> = step.seqs.iter().map(|s| s.seq_id).collect();
            match self.s.schedule_next() {
                Some(ScheduledWork::Standard(mut n1)) => {
                    assert!(n1.input.is_pure_decode && n1.hicache_prefetch_ops.is_empty());
                    assert!(n1.seqs.iter().all(|s| ran.contains(&s.seq_id)));
                    assert!(n1.restore_gdn_copies.is_empty() && n1.save_gdn_copies.is_empty());
                    let deferred = requeue_unexecuted_step_ops(&mut self.s, &mut n1);
                    self.n.deferred += usize::from(deferred);
                    step = n1;
                    if deferred || step.seqs.len() != ran.len() {
                        let tokens = self.sample(&step);
                        self.s.commit_step(&step, &tokens, &self.tok);
                        break;
                    }
                }
                Some(ScheduledWork::MtpRound(_)) => unreachable!("no drafting here"),
                None => break,
            }
        }
        self.finish();
        true
    }

    /// Runs until every request is over and checks that nothing stays pinned.
    pub(super) fn drain(&mut self) {
        while self.step(&[]) {}
        assert!(self.live.is_empty(), "a request never ended");
        assert_eq!(self.s.kv_blocks_free(), self.s.kv_blocks_total());
    }
}

fn write_row(
    m: &mut RankMem,
    owns: impl Fn(usize) -> bool,
    table: &[i32],
    p: usize,
    who: usize,
    hash: u64,
) {
    let block = table[p / BS] as usize;
    if owns(block) {
        let b = &mut m.kv[block];
        (b.at, b.who) = (p / BS, who);
        b.rows[p % BS] = hash;
    }
}
