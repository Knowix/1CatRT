// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — a model on paper for the prompt-lookup tests and the replay of saved answers.
//
// It drives the real scheduler the way the coordinator loop does (steps run ahead included). The "model" of a chat is
// its saved answer: whatever is drafted, the target's token at output position i is `answer[i]`. Time is a price list.

use std::collections::{BTreeMap, HashMap};

use onecat_kv::PagedKvPool;
use onecat_models::{LookupCaps, lookup_bucket};
use onecat_plan::PromptLookupConfig;
use tokio::sync::mpsc;

use super::super::{ContinuousScheduler, ScheduledMtpRound, ScheduledWork};
use super::LookupCounters;
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

#[derive(Debug, Clone, Default)]
pub(super) struct Chat {
    pub(super) prompt: Vec<i32>,
    pub(super) answer: Vec<i32>,
    /// A loaded drafter's rounds: output position -> `(drafts it verified, drafts accepted)`. Between two known
    /// positions the nearest one before counts.
    pub(super) drafter: BTreeMap<usize, (usize, usize)>,
}

impl Chat {
    fn target(&self, at: usize) -> i32 {
        self.answer[at % self.answer.len()]
    }

    fn drafter_at(&self, at: usize) -> (usize, usize) {
        let near = self.drafter.range(..=at).next_back();
        near.or_else(|| self.drafter.first_key_value())
            .map_or((1, 0), |(_, &r)| r)
    }
}

/// Step times in microseconds.
pub(super) struct Prices {
    /// Plain step by chats.
    pub(super) plain: Box<dyn Fn(usize) -> f64>,
    /// Lookup round by `(chats, verify rows)`, padding included.
    pub(super) lookup: Box<dyn Fn(usize, usize) -> f64>,
    /// The loaded drafter's round by `(chats, verify rows)`.
    pub(super) drafter: Box<dyn Fn(usize, usize) -> f64>,
    /// Most verify rows of a drafter's round.
    pub(super) drafter_rows: usize,
    /// Extra time of a plain step that was not started ahead of the last commit.
    pub(super) not_ahead: f64,
}

impl Prices {
    /// One more row costs `row` of a one-row step of 10 ms.
    pub(super) fn linear(row: f64) -> Self {
        let at = move |rows: usize| 10_000.0 * (1.0 + row * (rows as f64 - 1.0));
        Self {
            plain: Box::new(at),
            lookup: Box::new(move |_, rows| at(rows)),
            drafter: Box::new(move |_, rows| at(rows) * 1.08),
            drafter_rows: usize::MAX,
            not_ahead: 300.0,
        }
    }
}

/// One copied draft as it went to the device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Copied {
    pub(super) seq: u64,
    pub(super) drafts: Vec<i32>,
    pub(super) accepted: usize,
}

#[derive(Debug, Default)]
pub(super) struct Outcome {
    pub(super) tokens: HashMap<u64, Vec<i32>>,
    /// Decode time and the tokens it made.
    pub(super) us: f64,
    pub(super) made: usize,
    pub(super) steps: usize,
    pub(super) drafter_rounds: usize,
    pub(super) copied: Vec<Copied>,
    pub(super) lookup: LookupCounters,
}

impl Outcome {
    pub(super) fn rate(&self) -> f64 {
        self.made as f64 / self.us * 1e6
    }
}

pub(super) fn request(
    id: u64,
    prompt: Vec<i32>,
    max_tokens: usize,
    temperature: f32,
) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let sampling = SamplingParams {
        temperature,
        max_tokens,
        seed: id,
        ..SamplingParams::default()
    };
    let req = GenerateRequest {
        lora_adapter: None,
        id,
        prompt_tokens: prompt,
        vision_images: Vec::new(),
        mrope_positions: None,
        mrope_position_delta: 0,
        sampling,
        token_mask: None,
        prefix_leader_id: None,
        cancel: CancellationToken::new(),
        tx,
    };
    (req, rx)
}

/// Prompt tokens read per step: enough for all prompts at once, so that all chats write at the same time.
const CHUNK: usize = 80_000;

/// A scheduler for `chats` chats, `k` drafts by a loaded drafter (0 = none) and lookup as given.
pub(super) fn scheduler(
    chats: usize,
    k: usize,
    lookup: Option<(PromptLookupConfig, LookupCaps)>,
) -> ContinuousScheduler {
    let kv = PagedKvPool::new(16_384, 16, true);
    let slots = chats + 2 + 8 * 8 * 2;
    let (cfg, caps) = lookup.unzip();
    ContinuousScheduler::new(kv, slots, chats, CHUNK, 200_000, true, k, chats, Vec::new())
        .with_spec_dynamic(false)
        .with_prompt_lookup(cfg, caps)
}

/// Runs `chats` (ids from `first`), all sent at once, to the end.
pub(super) fn run(
    s: &mut ContinuousScheduler,
    first: u64,
    chats: &[Chat],
    temperature: f32,
    prices: &Prices,
) -> Outcome {
    let mut out = Outcome::default();
    let before = s.lookup_counters().unwrap_or_default();
    let mut rxs = Vec::new();
    for (i, c) in chats.iter().enumerate() {
        let id = first + i as u64;
        let (req, rx) = request(id, c.prompt.clone(), c.answer.len(), temperature);
        rxs.push(rx);
        out.tokens.insert(id, Vec::new());
        s.enqueue(req);
    }
    let chat = |id: u64| &chats[(id - first) as usize];
    let mut now = 0.0;
    let (mut ahead, mut idle) = (false, 0);
    while idle < 8 {
        let was_ahead = ahead;
        let work = if was_ahead {
            s.schedule_next_ahead()
        } else {
            s.schedule_next()
        };
        ahead = false;
        let Some(work) = work else {
            idle += 1;
            continue;
        };
        idle = 0;
        let (us, decode) = match &work {
            ScheduledWork::Standard(st) if st.input.is_pure_decode => {
                ahead =
                    s.running_count() == st.seqs.len() && s.waiting_count() == 0 && !s.lookup_due();
                let late = if was_ahead { 0.0 } else { prices.not_ahead };
                ((prices.plain)(st.seqs.len()) + late, true)
            }
            ScheduledWork::Standard(_) => (100_000.0, false),
            ScheduledWork::MtpRound(r) => {
                let lookup = r.round.host_drafts.iter().any(|&t| t >= 0);
                assert!(
                    !(was_ahead && lookup),
                    "a step already running became a lookup"
                );
                (round_us(s, r, &chat, &out, prices), true)
            }
        };
        now += us;
        out.steps += usize::from(decode);
        if decode {
            out.us += us;
        }
        s.set_lookup_clock(now);
        let deferred = match &work {
            ScheduledWork::Standard(st) => {
                let sampled: Vec<i32> = st
                    .seqs
                    .iter()
                    .map(|m| chat(m.seq_id).target(out.tokens[&m.seq_id].len()))
                    .collect();
                s.commit_step_fast(st, &sampled).1
            }
            ScheduledWork::MtpRound(r) => {
                let (drafts, verify) = verify_round(r, &chat, &mut out, prices);
                let bucket = Some(r.seq_ids.len());
                s.commit_mtp_round_fast(r, &drafts, &verify, bucket).2
            }
        };
        for d in &deferred {
            out.tokens.entry(d.seq_id).or_default().push(d.token_id);
        }
        if decode {
            out.made += deferred.len();
        }
        s.observe_step_timing(decode, us as u64);
    }
    out.lookup = s.lookup_counters().unwrap_or_default().since(&before);
    out
}

/// What the loaded drafter does for chat row `i`: `(drafts verified, drafts accepted)`.
fn drafter_row(c: &Chat, at: usize, k: usize, chats: usize, prices: &Prices) -> (usize, usize) {
    let (w, hit) = c.drafter_at(at);
    let w = w.min(k).min((prices.drafter_rows / chats).max(2) - 1);
    (w, hit.min(w))
}

fn round_us<'a>(
    s: &ContinuousScheduler,
    r: &ScheduledMtpRound,
    chat: &impl Fn(u64) -> &'a Chat,
    out: &Outcome,
    prices: &Prices,
) -> f64 {
    let (chats, k) = (r.seq_ids.len(), r.round.mtp_steps as usize);
    let caps = s.prompt_lookup.as_ref().map(|p| &p.caps);
    if let Some(c) = caps.filter(|c| c.own_rounds && !r.lookup_lens.is_empty()) {
        let bucket = lookup_bucket(&c.tiers, chats, k).unwrap();
        return (prices.lookup)(chats, bucket * (k + 1));
    }
    let row = |&id: &u64| drafter_row(chat(id), out.tokens[&id].len(), k, chats, prices).0 + 1;
    (prices.drafter)(chats, r.seq_ids.iter().map(row).sum())
}

/// `(drafts, target tokens)` of a round, and its copied drafts into `out`.
fn verify_round<'a>(
    r: &ScheduledMtpRound,
    chat: &impl Fn(u64) -> &'a Chat,
    out: &mut Outcome,
    prices: &Prices,
) -> (Vec<i32>, Vec<i32>) {
    let (chats, k) = (r.seq_ids.len(), r.round.mtp_steps as usize);
    let host = &r.round.host_drafts;
    assert!(host.is_empty() || host.len() == chats * k);
    out.drafter_rounds += usize::from(host.is_empty());
    let (mut drafts, mut verify) = (Vec::new(), Vec::new());
    for (i, &id) in r.seq_ids.iter().enumerate() {
        let (c, at) = (chat(id), out.tokens[&id].len());
        let want: Vec<i32> = (0..=k).map(|j| c.target(at + j)).collect();
        let row = match host.get(i * k..(i + 1) * k) {
            Some(h) if h.iter().all(|&t| t >= 0) => h.to_vec(),
            _ => {
                let (_, hit) = drafter_row(c, at, k, chats, prices);
                (0..k).map(|j| want[j] ^ i32::from(j >= hit)).collect()
            }
        };
        if r.lookup_lens.get(i).is_some_and(|&l| l > 0) {
            out.copied.push(Copied {
                seq: id,
                accepted: row.iter().zip(&want).take_while(|(a, b)| a == b).count(),
                drafts: row.clone(),
            });
        }
        drafts.extend(row);
        verify.extend(want);
    }
    (drafts, verify)
}
