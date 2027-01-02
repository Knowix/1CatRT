// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — with `ONECAT_PROMPT_LOOKUP` unset the scheduler schedules exactly what it did before the switch existed.
//
// `BASELINE` was recorded by this same driver on `optb/stack-fast18` at a05be805 (before any change for #87). Every
// field of every step and round (tokens, positions, KV slots, block tables, state slots, seeds, draft widths), every
// commit result and every emitted token goes into the hash, for five setups with staggered arrivals, shared prefixes,
// greedy and sampled chats, KV pressure and cancellations.

use std::collections::HashMap;
use std::fmt::Write as _;

use onecat_kv::PagedKvPool;
use onecat_models::SpecSolo;
use tokio::sync::mpsc;

use super::super::spec_solo_tests::dummy_tokenizer;
use super::super::{ContinuousScheduler, ScheduledWork};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams, TokenOutput};

const EOS: i32 = 127;
const CHATS: u64 = 14;

/// `(setup, work items, draft rounds, FNV-1a 64 of the trace)`.
const BASELINE: [(&str, usize, usize, u64); 5] = [
    ("plain", 228, 0, 0x7898_85bf_2083_44a6),
    ("ngram-k4", 123, 80, 0x58dd_144e_77b9_f555),
    ("dynamic-k4", 123, 80, 0x242f_b3d1_5b9b_fa18),
    ("solo-multi", 200, 22, 0x5d30_bb3f_ef3d_f9df),
    ("kv-pressure", 166, 100, 0xcf1f_9418_5a46_fd4d),
];

fn mix(seed: u64) -> u64 {
    let mut x = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn token(seed: u64) -> i32 {
    (mix(seed) % 120) as i32 + 1
}

/// Chat `id`: even ids copy a span of their prompt, odd ids write unseen text; ids 4k and 4k+1 share a prefix.
fn chat(id: u64) -> (Vec<i32>, Vec<i32>) {
    let len = 40 + (mix(id) % 500) as usize;
    let mut prompt: Vec<i32> = (0..len as u64).map(|i| token(id * 1_000 + i)).collect();
    if id % 4 < 2 {
        for (i, t) in prompt.iter_mut().enumerate().take(32) {
            *t = token(77_000 + (id / 4) * 100 + i as u64);
        }
    }
    let out = (0..80u64)
        .map(|i| match id % 2 {
            0 => prompt[5 + i as usize % 30],
            _ => token(id * 1_000_000 + i),
        })
        .collect();
    (prompt, out)
}

fn request(id: u64, prompt: Vec<i32>) -> (GenerateRequest, mpsc::UnboundedReceiver<TokenOutput>) {
    let (tx, rx) = mpsc::unbounded_channel();
    let sampling = SamplingParams {
        temperature: if id.is_multiple_of(3) { 1.0 } else { 0.0 },
        max_tokens: 20 + (id as usize * 7) % 50,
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

fn setup(name: &str) -> ContinuousScheduler {
    let new = |blocks: usize, k: usize, batch: usize| {
        let kv = PagedKvPool::new(blocks, 16, true);
        ContinuousScheduler::new(kv, 40, 4, 128, 2_048, true, k, batch, vec![EOS])
    };
    match name {
        "plain" => new(2_048, 0, 0),
        "ngram-k4" => new(2_048, 4, 4)
            .with_spec_dynamic(false)
            .with_ngram_prefix_seed(true),
        "dynamic-k4" => new(2_048, 4, 4).with_spec_dynamic(true),
        "solo-multi" => new(2_048, 4, 3)
            .with_spec_dynamic(false)
            .with_spec_solo(Some(SpecSolo {
                lean: true,
                max_kv: 600,
                multi: 3,
            })),
        _ => new(70, 4, 4).with_spec_dynamic(false),
    }
}

/// Runs 14 chats that arrive one every few work items; returns `(work items, rounds, trace)`.
pub(super) fn trace(mut s: ContinuousScheduler) -> (usize, usize, String) {
    let tok = dummy_tokenizer();
    let mut out = String::new();
    let mut targets: HashMap<u64, Vec<i32>> = HashMap::new();
    let mut done: HashMap<u64, usize> = HashMap::new();
    let mut rxs = Vec::new();
    let (mut items, mut rounds, mut next, mut idle) = (0usize, 0usize, 1u64, 0usize);
    while idle < 40 {
        if next <= CHATS && (items + idle).is_multiple_of(6) {
            let (prompt, target) = chat(next);
            let (r, rx) = request(next, prompt);
            if next == 9 {
                r.cancel.cancel();
            }
            targets.insert(next, target);
            rxs.push((next, rx));
            s.enqueue(r);
            next += 1;
        }
        let at = |done: &HashMap<u64, usize>, id: u64, off: usize| {
            targets[&id][(done.get(&id).copied().unwrap_or(0) + off) % 80]
        };
        match s.schedule_next() {
            None => idle += 1,
            Some(ScheduledWork::Standard(st)) => {
                items += 1;
                let mut sampled = Vec::new();
                for m in &st.seqs {
                    sampled.push(at(&done, m.seq_id, 0));
                    if m.produces_output {
                        *done.entry(m.seq_id).or_default() += 1;
                    }
                    let _ = write!(
                        out,
                        "[{} {} {} {} {}]",
                        m.seq_id, m.seed, m.lora_slot, m.chunk_tokens, m.produces_output
                    );
                }
                // The baseline is older than `PromptSkipHint::beside_chats`, which no decision reads.
                let beside = st.input.prompt_skip.beside_chats;
                let input = format!("{:?}", st.input);
                let input = input.replacen(&format!(", beside_chats: {beside}"), "", 1);
                let _ = writeln!(
                    out,
                    "S {input} {:?} {:?} {:?} {:?}",
                    st.restore_gdn_copies,
                    st.save_gdn_copies,
                    st.released_gdn_slots,
                    st.ngram_prefix_seeds
                );
                let stats = s.commit_step(&st, &sampled, &tok);
                let _ = writeln!(
                    out,
                    "C {} {} {}",
                    stats.prefill_tokens, stats.decode_tokens, stats.finished_seqs
                );
            }
            Some(ScheduledWork::MtpRound(r)) => {
                items += 1;
                rounds += 1;
                let k = r.round.mtp_steps as usize;
                let (mut drafts, mut verify) = (Vec::new(), Vec::new());
                for (&id, &base) in r.seq_ids.iter().zip(&r.round.base_kv_lens) {
                    let good = (mix(id * 31 + base as u64) % (k as u64 + 1)) as usize;
                    for off in 0..k {
                        let t = at(&done, id, off);
                        drafts.push(if off < good { t } else { t % 120 + 1 });
                    }
                    verify.extend((0..=k).map(|off| at(&done, id, off)));
                    *done.entry(id).or_default() += good + 1;
                }
                let i = &r.round;
                let _ = writeln!(
                    out,
                    "R {:?} {} {} {:?} {:?} {:?} {:?} {} {} {:?} {:?} {:?} {} {:?} {:?} {:?} {:?}",
                    r.seq_ids,
                    i.num_seqs,
                    i.mtp_steps,
                    i.last_accepted_tokens,
                    i.base_kv_lens,
                    i.verify_slot_mapping,
                    i.block_table,
                    i.max_blocks_per_seq,
                    i.max_kv_len,
                    i.state_slots,
                    i.out_state_slots,
                    i.mtp_seq_slots,
                    i.materialize_logits,
                    i.rope_pos_deltas,
                    r.seeds,
                    r.old_gdn_slots,
                    r.released_gdn_slots
                );
                let (st, sync) = s.commit_mtp_round(&r, &drafts, &verify, Some(4), &tok);
                let _ = writeln!(
                    out,
                    "C {} {} {} {} {} {} {sync:?}",
                    st.decode_tokens,
                    st.finished_seqs,
                    st.mtp_rounds,
                    st.mtp_draft_proposed,
                    st.mtp_draft_accepted,
                    st.mtp_accepted_tokens
                );
            }
        }
    }
    for (id, mut rx) in rxs {
        let mut toks = Vec::new();
        while let Ok(o) = rx.try_recv() {
            toks.push((o.token_id, o.finish_reason.is_some()));
        }
        let _ = writeln!(out, "O {id} {toks:?}");
    }
    (items, rounds, out)
}

pub(super) fn fnv1a(text: &str) -> u64 {
    text.bytes().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn off_trace_is_identical_to_the_baseline() {
    let got = BASELINE.map(|(name, ..)| {
        let (items, rounds, text) = trace(setup(name));
        assert_eq!(text, trace(setup(name)).2, "{name}: not deterministic");
        // `PromptSkipHint::lead` is newer than the baseline; off, it must be `None` in every step.
        let text = text.replace(", lead: None", "");
        assert!(!text.contains("lead: "), "{name}: a step of two chunks");
        (name, items, rounds, fnv1a(&text))
    });
    assert_eq!(got, BASELINE);
}
