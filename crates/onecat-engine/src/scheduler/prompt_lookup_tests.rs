// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — prompt lookup through the real scheduler (`ONECAT_PROMPT_LOOKUP`), on the paper model of
// prompt_lookup_sim_tests.rs: same tokens as without it, one to eight chats, with and without a loaded drafter, pauses,
// nobody else's text, nothing leaked.

use onecat_models::{LookupCaps, lookup_tiers};
use onecat_plan::PromptLookupConfig;

use super::super::spec_solo_tests::dummy_tokenizer;
use super::super::{ContinuousScheduler, ScheduledWork};
use super::sim::{Chat, Outcome, Prices, request, run, scheduler};

fn mix(seed: u64) -> u64 {
    let x = (seed.wrapping_add(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// `n` tokens in `base..base + 50_000` without repeats worth a lookup.
fn fresh(base: i32, seed: u64, n: usize) -> Vec<i32> {
    (0..n as u64)
        .map(|i| base + (mix(seed * 1_000_003 + i) % 50_000) as i32)
        .collect()
}

/// A chat that repeats its prompt, with a word changed now and then.
fn copying(seed: u64) -> Chat {
    let prompt = fresh(0, seed, 700);
    let mut answer = prompt[100..400].to_vec();
    for i in (40..300).step_by(60) {
        answer[i] = 60_000 + i as i32;
    }
    Chat {
        prompt,
        answer,
        ..Chat::default()
    }
}

/// A chat that writes new text.
fn writing(seed: u64) -> Chat {
    Chat {
        prompt: fresh(0, seed, 700),
        answer: fresh(0, seed + 500, 300),
        ..Chat::default()
    }
}

/// A chat whose text looks like a repeat every few tokens but always goes on differently.
fn teasing(seed: u64) -> Chat {
    let gram = fresh(0, seed, 6);
    let mut prompt = fresh(0, seed + 1, 300);
    prompt.extend(&gram);
    prompt.extend(fresh(0, seed + 2, 100));
    let mut answer = Vec::new();
    for i in 0..40 {
        answer.extend(&gram);
        answer.extend(fresh(0, seed + 10 + i, 3));
    }
    Chat {
        prompt,
        answer,
        ..Chat::default()
    }
}

fn own(max_chats: usize, drafter: bool) -> LookupCaps {
    LookupCaps {
        own_rounds: true,
        drafter,
        tiers: lookup_tiers(max_chats, 7, 64),
        max_kv: usize::MAX,
        long_kv: Vec::new(),
    }
}

fn on(caps: LookupCaps) -> Option<(PromptLookupConfig, LookupCaps)> {
    Some((PromptLookupConfig::default(), caps))
}

/// The same chats with lookup off and on; the texts must be equal and nothing may stay behind.
fn both(chats: &[Chat], k: usize, caps: LookupCaps, temperature: f32) -> (Outcome, Outcome) {
    let prices = Prices::linear(0.08);
    let go = |lookup| {
        let mut s = scheduler(chats.len(), k, lookup);
        let idle = (s.kv_blocks_free(), s.free_gdn_slots.len());
        let out = run(&mut s, 1, chats, temperature, &prices);
        assert_eq!((s.running_count(), s.waiting_count()), (0, 0));
        assert_eq!((s.kv_blocks_free(), s.free_gdn_slots.len()), idle, "leak");
        out
    };
    let (off, with) = (go(None), go(on(caps)));
    for (i, c) in chats.iter().enumerate() {
        let id = i as u64 + 1;
        assert_eq!(off.tokens[&id], c.answer, "chat {id} off");
        assert_eq!(with.tokens[&id], c.answer, "chat {id} on");
    }
    (off, with)
}

#[test]
fn copying_chats_gain_at_every_concurrency() {
    for temperature in [0.0, 1.0] {
        for n in [1, 2, 3, 4, 8] {
            let chats: Vec<Chat> = (0..n).map(|i| copying(i + 1)).collect();
            let (off, with) = both(&chats, 0, own(8, false), temperature);
            assert_eq!(off.lookup.rounds + off.drafter_rounds as u64, 0);
            assert!(
                with.rate() > 1.5 * off.rate(),
                "{n} chats: {} vs {}",
                with.rate(),
                off.rate()
            );
            let l = with.lookup;
            let accepted: usize = with.copied.iter().map(|c| c.accepted).sum();
            assert_eq!(l.accepted, accepted as u64);
            assert_eq!(l.drafts, with.copied.len() as u64);
            assert!(
                l.accepted * 10 > l.proposed * 8,
                "{n} chats at T={temperature}: {l:?}"
            );
        }
    }
}

#[test]
fn few_verify_rows_narrow_the_round() {
    // 8 rows in all: 7, 3 and 1 drafts per chat for 1, 2 and 4 chats (a shape that does not exist is skipped).
    for (n, width) in [(1, 7), (2, 3), (4, 1)] {
        let chats: Vec<Chat> = (0..n).map(|i| copying(i + 1)).collect();
        let caps = LookupCaps {
            tiers: lookup_tiers(4, 7, 8),
            ..own(4, false)
        };
        let (off, with) = both(&chats, 0, caps, 0.0);
        assert!(with.rate() > 1.2 * off.rate(), "{n} chats");
        let widest = with.copied.iter().map(|c| c.drafts.len()).max();
        assert_eq!(widest, Some(width));
    }
}

#[test]
fn new_text_costs_nothing() {
    for n in [1, 2, 4] {
        let chats: Vec<Chat> = (0..n).map(|i| writing(i + 1)).collect();
        let (off, with) = both(&chats, 0, own(8, false), 1.0);
        assert_eq!(with.lookup.rounds, 0);
        assert_eq!((with.us, with.steps), (off.us, off.steps));
    }
}

#[test]
fn mixed_chats_do_not_hold_each_other_up() {
    let chats = [copying(1), writing(2), copying(3), writing(4)];
    let (off, with) = both(&chats, 0, own(4, false), 0.0);
    assert!(with.lookup.declined > 100, "{:?}", with.lookup);
    assert_eq!((with.lookup.rounds, with.us), (0, off.us));
    // `lag` does not open the gate for a chat without a repeat.
    let (cfg, caps) = on(own(4, false)).unwrap();
    let mut s = scheduler(4, 0, Some((PromptLookupConfig { lag: 1.0, ..cfg }, caps)));
    let with = run(&mut s, 1, &chats, 0.0, &Prices::linear(0.08));
    assert_eq!((with.lookup.rounds, with.us), (0, off.us));
}

/// A loaded drafter's round or a lookup for all: the four loads the gate has to tell apart. All chats write 300 tokens,
/// so none is ever alone.
#[test]
fn a_round_needs_a_repeat_in_every_writing_chat() {
    let caps = || LookupCaps {
        tiers: lookup_tiers(4, 7, 8),
        ..own(4, true)
    };
    let go = |chats: &[Chat]| {
        let chats: Vec<Chat> = chats.iter().cloned().map(|c| with_drafter(c, 1)).collect();
        let (off, with) = both(&chats, 4, caps(), 0.0);
        assert_eq!(off.lookup.rounds, 0);
        (off, with)
    };
    // Every chat has a repeat: lookups run, and every chat of a round drafts.
    for chats in [vec![copying(1)], vec![copying(1), copying(2)]] {
        let (off, with) = go(&chats);
        assert!(with.lookup.rounds > 10, "{:?}", with.lookup);
        assert_eq!(with.lookup.drafts, with.lookup.rounds * chats.len() as u64);
        assert!(with.rate() > off.rate(), "{} chats", chats.len());
    }
    // One chat has none: the drafter keeps every round, as if lookup were off.
    for chats in [
        vec![copying(1), writing(2)],
        vec![writing(1), copying(2)],
        vec![copying(1), copying(2), writing(3)],
    ] {
        let (off, with) = go(&chats);
        assert!(with.lookup.declined > 0, "{:?}", with.lookup);
        assert_eq!((with.lookup.rounds, with.lookup.drafts), (0, 0));
        assert_eq!(with.drafter_rounds, off.drafter_rounds);
        assert_eq!((with.us, with.steps), (off.us, off.steps));
    }
    // New text only: nothing to decline either.
    for chats in [vec![writing(1)], vec![writing(1), writing(2), writing(3)]] {
        let (off, with) = go(&chats);
        assert_eq!((with.lookup.rounds, with.lookup.declined), (0, 0));
        assert_eq!((with.us, with.drafter_rounds), (off.us, off.drafter_rounds));
    }
}

#[test]
fn a_copying_chat_starts_when_the_other_one_is_done() {
    let mut short = with_drafter(writing(2), 1);
    short.answer.truncate(60);
    let chats = [with_drafter(copying(1), 1), short];
    let (off, with) = both(&chats, 4, own(4, true), 0.0);
    assert!(with.lookup.rounds > 10, "{:?}", with.lookup);
    assert!(with.copied.iter().all(|c| c.seq == 1));
    assert!(with.rate() > 1.2 * off.rate());
}

#[test]
fn misses_pause_a_chat_and_bound_the_loss() {
    for n in [1u64, 2, 4] {
        let chats: Vec<Chat> = (0..n).map(|i| teasing(100 * (i + 1))).collect();
        let (off, with) = both(&chats, 0, own(4, false), 0.0);
        let l = with.lookup;
        assert_eq!(
            l.accepted,
            with.copied.iter().map(|c| c.accepted as u64).sum::<u64>()
        );
        assert!(
            with.rate() > 0.95 * off.rate(),
            "{n}: {} vs {}, {l:?}",
            with.rate(),
            off.rate()
        );
        if n == 1 {
            assert!(l.cooldowns > 0, "{l:?}");
            assert!(l.rounds < 20, "of 40 places that look like a repeat: {l:?}");
        }
    }
}

/// A drafter that gets `hit` of 4 right in every round.
fn with_drafter(mut c: Chat, hit: usize) -> Chat {
    c.drafter = [(0, (4, hit))].into();
    c
}

#[test]
fn beside_a_loaded_drafter() {
    for n in [1u64, 2, 4] {
        let chats: Vec<Chat> = (0..n).map(|i| with_drafter(copying(i + 1), 1)).collect();
        let (off, with) = both(&chats, 4, own(8, true), 0.0);
        assert!(off.drafter_rounds > 0 && with.drafter_rounds > 0);
        assert!(with.lookup.rounds > 0, "{n}");
        assert!(with.rate() > 1.2 * off.rate(), "{n} chats");
        // New text: the drafter keeps every round.
        let chats: Vec<Chat> = (0..n).map(|i| with_drafter(writing(i + 1), 1)).collect();
        let (off, with) = both(&chats, 4, own(8, true), 0.0);
        assert_eq!((with.lookup.rounds, with.us), (0, off.us));
    }
}

#[test]
fn long_repeats_replace_the_drafts_of_fused_rounds() {
    for n in [1u64, 2, 4] {
        let chats: Vec<Chat> = (0..n)
            .map(|i| match i {
                1 => with_drafter(writing(i + 1), 1),
                _ => with_drafter(copying(i + 1), 1),
            })
            .collect();
        let (off, with) = both(&chats, 4, LookupCaps::overrides(), 1.0);
        assert!(
            with.copied
                .iter()
                .all(|c| c.seq != 2 && c.drafts.len() == 4)
        );
        assert!(with.lookup.accepted > 0);
        if n != 2 {
            assert!(with.rate() > 1.2 * off.rate(), "{n} chats");
        }
        // A drafter that is always right keeps its rounds.
        let chats: Vec<Chat> = (0..n).map(|i| with_drafter(copying(i + 1), 4)).collect();
        let (off, with) = both(&chats, 4, LookupCaps::overrides(), 0.0);
        assert!(
            with.steps <= off.steps + 1,
            "{} vs {}",
            with.steps,
            off.steps
        );
    }
}

#[test]
fn a_prefix_hit_brings_no_other_text_along() {
    // Both prompts start with the same 512 tokens. Chat 1 goes on with tokens of its own range; if any of its text were
    // visible to chat 2, chat 2 would copy it at the place where the shared part ends.
    let shared = fresh(0, 1, 512);
    let mut first = Chat {
        prompt: shared.clone(),
        answer: fresh(100_000, 2, 200),
        ..Chat::default()
    };
    first.prompt.extend(fresh(100_000, 3, 64));
    first.answer.extend(&shared[400..512]);
    let mut second = Chat {
        prompt: shared.clone(),
        answer: shared[200..512].to_vec(),
        ..Chat::default()
    };
    second.prompt.extend(fresh(200_000, 4, 64));
    second.answer.extend(fresh(200_000, 5, 40));
    let mut s = scheduler(4, 0, on(own(4, false)));
    let prices = Prices::linear(0.08);
    let a = run(&mut s, 1, std::slice::from_ref(&first), 0.0, &prices);
    assert_eq!(a.tokens[&1], first.answer);
    let hits = s.prefix_cache_hit_tokens();
    let b = run(&mut s, 2, std::slice::from_ref(&second), 0.0, &prices);
    assert_eq!(b.tokens[&2], second.answer);
    assert!(s.prefix_cache_hit_tokens() >= hits + 256, "no cache hit");
    // The cached part of its own prompt is there to copy from ...
    assert!(b.lookup.accepted > 200, "{:?}", b.lookup);
    // ... and nothing of the first chat is.
    let foreign = |t: &i32| (100_000..200_000).contains(t);
    assert!(!b.copied.iter().any(|c| c.drafts.iter().any(foreign)));
    // The same with both running at once.
    let mut s = scheduler(4, 0, on(own(4, false)));
    let c = run(&mut s, 1, &[first, second], 0.0, &prices);
    let mine = c.copied.iter().filter(|c| c.seq == 2);
    assert!(mine.clone().count() > 0);
    assert!(!mine.into_iter().any(|c| c.drafts.iter().any(foreign)));
}

/// The next decode step of `s`, committed with the chats' tokens: true = a lookup round.
fn step(s: &mut ContinuousScheduler, chats: &[Chat], done: &mut [usize], ahead: bool) -> bool {
    let tok = dummy_tokenizer();
    let at = |done: &[usize], id: u64, j: usize| {
        chats[id as usize - 1].answer[done[id as usize - 1] + j]
    };
    let work = if ahead {
        s.schedule_next_ahead()
    } else {
        s.schedule_next()
    };
    match work.expect("work") {
        ScheduledWork::Standard(st) => {
            let t: Vec<i32> = st.seqs.iter().map(|m| at(done, m.seq_id, 0)).collect();
            s.commit_step(&st, &t, &tok);
            for m in &st.seqs {
                done[m.seq_id as usize - 1] += 1;
            }
            false
        }
        ScheduledWork::MtpRound(r) => {
            let k = r.round.mtp_steps as usize;
            let verify: Vec<i32> = r
                .seq_ids
                .iter()
                .flat_map(|&id| (0..=k).map(move |j| (id, j)))
                .map(|(id, j)| at(done, id, j))
                .collect();
            let before: Vec<usize> = done.to_vec();
            for (i, &id) in r.seq_ids.iter().enumerate() {
                let hit = (0..k)
                    .take_while(|&j| r.round.host_drafts[i * k + j] == at(&before, id, j))
                    .count();
                done[id as usize - 1] += hit + 1;
            }
            let host = r.round.host_drafts.clone();
            s.commit_mtp_round(&r, &host, &verify, Some(r.seq_ids.len()), &tok);
            true
        }
    }
}

#[test]
fn a_step_already_running_stays_a_plain_step() {
    // Tokens below 127 (the test tokenizer); every token of the prompt stands there once.
    let prompt: Vec<i32> = (1..100).collect();
    let chats = [Chat {
        answer: prompt[10..90].to_vec(),
        prompt,
        ..Chat::default()
    }];
    let mut s = scheduler(1, 0, on(own(1, false)));
    let (r, _rx) = request(1, chats[0].prompt.clone(), 80, 0.0);
    s.enqueue(r);
    let mut done = [0];
    // The prompt, then steps that all run ahead: a repeat is there from the fifth token on, and only marks the step after.
    for i in 0..12 {
        assert!(!step(&mut s, &chats, &mut done, i > 0));
        assert_eq!(s.lookup_due(), done[0] > 5, "after {} tokens", done[0]);
    }
    // The first step that is not running yet is the round.
    assert!(step(&mut s, &chats, &mut done, false));
    assert!(!s.lookup_due());
    assert_eq!(done[0], 12 + 8);
}

#[test]
fn requests_that_cannot_be_verified_decode_as_before() {
    // A penalty needs its own history per row, so such a chat (and a step shared with it) stays plain.
    let c = copying(1);
    let mut s = scheduler(1, 0, on(own(1, false)));
    let (mut r, _rx) = request(1, c.prompt.clone(), 100, 0.0);
    r.sampling.max_tokens = 1;
    s.enqueue(r);
    let mut done = [0];
    assert!(!step(&mut s, std::slice::from_ref(&c), &mut done, false));
    assert_eq!(s.running_count(), 0, "one token: no round at all");
    assert_eq!(s.lookup_counters().unwrap().rounds, 0);
    // Off: no counters at all.
    assert_eq!(scheduler(1, 0, None).lookup_counters(), None);
}
