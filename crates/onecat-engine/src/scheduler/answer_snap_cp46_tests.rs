// SPDX-License-Identifier: Apache-2.0
//! CP-46 regression tests for W25 answer snapshots, made from the auditor's proofs T1-T6
//! (`auditor/cp46_tests.rs`). Same setups and the same measures, now with PASS lines:
//! live snapshots per chat stay at 1-3, later turns reuse as much as early ones, no chat reads
//! more than with the switch off, an idle short chat keeps its prompt snapshot, and no slot is lost.

use super::*;

fn cp46_sched(prefix_slots: usize, every: usize, kv_blocks: usize) -> ContinuousScheduler {
    let kv = PagedKvPool::new(kv_blocks, BS, true);
    ContinuousScheduler::new(
        kv,
        ACTIVE_GDN_SLOTS,
        4,
        4096,
        262_144,
        true,
        0,
        0,
        vec![EOS],
    )
    .with_hybrid_prefix_cache(PREFIX_GDN_START, prefix_slots)
    .with_sparse_checkpoint_policy(
        SparseCheckpointPolicy::sparse_default()
            .with_retention_interval(DEFAULT_HYBRID_RETENTION_INTERVAL_TOKENS),
    )
    .with_answer_snapshots(every, Some(THINK_END))
}

/// `(endpoint, superseded, free, entries, capacity)` of the snapshot cache.
fn tiers(s: &ContinuousScheduler) -> (usize, usize, usize, usize, usize) {
    let hc = s.hybrid_cache.as_ref().unwrap();
    (
        hc.endpoint_count(),
        hc.superseded_count(),
        hc.free_gdn_slots(),
        hc.len(),
        hc.gdn_slot_capacity(),
    )
}

fn next_prompt(r: &Run, seed: i32) -> Vec<i32> {
    let mut p = r.all_tokens.clone();
    p.extend(doc(seed, 21));
    p
}

/// T1: one chat, 32 slots, 10 turns of 100 written tokens. Off keeps 1 live snapshot; on must
/// keep 1 to 3 (prompt snapshot, think point, last answer save), not one more per turn.
#[test]
fn cp46_t1_live_snapshots_of_one_chat_stay_at_one_to_three() {
    let mut off_cached = Vec::new();
    for every in [0usize, 16, 64] {
        let mut s = cp46_sched(32, every, 4096);
        let mut prompt = doc(31, 40);
        let mut live = Vec::new();
        let mut cached = Vec::new();
        for turn in 0..10u64 {
            let r = run(&mut s, turn + 1, prompt.clone(), 100, Some(30));
            let (ep, _, free, len, cap) = tiers(&s);
            assert_eq!(free + len, cap, "every={every} turn={turn}: no slot lost");
            live.push(ep);
            cached.push(r.cached_tokens);
            prompt = next_prompt(&r, 40 + turn as i32);
        }
        eprintln!("CP46-T1 every={every} live per turn {live:?} cached {cached:?}");
        if every == 0 {
            assert!(live.iter().all(|&e| e == 1), "off: {live:?}");
            off_cached = cached;
        } else {
            assert!(live.iter().all(|&e| (1..=3).contains(&e)), "on: {live:?}");
            // Every turn after the first starts deeper than the prompt snapshot (inside the answer),
            // and the lead holds to the last turn.
            for (t, &c) in cached.iter().enumerate().skip(1) {
                assert!(
                    c > off_cached[t],
                    "turn {t}: on {cached:?} off {off_cached:?}"
                );
            }
        }
    }
}

/// T2: a short chat B beside a long chat A with few slots. B's next turn reads no more than
/// with the switch off.
#[test]
fn cp46_t2_short_chat_beside_long_chat_reads_no_more_than_off() {
    for slots in [8usize, 12, 32] {
        let mut b_cached = [0usize; 2];
        for (arm, every) in [0usize, 64].into_iter().enumerate() {
            let mut s = cp46_sched(slots, every, 8192);
            let rb1 = run(&mut s, 1000, doc(77, 40), 100, Some(30));
            let mut prompt = doc(5, 3000);
            let turns = if slots >= 32 { 20 } else { 8 };
            for turn in 0..turns as u64 {
                let r = run(&mut s, turn + 1, prompt.clone(), 100, Some(30));
                prompt = next_prompt(&r, 50 + turn as i32);
            }
            let rb2 = run(&mut s, 1001, next_prompt(&rb1, 78), 4, None);
            b_cached[arm] = rb2.cached_tokens;
        }
        eprintln!("CP46-T2 slots={slots} B turn 2 cached off/on {b_cached:?}");
        assert!(b_cached[1] >= b_cached[0], "slots={slots}: {b_cached:?}");
    }
}

/// T3: a decode step that carries an answer save, committed through the PP speculative commit
/// (`commit_pp_spec_step`). Its slot must come back (F-1).
#[test]
fn cp46_t3_pp_spec_commit_returns_the_planned_slot() {
    let mut s = cp46_sched(8, 16, 512);
    let tok = dummy_tokenizer();
    let (req, _cancel, _rx) = make_req(1, doc(14, 40), 200);
    s.enqueue(req);
    let cap = s.hybrid_cache.as_ref().unwrap().gdn_slot_capacity();
    let (mut generated, mut pp_commits) = (0usize, 0usize);
    while let Some(work) = s.schedule_next() {
        let ScheduledWork::Standard(step) = work else {
            panic!("no rounds expected");
        };
        if step.input.is_pure_decode && !step.pending_gdn_saves.is_empty() && pp_commits < 6 {
            let acc: Vec<Vec<i32>> = step
                .seqs
                .iter()
                .map(|_| {
                    generated += 2;
                    vec![answer_tok(generated - 1, None), answer_tok(generated, None)]
                })
                .collect();
            s.commit_pp_spec_step(&step, &acc, None, true, &tok);
            pp_commits += 1;
            let (_, _, free, len, _) = tiers(&s);
            assert_eq!(free + len, cap, "after PP commit {pp_commits}");
            continue;
        }
        let sampled: Vec<i32> = step
            .seqs
            .iter()
            .map(|m| {
                if m.produces_output {
                    generated += 1;
                    answer_tok(generated, None)
                } else {
                    0
                }
            })
            .collect();
        s.commit_step(&step, &sampled, &tok);
    }
    assert_eq!(pp_commits, 6, "the test reached six PP commits with a save");
    let (_, _, free, len, _) = tiers(&s);
    assert_eq!(cap - free - len, 0, "LEAKED slots");
}

/// T4: five chats at once, 6 slots, one chat stopped while a step is in flight. Slots are
/// conserved after every commit and every planned save carries the hash of its own chat's tokens.
#[test]
fn cp46_t4_slots_conserved_with_cancels_and_several_chats() {
    let tok = dummy_tokenizer();
    for seed in 0..40u64 {
        let mut s = cp46_sched(6, 16, 2048);
        let cap = s.hybrid_cache.as_ref().unwrap().gdn_slot_capacity();
        let mut cancels = Vec::new();
        let mut rxs = Vec::new();
        for c in 0..5u64 {
            let (req, cancel, rx) =
                make_req(c + 1, doc((seed * 7 + c) as i32, 40 + 8 * c as usize), 150);
            s.enqueue(req);
            cancels.push(cancel);
            rxs.push(rx);
        }
        let (mut n, mut steps) = (seed as usize, 0u64);
        let mut tokens: std::collections::HashMap<u64, Vec<i32>> = Default::default();
        while let Some(work) = s.schedule_next() {
            let ScheduledWork::Standard(step) = work else {
                panic!("no rounds expected");
            };
            steps += 1;
            if steps == 20 + seed % 60 {
                cancels[(seed % 5) as usize].cancel();
            }
            for q in &s.running {
                tokens.insert(q.req.id, q.all_tokens.clone());
            }
            let planned: Vec<(u64, usize, u64)> = step
                .pending_gdn_saves
                .iter()
                .map(|&(id, tc, _, h, _)| (id, tc, h))
                .collect();
            let sampled: Vec<i32> = step
                .seqs
                .iter()
                .map(|_| {
                    n += 1;
                    answer_tok(n, Some(n % 97))
                })
                .collect();
            s.commit_step(&step, &sampled, &tok);
            let hc = s.hybrid_cache.as_ref().unwrap();
            for (id, tc, h) in planned {
                assert_eq!(
                    h,
                    hash_of(&tokens[&id][..tc]),
                    "hash of the chat's own tokens"
                );
                if let Some(e) = hc.get(h) {
                    assert_eq!(e.token_count, tc);
                }
            }
            assert_eq!(
                hc.free_gdn_slots() + hc.len(),
                cap,
                "seed {seed} step {steps}"
            );
        }
    }
}

/// Five chats taking turns: tokens read again, per turn and chat.
fn five_chats(every: usize, slots: usize, long0: bool, turns: usize) -> (Vec<[usize; 5]>, usize) {
    let mut s = cp46_sched(slots, every, 16_384);
    let mut prompts: Vec<Vec<i32>> = (0..5)
        .map(|c| doc(100 + c, if long0 && c == 0 { 6000 } else { 200 }))
        .collect();
    let mut reread = vec![[0usize; 5]; turns];
    let mut id = 0u64;
    for (t, row) in reread.iter_mut().enumerate() {
        for (c, (p, cell)) in prompts.iter_mut().zip(row.iter_mut()).enumerate() {
            id += 1;
            let r = run(&mut s, id, p.clone(), 300, Some(100));
            *cell = p.len() - r.cached_tokens;
            *p = next_prompt(&r, 1000 + (t as i32) * 5 + c as i32);
        }
    }
    let (ep, _, free, len, cap) = tiers(&s);
    assert_eq!(free + len, cap, "no slot lost");
    (reread, ep)
}

/// T5: five chats, 10 turns each (at least 8), 32 slots. On: no chat reads more than off in any
/// turn, the last turns reuse as much as the second, and live snapshots stay at 3 per chat.
#[test]
fn cp46_t5_five_chats_ten_turns_keep_their_gain() {
    for long0 in [false, true] {
        let (off, _) = five_chats(0, 32, long0, 10);
        let (on, live) = five_chats(64, 32, long0, 10);
        eprintln!(
            "CP46-T5 long0={long0} off turn2 {:?} turn10 {:?}",
            off[1], off[9]
        );
        eprintln!(
            "CP46-T5 long0={long0} on  turn2 {:?} turn10 {:?} live {live}",
            on[1], on[9]
        );
        for t in 0..10 {
            for c in 0..5 {
                assert!(
                    on[t][c] <= off[t][c],
                    "turn {} chat {c}: {:?} vs {:?}",
                    t + 1,
                    on[t],
                    off[t]
                );
            }
        }
        for c in 0..5 {
            assert!(
                on[9][c] <= on[1][c],
                "chat {c}: turn 10 {:?} vs turn 2 {:?}",
                on[9],
                on[1]
            );
            assert!(2 * on[9][c] <= off[9][c], "chat {c}: gain kept at turn 10");
        }
        assert!(live <= 15, "live snapshots {live} for 5 chats");
    }
}

/// T6: 32 slots; a short chat idles while four long chats take 10 turns each. It keeps its
/// prompt snapshot: its next turn reads no more than with the switch off.
#[test]
fn cp46_t6_idle_short_chat_keeps_its_prompt_snapshot() {
    let mut cached = [0usize; 2];
    for (arm, every) in [0usize, 64].into_iter().enumerate() {
        let mut s = cp46_sched(32, every, 32_768);
        let rb1 = run(&mut s, 9000, doc(77, 200), 300, Some(100));
        let mut prompts: Vec<Vec<i32>> = (0..4).map(|c| doc(100 + c, 3000)).collect();
        let mut id = 0u64;
        for t in 0..10 {
            for (c, p) in prompts.iter_mut().enumerate() {
                id += 1;
                let r = run(&mut s, id, p.clone(), 300, Some(100));
                *p = next_prompt(&r, 1000 + t * 5 + c as i32);
            }
        }
        cached[arm] = run(&mut s, 9001, next_prompt(&rb1, 78), 4, None).cached_tokens;
    }
    eprintln!("CP46-T6 short chat turn 2 cached off/on {cached:?}");
    assert!(cached[0] > 0 && cached[1] >= cached[0], "{cached:?}");
}

/// ON-1 bookkeeping: a restore demotes the other live snapshots of the request that saved the
/// restored one, and only those; a fallback to the think point demotes the dead answer end.
#[test]
fn cp46_restore_demotes_only_the_saving_requests_other_snapshots() {
    let mut s = cp46_sched(32, 64, 4096);
    let other = run(&mut s, 50, doc(3, 120), 100, Some(30));
    let (ep_other, ..) = tiers(&s);
    let r1 = run(&mut s, 1, doc(31, 40), 100, Some(30));
    let (ep_both, ..) = tiers(&s);
    assert!(ep_both > ep_other);
    // Turn 2 of chat 1 keeps only the think part of the answer (the client dropped the rest).
    let think_end = r1.all_tokens.iter().position(|&t| t == THINK_END).unwrap();
    let mut p2 = r1.all_tokens[..=think_end + 20].to_vec();
    p2.extend(doc(99, 30));
    let r2 = run(&mut s, 2, p2, 4, None);
    assert!(
        r2.cached_tokens >= 64,
        "restored at the think point: {}",
        r2.cached_tokens
    );
    let (ep_after, ..) = tiers(&s);
    // Chat 50 keeps its own snapshots; chat 1 keeps at most its new prompt snapshot plus one.
    assert!(ep_after <= ep_other + 2, "{ep_other} {ep_both} {ep_after}");
    let r50 = run(&mut s, 51, next_prompt(&other, 7), 4, None);
    assert!(
        r50.cached_tokens >= 160,
        "chat 50 still restores deep: {}",
        r50.cached_tokens
    );
    assert!(s.answer_owners.records() <= 3);
}
