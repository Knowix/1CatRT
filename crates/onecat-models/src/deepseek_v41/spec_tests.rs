// SPDX-License-Identifier: Apache-2.0
// CPU tests of DeepSeek-V4.1 single-node speculative decoding (optb/spec): selector, slot
// hand-over against a scheduler model, verify-step layout, counters, and a host-only greedy
// equality check (toy target) through the real drafter + sync bookkeeping.

use std::collections::{BTreeMap, VecDeque};

use super::*;

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let m: BTreeMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k| m.get(k).cloned()
}

#[test]
fn selector_is_off_by_default_and_validated_when_on() {
    let off = SpecConfig::parse(env(&[])).unwrap();
    assert_eq!(off.mode, SpecMode::Off);
    for v in ["", "off", "0", " off "] {
        assert_eq!(
            SpecConfig::parse(env(&[(ENV_SPEC, v)])).unwrap().mode,
            SpecMode::Off
        );
    }
    // K is not read while off, even when malformed.
    let off = SpecConfig::parse(env(&[(ENV_SPEC_K, "banana")])).unwrap();
    assert_eq!(off.mode, SpecMode::Off);
    assert!(SpecConfig::parse(env(&[(ENV_SPEC, "eagle")])).is_err());

    let on = SpecConfig::parse(env(&[(ENV_SPEC, "ngram")])).unwrap();
    assert_eq!(
        on,
        SpecConfig {
            mode: SpecMode::Ngram,
            k: DEFAULT_SPEC_K,
            log_every: DEFAULT_LOG_EVERY,
            lookup: None,
            host_k: None,
        }
    );
    let on = SpecConfig::parse(env(&[
        (ENV_SPEC, "ngram"),
        (ENV_SPEC_K, "5"),
        (ENV_SPEC_LOG, "0"),
    ]))
    .unwrap();
    assert_eq!((on.k, on.log_every), (5, 0));
    for bad in ["0", "6", "-1", "x"] {
        assert!(
            SpecConfig::parse(env(&[(ENV_SPEC, "ngram"), (ENV_SPEC_K, bad)])).is_err(),
            "K={bad}"
        );
    }
    assert_eq!(
        SpecConfig::parse(env(&[(ENV_SPEC, "dspark")]))
            .unwrap()
            .mode,
        SpecMode::Dspark
    );
}

#[test]
fn build_refuses_what_the_eager_single_stage_path_does_not_cover() {
    let cfg = |m: &str| SpecConfig::parse(env(&[(ENV_SPEC, m)])).unwrap();
    assert!(
        Dsv41Spec::build(cfg("off"), 0, 1, 76, true, false)
            .unwrap()
            .is_none()
    );
    // dspark: refused unless the GPU-window switch is set; at most DSPARK_MAX_DRAFT_BATCH seqs.
    let e = Dsv41Spec::build_with(cfg("dspark"), 0, 1, 76, true, false, env(&[]))
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains(ENV_SPEC_DSPARK_ALLOW), "{e}");
    let allow = [(ENV_SPEC_DSPARK_ALLOW, "1")];
    assert!(
        Dsv41Spec::build_with(
            cfg("dspark"),
            0,
            1,
            76,
            true,
            false,
            env(&[(ENV_SPEC_DSPARK_ALLOW, "0")])
        )
        .is_err()
    );
    assert!(Dsv41Spec::build_with(cfg("dspark"), 0, 17, 76, true, false, env(&allow)).is_err());
    assert!(Dsv41Spec::build_with(cfg("dspark"), 0, 16, 76, true, true, env(&allow)).is_err());
    let d = Dsv41Spec::build_with(cfg("dspark"), 0, 16, 76, true, false, env(&allow))
        .unwrap()
        .unwrap();
    assert_eq!(d.cfg.mode, SpecMode::Dspark);
    assert!(d.pending_prefill_ctx.is_none());
    assert!(Dsv41Spec::build(cfg("ngram"), 0, 1, 76, false, false).is_err());
    assert!(Dsv41Spec::build(cfg("ngram"), 0, 1, 76, true, true).is_err());
    let s = Dsv41Spec::build(cfg("ngram"), 0, 1, 76, true, false)
        .unwrap()
        .unwrap();
    // max_batch 1, K 3: 1 + 2 + 1 * 4 logical active slots, prefix slots after the dummy.
    assert_eq!(s.slots.logical_usable(), 7);
    assert_eq!(s.slots.logical_prefix_start(), 8);
    assert_eq!(s.slots.translate(8), 2); // first prefix slot -> phys prefix_slot_start (max_batch + 1)
    assert_eq!(s.slots.translate(7), 1); // logical dummy -> phys dummy_state_slot (max_batch)
}

fn round_input(state: &[i32], cands: &[i32], k: usize, mtp: &[i32]) -> MtpRoundInput {
    let b = state.len();
    MtpRoundInput {
        num_seqs: b as i32,
        mtp_steps: k as i32,
        last_accepted_tokens: vec![7; b],
        base_kv_lens: vec![10; b],
        verify_slot_mapping: vec![0; b * (k + 1)],
        block_table: vec![0; b],
        max_blocks_per_seq: 1,
        max_kv_len: 16,
        state_slots: state.to_vec(),
        out_state_slots: cands.to_vec(),
        mtp_seq_slots: mtp.to_vec(),
        materialize_logits: false,
        rope_pos_deltas: Vec::new(),
        host_drafts: Vec::new(),
    }
}

fn sync_input(accept: &[i32], k: usize, mtp: &[i32]) -> MtpSyncInput {
    MtpSyncInput {
        num_seqs: accept.len() as i32,
        mtp_steps: k as i32,
        sync_tokens: vec![0; accept.len() * (k + 1)],
        accept_indices: accept.to_vec(),
        mtp_seq_slots: mtp.to_vec(),
        bucket_size: None,
    }
}

fn empty_step() -> StepInput {
    StepInput {
        token_ids: Vec::new(),
        positions: Vec::new(),
        slot_mapping: Vec::new(),
        block_table: Vec::new(),
        max_blocks_per_seq: 0,
        seq_lens: Vec::new(),
        query_start_loc: Vec::new(),
        state_slots: Vec::new(),
        reset_state_slots: Vec::new(),
        logit_token_indices: Vec::new(),
        num_seqs: 0,
        num_tokens: 0,
        max_q_len: 0,
        max_kv_len: 0,
        is_pure_decode: false,
        prompt_skip: Default::default(),
        mtp_shifted_tokens: Vec::new(),
        mtp_seq_slots: Vec::new(),
        mtp_produces_output: Vec::new(),
        engram_prefix_seeds: Vec::new(),
        vision_inputs: Vec::new(),
        mrope_positions: None,
        rope_pos_deltas: Vec::new(),
        lora_adapter_ids: Vec::new(),
    }
}

fn prefill_input(state: &[i32], reset: &[i32]) -> StepInput {
    StepInput {
        state_slots: state.to_vec(),
        reset_state_slots: reset.to_vec(),
        num_seqs: state.len() as i32,
        ..empty_step()
    }
}

/// Scheduler model (commit.rs semantics): one logical slot per sequence; each round takes K+1
/// candidates from the free list, the winner becomes the sequence's slot, the old slot and the
/// losers go back. A sequence keeps its physical slot (= its state) for its whole life.
#[test]
fn physical_slot_follows_its_sequence_through_rounds_finishes_and_abandons() {
    let (max_batch, k) = (3usize, 3usize);
    let k1 = k + 1;
    let mut slots = SpecSlots::new(max_batch, k, 8);
    let mut free: VecDeque<i32> = (0..slots.logical_usable() as i32).collect();
    // (logical slot, phys at admission, mtp slot)
    let mut seqs: Vec<(i32, i32, i32)> = Vec::new();
    let mut rng = 0x9e37_79b9_u64;
    let mut next = |n: u64| {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (rng >> 33) % n
    };
    let mut released_pending: Vec<i32> = Vec::new();
    for step in 0..4000 {
        // Admit up to max_batch sequences (prefill step with reset slots).
        if seqs.len() < max_batch && next(3) == 0 {
            let log = free.pop_front().unwrap();
            slots.release(&released_pending);
            released_pending.clear();
            let mapped = slots
                .map_step_input(&prefill_input(&[log], &[log]))
                .unwrap();
            assert_eq!(mapped.reset_state_slots, mapped.state_slots);
            let phys = mapped.state_slots[0];
            assert!(
                (0..max_batch as i32).contains(&phys),
                "step {step}: phys {phys}"
            );
            assert!(seqs.iter().all(|s| s.1 != phys), "phys {phys} shared");
            let mtp = (0..max_batch as i32)
                .find(|m| seqs.iter().all(|s| s.2 != *m))
                .unwrap();
            seqs.push((log, phys, mtp));
            slots.check().unwrap();
            continue;
        }
        if seqs.is_empty() {
            continue;
        }
        // One spec round over every sequence.
        slots.release(&released_pending);
        released_pending.clear();
        let state: Vec<i32> = seqs.iter().map(|s| s.0).collect();
        let mtp: Vec<i32> = seqs.iter().map(|s| s.2).collect();
        let mut cands = Vec::new();
        for _ in 0..seqs.len() * k1 {
            cands.push(free.pop_front().unwrap());
        }
        let phys = slots
            .begin_round(&round_input(&state, &cands, k, &mtp))
            .unwrap();
        let want: Vec<i32> = seqs.iter().map(|s| s.1).collect();
        assert_eq!(
            phys, want,
            "step {step}: round must run on each sequence's own state"
        );
        let accept: Vec<i32> = (0..seqs.len()).map(|_| next(k1 as u64) as i32).collect();
        // Finish some sequences on this round.
        let finished: Vec<bool> = (0..seqs.len()).map(|_| next(8) == 0).collect();
        let all_finished = finished.iter().all(|&f| f);
        let sync_mtp: Vec<i32> = mtp
            .iter()
            .zip(&finished)
            .map(|(&m, &f)| if f { -1 } else { m })
            .collect();
        // Scheduler commit.
        let mut survivors = Vec::new();
        for (i, s) in seqs.iter().enumerate() {
            let chosen = cands[i * k1 + accept[i] as usize];
            free.push_back(s.0);
            for (t, &c) in cands[i * k1..(i + 1) * k1].iter().enumerate() {
                if t != accept[i] as usize {
                    free.push_back(c);
                }
            }
            if finished[i] {
                released_pending.push(chosen);
                free.push_back(chosen);
            } else {
                survivors.push((chosen, s.1, s.2));
            }
        }
        if all_finished && next(2) == 0 {
            // The scheduler sends no sync when nobody survived: an abandoned round.
            seqs = survivors;
            continue;
        }
        let commit = slots
            .commit_sync(&sync_input(&accept, k, &sync_mtp))
            .unwrap()
            .unwrap();
        assert_eq!(commit.accept_idx, accept);
        assert_eq!(commit.k1, k1);
        for (i, &f) in finished.iter().enumerate() {
            assert_eq!(commit.phys[i], if f { -1 } else { want[i] });
        }
        seqs = survivors;
        for s in &seqs {
            assert_eq!(
                slots.translate(s.0),
                s.1,
                "step {step}: winner owns the state"
            );
        }
        slots.check().unwrap();
    }
}

#[test]
fn restore_and_save_copies_map_to_physical_slots() {
    let mut slots = SpecSlots::new(2, 2, 4);
    let lp = slots.logical_prefix_start();
    // Restore prefix slot 1 into a new active logical slot 5.
    let c = slots.map_restore_copies(&[(lp + 1, 5)]).unwrap();
    assert_eq!(c.len(), 1);
    assert_eq!(c[0].0, 2 + 1 + 1); // phys prefix_slot_start = max_batch + 1, then + 1
    let phys = c[0].1;
    assert!((0..2).contains(&phys));
    let s = slots.map_save_copies(&[(5, lp + 3)]).unwrap();
    assert_eq!(s, vec![(phys, 2 + 1 + 3)]);
    // A decode step on slot 5 uses the restored state; release frees it.
    let m = slots.map_step_input(&prefill_input(&[5], &[])).unwrap();
    assert_eq!(m.state_slots, vec![phys]);
    slots.release(&[5]);
    assert_eq!(slots.translate(5), -1);
    slots.check().unwrap();
}

#[test]
fn sync_without_round_is_a_no_op_and_shape_mismatch_fails() {
    let mut slots = SpecSlots::new(1, 3, 0);
    assert!(
        slots
            .commit_sync(&sync_input(&[1], 3, &[0]))
            .unwrap()
            .is_none()
    );
    slots.map_step_input(&prefill_input(&[0], &[0])).unwrap();
    slots
        .begin_round(&round_input(&[0], &[1, 2, 3, 4], 3, &[0]))
        .unwrap();
    assert!(slots.commit_sync(&sync_input(&[1], 2, &[0])).is_err());
    assert!(
        slots
            .begin_round(&round_input(&[0], &[1, 2, 3], 3, &[0]))
            .is_err()
    );
}

#[test]
fn verify_step_layout() {
    let k = 3;
    let mut r = round_input(&[0, 1], &[2, 3, 4, 5, 6, 7, 8, 9], k, &[0, 1]);
    r.last_accepted_tokens = vec![100, 200];
    r.base_kv_lens = vec![10, 40];
    r.block_table = vec![5, 6];
    r.max_kv_len = 0;
    let drafts = [1, 2, 3, 4, 5, 6];
    let s = build_verify_step(&r, &drafts, &[1, 0]).unwrap();
    assert_eq!(s.token_ids, vec![100, 1, 2, 3, 200, 4, 5, 6]);
    assert_eq!(s.positions, vec![10, 11, 12, 13, 40, 41, 42, 43]);
    assert_eq!(s.seq_lens, vec![14, 44]);
    assert_eq!(s.query_start_loc, vec![0, 4, 8]);
    assert_eq!(s.logit_token_indices, (0..8).collect::<Vec<i32>>());
    assert_eq!(s.state_slots, vec![1, 0]);
    assert!(s.reset_state_slots.is_empty() && s.engram_prefix_seeds.is_empty());
    assert_eq!(
        (s.num_seqs, s.num_tokens, s.max_q_len, s.max_kv_len),
        (2, 8, 4, 44)
    );
    assert!(!s.is_pure_decode);
    assert!(build_verify_step(&r, &drafts[..5], &[1, 0]).is_err());
    r.rope_pos_deltas = vec![0, 3];
    assert!(build_verify_step(&r, &drafts, &[1, 0]).is_err());
}

#[test]
fn stats_count_tokens_per_round() {
    let mut s = SpecStats::default();
    s.observe_seq(3, 3);
    s.observe_seq(3, 0);
    s.observe_seq(3, 1);
    assert_eq!((s.proposed, s.accepted, s.seq_rounds), (9, 4, 3));
    assert!((s.acceptance() - 4.0 / 9.0).abs() < 1e-12);
    assert!((s.tokens_per_round() - 7.0 / 3.0).abs() < 1e-12);
    assert_eq!(s.accept_hist[..4], [1, 1, 0, 1]);
    assert!(s.summary().contains("tokens_per_round=2.3333"));
}

/// Toy target: greedy next token from the last two tokens, with a short cycle so the n-gram
/// drafter has something to find. Deterministic like a greedy verify path.
fn toy_next(hist: &[i32]) -> i32 {
    let n = hist.len();
    let (a, b) = (hist[n - 2] as i64, hist[n - 1] as i64);
    // Period 14 over 7 values from this prompt; never repeats a token back to back.
    (((a + b * 7) % 7) + 3) as i32
}

/// Spec decoding through the real drafter, slots and sync bookkeeping (scheduler semantics of
/// commit.rs, the verify rows computed by the toy target on each prefix) must emit exactly the
/// plain greedy stream. This is the host half of the GPU equality test (E1 in the test plan).
#[test]
fn spec_decoding_emits_the_plain_greedy_stream_on_a_toy_target() {
    for k in 1..=MAX_SPEC_K {
        let cfg =
            SpecConfig::parse(env(&[(ENV_SPEC, "ngram"), (ENV_SPEC_K, &k.to_string())])).unwrap();
        let mut spec = Dsv41Spec::build(cfg, 1, 1, 4, true, false)
            .unwrap()
            .unwrap();
        let prompt: Vec<i32> = vec![3, 9, 4, 4, 7, 3, 9, 4];
        let total = 200usize;

        // Plain greedy reference.
        let mut plain = prompt.clone();
        while plain.len() < prompt.len() + total {
            let t = toy_next(&plain);
            plain.push(t);
        }

        // Spec: prefill observes the prompt and the first sampled token.
        let mut free: VecDeque<i32> = (0..spec.slots.logical_usable() as i32).collect();
        let mut log_slot = free.pop_front().unwrap();
        let first = toy_next(&prompt);
        let pre = StepInput {
            token_ids: prompt.clone(),
            positions: (0..prompt.len() as i32).collect(),
            query_start_loc: vec![0, prompt.len() as i32],
            state_slots: vec![log_slot],
            reset_state_slots: vec![log_slot],
            num_seqs: 1,
            num_tokens: prompt.len() as i32,
            mtp_seq_slots: vec![0],
            mtp_produces_output: vec![true],
            ..empty_step()
        };
        let phys0 = spec.slots.map_step_input(&pre).unwrap().state_slots[0];
        spec.observe_prefill(&pre, &[first]);
        let mut out = prompt.clone();
        out.push(first);
        let mut rounds = 0usize;
        while out.len() < prompt.len() + total {
            let cands: Vec<i32> = (0..=k).map(|_| free.pop_front().unwrap()).collect();
            let mut r = round_input(&[log_slot], &cands, k, &[0]);
            r.last_accepted_tokens = vec![*out.last().unwrap()];
            r.base_kv_lens = vec![(out.len() - 1) as i32];
            let drafts = spec.draft(&r);
            assert_eq!(spec.slots.begin_round(&r).unwrap(), vec![phys0]);
            // Verify row j = target's greedy token after `out + drafts[..j]`.
            let mut ctx = out.clone();
            let mut verify = Vec::with_capacity(k + 1);
            for &d in &drafts {
                verify.push(toy_next(&ctx));
                ctx.push(d);
            }
            verify.push(toy_next(&ctx));
            let j = SpecRoundHelpers::greedy_accept_index(&drafts, &verify);
            let mut sync_tokens = vec![0i32; k + 1];
            sync_tokens[..=j].copy_from_slice(&verify[..=j]);
            out.extend_from_slice(&verify[..=j]);
            free.push_back(log_slot);
            for (t, &c) in cands.iter().enumerate() {
                if t != j {
                    free.push_back(c);
                }
            }
            log_slot = cands[j];
            let sync = MtpSyncInput {
                num_seqs: 1,
                mtp_steps: k as i32,
                sync_tokens,
                accept_indices: vec![j as i32],
                mtp_seq_slots: vec![0],
                bucket_size: None,
            };
            spec.stats.rounds += 1;
            let c = spec.sync(&sync).unwrap().unwrap();
            assert_eq!(
                (c.phys.clone(), c.accept_idx.clone()),
                (vec![phys0], vec![j as i32])
            );
            assert_eq!(spec.slots.translate(log_slot), phys0);
            rounds += 1;
        }
        out.truncate(prompt.len() + total);
        assert_eq!(out, plain, "K={k}");
        // The cycle makes the drafter useful: fewer rounds than tokens, acceptance counted.
        assert!(rounds < total, "K={k}: {rounds} rounds for {total} tokens");
        assert_eq!(spec.stats.seq_rounds as usize, rounds);
        // Once one period (14) has been emitted every draft is right, so only warm-up rounds may
        // reject: this fails if the drafter's history drifts from the emitted stream.
        let short = spec.stats.seq_rounds - spec.stats.accept_hist[k];
        assert!(
            short <= 20,
            "K={k}: {short} rounds short of K: {}",
            spec.stats.summary()
        );
        eprintln!("K={k}: {}", spec.stats.summary());
    }
}
