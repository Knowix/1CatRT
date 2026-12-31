// SPDX-License-Identifier: Apache-2.0
// 1CatRT — N chat slots over one KV pool that holds a single 786K context (issue #89): every slot decodes at
// once, a further chat waits for a slot, and a chat count above the shared-draft limit falls back to plain steps.

use onecat_kv::PagedKvPool;
use onecat_models::SpecSolo;
use onecat_plan::ModelFamily;

use super::spec_solo_tests::{dummy_tokenizer, req};
use super::{ContinuousScheduler, ScheduledWork};

const CTX: usize = 786_432;
const BLOCK: usize = 16;
const K: usize = 4;

fn sched(slots: usize, multi: usize) -> ContinuousScheduler {
    let solo = SpecSolo {
        lean: true,
        max_kv: 16_384,
        multi,
    };
    let kv = PagedKvPool::new(CTX / BLOCK, BLOCK, true);
    let states = slots + 2 + slots * (K + 1);
    let batch = SpecSolo::draft_batch(Some(solo), slots);
    ContinuousScheduler::new(kv, states, slots, 4_096, CTX, false, K, batch, vec![127])
        .with_model_family(ModelFamily::DeepseekV41)
        .with_spec_dynamic(false)
        .with_spec_solo(Some(solo))
}

/// Runs `steps` work items and returns the widest plain decode step and the widest draft round.
fn widest(s: &mut ContinuousScheduler, steps: usize) -> (usize, usize) {
    let tok = dummy_tokenizer();
    let (mut plain, mut round) = (0, 0);
    for _ in 0..steps {
        match s.schedule_next() {
            Some(ScheduledWork::Standard(st)) => {
                if st.input.is_pure_decode {
                    plain = plain.max(st.seqs.len());
                }
                s.commit_step(&st, &vec![10; st.seqs.len()], &tok);
            }
            Some(ScheduledWork::MtpRound(r)) => {
                let b = r.seq_ids.len();
                round = round.max(b);
                s.commit_mtp_round(&r, &vec![20; b * K], &vec![20; b * (K + 1)], Some(b), &tok);
            }
            None => break,
        }
    }
    (plain, round)
}

#[test]
fn long_chats_take_every_slot_without_a_queue() {
    for slots in [2usize, 4, 6] {
        // Together 600K tokens of a 786K pool: no slot reserves a full context.
        let mut s = sched(slots, 1);
        let mut keep = Vec::new();
        for id in 1..=slots as u64 {
            let (r, rx) = req(id, 600_000 / slots, 4_000);
            keep.push(rx);
            s.enqueue(r);
        }
        widest(&mut s, 1);
        assert_eq!((s.running_count(), s.waiting_count()), (slots, 0));
    }
}

#[test]
fn every_slot_decodes_in_one_step() {
    for slots in [2usize, 4, 6] {
        let mut s = sched(slots, 1);
        let mut keep = Vec::new();
        for id in 1..=slots as u64 {
            let (r, rx) = req(id, 2_000, 1_000);
            keep.push(rx);
            s.enqueue(r);
        }
        let (plain, round) = widest(&mut s, 80);
        assert_eq!((s.running_count(), s.waiting_count()), (slots, 0));
        assert_eq!(plain, slots, "one plain step holds all {slots} chats");
        assert!(round <= 1, "shared drafting is off");
    }
}

#[test]
fn four_short_chats_draft_together_and_a_fifth_waits_for_a_slot() {
    let mut s = sched(4, 4);
    let mut keep = Vec::new();
    for id in 1..=5 {
        let (r, rx) = req(id, 64, 400);
        keep.push(rx);
        s.enqueue(r);
    }
    let (_, round) = widest(&mut s, 30);
    assert_eq!((s.running_count(), s.waiting_count()), (4, 1));
    assert_eq!(round, 4);
    // The first four finish; the fifth gets a slot and runs.
    let (_, _) = widest(&mut s, 2_000);
    assert_eq!((s.running_count(), s.waiting_count()), (0, 0));
}

#[test]
fn more_writers_than_a_round_holds_share_plain_steps() {
    let slots = SpecSolo::MULTI_MAX_WRITERS + 2;
    let mut s = sched(slots, SpecSolo::MULTI_MAX_WRITERS);
    let mut keep = Vec::new();
    for id in 1..=slots as u64 {
        let (r, rx) = req(id, 64, 200);
        keep.push(rx);
        s.enqueue(r);
    }
    let (plain, _) = widest(&mut s, 60);
    assert_eq!(s.running_count(), slots);
    assert_eq!(plain, slots, "all {slots} writers in one step");
}
