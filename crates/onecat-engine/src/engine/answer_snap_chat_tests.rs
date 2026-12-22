// SPDX-License-Identifier: Apache-2.0
// W25 answer snapshots (`ONECAT_ANSWER_SNAPSHOT_EVERY`) through whole conversations, on the simulated
// memory of four ranks (`park_chat_sim_tests.rs`): every KV row and state holds a hash of the token prefix
// it stands for, and every step checks all it reads. A restored answer snapshot must be exactly the
// state the request wrote while it decoded those tokens. The GPU's run-ahead step (decode lookahead)
// carries no state copy, so the scheduler must never plan a snapshot in it.

use super::chat_sim::{Counts, Fault, Setup, Sim};
use super::chat_tests::{Size, message, mixed, pairs, replay, stopped, turn};

const MODES: [(usize, usize); 4] = [(1, 0), (4, 0), (1, 4), (4, 4)];
const EVERY: usize = 16;

fn sim(z: Size, (dcp, k): (usize, usize), fault: Fault, every: usize) -> Sim {
    let mut s = Sim::new(Setup {
        blocks: z.blocks,
        snapshots: z.snapshots,
        layout: z
            .ram
            .and_then(|(kv, states)| super::chat_tests::layout(kv, states, dcp)),
        dcp,
        k,
        max_conc: z.max_conc,
        state_slots: 8,
        chunk: 32,
        context: 4_096,
        copy_blocks: None,
        graph_max: 0,
        fault,
    });
    s.s.set_answer_snapshots(every, None);
    s
}

/// Plays a case with answer snapshots on in every mode without a fault, then with each fault
/// (which the checks must notice). Returns the clean counts per mode.
fn check(z: Size, faults: &[Fault], play: impl Fn(&mut Sim)) -> Vec<Counts> {
    MODES
        .iter()
        .map(|&mode| {
            let mut clean = sim(z, mode, Fault::None, EVERY);
            play(&mut clean);
            assert_eq!((clean.n.wrong, clean.n.faults), (0, 0), "{mode:?}");
            for &f in faults {
                let mut bad = sim(z, mode, f, EVERY);
                play(&mut bad);
                assert!(bad.n.faults > 0, "{f:?} never happened in {mode:?}");
                assert!(bad.n.wrong > 0, "{f:?} was not noticed in {mode:?}");
            }
            clean.n
        })
        .collect()
}

/// Last answer snapshot of a turn with `prompt` tokens and `answer` written tokens (the last one
/// is never fed), or the prompt's own snapshot when the answer is too short.
fn answer_point(prompt: usize, answer: usize, every: usize) -> usize {
    let fed = prompt + answer - 1;
    let last = fed / every * every;
    if every > 0 && last > prompt {
        last
    } else {
        replay(prompt)
    }
}

const ONE: Size = Size {
    blocks: 200,
    snapshots: 12,
    ram: None,
    max_conc: 1,
};

/// One conversation, six turns of 45 written tokens and 20 new ones. Returns (turn starts, tokens
/// read again after the first turn).
fn one_chat(sim: &mut Sim) -> (Vec<usize>, usize) {
    let mut text = message(1, 100);
    let (mut starts, mut reread) = (Vec::new(), 0);
    for round in 0..6 {
        if round > 0 {
            text.extend(message(50 + round, 20));
        }
        let f = turn(sim, 0, &mut text, 45);
        let start = f.start.unwrap();
        if round > 0 {
            reread += text.len() - 45 - start;
        }
        starts.push(start);
    }
    (starts, reread)
}

#[test]
fn the_next_turn_starts_at_the_last_answer_snapshot_with_exactly_its_state() {
    for (mode, n) in MODES.iter().zip(check(ONE, &[], |s| {
        one_chat(s);
    })) {
        let mut on = sim(ONE, *mode, Fault::None, EVERY);
        let (starts, reread_on) = one_chat(&mut on);
        let mut off = sim(ONE, *mode, Fault::None, 0);
        let (starts_off, reread_off) = one_chat(&mut off);
        let mut prompt = 100;
        for r in 1..6 {
            let want_off = replay(prompt);
            assert_eq!(starts_off[r], want_off, "{mode:?} turn {r} off");
            if mode.1 == 0 {
                // Plain decoding: every answer reaches its snapshots.
                assert_eq!(
                    starts[r],
                    answer_point(prompt, 45, EVERY),
                    "{mode:?} turn {r}"
                );
            } else {
                // Drafting rounds take no snapshots: never worse than off.
                assert!(starts[r] >= want_off, "{mode:?} turn {r}");
            }
            prompt += 45 + 20;
        }
        assert!(reread_on <= reread_off, "{mode:?}");
        if mode.1 == 0 {
            assert!(
                reread_on < reread_off / 2,
                "{mode:?}: {reread_on} vs {reread_off}"
            );
            assert!(
                n.lookahead > 0,
                "{mode:?}: lookahead still runs between snapshots"
            );
        }
    }
}

#[test]
fn parked_answer_snapshots_come_back_as_their_own_newest_state() {
    // Host RAM tier on: answer snapshots leave the GPU and return; an older or foreign state on the
    // way back must be noticed.
    let z = Size {
        blocks: 40,
        snapshots: 5,
        ram: Some((400, 48)),
        max_conc: 1,
    };
    let faults = [Fault::OlderState, Fault::OtherChatState];
    for n in check(z, &faults, |s| {
        let mut texts: Vec<Vec<i32>> = (0..3).map(|c| message(c + 1, 120 + 9 * c)).collect();
        for round in 0..4 {
            for (c, text) in texts.iter_mut().enumerate() {
                if round > 0 {
                    text.extend(message(100 * round + c, 12));
                }
                turn(s, c, text, 40);
            }
        }
    }) {
        assert!(n.parked > 0 && n.restored > 0, "{n:?}");
    }
}

#[test]
fn two_requests_at_once_with_answer_snapshots_never_read_each_other() {
    let z = Size {
        blocks: 80,
        snapshots: 10,
        ram: Some((600, 60)),
        max_conc: 2,
    };
    let faults = [Fault::OtherChatKv, Fault::OtherChatState];
    for shared in [0, 150] {
        for n in check(z, &faults, |s| pairs(s, shared, 6)) {
            assert_eq!(n.widest, 2, "both in one step");
        }
    }
}

#[test]
fn stopped_answers_keep_only_snapshots_of_what_was_written() {
    for at in [3, 9] {
        for peers in [false, true] {
            let z = Size {
                blocks: 80,
                snapshots: 10,
                ram: Some((600, 60)),
                max_conc: 2,
            };
            check(z, &[], |s| stopped(s, 150, at, peers));
        }
    }
}

#[test]
fn random_mixes_with_answer_snapshots_never_read_a_foreign_row() {
    for (max_conc, blocks) in [(1, 40), (2, 48), (3, 60)] {
        for seed in 1..=4 {
            let z = Size {
                blocks,
                snapshots: 8,
                ram: Some((600, 60)),
                max_conc,
            };
            check(z, &[], |s| mixed(s, seed, max_conc));
        }
    }
}
