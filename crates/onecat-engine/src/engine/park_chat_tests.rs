// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/kv-park — conversations that leave the GPU and come back, checked row by row
// (`park_chat_sim_tests.rs`). Every case runs without and with DCP, without and with drafting, and once more
// per `Fault`: with the wrong copy the same checks must report wrong rows, or the case proves nothing.

use super::chat_sim::{BS, Counts, Fault, Finished, Setup, Sim};
use super::*;

const MODES: [(usize, usize); 4] = [(1, 0), (4, 0), (1, 4), (4, 4)];

pub(super) fn message(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * 31 + seed * 7 + i * i * seed) % 59 + 1) as i32)
        .collect()
}

pub(super) fn layout(kv: usize, states: usize, shards: usize) -> Option<ParkLayout> {
    Some(ParkLayout {
        kv_slots_per_shard: kv / shards,
        state_slots: states,
        shards,
    })
}

/// Pool sizes of a case. `ram` = (KV blocks, snapshots) in host RAM, `None` = parking off.
#[derive(Clone, Copy)]
pub(super) struct Size {
    pub(super) blocks: usize,
    pub(super) snapshots: usize,
    pub(super) ram: Option<(usize, usize)>,
    pub(super) max_conc: usize,
}

fn sim(z: Size, (dcp, k): (usize, usize), fault: Fault) -> Sim {
    Sim::new(Setup {
        blocks: z.blocks,
        snapshots: z.snapshots,
        layout: z.ram.and_then(|(kv, states)| layout(kv, states, dcp)),
        dcp,
        k,
        max_conc: z.max_conc,
        state_slots: 8,
        chunk: 32,
        context: 4_096,
        copy_blocks: None,
        graph_max: 0,
        fault,
    })
}

/// Plays a case without a fault in every mode, then with each fault. Returns the clean counts.
fn check(z: Size, faults: &[Fault], play: impl Fn(&mut Sim)) -> Vec<Counts> {
    MODES
        .iter()
        .map(|&mode| {
            let mut clean = sim(z, mode, Fault::None);
            play(&mut clean);
            assert_eq!((clean.n.wrong, clean.n.faults), (0, 0));
            for &f in faults {
                let mut bad = sim(z, mode, f);
                play(&mut bad);
                assert!(bad.n.faults > 0, "{f:?} never happened in {mode:?}");
                assert!(bad.n.wrong > 0, "{f:?} was not noticed in {mode:?}");
            }
            clean.n
        })
        .collect()
}

/// One turn at a time. Returns the finished request.
pub(super) fn turn(sim: &mut Sim, chat: usize, text: &mut Vec<i32>, answer: usize) -> Finished {
    let id = sim.submit(chat, text.clone(), answer);
    sim.drain();
    let done = sim.done.remove(&id).unwrap();
    text.clone_from(&done.text);
    done
}

/// Last snapshot of a prompt: the last block boundary that leaves one token to compute.
pub(super) fn replay(prompt: usize) -> usize {
    (prompt - 1) / BS * BS
}

/// Rotates `chats` conversations, all starting with the same `shared` tokens, for `rounds` turns.
/// Returns (turns that started cold, turns that did not start at the snapshot of the turn before,
/// tokens read again), all after the first round.
pub(super) fn rotate(
    sim: &mut Sim,
    shared: usize,
    chats: usize,
    rounds: usize,
) -> (usize, usize, usize) {
    let mut texts: Vec<Vec<i32>> = (0..chats)
        .map(|c| [message(777, shared), message(c + 1, 200 + 11 * c - shared)].concat())
        .collect();
    let mut last = vec![0; chats];
    let (mut cold, mut short, mut reread) = (0, 0, 0);
    for round in 0..rounds {
        for (c, text) in texts.iter_mut().enumerate() {
            if round > 0 {
                text.extend(message(100 * round + c, 30));
            }
            let prompt = text.len();
            let start = turn(sim, c, text, 9).start.unwrap();
            if round > 0 {
                cold += usize::from(start == 0);
                short += usize::from(start != last[c]);
                reread += text.len() - start;
            }
            last[c] = replay(prompt);
        }
    }
    (cold, short, reread)
}

/// The GPU pool holds one conversation (40 blocks), host RAM all of them.
pub(super) const ONE_FITS: Size = Size {
    blocks: 40,
    snapshots: 5,
    ram: Some((400, 48)),
    max_conc: 1,
};
pub(super) const OTHER_CHAT: [Fault; 2] = [Fault::OtherChatKv, Fault::OtherChatState];

#[test]
fn idle_conversations_return_from_host_ram_with_exactly_their_own_state() {
    for mode in MODES {
        let off = Size {
            ram: None,
            ..ONE_FITS
        };
        let mut off = sim(off, mode, Fault::None);
        let (cold, _, reread_off) = rotate(&mut off, 0, 5, 5);
        assert_eq!((cold, off.n.parked), (20, 0), "today: always re-read");
        let mut on = sim(ONE_FITS, mode, Fault::None);
        let (cold, _, reread_on) = rotate(&mut on, 0, 5, 5);
        assert_eq!(cold, 0, "{mode:?}: every turn continues");
        assert_eq!(
            (on.n.rounds > 0, on.n.lookahead > 0),
            (mode.1 > 0, mode.1 == 0)
        );
        assert!(
            on.n.parked >= 4 * 20 && on.n.restored >= 4 * 15,
            "{:?}",
            on.n
        );
        assert!(reread_on * 4 < reread_off, "{reread_on} of {reread_off}");
    }
    check(ONE_FITS, &OTHER_CHAT, |s| {
        rotate(s, 0, 5, 5);
    });
}

#[test]
fn a_host_tier_that_is_too_small_only_loses_reuse() {
    // Most parked data is dropped again; the row checks run in every step.
    for ram in [(60, 2), (60, 48), (400, 1)] {
        for snapshots in [1, 5] {
            let z = Size {
                snapshots,
                ram: Some(ram),
                ..ONE_FITS
            };
            for shared in [0, 120] {
                check(z, &[], |s| {
                    rotate(s, shared, 4, 4);
                });
            }
        }
    }
}

#[test]
fn conversations_with_the_same_beginning_stay_apart() {
    // 150 common tokens (9 full blocks), like one system prompt for every session.
    for snapshots in [2, 5] {
        let z = Size {
            snapshots,
            ..ONE_FITS
        };
        for n in check(z, &OTHER_CHAT, |s| {
            let (cold, _, _) = rotate(s, 150, 5, 5);
            assert_eq!(cold, 0);
        }) {
            assert!(n.restored >= 4 * 15, "{n:?}");
        }
    }
}

#[test]
fn a_conversation_parked_twice_returns_with_its_longer_copy() {
    // Each turn must start at the last snapshot of the turn before, not at an older parked one.
    for shared in [0, 150] {
        check(ONE_FITS, &[Fault::OlderState, Fault::OtherChatState], |s| {
            let (cold, short, _) = rotate(s, shared, 4, 7);
            assert_eq!((cold, short), (0, 0));
        });
    }
}

/// Two requests at a time out of six conversations; the second one arrives `round` steps later.
pub(super) fn pairs(sim: &mut Sim, shared: usize, rounds: usize) {
    let mut texts: Vec<Vec<i32>> = (0..6)
        .map(|c| [message(777, shared), message(c + 1, 200 + 11 * c - shared)].concat())
        .collect();
    for round in 0..rounds {
        for first in [0, 2, 4] {
            // Other partners in every round.
            let pair = [first, (first + 1 + 2 * round) % 6];
            let mut ids = Vec::new();
            for c in pair {
                if round > 0 {
                    texts[c].extend(message(100 * round + c, 30));
                }
                ids.push(sim.submit(c, texts[c].clone(), 20));
                for _ in 0..3 * round {
                    sim.step(&[]);
                }
            }
            sim.drain();
            for (c, id) in pair.into_iter().zip(ids) {
                texts[c].clone_from(&sim.done.remove(&id).unwrap().text);
            }
        }
    }
}

pub(super) const TWO_FIT: Size = Size {
    blocks: 64,
    snapshots: 6,
    ram: Some((600, 60)),
    max_conc: 2,
};

#[test]
fn two_active_requests_never_read_each_other() {
    for shared in [0, 150] {
        for ram in [(600, 60), (120, 4)] {
            let z = Size {
                ram: Some(ram),
                ..TWO_FIT
            };
            for n in check(z, &OTHER_CHAT, |s| pairs(s, shared, 6)) {
                assert_eq!(n.widest, 2, "both in one step");
                assert!(n.restored > 0 && n.parked > 0, "{n:?}");
            }
        }
    }
}

/// Every conversation is stopped in some turns, `at` steps after it was sent; the user then sends the same
/// text again or goes on from the part of the answer that was shown. `peers`: another request runs beside.
pub(super) fn stopped(sim: &mut Sim, shared: usize, at: usize, peers: bool) {
    let mut texts: Vec<Vec<i32>> = (0..4)
        .map(|c| [message(777, shared), message(c + 1, 200 + 11 * c - shared)].concat())
        .collect();
    let mut n = 0;
    for round in 1..5 {
        for c in 0..4 {
            texts[c].extend(message(100 * round + c, 40));
            let other = (c + 2) % 4;
            let peer = peers.then(|| sim.submit(other, texts[other].clone(), 12));
            let id = sim.submit(c, texts[c].clone(), 12);
            for _ in 0..at {
                sim.step(&[]);
            }
            n += 1;
            if n % 3 == 0 {
                sim.cancel(id); // between two steps, or still waiting
            } else {
                sim.step(&[id]); // while a step runs
            }
            if n % 2 == 0 {
                sim.drain();
                let part = sim.done.remove(&id).unwrap().text;
                texts[c] = part;
                texts[c].extend(message(200 * round + c, 7));
            }
            // Sent again at once, with the stopped request possibly still in the scheduler.
            let id = sim.submit(c, texts[c].clone(), 12);
            sim.drain();
            texts[c].clone_from(&sim.done.remove(&id).unwrap().text);
            if let Some(p) = peer {
                texts[other].clone_from(&sim.done.remove(&p).unwrap().text);
            }
        }
    }
}

#[test]
fn a_stopped_request_leaves_nothing_wrong_behind() {
    for (z, peers) in [(ONE_FITS, false), (TWO_FIT, true)] {
        let mut aborted = 0;
        for shared in [0, 150] {
            for at in 0..9 {
                for n in check(z, &OTHER_CHAT, |s| stopped(s, shared, at, peers)) {
                    aborted += n.aborted;
                }
            }
        }
        assert!(aborted > 0, "no step was stopped half-way");
    }
    // The control: half-finished steps that count as finished. Only a step that also saves a snapshot
    // can be read later, so the wrong rows are counted over all stopping points.
    for mode in MODES {
        let mut wrong = 0;
        for at in 0..9 {
            let mut bad = sim(ONE_FITS, mode, Fault::CommitAborted);
            stopped(&mut bad, 0, at, false);
            wrong += bad.n.wrong;
        }
        assert!(wrong > 0, "unnoticed in {mode:?}");
    }
}

/// Everything at once, drawn from `seed`.
pub(super) fn mixed(sim: &mut Sim, seed: u64, max_conc: usize) {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut draw = |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 20) as usize % n
    };
    let mut texts: Vec<Vec<i32>> = (0..7)
        .map(|c| {
            let common = message(700 + c % 2, 40 + 60 * (c % 3));
            [common, message(c + 1, 30 + draw(160))].concat()
        })
        .collect();
    let mut open: Vec<(usize, u64)> = Vec::new();
    for i in 0..60 {
        let c = draw(7);
        if open.len() <= max_conc && open.iter().all(|o| o.0 != c) && texts[c].len() < 400 {
            texts[c].extend(message(1_000 + i, 1 + draw(50)));
            open.push((c, sim.submit(c, texts[c].clone(), 1 + draw(110))));
        }
        for _ in 0..draw(12) {
            let stop = if !open.is_empty() && draw(20) == 0 {
                vec![open[draw(open.len())].1]
            } else {
                Vec::new()
            };
            sim.step(&stop);
        }
        open.retain(|&(c, id)| {
            let over = sim.done.remove(&id);
            if let Some(f) = &over {
                texts[c].clone_from(&f.text);
            }
            over.is_none()
        });
    }
    sim.drain();
}

#[test]
fn random_mixes_of_all_cases_never_read_a_foreign_row() {
    let mut seen = Counts::default();
    for (max_conc, blocks) in [(1, 40), (2, 48), (3, 60)] {
        for (snapshots, ram) in [(3, (90, 5)), (8, (600, 60))] {
            let z = Size {
                blocks,
                snapshots,
                ram: Some(ram),
                max_conc,
            };
            for mode in MODES {
                let mut noticed = 0;
                for seed in 1..=4 {
                    let mut clean = sim(z, mode, Fault::None);
                    mixed(&mut clean, seed, max_conc);
                    seen.beside += clean.n.beside;
                    seen.preempted += clean.n.preempted;
                    seen.aborted += clean.n.aborted;
                    seen.deferred += clean.n.deferred;
                    let mut bad = sim(z, mode, Fault::OtherChatKv);
                    mixed(&mut bad, seed, max_conc);
                    noticed += bad.n.wrong;
                }
                assert!(noticed > 0, "{mode:?}, {max_conc} at a time");
            }
        }
    }
    println!("{seen:?}");
    assert!(seen.beside > 0 && seen.preempted > 0 && seen.aborted > 0);
}

/// The prefill shadow (DCP) holds one prompt. Chats come and go through host RAM and share few state slots;
/// a prompt never reads another one's rows from it. (Not telling it about refilled blocks changes nothing in
/// 1,440 more mixes: the scheduler never hands it the same slot, length and blocks. The notice is a guard.)
#[test]
fn the_prefill_shadow_never_holds_another_prompt() {
    let mut reads = 0;
    for (max_conc, blocks) in [(1, 40), (2, 48), (3, 60), (4, 80)] {
        for snapshots in [1, 3] {
            let run = |seed, fault| {
                let mut s = Sim::new(Setup {
                    blocks,
                    snapshots,
                    layout: layout(90, 5, 4),
                    dcp: 4,
                    k: 0,
                    max_conc,
                    state_slots: max_conc + seed as usize % 3,
                    chunk: 32,
                    context: 4_096,
                    copy_blocks: None,
                    graph_max: 0,
                    fault,
                });
                mixed(&mut s, seed, max_conc);
                s.n
            };
            let mut noticed = 0;
            for seed in 1..=6 {
                let clean = run(seed, Fault::None);
                assert_eq!((clean.wrong, clean.faults), (0, 0));
                reads += clean.shadow_reads;
                noticed += run(seed, Fault::OtherChatShadow).shadow_wrong;
            }
            assert!(noticed > 0, "another prompt's shadow was not noticed");
        }
    }
    assert!(reads > 1_000);
}
