// SPDX-License-Identifier: Apache-2.0
// 1CatRT — parking in host RAM (`--hicache-gb`) together with local KV copies (`ONECAT_DSV41_LOCALCOPY=1`),
// plain DCP decoding. Same conversations as `park_chat_tests.rs`; every decode row is checked in the pool
// AND in the copy that the attention would read. Per case each `Fault` must be noticed.

use super::chat_sim::{Counts, Fault, Setup, Sim};
use super::chat_tests::{ONE_FITS, Size, TWO_FIT, layout, mixed, pairs, rotate, stopped};

/// `copy_blocks`: room for all, for about one conversation, for less than one.
fn sim(z: Size, state_slots: usize, copy_blocks: usize, graph_max: usize, fault: Fault) -> Sim {
    Sim::new(Setup {
        blocks: z.blocks,
        snapshots: z.snapshots,
        layout: z.ram.and_then(|(kv, states)| layout(kv, states, 4)),
        dcp: 4,
        k: 0,
        max_conc: z.max_conc,
        state_slots,
        chunk: 32,
        context: 4_096,
        copy_blocks: Some(copy_blocks),
        graph_max,
        fault,
    })
}

type Play<'a> = &'a dyn Fn(&mut Sim);

/// Plays the cases with fault `f` over several pool sizes and numbers of state slots.
/// Returns (faults, wrong rows).
fn sweep(z: Size, plays: &[Play<'_>], f: Fault) -> (usize, usize) {
    let (mut faults, mut wrong) = (0, 0);
    for (spare, extra, snapshots) in
        (0..5).flat_map(|s| (0..4).flat_map(move |b| [(s, b, 1), (s, b, 3)]))
    {
        let z = Size {
            blocks: z.blocks + extra,
            snapshots,
            ..z
        };
        for play in plays {
            let mut s = sim(z, z.max_conc + spare, 200, 4_096, f);
            play(&mut s);
            faults += s.n.faults;
            wrong += s.n.wrong;
        }
    }
    (faults, wrong)
}

/// Clean runs with room for all copies, for about one, for less than one, and with short decode graphs;
/// then every fault. A copy that is kept although parking refilled the pool is only read again when the
/// next conversation gets the same state slot and the same pool blocks at the same places (in 6 to 354 of
/// 1,200 setups tried per case), so that fault and a clean run go over 40 setups.
fn check(sizes: &[Size], plays: &[Play<'_>]) -> Counts {
    let mut seen = Counts::default();
    for (&z, play) in sizes.iter().flat_map(|z| plays.iter().map(move |p| (z, p))) {
        for (cap, graph_max) in [(200, 4_096), (45, 4_096), (12, 4_096), (200, 250)] {
            let mut s = sim(z, z.max_conc + 1, cap, graph_max, Fault::None);
            play(&mut s);
            assert_eq!((s.n.wrong, s.n.faults), (0, 0));
            seen.copy_steps += s.n.copy_steps;
            seen.pool_steps += s.n.pool_steps;
            seen.fetched += s.n.fetched;
            seen.restored += s.n.restored;
            seen.beside += s.n.beside;
        }
        for f in [
            Fault::OtherChatKv,
            Fault::OtherChatState,
            Fault::OtherChatCopy,
        ] {
            let mut s = sim(z, z.max_conc + 1, 200, 4_096, f);
            play(&mut s);
            assert!(s.n.faults > 0 && s.n.wrong > 0, "{f:?} not noticed");
        }
    }
    let mut kept = (0, 0);
    for &z in sizes {
        assert_eq!(sweep(z, plays, Fault::None), (0, 0));
        let (faults, wrong) = sweep(z, plays, Fault::NoPoolRefill);
        kept = (kept.0 + faults, kept.1 + wrong);
    }
    println!(
        "copies kept wrongly {}, wrong rows {}; {seen:?}",
        kept.0, kept.1
    );
    assert!(kept.1 > 0, "copies kept after a restore were not noticed");
    assert!(seen.copy_steps > 0 && seen.pool_steps > 0 && seen.restored > 0);
    seen
}

#[test]
#[cfg_attr(debug_assertions, ignore = "minutes without --release")]
fn copies_of_parked_conversations_with_the_same_beginning() {
    check(
        &[ONE_FITS],
        &[&|s| {
            rotate(s, 150, 5, 5);
        }],
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "minutes without --release")]
fn copies_of_conversations_parked_twice() {
    check(
        &[ONE_FITS],
        &[&|s| {
            rotate(s, 0, 4, 7);
        }],
    );
}

#[test]
#[cfg_attr(debug_assertions, ignore = "minutes without --release")]
fn copies_of_two_active_requests() {
    let n = check(&[TWO_FIT], &[&|s| pairs(s, 0, 6), &|s| pairs(s, 150, 6)]);
    assert!(n.beside > 0, "a restore while another request decodes");
}

#[test]
#[cfg_attr(debug_assertions, ignore = "minutes without --release")]
fn copies_of_stopped_requests() {
    for (z, peers) in [(ONE_FITS, false), (TWO_FIT, true)] {
        let plays: [Play<'_>; 3] = [
            &|s| stopped(s, 150, 1, peers),
            &|s| stopped(s, 0, 5, peers),
            &|s| stopped(s, 150, 8, peers),
        ];
        check(&[z], &plays);
    }
}

#[test]
#[cfg_attr(debug_assertions, ignore = "minutes without --release")]
fn copies_in_random_mixes() {
    let sizes = [(1, 40), (2, 48), (3, 60)].map(|(max_conc, blocks)| {
        let z = Size {
            blocks,
            snapshots: 3,
            ram: Some((90, 5)),
            max_conc,
        };
        let big = Size {
            snapshots: 8,
            ram: Some((600, 60)),
            ..z
        };
        [z, big]
    });
    let n = check(
        sizes.as_flattened(),
        &[&|s| mixed(s, 1, 3), &|s| mixed(s, 2, 3)],
    );
    assert!(n.beside > 0);
}

/// A returning chat is stopped, or its first chunk has to wait: its KV blocks come back with another chat's
/// step, which restores no snapshot. The copies must hear of them before that step too.
#[test]
fn copies_when_blocks_come_back_without_a_snapshot_restore() {
    for (max_conc, blocks, snapshots, seed) in [(1, 40, 1, 117), (2, 48, 3, 180)] {
        let z = Size {
            blocks,
            snapshots,
            ram: Some((90, 5)),
            max_conc,
        };
        let run = |f| {
            let mut s = sim(z, max_conc + 1, 200, 4_096, f);
            mixed(&mut s, seed, max_conc);
            (s.n.faults, s.n.wrong)
        };
        assert_eq!(run(Fault::None), (0, 0));
        let (faults, wrong) = run(Fault::RefillNotedAtRestore);
        assert!(faults > 0 && wrong > 0, "not noticed: seed {seed}");
    }
}
