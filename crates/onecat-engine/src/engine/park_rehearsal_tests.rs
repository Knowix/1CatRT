// SPDX-License-Identifier: Apache-2.0
// Rehearsals of two GPU test plans at their real sizes (prompt lengths, chunk 512, pool, snapshot slots).
//   cargo test -p onecat-engine --lib rehearsal -- --ignored --nocapture --test-threads=1

use super::chat_sim::{Counts, Fault, Setup, Sim};
use super::*;

const BLOCK: usize = 27_200;
const STATE: usize = 40 * 147_456 + 3 * 4_096;

fn text(seed: usize, len: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i * 31 + seed * 7 + i * i * (seed + 3) + i / 59 * seed) % 59 + 1) as i32)
        .collect()
}

struct Plan {
    blocks: usize,
    snapshots: usize,
    dcp: usize,
    k: usize,
    conc: usize,
    copies: Option<usize>,
    gib: usize,
    fault: Fault,
}

fn sim(p: &Plan) -> Sim {
    let per_rank = (p.gib << 30) / 4;
    Sim::new(Setup {
        blocks: p.blocks,
        snapshots: p.snapshots,
        layout: park_layout(ModelFamily::DeepseekV41, per_rank, BLOCK, STATE, 16, p.dcp),
        dcp: p.dcp,
        k: p.k,
        max_conc: p.conc,
        state_slots: if p.k > 0 { 8 } else { p.conc },
        chunk: 512,
        context: 16_384,
        copy_blocks: p.copies,
        graph_max: 16_384,
        fault: p.fault,
    })
}

/// One request alone; returns (cached tokens, KV blocks out / in, snapshots out / in).
fn alone(s: &mut Sim, chat: usize, t: &mut Vec<i32>, answer: usize) -> (usize, Counts) {
    let before = s.n;
    let id = s.submit(chat, t.clone(), answer);
    s.drain();
    let f = s.done.remove(&id).unwrap();
    t.clone_from(&f.text);
    let mut n = s.n;
    n.parked = (n.parked - before.parked) / 4;
    n.restored = (n.restored - before.restored) / 4;
    n.kv_out -= before.kv_out;
    n.kv_in -= before.kv_in;
    n.fetched -= before.fetched;
    (f.start.unwrap(), n)
}

/// kp-unit.sh: warm-up, A cold, B cold, C cold, A from RAM, B from RAM, B from the GPU.
#[test]
#[ignore = "rehearsal"]
fn kp_unit() {
    let mut last = String::new();
    for snapshots in [2, 3] {
        for blocks in (900..4_000).step_by(11) {
            for k in [4, 0] {
                let mut s = sim(&Plan {
                    blocks,
                    snapshots,
                    dcp: 1,
                    k,
                    conc: 1,
                    copies: None,
                    gib: 2,
                    fault: Fault::None,
                });
                let mut line = Vec::new();
                for (chat, len, answer) in [
                    (0, 33, 8),
                    (1, 7_596, 200),
                    (2, 7_596, 64),
                    (3, 7_596, 8),
                    (1, 7_596, 200),
                    (2, 7_596, 64),
                    (2, 7_596, 8),
                ] {
                    let (start, n) = alone(&mut s, chat, &mut text(chat, len), answer);
                    line.push((start, n.kv_out, n.parked, n.kv_in, n.restored));
                }
                let total = (s.n.kv_out, s.n.parked / 4, s.n.kv_in, s.n.restored / 4);
                let now = format!(
                    "slots {snapshots}, k {k}: (cached, KV out, states out, KV in, states in) {line:?}; totals {total:?}"
                );
                if now != last {
                    println!("from {blocks} blocks, {now}");
                }
                last = now;
            }
        }
    }
}

/// m4/localcopy/ARM-V2.md. `c`, `d`: prompt lengths of the two chats that shall push A out.
fn arm_v2(blocks: usize, snapshots: usize, c: usize, d: usize, fault: Fault) {
    println!("\n== ARM V2: {blocks} blocks, {snapshots} snapshot slots, C {c}, D {d}, {fault:?}");
    let mut s = sim(&Plan {
        blocks,
        snapshots,
        dcp: 4,
        k: 0,
        conc: 4,
        copies: Some(385),
        gib: 2,
        fault,
    });
    let mut a = text(1, 2_008);
    let mut seed = 50;
    let mut filler = |s: &mut Sim, name: &str| {
        seed += 1;
        show(s, name, seed, &mut text(seed, 8), 2);
    };
    show(&mut s, "warm-up", 40, &mut text(40, 8), 16);
    show(&mut s, "A1", 1, &mut a, 64);
    a.extend(text(11, 200));
    show(&mut s, "A2", 1, &mut a, 64);
    for f in ["f", "f", "f"] {
        filler(&mut s, f);
    }
    a.extend(text(12, 200));
    let a3 = a.clone();
    show(&mut s, "A3", 1, &mut a, 32);
    show(&mut s, "C", 2, &mut text(2, c), 8);
    show(&mut s, "D", 3, &mut text(3, d), 8);
    filler(&mut s, "f");
    a.extend(text(13, 200));
    let (before, prompt) = (s.n, a.len());
    let ia = s.submit(1, a, 200);
    while s.live[&ia].text.len() < prompt + 40 {
        s.step(&[]);
    }
    let n = s.n;
    println!(
        "A4: cached {:?}, KV in {} blocks ({} on rank 0), states in {}",
        s.live[&ia].start,
        n.kv_in - before.kv_in,
        n.kv_in_rank0 - before.kv_in_rank0,
        (n.restored - before.restored) / 4
    );
    flush(&mut s);
    let ie = s.submit(4, [&a3[..2_528], &text(14, 100)[..]].concat(), 110);
    println!("E sent at A4's token 40");
    while s.live[&ie].text.len() < 2_628 + 10 {
        s.step(&[]);
    }
    flush(&mut s);
    let ig = s.submit(5, text(5, 1_000), 24);
    println!("G sent at E's token 10; E cached {:?}", s.live[&ie].start);
    while s.live.contains_key(&ig) {
        s.step(&[]);
    }
    println!(
        "G over; A4 has {} tokens, E {}",
        s.live.get(&ia).map_or(0, |l| l.text.len() - prompt),
        s.live.get(&ie).map_or(0, |l| l.text.len() - 2_628)
    );
    flush(&mut s);
    s.drain();
    flush(&mut s);
    println!(
        "steps on copies {}, on the pool {}, wrong rows {}",
        s.n.copy_steps, s.n.pool_steps, s.n.wrong
    );
}

fn flush(s: &mut Sim) {
    for l in s.log.drain(..) {
        println!("      {l}");
    }
}

fn show(s: &mut Sim, name: &str, chat: usize, t: &mut Vec<i32>, answer: usize) {
    let len = t.len();
    let (cached, n) = alone(s, chat, t, answer);
    println!(
        "{name}: {len}/{answer}, cached {cached}, KV out {} in {}, states out {} in {}, fetched {}",
        n.kv_out, n.kv_in, n.parked, n.restored, n.fetched
    );
    flush(s);
}

#[test]
#[ignore = "rehearsal"]
fn arm_v2_as_written_and_changed() {
    arm_v2(30_000, 2, 400, 400, Fault::None);
    arm_v2(60_000, 2, 400, 400, Fault::None);
    for (snapshots, c, d) in [
        (1, 400, 400),
        (2, 2_400, 400),
        (2, 2_500, 400),
        (2, 2_600, 400),
        (2, 2_800, 400),
        (2, 2_600, 2_600),
    ] {
        arm_v2(30_000, snapshots, c, d, Fault::None);
        arm_v2(30_000, snapshots, c, d, Fault::NoPoolRefill);
    }
}
