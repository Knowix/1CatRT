// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — the drafter loan in the real coordinator loop, with four stand-in ranks.
//
// Every stand-in rank keeps its own side of the loan and records a breach the way the card would fault:
//   - a step or round that names a lent block id while the drafter holds the memory,
//   - a draft round or a drafter sync while the pool holds the memory,
//   - a hand-over that is not number last + 1 or does not change side,
//   - block moves at a take-back, or a move that does not go from the lent range to below it.
// A hand-over that reads another command's answer stops the engine (CP-73 mutant m13: acks not drained); a held-back
// drafter sync sent after the take-back is a breach (mutant m12). Inspired by CP-73's loop tests l1-l5; written anew.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use onecat_models::{AgreedLoan, DrafterLoan, GraphKvLimits, LoanKeep, LoanTo, SpecSolo};
use onecat_plan::ModelFamily;

use super::cancel_tests::{large_prefill_cfg, push_cancelable_req, test_tokenizer};
use super::*;
use crate::engine::EngineStats;

const K: usize = 4;
const BLOCKS: usize = 16_384;
const LENT: usize = 3_000;
const LO: i32 = (BLOCKS - LENT) as i32;
const BS: i32 = 16;
const RANKS: usize = 4;

/// The stand-in model's next token for chat 1 (never the EOS 63).
fn tok_of(g: usize) -> i32 {
    let h = (g as u64 + 7).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
    1 + (h % 50) as i32
}

#[derive(Default)]
struct RankLog {
    cmds: Vec<String>,
    breaches: Vec<String>,
    moved: usize,
}

fn check_ids(what: &str, ids: &[i32], div: i32, to: LoanTo, log: &mut RankLog) {
    let max = ids
        .iter()
        .copied()
        .filter(|&x| x >= 0)
        .map(|x| x / div)
        .max()
        .unwrap_or(-1);
    if max >= BLOCKS as i32 {
        log.breaches
            .push(format!("{what}: block {max} outside the pool"));
    }
    if to == LoanTo::Drafter && max >= LO {
        log.breaches.push(format!(
            "{what}: lent block {max} while the drafter holds it"
        ));
    }
}

struct RankOpts {
    /// Rounds answer that they launched their drafter sync themselves (the loop holds the sync command back).
    sync_in_round: bool,
    /// Chat 1 = the first chat whose rows run below 100,000 tokens; longer rows get token 7.
    step_sleep_in_pool: Duration,
    keep_s: Option<u64>,
}

fn rank(
    cmd_rx: std_mpsc::Receiver<WorkerCmd>,
    done_tx: std_mpsc::Sender<Result<WorkerResult>>,
    o: RankOpts,
    epoch_seen: Arc<AtomicU64>,
) -> thread::JoinHandle<RankLog> {
    thread::spawn(move || {
        let mut log = RankLog::default();
        let (mut epoch, mut to) = (0u64, LoanTo::Drafter);
        let mut g = 0usize;
        let mut rounds = 0usize;
        loop {
            let reply = match cmd_rx.recv() {
                Ok(WorkerCmd::Step(step)) => {
                    let inp = &step.input;
                    check_ids("step block table", &inp.block_table, 1, to, &mut log);
                    check_ids("step slot mapping", &inp.slot_mapping, BS, to, &mut log);
                    log.cmds.push(format!(
                        "S {} {}",
                        u8::from(inp.is_pure_decode),
                        inp.num_seqs
                    ));
                    let mut tokens = Vec::new();
                    for &ti in &inp.logit_token_indices {
                        let row = inp
                            .query_start_loc
                            .partition_point(|&s| s <= ti)
                            .saturating_sub(1);
                        if inp.seq_lens.get(row).copied().unwrap_or(0) > 20_000 {
                            tokens.push(7);
                        } else {
                            tokens.push(tok_of(g));
                            g += 1;
                        }
                    }
                    if to == LoanTo::Pool {
                        thread::sleep(o.step_sleep_in_pool);
                    }
                    Ok(WorkerResult::Tokens {
                        tokens,
                        logprobs: None,
                        lookahead_launched: false,
                    })
                }
                Ok(WorkerCmd::MtpRound(d)) => {
                    if to == LoanTo::Pool {
                        log.breaches
                            .push("draft round while the pool holds the memory".into());
                    }
                    check_ids("round block table", &d.round.block_table, 1, to, &mut log);
                    check_ids(
                        "round slot mapping",
                        &d.round.verify_slot_mapping,
                        BS,
                        to,
                        &mut log,
                    );
                    let y = if d.prev_sync.is_some() { " +Y" } else { "" };
                    log.cmds.push(format!("R {}{y}", d.round.num_seqs));
                    let right = (rounds * 3 + 1) % (K + 1);
                    rounds += 1;
                    let drafts = (0..K)
                        .map(|t| if t < right { tok_of(g + t) } else { 55 })
                        .collect();
                    let verify = (0..=K)
                        .map(|t| if t <= right { tok_of(g + t) } else { 60 })
                        .collect();
                    g += right + 1;
                    Ok(WorkerResult::MtpRound {
                        drafts,
                        verify,
                        accepted_counts: None,
                        logprobs: None,
                        gpu_timing: None,
                        sync_launched_in_round: o.sync_in_round,
                    })
                }
                Ok(WorkerCmd::MtpSync { .. }) => {
                    if to == LoanTo::Pool {
                        log.breaches
                            .push("drafter sync while the pool holds the memory".into());
                    }
                    log.cmds.push("Y".into());
                    Ok(WorkerResult::Synced)
                }
                Ok(WorkerCmd::DrafterLoan(e, t, moves)) => {
                    if e != epoch + 1 || t == to {
                        log.breaches
                            .push(format!("hand-over {e} to {t:?} at {epoch} {to:?}"));
                    }
                    if t == LoanTo::Pool && !moves.is_empty() {
                        log.breaches.push("moves at a take-back".into());
                    }
                    if let Some(&(s, d)) = moves
                        .iter()
                        .find(|&&(s, d)| s < LO || !(0..LO).contains(&d))
                    {
                        log.breaches.push(format!("move {s} -> {d}"));
                    }
                    log.moved += moves.len();
                    log.cmds.push(format!("L {e} {t:?} {}", moves.len()));
                    (epoch, to) = (e, t);
                    epoch_seen.fetch_max(e, Ordering::AcqRel);
                    Ok(WorkerResult::Loan(DrafterLoan {
                        pool_blocks: BLOCKS,
                        lent_blocks: LENT,
                        keep: LoanKeep::from_secs(o.keep_s),
                        epoch,
                        to,
                    }))
                }
                Ok(WorkerCmd::ContinueLookahead { .. }) => {
                    log.breaches.push("lookahead with the loan on".into());
                    Ok(WorkerResult::Tokens {
                        tokens: Vec::new(),
                        logprobs: None,
                        lookahead_launched: false,
                    })
                }
                Ok(WorkerCmd::Shutdown) | Err(_) => break,
                Ok(_) => continue,
            };
            if done_tx.send(reply).is_err() {
                break;
            }
        }
        log
    })
}

struct Engine {
    shared: Arc<SharedState>,
    txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    coord: thread::JoinHandle<()>,
    ranks: Vec<thread::JoinHandle<RankLog>>,
    epoch: Arc<AtomicU64>,
}

fn start(keep_s: Option<u64>, sync_in_round: bool) -> Engine {
    let shared = Arc::new(SharedState::new(EngineStats::default()));
    let mut cfg = large_prefill_cfg(RANKS);
    cfg.max_context = 262_144;
    cfg.prefill_chunk = 4_096;
    cfg.model_family = ModelFamily::DeepseekV41;
    let sched = cfg
        .build(BLOCKS, 32, 0, 33, K, 1, 0, 0)
        .with_spec_solo(Some(SpecSolo {
            lean: true,
            max_kv: 262_144,
        }))
        .with_drafter_loan(Some(AgreedLoan {
            lo: BLOCKS - LENT,
            keep: LoanKeep::from_secs(keep_s),
            epoch: 0,
            to: LoanTo::Drafter,
        }))
        .unwrap();
    let epoch = Arc::new(AtomicU64::new(0));
    let (mut txs, mut rxs, mut ranks) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..RANKS {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        let o = RankOpts {
            sync_in_round,
            step_sleep_in_pool: if r == 0 {
                Duration::from_millis(4)
            } else {
                Duration::ZERO
            },
            keep_s,
        };
        ranks.push(rank(cmd_rx, done_tx, o, Arc::clone(&epoch)));
        txs.push(cmd_tx);
        rxs.push(done_rx);
    }
    let coord = {
        let (shared, txs) = (Arc::clone(&shared), txs.clone());
        thread::spawn(move || {
            coordinator_loop(
                sched,
                cfg,
                shared,
                test_tokenizer(),
                txs,
                rxs,
                vec![1, 2, 4],
                vec![1],
                K,
                {
                    // Builds on stack-fast17 too (more fields there; `From` fills them as `new` does).
                    let mut l = GraphKvLimits::from(16_384);
                    l.long = 262_144;
                    l
                },
                None,
            );
        })
    };
    Engine {
        shared,
        txs,
        coord,
        ranks,
        epoch,
    }
}

fn stop(e: Engine) -> (bool, Vec<RankLog>) {
    let alive = !e.shared.coordinator_exited.load(Ordering::Acquire);
    e.shared.shutdown.store(true, Ordering::Release);
    e.shared.wake.notify_all();
    for tx in &e.txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    e.coord.join().unwrap();
    (
        alive,
        e.ranks.into_iter().map(|j| j.join().unwrap()).collect(),
    )
}

fn same_on_all_ranks(name: &str, logs: &[RankLog]) {
    for (r, log) in logs.iter().enumerate() {
        assert!(
            log.breaches.is_empty(),
            "{name} rank {r}: {:?}",
            &log.breaches[..log.breaches.len().min(5)]
        );
        assert_eq!(
            log.cmds, logs[0].cmds,
            "{name}: rank {r} saw other commands than rank 0"
        );
    }
}

/// CP-73 mutants m12 (held-back sync not sent before the hand-over) and m13 (acks not drained): chat 1 drafts with
/// rounds that launch their own sync; a 190,000-token prompt takes the memory back. The held-back sync goes out
/// before the take-back, its answer is drained before the hand-over reads answers, and the engine runs the whole
/// cycle: take-back, plain steps for the dwell, lend-back, rounds again; chat 1's tokens are exact.
#[test]
fn held_back_sync_and_acks_are_settled_before_the_take_back() {
    let e = start(Some(1), true);
    let ids1: Vec<i32> = (0..700).map(|j| (j * 7 + 1) % 60).collect();
    let (_c1, mut rx1) = push_cancelable_req(&e.shared, 1, ids1, 12_000);
    let mut rx2 = None;
    let (mut got1, mut done1) = (0usize, false);
    let end = Instant::now() + Duration::from_secs(150);
    while !done1 && !e.shared.coordinator_exited.load(Ordering::Acquire) {
        if rx2.is_none() && got1 >= 200 {
            let ids2: Vec<i32> = (0..190_000).map(|j| (j * 11 + 2 + j / 60) % 60).collect();
            rx2 = Some(push_cancelable_req(&e.shared, 2, ids2, 2));
        }
        let mut idle = true;
        while let Ok(t) = rx1.try_recv() {
            if t.finish_reason.is_none() || t.completion_tokens > got1 {
                assert_eq!(t.token_id, tok_of(got1), "chat 1 token {got1}");
                got1 += 1;
            }
            done1 |= t.finish_reason.is_some();
            idle = false;
        }
        if let Some((_, rx)) = rx2.as_mut() {
            while rx.try_recv().is_ok() {}
        }
        assert!(Instant::now() < end, "timeout, chat 1 delivered {got1}");
        if idle {
            thread::sleep(Duration::from_millis(1));
        }
    }
    let (alive, logs) = stop(e);
    assert!(
        alive,
        "the engine ran to the end (an undrained ack read as a hand-over answer stops it)"
    );
    assert_eq!(got1, 12_000);
    same_on_all_ranks("sync", &logs);
    let cmds = &logs[0].cmds;
    let pos = |p: &str| cmds.iter().position(|c| c.starts_with(p));
    let (take, back) = (
        pos("L 1 Pool").expect("take-back"),
        pos("L 2 Drafter").expect("lend-back"),
    );
    let last_round = cmds[..take]
        .iter()
        .rposition(|c| c.starts_with("R "))
        .unwrap();
    assert!(
        cmds[last_round + 1..take].iter().any(|c| c == "Y"),
        "the last round's held-back sync goes out before the take-back: {:?}",
        &cmds[last_round..=take]
    );
    let rounds = |a: usize, b: usize| cmds[a..b].iter().filter(|c| c.starts_with("R ")).count();
    let syncs = |a: usize, b: usize| cmds[a..b].iter().filter(|c| *c == "Y").count();
    assert!(rounds(0, take) > 20);
    assert_eq!(
        (rounds(take, back), syncs(take, back)),
        (0, 0),
        "nothing of the drafter's while the pool holds it"
    );
    assert!(
        rounds(back, cmds.len()) > 20,
        "rounds again after the lend-back"
    );
}

/// F-i in the loop: an old chat's history makes room, a young chat's history in the lent range is moved down at
/// the lend-back (the ranks get the same moves), and that chat's next turn finds all of it cached and drafts.
#[test]
fn a_young_chat_on_lent_ids_is_moved_down_and_its_next_turn_drafts() {
    // keep 31 s: chat 0 (160,000 tokens) is old when the 30 s dwell after the take-back ends; chat 2 (96,000
    // tokens, 3 s after chat 0) is still young then.
    let e = start(Some(31), false);
    let ids0: Vec<i32> = (0..160_000).map(|j| (j * 13 + 5 + j / 70) % 60).collect();
    let (_c0, mut rx0) = push_cancelable_req(&e.shared, 10, ids0, 2);
    let end = Instant::now() + Duration::from_secs(150);
    let wait_done = |rx: &mut tokio::sync::mpsc::UnboundedReceiver<crate::request::TokenOutput>| {
        let mut out = Vec::new();
        loop {
            match rx.try_recv() {
                Ok(t) => {
                    let fin = t.finish_reason.is_some();
                    out.push(t);
                    if fin {
                        return out;
                    }
                }
                Err(_) => {
                    assert!(Instant::now() < end, "timeout");
                    thread::sleep(Duration::from_millis(2));
                }
            }
        }
    };
    wait_done(&mut rx0);
    thread::sleep(Duration::from_secs(3));
    let ids2: Vec<i32> = (0..96_000).map(|j| (j * 17 + 3 + j / 90) % 60).collect();
    let (_c2, mut rx2) = push_cancelable_req(&e.shared, 20, ids2.clone(), 2);
    let out2 = wait_done(&mut rx2);
    assert_eq!(e.epoch.load(Ordering::Acquire), 1, "taken back for chat 2");
    while e.epoch.load(Ordering::Acquire) < 2 {
        assert!(Instant::now() < end, "no lend-back");
        thread::sleep(Duration::from_millis(20));
    }
    // Chat 2's next turn: its whole history plus 40 new tokens.
    let mut ids3 = ids2;
    ids3.extend(out2.iter().filter(|t| t.token_id >= 0).map(|t| t.token_id));
    ids3.extend((0..40).map(|j| (j * 3 + 1) % 60));
    let (_c3, mut rx3) = push_cancelable_req(&e.shared, 21, ids3, 300);
    let out3 = wait_done(&mut rx3);
    let cached = out3.last().unwrap().cached_tokens;
    let (alive, logs) = stop(e);
    assert!(alive);
    same_on_all_ranks("moves", &logs);
    let cmds = &logs[0].cmds;
    let back = cmds
        .iter()
        .position(|c| c.starts_with("L 2 Drafter"))
        .unwrap();
    let moved = logs[0].moved;
    assert!(
        moved > 1_000,
        "chat 2's lent blocks were moved down: {moved} ({})",
        cmds[back]
    );
    assert!(
        cached >= 96_000 - 16,
        "the next turn re-read nothing: {cached} cached"
    );
    let rounds = cmds[back..].iter().filter(|c| c.starts_with("R ")).count();
    assert!(rounds > 20, "the next turn drafts: {rounds} rounds");
}
