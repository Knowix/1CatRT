// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — rank agreement of the drafter loan between the ranks, the engine start / wake and
// the scheduler (risk 2 of DESIGN.md: ranks out of step stop the engine). CPU only: ranks are threads that answer.

use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::Instant;

use anyhow::Result;
use onecat_kv::PoolLoanState;
use onecat_models::{DrafterLoan, LoanTo, SpecSolo};
use onecat_plan::ModelFamily;
use tokio::sync::mpsc;

use super::super::single_node_control::apply_wake_reports;
use super::super::types::{RankInitReport, SchedulerRebuildConfig, WorkerCmd, WorkerResult};
use super::{agree_from_reports, hand_over};
use crate::request::{CancellationToken, GenerateRequest, SamplingParams};
use crate::scheduler::ContinuousScheduler;

const BLOCKS: usize = 16_384;
const LENT: usize = 3_000;
const LEAN: Option<SpecSolo> = Some(SpecSolo {
    lean: true,
    max_kv: 262_144,
    multi: 1,
});

fn loan(pool: usize, lent: usize, epoch: u64, to: LoanTo) -> DrafterLoan {
    DrafterLoan {
        pool_blocks: pool,
        lent_blocks: lent,
        keep_s: Some(1_800),
        epoch,
        to,
    }
}

fn report(rank: usize, l: Option<DrafterLoan>) -> RankInitReport {
    RankInitReport {
        accel: None,
        rank,
        timings: Default::default(),
        graph_s: 0.0,
        captured_buckets: vec![1, 2, 4],
        lazy_buckets: vec![1, 2, 4, 8],
        mtp_steps: 4,
        mtp_max_batch: 1,
        mtp_captured_buckets: vec![1],
        mtp_lazy_buckets: vec![1],
        captured_spec_ks: vec![(1, vec![4])],
        spec_solo: LEAN,
        drafter_loan: l,
        prompt_lookup: None,
        prompt_pair: None,
        usable_kv_blocks: l.map_or(BLOCKS, |l| l.pool_blocks),
        usable_gdn_slots: 32,
        num_gdn_prefix_slots: 0,
        gdn_prefix_slot_start: 33,
        graph_max_kv_len: Default::default(),
        kv_host_bytes_per_block: 0,
        gdn_host_bytes_per_slot: 0,
        supports_embeddings: false,
        has_vision_tower: false,
    }
}

fn cfg() -> SchedulerRebuildConfig {
    SchedulerRebuildConfig {
        block_size: 16,
        max_concurrency: 5,
        prefill_chunk: 4_096,
        max_context: 262_144,
        vocab_size: 65_536,
        hidden_size: 64,
        allow_prefix_reuse_base: true,
        has_gdn: true,
        model_family: ModelFamily::DeepseekV41,
        hicache_cpu_gb: 0.0,
        spec_dynamic: false,
        uses_ngram_drafter: false,
        tp_size: 4,
        dcp_size: 1,
        eos_token_ids: vec![1],
        prefill_lane: None,
        scheduler_policy: Default::default(),
    }
}

/// A scheduler with the loan agreed from four ranks (rank 1 has 2 more blocks and lends 2 more).
fn loaned_scheduler() -> ContinuousScheduler {
    let reports: Vec<RankInitReport> = (0..4)
        .map(|r| {
            let extra = if r == 1 { 2 } else { 0 };
            report(
                r,
                Some(loan(BLOCKS + extra, LENT + extra, 0, LoanTo::Drafter)),
            )
        })
        .collect();
    let mut s = cfg().build(BLOCKS, 32, 0, 33, 4, 1, 0, 0);
    let (mut b, mut mb, mut k, mut len) = (vec![], vec![], 0, Default::default());
    apply_wake_reports(&reports, &cfg(), &mut s, &mut b, &mut mb, &mut k, &mut len).unwrap();
    s
}

fn long_prompt(
    id: u64,
    tokens: usize,
) -> (
    GenerateRequest,
    mpsc::UnboundedReceiver<crate::request::TokenOutput>,
) {
    let (tx, rx) = mpsc::unbounded_channel();
    (
        GenerateRequest {
            lora_adapter: None,
            id,
            prompt_tokens: (0..tokens).map(|i| (i % 100) as i32 + 2).collect(),
            vision_images: Vec::new(),
            mrope_positions: None,
            mrope_position_delta: 0,
            sampling: SamplingParams {
                temperature: 0.0,
                max_tokens: 4,
                ..SamplingParams::default()
            },
            token_mask: None,
            prefix_leader_id: None,
            cancel: CancellationToken::new(),
            tx,
        },
        rx,
    )
}

type Answer = fn(usize, u64, LoanTo) -> Result<WorkerResult>;

/// Four rank threads that answer every `DrafterLoan` with `answer`; returns the channels and the threads.
#[allow(clippy::type_complexity)]
fn ranks(
    answer: Answer,
) -> (
    Vec<std_mpsc::Sender<WorkerCmd>>,
    Vec<std_mpsc::Receiver<Result<WorkerResult>>>,
    Vec<thread::JoinHandle<usize>>,
) {
    let (mut txs, mut rxs, mut joins) = (Vec::new(), Vec::new(), Vec::new());
    for rank in 0..4usize {
        let (cmd_tx, cmd_rx) = std_mpsc::channel::<WorkerCmd>();
        let (done_tx, done_rx) = std_mpsc::channel::<Result<WorkerResult>>();
        joins.push(thread::spawn(move || {
            let mut seen = 0;
            while let Ok(cmd) = cmd_rx.recv() {
                match cmd {
                    WorkerCmd::DrafterLoan(epoch, to) => {
                        seen += 1;
                        if done_tx.send(answer(rank, epoch, to)).is_err() {
                            break;
                        }
                    }
                    WorkerCmd::Shutdown => break,
                    _ => unreachable!(),
                }
            }
            seen
        }));
        txs.push(cmd_tx);
        rxs.push(done_rx);
    }
    (txs, rxs, joins)
}

fn honest(rank: usize, epoch: u64, to: LoanTo) -> Result<WorkerResult> {
    let extra = if rank == 1 { 2 } else { 0 };
    Ok(WorkerResult::Loan(loan(
        BLOCKS + extra,
        LENT + extra,
        epoch,
        to,
    )))
}

fn finish(
    txs: Vec<std_mpsc::Sender<WorkerCmd>>,
    joins: Vec<thread::JoinHandle<usize>>,
) -> Vec<usize> {
    for tx in &txs {
        let _ = tx.send(WorkerCmd::Shutdown);
    }
    joins.into_iter().map(|j| j.join().unwrap()).collect()
}

#[test]
fn start_and_wake_agree_the_loan() {
    let s = loaned_scheduler();
    let a = s.drafter_loan().unwrap();
    assert_eq!(
        a.lo,
        BLOCKS - LENT,
        "rank 1's extra blocks lie above the scheduler's pool"
    );
    assert_eq!(s.kv_blocks_free(), BLOCKS - LENT);
    // One rank without the loan: the start / wake stops.
    let mut bad: Vec<RankInitReport> = (0..4)
        .map(|r| report(r, Some(loan(BLOCKS, LENT, 0, LoanTo::Drafter))))
        .collect();
    bad[3].drafter_loan = None;
    assert!(agree_from_reports(&bad, BLOCKS, false).is_err());
    let mut s2 = cfg().build(BLOCKS, 32, 0, 33, 4, 1, 0, 0);
    let (mut b, mut mb, mut k, mut len) = (vec![], vec![], 0, Default::default());
    assert!(apply_wake_reports(&bad, &cfg(), &mut s2, &mut b, &mut mb, &mut k, &mut len).is_err());
    // Prefill lanes: refused. No rank lends: off.
    let good: Vec<RankInitReport> = (0..4)
        .map(|r| report(r, Some(loan(BLOCKS, LENT, 0, LoanTo::Drafter))))
        .collect();
    assert!(agree_from_reports(&good, BLOCKS, true).is_err());
    let off: Vec<RankInitReport> = (0..4).map(|r| report(r, None)).collect();
    assert_eq!(agree_from_reports(&off, BLOCKS, true).unwrap(), None);
}

#[test]
fn every_rank_moves_and_answers_before_the_pool_changes() {
    let mut s = loaned_scheduler();
    let (r, _rx) = long_prompt(7, 224_000);
    s.enqueue(r);
    assert!(s.drafter_loan_due(Instant::now()));
    let (txs, rxs, joins) = ranks(honest);
    hand_over(&mut s, &txs, &rxs).unwrap();
    let a = s.drafter_loan().unwrap();
    assert_eq!((a.epoch, a.to), (1, LoanTo::Pool));
    assert_eq!(s.kv_blocks_free(), BLOCKS);
    // Nothing due: no command goes out.
    hand_over(&mut s, &txs, &rxs).unwrap();
    assert_eq!(finish(txs, joins), [1, 1, 1, 1]);
}

#[test]
fn a_rank_out_of_step_stops_the_engine() {
    fn stale(rank: usize, epoch: u64, to: LoanTo) -> Result<WorkerResult> {
        honest(rank, if rank == 2 { epoch - 1 } else { epoch }, to)
    }
    fn failed(rank: usize, epoch: u64, to: LoanTo) -> Result<WorkerResult> {
        if rank == 0 {
            anyhow::bail!("cuMemMap failed")
        }
        honest(rank, epoch, to)
    }
    fn wrong_side(rank: usize, epoch: u64, _: LoanTo) -> Result<WorkerResult> {
        honest(rank, epoch, LoanTo::Drafter)
    }
    fn other_answer(_: usize, _: u64, _: LoanTo) -> Result<WorkerResult> {
        Ok(WorkerResult::Synced)
    }
    for (name, answer) in [
        ("stale epoch", stale as Answer),
        ("failed map", failed as Answer),
        ("wrong side", wrong_side as Answer),
        ("other answer", other_answer as Answer),
    ] {
        let mut s = loaned_scheduler();
        let (r, _rx) = long_prompt(7, 224_000);
        s.enqueue(r);
        assert!(s.drafter_loan_due(Instant::now()));
        let (txs, rxs, joins) = ranks(answer);
        assert!(hand_over(&mut s, &txs, &rxs).is_err(), "{name}");
        // The pool did not take the lent ids; every rank's answer was read.
        assert_eq!(
            s.drafter_loan_state(),
            Some(PoolLoanState::Drafter),
            "{name}"
        );
        assert!(rxs.iter().all(|rx| rx.try_recv().is_err()), "{name}");
        assert_eq!(finish(txs, joins), [1, 1, 1, 1], "{name}");
    }
}
