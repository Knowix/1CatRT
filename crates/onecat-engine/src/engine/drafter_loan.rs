// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — engine side of the drafter loan (`ONECAT_DSV41_SPEC_LEND`, off by default): one
// hand-over of the drafter's memory between the drafter and the KV pool, on every rank, at a safe point of the
// coordinator loop (nothing in flight, deferred syncs flushed, acks drained). Every rank answers its loan; any
// failed or differing answer stops the engine (the ranks' memory would no longer match the scheduler's pool).

use std::sync::mpsc as std_mpsc;
use std::time::Instant;

use anyhow::{Result, anyhow, bail};
use onecat_models::{AgreedLoan, DrafterLoan, LoanTo, check_loan_answers};
use tracing::{error, info};

use crate::scheduler::ContinuousScheduler;

use super::types::{RankInitReport, WorkerCmd, WorkerResult};

/// The loan the scheduler starts with, agreed from every rank's init (or wake) report; `None` = off. Refused
/// with prefill lanes (their chunks run beside the main loop's safe points).
pub(super) fn agree_from_reports(
    reports: &[RankInitReport],
    sched_blocks: usize,
    lanes: bool,
) -> Result<Option<AgreedLoan>> {
    let loans: Vec<Option<DrafterLoan>> = reports.iter().map(|r| r.drafter_loan).collect();
    let agreed = onecat_models::agree_drafter_loan(&loans, sched_blocks)?;
    if agreed.is_some() && lanes {
        bail!("ONECAT_DSV41_SPEC_LEND does not run with prefill lanes");
    }
    Ok(agreed)
}

/// The rank worker's part: the runner moves its chunks (it syncs the device first) and answers its loan.
pub(super) fn rank_hand_over(
    runner: Option<&mut Box<dyn onecat_models::ModelRunner>>,
    sess: &onecat_ops::Session,
    rank: usize,
    epoch: u64,
    to: LoanTo,
) -> Result<WorkerResult> {
    let runner = runner.ok_or_else(|| anyhow!("rank {rank} worker is sleeping"))?;
    runner
        .set_drafter_loan(sess, epoch, to)
        .map(WorkerResult::Loan)
}

/// Collects one answer per rank (every channel is read, also after an error).
fn collect_answers(
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<Vec<DrafterLoan>> {
    let mut answers = Vec::with_capacity(worker_done_rxs.len());
    let mut failure = None;
    for (rank, rx) in worker_done_rxs.iter().enumerate() {
        let err = match rx.recv() {
            Ok(Ok(WorkerResult::Loan(l))) => {
                answers.push(l);
                continue;
            }
            Ok(Ok(_)) => anyhow!("rank {rank}: unexpected answer to a drafter loan hand-over"),
            Ok(Err(e)) => e.context(format!("rank {rank}: drafter loan hand-over failed")),
            Err(_) => anyhow!("rank {rank} worker channel closed during a drafter loan hand-over"),
        };
        failure.get_or_insert(err);
    }
    match failure {
        Some(e) => Err(e),
        None => Ok(answers),
    }
}

/// Runs the hand-over the scheduler decided (`drafter_loan_due` returned `true`). `Err`: stop the engine.
pub(super) fn hand_over(
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> Result<()> {
    let Some(agreed) = scheduler.drafter_loan() else {
        bail!("drafter loan: hand-over with the loan off");
    };
    let Some((epoch, to)) = scheduler.drafter_loan_begin()? else {
        return Ok(());
    };
    let t0 = Instant::now();
    for tx in worker_txs {
        if tx.send(WorkerCmd::DrafterLoan(epoch, to)).is_err() {
            bail!("rank worker channel closed during a drafter loan hand-over");
        }
    }
    let answers = collect_answers(worker_done_rxs)?;
    let want = AgreedLoan {
        epoch,
        to,
        ..agreed
    };
    check_loan_answers(&answers, &want, scheduler.kv_blocks_total())?;
    scheduler.drafter_loan_done(epoch, to, Instant::now())?;
    info!(
        epoch,
        to = ?to,
        pause_ms = t0.elapsed().as_secs_f64() * 1e3,
        "W29 drafter loan: ranks moved the drafter's memory"
    );
    Ok(())
}

/// `hand_over` for the coordinator loop: `false` (after logging) stops the engine.
pub(super) fn hand_over_or_stop(
    scheduler: &mut ContinuousScheduler,
    worker_txs: &[std_mpsc::Sender<WorkerCmd>],
    worker_done_rxs: &[std_mpsc::Receiver<Result<WorkerResult>>],
) -> bool {
    match hand_over(scheduler, worker_txs, worker_done_rxs) {
        Ok(()) => true,
        Err(e) => {
            error!(error = %e, "W29 drafter loan: hand-over failed; stopping the engine");
            false
        }
    }
}

#[cfg(test)]
#[path = "drafter_loan_tests.rs"]
mod tests;
