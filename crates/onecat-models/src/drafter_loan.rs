// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — what a runner that lends its drafter's memory to the KV pool tells the engine
// (W29, `ONECAT_DSV41_SPEC_LEND`, off by default).

use anyhow::{Result, bail, ensure};

/// Where the drafter's movable memory is: behind the drafter weights (drafting possible) or behind the tail
/// of the KV pool (no drafting; the pool has its full size).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LoanTo {
    Drafter,
    Pool,
}

/// How long cached history wins over the drafter (`ONECAT_DSV41_SPEC_LEND`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoanKeep {
    /// History unused for this many seconds of wall time gives way (`keep:<s>`, `on` = 1,800).
    Secs(u64),
    /// History always wins (`keep:inf`).
    Inf,
    /// Ski rental (`auto`): history gives way once the drafting time lost by keeping it equals the time to read it
    /// again (half that for a chat that never came back); history the clock can no longer place falls back to
    /// `fallback_s` seconds.
    Auto { fallback_s: u64 },
}

impl LoanKeep {
    /// `Some(s)` = `Secs(s)`, `None` = `Inf`.
    pub fn from_secs(s: Option<u64>) -> Self {
        s.map_or(LoanKeep::Inf, LoanKeep::Secs)
    }
}

/// One rank's loan as it stands (`set_drafter_loan` answer, init report).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrafterLoan {
    /// Usable KV blocks of this rank (the same number `usable_kv_blocks` reports).
    pub pool_blocks: usize,
    /// Blocks `[pool_blocks - lent_blocks, pool_blocks)` whose memory the drafter holds while `to == Drafter`.
    pub lent_blocks: usize,
    /// How long cached history wins over the drafter.
    pub keep: LoanKeep,
    /// Hand-overs done so far (0 at init); every rank must agree after each one.
    pub epoch: u64,
    pub to: LoanTo,
}

/// The loan the scheduler runs with, agreed from every rank's [`DrafterLoan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AgreedLoan {
    /// Withheld block ids `[lo, sched_blocks)` of the scheduler pool while the drafter holds the memory.
    pub lo: usize,
    pub keep: LoanKeep,
    pub epoch: u64,
    pub to: LoanTo,
}

impl AgreedLoan {
    pub fn lent_blocks(&self, sched_blocks: usize) -> usize {
        sched_blocks - self.lo
    }
}

/// Agrees the ranks' loans for a scheduler pool of `sched_blocks` (the minimum over ranks).
///
/// `Ok(None)`: no rank lends. Every rank must lend, with the same keep time, epoch and side; a rank of
/// `pool_blocks` P_r lends `[P_r - L_r, P_r)`, so the scheduler withholds `[min_r(P_r - L_r), sched_blocks)`,
/// which covers every rank's lent ids (ids at or above `sched_blocks` are never handed out).
pub fn agree_drafter_loan(
    loans: &[Option<DrafterLoan>],
    sched_blocks: usize,
) -> Result<Option<AgreedLoan>> {
    let lending: Vec<DrafterLoan> = loans.iter().flatten().copied().collect();
    let Some(&first) = lending.first() else {
        return Ok(None);
    };
    ensure!(
        lending.len() == loans.len(),
        "drafter loan: {} of {} ranks lend (all or none)",
        lending.len(),
        loans.len()
    );
    let mut lo = usize::MAX;
    for (r, &l) in lending.iter().enumerate() {
        if l.keep != first.keep || l.epoch != first.epoch || l.to != first.to {
            bail!(
                "drafter loan: rank {r} has keep {:?} epoch {} {:?}, rank 0 has keep {:?} epoch {} {:?}",
                l.keep,
                l.epoch,
                l.to,
                first.keep,
                first.epoch,
                first.to
            );
        }
        ensure!(
            l.lent_blocks > 0 && l.lent_blocks <= l.pool_blocks,
            "drafter loan: rank {r} lends {} of {} blocks",
            l.lent_blocks,
            l.pool_blocks
        );
        ensure!(
            l.pool_blocks >= sched_blocks,
            "drafter loan: rank {r} has {} blocks, the scheduler {sched_blocks}",
            l.pool_blocks
        );
        lo = lo.min(l.pool_blocks - l.lent_blocks);
    }
    ensure!(
        lo > 0 && lo < sched_blocks,
        "drafter loan: lent range starts at {lo}, the pool has {sched_blocks} blocks"
    );
    Ok(Some(AgreedLoan {
        lo,
        keep: first.keep,
        epoch: first.epoch,
        to: first.to,
    }))
}

/// Checks the ranks' answers to one hand-over: all at `epoch`, all on side `to`, same lent ids as agreed.
pub fn check_loan_answers(
    answers: &[DrafterLoan],
    agreed: &AgreedLoan,
    sched_blocks: usize,
) -> Result<()> {
    let opt: Vec<Option<DrafterLoan>> = answers.iter().copied().map(Some).collect();
    let now = agree_drafter_loan(&opt, sched_blocks)?
        .ok_or_else(|| anyhow::anyhow!("drafter loan: no answers"))?;
    ensure!(
        now.lo == agreed.lo
            && now.keep == agreed.keep
            && now.epoch == agreed.epoch
            && now.to == agreed.to,
        "drafter loan: ranks answered {now:?}, expected {agreed:?}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loan(pool: usize, lent: usize) -> Option<DrafterLoan> {
        Some(DrafterLoan {
            pool_blocks: pool,
            lent_blocks: lent,
            keep: LoanKeep::Secs(1800),
            epoch: 0,
            to: LoanTo::Drafter,
        })
    }

    #[test]
    fn none_lends_is_none() {
        assert_eq!(agree_drafter_loan(&[None, None], 100).unwrap(), None);
        assert_eq!(agree_drafter_loan(&[], 100).unwrap(), None);
    }

    #[test]
    fn uneven_ranks_cover_every_lent_id() {
        // Rank 1 has 3 more blocks and lends 2 more: its lent ids start at 10,005 - 2,002 = 8,003.
        let loans = [
            loan(10_002, 2_000),
            loan(10_005, 2_002),
            loan(10_002, 1_999),
        ];
        let a = agree_drafter_loan(&loans, 10_002).unwrap().unwrap();
        assert_eq!(a.lo, 8_002);
        for l in loans.iter().flatten() {
            assert!(a.lo <= l.pool_blocks - l.lent_blocks);
        }
        assert_eq!(a.lent_blocks(10_002), 2_000);
    }

    #[test]
    fn mismatches_stop() {
        assert!(agree_drafter_loan(&[loan(100, 10), None], 100).is_err());
        let mut b = loan(100, 10);
        b.as_mut().unwrap().epoch = 1;
        assert!(agree_drafter_loan(&[loan(100, 10), b], 100).is_err());
        let mut c = loan(100, 10);
        c.as_mut().unwrap().to = LoanTo::Pool;
        assert!(agree_drafter_loan(&[loan(100, 10), c], 100).is_err());
        let mut k = loan(100, 10);
        k.as_mut().unwrap().keep = LoanKeep::Inf;
        assert!(agree_drafter_loan(&[loan(100, 10), k], 100).is_err());
        assert!(agree_drafter_loan(&[loan(100, 0)], 100).is_err());
        assert!(agree_drafter_loan(&[loan(100, 100)], 100).is_err());
        assert!(agree_drafter_loan(&[loan(90, 10)], 100).is_err());
    }

    #[test]
    fn answers_must_match_the_agreed_loan() {
        let loans = [loan(1_000, 100), loan(1_000, 100)];
        let mut a = agree_drafter_loan(&loans, 1_000).unwrap().unwrap();
        a.epoch = 1;
        a.to = LoanTo::Pool;
        let ans = |to, epoch| DrafterLoan {
            pool_blocks: 1_000,
            lent_blocks: 100,
            keep: LoanKeep::Secs(1800),
            epoch,
            to,
        };
        check_loan_answers(&[ans(LoanTo::Pool, 1), ans(LoanTo::Pool, 1)], &a, 1_000).unwrap();
        assert!(
            check_loan_answers(&[ans(LoanTo::Pool, 1), ans(LoanTo::Drafter, 1)], &a, 1_000)
                .is_err()
        );
        assert!(
            check_loan_answers(&[ans(LoanTo::Pool, 2), ans(LoanTo::Pool, 2)], &a, 1_000).is_err()
        );
    }
}
