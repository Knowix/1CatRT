// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — engine side of prompt lookup (`ONECAT_PROMPT_LOOKUP`): start checks, verify graphs, rank agreement,
// counters. The decisions are in scheduler/prompt_lookup.rs. Off: `None` everywhere, no graph, no check.

use anyhow::{Context, Result, anyhow, ensure};
use onecat_models::{LookupCaps, ModelRunner, long_verify_graph_key, lookup_graph_key};
use onecat_ops::{GraphCache, OnecatStream};
use onecat_plan::PromptLookupConfig;

use super::rank_worker_init::RankCtx;
use super::spec_extra_capture::capture_verify;
use super::telemetry::SpecTelemetryStats;
use super::types::RankInitReport;
use crate::scheduler::{ContinuousScheduler, LookupCounters};

/// Reads the switch before anything loads; a bad value or a pipeline of several stages stops the start.
pub(super) fn check_start(pp_size: usize) -> Result<()> {
    if PromptLookupConfig::from_env()?.is_some() {
        ensure!(
            pp_size <= 1,
            "ONECAT_PROMPT_LOOKUP: pipeline stages (--pp {pp_size}) are not supported, only GPUs of one stage \
             (--tp 1, 2 or 4)"
        );
    }
    Ok(())
}

/// Captures every verify shape of an own-round runner that its drafter has not captured already, in rank lockstep.
/// A shape that fails on any rank stops the start on every rank, so all ranks hold the same graphs.
pub(super) fn capture(
    ctx: &RankCtx,
    runner: &mut dyn ModelRunner,
    graph_cache: &GraphCache,
    stream: OnecatStream,
) -> Result<()> {
    let Some(caps) = runner.prompt_lookup().filter(|c| c.own_rounds) else {
        return Ok(());
    };
    if !ctx.plan.enable_cudagraph {
        return Ok(());
    }
    let max_k = runner.mtp_steps();
    for &(chats, drafts) in &caps.tiers {
        let short = lookup_graph_key(chats, drafts, max_k);
        let lens = std::iter::once((short, None)).chain(
            caps.long_kv
                .iter()
                .enumerate()
                .map(|(t, &len)| (long_verify_graph_key(t, short), Some(len))),
        );
        for (key, len) in lens {
            if graph_cache.has(key) {
                continue;
            }
            capture_verify(
                ctx,
                runner,
                graph_cache,
                chats,
                drafts,
                max_k,
                key,
                len,
                stream,
            )
            .map_err(|e| {
                anyhow!("prompt lookup graph chats={chats} drafts={drafts} kv={len:?}: {e}")
            })?;
        }
    }
    Ok(())
}

/// The switch's settings and what every rank's runner supports. On with a runner that has no such verify path: an error.
pub(super) fn agree(
    reports: &[RankInitReport],
) -> Result<(Option<PromptLookupConfig>, Option<LookupCaps>)> {
    agree_with(PromptLookupConfig::from_env()?, reports)
}

fn agree_with(
    cfg: Option<PromptLookupConfig>,
    reports: &[RankInitReport],
) -> Result<(Option<PromptLookupConfig>, Option<LookupCaps>)> {
    if cfg.is_none() {
        return Ok((None, None));
    }
    let caps = reports.first().and_then(|r| r.prompt_lookup.clone());
    ensure!(
        reports.iter().all(|r| r.prompt_lookup == caps),
        "ONECAT_PROMPT_LOOKUP: the ranks disagree on the verify shapes: fault, start stopped"
    );
    let caps = caps.context(
        "ONECAT_PROMPT_LOOKUP: this model has no verify step for several tokens as it is loaded (a model with recurrent \
         state needs its MTP or draft weights and --mtp-steps above 0); unset the switch",
    )?;
    Ok((cfg, Some(caps)))
}

/// `build(..)` with the lookup and the prompt chunk pairs of these reports.
pub(super) fn attach(
    scheduler: ContinuousScheduler,
    reports: &[RankInitReport],
) -> Result<ContinuousScheduler> {
    let (cfg, caps) = agree(reports)?;
    let pair = reports.first().and_then(|r| r.prompt_pair);
    ensure!(
        reports.iter().all(|r| r.prompt_pair == pair),
        "ONECAT_PREFILL_MICROBATCH: the ranks disagree on the chunk pairs: fault, start stopped"
    );
    Ok(scheduler
        .with_prompt_lookup(cfg, caps)
        .with_prompt_pair(pair))
}

impl LookupCounters {
    pub(crate) fn since(&self, before: &Self) -> Self {
        Self {
            rounds: self.rounds.saturating_sub(before.rounds),
            drafts: self.drafts.saturating_sub(before.drafts),
            proposed: self.proposed.saturating_sub(before.proposed),
            accepted: self.accepted.saturating_sub(before.accepted),
            cooldowns: self.cooldowns.saturating_sub(before.cooldowns),
            declined: self.declined.saturating_sub(before.declined),
        }
    }

    /// Accepted over proposed tokens of the copied drafts (`None` before the first one).
    pub fn accept_rate(&self) -> Option<f64> {
        (self.proposed > 0).then(|| self.accepted as f64 / self.proposed as f64)
    }
}

impl SpecTelemetryStats {
    /// A copy with the scheduler's lookup totals (`None` = off).
    pub(super) fn with_lookup(&self, lookup: Option<LookupCounters>) -> Self {
        Self {
            lookup,
            ..self.clone()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::pd_api::spec_solo_wiring_tests::report;

    #[test]
    fn ranks_agree_or_the_start_stops() {
        let cfg = Some(PromptLookupConfig::default());
        let mut two = [report(0, None, 0), report(1, None, 0)];
        assert_eq!(agree_with(None, &two).unwrap(), (None, None));
        let none = agree_with(cfg, &two).unwrap_err().to_string();
        assert!(none.contains("no verify step"), "{none}");
        for r in &mut two {
            r.prompt_lookup = Some(LookupCaps::overrides());
        }
        let (c, caps) = agree_with(cfg, &two).unwrap();
        assert_eq!((c, caps), (cfg, Some(LookupCaps::overrides())));
        two[1].prompt_lookup = None;
        assert!(agree_with(cfg, &two).is_err());
    }

    #[test]
    fn counters_since_a_mark() {
        let a = LookupCounters {
            rounds: 2,
            drafts: 3,
            proposed: 21,
            accepted: 14,
            cooldowns: 1,
            declined: 4,
        };
        assert_eq!(a.since(&a), LookupCounters::default());
        assert_eq!(a.since(&LookupCounters::default()), a);
        assert_eq!(a.accept_rate(), Some(14.0 / 21.0));
        assert_eq!(LookupCounters::default().accept_rate(), None);
    }
}
