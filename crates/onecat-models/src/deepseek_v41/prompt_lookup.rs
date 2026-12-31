// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — DeepSeek-V4.1 side of prompt lookup (`ONECAT_PROMPT_LOOKUP`, off by default).
//
// The scheduler drafts on the host (`MtpRoundInput::host_drafts`); here is only the verify round for those drafts:
// the rows `[last, d_0 .. d_{K-1}]` of each chat through the spec verify path (spec.rs: slots, c2 and Engram rollback),
// from its own verify graphs or eagerly. No drafter forward and no window cut.
//   without a drafter (`ONECAT_DSV41_SPEC` unset): `SpecMode::Host` holds the slots; the engine sees no MTP and runs
//     plain steps, with overlap scheduling, between the lookup rounds;
//   beside DSpark: the round also captures the drafter's context rows, so the sync keeps DSpark's context in step.
// A round holds at most `MAX_ROWS` rows (the 8-row verify the drafter paths use), so 1 chat verifies up to 7 drafts,
// 2 chats 3 each and 4 chats 1 each.

use std::time::Instant;

use anyhow::{Result, anyhow, ensure};
use onecat_ops::{Comm, GraphCache, OnecatStream, Session};
use onecat_plan::PromptLookupConfig;
use onecat_plan::prompt_lookup::ENV_PROMPT_LOOKUP;

use crate::{
    GraphCaptureDims, LookupCaps, ModelRunner, MtpRoundInput, lookup_bucket, lookup_graph_key,
    lookup_tiers,
};

use super::DeepseekV41Rank;
use super::spec::{Dsv41Spec, ENV_SPEC, SpecConfig, SpecMode, build_verify_step};
use super::spec_graph::spec_graph_kv_cap;
use super::spec_long::{long_verify_lens, tier_key, verify_kv_cap, verify_tier};
use super::types::SPEC_HIST_ROWS;

/// Most verify rows of a lookup round.
const MAX_ROWS: usize = SPEC_HIST_ROWS;

/// Verify rounds of host drafts (`Dsv41Spec::host`; `None` = the switch is off).
#[derive(Debug, Clone)]
pub struct HostRounds {
    pub tiers: Vec<(usize, usize)>,
    /// Lengths above the short capture length at which every shape is captured again (ascending).
    pub long_lens: Vec<i32>,
    cudagraph: bool,
    capture_k: usize,
    capture_kv: Option<i32>,
    verify_dims: Option<GraphCaptureDims>,
}

/// Drafts per chat of the switch, for a load whose own drafter is `mode`; the two older lookups are refused beside it.
pub fn host_drafts(
    get: impl Fn(&str) -> Option<String>,
    mode: SpecMode,
    widened: bool,
) -> Result<Option<usize>> {
    let Some(cfg) = PromptLookupConfig::parse(get(ENV_PROMPT_LOOKUP).as_deref())? else {
        return Ok(None);
    };
    ensure!(
        mode != SpecMode::Ngram,
        "{ENV_PROMPT_LOOKUP} replaces {ENV_SPEC}=ngram: unset one of them"
    );
    ensure!(
        !widened,
        "{ENV_PROMPT_LOOKUP} and ONECAT_DSV41_SPEC_LOOKUP both copy from the chat's text: unset one of them"
    );
    Ok(Some(cfg.draft))
}

/// The config of a load without its own drafter: `off`, or the slots and verify rounds for host drafts.
pub fn without_drafter(
    get: impl Fn(&str) -> Option<String>,
    log_every: u64,
    off: SpecConfig,
) -> Result<SpecConfig> {
    Ok(match host_drafts(get, SpecMode::Off, false)? {
        None => off,
        Some(k) => SpecConfig {
            mode: SpecMode::Host,
            k,
            log_every,
            lookup: None,
            host_k: Some(k),
        },
    })
}

impl HostRounds {
    pub fn new(cfg: &SpecConfig, max_batch: usize, cudagraph: bool) -> Option<Self> {
        Some(Self {
            tiers: lookup_tiers(max_batch, cfg.host_k?, MAX_ROWS),
            long_lens: Vec::new(),
            cudagraph,
            capture_k: 0,
            capture_kv: None,
            verify_dims: None,
        })
    }

    /// The long decode graphs' lengths, for a load without a drafter. (Beside DSpark a chat drafts only up to that
    /// drafter's verify length, so `spec_long.rs` decides.)
    pub fn set_long_lens(&mut self, long_lens: &[i32]) -> Result<()> {
        self.long_lens = if self.cudagraph {
            long_verify_lens(long_lens)?
        } else {
            Vec::new()
        };
        Ok(())
    }
}

impl SpecConfig {
    /// The runner drafts by itself, so the engine schedules its rounds (`ModelRunner::has_mtp`).
    pub fn drafts_itself(&self) -> bool {
        !matches!(self.mode, SpecMode::Off | SpecMode::Host)
    }

    /// Widest round of all, which sizes the candidate state slots.
    pub fn widest(&self) -> usize {
        self.k.max(self.host_k.unwrap_or(0))
    }
}

impl DeepseekV41Rank {
    /// The spec state when a drafter of its own drives it (not for a lookup-only load).
    pub(super) fn own_drafter(&self) -> Option<&Dsv41Spec> {
        self.spec.as_ref().filter(|s| s.cfg.drafts_itself())
    }

    fn host_rounds_mut(&mut self) -> Option<&mut HostRounds> {
        self.spec.as_mut()?.host.as_mut()
    }

    /// `ModelRunner::prompt_lookup`.
    pub(super) fn host_lookup_caps(&self) -> Option<LookupCaps> {
        let spec = self.spec.as_ref()?;
        let host = spec.host.as_ref()?;
        let long_kv = match &spec.graphs {
            Some(g) => g.long_lens.clone(),
            None => host.long_lens.clone(),
        };
        let short = spec_graph_kv_cap(self.graph_max_kv_len);
        Some(LookupCaps {
            own_rounds: true,
            drafter: spec.cfg.drafts_itself(),
            tiers: host.tiers.clone(),
            max_kv: if host.cudagraph {
                verify_kv_cap(short, &long_kv).max(0) as usize
            } else {
                usize::MAX
            },
            long_kv,
        })
    }

    /// A load without a drafter captures its lookup graphs here, not in spec_graph.rs.
    pub(super) fn host_captures(&self) -> bool {
        self.spec
            .as_ref()
            .is_some_and(|s| s.cfg.mode == SpecMode::Host)
    }

    pub(super) fn host_set_capture_k(&mut self, k: usize) {
        if let Some(h) = self.host_rounds_mut() {
            h.capture_k = k;
        }
    }

    pub(super) fn host_set_capture_kv(&mut self, kv: Option<i32>) {
        if let Some(h) = self.host_rounds_mut() {
            h.capture_kv = kv;
        }
    }

    pub(super) fn host_clear_capture(&mut self) {
        if let Some(h) = self.host_rounds_mut() {
            h.verify_dims = None;
        }
    }

    pub(super) fn host_prepare_verify(
        &mut self,
        sess: &Session,
        bucket: usize,
        stream: OnecatStream,
    ) -> Result<()> {
        self.spec_graph_clear_flags();
        let full = self.graph_max_kv_len;
        let (k, kv) = self
            .host_rounds_mut()
            .map_or((0, None), |h| (h.capture_k, h.capture_kv));
        ensure!(
            k > 0 && bucket * (k + 1) <= MAX_ROWS,
            "DSV41 prompt lookup graph: {bucket} chats x {k} drafts"
        );
        self.graph_max_kv_len = kv.unwrap_or_else(|| spec_graph_kv_cap(full));
        let dims = self.prepare_verify_capture(sess, bucket, k + 1, stream);
        self.graph_max_kv_len = full;
        let dims = dims?;
        if let Some(h) = self.host_rounds_mut() {
            h.verify_dims = Some(dims);
        }
        Ok(())
    }

    pub(super) fn host_verify_dims(&self) -> Option<GraphCaptureDims> {
        self.spec.as_ref()?.host.as_ref()?.verify_dims
    }

    /// One verify round of host drafts; returns `(drafts, verify)` as every spec round does.
    pub(super) fn host_round(
        &mut self,
        sess: &Session,
        comm: Option<&Comm>,
        graph_cache: &GraphCache,
        round: &MtpRoundInput,
        stream: OnecatStream,
    ) -> Result<(Vec<i32>, Vec<i32>)> {
        let t0 = Instant::now();
        self.spec_graph_clear_flags();
        let (b, k) = (
            round.num_seqs.max(0) as usize,
            round.mtp_steps.max(0) as usize,
        );
        let (k1, max_k) = (k + 1, self.mtp_steps());
        let caps = self.host_lookup_caps().ok_or_else(|| {
            anyhow!("DSV41 round with host drafts, but {ENV_PROMPT_LOOKUP} is off")
        })?;
        ensure!(
            (1..=self.step_io.max_batch).contains(&b) && k > 0 && b * k1 <= MAX_ROWS,
            "DSV41 prompt lookup round: {b} chats x {k} drafts"
        );
        let round_kv = round
            .base_kv_lens
            .iter()
            .max()
            .map_or(0, |&l| l + k1 as i32);
        let (tier, cap) = verify_tier(
            round_kv,
            spec_graph_kv_cap(self.graph_max_kv_len),
            &caps.long_kv,
        );
        let graph = lookup_bucket(&caps.tiers, b, k)
            .map(|bucket| (bucket, tier_key(tier, lookup_graph_key(bucket, k, max_k))))
            .filter(|&(_, key)| round_kv <= cap && graph_cache.has(key));

        let spec = self.spec_mut()?;
        if let Some(g) = spec.graphs.as_mut() {
            g.forget_round(); // the sync commits DSpark's context rows eagerly
        }
        let phys = spec.slots.begin_round(round)?;
        self.spec_engram_prewarm(&round.last_accepted_tokens, &phys);
        let step = build_verify_step(round, &round.host_drafts, &phys)?;
        if let Some((bucket, key)) = graph {
            self.spec_verify_upload(sess, &step, bucket, k1, stream)?;
            graph_cache.launch(key, stream)?;
        } else {
            self.prepare_step_phys(&step, stream)?;
            self.verify_save_c2 = true;
            self.spec_dspark_verify_capture(step.num_tokens);
            let fwd = self.forward_prepared_cancelable(
                sess,
                comm,
                step.forward_dims(),
                None,
                None,
                stream,
            );
            self.end_verify_capture();
            fwd?;
        }
        self.snapshot_verify_c2_by_slot(&phys, k1, stream)?;
        let verify = self.spec_finish_verify(sess, comm, round, b * k1, stream)?;
        let spec = self.spec_mut()?;
        spec.stats.rounds += 1;
        spec.stats.round_ms_sum += t0.elapsed().as_secs_f64() * 1e3;
        Ok((round.host_drafts.clone(), verify))
    }
}

#[cfg(test)]
mod tests {
    use super::super::spec::{ENV_SPEC_DSPARK_ALLOW, SpecSlots};
    use super::*;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |k| {
            let hit = pairs.iter().find(|p| p.0 == k)?;
            Some(hit.1.to_string())
        }
    }

    const DSPARK: [(&str, &str); 4] = [
        (ENV_SPEC, "dspark"),
        ("ONECAT_DSV41_SPEC_K", "4"),
        (ENV_SPEC_DSPARK_ALLOW, "1"),
        ("ONECAT_DSV41_SPEC_GRAPHS", "1"),
    ];

    #[test]
    fn off_leaves_every_config_as_it_was() {
        assert_eq!(SpecConfig::parse(env(&[])).unwrap().mode, SpecMode::Off);
        for off in ["", "0", "off"] {
            let get = move |k: &str| (k == ENV_PROMPT_LOOKUP).then(|| off.to_string());
            assert_eq!(SpecConfig::parse(get).unwrap().mode, SpecMode::Off);
        }
        let cfg = SpecConfig::parse(|k| DSPARK.iter().find(|p| p.0 == k).map(|p| p.1.to_string()))
            .unwrap();
        assert_eq!((cfg.host_k, cfg.widest()), (None, 4));
    }

    #[test]
    fn works_without_a_drafter() {
        for (cudagraph, long) in [(true, vec![262_144]), (false, vec![])] {
            let get = env(&[(ENV_PROMPT_LOOKUP, "1")]);
            let cfg = SpecConfig::parse(&get).unwrap();
            assert_eq!(
                (cfg.mode, cfg.k, cfg.drafts_itself()),
                (SpecMode::Host, 7, false)
            );
            let mut s = Dsv41Spec::build_with(cfg, 1, 4, 8, true, cudagraph, get)
                .unwrap()
                .unwrap();
            assert!(s.graphs.is_none());
            assert_eq!(
                s.slots.logical_usable(),
                SpecSlots::logical_usable_for(4, 7)
            );
            let h = s.host.as_mut().unwrap();
            assert_eq!(h.tiers, [(1, 7), (1, 3), (2, 3), (2, 1), (4, 1)]);
            h.set_long_lens(&[262_144]).unwrap();
            assert_eq!(h.long_lens, long);
        }
    }

    #[test]
    fn works_beside_dspark() {
        let get = |k: &str| {
            let on = (ENV_PROMPT_LOOKUP, "draft=7");
            let hit = DSPARK.iter().chain([&on]).find(|p| p.0 == k)?;
            Some(hit.1.to_string())
        };
        let cfg = SpecConfig::parse(get).unwrap();
        assert_eq!((cfg.k, cfg.host_k, cfg.draft_k()), (4, Some(7), 4));
        assert!(cfg.drafts_itself() && !cfg.uses_history());
        let s = Dsv41Spec::build_with(cfg, 1, 4, 8, true, true, get)
            .unwrap()
            .unwrap();
        assert!(s.graphs.is_some() && s.host.is_some());
        assert_eq!(
            s.slots.logical_usable(),
            SpecSlots::logical_usable_for(4, 7)
        );
    }

    #[test]
    fn older_lookups_and_bad_values_are_refused() {
        for pairs in [
            &[(ENV_SPEC, "ngram"), (ENV_PROMPT_LOOKUP, "1")][..],
            &[(ENV_PROMPT_LOOKUP, "yes")],
            &[
                (ENV_SPEC, "dspark"),
                ("ONECAT_DSV41_SPEC_LOOKUP", "7:16"),
                ("ONECAT_DSV41_SPEC_WINDOW", "p:0.8"),
                (ENV_PROMPT_LOOKUP, "1"),
            ],
        ] {
            assert!(SpecConfig::parse(env(pairs)).is_err(), "{pairs:?}");
        }
        // The same set without the new switch still parses.
        assert!(
            SpecConfig::parse(env(&[
                (ENV_SPEC, "dspark"),
                ("ONECAT_DSV41_SPEC_LOOKUP", "7:16"),
                ("ONECAT_DSV41_SPEC_WINDOW", "p:0.8"),
            ]))
            .is_ok()
        );
    }
}
