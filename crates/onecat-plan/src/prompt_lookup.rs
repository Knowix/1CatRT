// SPDX-License-Identifier: Apache-2.0
// 1CatRT #87 — `ONECAT_PROMPT_LOOKUP`: drafts copied from a chat's own text, for any model and GPU count.
//
//   unset, empty, `0`, `off`   off (default): no lookup, no extra graph, no scheduling change
//   `1`, `on`                  on with the defaults below
//   `key=value[,key=value...]` on, with these settings changed:
//     draft=1..7      most drafted tokens per chat and round (default 7)
//     match=2..32     shortest repeated tail that starts a draft (default 5)
//     over=2..32      shortest repeated tail that replaces a loaded drafter's own draft (default 12)
//     misses=1..16    lookups in a row with no accepted token that pause a chat (default 2)
//     pause=1..256    steps the chat then waits; doubles while it keeps missing, up to 16 times this (default 4)
//     lag=0..1        how far a chat whose own repeats often mislead may fall behind the usual steps in shared rounds,
//                     as a share of its own steps (default 0.01; on top of one step). 1 = down to half speed
//     row_cost=0..1   fixes the time of one more verify row, as a share of a one-row step. Unset: the engine
//                     starts from 0.12 and measures its own steps, so nothing is tuned to one machine
// Anything else stops the start. Guide: docs/features/prompt-lookup.md.

use anyhow::{Result, anyhow, bail};

pub const ENV_PROMPT_LOOKUP: &str = "ONECAT_PROMPT_LOOKUP";
/// Most drafted tokens per chat and round (the verify paths hold 8 rows per chat).
pub const PROMPT_LOOKUP_MAX_DRAFT: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PromptLookupConfig {
    pub draft: usize,
    pub min_match: usize,
    pub over_drafter: usize,
    pub misses: u32,
    pub pause: u32,
    pub lag: f64,
    /// `None`: measured while serving.
    pub row_cost: Option<f64>,
}

impl Default for PromptLookupConfig {
    fn default() -> Self {
        Self {
            draft: PROMPT_LOOKUP_MAX_DRAFT,
            min_match: 5,
            over_drafter: 12,
            misses: 2,
            pause: 4,
            lag: 0.01,
            row_cost: None,
        }
    }
}

impl PromptLookupConfig {
    /// `None` = off.
    pub fn from_env() -> Result<Option<Self>> {
        Self::parse(std::env::var(ENV_PROMPT_LOOKUP).ok().as_deref())
    }

    pub fn parse(value: Option<&str>) -> Result<Option<Self>> {
        let mut cfg = Self::default();
        let text = match value.map(str::trim) {
            None | Some("" | "0" | "off") => return Ok(None),
            Some("1" | "on") => return Ok(Some(cfg)),
            Some(text) => text,
        };
        for part in text.split(',') {
            let (key, v) = part.split_once('=').ok_or_else(|| {
                anyhow!("{ENV_PROMPT_LOOKUP}={text}: expected 0/off, 1/on or key=value pairs")
            })?;
            let (key, v) = (key.trim(), v.trim());
            let int = |lo: usize, hi: usize| -> Result<usize> {
                v.parse()
                    .ok()
                    .filter(|n| (lo..=hi).contains(n))
                    .ok_or_else(|| anyhow!("{ENV_PROMPT_LOOKUP}: {key}={v} must be {lo}..={hi}"))
            };
            let share = || -> Result<f64> {
                v.parse()
                    .ok()
                    .filter(|x| (0.0..=1.0).contains(x))
                    .ok_or_else(|| anyhow!("{ENV_PROMPT_LOOKUP}: {key}={v} must be 0..=1"))
            };
            match key {
                "draft" => cfg.draft = int(1, PROMPT_LOOKUP_MAX_DRAFT)?,
                "match" => cfg.min_match = int(2, 32)?,
                "over" => cfg.over_drafter = int(2, 32)?,
                "misses" => cfg.misses = int(1, 16)? as u32,
                "pause" => cfg.pause = int(1, 256)? as u32,
                "lag" => cfg.lag = share()?,
                "row_cost" => cfg.row_cost = Some(share()?),
                _ => bail!(
                    "{ENV_PROMPT_LOOKUP}: unknown key {key} (draft, match, over, misses, pause, lag, row_cost)"
                ),
            }
        }
        Ok(Some(cfg))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_values_and_defaults() {
        for off in [None, Some(""), Some("0"), Some("off"), Some(" off ")] {
            assert_eq!(PromptLookupConfig::parse(off).unwrap(), None, "{off:?}");
        }
        for on in ["1", "on", " on "] {
            assert_eq!(
                PromptLookupConfig::parse(Some(on)).unwrap(),
                Some(PromptLookupConfig::default()),
                "{on}"
            );
        }
    }

    #[test]
    fn every_key_is_read() {
        let got = PromptLookupConfig::parse(Some(
            "draft=3, match=6,over=20,misses=1,pause=9,lag=0.5,row_cost=0.2",
        ));
        let want = PromptLookupConfig {
            draft: 3,
            min_match: 6,
            over_drafter: 20,
            misses: 1,
            pause: 9,
            lag: 0.5,
            row_cost: Some(0.2),
        };
        assert_eq!(got.unwrap(), Some(want));
    }

    #[test]
    fn bad_values_stop_the_start() {
        for bad in [
            "yes",
            "2",
            "draft=0",
            "draft=8",
            "draft",
            "match=1",
            "match=33",
            "over=x",
            "misses=0",
            "pause=0",
            "lag=-0.1",
            "lag=2",
            "row_cost=1.5",
            "row_cost=nan",
            "width=4",
            "draft=4,",
        ] {
            assert!(PromptLookupConfig::parse(Some(bad)).is_err(), "{bad}");
        }
    }
}
