// SPDX-License-Identifier: Apache-2.0
// 1CatRT — EP expert placement map (W9): which rank owns each routed expert of each layer.
// Default is `plan::place_experts_lpt` (whole-expert bytes). A map file replaces it, per layer:
//
//   # dsv41 ep placement v1
//   tp 4
//   experts 384
//   layers 40
//   L 0 <owner of expert 0> <owner of expert 1> ... <owner of expert 383>
//   L 1 ...
//
// `#` lines are comments. Every layer appears exactly once and every rank owns at least one
// expert in every layer. The engine reads it with `ONECAT_EXL3_PLACEMENT=<path>`.

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};

use crate::exl3::Exl3Linear;
use crate::plan::{layer_experts, place_experts_lpt, whole_bytes};

pub const MAP_HEADER: &str = "# dsv41 ep placement v1";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementMap {
    pub tp: usize,
    pub num_experts: usize,
    /// `owners[layer][expert]` = rank.
    pub owners: Vec<Vec<usize>>,
}

impl PlacementMap {
    pub fn num_layers(&self) -> usize {
        self.owners.len()
    }

    pub fn layer(&self, layer: usize) -> Result<&[usize]> {
        self.owners
            .get(layer)
            .map(Vec::as_slice)
            .with_context(|| format!("placement map has no layer {layer}"))
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(self.tp >= 1, "placement map: tp 0");
        for (l, o) in self.owners.iter().enumerate() {
            ensure!(
                o.len() == self.num_experts,
                "placement map layer {l}: {} owners, expected {}",
                o.len(),
                self.num_experts
            );
            let mut n = vec![0usize; self.tp];
            for (e, &r) in o.iter().enumerate() {
                ensure!(
                    r < self.tp,
                    "placement map layer {l} expert {e}: rank {r} >= tp"
                );
                n[r] += 1;
            }
            ensure!(
                n.iter().all(|&c| c > 0),
                "placement map layer {l}: a rank owns no expert ({n:?})"
            );
        }
        Ok(())
    }

    pub fn parse(text: &str) -> Result<Self> {
        let mut lines = text.lines().enumerate().filter(|(_, s)| {
            let s = s.trim();
            !s.is_empty() && !s.starts_with('#')
        });
        let mut head = |key: &str| -> Result<usize> {
            let (i, s) = lines
                .next()
                .with_context(|| format!("placement map: no '{key}'"))?;
            let v = s
                .trim()
                .strip_prefix(key)
                .with_context(|| format!("placement map line {}: expected '{key} N'", i + 1))?;
            v.trim()
                .parse()
                .with_context(|| format!("placement map line {}: bad {key}", i + 1))
        };
        let (tp, num_experts, num_layers) = (head("tp")?, head("experts")?, head("layers")?);
        let mut owners: Vec<Option<Vec<usize>>> = vec![None; num_layers];
        for (i, s) in lines {
            let mut f = s.split_ascii_whitespace();
            ensure!(
                f.next() == Some("L"),
                "placement map line {}: expected 'L'",
                i + 1
            );
            let l: usize = f
                .next()
                .with_context(|| format!("line {}: no layer", i + 1))?
                .parse()
                .with_context(|| format!("line {}: bad layer", i + 1))?;
            ensure!(
                l < num_layers,
                "placement map line {}: layer {l} >= {num_layers}",
                i + 1
            );
            ensure!(owners[l].is_none(), "placement map: layer {l} listed twice");
            let o = f
                .map(|v| v.parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("placement map line {}: bad owner", i + 1))?;
            owners[l] = Some(o);
        }
        let owners = owners
            .into_iter()
            .enumerate()
            .map(|(l, o)| o.with_context(|| format!("placement map: layer {l} missing")))
            .collect::<Result<Vec<_>>>()?;
        let m = Self {
            tp,
            num_experts,
            owners,
        };
        m.validate()?;
        Ok(m)
    }

    pub fn to_text(&self) -> String {
        let mut s = format!(
            "{MAP_HEADER}\ntp {}\nexperts {}\nlayers {}\n",
            self.tp,
            self.num_experts,
            self.num_layers()
        );
        for (l, o) in self.owners.iter().enumerate() {
            s.push_str(&format!("L {l}"));
            for r in o {
                s.push_str(&format!(" {r}"));
            }
            s.push('\n');
        }
        s
    }
}

/// FNV-1a 64 of a map file, for the load log line (identifies the file, not a security hash).
pub fn fnv64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Whole-expert device bytes of every expert of a layer (what LPT balances).
pub fn layer_expert_bytes(
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
) -> Result<Vec<u64>> {
    Ok(layer_experts(lins, layer, num_experts)?
        .iter()
        .map(|t| t.iter().map(whole_bytes).sum())
        .collect())
}

/// The engine's default placement for every layer, as a map.
pub fn lpt_map(
    lins: &BTreeMap<String, Exl3Linear>,
    num_layers: usize,
    num_experts: usize,
    tp: usize,
) -> Result<PlacementMap> {
    let owners = (0..num_layers)
        .map(|l| {
            Ok(place_experts_lpt(
                &layer_expert_bytes(lins, l, num_experts)?,
                tp,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(PlacementMap {
        tp,
        num_experts,
        owners,
    })
}

/// Routed-expert bytes per rank over `layers`, for `map` and for the LPT default.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementBytes {
    pub map: Vec<u64>,
    pub lpt: Vec<u64>,
}

impl PlacementBytes {
    /// Bytes above the LPT budget on the worst rank (0 when every rank fits).
    /// The budget is the largest LPT rank: no GPU holds more routed bytes than the fullest
    /// GPU already does by default.
    pub fn excess_over_lpt(&self) -> u64 {
        let cap = self.lpt.iter().copied().max().unwrap_or(0);
        self.map
            .iter()
            .map(|&b| b.saturating_sub(cap))
            .max()
            .unwrap_or(0)
    }
}

pub fn placement_bytes(
    lins: &BTreeMap<String, Exl3Linear>,
    map: &PlacementMap,
    layers: std::ops::Range<usize>,
) -> Result<PlacementBytes> {
    let mut out = PlacementBytes {
        map: vec![0; map.tp],
        lpt: vec![0; map.tp],
    };
    for l in layers {
        let b = layer_expert_bytes(lins, l, map.num_experts)?;
        let lpt = place_experts_lpt(&b, map.tp);
        for (e, &r) in map.layer(l)?.iter().enumerate() {
            out.map[r] += b[e];
            out.lpt[lpt[e]] += b[e];
        }
    }
    Ok(out)
}

/// Checks a map against the engine's topology before any layer is loaded.
pub fn check_map(map: &PlacementMap, tp: usize, num_experts: usize, layers: usize) -> Result<()> {
    map.validate()?;
    if map.tp != tp || map.num_experts != num_experts || map.num_layers() < layers {
        bail!(
            "placement map is tp {} / {} experts / {} layers; the engine needs tp {tp} / \
             {num_experts} experts / {layers} layers",
            map.tp,
            map.num_experts,
            map.num_layers()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_round_trip() {
        let m = PlacementMap {
            tp: 2,
            num_experts: 4,
            owners: vec![vec![0, 1, 1, 0], vec![1, 0, 0, 1]],
        };
        let t = m.to_text();
        assert!(t.starts_with(MAP_HEADER));
        assert_eq!(PlacementMap::parse(&t).unwrap(), m);
        assert_eq!(fnv64(t.as_bytes()), fnv64(m.to_text().as_bytes()));
    }

    #[test]
    fn rejects_bad_maps() {
        let ok = "tp 2\nexperts 2\nlayers 1\nL 0 0 1\n";
        assert!(PlacementMap::parse(ok).is_ok());
        for bad in [
            "tp 2\nexperts 2\nlayers 1\nL 0 0 2\n",          // rank >= tp
            "tp 2\nexperts 2\nlayers 1\nL 0 0 0\n",          // rank 1 owns nothing
            "tp 2\nexperts 2\nlayers 2\nL 0 0 1\n",          // layer 1 missing
            "tp 2\nexperts 2\nlayers 1\nL 0 0 1\nL 0 1 0\n", // twice
            "tp 2\nexperts 2\nlayers 1\nL 0 0 1 0\n",        // too many owners
            "experts 2\ntp 2\nlayers 1\nL 0 0 1\n",          // header order
        ] {
            assert!(PlacementMap::parse(bad).is_err(), "{bad}");
        }
        let m = PlacementMap::parse(ok).unwrap();
        assert!(check_map(&m, 2, 2, 1).is_ok());
        assert!(check_map(&m, 4, 2, 1).is_err());
        assert!(check_map(&m, 2, 2, 2).is_err());
    }

    #[test]
    fn excess_is_measured_against_the_fullest_lpt_rank() {
        let b = PlacementBytes {
            map: vec![10, 12],
            lpt: vec![11, 11],
        };
        assert_eq!(b.excess_over_lpt(), 1);
        let same = PlacementBytes {
            map: vec![11, 10],
            lpt: vec![10, 11],
        };
        assert_eq!(same.excess_over_lpt(), 0);
    }
}
