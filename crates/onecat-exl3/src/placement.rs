// SPDX-License-Identifier: Apache-2.0
// 1CatRT — EP expert placement map (W9) with per-expert sources (W10): which rank owns each routed
// expert of each layer, and which EXL3 checkpoint it is read from. Default without a map: LPT by
// whole-expert bytes (`plan::place_experts_lpt`), every expert from `ONECAT_EXL3_DIR`.
//
//   # dsv41 ep placement v2
//   tp 4
//   experts 384
//   layers 40
//   source 1 /path/to/other-exl3-pack      (optional; ids 1.. in order; 0 = ONECAT_EXL3_DIR)
//   L 0 <owner of expert 0> <owner of expert 1> ... <owner of expert 383>
//   L 1 ...
//   X <layer> <expert> <source>              (optional; an expert read from source >= 1)
//
// `#` lines are comments. Every layer appears exactly once and every rank owns at least one
// expert in every layer. A relative source path is taken from the map file's directory. A source
// is an EXL3 checkpoint with the same tensor names (`layers.L.ffn.experts.E.w{1,2,3}`); shards
// may be missing as long as every expert named by an `X` line is present. v1 maps (no `source` /
// `X` lines) are read the same way. The engine reads it with `ONECAT_EXL3_PLACEMENT=<path>`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};

use crate::exl3::{Exl3Linear, linear_from};
use crate::expert_pack::LayerSources;
use crate::plan::place_experts_lpt;
use crate::st::ShardedSafetensors;

pub const MAP_HEADER: &str = "# dsv41 ep placement v2";

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PlacementMap {
    pub tp: usize,
    pub num_experts: usize,
    /// `owners[layer][expert]` = rank.
    pub owners: Vec<Vec<usize>>,
    /// `sources[i]` = checkpoint dir of source id `i + 1`, as written in the file.
    pub sources: Vec<String>,
    /// `(layer, expert)` -> source id (>= 1). Experts not listed come from source 0.
    pub upgrades: BTreeMap<(usize, usize), usize>,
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

    pub fn source_of(&self, layer: usize, expert: usize) -> usize {
        self.upgrades.get(&(layer, expert)).copied().unwrap_or(0)
    }

    /// Source id of every expert of `layer`.
    pub fn layer_sources(&self, layer: usize) -> Vec<usize> {
        (0..self.num_experts)
            .map(|e| self.source_of(layer, e))
            .collect()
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
        for (&(l, e), &s) in &self.upgrades {
            ensure!(
                l < self.num_layers() && e < self.num_experts,
                "placement map: X {l} {e} out of range"
            );
            ensure!(
                s >= 1 && s <= self.sources.len(),
                "placement map: X {l} {e} names source {s}, {} declared",
                self.sources.len()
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
        let mut m = Self {
            tp,
            num_experts,
            ..Default::default()
        };
        let num = |v: Option<&str>, i: usize, what: &str| -> Result<usize> {
            v.with_context(|| format!("placement map line {}: no {what}", i + 1))?
                .parse()
                .with_context(|| format!("placement map line {}: bad {what}", i + 1))
        };
        for (i, s) in lines {
            let mut f = s.split_ascii_whitespace();
            match f.next() {
                Some("L") => {
                    let l = num(f.next(), i, "layer")?;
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
                Some("source") => {
                    let id = num(f.next(), i, "source id")?;
                    ensure!(
                        id == m.sources.len() + 1,
                        "placement map line {}: source ids must be 1, 2, ... in order",
                        i + 1
                    );
                    let path = f.collect::<Vec<_>>().join(" ");
                    ensure!(!path.is_empty(), "placement map line {}: no path", i + 1);
                    m.sources.push(path);
                }
                Some("X") => {
                    let (l, e, src) = (
                        num(f.next(), i, "layer")?,
                        num(f.next(), i, "expert")?,
                        num(f.next(), i, "source")?,
                    );
                    ensure!(
                        f.next().is_none(),
                        "placement map line {}: X takes 3 numbers",
                        i + 1
                    );
                    ensure!(
                        m.upgrades.insert((l, e), src).is_none(),
                        "placement map: X {l} {e} listed twice"
                    );
                }
                _ => bail!(
                    "placement map line {}: expected 'L', 'X' or 'source'",
                    i + 1
                ),
            }
        }
        m.owners = owners
            .into_iter()
            .enumerate()
            .map(|(l, o)| o.with_context(|| format!("placement map: layer {l} missing")))
            .collect::<Result<Vec<_>>>()?;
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
        for (i, p) in self.sources.iter().enumerate() {
            s.push_str(&format!("source {} {p}\n", i + 1));
        }
        for (l, o) in self.owners.iter().enumerate() {
            s.push_str(&format!("L {l}"));
            for r in o {
                s.push_str(&format!(" {r}"));
            }
            s.push('\n');
        }
        for (&(l, e), &src) in &self.upgrades {
            s.push_str(&format!("X {l} {e} {src}\n"));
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

/// One extra EXL3 checkpoint (source id >= 1): its index and only the expert linears the map
/// reads from it (a partial download is fine).
pub struct SourcePack {
    pub dir: PathBuf,
    pub st: ShardedSafetensors,
    pub lins: BTreeMap<String, Exl3Linear>,
}

/// Opens every source of `map` (relative paths from `base`, the map file's directory) and checks
/// that each `X` expert's w1/w2/w3 (trellis, suh, svh) is present there.
pub fn open_sources(map: &PlacementMap, base: &Path) -> Result<Vec<SourcePack>> {
    let mut packs = Vec::with_capacity(map.sources.len());
    for (i, p) in map.sources.iter().enumerate() {
        let path = Path::new(p);
        let dir = if path.is_absolute() {
            path.to_path_buf()
        } else {
            base.join(path)
        };
        let st = ShardedSafetensors::open_partial(&dir)
            .with_context(|| format!("placement source {} ({})", i + 1, dir.display()))?;
        packs.push(SourcePack {
            dir,
            st,
            lins: BTreeMap::new(),
        });
    }
    for (&(l, e), &s) in &map.upgrades {
        let pack = &mut packs[s - 1];
        for w in ["w1", "w2", "w3"] {
            let name = format!("layers.{l}.ffn.experts.{e}.{w}");
            let lin = linear_from(&pack.st, &name).with_context(|| {
                format!("placement source {s} ({}): {name}", pack.dir.display())
            })?;
            pack.lins.insert(name, lin);
        }
    }
    Ok(packs)
}

/// The main checkpoint plus the extra sources of a map.
pub struct Sources<'a> {
    pub main_st: &'a ShardedSafetensors,
    pub main_lins: &'a BTreeMap<String, Exl3Linear>,
    pub packs: &'a [SourcePack],
}

impl<'a> Sources<'a> {
    /// Where each expert of `layer` comes from under `map` (`None`: all from the main one).
    pub fn layer(
        &self,
        map: Option<&PlacementMap>,
        layer: usize,
        num_experts: usize,
    ) -> LayerSources<'a> {
        let mut sts = vec![self.main_st];
        let mut lins = vec![self.main_lins];
        for p in self.packs {
            sts.push(&p.st);
            lins.push(&p.lins);
        }
        LayerSources {
            sts,
            lins,
            of: map.map_or_else(|| vec![0; num_experts], |m| m.layer_sources(layer)),
        }
    }
}

/// The engine's default placement for every layer, as a map (every expert from source 0).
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
        ..Default::default()
    })
}

/// Whole-expert device bytes of every expert of a layer from one checkpoint.
pub fn layer_expert_bytes(
    lins: &BTreeMap<String, Exl3Linear>,
    layer: usize,
    num_experts: usize,
) -> Result<Vec<u64>> {
    Ok(crate::plan::layer_experts(lins, layer, num_experts)?
        .iter()
        .map(|t| t.iter().map(crate::plan::whole_bytes).sum())
        .collect())
}

/// Routed-expert bytes per rank over `layers`: `map` with its sources, and the LPT default with
/// every expert from the main checkpoint (what the engine loads without a map).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementBytes {
    pub map: Vec<u64>,
    pub lpt: Vec<u64>,
    /// Experts the map puts on another rank than LPT does (0: the map changes nothing).
    pub moved: usize,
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

    /// Bytes above the rank's own LPT bytes on the worst rank: 0 means no GPU holds more than it
    /// does without the map, whatever else shares that GPU's memory.
    pub fn excess_over_own_lpt(&self) -> u64 {
        self.map
            .iter()
            .zip(&self.lpt)
            .map(|(&m, &l)| m.saturating_sub(l))
            .max()
            .unwrap_or(0)
    }

    /// The load-time budget: without a slack no rank may exceed its own LPT bytes; with one, no
    /// rank may exceed the fullest LPT rank plus `slack_mib`.
    pub fn check_budget(&self, slack_mib: Option<u64>) -> Result<()> {
        let (excess, limit) = match slack_mib {
            Some(s) => (self.excess_over_lpt(), s << 20),
            None => (self.excess_over_own_lpt(), 0),
        };
        let mib = |b: &[u64]| -> Vec<f64> { b.iter().map(|&x| x as f64 / 1048576.0).collect() };
        ensure!(
            excess <= limit,
            "placement map puts {:.1} MiB more routed experts on a rank than its budget \
             (map {:?} MiB, LPT {:?} MiB, slack {slack_mib:?} MiB)",
            excess as f64 / 1048576.0,
            mib(&self.map),
            mib(&self.lpt)
        );
        Ok(())
    }
}

pub fn placement_bytes(
    src: &Sources,
    map: &PlacementMap,
    layers: std::ops::Range<usize>,
) -> Result<PlacementBytes> {
    let mut out = PlacementBytes {
        map: vec![0; map.tp],
        lpt: vec![0; map.tp],
        moved: 0,
    };
    for l in layers {
        let b0 = layer_expert_bytes(src.main_lins, l, map.num_experts)?;
        let lpt = place_experts_lpt(&b0, map.tp);
        let b = src.layer(Some(map), l, map.num_experts).bytes(l)?;
        for (e, &r) in map.layer(l)?.iter().enumerate() {
            out.map[r] += b[e];
            out.lpt[lpt[e]] += b0[e];
            out.moved += usize::from(r != lpt[e]);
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
        let mut m = PlacementMap {
            tp: 2,
            num_experts: 4,
            owners: vec![vec![0, 1, 1, 0], vec![1, 0, 0, 1]],
            ..Default::default()
        };
        let t = m.to_text();
        assert!(t.starts_with(MAP_HEADER));
        assert_eq!(PlacementMap::parse(&t).unwrap(), m);
        assert_eq!(fnv64(t.as_bytes()), fnv64(m.to_text().as_bytes()));
        // With sources and upgrades.
        m.sources = vec!["/srv/a b".into(), "rel/dir".into()];
        m.upgrades.insert((1, 3), 2);
        m.upgrades.insert((0, 0), 1);
        let t = m.to_text();
        let back = PlacementMap::parse(&t).unwrap();
        assert_eq!(back, m);
        assert_eq!(back.layer_sources(1), vec![0, 0, 0, 2]);
        assert_eq!(back.source_of(0, 0), 1);
        // A v1 file (no sources) still parses.
        let v1 = "# dsv41 ep placement v1\ntp 2\nexperts 2\nlayers 1\nL 0 0 1\n";
        assert!(PlacementMap::parse(v1).unwrap().upgrades.is_empty());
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
            "tp 2\nexperts 2\nlayers 1\nL 0 0 1\nX 0 1 1\n", // undeclared source
            "tp 2\nexperts 2\nlayers 1\nsource 2 /a\nL 0 0 1\n", // ids out of order
            "tp 2\nexperts 2\nlayers 1\nsource 1 /a\nL 0 0 1\nX 0 2 1\n", // expert >= 2
            "tp 2\nexperts 2\nlayers 1\nsource 1 /a\nL 0 0 1\nX 0 1 1\nX 0 1 1\n", // twice
            "tp 2\nexperts 2\nlayers 1\nsource 1 /a\nL 0 0 1\nX 0 1 0\n", // source 0
            "tp 2\nexperts 2\nlayers 1\nL 0 0 1\nQ 1\n",     // unknown line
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
            moved: 1,
        };
        assert_eq!(b.excess_over_lpt(), 1);
        assert_eq!(b.excess_over_own_lpt(), 1);
        let same = PlacementBytes {
            map: vec![11, 10],
            lpt: vec![10, 11],
            moved: 1,
        };
        assert_eq!(same.excess_over_lpt(), 0);
        // Rank 0 still grows by one byte over its own default.
        assert_eq!(same.excess_over_own_lpt(), 1);
        assert!(same.check_budget(None).is_err());
        assert!(same.check_budget(Some(0)).is_ok());
        assert!(b.check_budget(Some(0)).is_err());
        assert!(b.check_budget(Some(1)).is_ok());
    }
}
