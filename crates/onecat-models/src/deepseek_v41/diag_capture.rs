// SPDX-License-Identifier: Apache-2.0
// 1CatRT — optb diagnostic captures (auditor CHECKPOINT-6): the shared shape of the in-situ dump hooks.
//
// Each capture is a `CaptureSpec` with its own environment prefix. Today:
//   MOE    ONECAT_DSV41_MOE_DUMP_*     routed-MoE inputs/partials (V9b, moe_dump.rs)
//   ENGRAM ONECAT_DSV41_ENGRAM_DUMP_*  in-situ Engram rows (V9c-s, owned by the Engram branch)
// Per prefix:
//   <P>_DIR         output dir; unset or empty = capture off
//   <P>_LAYERS      global layer ids, comma separated (spec default)
//   <P>_ROWS        rows (tokens) kept, from row 0 of the step (default 64)
//   <P>_MIN_TOKENS  only steps with at least this many tokens (default 2, so decode never captures)
//
// Rules shared by every capture:
//   - `check_at_load` (called once per rank from `DeepseekV41Rank::new_with_pp`) fails the load when a
//     variable does not parse, or when any capture is armed while CUDA graphs are on: the hooks copy
//     to the host and sync the stream, so they are eager only (the M3 configuration runs GRAPHS=0).
//   - One capture per (spec, rank, layer) per process: the first qualifying step, i.e. the first
//     prefill chunk of the first request (`claim`). Files are created with create_new, never overwritten.
//   - Files go under <dir>/L<layer:02>/ with the spec's file prefix; every capture also writes the
//     step's token ids and positions of the kept rows (`<prefix>tok_rR.i32`, `<prefix>pos_rR.i32`,
//     recorded by `note_step` in prepare_step) and logs one line:
//       "diag capture written" capture=<name> layer= rank= rows= num_tokens= pos0= tok0= dir=
//   - Unset, a hook costs one OnceLock read per call.

use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use anyhow::{Context, Result, anyhow, bail, ensure};

pub(super) struct CaptureSpec {
    /// Index into the per-spec caches (unique, < ALL.len()).
    pub idx: usize,
    /// Short name in the log line (capture=<name>).
    pub name: &'static str,
    /// Environment prefix (<prefix>_DIR, _LAYERS, _ROWS, _MIN_TOKENS).
    pub prefix: &'static str,
    pub default_layers: &'static str,
    /// Prefix of every file this capture writes (keeps two captures apart in one dir).
    pub file_prefix: &'static str,
}

pub(super) const MOE: CaptureSpec = CaptureSpec {
    idx: 0,
    name: "moe",
    prefix: "ONECAT_DSV41_MOE_DUMP",
    default_layers: "1,14,20,39",
    file_prefix: "",
};

pub(super) const ENGRAM: CaptureSpec = CaptureSpec {
    idx: 1,
    name: "engram",
    prefix: "ONECAT_DSV41_ENGRAM_DUMP",
    default_layers: "1,14",
    file_prefix: "engram_",
};

pub(super) const ALL: [&CaptureSpec; 2] = [&MOE, &ENGRAM];

#[derive(Debug, Clone, PartialEq)]
pub(super) struct CaptureCfg {
    pub dir: PathBuf,
    pub layers: Vec<usize>,
    pub rows: usize,
    pub min_tokens: i32,
}

/// Comma-separated layer ids ("1,14,20,39"); empty items are ignored.
pub(super) fn parse_layers(s: &str) -> Result<Vec<usize>> {
    let v = s
        .split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty())
        .map(|x| {
            x.parse::<usize>()
                .map_err(|e| anyhow!("layer list {s:?}: {x:?}: {e}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(!v.is_empty(), "layer list {s:?} is empty");
    Ok(v)
}

impl CaptureCfg {
    /// `get` reads one variable (std::env in the engine, a map in tests). Ok(None) = capture off.
    pub(super) fn from_vars(
        spec: &CaptureSpec,
        get: impl Fn(&str) -> Option<String>,
    ) -> Result<Option<Self>> {
        let var = |s: &str| {
            get(&format!("{}_{s}", spec.prefix))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        let Some(dir) = var("DIR") else {
            return Ok(None);
        };
        let p = spec.prefix;
        let layers = parse_layers(&var("LAYERS").unwrap_or(spec.default_layers.into()))
            .with_context(|| format!("{p}_LAYERS"))?;
        let rows: usize = var("ROWS")
            .unwrap_or("64".into())
            .parse()
            .with_context(|| format!("{p}_ROWS"))?;
        let min_tokens: i32 = var("MIN_TOKENS")
            .unwrap_or("2".into())
            .parse()
            .with_context(|| format!("{p}_MIN_TOKENS"))?;
        ensure!(
            rows >= 1 && min_tokens >= 1,
            "{p}_ROWS and {p}_MIN_TOKENS must be >= 1"
        );
        Ok(Some(Self {
            dir: PathBuf::from(dir),
            layers,
            rows,
            min_tokens,
        }))
    }
}

fn env_get(k: &str) -> Option<String> {
    std::env::var(k).ok()
}

/// Load-time rule: every spec parses, and none is armed with CUDA graphs on.
pub(super) fn check(enable_cudagraph: bool, get: impl Fn(&str) -> Option<String>) -> Result<()> {
    for spec in ALL {
        let p = spec.prefix;
        let c = CaptureCfg::from_vars(spec, &get)
            .with_context(|| format!("diagnostic capture {p}_*: bad value"))?;
        if c.is_some() && enable_cudagraph {
            bail!(
                "{p}_DIR is set but CUDA graphs are on: the {} capture copies to the host and syncs \
                 the stream, so it is eager only. Unset {p}_DIR, or run with --no-cudagraph (GRAPHS=0).",
                spec.name
            );
        }
    }
    Ok(())
}

/// Called once per rank from `new_with_pp`, before anything is allocated.
pub(super) fn check_at_load(enable_cudagraph: bool, rank: usize) -> Result<()> {
    check(enable_cudagraph, env_get)?;
    for spec in ALL {
        if let Some(c) = cfg(spec) {
            tracing::warn!(
                capture = %spec.name,
                rank,
                dir = %c.dir.display(),
                layers = ?c.layers,
                rows = c.rows,
                min_tokens = c.min_tokens,
                "diagnostic capture ARMED (eager only, {}_* set)",
                spec.prefix
            );
        }
    }
    Ok(())
}

/// The spec's config, read once per process. A bad value reads as off here; `check_at_load` has
/// already refused the load for it.
pub(super) fn cfg(spec: &CaptureSpec) -> Option<&'static CaptureCfg> {
    static CFGS: [OnceLock<Option<CaptureCfg>>; 2] = [OnceLock::new(), OnceLock::new()];
    CFGS[spec.idx]
        .get_or_init(|| CaptureCfg::from_vars(spec, env_get).ok().flatten())
        .as_ref()
}

fn any_armed() -> bool {
    ALL.iter().any(|s| cfg(s).is_some())
}

/// The spec's config if this step and layer qualify (armed, enough tokens, layer listed).
pub(super) fn wants(
    spec: &CaptureSpec,
    layer: usize,
    num_tokens: i32,
) -> Option<&'static CaptureCfg> {
    cfg(spec).filter(|c| num_tokens >= c.min_tokens && c.layers.contains(&layer))
}

/// True once per (spec, rank, layer): the caller captures; false = already captured.
pub(super) fn claim(spec: &CaptureSpec, rank: usize, layer: usize) -> Result<bool> {
    static DONE: Mutex<Option<HashSet<(usize, usize, usize)>>> = Mutex::new(None);
    let mut g = DONE
        .lock()
        .map_err(|_| anyhow!("diag capture: lock poisoned"))?;
    Ok(g.get_or_insert_with(HashSet::new)
        .insert((spec.idx, rank, layer)))
}

type StepRows = (Vec<i32>, Vec<i32>);
static STEP: Mutex<Option<HashMap<usize, StepRows>>> = Mutex::new(None);

/// prepare_step hook: keeps the first rows of the step's token ids and positions for this rank
/// (only while a capture is armed).
pub(super) fn note_step(rank: usize, token_ids: &[i32], positions: &[i32]) {
    // W18 per-layer probe (layer_probe.rs) shares this hook; no-op unless ONECAT_DSV41_PROBE_DIR.
    super::layer_probe::note_step(rank, token_ids, positions);
    if !any_armed() {
        return;
    }
    let n = ALL
        .iter()
        .filter_map(|s| cfg(s))
        .map(|c| c.rows)
        .max()
        .unwrap_or(0);
    let take = |v: &[i32]| v[..v.len().min(n)].to_vec();
    if let Ok(mut g) = STEP.lock() {
        g.get_or_insert_with(HashMap::new)
            .insert(rank, (take(token_ids), take(positions)));
    }
}

/// The current step's first `rows` token ids and positions on this rank.
pub(super) fn step_rows(rank: usize, rows: usize) -> Result<StepRows> {
    let g = STEP
        .lock()
        .map_err(|_| anyhow!("diag capture: lock poisoned"))?;
    let (t, p) = g
        .as_ref()
        .and_then(|m| m.get(&rank))
        .ok_or_else(|| anyhow!("diag capture: no step recorded for rank {rank}"))?;
    ensure!(
        t.len() >= rows && p.len() >= rows,
        "diag capture: step has {} ids / {} positions, need {rows}",
        t.len(),
        p.len()
    );
    Ok((t[..rows].to_vec(), p[..rows].to_vec()))
}

/// <dir>/L<layer:02>, created.
pub(super) fn layer_dir(dir: &Path, layer: usize) -> Result<PathBuf> {
    let ld = dir.join(format!("L{layer:02}"));
    std::fs::create_dir_all(&ld).with_context(|| format!("mkdir {}", ld.display()))?;
    Ok(ld)
}

pub(super) fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("create {} (old capture? use a new dir)", path.display()))?;
    f.write_all(bytes)
        .with_context(|| format!("write {}", path.display()))
}

/// Little-endian bytes of a slice, e.g. `le(&v, f32::to_le_bytes)`.
pub(super) fn le<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

/// Writes `<prefix>tok_rR.i32` and `<prefix>pos_rR.i32` into `ld` and returns (tok0, pos0).
pub(super) fn write_step_rows(
    spec: &CaptureSpec,
    ld: &Path,
    rank: usize,
    tok: &[i32],
    pos: &[i32],
) -> Result<(i32, i32)> {
    let fp = spec.file_prefix;
    write_new(
        &ld.join(format!("{fp}tok_r{rank}.i32")),
        &le(tok, i32::to_le_bytes),
    )?;
    write_new(
        &ld.join(format!("{fp}pos_r{rank}.i32")),
        &le(pos, i32::to_le_bytes),
    )?;
    Ok((
        tok.first().copied().unwrap_or(-1),
        pos.first().copied().unwrap_or(-1),
    ))
}

/// The one log line per capture that the run scripts count.
#[allow(clippy::too_many_arguments)]
pub(super) fn log_written(
    spec: &CaptureSpec,
    layer: usize,
    rank: usize,
    rows: usize,
    num_tokens: i32,
    tok0: i32,
    pos0: i32,
    ld: &Path,
) {
    tracing::warn!(
        capture = %spec.name,
        layer,
        rank,
        rows,
        num_tokens,
        pos0,
        tok0,
        dir = %ld.display(),
        "diag capture written"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vars(kv: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let m: HashMap<String, String> = kv
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| m.get(k).cloned()
    }

    #[test]
    fn diag_capture_layer_list() {
        assert_eq!(
            parse_layers(MOE.default_layers).unwrap(),
            vec![1, 14, 20, 39]
        );
        assert_eq!(parse_layers(ENGRAM.default_layers).unwrap(), vec![1, 14]);
        assert_eq!(parse_layers(" 0 ,39,").unwrap(), vec![0, 39]);
        assert!(parse_layers("1,x").is_err());
        assert!(parse_layers(" , ").is_err());
    }

    #[test]
    fn diag_capture_specs_distinct() {
        for (i, s) in ALL.iter().enumerate() {
            assert_eq!(s.idx, i);
        }
        assert_ne!(MOE.prefix, ENGRAM.prefix);
        assert_ne!(MOE.file_prefix, ENGRAM.file_prefix);
    }

    #[test]
    fn diag_capture_cfg_parse() {
        assert_eq!(CaptureCfg::from_vars(&MOE, vars(&[])).unwrap(), None);
        assert_eq!(
            CaptureCfg::from_vars(&MOE, vars(&[("ONECAT_DSV41_MOE_DUMP_DIR", " ")])).unwrap(),
            None
        );
        let c = CaptureCfg::from_vars(&MOE, vars(&[("ONECAT_DSV41_MOE_DUMP_DIR", "/x")]))
            .unwrap()
            .unwrap();
        assert_eq!(
            (c.layers.as_slice(), c.rows, c.min_tokens),
            (&[1usize, 14, 20, 39][..], 64, 2)
        );
        let e = vars(&[
            ("ONECAT_DSV41_ENGRAM_DUMP_DIR", "/y"),
            ("ONECAT_DSV41_ENGRAM_DUMP_ROWS", "32"),
        ]);
        let c = CaptureCfg::from_vars(&ENGRAM, e).unwrap().unwrap();
        assert_eq!((c.layers, c.rows), (vec![1, 14], 32));
        for bad in [
            ("ROWS", "0"),
            ("ROWS", "x"),
            ("MIN_TOKENS", "0"),
            ("LAYERS", "1,z"),
        ] {
            let k = format!("ONECAT_DSV41_MOE_DUMP_{}", bad.0);
            let g = vars(&[("ONECAT_DSV41_MOE_DUMP_DIR", "/x"), (k.as_str(), bad.1)]);
            assert!(CaptureCfg::from_vars(&MOE, g).is_err(), "{bad:?}");
        }
    }

    /// CHECKPOINT-6 1.1: an armed capture refuses the load when CUDA graphs are on.
    #[test]
    fn diag_capture_refuses_graphs() {
        assert!(check(true, vars(&[])).is_ok());
        assert!(check(false, vars(&[("ONECAT_DSV41_MOE_DUMP_DIR", "/x")])).is_ok());
        for k in ["ONECAT_DSV41_MOE_DUMP_DIR", "ONECAT_DSV41_ENGRAM_DUMP_DIR"] {
            let e = check(true, vars(&[(k, "/x")])).unwrap_err().to_string();
            assert!(e.contains(k) && e.contains("CUDA graphs are on"), "{e}");
        }
        // a bad value refuses the load even in eager mode
        let g = vars(&[
            ("ONECAT_DSV41_MOE_DUMP_DIR", "/x"),
            ("ONECAT_DSV41_MOE_DUMP_ROWS", "lots"),
        ]);
        assert!(check(false, g).is_err());
    }

    #[test]
    fn diag_capture_step_rows_and_claim() {
        // rank 1000+ so the process-wide state cannot meet a real rank
        assert!(claim(&MOE, 1001, 14).unwrap());
        assert!(!claim(&MOE, 1001, 14).unwrap());
        assert!(claim(&ENGRAM, 1001, 14).unwrap());
        STEP.lock()
            .unwrap()
            .get_or_insert_with(HashMap::new)
            .insert(1002, ((0..8).collect(), (100..108).collect()));
        let (t, p) = step_rows(1002, 4).unwrap();
        assert_eq!((t, p), (vec![0, 1, 2, 3], vec![100, 101, 102, 103]));
        assert!(step_rows(1002, 9).is_err());
        assert!(step_rows(1003, 1).is_err());
    }
}
