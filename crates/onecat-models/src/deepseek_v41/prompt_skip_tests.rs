// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w16-skip — CPU proof of the long-prompt skip: a row-by-row dependency-cone simulator.
//
// It tracks, per layer and prompt row, whether a value would be bit-identical to the full run
// (`true`) or stale / never computed (`false`), with the engine's real dependency rules:
//   - window KV of layer L at row r <- input of L at r; attention reads `[r-127, r]`
//     (`mla_dcp_compact_keys`): in-chunk rows from the chunk, earlier rows from the 144-slot ring,
//     which receives the last min(q_len, 128) rows of each chunk (`attn_mla_ring_commit_fp16`);
//   - compressed KV / index keys of the source layer (2, 8, 14, 20) at row r <- its input at r,
//     written before the attention, read for every row <= r (top-k over all of them);
//   - a skipped chunk with cut 20 runs Layers 0..19 and only the compressor of Layer 20 (no window, no
//     ring commit), nothing above; with a layered cut 21..=38 it runs the layers below the cut and only
//     the window-ring commit of the cut layer (`prompt_skip_layered_tests.rs`).
// Checks: last-row logits (Layer 39 output), the decode window of every layer, DSpark context rows
// (inputs of Layers 37..39 for `[n-128, n)`: the first draft round reads `[anchor-128, anchor)` with anchor = the
// KV length n, `dspark_exl3.rs` `base_kv_lens`, kernel `mla_dspark_engram.cu`; auditor CHECKPOINT-14 section 2), every
// compressed row, and every state checkpoint snapshot (rings + DSpark rows at the target).

use super::prompt_skip::{
    DSV41_PROMPT_SKIP_CUT_LAYER, DSV41_PROMPT_SKIP_KEEP_ROWS, DSV41_PROMPT_SKIP_MIN_KEEP_ROWS,
    parse_prompt_skip, prompt_chunk_skippable, prompt_rows_read,
};
use super::types::{DSV41_SLIDING_WINDOW, DSV41_WIN_RING_LEN, dsv41_kv_source_of};

const LAYERS: usize = 40;
const CUT: usize = DSV41_PROMPT_SKIP_CUT_LAYER;
const W: usize = DSV41_SLIDING_WINDOW as usize;
const RING: usize = DSV41_WIN_RING_LEN as usize;
const DSPARK_BACK: usize = 128;

#[derive(Debug, Default, Clone, PartialEq)]
pub(super) struct Failures {
    pub(super) logits: bool,
    pub(super) decode_ring: Vec<usize>,
    pub(super) dspark_rows: usize,
    pub(super) comp_rows: usize,
    pub(super) snapshots: Vec<usize>,
}

impl Failures {
    pub(super) fn ok(&self) -> bool {
        *self == Failures::default()
    }
}

pub(super) struct Sim {
    pub(super) out_ok: Vec<Vec<bool>>,
    comp_ok: Vec<Vec<bool>>,   // indexed by source layer
    comp_bad: Vec<Vec<usize>>, // prefix count of stale compressed rows, per source layer
    ring: Vec<Vec<Option<(usize, bool)>>>,
    /// The next chunk exchanges only the rows `prompt_rows_read` names for this gap (`ONECAT_DSV41_ROW_TAIL`).
    pub(super) gap: Option<usize>,
    pub(super) left_out: usize,
}

impl Sim {
    pub(super) fn new(n: usize, p0: usize) -> Self {
        let mut s = Sim {
            out_ok: vec![vec![false; n]; LAYERS],
            comp_ok: vec![vec![false; n]; LAYERS],
            comp_bad: vec![vec![0; n + 1]; LAYERS],
            ring: vec![vec![None; RING]; LAYERS],
            gap: None,
            left_out: 0,
        };
        // A restored prefix (cache hit at `p0`) is correct by induction.
        for l in 0..LAYERS {
            s.out_ok[l][..p0].fill(true);
            s.comp_ok[l][..p0].fill(true);
            for q in p0.saturating_sub(RING)..p0 {
                s.ring[l][q % RING] = Some((q, true));
            }
        }
        s
    }

    fn in_ok(&self, l: usize, r: usize) -> bool {
        l == 0 || self.out_ok[l - 1][r]
    }

    /// `cut`: `None` = every layer.
    pub(super) fn run_chunk(&mut self, a: usize, b: usize, cut: Option<usize>) {
        for l in 0..LAYERS {
            if cut.is_some_and(|c| l > c) {
                break;
            }
            if l >= 2 && Some(l) == dsv41_kv_source_of(l) {
                for r in a..b {
                    self.comp_ok[l][r] = self.in_ok(l, r);
                    self.comp_bad[l][r + 1] =
                        self.comp_bad[l][r] + usize::from(!self.comp_ok[l][r]);
                }
            }
            if cut == Some(CUT) && l == CUT {
                break; // compressor only: no window KV, no ring commit, no output
            }
            if cut == Some(l) {
                // layered cut: only the window-ring commit of this layer
                for q in a.max(b.saturating_sub(W))..b {
                    self.ring[l][q % RING] = Some((q, self.in_ok(l, q)));
                }
                break;
            }
            // visible window KV for q in [a - (W-1), b): ring before the chunk, the chunk itself after.
            let lo = a.saturating_sub(W - 1);
            let mut vis_bad = vec![0usize; b - lo + 1]; // prefix count of stale visible window rows
            for q in lo..b {
                let ok = if q >= a {
                    self.in_ok(l, q)
                } else {
                    self.ring[l][q % RING] == Some((q, true))
                };
                vis_bad[q - lo + 1] = vis_bad[q - lo] + usize::from(!ok);
            }
            let src = dsv41_kv_source_of(l);
            let mut out = Vec::with_capacity(b - a);
            for r in a..b {
                let comp_ok = src.is_none_or(|s| self.comp_bad[s][r + 1] == 0);
                let w0 = r.saturating_sub(W - 1);
                let win_ok = vis_bad[r - lo + 1] == vis_bad[w0 - lo];
                out.push(self.in_ok(l, r) && win_ok && comp_ok);
            }
            let commit_from = a.max(b.saturating_sub(W));
            for q in commit_from..b {
                self.ring[l][q % RING] = Some((q, self.in_ok(l, q)));
            }
            if let Some(gap) = self.gap {
                let read = prompt_rows_read(l, DSV41_PROMPT_SKIP_KEEP_ROWS, gap, b - a, 16);
                out[..b - a - read].fill(false); // the next layer sees the old input there
                self.left_out += b - a - read;
            }
            self.out_ok[l][a..b].copy_from_slice(&out);
        }
    }

    pub(super) fn rings_ok_at(&self, t: usize) -> Vec<usize> {
        (0..LAYERS)
            .filter(|&l| {
                (t.saturating_sub(W - 1)..t).any(|q| self.ring[l][q % RING] != Some((q, true)))
            })
            .collect()
    }

    pub(super) fn dspark_bad_at(&self, t: usize) -> usize {
        (t.saturating_sub(DSPARK_BACK)..t)
            .filter(|&r| (37..=39).any(|l| !self.in_ok(l, r)))
            .count()
    }
}

/// Scheduler-like chunking from `p0`: `chunk` rows, cut at checkpoint targets (`choose_prefill_chunk`).
pub(super) fn plan_chunks(
    n: usize,
    p0: usize,
    chunk: usize,
    targets: &[usize],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut a = p0;
    while a < n {
        let mut b = (a + chunk).min(n);
        if let Some(&t) = targets.iter().find(|&&t| t > a && t < b) {
            b = t;
        }
        out.push((a, b));
        a = b;
    }
    out
}

/// `cut_of(start, end)` = the cut the scheduler rule gives the chunk. Returns the failures and the layer
/// rows not run (39 - cut layers above the cut per row; the cut layer itself counts as run).
pub(super) fn simulate_cuts(
    n: usize,
    p0: usize,
    chunk: usize,
    targets: &[usize],
    cut_of: impl Fn(usize, usize) -> Option<usize>,
) -> (Failures, usize) {
    let mut sim = Sim::new(n, p0);
    let mut f = Failures::default();
    let mut saved = 0;
    for (a, b) in plan_chunks(n, p0, chunk, targets) {
        let cut = cut_of(a, b);
        saved += cut.map_or(0, |c| (LAYERS - 1 - c) * (b - a));
        sim.run_chunk(a, b, cut);
        if targets.contains(&b) && (!sim.rings_ok_at(b).is_empty() || sim.dspark_bad_at(b) > 0) {
            f.snapshots.push(b);
        }
    }
    f.logits = !sim.out_ok[LAYERS - 1][n - 1];
    f.decode_ring = sim.rings_ok_at(n);
    f.dspark_rows = sim.dspark_bad_at(n);
    f.comp_rows = (2..LAYERS)
        .filter(|&l| Some(l) == dsv41_kv_source_of(l))
        .map(|l| sim.comp_ok[l][..n].iter().filter(|&&o| !o).count())
        .sum();
    (f, saved)
}

fn simulate(
    n: usize,
    p0: usize,
    chunk: usize,
    keep: usize,
    targets: &[usize],
) -> (Failures, usize) {
    let (f, saved) = simulate_cuts(n, p0, chunk, targets, |a, b| {
        prompt_chunk_skippable(a, b, n, keep, targets).then_some(CUT)
    });
    (f, saved / (LAYERS - 1 - CUT))
}

#[test]
fn parse_switch_defaults_off_and_clamps_keep() {
    assert_eq!(parse_prompt_skip(None, None), None);
    assert_eq!(parse_prompt_skip(Some("0"), Some("9999")), None);
    assert_eq!(parse_prompt_skip(Some("true"), None), None);
    assert_eq!(
        parse_prompt_skip(Some(" 1 "), None),
        Some(DSV41_PROMPT_SKIP_KEEP_ROWS)
    );
    assert_eq!(
        parse_prompt_skip(Some("1"), Some("100")),
        Some(DSV41_PROMPT_SKIP_KEEP_ROWS)
    );
    assert_eq!(parse_prompt_skip(Some("1"), Some("4096")), Some(4096));
    assert_eq!(
        parse_prompt_skip(Some("1"), Some("x")),
        Some(DSV41_PROMPT_SKIP_KEEP_ROWS)
    );
}

#[test]
fn chunk_rule_keeps_tail_and_guards_checkpoints() {
    let k = 2_668;
    assert!(prompt_chunk_skippable(0, 512, 4_000, k, &[]));
    assert!(prompt_chunk_skippable(512, 1_332, 4_000, k, &[]));
    assert!(!prompt_chunk_skippable(512, 1_333, 4_000, k, &[]));
    assert!(!prompt_chunk_skippable(512, 512, 10_000, k, &[]));
    // A target inside (start, end + keep) blocks: the snapshot would hold stale upper rings.
    assert!(!prompt_chunk_skippable(0, 512, 10_000, k, &[512]));
    assert!(!prompt_chunk_skippable(0, 512, 10_000, k, &[3_179]));
    assert!(prompt_chunk_skippable(0, 512, 10_000, k, &[3_180]));
    assert!(prompt_chunk_skippable(512, 1_024, 10_000, k, &[512]));
}

#[test]
fn default_keep_is_bit_identical_everywhere() {
    for &n in &[
        1_000usize, 2_668, 3_181, 4_096, 5_000, 7_588, 16_384, 20_011, 65_536,
    ] {
        for &chunk in &[512usize, 1_024, 2_048, 300] {
            for &p0 in &[0usize, 1_024, 9_000] {
                if p0 >= n {
                    continue;
                }
                let periodic: Vec<usize> =
                    (1..).map(|i| i * 8_192).take_while(|&t| t < n).collect();
                let mut with_tail = periodic.clone();
                with_tail.push((n - 600) / 16 * 16);
                for targets in [vec![], periodic, with_tail] {
                    let targets: Vec<usize> = targets.into_iter().filter(|&t| t > p0).collect();
                    let (f, skipped) =
                        simulate(n, p0, chunk, DSV41_PROMPT_SKIP_KEEP_ROWS, &targets);
                    assert!(
                        f.ok(),
                        "n={n} chunk={chunk} p0={p0} targets={targets:?}: {f:?}"
                    );
                    if targets.is_empty() && n >= p0 + DSV41_PROMPT_SKIP_KEEP_ROWS + chunk {
                        assert!(skipped > 0, "n={n} chunk={chunk} p0={p0}: nothing skipped");
                    }
                }
            }
        }
    }
}

#[test]
fn min_keep_is_exact() {
    // Chunk size 1 puts the cut exactly at n - keep.
    let n = 3_000;
    let (f, _) = simulate(n, 0, 1, DSV41_PROMPT_SKIP_MIN_KEEP_ROWS, &[]);
    assert!(f.ok(), "{f:?}");
    // One row less (2,540): the last-row logits and the oldest DSpark context row (n - 128) go stale
    // together; the decode rings still hold (CHECKPOINT-14 section 2 table).
    let (f, _) = simulate(n, 0, 1, DSV41_PROMPT_SKIP_MIN_KEEP_ROWS - 1, &[]);
    assert!(
        f.logits && f.decode_ring.is_empty() && f.comp_rows == 0,
        "{f:?}"
    );
    assert_eq!(f.dspark_rows, 1, "{f:?}");
    // Two rows less (2,539): the decode rings break too.
    let (f, _) = simulate(n, 0, 1, DSV41_PROMPT_SKIP_MIN_KEEP_ROWS - 2, &[]);
    assert!(f.logits && !f.decode_ring.is_empty(), "{f:?}");
}

#[test]
fn skip_without_checkpoint_guard_would_corrupt_snapshots() {
    // Same rule minus the target guard: a snapshot inside the skipped region is stale.
    let n = 16_384;
    let targets = [8_192usize];
    let mut sim = Sim::new(n, 0);
    let mut stale = false;
    for (a, b) in plan_chunks(n, 0, 512, &targets) {
        sim.run_chunk(
            a,
            b,
            prompt_chunk_skippable(a, b, n, DSV41_PROMPT_SKIP_KEEP_ROWS, &[]).then_some(CUT),
        );
        if b == 8_192 {
            stale = !sim.rings_ok_at(b).is_empty();
        }
    }
    assert!(stale);
}
