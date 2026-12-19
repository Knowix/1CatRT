#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# optb V9b (auditor CHECKPOINT-4, conditions of CHECKPOINT-6 section 1), CPU side: routed EP4 4-rank sum on real
# router outputs vs the all-expert reference, plus every evidence item the auditor binds V9b to.
#
# Inputs:
#   --replay DIR     what `exl3_v9b_routed_layers` (onecat-models, GPU 0) wrote: DIR/L<layer>/{moe.json, moe_x.f16,
#                    moe_ids.i32, moe_w.f32, moe_y_r{0..3}.f32}
#   --capture DIR    what the engine's `moe_dump` hook wrote during the real prompt:
#                    DIR/L<layer>/{meta_rR.json, x_rR.f16, ids_rR.i32, w_rR.f32, y_rR.f32, tok_rR.i32, pos_rR.i32}
#   --step-log F     the capture step's engine log (the "diag capture written" lines)
#   --vrun-log F     vrun.log (launch lines of v9b-capture and v9b-hookoff)
#   --hook-cmp F     compare_lp JSON of v9b-capture vs v9b-hookoff
#   --gpu-json N=F   evalh gpu_cmd.json of a gated run (capture, hookoff, replay): per-GPU peak vs --bar-mib
#   --prompt-ids F   prompt 03 ids (comma separated): captured tokens vs ids[:rows], informational
# Reference: the GATE 3 step 09 path, unchanged. `integ_layer_check.decode` is a float64 decode of the same Mia tensors
# by optb/dense's `dense_ref.py`. Per slot: w * W2 (silu(min(W1 x, L)) * clamp(W3 x, -L, L)) in float64.
#
# Conditions (CHECKPOINT-6 1.n), the reference ones on the first --tokens rows (default 16; position 0 included):
#   C1  launch lines: capture and hookoff share commit and M3 config; the only overrides are the dump variables
#   C2  len(layers) x 4 capture lines, each num_tokens == --expect-step-tokens (512), rows == --expect-rows (64),
#       pos0 == 0; the capture files agree (meta, positions 0..rows-1)
#   C3  the 4 ranks captured identical x / ids / w / tokens / positions, bit for bit, on every layer
#   C4  hook on vs hook off: 48 of 48 greedy rows bit-identical
#   C5  local sets of the 4 ranks partition 0..383; the engine's sets equal the replay's; the replay used the capture
#   C6  each rank (replay and engine) vs its local-expert reference: rel < 2e-3; replay 4-rank sum vs the all-expert
#       reference: rel < 1e-3; the ENGINE's own 4-rank sum (the M3 evidence): rel < 1e-3
#   C7  worst single row of either sum: rel < 2e-3
#   C8  every rank owns >= 1 chosen slot in the checked rows on every layer (else raise --tokens); distinct experts
#       per layer reported
#   C9  replay vs engine: 0 differing float32 values. Anything else -> REPORT (count and largest difference) to the
#       auditor; not a pass
#   C10 every GPU <= --bar-mib (30,720) in every gated run; replay used memory per rank logged
# The reference costs about 17 s of float64 decode per distinct expert on the lab CPU (measured 2026-12-19). That is
# why --tokens defaults to 16, why --jobs runs experts in parallel, and why the reference is cached in --cache,
# keyed by the sha256 of the inputs and the checkpoint path.
# Usage: python3 -I v9b_check.py --mia DIR --replay DIR --capture DIR --ref-module .../dense_ref.py
#          [--step-log F] [--vrun-log F] [--hook-cmp F] [--gpu-json NAME=F ...] [--prompt-ids F]
#          [--layers 1,14,20,39] [--tokens 16] [--jobs 4] [--cache DIR] [--json out.json]
#        python3 -I v9b_check.py --lines-only --step-log F [--capture DIR] [--layers ..] [--prompt-ids F]
# Exit 0 = V9B PASS, 1 = FAIL, 2 = usage / missing files, 3 = REPORT (C9 only: report to the auditor, not a pass).
# A condition whose input is not given is NOT CHECKED, and then the verdict is never PASS.
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BAR_SUM = 1e-3
BAR_RANK = 2e-3
BAR_ROW = 2e-3
G = {}
ANSI = re.compile(r'\x1b\[[0-9;]*m')
COND = ['C1', 'C2', 'C3', 'C4', 'C5', 'C6', 'C7', 'C8', 'C9', 'C10']


class Verdict:
    """Per-condition results: fail on any False; C9 alone gives REPORT; an unchecked condition blocks PASS."""

    def __init__(self):
        self.res = {c: [] for c in COND}

    def add(self, cond, ok, msg):
        self.res[cond].append((bool(ok), msg))
        print(f"V9B {cond} {'OK  ' if ok else 'FAIL'} {msg}", flush=True)
        return bool(ok)

    def summary(self, needed=COND):
        failed = sorted({c for c, v in self.res.items() if any(not ok for ok, _ in v)}, key=COND.index)
        unchecked = [c for c in needed if not self.res[c]]
        if failed and failed != ['C9']:
            word, rc = 'FAIL', 1
        elif failed:
            word, rc = 'REPORT', 3
        elif unchecked:
            word, rc = 'INCOMPLETE', 1
        else:
            word, rc = 'PASS', 0
        return word, rc, failed, unchecked


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def shard_files(mia):
    return sorted(os.path.join(mia, f) for f in os.listdir(mia)
                  if f.endswith('.safetensors') and f != 'vision.safetensors')


def worker_init(mia, ref_module):
    G['I'] = load_module('integ_layer_check', os.path.join(HERE, 'integ_layer_check.py'))
    G['R'] = G['I'].load_ref(ref_module)
    G['st'] = G['R'].St(shard_files(mia))


def expert_contrib(job):
    """float64 contributions of expert e to the slots (t, j) that chose it: [(t, j, vec[H])]."""
    layer, e, slots, x, w, lim = job
    I, R, st = G['I'], G['R'], G['st']
    lp = f"layers.{layer}.ffn.experts.{e}"
    w1, w3, w2 = (I.decode(R, st, f"{lp}.{p}") for p in ('w1', 'w3', 'w2'))
    out = []
    for t, j in slots:
        g = np.minimum(w1 @ x[t], lim)
        u = np.clip(w3 @ x[t], -lim, lim)
        h = g / (1.0 + np.exp(-g)) * u
        out.append((t, j, w[t, j] * (w2 @ h)))
    return e, out


def reference(layer, x, ids, w, lim, jobs, mia, ref_module, cache):
    """{e: [(t, j, vec)]} for every expert in ids, from the cache or computed."""
    key = hashlib.sha256()
    for a in (np.ascontiguousarray(x), np.ascontiguousarray(ids), np.ascontiguousarray(w)):
        key.update(a.tobytes())
    key.update(f"{layer}|{lim!r}|{os.path.realpath(mia)}|{os.path.realpath(ref_module)}".encode())
    path = os.path.join(cache, f"v9b_ref_L{layer:02d}_{key.hexdigest()[:24]}.npz") if cache else ''
    if path and os.path.exists(path):
        z = np.load(path)
        print(f"  reference from cache {path}", flush=True)
        return {int(e): [(int(t), int(j), z['v'][i]) for i, (ee, t, j) in enumerate(z['k']) if ee == e]
                for e in np.unique(z['k'][:, 0])}
    experts = sorted({int(v) for v in ids.flat})
    jobs_list = [(layer, e, [(int(t), int(j)) for t, j in zip(*np.nonzero(ids == e))], x, w, lim) for e in experts]
    t0 = time.time()
    res = {}
    if jobs <= 1:
        worker_init(mia, ref_module)
        it = map(expert_contrib, jobs_list)
    else:
        pool = mp.get_context('fork').Pool(jobs, initializer=worker_init, initargs=(mia, ref_module))
        it = pool.imap_unordered(expert_contrib, jobs_list)
    for n, (e, out) in enumerate(it, 1):
        res[e] = out
        if n % 8 == 0 or n == len(jobs_list):
            print(f"  reference layer {layer}: {n}/{len(jobs_list)} experts, {time.time() - t0:.0f} s", flush=True)
    if jobs > 1:
        pool.close()
        pool.join()
    if path:
        os.makedirs(cache, exist_ok=True)
        k = np.array([(e, t, j) for e in sorted(res) for t, j, _ in res[e]], np.int64)
        v = np.array([c for e in sorted(res) for _, _, c in res[e]], np.float64)
        np.savez(path, k=k, v=v)
    return res


def rel(a, b):
    n = np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / n) if n > 0 else float(np.abs(a).max())


def coverage(ids, by_rank):
    """Chosen slots per rank in these rows: {rank: n}."""
    owner = {e: r for r, v in by_rank.items() for e in v}
    cov = {r: 0 for r in range(4)}
    for e in ids.flat:
        r = owner.get(int(e))
        if r is not None:
            cov[r] = cov.get(r, 0) + 1
    return cov


def capture_lines(path, spec='moe'):
    """The "diag capture written" lines of one capture in an engine log: [{field: value}]."""
    out = []
    for line in open(path, errors='replace'):
        line = ANSI.sub('', line)
        if 'diag capture written' not in line:
            continue
        f = dict(re.findall(r'(\w+)=(\S+)', line.split('diag capture written', 1)[1]))
        if f.get('capture') == spec:
            out.append(f)
    return out


def check_lines(a, V, layers):
    """C2 from the log: one line per (layer, rank), 512 tokens in the step, 64 rows kept, pos0 0."""
    ls = capture_lines(a.step_log)
    want = {(lay, r) for lay in layers for r in range(4)}
    got = [(int(f.get('layer', -1)), int(f.get('rank', -1))) for f in ls]
    bad = [f for f in ls if (f.get('num_tokens'), f.get('rows'), f.get('pos0'))
           != (str(a.expect_step_tokens), str(a.expect_rows), '0')]
    ok = sorted(got) == sorted(want) and not bad
    V.add('C2', ok, f"{len(ls)} capture lines (want {len(want)} = {len(layers)} layers x 4 ranks, one each); "
          f"num_tokens/rows/pos0 = {sorted({(f.get('num_tokens'), f.get('rows'), f.get('pos0')) for f in ls})} "
          f"(want ({a.expect_step_tokens}, {a.expect_rows}, 0))"
          + (f"; missing {sorted(want - set(got))}" if want - set(got) else '')
          + (f"; extra/duplicate {sorted(set(g for g in got if got.count(g) > 1 or g not in want))}"
             if len(got) != len(set(got)) or set(got) - want else ''))
    tok0 = sorted({f.get('tok0') for f in ls})
    print(f"V9B info capture lines tok0 {tok0}")


LAUNCH = re.compile(r'== step (\S+) prompt (\d+), commit (\S+), M3CFG=(\S+) \((.*)\), overrides: ?(.*)$')


def launch_lines(path):
    """Last vrun.sh launch line of each step name: {name: (prompt, commit, m3cfg, cfg, [overrides])}."""
    out = {}
    for line in open(path, errors='replace'):
        m = LAUNCH.search(line.rstrip('\n'))
        if m:
            out[m.group(1)] = (m.group(2), m.group(3), m.group(4), m.group(5), m.group(6).split())
    return out


def check_launch(a, V):
    """C1: capture and hookoff on the same commit and M3 config, prompt 3; overrides = the dump variables only."""
    L = launch_lines(a.vrun_log)
    c, h = L.get(a.capture_step), L.get(a.hookoff_step)
    if not c or not h:
        V.add('C1', False, f"launch lines missing in {a.vrun_log}: capture {bool(c)}, hookoff {bool(h)}")
        return
    dump = [o for o in c[4] if re.match(r'ONECAT_DSV41_(MOE|ENGRAM)_DUMP_\w+=', o)]
    other = [o for o in c[4] if o not in dump]
    graphs = 'GRAPHS=0' in c[3].split()
    V.add('C1', c[:4] == h[:4] and c[0] == '3' and not other and not h[4] and dump and graphs,
          f"capture vs hookoff: prompt {c[0]}/{h[0]}, commit same {c[1] == h[1]} ({c[1][:12]}), M3CFG same "
          f"{c[2:4] == h[2:4]}, GRAPHS=0 in M3 config {graphs}; capture overrides {c[4]} (non-dump: {other}); "
          f"hookoff overrides {h[4]} (want none)")


def check_hook_cmp(a, V):
    d = json.load(open(a.hook_cmp))
    V.add('C4', d['steps_compared'] == 48 and d['bit_identical_steps'] == 48,
          f"hook on vs hook off: {d['bit_identical_steps']}/{d['steps_compared']} greedy rows bit-identical "
          f"(want 48/48; first divergence {d.get('first_token_divergence')}) [{a.hook_cmp}]")


def check_gpu(a, V):
    for item in a.gpu_json:
        name, path = item.split('=', 1)
        p = json.load(open(path)).get('vram_peak_mib') or {}
        V.add('C10', bool(p) and max(p.values()) <= a.bar_mib,
              f"{name} per-GPU peak MiB {p} (bar {a.bar_mib}) [{path}]")


def read_capture(cdir, layer, H, K):
    cd = os.path.join(cdir, f"L{layer:02d}")
    cap = {}
    for r in range(4):
        cm = json.load(open(os.path.join(cd, f'meta_r{r}.json')))
        rows = cm['rows']
        assert cm['hidden'] == H and cm['top_k'] == K and cm['layer'] == layer and cm['rank'] == r, cm
        cap[r] = {
            'meta': cm,
            'x': np.fromfile(os.path.join(cd, f'x_r{r}.f16'), np.float16).reshape(rows, H),
            'ids': np.fromfile(os.path.join(cd, f'ids_r{r}.i32'), np.int32).reshape(rows, K),
            'w': np.fromfile(os.path.join(cd, f'w_r{r}.f32'), np.float32).reshape(rows, K),
            'tok': np.fromfile(os.path.join(cd, f'tok_r{r}.i32'), np.int32).reshape(rows),
            'pos': np.fromfile(os.path.join(cd, f'pos_r{r}.i32'), np.int32).reshape(rows),
            'y': (np.fromfile(os.path.join(cd, f'y_r{r}.f32'), np.float32).reshape(rows, H)
                  if cm.get('has_y') else None),
        }
    return cap


def check_capture_files(a, V, layer, cap):
    """C2 (file side) and C3 for one layer."""
    m = [cap[r]['meta'] for r in range(4)]
    rows = m[0]['rows']
    V.add('C2', all(x['num_tokens'] == a.expect_step_tokens and x['rows'] == a.expect_rows for x in m)
          and all(np.array_equal(cap[r]['pos'], np.arange(rows)) for r in range(4)),
          f"L{layer} capture files: num_tokens {[x['num_tokens'] for x in m]} (want {a.expect_step_tokens}), rows "
          f"{[x['rows'] for x in m]} (want {a.expect_rows}), positions 0..{rows - 1} on every rank: "
          f"{all(np.array_equal(cap[r]['pos'], np.arange(rows)) for r in range(4))}")
    diff = [f for f in ('x', 'ids', 'w', 'tok', 'pos')
            if not all(np.array_equal(cap[r][f].view(np.uint8), cap[0][f].view(np.uint8)) for r in range(1, 4))]
    V.add('C3', not diff, f"L{layer} the 4 ranks captured identical x/ids/w/tok/pos bits"
          + (f"; DIFFER: {diff}" if diff else ''))
    if a.prompt_ids:
        ids = [int(v) for v in open(a.prompt_ids).read().replace('\n', ',').split(',') if v.strip()]
        same = list(cap[0]['tok']) == ids[:rows]
        print(f"V9B info L{layer} captured tokens == prompt 03 ids[:{rows}]: {same} (tok0 {int(cap[0]['tok'][0])}, "
              f"ids[0] {ids[0] if ids else None}; informational: the engine tokenizes the prompt text)")


def check_layer(a, V, layer):
    """Reference conditions for one layer; returns the result dict. Raises FileNotFoundError on missing inputs."""
    ld = os.path.join(a.replay, f"L{layer:02d}")
    m = json.load(open(os.path.join(ld, 'moe.json')))
    assert m['layer'] == layer, (m['layer'], layer)
    T0, K, H, lim = m['tokens'], m['top_k'], m['hidden'], m['swiglu_limit']
    T = min(a.tokens, T0)
    x16 = np.fromfile(os.path.join(ld, 'moe_x.f16'), np.float16).reshape(T0, H)
    ids = np.fromfile(os.path.join(ld, 'moe_ids.i32'), np.int32).reshape(T0, K)
    w32 = np.fromfile(os.path.join(ld, 'moe_w.f32'), np.float32).reshape(T0, K)
    by_rank = {int(r): sorted(int(e) for e in v) for r, v in m['local_experts_by_rank'].items()}
    ys = {r: np.fromfile(os.path.join(ld, f'moe_y_r{r}.f32'), np.float32).reshape(T0, H)[:T].astype(np.float64)
          for r in by_rank}
    res = {'layer': layer, 'tokens': T, 'replay_tokens': T0, 'top_k': K,
           'replay_vram_by_rank': m.get('vram_by_rank')}
    print(f"V9B info L{layer} replay used memory per rank (C10 log): {m.get('vram_by_rank')}")

    parts = sorted(e for v in by_rank.values() for e in v)
    partition = sorted(by_rank) == [0, 1, 2, 3] and parts == list(range(384))
    res['experts_partitioned'] = partition
    V.add('C5', partition, f"L{layer} local sets of ranks 0-3 partition 0..383: {partition} "
          f"(sizes {[len(by_rank.get(r, [])) for r in range(4)]})")

    cap = None
    if a.capture:
        cap = read_capture(a.capture, layer, H, K)
        check_capture_files(a, V, layer, cap)
        used = (cap[0]['x'].shape[0] >= T0
                and np.array_equal(cap[0]['x'][:T0].view(np.uint16), x16.view(np.uint16))
                and np.array_equal(cap[0]['ids'][:T0], ids)
                and np.array_equal(cap[0]['w'][:T0].view(np.uint32), w32.view(np.uint32)))
        eng_sets = {r: sorted(cap[r]['meta']['local_experts'] or []) for r in range(4)}
        sets_match = all(eng_sets[r] == by_rank.get(r) for r in range(4))
        res['capture'] = {'replay_used_capture': bool(used), 'engine_local_sets_equal_replay': bool(sets_match),
                          'num_tokens': [cap[r]['meta']['num_tokens'] for r in range(4)],
                          'ksplit': [cap[r]['meta'].get('ksplit') for r in range(4)]}
        V.add('C5', sets_match and used, f"L{layer} engine local sets == replay sets: {sets_match}; "
              f"replay used the captured x/ids/w: {used}")

    x = x16[:T].astype(np.float64)
    idT = ids[:T]
    w = w32[:T].astype(np.float64)
    cov = coverage(idT, by_rank)
    res['distinct_experts'] = len(set(int(v) for v in idT.flat))
    res['local_slots_by_rank'] = cov
    V.add('C8', all(cov.get(r, 0) >= 1 for r in range(4)),
          f"L{layer} rows 0..{T - 1}: {res['distinct_experts']} distinct experts, chosen slots per rank {cov} "
          f"(every rank >= 1; else raise --tokens)")
    print(f"V9B L{layer}: {T} tokens x top-{K}, float64 reference, {a.jobs} jobs", flush=True)
    ref = reference(layer, x, idT, w, lim, a.jobs, a.mia, a.ref_module, a.cache)
    y_all = np.zeros((T, H))
    y_rank = {r: np.zeros((T, H)) for r in by_rank}
    owner = {e: r for r, v in by_rank.items() for e in v}
    for e in sorted(ref):  # fixed order
        for t, j, c in sorted(ref[e], key=lambda q: (q[0], q[1])):
            y_all[t] += c
            if e in owner:  # an expert of no rank fails the partition check above
                y_rank[owner[e]][t] += c

    per = {}
    for r in sorted(ys):
        rr = rel(ys[r], y_rank[r])
        per[r] = {'local_slots': cov.get(r, 0), 'rel_err_vs_rank_local_ref': rr,
                  'max_abs_err': float(np.abs(ys[r] - y_rank[r]).max())}
        V.add('C6', rr < BAR_RANK, f"L{layer} replay rank {r} vs its local-expert ref: rel {rr:.3e} (bar {BAR_RANK:g})")
    res['ranks'] = per
    y_sum = sum(ys[r] for r in sorted(ys))
    sums = {'replay': y_sum}
    if cap is not None and all(cap[r]['y'] is not None for r in range(4)):
        ye = {r: cap[r]['y'][:T].astype(np.float64) for r in range(4)}
        for r in range(4):
            rr = rel(ye[r], y_rank.get(r, np.zeros_like(y_all)))
            per.setdefault(r, {})['engine_rel_err_vs_rank_local_ref'] = rr
            V.add('C6', rr < BAR_RANK, f"L{layer} engine rank {r} vs its local-expert ref: rel {rr:.3e} "
                  f"(bar {BAR_RANK:g})")
        sums['engine'] = sum(ye[r] for r in range(4))
        d = [cap[r]['y'][:T].view(np.uint32) != ys[r].astype(np.float32).view(np.uint32) for r in range(4)]
        n = int(sum(np.count_nonzero(v) for v in d))
        mx = max(float(np.abs(cap[r]['y'][:T].astype(np.float64) - ys[r]).max()) for r in range(4))
        res['replay_vs_engine'] = {'differing_f32': n, 'values': 4 * T * H, 'max_abs_diff': mx}
        V.add('C9', n == 0, f"L{layer} replay vs engine: {n}/{4 * T * H} float32 values differ, largest |diff| "
              f"{mx:.3e} (expected 0{'' if n == 0 else '; REPORT to the auditor'})")
    elif a.capture:
        V.add('C6', False, f"L{layer} engine partials missing (has_y false): the M3 evidence cannot be checked")
    for name, ysum in sums.items():
        rs = rel(ysum, y_all)
        tok = [rel(ysum[t], y_all[t]) for t in range(T)]
        res[f'{name}_sum'] = {'rel_err_vs_all_experts_ref': rs, 'max_abs_err': float(np.abs(ysum - y_all).max()),
                              'max_abs_ref': float(np.abs(y_all).max()), 'worst_row_rel': max(tok),
                              'worst_row': int(np.argmax(tok))}
        what = 'ENGINE (M3 evidence)' if name == 'engine' else 'replay'
        V.add('C6', rs < BAR_SUM, f"L{layer} {what} 4-rank sum vs all-expert ref: rel {rs:.3e} (bar {BAR_SUM:g}), "
              f"max abs {res[f'{name}_sum']['max_abs_err']:.3e} (max |ref| {res[f'{name}_sum']['max_abs_ref']:.3e})")
        V.add('C7', max(tok) < BAR_ROW, f"L{layer} {what} sum, worst single row: rel {max(tok):.3e} at row "
              f"{int(np.argmax(tok))} (bar {BAR_ROW:g})")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mia', default='')
    ap.add_argument('--replay', default='')
    ap.add_argument('--capture', default='')
    ap.add_argument('--ref-module', default='')
    ap.add_argument('--layers', default='1,14,20,39')
    ap.add_argument('--tokens', type=int, default=16)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--cache', default='')
    ap.add_argument('--json', default='')
    ap.add_argument('--step-log', default='')
    ap.add_argument('--vrun-log', default='')
    ap.add_argument('--capture-step', default='v9b-capture')
    ap.add_argument('--hookoff-step', default='v9b-hookoff')
    ap.add_argument('--hook-cmp', default='')
    ap.add_argument('--gpu-json', action='append', default=[])
    ap.add_argument('--bar-mib', type=int, default=30720)
    ap.add_argument('--prompt-ids', default='')
    ap.add_argument('--expect-step-tokens', type=int, default=512)
    ap.add_argument('--expect-rows', type=int, default=64)
    ap.add_argument('--lines-only', action='store_true', help='C2 (+ C3 with --capture) only, right after the capture')
    a = ap.parse_args()
    layers = [int(v) for v in a.layers.split(',') if v.strip()]
    V = Verdict()
    out = {'layers': {}, 'tokens': a.tokens, 'bar_sum': BAR_SUM, 'bar_rank': BAR_RANK, 'bar_row': BAR_ROW,
           'replay': a.replay or None, 'capture': a.capture or None}
    try:
        if a.step_log:
            check_lines(a, V, layers)
        if a.lines_only:
            if a.capture:
                for layer in layers:
                    meta = json.load(open(os.path.join(a.capture, f'L{layer:02d}', 'meta_r0.json')))
                    check_capture_files(a, V, layer, read_capture(a.capture, layer, meta['hidden'], meta['top_k']))
            word, rc, failed, _ = V.summary(needed=['C2'] + (['C3'] if a.capture else []))
            print(f"V9B_LINES {word} failed {failed}")
            return rc
        if not (a.mia and a.replay and a.ref_module):
            print('need --mia, --replay and --ref-module (or --lines-only)', file=sys.stderr)
            return 2
        if a.vrun_log:
            check_launch(a, V)
        if a.hook_cmp:
            check_hook_cmp(a, V)
        check_gpu(a, V)
        for layer in layers:
            out['layers'][layer] = check_layer(a, V, layer)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"V9B missing or bad input: {e!r}", file=sys.stderr)
        return 2
    word, rc, failed, unchecked = V.summary()
    out.update({'verdict': word, 'failed': failed, 'not_checked': unchecked, 'pass': word == 'PASS',
                'conditions': {c: [{'ok': ok, 'msg': m} for ok, m in v] for c, v in V.res.items()}})
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
    print('V9B', word, 'layers', layers, 'failed', failed, 'not checked', unchecked,
          '(REPORT = C9 replay vs engine differs: report count and largest difference to the auditor, not a pass)'
          if word == 'REPORT' else '')
    return rc


if __name__ == '__main__':
    sys.exit(main())
