#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# optb V9b (auditor CHECKPOINT-4), CPU side: routed EP4 4-rank sum on real router outputs vs the all-expert reference.
#
# Inputs:
#   --replay DIR   what `exl3_v9b_routed_layers` (onecat-models, GPU 0) wrote: DIR/L<layer>/{moe.json, moe_x.f16,
#                  moe_ids.i32, moe_w.f32, moe_y_r{0..3}.f32}
#   --capture DIR  (optional, recommended) what the engine's `moe_dump` hook wrote during the real prompt:
#                  DIR/L<layer>/{meta_rR.json, x_rR.f16, ids_rR.i32, w_rR.f32, y_rR.f32}
# Reference: the GATE 3 step 09 path, unchanged. `integ_layer_check.decode` is a float64 decode of the same Mia tensors
# by optb/dense's `dense_ref.py`. Per slot: w * W2 (silu(min(W1 x, L)) * clamp(W3 x, -L, L)) in float64.
#
# Checks per layer, on the first --tokens rows (default 16; position 0 included):
#   1. local sets of the 4 ranks partition 0..383 (replay; and equal to the engine's own sets if --capture);
#   2. every rank's replay output vs its local-expert reference: rel < 2e-3 (step 09's per-rank bar);
#   3. V9b bar: SUM of the 4 replay outputs vs the all-expert reference: rel = ||y - ref|| / ||ref|| < 1e-3;
#   4. with --capture:
#      - the 4 ranks captured the same x / ids / w bits, and the replay used exactly those;
#      - the engine's own 4-rank routed sum (in-situ) vs the all-expert reference, same 1e-3 bar;
#      - replay vs engine: differing float32 values (informational, expected 0).
# The reference costs about 17 s of float64 decode per distinct expert on the lab CPU (measured 2026-12-19). That is
# why --tokens defaults to 16, why --jobs runs experts in parallel, and why the reference is cached in --cache,
# keyed by the sha256 of the inputs and the checkpoint path.
# Usage: python3 -I v9b_check.py --mia DIR --replay DIR [--capture DIR] --ref-module .../dense_ref.py
#          [--layers 1,14,20,39] [--tokens 16] [--jobs 4] [--cache DIR] [--json out.json]
# Exit 0 = V9B PASS on every layer, 1 = FAIL, 2 = usage / missing files.
import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BAR_SUM = 1e-3
BAR_RANK = 2e-3
G = {}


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


def check_layer(a, layer):
    """Returns (ok, result dict). Raises FileNotFoundError on missing inputs."""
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
    res = {'layer': layer, 'tokens': T, 'replay_tokens': T0, 'top_k': K}
    ok = True

    parts = sorted(e for v in by_rank.values() for e in v)
    partition = sorted(by_rank) == [0, 1, 2, 3] and parts == list(range(384))
    res['experts_partitioned'] = partition
    ok &= partition
    print(f"V9B L{layer} local sets of ranks 0-3 partition 0..383: {partition} "
          f"(sizes {[len(by_rank[r]) for r in sorted(by_rank)]})")

    cap = None
    if a.capture:
        cd = os.path.join(a.capture, f"L{layer:02d}")
        cap = {}
        for r in range(4):
            cm = json.load(open(os.path.join(cd, f'meta_r{r}.json')))
            rows = cm['rows']
            assert cm['hidden'] == H and cm['top_k'] == K and cm['layer'] == layer, cm
            cap[r] = {
                'meta': cm,
                'x': np.fromfile(os.path.join(cd, f'x_r{r}.f16'), np.float16).reshape(rows, H),
                'ids': np.fromfile(os.path.join(cd, f'ids_r{r}.i32'), np.int32).reshape(rows, K),
                'w': np.fromfile(os.path.join(cd, f'w_r{r}.f32'), np.float32).reshape(rows, K),
                'y': (np.fromfile(os.path.join(cd, f'y_r{r}.f32'), np.float32).reshape(rows, H)
                      if cm.get('has_y') else None),
            }
        same = all(np.array_equal(cap[r][f].view(np.uint8), cap[0][f].view(np.uint8))
                   for r in range(1, 4) for f in ('x', 'ids', 'w'))
        used = (cap[0]['x'].shape[0] >= T0
                and np.array_equal(cap[0]['x'][:T0].view(np.uint16), x16.view(np.uint16))
                and np.array_equal(cap[0]['ids'][:T0], ids)
                and np.array_equal(cap[0]['w'][:T0].view(np.uint32), w32.view(np.uint32)))
        eng_sets = {r: sorted(cap[r]['meta']['local_experts'] or []) for r in range(4)}
        sets_match = all(eng_sets[r] == by_rank[r] for r in range(4))
        res['capture'] = {'ranks_identical_inputs': bool(same), 'replay_used_capture': bool(used),
                          'engine_local_sets_equal_replay': bool(sets_match),
                          'num_tokens': [cap[r]['meta']['num_tokens'] for r in range(4)],
                          'ksplit': [cap[r]['meta'].get('ksplit') for r in range(4)]}
        ok &= bool(same and used and sets_match)
        print(f"V9B L{layer} capture: 4 ranks captured identical x/ids/w bits: {same}; replay used them: {used}; "
              f"engine local sets == replay sets: {sets_match}; chunk tokens {res['capture']['num_tokens']}")

    x = x16[:T].astype(np.float64)
    idT = ids[:T]
    w = w32[:T].astype(np.float64)
    print(f"V9B L{layer}: {T} tokens x top-{K}, {len(set(int(v) for v in idT.flat))} distinct experts "
          f"(float64 reference, {a.jobs} jobs)", flush=True)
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
        n_r = int(sum(int(e) in set(by_rank[r]) for e in idT.flat))
        rr = rel(ys[r], y_rank[r])
        g = rr < BAR_RANK
        ok &= g
        per[r] = {'local_slots': n_r, 'rel_err_vs_rank_local_ref': rr,
                  'max_abs_err': float(np.abs(ys[r] - y_rank[r]).max()), 'ok': g}
        print(f"V9B L{layer} rank {r}: {n_r}/{T * K} local slots, rel err vs its local-expert ref {rr:.3e} "
              f"(bar {BAR_RANK:g}) {'OK' if g else 'FAIL'}")
    y_sum = sum(ys[r] for r in sorted(ys))
    rs = rel(y_sum, y_all)
    tok = [rel(y_sum[t], y_all[t]) for t in range(T)]
    g = rs < BAR_SUM
    ok &= g
    res['ranks'] = per
    res['rel_err_sum_of_4_ranks_vs_all_experts_ref'] = rs
    res['max_abs_err_sum'] = float(np.abs(y_sum - y_all).max())
    res['max_abs_ref'] = float(np.abs(y_all).max())
    res['per_token_rel_max'] = max(tok)
    res['per_token_rel_argmax'] = int(np.argmax(tok))
    print(f"V9B L{layer} SUM of 4 ranks vs all-expert ref: rel {rs:.3e} (bar {BAR_SUM:g}), max abs "
          f"{res['max_abs_err_sum']:.3e} (max |ref| {res['max_abs_ref']:.3e}), worst token {max(tok):.3e} "
          f"at row {int(np.argmax(tok))} {'OK' if g else 'FAIL'}")

    if cap is not None and all(cap[r]['y'] is not None for r in range(4)):
        ye = {r: cap[r]['y'][:T].astype(np.float64) for r in range(4)}
        re_ = rel(sum(ye[r] for r in range(4)), y_all)
        diff = int(sum(np.count_nonzero(cap[r]['y'][:T].view(np.uint32) !=
                                        ys[r].astype(np.float32).view(np.uint32)) for r in range(4)))
        g = re_ < BAR_SUM
        ok &= g
        res['engine_in_situ'] = {'rel_err_sum_vs_all_experts_ref': re_, 'ok': g,
                                 'replay_vs_engine_differing_f32': diff, 'values': 4 * T * H}
        print(f"V9B L{layer} engine in-situ 4-rank sum vs all-expert ref: rel {re_:.3e} (bar {BAR_SUM:g}) "
              f"{'OK' if g else 'FAIL'}; replay vs engine: {diff}/{4 * T * H} float32 values differ (expected 0)")
    res['pass'] = bool(ok)
    print(f"V9B L{layer} {'PASS' if ok else 'FAIL'}", flush=True)
    return ok, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mia', required=True)
    ap.add_argument('--replay', required=True)
    ap.add_argument('--capture', default='')
    ap.add_argument('--ref-module', required=True)
    ap.add_argument('--layers', default='1,14,20,39')
    ap.add_argument('--tokens', type=int, default=16)
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--cache', default='')
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    layers = [int(v) for v in a.layers.split(',') if v.strip()]
    out = {'layers': {}, 'tokens': a.tokens, 'bar_sum': BAR_SUM, 'bar_rank': BAR_RANK,
           'replay': a.replay, 'capture': a.capture or None}
    ok = True
    for layer in layers:
        try:
            g, r = check_layer(a, layer)
        except (FileNotFoundError, KeyError) as e:
            print(f"V9B L{layer}: missing input: {e}", file=sys.stderr)
            return 2
        ok &= g
        out['layers'][layer] = r
    out['pass'] = bool(ok)
    if a.json:
        json.dump(out, open(a.json, 'w'), indent=1)
    print('V9B', 'PASS' if ok else 'FAIL', 'layers', layers)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
