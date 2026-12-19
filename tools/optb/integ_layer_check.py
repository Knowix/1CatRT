#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# optb/integ first-token layer check (auditor GATE 2, condition 8), CPU side.
#
# Compares what `exl3_integ_layer_dump` (onecat-models, GPU) wrote with a float64 CPU decode of the
# same Mia EXL3 tensors. The decoder is optb/dense's `dense_ref.py` (NumPy port of m2's checked
# exllamav3 decoder), loaded from --ref-module; nothing GPU-side is reused.
#   dense : each dumped TP4 rank slice vs FP16(CPU decode) of the same slice -> differing FP16 values,
#           max abs error, relative error.
#   routed: y[t] = sum over the rank's local slots j of w[t,j] * W2_e (silu(min(W1_e x, L)) * clamp(W3_e x, -L, L))
#           in float64, vs the GPU FP32 output -> relative error; also the same sum over ALL slots, to
#           show that the other ranks' experts were skipped.
# Usage: python3 -I integ_layer_check.py --mia DIR --dump DIR --ref-module .../dense_ref.py [--json out.json]
import argparse
import importlib.util
import json
import os
import sys

import numpy as np


def load_ref(path):
    spec = importlib.util.spec_from_file_location('dense_ref', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def decode(R, st, base, n_lo=None, n_hi=None):
    """float64 W[n_lo:n_hi, :] ([out, in]) of EXL3 linear `base`, any (unaligned) row range."""
    tr = st.get(base + '.trellis')
    su = st.get(base + '.suh')
    sv = st.get(base + '.svh')
    assert (int(st.get(base + '.mul1')) & 0xFFFFFFFF) == 0x83DCD12D, base
    n = tr.shape[1] * 16
    lo, hi = (0, n) if n_lo is None else (n_lo, n_hi)
    a, b = lo // 128 * 128, -(-hi // 128) * 128
    return R.exl3_decode_cols(tr, su, sv, a, b)[lo - a:hi - a]


def dense_ref(R, st, prefix, rank, tp=4):
    lp, name = prefix.rsplit('.', 1)
    if name == 'wq_a':
        return decode(R, st, prefix)
    if name == 'wo_b':  # Row: input columns
        w = decode(R, st, prefix)
        c = w.shape[1] // tp
        return w[:, rank * c:(rank + 1) * c]
    if name == 'gate_up_proj':  # Col: [w1 rows; w3 rows] of the rank
        n = st.get(lp + '.w1.trellis').shape[1] * 16
        c = n // tp
        return np.concatenate([decode(R, st, lp + '.w1', rank * c, (rank + 1) * c),
                               decode(R, st, lp + '.w3', rank * c, (rank + 1) * c)])
    if name == 'down_proj':  # Row on w2
        w = decode(R, st, lp + '.w2')
        c = w.shape[1] // tp
        return w[:, rank * c:(rank + 1) * c]
    raise ValueError(prefix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mia', required=True)
    ap.add_argument('--dump', required=True)
    ap.add_argument('--ref-module', required=True)
    ap.add_argument('--json', default='')
    a = ap.parse_args()
    R = load_ref(a.ref_module)
    files = sorted(os.path.join(a.mia, f) for f in os.listdir(a.mia)
                   if f.endswith('.safetensors') and f != 'vision.safetensors')
    st = R.St(files)
    res = {'dense': [], 'moe': {}}
    ok = True

    for line in open(os.path.join(a.dump, 'dense.tsv')):
        prefix, rank, rows, cols, fname = line.rstrip('\n').split('\t')
        rank, rows, cols = int(rank), int(rows), int(cols)
        got = np.fromfile(os.path.join(a.dump, fname), np.float16).reshape(rows, cols)
        ref = dense_ref(R, st, prefix, rank)
        assert ref.shape == (rows, cols), (prefix, ref.shape, rows, cols)
        ref16 = ref.astype(np.float16)
        diff = int(np.count_nonzero(got.view(np.uint16) != ref16.view(np.uint16)))
        err = np.abs(got.astype(np.float64) - ref)
        rel = float(np.linalg.norm(got.astype(np.float64) - ref) / np.linalg.norm(ref))
        r = {'prefix': prefix, 'rank': rank, 'shape': [rows, cols], 'fp16_values_differing': diff,
             'fp16_values': rows * cols, 'max_abs_err': float(err.max()), 'rel_err': rel,
             'max_abs_ref': float(np.abs(ref).max())}
        res['dense'].append(r)
        good = rel < 1e-3 and diff <= rows * cols // 1000
        ok &= good
        print(f"DENSE {prefix} r{rank} [{rows}x{cols}] differing fp16 {diff}/{rows * cols} "
              f"max_abs {err.max():.3e} rel {rel:.3e} {'OK' if good else 'FAIL'}", flush=True)

    m = json.load(open(os.path.join(a.dump, 'moe.json')))
    T, K, H, L = m['tokens'], m['top_k'], m['hidden'], m['swiglu_limit']
    x = np.fromfile(os.path.join(a.dump, 'moe_x.f16'), np.float16).reshape(T, H).astype(np.float64)
    ids = np.fromfile(os.path.join(a.dump, 'moe_ids.i32'), np.int32).reshape(T, K)
    w = np.fromfile(os.path.join(a.dump, 'moe_w.f32'), np.float32).reshape(T, K).astype(np.float64)
    y = np.fromfile(os.path.join(a.dump, 'moe_y.f32'), np.float32).reshape(T, H).astype(np.float64)
    local = set(m['local_experts'])
    lp = f"layers.{m['layer']}.ffn.experts"
    cache = {}

    def expert(e):
        if e not in cache:
            cache[e] = tuple(decode(R, st, f"{lp}.{e}.{p}") for p in ('w1', 'w3', 'w2'))
        return cache[e]

    y_local = np.zeros((T, H))
    y_all = np.zeros((T, H))
    for t in range(T):
        for j in range(K):
            e = int(ids[t, j])
            w1, w3, w2 = expert(e)
            g = np.minimum(w1 @ x[t], L)
            u = np.clip(w3 @ x[t], -L, L)
            h = g / (1.0 + np.exp(-g)) * u
            c = w[t, j] * (w2 @ h)
            y_all[t] += c
            if e in local:
                y_local[t] += c
    rel_local = float(np.linalg.norm(y - y_local) / np.linalg.norm(y_local))
    rel_all = float(np.linalg.norm(y - y_all) / np.linalg.norm(y_all))
    n_local = int(sum(int(e) in local for e in ids.flat))
    good = rel_local < 2e-3 and rel_all > 10 * rel_local
    ok &= good
    res['moe'] = {'layer': m['layer'], 'rank': m['rank'], 'tokens': T, 'top_k': K, 'local_slots': n_local,
                  'rel_err_vs_local_ref': rel_local, 'rel_err_vs_all_experts_ref': rel_all,
                  'max_abs_err': float(np.abs(y - y_local).max()), 'norm_ref': float(np.linalg.norm(y_local))}
    print(f"MOE layer {m['layer']} EP4 rank {m['rank']}: {n_local}/{T * K} local slots, rel err vs local-expert "
          f"ref {rel_local:.3e}, vs all-expert ref {rel_all:.3e} (must be large) {'OK' if good else 'FAIL'}")
    res['pass'] = bool(ok)
    if a.json:
        json.dump(res, open(a.json, 'w'), indent=1)
    print('LAYER_CHECK', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
