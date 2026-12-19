#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# optb V9b CPU-mock dry run (no GPU). It writes a mock engine capture and a mock GPU replay in the exact file formats of
# `moe_dump.rs` (engine hook) and `exl3_v9b_routed_layers` (replay test), then runs v9b_check.py on them.
#
# Mock data:
#   - "GPU" outputs: per-rank float32 partials of the REAL Mia experts (same float64 decode, then float32 math), so the
#     positive case sits ~1e-7..1e-6 from the float64 reference like a real kernel would.
#   - inputs: deterministic noise, standing in for d_block_in.
#   - routing: ids chosen to hit all 4 ranks.
#   - placement: a mock EP4 split (expert % 4). The real one is the loader's LPT by bytes, which the GPU replay records.
# Expected outcomes, each a separate v9b_check.py run (the reference is cached after the first):
#   positive                                   -> exit 0 (PASS)
#   N1 rank 2 drops its first token's output   -> exit 1 (rank and sum bars)
#   N2 rank 3 captured a different x value     -> exit 1 (capture consistency)
#   N3 expert 0 owned by no rank               -> exit 1 (partition)
#   N4 all replay outputs scaled by 1 + 2e-3   -> exit 1 (sum bar 1e-3 is sensitive at this size)
# What the mock does NOT exercise: the Rust writers and readers (CPU round-trip test `moe_dump_capture_round_trip`
# covers the files), the engine hook itself, and the GPU kernels. Those run only on GPU 0.
# Usage: python3 -I v9b_mock.py --mia DIR --ref-module .../dense_ref.py --out DIR [--layers 1,39] [--tokens 2] [--jobs 4]
import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
H, K, LIM = 5120, 6, 10.0


def load(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load('v9b_check')


def f32_contrib(job):
    """float32 contributions of one expert (mock 'GPU'): [(t, j, vec32)]."""
    layer, e, slots, x, w = job
    I, R, st = C.G['I'], C.G['R'], C.G['st']
    lp = f"layers.{layer}.ffn.experts.{e}"
    w1, w3, w2 = (I.decode(R, st, f"{lp}.{p}").astype(np.float32) for p in ('w1', 'w3', 'w2'))
    out = []
    for t, j in slots:
        xt = x[t].astype(np.float32)
        g = np.minimum(w1 @ xt, np.float32(LIM))
        u = np.clip(w3 @ xt, np.float32(-LIM), np.float32(LIM))
        h = g / (np.float32(1) + np.exp(-g)) * u
        out.append((t, j, np.float32(w[t, j]) * (w2 @ h)))
    return e, out


def write(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr.tofile(path)


def make(a, layers):
    by_rank = {r: [e for e in range(384) if e % 4 == r] for r in range(4)}
    cap, rep = os.path.join(a.out, 'capture'), os.path.join(a.out, 'replay')
    pool = mp.get_context('fork').Pool(a.jobs, initializer=C.worker_init, initargs=(a.mia, a.ref_module))
    for li, layer in enumerate(layers):
        T = a.tokens
        rng = np.random.default_rng(1000 + layer)
        x16 = (rng.standard_normal((T, H)) * 0.5).astype(np.float16)
        # expert 4 m + r is owned by mock rank r; slots 0-5 go to ranks 0, 1, 2, 3, 0, 1
        ids = np.array([[4 * ((t * 37 + j * 11 + 3 * li) % 96) + r for j, r in enumerate([0, 1, 2, 3, 0, 1])]
                        for t in range(T)], np.int32)
        for t in range(T):
            assert len(set(ids[t])) == K, ids[t]
        w = rng.uniform(0.05, 0.4, (T, K)).astype(np.float32)
        x = x16.astype(np.float64)
        jobs = [(layer, int(e), [(int(t), int(j)) for t, j in zip(*np.nonzero(ids == e))], x, w)
                for e in sorted({int(v) for v in ids.flat})]
        y = {r: np.zeros((T, H), np.float32) for r in range(4)}
        contrib = dict(pool.imap_unordered(f32_contrib, jobs))
        for e in sorted(contrib):
            for t, j, c in sorted(contrib[e], key=lambda q: (q[0], q[1])):
                y[e % 4][t] += c
        cd, rd = os.path.join(cap, f'L{layer:02d}'), os.path.join(rep, f'L{layer:02d}')
        for r in range(4):
            write(os.path.join(cd, f'x_r{r}.f16'), x16)
            write(os.path.join(cd, f'ids_r{r}.i32'), ids)
            write(os.path.join(cd, f'w_r{r}.f32'), w)
            write(os.path.join(cd, f'y_r{r}.f32'), y[r])
            json.dump({'layer': layer, 'rank': r, 'tp': 4, 'num_tokens': 512, 'rows': T, 'hidden': H, 'top_k': K,
                       'has_y': True, 'local_experts': by_rank[r], 'ksplit': 1, 'mock': True},
                      open(os.path.join(cd, f'meta_r{r}.json'), 'w'))
            write(os.path.join(rd, f'moe_y_r{r}.f32'), y[r])
        write(os.path.join(rd, 'moe_x.f16'), x16)
        write(os.path.join(rd, 'moe_ids.i32'), ids)
        write(os.path.join(rd, 'moe_w.f32'), w)
        json.dump({'layer': layer, 'tp': 4, 'tokens': T, 'top_k': K, 'hidden': H, 'swiglu_limit': LIM,
                   'local_experts_by_rank': {str(r): v for r, v in by_rank.items()}, 'mock': True},
                  open(os.path.join(rd, 'moe.json'), 'w'), indent=1)
        print(f"MOCK L{layer}: {T} tokens, {len(jobs)} experts, ids {ids.tolist()}", flush=True)
    pool.close()
    pool.join()
    return cap, rep


def variant(a, name, cap, rep, edit):
    d = os.path.join(a.out, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(cap, os.path.join(d, 'capture'))
    shutil.copytree(rep, os.path.join(d, 'replay'))
    edit(os.path.join(d, 'capture'), os.path.join(d, 'replay'))
    return os.path.join(d, 'capture'), os.path.join(d, 'replay')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mia', required=True)
    ap.add_argument('--ref-module', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--layers', default='1,39')
    ap.add_argument('--tokens', type=int, default=2)
    ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    layers = [int(v) for v in a.layers.split(',') if v.strip()]
    os.makedirs(a.out, exist_ok=True)
    cap, rep = make(a, layers)
    L0 = f'L{layers[0]:02d}'

    def n1(c, r):
        p = os.path.join(r, L0, 'moe_y_r2.f32')
        y = np.fromfile(p, np.float32).reshape(-1, H)
        y[0] = 0
        y.tofile(p)

    def n2(c, r):
        p = os.path.join(c, L0, 'x_r3.f16')
        x = np.fromfile(p, np.uint16)
        x[100] ^= 1
        x.tofile(p)

    def n3(c, r):
        p = os.path.join(r, L0, 'moe.json')
        m = json.load(open(p))
        m['local_experts_by_rank']['0'] = [e for e in m['local_experts_by_rank']['0'] if e != 0]
        json.dump(m, open(p, 'w'))

    def n4(c, r):
        for layer in layers:
            for k in range(4):
                p = os.path.join(r, f'L{layer:02d}', f'moe_y_r{k}.f32')
                (np.fromfile(p, np.float32) * np.float32(1 + 2e-3)).tofile(p)

    cases = [('positive', cap, rep, 0)]
    for name, fn in (('N1-rank2-drops-token0', n1), ('N2-capture-x-differs', n2),
                     ('N3-expert0-unowned', n3), ('N4-scale-1+2e-3', n4)):
        c, r = variant(a, name, cap, rep, fn)
        cases.append((name, c, r, 1))
    ok = True
    rows = []
    for name, c, r, want in cases:
        cmd = [sys.executable, '-I', os.path.join(HERE, 'v9b_check.py'), '--mia', a.mia, '--ref-module', a.ref_module,
               '--replay', r, '--capture', c, '--layers', a.layers, '--tokens', str(a.tokens), '--jobs', str(a.jobs),
               '--cache', os.path.join(a.out, 'refcache'), '--json', os.path.join(a.out, f'{name}.json')]
        print(f"=== {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        good = rc == want
        ok &= good
        rows.append((name, want, rc, good))
    print('\nDRYRUN case | expected rc | got rc | ok')
    for name, want, rc, good in rows:
        print(f"DRYRUN {name} | {want} | {rc} | {'OK' if good else 'WRONG'}")
    print('V9B_DRYRUN', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
