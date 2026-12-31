#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# optb V9b CPU-mock dry run (no GPU). It writes a mock engine capture, a mock GPU replay and the mock run evidence
# (engine log with the capture lines, vrun.sh launch lines, compare_lp JSON, evalh gpu_cmd.json files) in the exact
# formats of `moe_dump.rs` / `diag_capture.rs` (engine hook), `exl3_v9b_routed_layers` (replay test), vrun.sh and
# evalh.py, then runs v9b_check.py on them.
#
# Mock data:
#   - "GPU" outputs: per-rank float32 partials of the REAL Mia experts (same float64 decode, then float32 math), so the
#     positive case sits ~1e-7..1e-6 from the float64 reference like a real kernel would.
#   - inputs: deterministic noise, standing in for d_block_in; row 1 is scaled by 0.2 (a small row, so one bad row
#     can fail the worst-row bar alone).
#   - routing: ids chosen to hit all 4 ranks in every row, except row 0 of the second layer (ranks 0, 1, 2 only).
#   - placement: a mock EP4 split (expert % 4). The real one is the loader's LPT by bytes, which the GPU replay records.
# Expected outcomes, each a separate v9b_check.py run (the reference is cached after the first): the exit code and the
# exact set of failed conditions (C1..C10 of v9b_check.py).
# What the mock does NOT exercise: the Rust writers and readers (CPU tests `moe_dump_capture_round_trip` and
# `diag_capture_*` cover the files and the load-time refusal), the engine hook itself, and the GPU kernels.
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
        x16 = (rng.standard_normal((T, H)) * 0.5 * np.where(np.arange(T) == 1, 0.2, 1.0)[:, None]).astype(np.float16)
        # expert 4 m + r is owned by mock rank r; slots 0-5 go to ranks 0, 1, 2, 3, 0, 1 (row 0 of the second layer:
        # 0, 1, 2, 0, 1, 2, so --tokens 1 leaves rank 3 without a slot there)
        rk = lambda t: [0, 1, 2, 0, 1, 2] if (li == 1 and t == 0) else [0, 1, 2, 3, 0, 1]
        ids = np.array([[4 * ((t * 37 + j * 11 + 3 * li) % 96) + r for j, r in enumerate(rk(t))]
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
            write(os.path.join(cd, f'tok_r{r}.i32'), np.array(PROMPT[:T], np.int32))
            write(os.path.join(cd, f'pos_r{r}.i32'), np.arange(T, dtype=np.int32))
            json.dump({'layer': layer, 'rank': r, 'tp': 4, 'num_tokens': 512, 'rows': T, 'hidden': H, 'top_k': K,
                       'has_y': True, 'local_experts': by_rank[r], 'ksplit': 1, 'tok0': PROMPT[0], 'pos0': 0,
                       'mock': True}, open(os.path.join(cd, f'meta_r{r}.json'), 'w'))
            LOG.append(f"2026-12-19T00:00:00.000000Z  \x1b[33m WARN\x1b[0m onecat_models::deepseek_v41::diag_capture: "
                       f"diag capture written \x1b[3mcapture\x1b[0m\x1b[2m=\x1b[0mmoe layer={layer} rank={r} rows={T} "
                       f"num_tokens=512 pos0=0 tok0={PROMPT[0]} dir={cd}")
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
    evidence(a.out, len(layers))
    return cap, rep


PROMPT = [0, 128803, 101859, 1387, 2, 3, 4, 5]
LOG = []


def evidence(d, nlayers):
    """Mock run evidence next to capture/ and replay/: step.log, vrun.log, cmp.json, gpu_{capture,hookoff,replay}.json."""
    open(os.path.join(d, 'step.log'), 'w').write('engine start\n' + '\n'.join(LOG) + '\nengine end\n')
    cfg = 'MAX_CONTEXT=262144 PREFILL_CHUNK=512 GRAPHS=0 DENSE_SOURCE=mia'
    ovr = f'ONECAT_DSV41_MOE_DUMP_DIR={d}/capture ONECAT_DSV41_MOE_DUMP_LAYERS=1,39 ONECAT_DSV41_MOE_DUMP_ROWS=64 ' \
          f'ONECAT_DSV41_ENGRAM_DUMP_DIR={d}/capture-engram'
    open(os.path.join(d, 'vrun.log'), 'w').write(
        f"[2026-12-19T00:00:00Z] == step v9b-capture prompt 3, commit {'a' * 40}, M3CFG=/m3-config.env ({cfg}), "
        f"overrides: {ovr}\n"
        f"[2026-12-19T00:10:00Z] == step v9b-hookoff prompt 3, commit {'a' * 40}, M3CFG=/m3-config.env ({cfg}), "
        f"overrides: \n")
    json.dump({'steps_compared': 48, 'bit_identical_steps': 48, 'first_token_divergence': None},
              open(os.path.join(d, 'cmp.json'), 'w'))
    for n, peak in (('capture', 30474), ('hookoff', 30470), ('replay', 1017)):
        json.dump({'vram_peak_mib': ({'0': peak} if n == 'replay' else {str(g): peak for g in range(4)})},
                  open(os.path.join(d, f'gpu_{n}.json'), 'w'))
    open(os.path.join(d, 'prompt.ids'), 'w').write(','.join(map(str, PROMPT)))


def variant(a, name, base, edit):
    d = os.path.join(a.out, name)
    shutil.rmtree(d, ignore_errors=True)
    shutil.copytree(base, d, ignore=shutil.ignore_patterns('refcache', 'N*', 'positive*', 'lines*', '*.json.out'))
    edit(d)
    return d


def check_cmd(a, d, tokens):
    return [sys.executable, '-I', os.path.join(HERE, 'v9b_check.py'), '--mia', a.mia, '--ref-module', a.ref_module,
            '--replay', f'{d}/replay', '--capture', f'{d}/capture', '--layers', a.layers, '--tokens', str(tokens),
            '--jobs', str(a.jobs), '--cache', os.path.join(a.out, 'refcache'), '--json', f'{d}/check.json.out',
            '--step-log', f'{d}/step.log', '--vrun-log', f'{d}/vrun.log', '--hook-cmp', f'{d}/cmp.json',
            '--prompt-ids', f'{d}/prompt.ids', '--expect-rows', str(a.tokens),
            '--gpu-json', f'capture={d}/gpu_capture.json', '--gpu-json', f'hookoff={d}/gpu_hookoff.json',
            '--gpu-json', f'replay={d}/gpu_replay.json']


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
    assert a.tokens >= 2 and len(layers) >= 2, 'the planted faults need 2 rows and 2 layers'
    os.makedirs(a.out, exist_ok=True)
    make(a, layers)
    base = a.out
    L0 = f'L{layers[0]:02d}'

    def arr(p, dt, fn):
        v = np.fromfile(p, dt)
        fn(v)
        v.tofile(p)

    def both_y(d, fn):  # the same edit to replay and engine partial of rank 0 (replay == engine stays true)
        fn(f'{d}/replay/{L0}/moe_y_r0.f32')
        fn(f'{d}/capture/{L0}/y_r0.f32')

    def row1_bump(p):
        y = np.fromfile(p, np.float32).reshape(-1, H)
        ys = sum(np.fromfile(p.replace('_r0.', f'_r{k}.'), np.float32).reshape(-1, H)[1].astype(np.float64)
                 for k in range(4))
        y[1, 0] += np.float32(3e-3 * np.linalg.norm(ys))
        y.tofile(p)

    def drop_line(d):
        ls = open(f'{d}/step.log').read().split('\n')
        i = next(i for i, x in enumerate(ls) if 'rank=2' in x)
        open(f'{d}/step.log', 'w').write('\n'.join(ls[:i] + ls[i + 1:]))

    def sub(path, old, new):
        s = open(path).read()
        assert old in s, (path, old)
        open(path, 'w').write(s.replace(old, new, 1))

    def jset(path, key, val):
        j = json.load(open(path))
        j[key] = val
        json.dump(j, open(path, 'w'))

    def unown0(d):
        p = f'{d}/replay/{L0}/moe.json'
        m = json.load(open(p))
        m['local_experts_by_rank']['0'] = [e for e in m['local_experts_by_rank']['0'] if e != 0]
        json.dump(m, open(p, 'w'))

    def scale(d):
        for layer in layers:
            for k in range(4):
                arr(f'{d}/replay/L{layer:02d}/moe_y_r{k}.f32', np.float32, lambda v: v.__imul__(np.float32(1 + 3e-3)))

    def pos1(d):
        sub(f'{d}/step.log', 'pos0=0', 'pos0=1')
        for k in range(4):
            arr(f'{d}/capture/{L0}/pos_r{k}.i32', np.int32, lambda v: v.__iadd__(1))

    # name, edit, --tokens, expected rc, expected failed set (exact)
    cases = [
        ('positive', None, a.tokens, 0, []),
        ('N1-rank2-drops-token0', lambda d: arr(f'{d}/replay/{L0}/moe_y_r2.f32', np.float32,
                                                lambda v: v[:H].__imul__(0)), a.tokens, 1, ['C6', 'C7', 'C9']),
        ('N2-capture-x-differs', lambda d: arr(f'{d}/capture/{L0}/x_r3.f16', np.uint16,
                                               lambda v: v[100:101].__ixor__(1)), a.tokens, 1, ['C3']),
        ('N3-expert0-unowned', unown0, a.tokens, 1, ['C5', 'C6']),
        ('N4-scale-1+3e-3', scale, a.tokens, 1, ['C6', 'C7', 'C9']),
        ('N5-engine-1-ulp', lambda d: arr(f'{d}/capture/{L0}/y_r0.f32', np.uint32, lambda v: v[:1].__iadd__(1)),
         a.tokens, 3, ['C9']),
        ('N6-worst-row-only', lambda d: both_y(d, row1_bump), a.tokens, 1, ['C7']),
        ('N7-capture-line-missing', drop_line, a.tokens, 1, ['C2']),
        ('N8-pos0-not-0', pos1, a.tokens, 1, ['C2']),
        ('N9-hook-47of48', lambda d: jset(f'{d}/cmp.json', 'bit_identical_steps', 47), a.tokens, 1, ['C4']),
        ('N10-gpu-over-bar', lambda d: jset(f'{d}/gpu_hookoff.json', 'vram_peak_mib', {'0': 30721, '1': 30000}),
         a.tokens, 1, ['C10']),
        ('N11-extra-override', lambda d: sub(f'{d}/vrun.log', 'overrides: ONECAT', 'overrides: VP_EMBED=0 ONECAT'),
         a.tokens, 1, ['C1']),
        ('N12-rank3-no-slot-1-row', None, 1, 1, ['C8']),
    ]
    ok = True
    rows = []
    for name, fn, tokens, want, want_failed in cases:
        d = base if fn is None else variant(a, name, base, fn)
        cmd = check_cmd(a, d, tokens)
        if name.startswith('N12'):
            cmd[cmd.index('--json') + 1] = os.path.join(a.out, 'N12.json.out')
        print(f"=== {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        jo = cmd[cmd.index('--json') + 1]
        failed = json.load(open(jo)).get('failed') if os.path.exists(jo) else None
        good = rc == want and failed == want_failed
        ok &= good
        rows.append((name, want, rc, want_failed, failed, good))
    for name, d, want in (('lines-only-positive', base, 0), ('lines-only-N7', os.path.join(a.out, 'N7-capture-line-missing'), 1)):
        cmd = [sys.executable, '-I', os.path.join(HERE, 'v9b_check.py'), '--lines-only', '--step-log', f'{d}/step.log',
               '--capture', f'{d}/capture', '--layers', a.layers, '--expect-rows', str(a.tokens),
               '--prompt-ids', f'{d}/prompt.ids']
        print(f"=== {name}: {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd).returncode
        ok &= rc == want
        rows.append((name, want, rc, '-', '-', rc == want))
    print('\nDRYRUN case | expected rc | got rc | expected failed | got failed | ok')
    for name, want, rc, wf, f, good in rows:
        print(f"DRYRUN {name} | {want} | {rc} | {wf} | {f} | {'OK' if good else 'WRONG'}")
    print('V9B_DRYRUN', 'PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
