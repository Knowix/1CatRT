#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# compare_lp.py A.log B.log [--json out]: compares the GREEDY_LP traces (onecat bench --greedy-logprobs K, round 0)
# of two runs on the same prompt (auditor CHECKPOINT-2 E.3: patched vs unpatched comm library; also mia vs official).
# Per step: bit-identical top-K (ids + f32 bits)?, max |logprob diff| over ids in both top-K lists, same argmax?
# Steps are compared only while both runs chose the same token so far (after a divergence the contexts differ).
import json
import re
import struct
import sys

LP = re.compile(r'GREEDY_LP r=(\d+) i=(\d+) id=(\d+) lp=([0-9a-f]{8}) \S+ top=(.*)$')


def f32(h):
    return struct.unpack('<f', struct.pack('<I', int(h, 16)))[0]


def load(path, rnd=0):
    steps = {}
    for line in open(path, errors='replace'):
        m = LP.search(line.rstrip('\n'))
        if not m or int(m.group(1)) != rnd:
            continue
        tops = []
        for kv in m.group(5).split(','):
            if kv:
                i, h = kv.split(':')
                tops.append((int(i), h))
        steps[int(m.group(2))] = (int(m.group(3)), m.group(4), tops)
    return [steps[i] for i in sorted(steps)]


def main():
    a, b = load(sys.argv[1]), load(sys.argv[2])
    out = sys.argv[sys.argv.index('--json') + 1] if '--json' in sys.argv else ''
    n = min(len(a), len(b))
    ident = same_tok = 0
    maxd = 0.0
    first_div = None
    rows = []
    for i in range(n):
        (ta, _, pa), (tb, _, pb) = a[i], b[i]
        da, db = {k: f32(h) for k, h in pa}, {k: f32(h) for k, h in pb}
        common = set(da) & set(db)
        d = max((abs(da[k] - db[k]) for k in common), default=float('nan'))
        bit = pa == pb
        ident += bit
        same_tok += ta == tb
        maxd = max(maxd, d) if d == d else maxd
        rows.append({'i': i, 'tok_a': ta, 'tok_b': tb, 'bit_identical': bit, 'max_abs_lp_diff': d,
                     'common_topk': len(common)})
        if ta != tb:
            first_div = i
            break
    res = {'a': sys.argv[1], 'b': sys.argv[2], 'steps_a': len(a), 'steps_b': len(b), 'steps_compared': len(rows),
           'bit_identical_steps': ident, 'same_token_steps': same_tok, 'first_token_divergence': first_div,
           'max_abs_lp_diff_nats': maxd, 'rows': rows}
    print(f"compared {len(rows)} steps (A {len(a)}, B {len(b)}): bit-identical top-K at {ident}, "
          f"same token at {same_tok}, first divergence {first_div}, max |dlogprob| {maxd:.6f} nats")
    if out:
        json.dump(res, open(out, 'w'), indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
