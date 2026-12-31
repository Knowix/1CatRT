"""Synthetic A/B cases for ab_compare.py (CHECKPOINT-5 bars). Perturbations act on logits and are renormalised
(leftover mass outside the top-20 kept as one fixed-logit bucket), so they look like real last-bit FP16 logit moves."""
import json, copy, os, math, sys
src, out = sys.argv[1], sys.argv[2]
r = json.load(open(src))
def renorm(top, d):
    # top: [[id, s, lp]...]; d: {index: logit delta}
    rest = max(1e-12, 1 - sum(math.exp(t[2]) for t in top))
    z = sum(math.exp(t[2] + d.get(i, 0.0)) for i, t in enumerate(top)) + rest
    for i, t in enumerate(top):
        t[2] = t[2] + d.get(i, 0.0) - math.log(z)
def case(name, fn):
    x = copy.deepcopy(r)
    for k, p in x["phases"]["forced"]["prompts"].items():
        for i, row in enumerate(p["rows"]):
            fn(k, i, row["row"])
            row["row"]["lp"] = next((t[2] for t in row["row"]["top"] if t[1] == row["row"]["tok_s"]), row["row"]["lp"])
    os.makedirs(os.path.join(out, name), exist_ok=True)
    json.dump(x, open(os.path.join(out, name, "run.json"), "w"))
def order(row):
    return sorted(range(len(row["top"])), key=lambda j: -row["top"][j][2])
case("base", lambda k, i, row: None)
# ~12 % of entries move one step of 1/64 (sign alternates): expected PASS
case("onestep", lambda k, i, row: renorm(row["top"], {j: (1 if (i + j) % 2 else -1) / 64
                                                     for j in range(len(row["top"])) if (7 * i + 3 * j) % 8 == 0}))
# top-1 logit of one row moves 4 steps (0.0625): at the bar, expected PASS
case("hi4steps", lambda k, i, row: renorm(row["top"], {order(row)[0]: 4 / 64}) if k.startswith("01") and i == 5 else None)
# 5 steps: expected FAIL on max |dlp| (p >= 0.001)
case("hi5steps", lambda k, i, row: renorm(row["top"], {order(row)[0]: 5 / 64}) if k.startswith("01") and i == 5 else None)
# every entry moves +-3/128 alternately: mean |dlp| ~0.023, expected FAIL on mean only
case("meanfail", lambda k, i, row: renorm(row["top"], {j: (3 if j % 2 else -3) / 128 for j in range(len(row["top"]))}))
# top-1 +3 steps, top-2 -3 steps on a row with p 0.42 / 0.24: max |dlp| stays under 0.0625, directional KL under
# 0.001, symmetric KL over it: expected FAIL on the KL bar only
def klonly(k, i, row):
    if k.startswith("01") and i == 0:
        o = order(row); renorm(row["top"], {o[0]: 3 / 64, o[1]: -3 / 64})
case("klonly", klonly)
# entry with p < 0.001 moves 0.5: no bar, expected PASS, max reported
LOW = [None]
def lowprob(k, i, row):
    j = min(range(len(row["top"])), key=lambda j: row["top"][j][2])
    if LOW[0] is None and math.exp(row["top"][j][2]) < 0.0005:
        LOW[0] = (k, i); row["top"][j][2] -= 0.5
case("lowprob", lowprob); print("lowprob row", LOW[0])
# near tie (margin 0.02) in both arms, then swapped in B: 1 top-1 change at margin 0.02, expected PASS
def tie(k, i, row, swap):
    if k.startswith("03") and i == 2:
        o = order(row); t0, t1 = row["top"][o[0]], row["top"][o[1]]; t1[2] = t0[2] - 0.02
        if swap: t0[2], t1[2] = t1[2], t0[2]
case("tiebase", lambda k, i, row: tie(k, i, row, False))
case("tieflip", lambda k, i, row: tie(k, i, row, True))
# top-1 swap at a large margin: expected FAIL
def bigflip(k, i, row):
    if k.startswith("04") and i == 7:
        o = order(row); a, b = row["top"][o[0]], row["top"][o[1]]; a[2], b[2] = b[2], a[2]
case("bigflip", bigflip)
# 2 top-1 changes at margin 0.02 in 320 rows: agreement 99.375 % < 99.5 %, expected FAIL on agreement only
def tie2(k, i, row, swap):
    if (k.startswith("03") or k.startswith("06")) and i == 2:
        o = order(row); t0, t1 = row["top"][o[0]], row["top"][o[1]]; t1[2] = t0[2] - 0.02
        if swap: t0[2], t1[2] = t1[2], t0[2]
case("tie2base", lambda k, i, row: tie2(k, i, row, False))
case("tie2flip", lambda k, i, row: tie2(k, i, row, True))
# NaN logprob: expected FAIL (problem rows)
case("nan", lambda k, i, row: row["top"][0].__setitem__(2, float("nan")) if i == 9 else None)
