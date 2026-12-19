#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ab_compare.py: forced-token comparison for the m4 hierarchical TP4 A/B arm (auditor CHECKPOINT-3 D, CHECKPOINT-4 C).

  ab_compare.py identical A_RUN[,A_RUN2...] B_RUN[,B_RUN2...] [--min-prompts 5] [--min-pos 64] [--json OUT]
  ab_compare.py ab        REF_RUN[,...]     TEST_RUN[,...]    [--max-dlp 0.01] [--min-top1 0.995] [...]

Reads the forced phase of evalh.py run.json files (several runs on one side are merged by prompt key, e.g. host-arm
runs split by prompt). Compares every position of every prompt both sides have; both sides must have forced the same
continuation. Only rows sent as 1-token requests count (greedy-reused rows are refused: use --forced-all).
  identical: every top-20 row equal (same tokens in the same order, logprobs bit-equal as stored), same chosen token.
  ab:        top-1 agreement (argmax of each side's top-20) >= --min-top1, and max |logprob difference| over the tokens
             present in both top-20 lists <= --max-dlp nats; also reported: mean/p95 of that per-row max, KL@20.
Both modes fail on: an error row, a missing row, a non-finite logprob, fewer than --min-prompts shared prompts or
fewer than --min-pos positions in any of them. Exit 0 = PASS, 1 = FAIL, 2 = bad input.
"""
import argparse
import json
import math
import pathlib
import sys


def load(spec):
    rows, conts, meta = {}, {}, []
    for d in spec.split(","):
        r = json.load(open(pathlib.Path(d) / "run.json"))
        f = r["phases"].get("forced")
        if not f:
            sys.exit("no forced phase in %s" % d)
        meta.append({"run": d, "forced_from": f.get("forced_from"), "forced_all": f.get("forced_all"),
                     "env": {k: v for k, v in r.get("env_onecat", {}).items() if "HIER" in k or k.startswith("OPTB_")}})
        for k, p in f["prompts"].items():
            if k in rows:
                sys.exit("prompt %s in two runs of one side (%s)" % (k, spec))
            rows[k], conts[k] = p["rows"], p["cont"]
    return rows, conts, meta


def key(t):
    return ("id", t[0]) if t[0] is not None else ("s", t[1])


def finite(row):
    return row is not None and all(isinstance(t[2], (int, float)) and math.isfinite(t[2]) for t in row["top"])


def kl20(a, b):
    """KL(a||b) over the top-20 of a plus one leftover bucket; a token missing in b gets min(b's 20th prob, leftover)."""
    pa = {key(t): math.exp(t[2]) for t in a["top"]}
    pb = {key(t): math.exp(t[2]) for t in b["top"]}
    la, lb = max(0.0, 1 - sum(pa.values())), max(1e-12, 1 - sum(pb.values()))
    fill = min(min(pb.values()), lb)
    kl = sum(p * math.log(p / pb.get(k, fill)) for k, p in pa.items() if p > 0)
    return kl + (la * math.log(la / lb) if la > 0 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("identical", "ab"))
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--max-dlp", type=float, default=0.01)
    ap.add_argument("--min-top1", type=float, default=0.995)
    ap.add_argument("--min-prompts", type=int, default=5)
    ap.add_argument("--min-pos", type=int, default=64)
    ap.add_argument("--json")
    a = ap.parse_args()
    ra, ca, ma = load(a.a)
    rb, cb, mb = load(a.b)
    shared = sorted(set(ra) & set(rb))
    bad, n, ident, top1, dlps, kls, first_diff = [], 0, 0, 0, [], [], None
    per = {}
    for k in shared:
        if ca[k] != cb[k]:
            bad.append("%s: different forced continuations" % k)
            continue
        npos = min(len(ra[k]), len(rb[k]))
        per[k] = {"positions": npos, "identical": 0, "top1": 0, "max_dlp": 0.0}
        if npos < a.min_pos:
            bad.append("%s: only %d positions" % (k, npos))
        for x, y in zip(ra[k][:npos], rb[k][:npos]):
            if x.get("from_greedy") or y.get("from_greedy"):
                bad.append("%s pos %d: greedy-reused row (need --forced-all)" % (k, x["pos"]))
                continue
            if x["pos"] != y["pos"] or x.get("error") or y.get("error") or not finite(x["row"]) or not finite(y["row"]):
                bad.append("%s pos %d: error / missing / non-finite row" % (k, x["pos"]))
                continue
            n += 1
            A, B = x["row"], y["row"]
            same = A["top"] == B["top"] and A.get("tok") == B.get("tok") and A.get("lp") == B.get("lp")
            ident += same
            per[k]["identical"] += same
            if not same and first_diff is None:
                first_diff = "%s pos %d" % (k, x["pos"])
            ta = max(A["top"], key=lambda t: t[2])
            tb = max(B["top"], key=lambda t: t[2])
            t1 = key(ta) == key(tb)
            top1 += t1
            per[k]["top1"] += t1
            pb = {key(t): t[2] for t in B["top"]}
            d = max([abs(t[2] - pb[key(t)]) for t in A["top"] if key(t) in pb] or [float("inf")])
            dlps.append(d)
            per[k]["max_dlp"] = max(per[k]["max_dlp"], d)
            kls.append(kl20(A, B))
    if len(shared) < a.min_prompts:
        bad.append("only %d shared prompts (need %d)" % (len(shared), a.min_prompts))
    res = {"mode": a.mode, "a": ma, "b": mb, "shared_prompts": shared, "rows": n, "identical_rows": ident,
           "first_difference": first_diff, "per_prompt": per, "problems": bad[:50], "problem_count": len(bad)}
    if n:
        s = sorted(dlps)
        res.update({"top1_agreement": top1 / n, "max_abs_dlp": s[-1], "mean_row_max_dlp": sum(s) / n,
                    "p95_row_max_dlp": s[min(n - 1, int(0.95 * n))], "kl20_mean": sum(kls) / n, "kl20_max": max(kls)})
    if a.mode == "identical":
        ok = not bad and n > 0 and ident == n
        res["criteria"] = "all rows bit-identical"
    else:
        ok = not bad and n > 0 and res["top1_agreement"] >= a.min_top1 and res["max_abs_dlp"] <= a.max_dlp
        res["criteria"] = "top-1 >= %.3f and max |dlp| over shared top-20 tokens <= %g nats" % (a.min_top1, a.max_dlp)
    res["verdict"] = "PASS" if ok else "FAIL"
    print("%s %s: %d prompts, %d rows, identical %d, top-1 %s, max|dlp| %s, KL20 mean %s, first diff %s, problems %d"
          % (res["verdict"], a.mode, len(shared), n, ident, "%.4f" % res["top1_agreement"] if n else "-",
             "%.3g" % res["max_abs_dlp"] if n else "-", "%.3g" % res["kl20_mean"] if n else "-", first_diff, len(bad)))
    for p in bad[:10]:
        print("  problem:", p)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
