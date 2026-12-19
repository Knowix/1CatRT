#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ab_compare.py: forced-token comparison for the m4 hierarchical TP4 A/B arm (auditor CHECKPOINT-3 D, CHECKPOINT-4 C).

  ab_compare.py identical A_RUN[,A_RUN2...] B_RUN[,B_RUN2...] [--min-prompts 5] [--min-pos 64] [--json OUT]
  ab_compare.py ab        FLAT_RUN[,...]    HIER_RUN[,...]    [bar overrides, see --help] [...]

Reads the forced phase of evalh.py run.json files (several runs on one side are merged by prompt key, e.g. host-arm
runs split by prompt). Compares every position of every prompt both sides have; both sides must have forced the same
continuation. Only rows sent as 1-token requests count (greedy-reused rows are refused: use --forced-all).
  identical: every top-20 row equal (same tokens in the same order, logprobs bit-equal as stored), same chosen token.
  ab:        auditor CHECKPOINT-5 section 3 bars, hierarchical (B) against flat (A), all forced rows:
             - top-1 agreement (argmax of each side's top-20) >= 99.5 %, and every changed top-1 sits at a flat-arm
               margin (top-1 minus top-2 logprob) of <= 0.03125 nats;
             - mean |logprob difference| over ALL shared top-20 entries (pooled over rows) <= 0.01 nats;
             - max |logprob difference| on entries with flat-arm probability >= 0.001 <= 0.0625 nats;
             - KL(flat || hier) per row, from the top-20 + one leftover bucket, max <= 0.001 nats;
             - entries with flat-arm probability < 0.001: max |difference| reported, no bar.
             A result outside the bars is a FAIL and goes back to the auditor (not rounded into a pass).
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
    ap.add_argument("--min-top1", type=float, default=0.995)
    ap.add_argument("--flip-margin", type=float, default=0.03125, help="max flat-arm top-1 margin of a changed top-1")
    ap.add_argument("--mean-dlp", type=float, default=0.01)
    ap.add_argument("--max-dlp-p", type=float, default=0.0625, help="max |dlp| on entries with flat p >= --p-min")
    ap.add_argument("--p-min", type=float, default=0.001)
    ap.add_argument("--max-kl", type=float, default=0.001)
    ap.add_argument("--min-prompts", type=int, default=5)
    ap.add_argument("--min-pos", type=int, default=64)
    ap.add_argument("--json")
    a = ap.parse_args()
    ra, ca, ma = load(a.a)
    rb, cb, mb = load(a.b)
    shared = sorted(set(ra) & set(rb))
    bad, n, ident, top1, dlps, kls, skls, first_diff = [], 0, 0, 0, [], [], [], None
    ent_sum, ent_n, max_hi, max_lo, flips = 0.0, 0, 0.0, 0.0, []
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
            if not t1:
                srt = sorted((t[2] for t in A["top"]), reverse=True)
                flips.append({"prompt": k, "pos": x["pos"], "flat_margin": srt[0] - srt[1] if len(srt) > 1 else None})
            pb = {key(t): t[2] for t in B["top"]}
            for t in A["top"]:
                if key(t) in pb:
                    e = abs(t[2] - pb[key(t)])
                    ent_sum += e
                    ent_n += 1
                    if math.exp(t[2]) >= a.p_min:
                        max_hi = max(max_hi, e)
                    else:
                        max_lo = max(max_lo, e)
            d = max([abs(t[2] - pb[key(t)]) for t in A["top"] if key(t) in pb] or [float("inf")])
            dlps.append(d)
            per[k]["max_dlp"] = max(per[k]["max_dlp"], d)
            kls.append(kl20(A, B))
            skls.append(kls[-1] + kl20(B, A))
    if len(shared) < a.min_prompts:
        bad.append("only %d shared prompts (need %d)" % (len(shared), a.min_prompts))
    res = {"mode": a.mode, "a": ma, "b": mb, "shared_prompts": shared, "rows": n, "identical_rows": ident,
           "first_difference": first_diff, "per_prompt": per, "problems": bad[:50], "problem_count": len(bad)}
    if n:
        s = sorted(dlps)
        res.update({"top1_agreement": top1 / n, "max_abs_dlp": s[-1], "mean_row_max_dlp": sum(s) / n,
                    "p95_row_max_dlp": s[min(n - 1, int(0.95 * n))], "kl20_mean": sum(kls) / n, "kl20_max": max(kls),
                    "kl20_sym_mean": sum(skls) / n, "kl20_sym_max": max(skls),
                    "mean_abs_dlp_entries": ent_sum / ent_n if ent_n else float("inf"), "shared_entries": ent_n,
                    "max_abs_dlp_p_ge_min": max_hi, "max_abs_dlp_p_lt_min": max_lo, "top1_changes": flips})
    if a.mode == "identical":
        ok = not bad and n > 0 and ident == n
        res["criteria"] = "all rows bit-identical"
    else:
        checks = {
            "top1_agreement >= %g" % a.min_top1: res["top1_agreement"] >= a.min_top1,
            "every top-1 change at flat margin <= %g" % a.flip_margin:
                all(f["flat_margin"] is not None and f["flat_margin"] <= a.flip_margin for f in flips),
            "mean |dlp| over shared top-20 entries <= %g" % a.mean_dlp: res["mean_abs_dlp_entries"] <= a.mean_dlp,
            "max |dlp| on entries with flat p >= %g <= %g" % (a.p_min, a.max_dlp_p): max_hi <= a.max_dlp_p,
            # gated on the symmetric KL: it bounds KL(flat||hier) and KL(hier||flat) alike, so it meets either reading
            "symmetric KL per row (top-20 + rest) max <= %g" % a.max_kl: res["kl20_sym_max"] <= a.max_kl,
        }
        res["checks"] = checks
        ok = not bad and n > 0 and all(checks.values())
        res["criteria"] = "; ".join(checks) + " (CHECKPOINT-5 section 3)"
    res["verdict"] = "PASS" if ok else "FAIL"
    print("%s %s: %d prompts, %d rows, identical %d, top-1 %s, max|dlp| %s, KL20 mean %s, first diff %s, problems %d"
          % (res["verdict"], a.mode, len(shared), n, ident, "%.4f" % res["top1_agreement"] if n else "-",
             "%.3g" % res["max_abs_dlp"] if n else "-", "%.3g" % res["kl20_mean"] if n else "-", first_diff, len(bad)))
    if a.mode == "ab" and n:
        print("  mean|dlp| entries %.4g (%d) | max|dlp| p>=%g %.4g | max|dlp| p<%g %.4g (no bar) | KL(flat||hier) row max %.3g, symmetric max %.3g | "
              "top-1 changes %d (flat margins %s)" % (res["mean_abs_dlp_entries"], ent_n, a.p_min, max_hi, a.p_min,
                                                      max_lo, res["kl20_max"], res["kl20_sym_max"], len(flips),
                                                      [round(f["flat_margin"], 5) for f in flips][:10]))
        for c, v in res["checks"].items():
            print("  %s %s" % ("ok  " if v else "MISS", c))
    for p in bad[:10]:
        print("  problem:", p)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
