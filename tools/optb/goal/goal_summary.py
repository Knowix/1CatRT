#!/usr/bin/env python3
"""goal_summary.py [--ledger PATH] [--all]: the W11 best-so-far table from the goal ledger (one JSON line per run).

Prints markdown:
  1. best so far per speed metric (higher tok/s, lower TTFT), counting only runs with rc 0, not refused, no speed
     flag about request errors, and whose config+commit has no quality line with a FAIL verdict: first from plan
     "final" runs only (the numbers for the user), then over every plan (quick checks, ingests);
  2. the latest speed row and the latest quality row per config+commit;
  3. control-candidate-control verdicts.
Every number is read from the ledger; the run directory of each row is printed so it can be checked.
"""
import argparse
import json
import os
import pathlib

DEF = os.path.expanduser("~/ai-lab/bench/2026-12-18-optb/goal/ledger.jsonl")
COLS = ["decode_c1@512", "decode_c1@4K", "decode_c1@16K", "decode_c1@64K", "prefill@2K", "prefill@16K",
        "prefill@64K", "ttft_cold@2K", "ttft_warm@2K"]


def mlen(k):
    t = k.split("@")[1]
    return int(t[:-1]) * 1024 if t.endswith("K") else int(t)


def f(x, d=2):
    return "-" if x is None else ("%." + str(d) + "f") % x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=DEF)
    ap.add_argument("--all", action="store_true", help="also list every run line")
    a = ap.parse_args()
    L = [json.loads(x) for x in open(a.ledger) if x.strip()]
    runs = [x for x in L if x.get("suite") in ("speed", "quality", "both")]
    ccc = [x for x in L if x.get("suite") == "ccc"]
    key = lambda x: (x.get("config"), (x.get("commit") or "")[:12])          # noqa: E731
    failed = {key(x) for x in runs if x.get("quality") and str(x.get("verdict") or "").startswith("FAIL")}
    ok = [x for x in runs if x.get("rc") == 0 and not x.get("refused") and key(x) not in failed and
          not any("request error" in fl for fl in x.get("speed_flags") or [])]
    print("# W11 goal ledger summary (%s, %d lines: %d runs, %d CCC)\n" % (a.ledger, len(L), len(runs), len(ccc)))
    def best_table(rows, title):
        print(title + "\n")
        names = sorted({k for x in rows for k in (x.get("metrics") or {})}, key=lambda k: (k.split("@")[0], mlen(k)))
        if not names:
            print("(no speed rows yet)\n")
            return
        print("| metric | best (median) | n | config | commit | plan | quality verdict | run |")
        print("|---|---:|---:|---|---|---|---|---|")
        for k in names:
            have = [x for x in rows if k in (x.get("metrics") or {})]
            lower = k.startswith("ttft")
            b = (min if lower else max)(have, key=lambda x: x["metrics"][k]["median"])
            qv = [y.get("verdict") for y in runs if key(y) == key(b) and y.get("quality")]
            print("| %s | %s%s | %d | %s | %s | %s | %s | %s |" % (
                k, f(b["metrics"][k]["median"], 3), " s" if lower else " tok/s", b["metrics"][k]["n"], b["config"],
                (b.get("commit") or "-")[:9], b.get("plan"), qv[-1] if qv else "no quality row", b["logs"]["run_dir"]))
        print()

    best_table([x for x in ok if x.get("plan") == "final"],
               "## FINAL best so far (plan \"final\" only: the numbers for the user; rc 0, not refused, no quality "
               "FAIL for the same config+commit)")
    best_table(ok, "## Best so far, all plans (quick checks and ingests included; not for the user)")
    print("## Latest speed row per config + commit (latest with rc 0 when there is one)\n")
    sp = {}
    for x in runs:              # the latest rc-0 row; a config with only failed rows shows its latest failed row
        if x.get("metrics") and (x.get("rc") == 0 or (key(x) in sp and sp[key(x)].get("rc") != 0) or key(x) not in sp):
            sp[key(x)] = x
    cols = [c for c in COLS if any(c in (x.get("metrics") or {}) for x in sp.values())]
    cols += sorted({k for x in sp.values() for k in x["metrics"] if k not in cols}, key=lambda k: (k.split("@")[0],
                                                                                                    mlen(k)))
    if sp:
        print("| config | commit | plan | rc | " + " | ".join(cols) + " | flags | run |")
        print("|---|---|---|---:|" + "---:|" * len(cols) + "---|---|")
        for x in sp.values():
            print("| %s | %s | %s | %s | %s | %d | %s |" % (
                x["config"], (x.get("commit") or "-")[:9], x.get("plan"), x.get("rc"),
                " | ".join(f((x["metrics"].get(c) or {}).get("median"), 2) for c in cols),
                len(x.get("speed_flags") or []), x["logs"]["run_dir"]))
        print()
    else:
        print("(none)\n")
    print("## Latest quality row per config + commit\n")
    qu = {}
    for x in runs:
        if x.get("quality"):
            qu[key(x)] = x
    if qu:
        print("| config | commit | capped PPL | top-20 | needle 6K | long needle | sanity | problem rows | KL mean | "
              "KL p95 | top-1 | PPL delta | greedy identical | verdict | run |")
        print("|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
        for x in qu.values():
            q = x["quality"]
            p = q.get("ppl") or {}
            v = q.get("vs_ref") or {}
            s = q.get("sanity")
            g = v.get("greedy_identical_prompts")
            print("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                x["config"], (x.get("commit") or "-")[:9], f(p.get("capped_ppl_all"), 3),
                f(p.get("target_in_top20_all"), 3), q.get("needle6k_found"), q.get("needle_long_found"),
                "%d/%d" % (s["ok"], s["n"]) if s else "-", q.get("problem_rows"), f(v.get("kl_mean"), 5),
                f(v.get("kl_p95"), 5), f(v.get("top1"), 4), f(v.get("ppl_delta"), 4),
                "%d/%d" % tuple(g) if g else "-", x.get("verdict"), x["logs"]["run_dir"]))
        print()
    else:
        print("(none)\n")
    if ccc:
        print("## Control - candidate - control\n")
        print("| group | candidate | control | verdict | metrics (delta vs control mean, drift) |")
        print("|---|---|---|---|---|")
        for x in ccc:
            cm = x.get("comparison") or {}
            det = "; ".join("%s %+.1f%% (drift %.1f%%) %s" % (k, 100 * v["delta"], 100 * v["control_drift"],
                                                              v["result"]) for k, v in cm.items())
            print("| %s | %s | %s | %s | %s |" % (x.get("ccc_group"), x.get("config"), x.get("control"),
                                                 x.get("verdict"), det or "-"))
        print()
    if a.all:
        print("## Every run line\n")
        for x in L:
            print("- %s %s %s %s rc %s %s %s" % (x.get("ts"), x.get("suite"), x.get("config"),
                                               (x.get("commit") or "-")[:9], x.get("rc"), x.get("refused") or "",
                                               (x.get("logs") or {}).get("run_dir", "")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
