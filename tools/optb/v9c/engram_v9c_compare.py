#!/usr/bin/env python3
"""engram_v9c_compare.py - verdicts for V9c parts 1-2, E2 and V9c-s, as ruled in auditor CHECKPOINT-6 section 2
(binding; it corrects the CHECKPOINT-4 bar before any GPU data). Needs an engram_v9c_dump (or an in-situ dump
prepared with `insitu`) plus an engram_v9c_ref.py run with modes exact and enginekv.

  check DUMP   per pass (prefill, decode; or insitu) and layer (1, 14); e = FP16 rows, w = dequantised FP8 wkv,
               kv_ref = float64 GEMM of the same rows, K = 6144, u = 2^-24, g = K*u / (1 - K*u),
               half16(x) = half an FP16 step at the reference value x:
     R   rows uploaded equal the table rows at DeepSeek's engram.py ids                              bit-exact
     E   FP16 embeddings equal ggml-order Q5_K -> FP32 -> FP16 of those rows                          bit-exact
     K   |kv - kv_ref| / (2*half16 + 2^-25*(1+g)*sum|e| + g*sum|e*w|), every key/value value          <= 1
     G   max |h_out - ref_enginekv| (DeepSeek's gate code run on the engine's own key/value)          <= 1e-3
     O   max |h_out - ref_exact| (float64 key/value; half an FP16 step at the largest values)        <= 0.0625
     T1  tripwire: values with |kv - kv_ref| > 2*(half16 + 2^-25*sum|e| + sqrt(K)*u*sum|e*w|)          0
     T2  tripwire: share of values with |kv - kv_ref| > half16                                        <= 5 %
     VERDICT  PASS: R, E, K, G, O pass and no tripwire trips.  FAIL: any of R, E, K, G, O fails.
              TRIPPED: R, E, K, G, O pass but a tripwire trips -> the result goes to the auditor; NOT a pass.
     informational: the CHECKPOINT-4 literal bar (max |h_out - ref_exact| <= 1e-3), mean errors, distance to
     ref_native (DeepSeek's own FP8 / BF16 path) and native to exact (CHECKPOINT-6 quotes 0.11 to 0.16 on mocks).
     Token provenance: the ids file, its sha256, the line, whether the dumped tokens are its first N ids, and
     the window name from ppl.json next to the ids file (E2: README.zh-CN.md (prose lines) @400).
  bits DUMP_A DUMP_B   cache test: same tokens and settings except ONECAT_ENGRAM_CACHE_BITS; every digest in
     meta.json identical, and every dumped file byte-identical when both are full dumps.        bit-identical
  insitu DIR   V9c-s: DIR = ONECAT_DSV41_ENGRAM_DUMP_DIR of a TP run (rank<R>/layer<LL>/...). Checks that all
     ranks hold the same bits in every file and the same tokens and positions (0..rows-1), then writes DIR/check
     (meta.json + insitu/layerLL/ = rank 0's files) for engram_v9c_ref.py run and `check`.  ranks bit-identical
Exit codes: 0 PASS, 1 FAIL, 2 input error, 3 TRIPPED (check only). Writes DUMP/verdict.json,
DUMP_B/bits_vs_<A>.json or DIR/ranks.json.

usage: python -I engram_v9c_compare.py check DUMP
       python -I engram_v9c_compare.py bits DUMP_A DUMP_B
       python -I engram_v9c_compare.py insitu DIR [--ids FILE --line L]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import shutil
import sys

import numpy as np

LAYERS = (1, 14)
HC, DIM = 4, 5120
KIN = 24 * 256          # wkv input width (24 heads x 256)
U = 2.0 ** -24
G_BAR = 1e-3            # gate
O_CEIL = 0.0625         # output vs float64
T2_SHARE = 0.05         # tripwire 2
CP4_BAR = 1e-3          # CHECKPOINT-4 literal bar, informational
FILES = ("raw.u8", "emb.f16", "kv.f16", "h_in.f32", "h_out.f32")


def ulp16(x: np.ndarray) -> np.ndarray:
    """FP16 step at |x| (subnormal spacing 2^-24 below 2^-14)."""
    ax = np.abs(x)
    e = np.floor(np.log2(np.maximum(ax, 2.0 ** -14)))
    return np.ldexp(1.0, (e - 10).astype(np.int64))


def provenance(meta: dict, n: int) -> dict:
    """Where the dumped tokens come from, checked against the ids file."""
    p = {"ids_file": meta.get("ids_file"), "line": meta.get("line")}
    f = pathlib.Path(meta["ids_file"]) if meta.get("ids_file") else None
    if f is None or not f.exists():
        p["checked"] = False
        return p
    data = f.read_bytes()
    lines = [l for l in data.decode().splitlines() if l.strip()]
    ids = [int(t) for t in lines[int(meta.get("line", 0))].replace(",", " ").split()]
    p.update(sha256=hashlib.sha256(data).hexdigest(), line_ids=len(ids), checked=True,
             first_n_of_line=ids[:n] == list(meta["tokens"]))
    pj = f.parent / "ppl.json"
    if pj.exists():
        win = json.loads(pj.read_text())[int(meta.get("line", 0))]
        p["window"] = "%s @%s" % (win.get("source"), win.get("token_offset"))
    return p


def check(dump: pathlib.Path) -> int:
    meta = json.loads((dump / "meta.json").read_text())
    ref = json.loads((dump / "ref.json").read_text())
    N = len(meta["tokens"])
    g = KIN * U / (1 - KIN * U)
    rows = []
    for pname in meta["passes"]:
        for layer in LAYERS:
            ld = dump / pname / ("layer%02d" % layer)
            rr = ref["passes"][pname]["%02d" % layer]
            rd = lambda n, t: np.fromfile(ld / n, t).astype(np.float64)  # noqa: E731
            h_in, h_out = rd("h_in.f32", np.float32), rd("h_out.f32", np.float32)
            ex, ek = rd("ref_exact.f32", np.float32), rd("ref_enginekv.f32", np.float32)
            kv_e, kv_r, kv_abs = rd("kv.f16", np.float16), rd("ref_kv.f64", np.float64), rd("ref_kvabs.f64", np.float64)
            emb = rd("emb.f16", np.float16)
            if not (h_in.size == h_out.size == ex.size == ek.size == N * HC * DIM) or \
                    not (kv_e.size == kv_r.size == kv_abs.size == N * (HC + 1) * DIM) or emb.size != N * KIN:
                print("input error: %s sizes h %d %d %d %d kv %d %d %d emb %d" % (
                    ld, h_in.size, h_out.size, ex.size, ek.size, kv_e.size, kv_r.size, kv_abs.size, emb.size))
                return 2
            err, gerr, delta = np.abs(h_out - ex), np.abs(h_out - ek), np.abs(ex - h_in)
            sum_e = np.abs(emb).reshape(N, KIN).sum(1)[:, None]
            kv_err = np.abs(kv_e - kv_r).reshape(N, -1)
            half = 0.5 * ulp16(kv_r).reshape(N, -1)
            sabs = kv_abs.reshape(N, -1)
            k_bound = 2 * half + 2.0 ** -25 * (1 + g) * sum_e + g * sabs
            t1_lim = 2 * (half + 2.0 ** -25 * sum_e + math.sqrt(KIN) * U * sabs)
            k_ratio = kv_err / k_bound
            t1_ratio = kv_err / t1_lim
            t1_n = int((kv_err > t1_lim).sum())
            t2_share = float((kv_err > half).mean())
            r = {
                "pass": pname, "layer": layer,
                "R_rows_mismatch": rr["rows_mismatch"], "R_rows": rr["rows"], "R": rr["rows_mismatch"] == 0,
                "E_emb_mismatch": rr["emb_mismatch"], "E_values": rr["emb_values"], "E": rr["emb_mismatch"] == 0,
                "K_max_ratio": float(k_ratio.max()), "K_values_over": int((k_ratio > 1).sum()),
                "K": bool(k_ratio.max() <= 1.0),
                "G_max_abs_err": float(gerr.max()), "G_mean_abs_err": float(gerr.mean()), "G": bool(gerr.max() <= G_BAR),
                "O_max_abs_err": float(err.max()), "O_mean_abs_err": float(err.mean()),
                "O_argmax_token": int(err.argmax() // (HC * DIM)), "O": bool(err.max() <= O_CEIL),
                "T1_values_over": t1_n, "T1_max_ratio": float(t1_ratio.max()), "T1_tripped": t1_n > 0,
                "T2_share_over_half_step": t2_share, "T2_tripped": t2_share > T2_SHARE,
                "kv_values": int(kv_err.size), "kv_max_abs_err": float(kv_err.max()),
                "kv_max_abs_ref": float(np.abs(kv_r).max()), "max_abs_gate_value": float(delta.max()),
                "info_cp4_literal_1e-3": bool(err.max() <= CP4_BAR),
            }
            nat = ld / "ref_native.f32"
            if nat.exists():
                na = np.fromfile(nat, np.float32).astype(np.float64)
                r["info_engine_vs_native_max_abs"] = float(np.abs(h_out - na).max())
                r["info_native_vs_exact_max_abs"] = float(np.abs(na - ex).max())
            r["bars_pass"] = r["R"] and r["E"] and r["K"] and r["G"] and r["O"]
            r["tripped"] = r["T1_tripped"] or r["T2_tripped"]
            rows.append(r)
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    print("%-8s %5s  %-11s %-14s %-12s %-16s %-16s %-17s %-18s" % (
        "pass", "layer", "R rows bad", "E emb bad", "K max ratio", "G max|err|", "O max|err|", "T1 over (max)",
        "T2 share > 1/2"))
    for r in rows:
        print("%-8s %5d  %-11s %-14s %-12s %-16s %-16s %-17s %-18s" % (
            r["pass"], r["layer"], "%d/%d" % (r["R_rows_mismatch"], r["R_rows"]),
            "%d/%d" % (r["E_emb_mismatch"], r["E_values"]), "%.3f %s" % (r["K_max_ratio"], pf(r["K"])),
            "%.3e %s" % (r["G_max_abs_err"], pf(r["G"])), "%.3e %s" % (r["O_max_abs_err"], pf(r["O"])),
            "%d (%.2f)%s" % (r["T1_values_over"], r["T1_max_ratio"], " TRIP" if r["T1_tripped"] else ""),
            "%.3f%%%s" % (100 * r["T2_share_over_half_step"], " TRIP" if r["T2_tripped"] else "")))
        print("         info: CHECKPOINT-4 literal bar 1e-3: %s (O %.3e); O mean %.3e; max|gate*value| %.3e; "
              "kv max|err| %.3e (max|kv| %.3e)%s" % (
                  pf(r["info_cp4_literal_1e-3"]), r["O_max_abs_err"], r["O_mean_abs_err"],
                  r["max_abs_gate_value"], r["kv_max_abs_err"], r["kv_max_abs_ref"],
                  "; engine vs DeepSeek-native %.3e, native vs exact %.3e" % (
                      r["info_engine_vs_native_max_abs"], r["info_native_vs_exact_max_abs"])
                  if "info_engine_vs_native_max_abs" in r else ""))
    bars = all(r["bars_pass"] for r in rows)
    tripped = any(r["tripped"] for r in rows)
    verdict = "FAIL" if not bars else ("TRIPPED" if tripped else "PASS")
    prov = provenance(meta, N)
    print("tokens: %d from %s line %s%s%s" % (
        N, prov.get("ids_file"), prov.get("line"),
        (", sha256 %s, first %d of %d ids on that line: %s" % (
            prov["sha256"], N, prov["line_ids"], prov["first_n_of_line"])) if prov.get("checked") else "",
        (", window %s" % prov["window"]) if prov.get("window") else ""))
    v = {"dump": str(dump), "tokens": N, "token_provenance": prov,
         "bars": {"R": "bit-exact", "E": "bit-exact", "K": "ratio <= 1", "G": G_BAR, "O": O_CEIL,
                  "T1": "0 values", "T2": T2_SHARE, "ruling": "auditor CHECKPOINT-6 section 2"},
         "rows": rows, "ref_rev": ref.get("ref_rev"), "git_blobs": ref.get("git_blobs"),
         "info_cp4_literal_1e-3": pf(all(r["info_cp4_literal_1e-3"] for r in rows)), "VERDICT": verdict}
    (dump / "verdict.json").write_text(json.dumps(v, indent=1))
    print("info: CHECKPOINT-4 literal bar (output <= 1e-3 from float64): %s (superseded by CHECKPOINT-6)"
          % v["info_cp4_literal_1e-3"])
    print("VERDICT %s (CHECKPOINT-6: R, E bit-exact; K <= 1; G <= %g; O <= %g; tripwires T1 = 0, T2 <= %g%%)%s (%s)"
          % (verdict, G_BAR, O_CEIL, 100 * T2_SHARE,
             " -> tripwire tripped: report to the auditor, not a pass" if verdict == "TRIPPED" else "",
             dump / "verdict.json"))
    return {"PASS": 0, "FAIL": 1, "TRIPPED": 3}[verdict]


def bits(a: pathlib.Path, b: pathlib.Path) -> int:
    ma, mb = (json.loads((d / "meta.json").read_text()) for d in (a, b))
    same_in = {k: ma.get(k) == mb.get(k) for k in ("tokens", "tp", "qpn8", "codec", "h_sigma", "workspace_mib")}
    diffs, files = [], 0
    for pname, pa in ma["passes"].items():
        pb = mb["passes"].get(pname)
        if pb is None or pa["steps"] != pb["steps"]:
            diffs.append("%s: steps differ or pass missing" % pname)
            continue
        for lay, da in pa["layers"].items():
            for stream, dg in da.items():
                if dg != pb["layers"][lay][stream]:
                    diffs.append("%s layer %s %s: digest %s vs %s" % (pname, lay, stream, dg, pb["layers"][lay][stream]))
            for f in sorted((a / pname / ("layer%s" % lay)).glob("*")):
                g = b / pname / ("layer%s" % lay) / f.name
                if f.name.startswith("ref_") or not g.exists():
                    continue
                files += 1
                if f.read_bytes() != g.read_bytes():
                    diffs.append("%s layer %s %s: bytes differ" % (pname, lay, f.name))
    ok = all(same_in.values()) and not diffs
    name = a.parent.name if a.name == "dump" else a.name
    v = {"a": str(a), "b": str(b), "cache_bits": [ma.get("cache_bits_env"), mb.get("cache_bits_env")],
         "tokens": len(ma["tokens"]), "same_inputs": same_in, "files_compared": files, "differences": diffs,
         "VERDICT": "PASS" if ok else "FAIL"}
    out = b / ("bits_vs_%s.json" % name)
    out.write_text(json.dumps(v, indent=1))
    print("cache bits %s vs %s, %d tokens, inputs same %s, %d files compared, %d differences -> %s (%s)" % (
        v["cache_bits"][0], v["cache_bits"][1], v["tokens"], all(same_in.values()), files, len(diffs), v["VERDICT"],
        out))
    for d in diffs[:20]:
        print("  ", d)
    return 0 if ok else 1


def insitu(d: pathlib.Path, ids: str | None, line: int) -> int:
    ranks = sorted(int(p.name[4:]) for p in d.glob("rank*") if p.name[4:].isdigit())
    if not ranks:
        print("input error: no rank*/ under %s" % d)
        return 2
    metas = {}
    for r in ranks:
        for layer in LAYERS:
            mp = d / ("rank%d" % r) / ("layer%02d" % layer) / "meta.json"
            if not mp.exists():
                print("input error: missing %s" % mp)
                return 2
            metas[r, layer] = json.loads(mp.read_text())
    m0 = metas[ranks[0], LAYERS[0]]
    tp = int(m0["tp"])
    problems = []
    if ranks != list(range(tp)):
        problems.append("ranks %s, expected 0..%d" % (ranks, tp - 1))
    for (r, layer), m in metas.items():
        for k in ("tokens", "positions", "rows", "num_tokens", "tp"):
            if m[k] != m0[k]:
                problems.append("rank %d layer %d: %s differs from rank %d layer %d" % (r, layer, k, ranks[0], LAYERS[0]))
    if m0["positions"] != list(range(m0["rows"])):
        problems.append("positions are not 0..rows-1")
    same = {}
    for layer in LAYERS:
        for f in FILES:
            b0 = (d / ("rank%d" % ranks[0]) / ("layer%02d" % layer) / f).read_bytes()
            diff = [r for r in ranks[1:] if (d / ("rank%d" % r) / ("layer%02d" % layer) / f).read_bytes() != b0]
            same["%02d/%s" % (layer, f)] = {"bytes": len(b0), "sha256": hashlib.sha256(b0).hexdigest()[:16],
                                           "ranks_differing": diff}
            if diff:
                problems.append("layer %d %s: ranks %s differ from rank %d" % (layer, f, diff, ranks[0]))
    out = d / "check"
    if out.exists():
        shutil.rmtree(out)
    meta = {"test": "engram_dump in situ (V9c-s), rank %d's files" % ranks[0], "tokens": m0["tokens"],
            "positions": m0["positions"], "tp": tp, "num_tokens": m0["num_tokens"], "codec": m0["codec"],
            "gather": {str(l): metas[ranks[0], l]["gather"] for l in LAYERS},
            "first_gate_span_rows": {str(l): metas[ranks[0], l]["first_gate_span_rows"] for l in LAYERS},
            "passes": {"insitu": {"steps": [[0, m0["num_tokens"]]], "layers": {"%02d" % l: {} for l in LAYERS}}}}
    if ids:
        meta["ids_file"], meta["line"] = ids, line
    for layer in LAYERS:
        ld = out / "insitu" / ("layer%02d" % layer)
        ld.mkdir(parents=True)
        for f in FILES:
            shutil.copyfile(d / ("rank%d" % ranks[0]) / ("layer%02d" % layer) / f, ld / f)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    prov = provenance(meta, len(meta["tokens"])) if ids else {}
    if ids and not prov.get("first_n_of_line"):
        problems.append("tokens are not the first %d ids of %s line %d" % (len(meta["tokens"]), ids, line))
    v = {"dir": str(d), "ranks": ranks, "tp": tp, "rows": m0["rows"], "num_tokens": m0["num_tokens"],
         "token_provenance": prov, "files": same, "problems": problems, "VERDICT": "FAIL" if problems else "PASS"}
    (d / "ranks.json").write_text(json.dumps(v, indent=1))
    print("in situ: %d ranks, %d rows of a %d-token step, %d files x %d ranks; %s" % (
        len(ranks), m0["rows"], m0["num_tokens"], len(same), len(ranks),
        "all ranks bit-identical" if not problems else "%d problems" % len(problems)))
    if prov:
        print("tokens: first %d of %s line %d: %s (sha256 %s)" % (
            len(meta["tokens"]), ids, line, prov.get("first_n_of_line"), prov.get("sha256")))
    for p in problems[:20]:
        print("  ", p)
    print("RANKS %s (%s); prepared %s for engram_v9c_ref.py run + check" % (v["VERDICT"], d / "ranks.json", out))
    return 0 if not problems else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("dump")
    b = sub.add_parser("bits")
    b.add_argument("a")
    b.add_argument("b")
    i = sub.add_parser("insitu")
    i.add_argument("dir")
    i.add_argument("--ids")
    i.add_argument("--line", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(check(pathlib.Path(a.dump)))
    if a.cmd == "bits":
        sys.exit(bits(pathlib.Path(a.a), pathlib.Path(a.b)))
    sys.exit(insitu(pathlib.Path(a.dir), a.ids, a.line))


if __name__ == "__main__":
    main()
