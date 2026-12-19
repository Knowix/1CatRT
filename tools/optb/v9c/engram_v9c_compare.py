#!/usr/bin/env python3
"""engram_v9c_compare.py - verdicts for V9c (CHECKPOINT-4) and E2 (CHECKPOINT-5) from an engram_v9c_dump +
engram_v9c_ref.py run (modes exact and enginekv required). Bars are fixed here, before any GPU data:

  check DUMP   per pass (prefill, decode) and layer (1, 14):
     R  rows      every uploaded row equals the table row at DeepSeek's engram.py ids           bit-exact
     E  emb       the engine's FP16 rows equal ggml-order Q5_K -> FP32 -> FP16 of those rows      bit-exact
     O  output    max |h_out(engine) - ref_exact| over all tokens x 4 copies x 5120             <= 1e-3
                  (the auditor's bar, literally: ["Engram output of layers 1 and 14 ... against DeepSeek's
                  inference/engram.py with the same rows; bar 1e-3"]; ref_exact keeps key/value in float64)
     split check, added by the engram agent because the engine stores key/value in FP16 by design (gemm_fp8 writes
     FP16; |value| reaches ~190 where an FP16 half-ulp is 0.06, so O also measures that storage rounding):
     K  key/value every kv.f16 value within the worst-case error bound of "FP8 wkv dequantised to FP16, FP16 rows,
                  FP32 accumulation in any order, FP16 output" around the float64 GEMM kv_ref of the same rows:
                  |kv - kv_ref| <= ulp16(kv_ref) + 2^-25*(1+g)*sum|e| + g*sum|e*w|,  g = K*2^-24/(1-K*2^-24),
                  K = 6144 (1 ulp: output rounding incl. a binade step; 2^-25: weights that fall into FP16
                  subnormals, which E8M0 scales down to 2^-19 produce; g: Higham's FP32 summation bound)
                                                                                    K_ratio = |err|/bound <= 1
     G  gate      max |h_out(engine) - ref_enginekv| (model.py's Engram forward on the engine's own key/value)
                                                                                                 <= 1e-3
     informational: mean abs error, max |gate*value|, distance to ref_native (DeepSeek's FP8-activation path).
  VERDICT_auditor = R, E, O all pass;  VERDICT_split = R, E, K, G all pass. Both are always printed and stored;
  --verdict {auditor,split} picks the one behind the exit code (default auditor).
  bits DUMP_A DUMP_B   ["prompt 19 with ONECAT_ENGRAM_CACHE_BITS=10 against 24 ... bit-identical"]:
     same tokens and settings except the cache size; every digest in meta.json identical, and every dumped file
     byte-identical when both are full dumps.                                                    bit-identical
Writes DUMP/verdict.json (check) or DUMP_B/bits_vs_<A>.json (bits); exit 0 = PASS, 1 = FAIL, 2 = input error.

usage: python -I engram_v9c_compare.py check DUMP [--bar 1e-3] [--verdict auditor|split]
       python -I engram_v9c_compare.py bits DUMP_A DUMP_B
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

LAYERS = (1, 14)
HC, DIM = 4, 5120
KIN = 24 * 256  # wkv input width (24 heads x 256)
BAR = 1e-3


def ulp16(x: np.ndarray) -> np.ndarray:
    """FP16 ulp at |x| (subnormal spacing 2^-24 below 2^-14)."""
    ax = np.abs(x)
    e = np.floor(np.log2(np.maximum(ax, 2.0 ** -14)))
    return np.ldexp(1.0, (e - 10).astype(np.int64))


def check(dump: pathlib.Path, bar: float, verdict: str) -> int:
    meta = json.loads((dump / "meta.json").read_text())
    ref = json.loads((dump / "ref.json").read_text())
    N = len(meta["tokens"])
    rows = []
    for pname in meta["passes"]:
        for layer in LAYERS:
            ld = dump / pname / ("layer%02d" % layer)
            rr = ref["passes"][pname]["%02d" % layer]
            h_in = np.fromfile(ld / "h_in.f32", np.float32).astype(np.float64)
            h_out = np.fromfile(ld / "h_out.f32", np.float32).astype(np.float64)
            ex = np.fromfile(ld / "ref_exact.f32", np.float32).astype(np.float64)
            ek = np.fromfile(ld / "ref_enginekv.f32", np.float32).astype(np.float64)
            kv_e = np.fromfile(ld / "kv.f16", np.float16).astype(np.float64)
            kv_r = np.fromfile(ld / "ref_kv.f64", np.float64)
            kv_abs = np.fromfile(ld / "ref_kvabs.f64", np.float64)
            emb = np.fromfile(ld / "emb.f16", np.float16).astype(np.float64)
            if not (h_in.size == h_out.size == ex.size == ek.size == N * HC * DIM) or \
                    not (kv_e.size == kv_r.size == kv_abs.size == N * (HC + 1) * DIM) or emb.size != N * KIN:
                print("input error: %s sizes h %d %d %d %d kv %d %d" % (ld, h_in.size, h_out.size, ex.size, ek.size,
                                                                       kv_e.size, kv_r.size))
                return 2
            err = np.abs(h_out - ex)
            gerr = np.abs(h_out - ek)
            delta = np.abs(ex - h_in)
            kv_err = np.abs(kv_e - kv_r)
            kv_ulps = kv_err / ulp16(kv_r)
            g = KIN * 2.0 ** -24 / (1 - KIN * 2.0 ** -24)
            sum_e = np.abs(emb).reshape(N, KIN).sum(1)[:, None]
            bound = ulp16(kv_r).reshape(N, -1) + 2.0 ** -25 * (1 + g) * sum_e + g * kv_abs.reshape(N, -1)
            kv_ratio = kv_err / bound.reshape(-1)
            r = {
                "pass": pname, "layer": layer,
                "R_rows_mismatch": rr["rows_mismatch"], "R_rows": rr["rows"], "R": rr["rows_mismatch"] == 0,
                "E_emb_mismatch": rr["emb_mismatch"], "E_values": rr["emb_values"], "E": rr["emb_mismatch"] == 0,
                "O_max_abs_err": float(err.max()), "O_bar": bar, "O": bool(err.max() <= bar),
                "O_argmax_token": int(err.argmax() // (HC * DIM)), "O_mean_abs_err": float(err.mean()),
                "K_max_ratio": float(kv_ratio.max()), "K_values_over_bound": int((kv_ratio > 1).sum()),
                "K_max_ulps": float(kv_ulps.max()), "K_values_over_half_ulp": int((kv_ulps > 0.5).sum()),
                "K_max_abs_err": float(kv_err.max()), "K_max_abs_ref": float(np.abs(kv_r).max()),
                "K": bool(kv_ratio.max() <= 1.0),
                "G_max_abs_err": float(gerr.max()), "G_mean_abs_err": float(gerr.mean()), "G": bool(gerr.max() <= bar),
                "max_abs_gate_value": float(delta.max()),
            }
            nat = ld / "ref_native.f32"
            if nat.exists():
                na = np.fromfile(nat, np.float32).astype(np.float64)
                r["info_engine_vs_native_max_abs"] = float(np.abs(h_out - na).max())
                r["info_native_vs_exact_max_abs"] = float(np.abs(na - ex).max())
            r["PASS_auditor"] = r["R"] and r["E"] and r["O"]
            r["PASS_split"] = r["R"] and r["E"] and r["K"] and r["G"]
            rows.append(r)
    pf = lambda b: "PASS" if b else "FAIL"  # noqa: E731
    print("%-8s %5s  %-11s %-14s %-20s %-16s %-20s %s" % ("pass", "layer", "R rows bad", "E emb bad",
                                                         "O max|err| vs exact", "K err/bound", "G max|err| eng-kv",
                                                         "auditor/split"))
    for r in rows:
        print("%-8s %5d  %-11s %-14s %-20s %-16s %-20s %s/%s" % (
            r["pass"], r["layer"], "%d/%d" % (r["R_rows_mismatch"], r["R_rows"]),
            "%d/%d" % (r["E_emb_mismatch"], r["E_values"]), "%.3e %s" % (r["O_max_abs_err"], pf(r["O"])),
            "%.3f %s" % (r["K_max_ratio"], pf(r["K"])), "%.3e %s" % (r["G_max_abs_err"], pf(r["G"])),
            pf(r["PASS_auditor"]), pf(r["PASS_split"])))
        print("         info: O mean %.3e, max|gate*value| %.3e, kv max|err| %.3e (max|kv| %.3e), kv max %.2f FP16 "
              "ulps, %d values > 0.5 ulp, %d over the bound%s"
              % (r["O_mean_abs_err"], r["max_abs_gate_value"], r["K_max_abs_err"], r["K_max_abs_ref"],
                 r["K_max_ulps"], r["K_values_over_half_ulp"], r["K_values_over_bound"],
                 ", engine vs DeepSeek-native %.3e, native vs exact %.3e" % (
                     r["info_engine_vs_native_max_abs"], r["info_native_vs_exact_max_abs"])
                 if "info_engine_vs_native_max_abs" in r else ""))
    va = all(r["PASS_auditor"] for r in rows)
    vs = all(r["PASS_split"] for r in rows)
    v = {"dump": str(dump), "tokens": N, "bar": bar, "rows": rows, "ref_rev": ref.get("ref_rev"),
         "git_blobs": ref.get("git_blobs"), "VERDICT_auditor": pf(va), "VERDICT_split": pf(vs),
         "exit_code_from": verdict}
    (dump / "verdict.json").write_text(json.dumps(v, indent=1))
    print("VERDICT_auditor %s (R, E, O <= %g vs float64 key/value)" % (pf(va), bar))
    print("VERDICT_split   %s (R, E, K within the FP16/FP32 bound, G <= %g on the engine's key/value)" % (pf(vs), bar))
    print("exit code from %s (%s)" % (verdict, dump / "verdict.json"))
    return 0 if (va if verdict == "auditor" else vs) else 1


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
    v = {"a": str(a), "b": str(b), "cache_bits": [ma.get("cache_bits_env"), mb.get("cache_bits_env")],
         "same_inputs": same_in, "files_compared": files, "differences": diffs, "VERDICT": "PASS" if ok else "FAIL"}
    out = b / ("bits_vs_%s.json" % a.name)
    out.write_text(json.dumps(v, indent=1))
    print("cache bits %s vs %s, inputs same %s, %d files compared, %d differences -> %s (%s)" % (
        v["cache_bits"][0], v["cache_bits"][1], all(same_in.values()), files, len(diffs), v["VERDICT"], out))
    for d in diffs[:20]:
        print("  ", d)
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check")
    c.add_argument("dump")
    c.add_argument("--bar", type=float, default=BAR)
    c.add_argument("--verdict", choices=("auditor", "split"), default="auditor")
    b = sub.add_parser("bits")
    b.add_argument("a")
    b.add_argument("b")
    a = ap.parse_args()
    if a.cmd == "check":
        sys.exit(check(pathlib.Path(a.dump), a.bar, a.verdict))
    sys.exit(bits(pathlib.Path(a.a), pathlib.Path(a.b)))


if __name__ == "__main__":
    main()
