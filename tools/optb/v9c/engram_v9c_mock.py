#!/usr/bin/env python3
"""engram_v9c_mock.py - CPU mock of `engram_v9c_dump` for a dry run of engram_v9c_ref.py + engram_v9c_compare.py.

Writes a dump with the engine dump's layout (meta.json + <pass>/layer{01,14}/{raw.u8, emb.f16, kv.f16, h_in.f32,
h_out.f32}) from a NumPy emulation of the engine's numerics: rows at DeepSeek's ids from the real Q5_K table, FP16
rows (ggml order), wkv dequantised to FP16 and accumulated in FP32 (the M > 16 GEMM path), key/value rounded to FP16,
the FP32 gate exactly as written in v41_engram_gate_fp32_kernel. It is NOT the engine: it only shows that the tools
read the layout, apply the bars and catch faults. --fault injects one: row (a byte of one uploaded row), emb (one
FP16 bit), hash (token 0's ids shifted by one), rank (TP ranks 0 and 1 swapped in the gathered key/value), scale
(value x 1.05), hout (one h_out bit; for the bits A/B dry run).

usage: python -I engram_v9c_mock.py --ids FILE [--line L] [--ntok N] --ref-dir REF --ckpt CKPT --sidecar SIDE
                                     --out DIR [--fault none|row|emb|hash|rank|scale|hout] [--cache-bits-label B]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import types

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import engram_v9c_ref as R  # noqa: E402

HC, DIM, HEADS, TP, LC = 4, 5120, 24, 4, 6400


def gate_f32(h, kv16, qw, kw, eps=np.float32(1e-20)):
    """v41_engram_gate_fp32_kernel in FP32 (block sums in a different order than the GPU)."""
    H = np.float32(DIM)
    kv = kv16.astype(np.float32)
    out = h.copy()
    val = kv[:, 4 * DIM:]
    for s in range(HC):
        key = kv[:, s * DIM:(s + 1) * DIM]
        hs = h[:, s, :]
        w = (qw[s] * kw[s]).astype(np.float32)
        dot = (hs * w * key).sum(1, dtype=np.float32)
        hh = (hs * hs).sum(1, dtype=np.float32)
        kk = (key * key).sum(1, dtype=np.float32)
        rstd = (np.float32(1) / np.sqrt(hh / H + eps)) * (np.float32(1) / np.sqrt(kk / H + eps))
        scaled = (dot * rstd) * (np.float32(1) / np.sqrt(H))
        root = np.sqrt(np.maximum(np.abs(scaled), np.float32(1e-6)))
        g = (np.float32(1) / (np.float32(1) + np.exp(-np.copysign(root, scaled)))).astype(np.float32)
        out[:, s, :] = (hs + g[:, None] * val).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--line", type=int, default=0)
    ap.add_argument("--ntok", type=int, default=64)
    ap.add_argument("--ref-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fault", default="none", choices=["none", "row", "emb", "hash", "rank", "scale", "hout"])
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--tail", type=int, default=8)
    ap.add_argument("--cache-bits-label", default="")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer

    lines = [l for l in pathlib.Path(a.ids).read_text().splitlines() if l.strip()]
    toks = [int(t) for t in lines[a.line].replace(",", " ").split()][: a.ntok]
    N = len(toks)
    ref = pathlib.Path(a.ref_dir)
    R.check_ref_dir(ref)
    sys.path.insert(0, str(ref))
    R._stub_modules()
    import engram as eng  # DeepSeek's engram.py
    cfg = json.loads((ref / "config.json").read_text())
    args = types.SimpleNamespace(**cfg, max_batch_size=1, max_seq_len=max(8192, N + 8))
    layout = eng.EngramLayout.from_args(args)
    state = eng.NgramHashState(args, layout, AutoTokenizer.from_pretrained(a.ckpt))
    ids_all = state(torch.tensor([toks]), 0)[0].numpy()
    side = pathlib.Path(a.sidecar)
    small = R.load_small(side / "engram_small.safetensors")
    out = pathlib.Path(a.out)
    meta = {"test": "engram_v9c_mock (CPU, NOT the engine)", "fault": a.fault, "ids_file": a.ids, "line": a.line,
            "tokens": toks, "gpu": None, "tp": TP, "local_cols": LC, "qpn8": True, "workspace_mib": 160,
            "codec": "Q5K176", "row_bias": 0, "cache_bits_env": a.cache_bits_label, "h_sigma": 1.0, "dump": "full",
            "digest_alg": "sha256", "passes": {}}
    wcache = {}
    for pname in ("prefill", "decode"):
        pend = N if pname == "prefill" else max(N - a.tail, 1)
        steps, t = [], 0
        while t < pend:
            steps.append([t, min(t + a.chunk, pend)])
            t = steps[-1][1]
        steps += [[p, p + 1] for p in range(t, N)]
        meta["passes"][pname] = {"slot": len(meta["passes"]), "steps": steps, "layers": {}}
        for li, layer in enumerate(R.LAYERS):
            js = json.loads((side / ("engram-%02d.json" % layer)).read_text())
            ids = ids_all[:, li, :].copy()
            if a.fault == "hash":
                ids[0] = ids[1]
            raw = R.read_rows(js, ids.reshape(-1))
            emb16 = R.q5k_decode_f32(raw).astype(np.float16).reshape(N, HEADS * 256)
            if layer not in wcache:
                pre = "layers.%d.engram." % layer
                codes = small[pre + "wkv.weight"].view(np.uint8).reshape(5 * DIM, HEADS * 256)
                w = R.dequant_wkv(codes, small[pre + "wkv.scale"].view(np.uint8).reshape(5 * DIM // 32, -1))
                q = (small[pre + "q_weight"].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(HC, DIM)
                k = (small[pre + "k_weight"].view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(HC, DIM)
                wcache[layer] = (w.astype(np.float16).astype(np.float32), q, k)
            w16, qw, kw = wcache[layer]
            kv16 = (emb16.astype(np.float32) @ w16.T).astype(np.float16)
            if a.fault == "rank":
                kv16[:, :LC], kv16[:, LC:2 * LC] = kv16[:, LC:2 * LC].copy(), kv16[:, :LC].copy()
            if a.fault == "scale":
                kv16[:, 4 * DIM:] = (kv16[:, 4 * DIM:].astype(np.float32) * 1.05).astype(np.float16)
            rng = np.random.default_rng(1000 + layer)
            h = rng.standard_normal((N, HC, DIM), dtype=np.float32)
            h_out = gate_f32(h, kv16, qw, kw)
            if a.fault == "row":
                raw[5, 100] ^= 0x10
            if a.fault == "emb":
                emb16.view(np.uint16)[3, 7] ^= 1
            if a.fault == "hout":
                h_out.view(np.uint32)[2, 1, 9] ^= 1
            ld = out / pname / ("layer%02d" % layer)
            ld.mkdir(parents=True, exist_ok=True)
            streams = {"raw.u8": raw.tobytes(), "emb.f16": emb16.tobytes(), "kv.f16": kv16.tobytes(),
                       "h_in.f32": h.tobytes(), "h_out.f32": h_out.tobytes()}
            for nm, b in streams.items():
                (ld / nm).write_bytes(b)
            meta["passes"][pname]["layers"]["%02d" % layer] = {nm: hashlib.sha256(b).hexdigest()[:16]
                                                               for nm, b in streams.items()}
        print("mock pass %s: %d steps, %d tokens, fault %s" % (pname, len(steps), N, a.fault), flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print("wrote", out / "meta.json")


if __name__ == "__main__":
    main()
