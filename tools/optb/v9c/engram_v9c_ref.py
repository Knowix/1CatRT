#!/usr/bin/env python3
"""engram_v9c_ref.py - CPU reference for the V9c / E2 Engram checks (auditor CHECKPOINT-4 V9c, CHECKPOINT-5 E2).

Reads a dump of `engram_v9c_dump` (crates/onecat-models/src/deepseek_v41/engram_v9c_check.rs, or the CPU mock
engram_v9c_mock.py) and computes, per pass and layer (1, 14):
  1. row ids with DeepSeek's own inference/engram.py (`NgramHashState`, run unmodified) for the dumped tokens;
  2. those rows read from the table named by the sidecar's engram-XX.json (the same Q5_K table the engine reads),
     compared byte for byte with the engine's uploaded rows (raw.u8): checks hashing, history, table reads and cache;
  3. the rows decoded exactly as the engine does (Q5_K -> FP32 in ggml's order -> FP16; the decoder is first checked
     bit for bit against ggml on q5k_fixture.bin), compared bit for bit with the engine's emb.f16;
  4. the Engram output with DeepSeek's inference/model.py `Engram` module (its forward runs unmodified) on the
     engine's input h_in, with the embedding lookup fed those same FP16 rows and engram.wkv / q_weight / k_weight
     from engram_small.safetensors. model.py's `linear()` calls kernel.py's act_quant + fp8_gemm (GPU / TileLang);
     two CPU stand-ins are used:
       exact   (the auditor's bar): no activation quantisation, wkv applied in float64 to the FP16 rows
               -> ref_exact.f32, plus the float64 key/value ref_kv.f64 and sum|emb*w| ref_kvabs.f64;
       enginekv  (gate check): fp8_gemm returns the engine's own key/value (kv.f16, widened exactly), so only the
               gate and residual update of model.py remain -> ref_enginekv.f32. The engine stores key/value in FP16
               (|value| reaches ~190, an FP16 half-ulp of 0.06 there), so `exact` alone mixes the GEMM's output
               rounding into the 1e-3 output bar;
       native  (information only): kernel.py's activation path emulated (rows cast to BF16 as ParallelEngramEmbedding
               does, act_quant with power-of-two UE8M0 scales per 32 values and E4M3 rounding, BF16 GEMM output)
               -> ref_native.f32. The engine feeds FP16 activations, so this mode is expected to differ by more.
model.py, engram.py, kernel.py and inference/config.json must be the pinned deepseek-ai/DeepSeek-V4.1-Flash-1214
revision (git blob ids below); `fetch` downloads them.

usage:
  python -I engram_v9c_ref.py fetch REF_DIR
  python -I engram_v9c_ref.py run --dump DUMP --ref-dir REF_DIR --ckpt CKPT_DIR --sidecar SIDECAR_DIR
                                  --q5k-fixture q5k_fixture.bin [--modes exact,enginekv,native]
  python -I engram_v9c_ref.py distinct --ids FILE [--line L] [--ntok N] --ref-dir REF_DIR --ckpt CKPT_DIR
                                  [--slots 1024]    (cache test: distinct rows per layer against the cache size)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import types
import urllib.request

import numpy as np

REV = "1589ebaad349c28fa53ee02584ff0b48c1728522"
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
PINNED = {  # git blob ids at REV (HF paths-info API, 2026-12-19)
    "model.py": "46cc8310bb64852f3c36c9cc5dd13d47acabf6ee",
    "engram.py": "a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7",
    "kernel.py": "6fa7bd5aafbe1bc62887080963cc9fdd838d89f5",
    "config.json": "7a915cc69e21abbc6d7fb939cef5d09c72aa0d24",
}
LAYERS = (1, 14)
HEADS = 24
Q5K = 176
HC = 4
DIM = 5120


def git_blob(path: pathlib.Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_ref_dir(ref: pathlib.Path) -> dict:
    blobs = {}
    for name, want in PINNED.items():
        got = git_blob(ref / name)
        if got != want:
            raise SystemExit("FAIL %s: git blob %s, pinned %s (rev %s)" % (name, got, want, REV))
        blobs[name] = got
    return blobs


def fetch(ref: pathlib.Path):
    ref.mkdir(parents=True, exist_ok=True)
    for name in PINNED:
        url = "https://huggingface.co/%s/resolve/%s/inference/%s" % (REPO, REV, name)
        with urllib.request.urlopen(url, timeout=120) as r:
            (ref / name).write_bytes(r.read())
    blobs = check_ref_dir(ref)
    (ref / "PINNED.json").write_text(json.dumps({"repo": REPO, "rev": REV, "git_blobs": blobs}, indent=1))
    print("fetched", REPO, "@", REV, "->", ref, blobs)


# ------------------------------------------------------------------------------------------------ Q5_K (ggml order)
def q5k_decode_f32(raw: np.ndarray) -> np.ndarray:
    """[R*176] uint8 -> [R, 256] float32, ggml dequantize_row_q5_K: v = (d*sc)*q - (dmin*m), each product exact in
    FP32 and one rounding for the subtraction (no FMA)."""
    raw = np.asarray(raw, np.uint8).reshape(-1, Q5K)
    R = raw.shape[0]
    d = raw[:, 0:2].copy().view(np.float16)[:, 0].astype(np.float32)
    dmin = raw[:, 2:4].copy().view(np.float16)[:, 0].astype(np.float32)
    q = raw[:, 4:16].astype(np.uint32)
    qh = raw[:, 16:48].astype(np.uint32)
    qs = raw[:, 48:176].astype(np.uint32)
    sc = np.empty((R, 8), np.uint32)
    mn = np.empty((R, 8), np.uint32)
    for j in range(8):
        if j < 4:
            sc[:, j] = q[:, j] & 63
            mn[:, j] = q[:, j + 4] & 63
        else:
            sc[:, j] = (q[:, j + 4] & 0xF) | ((q[:, j - 4] >> 6) << 4)
            mn[:, j] = (q[:, j + 4] >> 4) | ((q[:, j] >> 6) << 4)
    out = np.empty((R, 256), np.float32)
    for ib in range(8):
        ql = qs[:, 32 * (ib >> 1): 32 * (ib >> 1) + 32]
        nib = (ql & 0xF) if ib % 2 == 0 else (ql >> 4)
        qv = (nib + (((qh >> ib) & 1) << 4)).astype(np.float32)
        d1 = (d * sc[:, ib].astype(np.float32)).astype(np.float32)
        m1 = (dmin * mn[:, ib].astype(np.float32)).astype(np.float32)
        out[:, 32 * ib: 32 * ib + 32] = (d1[:, None] * qv).astype(np.float32) - m1[:, None]
    return out


def check_decoder(fixture: pathlib.Path) -> dict:
    fx = fixture.read_bytes()
    assert fx[:4] == b"Q5KF"
    n = int.from_bytes(fx[4:8], "little")
    rec = 8 + Q5K + 1024 + 512 + 1024
    a = np.frombuffer(fx, np.uint8, n * rec, 8).reshape(n, rec)
    got = q5k_decode_f32(a[:, 8:8 + Q5K].copy())
    g32 = a[:, 8 + Q5K: 8 + Q5K + 1024].copy().view(np.uint32)
    g16 = a[:, 8 + Q5K + 1024: 8 + Q5K + 1536].copy().view(np.uint16)
    d32 = int((got.view(np.uint32) != g32).sum())
    d16 = int((got.astype(np.float16).view(np.uint16) != g16).sum())
    print("decoder self-check on %s: %d rows, f32 vs ggml %d differing, f16 vs ggml %d differing" % (fixture, n, d32, d16))
    if d32 or d16:
        raise SystemExit("FAIL: the NumPy Q5_K decoder is not bit-exact to ggml")
    return {"rows": n, "f32_diff": d32, "f16_diff": d16}


# --------------------------------------------------------------------------------------- DeepSeek model.py, on CPU
MODE = {"m": "exact", "w": None, "codes": None, "kv": None}


def dequant_wkv(codes_u8: np.ndarray, scale_u8: np.ndarray, block: int = 32) -> np.ndarray:
    """FP8 E4M3 codes [N, K] x E8M0 block scales [N/32, K/32] -> float64 (exact)."""
    import torch
    w = torch.from_numpy(codes_u8.copy()).view(torch.float8_e4m3fn).float().double().numpy()
    s = np.ldexp(1.0, scale_u8.astype(np.int32) - 127)
    s = np.repeat(np.repeat(s, block, 0)[: w.shape[0]], block, 1)[:, : w.shape[1]]
    return w * s


def _stub_modules():
    import torch
    from torch import nn

    k = types.ModuleType("kernel")

    def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
        assert not inplace, "the Engram path only uses act_quant(x, ...) -> (y, s)"
        if MODE["m"] in ("exact", "enginekv"):
            return x.double(), torch.ones(*x.shape[:-1], x.shape[-1] // block_size, dtype=torch.float64)
        # kernel.py act_quant_kernel, round_scale (scale_fmt ue8m0): s = 2^ceil(log2(max(amax,1e-4) / 448)),
        # y = e4m3(clamp(x / s, -448, 448)), computed in FP32.
        xf = x.float().unflatten(-1, (-1, block_size))
        amax = xf.abs().amax(-1).clamp_min(1e-4)
        t = (amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)).contiguous()
        bits = t.view(torch.int32)
        e = ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)
        s = torch.ldexp(torch.ones_like(t), e)
        y = (xf / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).flatten(-2)
        return y, s

    def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
        w, codes = MODE["w"], MODE["codes"]
        bu = b.view(torch.uint8).numpy()
        assert w is not None and bu.shape == codes.shape and np.array_equal(bu[0], codes[0]) \
            and np.array_equal(bu[-1], codes[-1]), "fp8_gemm called with other weights than this layer's wkv"
        if MODE["m"] == "enginekv":
            kv = MODE["kv"]
            assert kv.shape == (*a.shape[:-1], w.shape[0])
            return kv
        A = a.double().unflatten(-1, (-1, block_size)) * a_s.double().unsqueeze(-1)
        A = A.flatten(-2).numpy()
        c = torch.from_numpy(A.reshape(-1, A.shape[-1]) @ w.T).reshape(*a.shape[:-1], w.shape[0])
        return c if MODE["m"] == "exact" else c.to(torch.bfloat16)

    def _unused(*_a, **_k):
        raise NotImplementedError("not on the Engram path")

    k.act_quant, k.fp8_gemm = act_quant, fp8_gemm
    for name in ("fp4_act_quant", "fp4_gemm", "hc_split_sinkhorn", "sparse_attn"):
        setattr(k, name, _unused)
    ip = types.ModuleType("image_processor")
    ip.IMAGE, ip.IMAGE_END, ip.IMAGE_NEW_LINE, ip.IMAGE_START = "<image>", "</image>", "<image_nl>", "<image_start>"
    vi = types.ModuleType("vision")

    class _Unused(nn.Module):
        def __init__(self, *a, **kw):
            super().__init__()

    vi.Aligner, vi.ViT = _Unused, _Unused
    sys.modules.update({"kernel": k, "image_processor": ip, "vision": vi})


class RowsEmbedding:
    """Stands in for model.ParallelEngramEmbedding: F.embedding over the rows read for this sequence only (the
    768M-row table does not fit), with the dtype the mode feeds (exact: the engine's FP16 values; native: BF16)."""

    def __new__(cls, num_embeddings, dim):
        import torch
        from torch import nn

        class _Rows(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_embeddings, self.dim = num_embeddings, dim
                self.ids = None
                self.vals = None

            def set_rows(self, ids: np.ndarray, vals: torch.Tensor):
                self.ids = np.asarray(ids, np.int64).reshape(-1)
                self.vals = vals

            def forward(self, indices):
                idx = indices.reshape(-1).numpy()
                assert np.array_equal(idx, self.ids), "hash ids differ from the rows given"
                return self.vals.reshape(*indices.shape, self.dim)

        return _Rows()


def load_model(ref: pathlib.Path):
    _stub_modules()
    sys.path.insert(0, str(ref))
    import model  # noqa: E402  DeepSeek's inference/model.py
    model.ParallelEngramEmbedding = RowsEmbedding
    return model


# ------------------------------------------------------------------------------------------------------- the run
def load_small(path) -> dict:
    """engram_small.safetensors -> raw NumPy views (1-byte dtypes as uint8, 2-byte as uint16, others as stored);
    safetensors.numpy cannot represent BF16 / FP8."""
    import torch
    from safetensors.torch import load_file
    out = {}
    for k, t in load_file(str(path)).items():
        if t.element_size() == 1:
            out[k] = t.view(torch.uint8).numpy()
        elif t.element_size() == 2:
            out[k] = t.view(torch.int16).numpy().view(np.uint16)
        else:
            out[k] = t.numpy()
    return out


def read_rows(js: dict, ids: np.ndarray) -> np.ndarray:
    assert js["codec"] == "q5_k" and js["row_bytes"] == Q5K
    fd = os.open(js["file"], os.O_RDONLY)
    try:
        out = np.empty((len(ids), Q5K), np.uint8)
        for i, rid in enumerate(ids.tolist()):
            b = os.pread(fd, Q5K, js["offset"] + rid * Q5K)
            assert len(b) == Q5K
            out[i] = np.frombuffer(b, np.uint8)
        return out
    finally:
        os.close(fd)


def run(a):
    import torch
    from transformers import AutoTokenizer

    torch.set_grad_enabled(False)
    dump, ref, side = pathlib.Path(a.dump), pathlib.Path(a.ref_dir), pathlib.Path(a.sidecar)
    blobs = check_ref_dir(ref)
    dec = check_decoder(pathlib.Path(a.q5k_fixture))
    meta = json.loads((dump / "meta.json").read_text())
    tokens = np.array(meta["tokens"], np.int64)
    N = len(tokens)
    cfg = json.loads((ref / "config.json").read_text())
    args = types.SimpleNamespace(**cfg, max_batch_size=1, max_seq_len=max(8192, N + 8))
    model = load_model(ref)
    eng = sys.modules["engram"]
    layout = eng.EngramLayout.from_args(args)
    state = eng.NgramHashState(args, layout, AutoTokenizer.from_pretrained(a.ckpt))
    ids_all = state(torch.tensor(tokens[None]), 0)[0].numpy()          # [N, 2, 24], DeepSeek's row ids
    small = load_small(side / "engram_small.safetensors")
    modes = a.modes.split(",")
    report = {"ref_rev": REV, "git_blobs": blobs, "decoder_check": dec, "tokens": int(N), "modes": modes,
              "passes": {}}
    for pass_name in meta["passes"]:
        pdir = dump / pass_name
        report["passes"][pass_name] = {}
        for li, layer in enumerate(LAYERS):
            ldir = pdir / ("layer%02d" % layer)
            js = json.loads((side / ("engram-%02d.json" % layer)).read_text())
            ids = ids_all[:, li, :].reshape(-1)
            rows = read_rows(js, ids)
            eng_raw = np.fromfile(ldir / "raw.u8", np.uint8).reshape(-1, Q5K)
            row_bad = np.nonzero((eng_raw != rows).any(1))[0]
            f16 = q5k_decode_f32(rows).astype(np.float16)                 # the engine's emb values
            eng_emb = np.fromfile(ldir / "emb.f16", np.uint16).reshape(-1, 256)
            emb_bad = int((eng_emb != f16.view(np.uint16)).sum())
            h_in = np.fromfile(ldir / "h_in.f32", np.float32).reshape(1, N, HC, DIM)

            m = model.Engram(args, layer, layout)
            pre = "layers.%d.engram." % layer
            m.wkv.weight.data = torch.from_numpy(small[pre + "wkv.weight"].view(np.uint8).copy()).view(
                torch.float8_e4m3fn).reshape(m.wkv.weight.shape)
            m.wkv.scale.data = torch.from_numpy(small[pre + "wkv.scale"].view(np.uint8).copy()).view(
                torch.float8_e8m0fnu).reshape(m.wkv.scale.shape)
            for nm in ("q_weight", "k_weight"):
                bf = small[pre + nm].view(np.uint16).astype(np.uint32) << 16
                getattr(m, nm).data = torch.from_numpy(bf.view(np.float32).reshape(HC, DIM).copy())
            hash_ids = torch.from_numpy(ids_all[None, :, li, :].copy())
            codes = small[pre + "wkv.weight"].view(np.uint8).reshape(m.wkv.weight.shape)
            w = dequant_wkv(codes, small[pre + "wkv.scale"].view(np.uint8).reshape(m.wkv.scale.shape))
            eng_kv = np.fromfile(ldir / "kv.f16", np.float16).astype(np.float64).reshape(1, N, -1)
            MODE.update(w=w, codes=codes, kv=torch.from_numpy(eng_kv))
            res = {"rows": int(len(ids)), "rows_mismatch": int(len(row_bad)),
                   "first_bad_rows": [int(x) for x in row_bad[:8]], "emb_values": int(f16.size),
                   "emb_mismatch": emb_bad}
            for mode in modes:
                MODE["m"] = mode
                vals = torch.from_numpy(f16.astype(np.float32)) if mode != "native" else \
                    torch.from_numpy(q5k_decode_f32(rows)).to(torch.bfloat16)
                m.embed.set_rows(ids, vals)
                out = m(torch.from_numpy(h_in), hash_ids).numpy().astype(np.float32)
                out.tofile(ldir / ("ref_%s.f32" % mode))
                if mode == "exact":
                    kv = f16.astype(np.float64).reshape(N, -1) @ w.T
                    kv.tofile(ldir / "ref_kv.f64")
                    (np.abs(f16.astype(np.float64).reshape(N, -1)) @ np.abs(w).T).tofile(ldir / "ref_kvabs.f64")
            report["passes"][pass_name]["%02d" % layer] = res
            print("pass %s layer %d: %d rows, %d differ from the table at DeepSeek's ids; emb %d of %d values differ"
                  % (pass_name, layer, len(ids), len(row_bad), emb_bad, f16.size), flush=True)
    (dump / "ref.json").write_text(json.dumps(report, indent=1))
    print("wrote", dump / "ref.json")


def distinct(a):
    """Distinct table rows per Engram layer that DeepSeek's hashing asks for over the tokens: with more distinct
    rows than cache entries (ONECAT_ENGRAM_CACHE_BITS=10: 1,024 per layer) the cache must evict (pigeonhole)."""
    import torch
    from transformers import AutoTokenizer

    torch.set_grad_enabled(False)
    ref = pathlib.Path(a.ref_dir)
    check_ref_dir(ref)
    data = pathlib.Path(a.ids).read_bytes()
    lines = [l for l in data.decode().splitlines() if l.strip()]
    toks = [int(t) for t in lines[a.line].replace(",", " ").split()]
    toks = toks[: a.ntok] if a.ntok else toks
    N = len(toks)
    cfg = json.loads((ref / "config.json").read_text())
    args = types.SimpleNamespace(**cfg, max_batch_size=1, max_seq_len=max(8192, N + 8))
    load_model(ref)
    eng = sys.modules["engram"]
    layout = eng.EngramLayout.from_args(args)
    state = eng.NgramHashState(args, layout, AutoTokenizer.from_pretrained(a.ckpt))
    ids_all = state(torch.tensor([toks]), 0)[0].numpy()
    out = {"ids_file": a.ids, "sha256": hashlib.sha256(data).hexdigest(), "line": a.line, "tokens": N,
           "slots": a.slots, "layers": {}}
    for li, layer in enumerate(LAYERS):
        u = int(np.unique(ids_all[:, li, :]).size)
        out["layers"]["%02d" % layer] = {"lookups": int(ids_all[:, li, :].size), "distinct_rows": u,
                                         "overruns_cache": u > a.slots}
        print("layer %d: %d tokens, %d row lookups, %d distinct rows; cache of %d entries overrun: %s (at least %d "
              "rows cannot be resident together)" % (layer, N, ids_all[:, li, :].size, u, a.slots, u > a.slots,
                                                      max(u - a.slots, 0)))
    print("DISTINCT", json.dumps(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("ref_dir")
    r = sub.add_parser("run")
    r.add_argument("--dump", required=True)
    r.add_argument("--ref-dir", required=True)
    r.add_argument("--ckpt", required=True, help="dir with tokenizer.json / tokenizer_config.json (1214)")
    r.add_argument("--sidecar", required=True)
    r.add_argument("--q5k-fixture", required=True)
    r.add_argument("--modes", default="exact,enginekv,native")
    d = sub.add_parser("distinct")
    d.add_argument("--ids", required=True)
    d.add_argument("--line", type=int, default=0)
    d.add_argument("--ntok", type=int, default=0)
    d.add_argument("--ref-dir", required=True)
    d.add_argument("--ckpt", required=True)
    d.add_argument("--slots", type=int, default=1024)
    a = ap.parse_args()
    if a.cmd == "fetch":
        fetch(pathlib.Path(a.ref_dir))
    elif a.cmd == "distinct":
        distinct(a)
    else:
        run(a)


if __name__ == "__main__":
    main()
