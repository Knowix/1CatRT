#!/usr/bin/env python3
"""mock_engines.py: CPU-only stand-ins for the two engine interfaces evalh.py drives, to test the harness itself.

  mock_engines.py maya [--parallel N] [--noise S] [ignored maya args...]    maya-ds4 --serve's stdin/stdout protocol
  mock_engines.py openai --port P [--noise S]                                1CatRT V2's /v1/completions SSE format
      goal additions (tools/optb/goal): --prefill-tps X (uncached prompt tokens per second, default 10000),
      --decode-tps Y (default 500) and --decode-ctx-half N (decode time per token x (1 + ctx/N), default off),
      a prefix cache (longest common prefix with earlier prompts, floored to --snap-granule 512 tokens, at most
      prompt-1) reported as usage.prompt_tokens_details.cached_tokens and GET /v1/1cat/status prefix_cache.hit_tokens

Both serve the same toy "model": the next-token logits are a fixed function of the last three tokens (seeded hash),
so greedy decode, teacher-forced 1-token reads and the two protocols must all agree exactly (noise 0). --noise adds
a fixed per-context Gaussian perturbation (another "quant"), to see the harness's KL / agreement react.
The OpenAI mock keys top_logprobs by decoded token text and keeps the highest logprob on collisions, as 1CatRT does
(onecat-serve/src/openai_types.rs format_completion_top_logprobs_with).
"""
import hashlib
import json
import math
import random
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

V = 129280
CAND = 64          # each context's support (the rest of the vocab: -inf)


def row(ctx, noise):
    h = hashlib.blake2b((",".join(map(str, ctx[-3:])) + "|v1").encode(), digest_size=8).digest()
    rng = random.Random(h)
    ids = rng.sample(range(3, 120000), CAND)
    lg = [rng.gauss(0, 2.5) for _ in ids]
    if noise:
        rn = random.Random(h + b"noise")
        lg = [x + rn.gauss(0, noise) for x in lg]
    m = max(lg)
    z = math.log(sum(math.exp(x - m) for x in lg)) + m
    lp = sorted(((x - z, i) for x, i in zip(lg, ids)), reverse=True)
    return [(i, v) for v, i in lp]


def pick(r, bias):
    best = None
    for i, v in r:
        v2 = v + bias.get(i, 0.0)
        if best is None or v2 > best[1]:
            best = (i, v2)
    return best[0]


def maya(args):
    par = int(args[args.index("--parallel") + 1]) if "--parallel" in args else 1
    noise = float(args[args.index("--noise") + 1]) if "--noise" in args else 0.0
    time.sleep(0.5)
    print("INFO mock maya engine (CPU, toy model)")
    print("INFO logprobs=20")
    print(("READY 32768 stop multi=%d" % par) if par > 1 else "READY 32768 stop", flush=True)
    for ln in sys.stdin:
        f = ln.split()
        if not f:
            continue
        if f[0] == "QUIT":
            return 0
        if f[0] != "GEN":
            continue
        n = int(f[1])
        keys = dict(x.split("=", 1) for x in f[2:-1])
        ids = [int(x) for x in f[-1].split(",")]
        rid = keys.get("rid")
        tag = (" " + rid) if rid is not None else ""
        k = int(keys.get("logprobs", "-1"))
        bias = {}
        if "logit_bias" in keys:
            for kv in keys["logit_bias"].split(","):
                a, b = kv.split(":")
                bias[int(a)] = float(b)
        t0 = time.time()
        time.sleep(0.0001 * len(ids))       # ("prompt reading")
        t1 = time.time()
        ctx = list(ids)
        out = 0
        for _ in range(n):
            r = row(ctx, noise)
            t = pick(r, bias)
            print("T%s %d" % (tag, t))
            if k >= 0:
                lp = dict(r).get(t, -30.0)
                print("LP%s %d %.7g %s" % (tag, t, lp, " ".join("%d:%.7g" % (i, v) for i, v in r[:k])))
            out += 1
            ctx.append(t)
            sys.stdout.flush()
            time.sleep(0.002)
            if t == 1:
                break
        t2 = time.time()
        print("DONE%s %d %d %.1f %.1f %s 0 0 0 0 0" % (tag, out, len(ids), 1000 * (t1 - t0), 1000 * (t2 - t1),
                                                      "stop" if ctx[-1] == 1 else "length"), flush=True)
    return 0


def opt(args, name, conv, default):
    return conv(args[args.index(name) + 1]) if name in args else default


def f32(x):
    """as 1CatRT: an f32 logprob, sent through serde_json as the f64 of that f32"""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def openai(args):
    port = int(args[args.index("--port") + 1])
    noise = float(args[args.index("--noise") + 1]) if "--noise" in args else 0.0
    nan_at = {int(x) for x in opt(args, "--nan-at-len", str, "").split(",") if x}   # prompt lengths -> null logprob
    max_ctx = opt(args, "--max-context", int, 10 ** 9)
    comm = opt(args, "--comm", str, "pcie_host_mapped_ll [ACTIVE]")
    print("[A4] Comm            : %s" % comm, flush=True)     # (the 1CatRT startup plan line ft-step.sh checks)
    time.sleep(opt(args, "--load-s", float, 0.0))
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file("/srv/models/DeepSeek-V4.1-Flash-1214/ckpt/tokenizer.json").compile()
    lock = threading.Lock()
    prefill_tps = opt(args, "--prefill-tps", float, 10000.0)
    decode_tps = opt(args, "--decode-tps", float, 500.0)
    ctx_half = opt(args, "--decode-ctx-half", float, 0.0)
    granule = opt(args, "--snap-granule", int, 512)
    seen, stat = [], {"hit_tokens": 0}

    def cached_len(ids):
        best = 0
        for p in seen:
            m, lim = 0, min(len(p), len(ids) - 1)
            while m < lim and p[m] == ids[m]:
                m += 1
            best = max(best, m)
        return best // granule * granule

    def dec(i):
        return tk.decode([i], skip_special_tokens=False)

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def do_GET(self):
            b = json.dumps({"object": "list", "data": [{"id": "mock-dsv41", "object": "model"}]}).encode()
            if self.path.startswith("/v1/1cat/status"):
                b = json.dumps({"prefix_cache": {"hit_tokens": stat["hit_tokens"]}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids, n = req["prompt"], req["max_tokens"]
            if len(ids) + n > max_ctx:
                b = json.dumps({"error": {"message": "prompt %d + max_tokens %d > max context %d" %
                                          (len(ids), n, max_ctx), "type": "invalid_request_error"}}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)
                return
            k = req.get("logprobs") or 0
            bias = {int(a): b for a, b in (req.get("logit_bias") or {}).items()}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            ctx = list(ids)
            with lock:
                cached = cached_len(ids)
                stat["hit_tokens"] += cached
                seen.append(list(ids))
                del seen[:-16]
                time.sleep((len(ids) - cached) / prefill_tps)
            for j in range(n):
                r = row(ctx, noise)
                t = pick(r, bias)
                ch = {"text": dec(t), "index": 0, "token_ids": [t], "finish_reason": None}
                if k:
                    top = {}
                    for i, v in r[:k]:
                        s = dec(i)
                        if s not in top or f32(v) > top[s]:
                            top[s] = f32(v)
                    tlp = f32(dict(r).get(t, -30.0))
                    if len(ids) in nan_at and j == 0:      # (serde_json writes a NaN f32 as null)
                        tlp = None
                        top[next(iter(top))] = None
                    ch["logprobs"] = {"text_offset": [0], "tokens": [dec(t)], "token_logprobs": [tlp],
                                      "top_logprobs": [top]}
                ctx.append(t)
                if t == 1 or j == n - 1:
                    ch["finish_reason"] = "stop" if t == 1 else "length"
                self.wfile.write(b"data: " + json.dumps({"object": "text_completion", "choices": [ch]}).encode() +
                                 b"\n\n")
                self.wfile.flush()
                time.sleep((1.0 + (len(ctx) / ctx_half if ctx_half else 0.0)) / decode_tps)
                if t == 1:
                    break
            self.wfile.write(b"data: " + json.dumps({"object": "text_completion", "choices": [],
                                                     "usage": {"prompt_tokens": len(ids),
                                                               "prompt_tokens_details": {"cached_tokens": cached}}}
                                                    ).encode() + b"\n\n")
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    sys.exit(maya(sys.argv[2:]) if sys.argv[1] == "maya" else openai(sys.argv[2:]))
