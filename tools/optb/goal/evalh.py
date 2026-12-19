#!/usr/bin/env python3
"""evalh.py: Option B eval harness - correctness and speed of one engine, with proof, and a comparison of two runs.

  evalh.py run --kind maya   --name NAME --bin MAYA_BIN --pack PACK [--set K=V ...] [--parallel 4] [-- engine args]
  evalh.py run --kind openai --name NAME --url http://127.0.0.1:PORT [--launch "CMD"] [--model M] [--pid PID]
         common: [--phases correct,forced,ppl,sweep,needle65k,speed1,speed4,prefill] [--forced-from RUN_DIR]
                 [--forced-n 64] [--forced-all] [--ppl-stride 1] [--speed-n 256] [--long] [--out DIR]
                 [--sweep-n 4] [--sweep-reps 2] [--sweep-max 0] [--needle-depths 50]
                 [--comm-check] [--comm-timeout 180] [--pin-repo DIR --pin-sha-file FILE] [--vram-ms 100]
                 [--no-gate3] [--gate3-root /sys/bus/pci/devices] [--gate3-dir M4_SNAPS] [--no-lock] [--busy-wait-s 10800]
  evalh.py compare REF_RUN_DIR TEST_RUN_DIR [--bars kl_mean=0.01,top1=0.97,ppl_delta=0.005] [--out DIR]
                                                              markdown + JSON: bit identity, A/B verdict, KL, PPL, ...
  evalh.py report RUN_DIR                                     (re)write RUN_DIR/report.md from RUN_DIR/run.json
  evalh.py gpu-cmd NAME [--gate3 ...] -- CMD ...              any GPU command under lock + AER guard (+ GATE 3 opt-in)
  exit codes: 0 ok, 1 error, 97 comm check failed, 98 GATE 3 limit (stop), 99 BLOCKED (marker written; stop ALL GPU work)

An engine is driven through what it already serves - no engine change needed:
  maya    maya-ds4 --serve stdin/stdout protocol: GEN <n> temperature=0 spec=0 logprobs=20 <ids> -> T / LP / DONE lines
          (--parallel N: rid= per request, lines tagged with it)
  openai  POST /v1/completions, prompt = token ids, temperature 0, logprobs 20, return_token_ids, stream (1CatRT V2's
          OpenAI server; max 20 top logprobs, keyed by decoded token string)

Phases (all greedy, temperature 0):
  correct  the 20 prompts of prompts/ (mkprompts.py): greedy answer, each step's top-20 logprobs; drafting off (spec=0)
  forced   teacher-forced: for each prompt, positions 0..F-1 of a fixed continuation (--forced-from RUN: that run's
           greedy tokens; default this run's own), one 1-token request per position -> the top-20 at each position.
           Both engines see exactly the same contexts, so their rows compare position by position. Positions where
           this run's own greedy tokens still equal the continuation reuse the greedy rows (no request; --forced-all
           sends them all).
  ppl      ppl/ppl.ids (6 x 256 tokens: English, code, Chinese): teacher-forced, every position -> the text token's
           logprob when it is in the top-20 (else capped at the 20th: "capped NLL", a lower bound, same rule for all
           engines); --ppl-stride K scores every K-th position
  speed1   decode tok/s, one stream: 3 prompts x --speed-n tokens, end token banned (fixed length), logprobs off;
           maya: with the engine's drafting (as started) and with spec=0
  speed4   decode tok/s, 4 streams at once (maya needs --parallel 4 at start)
  prefill  prompt reading tok/s: cold prompts of 2K and 8K tokens (16K, 32K with --long), unique nonce at the start
           so no prefix cache helps, 1 token written; TTFT = submit -> first token
  sweep    prompt-length sweep (sweep/sweep.ids, 89 lengths 1..64, odd lengths up to 8192): --sweep-n tokens with
           top-20, --sweep-reps times; flags None/NaN/inf/positive logprobs, top-20 mass > 1, empty lists, errors,
           and repeats that are not bit-identical in the same process (--sweep-max L: skip lengths > L)
  needle65k  long/needle65k-d{10,50,90}.ids (~65,050 tokens, passphrase at that depth; --needle-depths 10,50,90):
           32 greedy tokens, found = passphrase in the answer; TTFT; needs the server's context >= ~65.1K
Monitors over the whole run:
  VRAM     nvidia-smi -lms 100 to RUN_DIR/vram-100ms.csv (nvidia-smi's own timestamps): peak per GPU per phase,
           samples above 30,720 MiB
  RSS      host RSS of the engine's process tree (peak) and max VmHWM
  AER      every PCIe device between the CPU and each GPU, before / after and every 2 s (AerGuard)
  GATE 3   (default on; same rules as m4 run.sh / ft-step.sh, RULES.md GATE 3 + auditor CHECKPOINT-3 B) every 1 s on
           the 14 devices: nonfatal/fatal increase or a new CmpltTO/Xid/NVRM/Uncorrected/Fatal kernel line ->
           BLOCKED marker M4_SNAPS/BLOCKED, rc 99; Rollover, link change, any corrected error on the GPU-side ports,
           02:00.0 > 10,500 / 60 s, 00:01.3 Timeout > 180 / 60 s, switch B (08:00.0 + 00:03.1) >= 3 / 60 s or
           >= 6 / 30 min -> rc 98. Appends the shared M4_SNAPS/gate3-history.txt and switchB-events.txt; refuses
           to start when BLOCKED exists or the shared windows are already over a limit.
  comm     --comm-check: engine.log must show "[A*] Comm : pcie_host_mapped_ll [ACTIVE]" within --comm-timeout s,
           else kill, rc 97. Phases start only after it.
  pin      --pin-repo/--pin-sha-file: refuse a dirty tree or HEAD != the pinned sha; record sha256 of lib1cat_sm70.so
           and onecat.
GPU rules (RULES.md): flock ~/ai-lab/optb/gpu.lock for the whole run, nvidia-smi compute apps empty first (waits),
iommu=pt, CUDA_DEVICE_ORDER=PCI_BUS_ID. The lock is released only after the engine's process group and every GPU
compute app are gone.

Output RUN_DIR (default ~/ai-lab/bench/2026-12-18-optb/eval/runs/NAME): run.json, report.md, engine.log, aer_*.txt.
"""
import argparse
import fcntl
import http.client
import json
import math
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.parse

EVAL = pathlib.Path(os.environ.get("EVALH_EVAL_DIR") or pathlib.Path(__file__).resolve().parent)  # goal: data dir override
TOKJ = "/srv/models/DeepSeek-V4.1-Flash-1214/ckpt/tokenizer.json"
LOCK = os.path.expanduser("~/ai-lab/optb/gpu.lock")
EOS = 1
TOPK = 20
SPEED1_PROMPTS = ["02-en-story", "04-code-python", "09-zh-explain"]
SPEED4_PROMPTS = ["01-en-explain", "04-code-python", "09-zh-explain", "12-math-train"]


def now():
    return time.time()


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------------------------------------- tokenizer
_TOK = None


def tok():
    global _TOK
    if _TOK is None:
        from tokenizers import Tokenizer
        t = Tokenizer.from_file(TOKJ)
        _TOK = t.compile() if hasattr(t, "compile") else t
    return _TOK


_PIECE = {}


def piece(i):
    """one token id as the text an OpenAI server shows for it (decode of the single id)"""
    s = _PIECE.get(i)
    if s is None:
        s = _PIECE[i] = tok().decode([i], skip_special_tokens=False)
    return s


def detok(ids):
    return tok().decode(list(ids), skip_special_tokens=False)


def read_ids(path):
    return [[int(x) for x in re.findall(r"\d+", ln)] for ln in open(path) if ln.strip()]


def load_prompts():
    man = json.load(open(EVAL / "prompts" / "manifest.json"))["prompts"]
    for p in man:
        p["ids"] = read_ids(EVAL / "prompts" / p["file"])[0]
        p["key"] = p["file"][:-4]
    return man


# ------------------------------------------------------------------------------------------------------------ engines
class Result(dict):
    """one request: tokens, rows (each {tok, lp, top: [[id|None, str|None, lp], ...]}), t_submit, t_first, t_last"""


class MayaEngine:
    kind = "maya"

    def __init__(self, a, run_dir):
        self.a = a
        self.run_dir = run_dir
        self.p = None
        self.multi = False
        self.info = []
        self.lock = threading.Lock()

    def env(self):
        env = dict(os.environ)
        if self.a.env_file:
            for ln in open(self.a.env_file):
                m = re.match(r"export (\w+)=(.*)$", ln.strip())
                if m:
                    env[m.group(1)] = m.group(2)
        for kv in self.a.set:
            k, v = kv.split("=", 1)
            env[k] = v
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        slots = self.run_dir / "slots"
        slots.mkdir(exist_ok=True)
        env["MAYA_DS4_SLOT_DIR"] = str(slots)        # (never the pack's folder)
        env.setdefault("MAYA_DS4_SLOT_KEEP", "0")    # (no kept conversations on disk; the eval sends ~3,000 prompts)
        return env

    def cmd(self):
        c = [self.a.bin, "--serve", "--pack", self.a.pack, "--tp", "4", "--mmap-experts", "off", "--ssd-cache", "off",
             "--parallel", str(self.a.parallel)]
        return c + self.a.rest

    def start(self):
        self.elog = open(self.run_dir / "engine.log", "a")
        self.elog.write("cmd: %s\nset: %s\n" % (" ".join(self.cmd()), " ".join(self.a.set)))
        self.elog.flush()
        t0 = now()
        self.p = subprocess.Popen(self.cmd(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.elog,
                                  text=True, env=self.env(), bufsize=1, start_new_session=True)
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError("engine ended while loading (engine.log)")
            if ln.startswith("READY"):
                self.multi = any(w.startswith("multi=") for w in ln.split())
                self.ready_line = ln.strip()
                break
            self.info.append(ln.rstrip())
        self.load_s = now() - t0
        return self.p.pid

    def _line(self, ids, n, opts, rid):
        keys = ["temperature=0"]
        if opts.get("logprobs", TOPK) >= 0:
            keys.append("logprobs=%d" % opts.get("logprobs", TOPK))
        if opts.get("spec") is not None:
            keys.append("spec=%d" % opts["spec"])
        if opts.get("ban_eos"):
            keys.append("logit_bias=%d:-100" % EOS)
        if self.multi:
            keys.append("rid=%d" % rid)
        return "GEN %d %s %s\n" % (n, " ".join(keys), ",".join(map(str, ids)))

    def gen_many(self, reqs):
        """reqs: [(ids, n, opts)] at once (maya --parallel: one rid each). Returns [Result]"""
        if len(reqs) > 1 and not self.multi:
            raise RuntimeError("concurrent requests need --parallel N at start")
        res = {}
        with self.lock:
            for r, (ids, n, opts) in enumerate(reqs):
                res[r] = Result(tokens=[], rows=[], t_submit=now(), t_first=None, t_last=None, prompt_len=len(ids))
                self.p.stdin.write(self._line(ids, n, opts, r))
            self.p.stdin.flush()
            left = len(reqs)
            while left:
                ln = self.p.stdout.readline()
                if not ln:
                    raise RuntimeError("engine ended during a request (engine.log)")
                f = ln.split()
                if not f:
                    continue
                tag = f[0]
                if tag not in ("T", "LP", "DONE", "ERR"):
                    continue
                if self.multi and len(f) > 1:
                    rid, f = int(f[1]), f[2:]
                else:
                    rid, f = 0, f[1:]
                r = res[rid]
                if tag == "T":
                    t = now()
                    r["tokens"].append(int(f[0]))
                    r["t_first"] = r["t_first"] or t
                    r["t_last"] = t
                elif tag == "LP":
                    top = []
                    for x in f[2:]:
                        i, v = x.split(":")
                        top.append([int(i), None, float(v)])
                    r["rows"].append({"tok": int(f[0]), "lp": float(f[1]), "top": top})
                elif tag == "ERR":
                    r["error"] = " ".join(f)
                    left -= 1
                elif tag == "DONE":
                    r["done"] = {"generated": int(f[0]), "prompt": int(f[1]), "prompt_ms": float(f[2]),
                                 "decode_ms": float(f[3]), "finish": f[4], "accepted": int(f[5]),
                                 "offered": int(f[6]), "reused": int(f[7]), "hits": int(f[8]), "lookups": int(f[9])}
                    left -= 1
        return [res[i] for i in range(len(reqs))]

    def gen(self, ids, n, **opts):
        return self.gen_many([(ids, n, opts)])[0]

    def stop(self):
        if self.p is None:
            return
        try:
            self.p.stdin.write("QUIT\n")
            self.p.stdin.flush()
            self.p.wait(timeout=180)
        except Exception:
            kill_tree(self.p)
        self.elog.close()


class OpenAIEngine:
    kind = "openai"

    def __init__(self, a, run_dir):
        self.a = a
        self.run_dir = run_dir
        self.p = None
        u = urllib.parse.urlparse(a.url)
        self.host, self.port = u.hostname, u.port or 80
        self.info = []

    def prefix_hit_tokens(self):
        """m3 (CHECKPOINT-5 V7c): the server's cumulative prefix-cache hit tokens (/v1/1cat/status), None if absent"""
        try:
            c, r = self._req("GET", "/v1/1cat/status")
            j = json.loads(r.read())
            c.close()
            return int(j["prefix_cache"]["hit_tokens"])
        except Exception:
            return None

    def _req(self, method, path, body=None, timeout=30):
        c = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"Content-Type": "application/json"})
        return c, c.getresponse()

    def start(self):
        t0 = now()
        pid = self.a.pid
        if self.a.launch:
            self.elog = open(self.run_dir / "engine.log", "a")
            self.elog.write("launch: %s\n" % self.a.launch)
            self.elog.flush()
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID")
            self.p = subprocess.Popen(self.a.launch, shell=True, stdout=self.elog, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
            pid = self.p.pid
        deadline = t0 + self.a.ready_timeout
        while True:
            if self.p is not None and self.p.poll() is not None:
                raise RuntimeError("engine exited while loading (engine.log)")
            try:
                c, r = self._req("GET", "/v1/models", timeout=5)
                body = r.read()
                c.close()
                if r.status == 200:
                    self.info.append(body.decode("utf-8", "replace")[:2000])
                    if not self.a.model:
                        try:
                            self.a.model = json.loads(body)["data"][0]["id"]
                        except Exception:
                            pass
                    break
            except OSError:
                pass
            if now() > deadline:
                raise RuntimeError("engine not ready after %d s" % self.a.ready_timeout)
            time.sleep(2)
        self.load_s = now() - t0
        self.multi = True
        return pid

    def gen(self, ids, n, **opts):
        body = {"prompt": ids, "max_tokens": n, "temperature": 0, "stream": True, "return_token_ids": True,
                "stream_options": {"include_usage": True}}
        if self.a.model:
            body["model"] = self.a.model
        if opts.get("logprobs", TOPK) >= 0:
            body["logprobs"] = opts.get("logprobs", TOPK)
        if opts.get("ban_eos"):
            body["logit_bias"] = {str(EOS): -100}
        r = Result(tokens=[], rows=[], t_submit=now(), t_first=None, t_last=None, prompt_len=len(ids), text="")
        c, resp = self._req("POST", "/v1/completions", body, timeout=3600)
        if resp.status != 200:
            r["error"] = "HTTP %d %s" % (resp.status, resp.read()[:500])
            c.close()
            return r
        buf = b""
        while True:
            chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(1)
            if not chunk:
                break
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    continue
                t = now()
                j = json.loads(data)
                if j.get("usage"):
                    r["usage"] = j["usage"]
                for ch in j.get("choices") or []:
                    tids = ch.get("token_ids") or []
                    lp = ch.get("logprobs") or {}
                    toks_s = lp.get("tokens") or []
                    nt = max(len(tids), len(toks_s))
                    if nt == 0 and ch.get("text"):
                        nt = 1                      # (a text delta without ids or logprobs: count it)
                    for k in range(nt):
                        r["tokens"].append(tids[k] if k < len(tids) else None)
                        if lp:
                            tops = (lp.get("top_logprobs") or [{}] * nt)[k] or {}
                            r["rows"].append({"tok": tids[k] if k < len(tids) else None,
                                              "tok_s": toks_s[k] if k < len(toks_s) else None,
                                              "lp": (lp.get("token_logprobs") or [None] * nt)[k],
                                              "top": [[None, s, v] for s, v in sorted(
                                                  tops.items(), key=lambda x: -(x[1] if x[1] is not None
                                                                                 else -1e30))]})
                    if nt:
                        r["t_first"] = r["t_first"] or t
                        r["t_last"] = t
                    r["text"] += ch.get("text") or ""
                    if ch.get("finish_reason"):
                        r["finish"] = ch["finish_reason"]
        c.close()
        # m3 (V1b run 1): onecat's --request-timeout-s closes a streamed request with no token and no error line;
        # an empty stream for a request that asked for tokens is an error, never a quiet "not found".
        if n > 0 and not r["tokens"] and not r.get("error"):
            r["error"] = "stream ended with no token (finish=%s) after %.1f s - server request timeout?" % (
                r.get("finish"), now() - r["t_submit"])
        return r

    def gen_many(self, reqs):
        out = [None] * len(reqs)

        def one(i, ids, n, opts):
            out[i] = self.gen(ids, n, **opts)

        th = [threading.Thread(target=one, args=(i, *rq)) for i, rq in enumerate(reqs)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        return out

    def stop(self):
        if self.p is not None:
            kill_tree(self.p)
            self.elog.close()


def kill_tree(p):
    try:
        os.killpg(p.pid, signal.SIGTERM)
        p.wait(timeout=60)
    except Exception:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except Exception:
            pass


# ----------------------------------------------------------------------------------------------------------- monitors
class VramSampler(threading.Thread):
    """one-shot nvidia-smi queries every 0.5 s (its -lms output reaches a pipe block-buffered: late timestamps)"""

    def __init__(self):
        super().__init__(daemon=True)
        self.samples = []      # (t, gpu, used MiB)
        self.halt = False

    def run(self):
        while not self.halt:
            t = now()
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=20).stdout
            except (OSError, subprocess.TimeoutExpired):
                return
            for ln in out.splitlines():
                f = [x.strip() for x in ln.split(",")]
                if len(f) == 2 and f[0].isdigit():
                    self.samples.append((t, int(f[0]), int(f[1])))
            time.sleep(max(0.0, 0.5 - (now() - t)))

    def stop(self):
        self.halt = True

    def peaks(self, t0=0.0, t1=1e18):
        pk = {}
        for t, g, m in self.samples:
            if t0 <= t <= t1:
                pk[g] = max(pk.get(g, 0), m)
        return {str(g): pk[g] for g in sorted(pk)}


class RssSampler(threading.Thread):
    """host RSS of the engine's process tree every 0.5 s; pid_fn() gives the root pid once the engine has one"""

    def __init__(self, pid_fn):
        super().__init__(daemon=True)
        self.pid_fn = pid_fn
        self.pid = None
        self.samples = []      # (t, KiB)
        self.halt = False

    def tree_rss(self):
        kids, rss, hwm = {}, {}, {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                st = open("/proc/%s/stat" % d).read()
                ppid = int(st.rsplit(")", 1)[1].split()[1])
                kids.setdefault(ppid, []).append(int(d))
                for ln in open("/proc/%s/status" % d):
                    if ln.startswith("VmRSS:"):
                        rss[int(d)] = int(ln.split()[1])
                    elif ln.startswith("VmHWM:"):
                        hwm[int(d)] = int(ln.split()[1])
            except (OSError, ValueError, IndexError):
                pass
        tot, mx, todo = 0, 0, [self.pid]
        while todo:
            q = todo.pop()
            tot += rss.get(q, 0)
            mx = max(mx, hwm.get(q, 0))
            todo += kids.get(q, [])
        return tot, mx

    def run(self):
        self.hwm = 0
        while not self.halt:
            self.pid = self.pid or self.pid_fn()
            if self.pid:
                tot, mx = self.tree_rss()
                self.samples.append((now(), tot))
                self.hwm = max(self.hwm, mx)
            time.sleep(0.5)

    def peak(self, t0=0.0, t1=1e18):
        v = [k for t, k in self.samples if t0 <= t <= t1]
        return max(v) if v else None


def gpu_bus_ids():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=pci.bus_id", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except OSError:
        return []
    ids = []
    for ln in out.split():
        m = re.match(r"0*([0-9A-Fa-f]{4}):([0-9A-Fa-f]{2}):([0-9A-Fa-f]{2})\.(\d)", ln.strip()[-12:] if len(ln) > 12 else ln)
        if m:
            ids.append(("%s:%s:%s.%s" % m.groups()).lower())
    return ids


def pcie_chain():
    """every PCI device on the path from the CPU to each GPU (root port, switch ports, GPU)"""
    devs = []
    for b in gpu_bus_ids():
        path = os.path.realpath("/sys/bus/pci/devices/" + b)
        for comp in path.split("/"):
            if re.match(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.\d$", comp) and comp not in devs:
                devs.append(comp)
    return devs


def aer_snapshot(devs):
    snap = {}
    for d in devs:
        e = {}
        for kind in ("correctable", "nonfatal", "fatal"):
            p = "/sys/bus/pci/devices/%s/aer_dev_%s" % (d, kind)
            try:
                txt = open(p).read()
                m = re.search(r"TOTAL_ERR_\w+\s+(\d+)", txt)
                e[kind] = int(m.group(1)) if m else None
                if kind == "correctable":
                    e["cor_detail"] = {k: int(v) for k, v in re.findall(r"(\w+)\s+(\d+)", txt) if int(v)}
            except OSError:
                e[kind] = None
        snap[d] = e
    return snap


def last_xid():
    try:
        out = subprocess.run(["journalctl", "-k", "-b", "-n", "400", "--no-pager"], capture_output=True, text=True,
                             timeout=30).stdout
    except OSError:
        return ""
    xs = [ln for ln in out.splitlines() if re.search(r"Xid|IO_PAGE_FAULT|CmpltTO", ln)]
    return xs[-1] if xs else ""


def kernel_tail(n=40):
    try:
        return subprocess.run(["journalctl", "-k", "-b", "-n", str(n), "--no-pager"], capture_output=True, text=True,
                              timeout=30).stdout
    except OSError:
        return ""


class AerGuard(threading.Thread):
    def __init__(self, devs, on_trip):
        super().__init__(daemon=True)
        self.devs = devs
        self.on_trip = on_trip
        self.before = aer_snapshot(devs)
        self.xid0 = last_xid()
        self.tripped = None
        self.halt = False

    @staticmethod
    def uncorr(s):
        return sum((e.get("nonfatal") or 0) + (e.get("fatal") or 0) for e in s.values())

    def run(self):
        u0 = self.uncorr(self.before)
        while not self.halt:
            time.sleep(2)
            s = aer_snapshot(self.devs)
            x = last_xid()
            if self.uncorr(s) != u0 or x != self.xid0:
                self.tripped = {"t": now(), "aer": s, "xid": x, "kernel_tail": kernel_tail(60)}
                self.on_trip()
                return


GATE3_DEVS = ["00:01.3", "02:00.0", "03:00.0", "03:08.0", "04:00.0", "05:00.0", "00:03.1", "08:00.0", "09:00.0",
              "09:08.0", "0a:00.0", "0b:00.0", "00:03.2", "0c:00.0"]
GATE3_ANY_COR = ("03:00.0", "03:08.0", "09:00.0", "09:08.0", "04:00.0", "05:00.0", "0a:00.0", "0b:00.0")
GATE3_SNAPS = os.path.expanduser("~/ai-lab/bench/2026-12-18-optb/m4/snaps")
KERNEL_BAD = re.compile(r"CmpltTO|Xid|NVRM|Uncorrect|severity=(Uncorrected|Fatal)", re.I)


class Gate3Watcher(threading.Thread):
    """RULES.md GATE 3 / auditor CHECKPOINT-3 B, the same rules and shared files as ft-step.sh and m4/run.sh:
    from the first second, every 1 s, against this run's own baseline:
      any nonfatal/fatal increase on the 14 devices, or a new CmpltTO/Xid/NVRM/Uncorrect/severity kernel line
          -> kill, BLOCKED (appends to SNAPS/BLOCKED: every later GATE 3 run refuses), rc 99
      Rollover increase, link speed/width change, TOTAL_ERR_COR increase on the 8 GPU-side ports/GPUs -> kill, rc 98
      02:00.0 TOTAL_ERR_COR > 10,500 / 60 s; 00:01.3 Timeout > 180 / 60 s; 08:00.0 + 00:03.1 TOTAL_ERR_COR >= 3 / 60 s
          or >= 6 / 30 min -> kill, rc 98 (windows over the SHARED history SNAPS/gate3-history.txt, all jobs)
      switch-B events -> SNAPS/switchB-events.txt with time; 00:03.2 / 0c:00.0 log only; 08:00.0 total > 20 noted.
    root / snaps are parameters so the logic can be dry-run on a fake sysfs tree."""

    def __init__(self, runid, log_path, on_trip, root="/sys/bus/pci/devices", snaps=GATE3_SNAPS, journal=True):
        super().__init__(daemon=True)
        self.runid, self.root, self.snaps, self.journal = runid, root, pathlib.Path(snaps), journal
        self.on_trip, self.halt = on_trip, False
        self.logf = open(log_path, "a")
        self.hist = self.snaps / "gate3-history.txt"
        self.events = []
        self.why, self.blocked, self.rc = "", False, 0
        self.flag20 = False
        self.snaps.mkdir(parents=True, exist_ok=True)

    def say(self, msg):
        line = "[%s] %s" % (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), msg)
        self.logf.write(line + "\n")
        self.logf.flush()
        log("gate3:", msg)

    def read(self):
        """{(dev, counter): value} over the three aer files, plus link strings"""
        s, links = {}, {}
        for d in GATE3_DEVS:
            p = "%s/0000:%s" % (self.root, d)
            for f in ("aer_dev_correctable", "aer_dev_nonfatal", "aer_dev_fatal"):
                try:
                    for ln in open("%s/%s" % (p, f)):
                        k = ln.split()
                        if len(k) == 2:
                            s[(d, f, k[0])] = int(k[1])
                except OSError:
                    pass
            try:
                links[d] = open(p + "/current_link_speed").read().strip() + " x" + \
                    open(p + "/current_link_width").read().strip()
            except OSError:
                links[d] = None
        return s, links

    @staticmethod
    def get(s, dev, counter):
        for (d, f, k), v in s.items():
            if d == dev and k == counter:
                return v
        return 0

    def rates(self, s):
        return (self.get(s, "02:00.0", "TOTAL_ERR_COR"), self.get(s, "00:01.3", "Timeout"),
                self.get(s, "08:00.0", "TOTAL_ERR_COR"), self.get(s, "00:03.1", "TOTAL_ERR_COR"))

    def history(self, s):
        """append a sample to the shared history; returns (d02, d13, sb60, sb30, sec60, sec30) like ft-step.sh"""
        nowi = int(time.time())
        a, b, c, d = self.rates(s)
        rows = []
        try:
            rows = [[int(x) for x in ln.split()] for ln in open(self.hist) if len(ln.split()) == 5]
        except OSError:
            pass
        if rows and c + d > rows[-1][3] + rows[-1][4]:
            msg = "%s run %s: 08:00.0 +%d 00:03.1 +%d (08:00.0 total %d)" % (
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), self.runid, c - rows[-1][3], d - rows[-1][4], c)
            with open(self.snaps / "switchB-events.txt", "a") as f:
                f.write(msg + "\n")
            self.events.append(msg)
            self.say("SWITCHB event: " + msg)
        with open(self.hist, "a") as f:
            f.write("%d %d %d %d %d\n" % (nowi, a, b, c, d))
        rows.append([nowi, a, b, c, d])

        def base(W, strict):
            j = None
            for i in range(len(rows) - 1, -1, -1):
                if rows[i][0] <= nowi - W:
                    j = i
                    break
            if j is None:
                return 0
            if not strict and rows[j][0] < nowi - W - 15:
                for i in range(j + 1, len(rows)):
                    if rows[i][0] > nowi - W:
                        return i
                return len(rows) - 1
            return j

        i, j = base(60, False), base(1800, True)
        sb = c + d
        return (a - rows[i][1], b - rows[i][2], sb - rows[i][3] - rows[i][4], sb - rows[j][3] - rows[j][4],
                nowi - rows[i][0], nowi - rows[j][0])

    def windows_why(self, w):
        d02, d13, sb60, sb30, s60, s30 = w
        why = ""
        if d02 > 10500:
            why += " 02:00.0 corrected %d in 60 s (> 10,500);" % d02
        if d13 > 180:
            why += " 00:01.3 Timeout %d in 60 s (> 180);" % d13
        if sb60 >= 3:
            why += " switch B (08:00.0+00:03.1) corrected %d in %d s (>= 3 per 60 s);" % (sb60, s60)
        if sb30 >= 6:
            why += " switch B (08:00.0+00:03.1) corrected %d in %d s (>= 6 per 30 min);" % (sb30, s30)
        return why

    def preflight(self):
        """refuse when SNAPS/BLOCKED exists or the shared windows are already over a limit; returns '' when OK"""
        if (self.snaps / "BLOCKED").exists():
            return "BLOCKED marker %s exists: %s" % (self.snaps / "BLOCKED",
                                                     (self.snaps / "BLOCKED").read_text().replace("\n", " ")[:400])
        self.s0, self.l0 = self.read()
        if self.journal:
            out = subprocess.run(["journalctl", "-k", "-b", "-n", "0", "--show-cursor", "--no-pager"],
                                 capture_output=True, text=True).stdout
            m = re.search(r"-- cursor: (\S+)", out)
            self.cursor = m.group(1) if m else None
        w = self.history(self.s0)
        self.say("baseline: 08:00.0 TOTAL_ERR_COR %d since boot; shared windows before start: 02:00.0 +%d/%ds, "
                 "00:01.3 Timeout +%d, switch B +%d/%ds, +%d/%ds" % (self.get(self.s0, "08:00.0", "TOTAL_ERR_COR"),
                                                                    w[0], w[4], w[1], w[2], w[4], w[3], w[5]))
        why = self.windows_why(w)
        return ("pre-run gate (shared history):" + why) if why else ""

    def run(self):
        prev = self.s0
        it = 0
        while not self.halt:
            time.sleep(1)
            it += 1
            s, links = self.read()
            why, blocked = "", False
            for (d, f, k), v in s.items():
                v0 = self.s0.get((d, f, k), 0)
                if v > v0 and k in ("TOTAL_ERR_NONFATAL", "TOTAL_ERR_FATAL"):
                    blocked = True
                    why += " uncorrectable %s %s +%d;" % (d, k, v - v0)
                if v > v0 and k == "Rollover":
                    why += " Rollover %s +%d;" % (d, v - v0)
                if v > v0 and k == "TOTAL_ERR_COR" and d in GATE3_ANY_COR:
                    why += " corrected on %s +%d (limit: any);" % (d, v - v0)
            if self.journal and self.cursor:
                kl = subprocess.run(["journalctl", "-k", "-b", "--after-cursor=" + self.cursor, "--no-pager"],
                                    capture_output=True, text=True).stdout
                bad = [ln for ln in kl.splitlines() if KERNEL_BAD.search(ln)]
                if bad:
                    blocked = True
                    why += " kernel: %s;" % " | ".join(bad[:3])
            if links != self.l0:
                why += " link speed/width changed: %s;" % {d: links[d] for d in links if links[d] != self.l0.get(d)}
            w = self.history(s)
            why += self.windows_why(w)
            for d in ("00:03.2", "0c:00.0"):
                dv = self.get(s, d, "TOTAL_ERR_COR") - self.get(prev, d, "TOTAL_ERR_COR")
                if dv > 0:
                    self.say("log-only: %s TOTAL_ERR_COR +%d" % (d, dv))
            t08 = self.get(s, "08:00.0", "TOTAL_ERR_COR")
            if not self.flag20 and t08 > 20:
                self.flag20 = True
                self.say("NOTE for the auditor: 08:00.0 TOTAL_ERR_COR passed 20 since boot (%d)" % t08)
            if it % 60 == 0:
                self.say("[watch %ds] 60 s: 02:00.0 cor %d, 00:01.3 Timeout %d, switch B %d (30 min %d)" % (
                    it, w[0], w[1], w[2], w[3]))
            prev = s
            if why:
                self.why, self.blocked = why, blocked
                self.rc = 99 if blocked else 98
                self.say("WATCHER KILL: " + why)
                if blocked:
                    with open(self.snaps / "BLOCKED", "a") as f:
                        f.write("eval run %s at %s:\n%s\n" % (self.runid, time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                                                                         time.gmtime()), why))
                self.on_trip()
                return

    def summary(self):
        s, _ = self.read()
        inc = {"%s %s" % (d, k): v - self.s0.get((d, f, k), 0) for (d, f, k), v in s.items()
               if v > self.s0.get((d, f, k), 0) and (k.startswith("TOTAL_ERR") or k in ("Rollover", "Timeout"))}
        return {"rc": self.rc, "why": self.why, "blocked": self.blocked, "switchB_events": self.events,
                "increases": inc}


class VramCsv:
    """nvidia-smi -lms 100 into a CSV with nvidia-smi's own timestamps (GATE 3: every <= 100 ms)"""

    def __init__(self, path, ms=100):
        self.path = path
        self.f = open(path, "w")
        self.p = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,memory.free",
                                   "--format=csv,noheader,nounits", "-lms", str(ms)], stdout=self.f,
                                  stderr=subprocess.STDOUT)

    def stop(self):
        time.sleep(0.3)
        self.p.terminate()
        try:
            self.p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.f.close()

    def samples(self):
        out = []
        for ln in open(self.path):
            f = [x.strip() for x in ln.split(",")]
            if len(f) >= 3 and f[1].isdigit():
                try:
                    sec, _, frac = f[0].partition(".")
                    t = time.mktime(time.strptime(sec, "%Y/%m/%d %H:%M:%S")) + (float("0." + frac) if frac else 0.0)
                except ValueError:
                    continue
                out.append((t, int(f[1]), int(f[2])))
        return out

    def peaks(self, t0=0.0, t1=1e18, bar=30720):
        pk, at, over, n = {}, {}, {}, 0
        for t, g, m in self.samples():
            if t0 <= t <= t1:
                n += 1
                if m > pk.get(g, -1):
                    pk[g], at[g] = m, t
                if m > bar:
                    over[g] = over.get(g, 0) + 1
        return {str(g): pk[g] for g in sorted(pk)}, {"samples": n, "over_bar": {str(g): over[g] for g in over},
                                                    "peak_time": {str(g): at[g] for g in at}}


def aer_diff(a, b):
    out = {}
    for d in b:
        for k in ("correctable", "nonfatal", "fatal"):
            x, y = (a.get(d) or {}).get(k), b[d].get(k)
            if x is not None and y is not None and y != x:
                out.setdefault(d, {})[k] = y - x
    return out


# ---------------------------------------------------------------------------------------------------------- the run
def gpu_gate(a):
    """RULES.md: the lock for the whole run, then nvidia-smi compute apps empty (wait), iommu=pt"""
    if "iommu=pt" not in open("/proc/cmdline").read():
        raise SystemExit("BLOCKED: iommu=pt is not on the kernel command line")
    fd = open(LOCK, "a+")
    log("waiting for", LOCK)
    fcntl.flock(fd, fcntl.LOCK_EX)
    log("lock held")
    t0 = now()
    while True:
        busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        if not busy:
            return fd
        if now() - t0 > a.busy_wait_s:
            raise SystemExit("BLOCKED: GPUs busy for %d s: %s" % (a.busy_wait_s, busy))
        log("GPUs busy (another thread?), waiting:", busy.replace("\n", "; "))
        time.sleep(30)


def nonce_ids(rng, n):
    """a unique start: n random ordinary-word tokens (ids of plain text), so no prefix cache can help"""
    words = ["amber", "basalt", "cobalt", "delta", "ember", "fjord", "garnet", "harbor", "indigo", "juniper", "kelp",
             "lumen", "maple", "nectar", "onyx", "pumice", "quartz", "russet", "sable", "tundra", "umber", "violet"]
    s = " ".join(rng.choice(words) + str(rng.randint(0, 9999)) for _ in range(n))
    return tok().encode(s, add_special_tokens=False).ids


def code_pin(a):
    """--pin-repo: refuse unless the work tree is clean (and HEAD == --pin-sha-file); record commit + lib/bin sha256"""
    if not a.pin_repo:
        return None
    r = pathlib.Path(a.pin_repo)
    head = subprocess.run(["git", "-C", str(r), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(r), "status", "--porcelain"], capture_output=True, text=True).stdout
    if dirty.strip():
        raise SystemExit("REFUSED: %s has uncommitted files" % r)
    if a.pin_sha_file:
        want = open(a.pin_sha_file).read().strip()
        if head != want:
            raise SystemExit("REFUSED: HEAD %s is not the pinned commit %s (%s)" % (head, want, a.pin_sha_file))
    sha = lambda f: (subprocess.run(["sha256sum", str(f)], capture_output=True, text=True).stdout.split() or ["missing"])[0]  # noqa: E731
    return {"repo": str(r), "head": head, "lib1cat_sm70.so": sha(r / "build/cpp/lib1cat_sm70.so"),
            "onecat": sha(r / "crates/target/release/onecat")}


COMM_RE = re.compile(r"^\[A[0-9]+\] Comm +:.*$", re.M)
COMM_OK = re.compile(r"Comm +: pcie_host_mapped_ll +\[ACTIVE")


class CommCheck(threading.Thread):
    """GATE 2 cond 5: the startup plan must show "[A4] Comm : pcie_host_mapped_ll [ACTIVE]" (any other [A*] Comm line,
    or none within --comm-timeout s -> kill, rc 97); same rule as ft-step.sh 'comm'"""

    def __init__(self, path, timeout, on_trip):
        super().__init__(daemon=True)
        self.path, self.timeout, self.on_trip = path, timeout, on_trip
        self.ok, self.line, self.why, self.halt = False, None, "", False

    def run(self):
        t0 = now()
        while not self.halt:
            try:
                txt = open(self.path, errors="replace").read()
            except OSError:
                txt = ""
            m = COMM_RE.search(re.sub(r"\x1b\[[0-9;]*m", "", txt))
            if m:
                self.line = m.group(0)
                if COMM_OK.search(self.line):
                    self.ok = True
                    log("comm OK:", self.line)
                else:
                    self.why = "wrong comm backend: " + self.line
                    self.on_trip()
                return
            if now() - t0 > self.timeout:
                self.why = "no [A*] Comm line after %d s" % self.timeout
                self.on_trip()
                return
            time.sleep(1)


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError, TypeError):
        return False


def compute_apps():
    return subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def wait_quiet(eng, check_gpu, limit_s=900):
    """never hand the lock back while the engine's process group or any GPU compute app is alive"""
    pg = eng.p.pid if eng.p is not None else None
    t0 = now()
    while (pg and group_alive(pg)) or (check_gpu and compute_apps()):
        log("waiting for engine processes / GPU apps to exit:", compute_apps().replace("\n", "; "))
        if pg and group_alive(pg):
            try:
                os.killpg(pg, signal.SIGKILL)
            except OSError:
                pass
        if now() - t0 > limit_s:
            log("STILL BUSY after %d s - lock kept until this process exits" % limit_s)
            t0 = now()
        time.sleep(5)


def run(a):
    run_dir = pathlib.Path(a.out or (EVAL / "runs" / a.name)).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    phases = a.phases.split(",")
    prompts = load_prompts()
    R = {"name": a.name, "kind": a.kind, "argv": sys.argv, "host": os.uname().nodename,
         "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "phases": {}, "marks": {},
         "env_onecat": {k: v for k, v in os.environ.items() if k.startswith(("ONECAT_", "NCCL_", "CUDA_", "OPTB_"))},
         "launch": getattr(a, "launch", None), "vram_ms": a.vram_ms}
    if a.kind == "maya":
        R["bin_sha256"] = subprocess.run(["sha256sum", a.bin], capture_output=True, text=True).stdout.split()[0]
        R["set"] = a.set
    R["pin"] = code_pin(a)
    runid = "eval-%s-%s" % (a.name, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    gate3 = None
    if a.gate3:
        gate3 = Gate3Watcher(runid, run_dir / "gate3.log", lambda: trip("GATE 3 watcher"),
                             root=a.gate3_root, snaps=a.gate3_dir, journal=a.gate3_root == "/sys/bus/pci/devices")
        why = gate3.preflight()
        if why:
            R["refused"] = why
            json.dump(R, open(run_dir / "run.json", "w"))
            log("REFUSED:", why)
            return 99 if "BLOCKED" in why else 98
    lockfd = None if a.no_lock else gpu_gate(a)
    # goal (tools/optb/goal): an optional environment check under the lock, before the engine starts; a refusal
    # string ends the run here (rc 96, lock released, nothing started)
    if getattr(a, "pre_hook", None):
        why = a.pre_hook(R)
        if why:
            R["refused"] = why
            json.dump(R, open(run_dir / "run.json", "w"))
            log("REFUSED:", why)
            if lockfd:
                lockfd.close()
            return 96
    devs = pcie_chain()
    eng = MayaEngine(a, run_dir) if a.kind == "maya" else OpenAIEngine(a, run_dir)
    vram = VramCsv(run_dir / "vram-100ms.csv", a.vram_ms)
    tripped = threading.Event()
    trip_why = []

    def trip(src="AER/Xid guard"):
        trip_why.append(src)
        tripped.set()
        log("GUARD (%s): killing the engine" % src)
        if eng.p is not None:
            kill_tree(eng.p)

    guard = AerGuard(devs, lambda: trip("AER/Xid guard"))
    (run_dir / "aer_before.txt").write_text(json.dumps(guard.before, indent=1) + "\nlast Xid: " + guard.xid0 +
                                            "\n\n" + kernel_tail())
    guard.start()
    if gate3:
        gate3.start()
    comm = None
    if a.comm_check:
        (run_dir / "engine.log").touch()
        comm = CommCheck(run_dir / "engine.log", a.comm_timeout, lambda: trip("comm check"))
        comm.start()
    rss = RssSampler(lambda: eng.p.pid if eng.p is not None else getattr(a, "pid", None))
    rss.start()
    try:
        t = now()
        eng.start()
        R["marks"]["load"] = [t, now()]
        R["load_s"] = eng.load_s
        R["engine_info"] = eng.info[-80:]
        log("engine ready in %.0f s" % eng.load_s)
        if comm:
            while comm.is_alive() and not tripped.is_set():
                time.sleep(0.5)
        for ph in phases:
            if tripped.is_set():
                break
            t = now()
            log("phase", ph)
            R["phases"][ph] = PHASES[ph](a, eng, prompts, run_dir)
            R["marks"][ph] = [t, now()]
            json.dump(R, open(run_dir / "run.json", "w"))
    except Exception as e:     # (kept in run.json: a failed run is evidence too)
        R["error"] = "%s: %s" % (type(e).__name__, e)
        log("ERROR", R["error"])
    finally:
        eng.stop()
        wait_quiet(eng, check_gpu=not a.no_lock)
        if getattr(a, "post_hook", None):        # goal: end-of-run environment record (engine gone, lock held)
            try:
                a.post_hook(R)
            except Exception as e:
                R["post_hook_error"] = "%s: %s" % (type(e).__name__, e)
        guard.halt = True
        if gate3:
            gate3.halt = True
        if comm:
            comm.halt = True
        rss.halt = True
        time.sleep(1.5)
        vram.stop()
        after = aer_snapshot(devs)
        (run_dir / "aer_after.txt").write_text(json.dumps(after, indent=1) + "\nlast Xid: " + last_xid() + "\n\n" +
                                               kernel_tail())
        R["aer"] = {"devices": devs, "diff": aer_diff(guard.before, after), "xid_before": guard.xid0,
                    "xid_after": last_xid(), "tripped": guard.tripped}
        R["gate3"] = gate3.summary() if gate3 else None
        R["comm"] = {"ok": comm.ok, "line": comm.line, "why": comm.why} if comm else None
        R["killed_by"] = trip_why
        R["blocked"] = bool(guard.tripped) or bool(gate3 and gate3.blocked)
        R["vram_peak_mib"] = {k: vram.peaks(*v)[0] for k, v in R["marks"].items()}
        R["vram_peak_mib"]["all"], R["vram_detail"] = vram.peaks()
        R["rss_peak_kib"] = {k: rss.peak(*v) for k, v in R["marks"].items()}
        R["rss_peak_kib"]["all"] = rss.peak()
        R["rss_vmhwm_max_kib"] = getattr(rss, "hwm", None)
        R["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
        json.dump(R, open(run_dir / "run.json", "w"))
        if lockfd:
            lockfd.close()
    write_report(run_dir, R)
    rc = 99 if R["blocked"] else (gate3.rc if gate3 and gate3.rc else
                                  (97 if comm and not comm.ok else (1 if "error" in R else 0)))
    log("wrote", run_dir / "run.json", "and report.md", "rc", rc, "BLOCKED" if R["blocked"] else "")
    return rc


def ph_correct(a, eng, prompts, run_dir):
    out = {}
    for p in prompts:
        r = eng.gen(p["ids"], p["gen"], logprobs=TOPK, spec=0)
        r["text"] = detok([x for x in r["tokens"] if x is not None]) if r["tokens"] and None not in r["tokens"] \
            else r.get("text", "")
        if p["needle"]:
            r["needle_found"] = p["needle"] in r["text"]
        out[p["key"]] = r
        log("  %-16s %4d tokens %s" % (p["key"], len(r["tokens"]), repr(r["text"][:70])))
    return out


def forced_rows(eng, ctx, cont, positions):
    rows = []
    for j in positions:
        r = eng.gen(ctx + cont[:j], 1, logprobs=TOPK, spec=0)
        row = r["rows"][0] if r["rows"] else None
        rows.append({"pos": j, "target": cont[j] if j < len(cont) else None, "row": row, "error": r.get("error"),
                     "ttft": (r["t_first"] - r["t_submit"]) if r["t_first"] else None})
    return rows


def ph_forced(a, eng, prompts, run_dir):
    """teacher-forced rows on a fixed continuation (--forced-from RUN's greedy tokens, else this run's own).
    Rows 0..m (m = tokens this run's greedy answer shares with the continuation) are this run's own greedy rows - the
    same contexts - unless --forced-all; only positions past the first divergence cost a request."""
    src = json.load(open(pathlib.Path(a.forced_from) / "run.json")) if a.forced_from else None
    own = json.load(open(run_dir / "run.json"))["phases"].get("correct", {})
    out = {"forced_from": str(pathlib.Path(a.forced_from).resolve()) if a.forced_from else "self",
           "forced_all": a.forced_all, "prompts": {}}
    sent = 0
    for p in prompts:
        cont = (src["phases"]["correct"] if src else own)[p["key"]]["tokens"]
        cont = [x for x in cont if x is not None]
        n = min(a.forced_n, len(cont))
        mine = own.get(p["key"], {})
        m = 0
        if not a.forced_all and mine:
            tk = mine.get("tokens", [])
            while m < min(len(tk), n) and tk[m] == cont[m]:
                m += 1
        reuse = [] if a.forced_all else [
            {"pos": j, "target": cont[j] if j < len(cont) else None, "row": mine["rows"][j], "error": None,
             "ttft": None, "from_greedy": True} for j in range(min(m + 1, n, len(mine.get("rows", []))))]
        rows = reuse + forced_rows(eng, p["ids"], cont, range(len(reuse), n))
        sent += n - len(reuse)
        out["prompts"][p["key"]] = {"cont": cont[:n], "rows": rows, "greedy_rows_reused": len(reuse)}
        log("  %-16s %d positions (%d from the greedy rows, %d requests)" % (p["key"], n, len(reuse), n - len(reuse)))
    out["requests"] = sent
    return out


def ph_ppl(a, eng, prompts, run_dir):
    # m3 (CHECKPOINT-5 E3): --ppl-set DIR reads EVAL/DIR/ppl.ids + ppl.json instead of EVAL/ppl
    seqs = read_ids(EVAL / a.ppl_set / "ppl.ids")
    meta = json.load(open(EVAL / a.ppl_set / "ppl.json"))
    out = []
    for s, m in zip(seqs, meta):
        rows = forced_rows(eng, s[:1], s[1:], range(0, len(s) - 1, a.ppl_stride))
        out.append({"source": m["source"], "offset": m["token_offset"], "stride": a.ppl_stride, "rows": rows})
        log("  %-30s %d positions" % (m["source"], len(rows)))
    return out


def row_problems(row):
    """non-finite / impossible values in a row: None (JSON null = NaN/inf from serde), inf, > 0, top-k mass > 1"""
    bad = []
    if row is None:
        return ["no row"]
    vals = [row.get("lp")] + [t[2] for t in row.get("top", [])]
    for v in vals:
        if v is None or not math.isfinite(v):
            bad.append("non-finite %r" % (v,))
        elif v > 1e-6:
            bad.append("logprob > 0: %g" % v)
    fin = [t[2] for t in row.get("top", []) if t[2] is not None and math.isfinite(t[2])]
    if fin and sum(math.exp(v) for v in fin) > 1.0 + 1e-4:
        bad.append("top-k mass %.6f > 1" % sum(math.exp(v) for v in fin))
    if not row.get("top"):
        bad.append("empty top list")
    return bad


def ph_sweep(a, eng, prompts, run_dir):
    """prompt-length sweep (sweep/sweep.ids: 1..64 and odd lengths up to 8K around chunk sizes): a.sweep_n greedy
    tokens with top-20 each; flags non-finite/impossible logprobs, errors, empty answers; each length twice in a row
    (a.sweep_reps) to see same-process repeatability at every length"""
    # m3 (V7, CHECKPOINT-4 B.3): --sweep-set DIR picks EVAL/DIR/sweep.{ids,json}; sweep.json may carry "n" (tokens
    # per length, else --sweep-n); --sweep-passes P runs the WHOLE set P times in this process and marks each later
    # pass's length bit-identical (tokens + every top-20 row) or not against pass 1 ("pass_vs_first_bit_identical").
    sdir = EVAL / getattr(a, "sweep_set", "sweep")
    seqs = read_ids(sdir / "sweep.ids")
    sj = json.load(open(sdir / "sweep.json"))
    lens, ns = sj["lengths"], sj.get("n")
    out = []
    first = {}
    for ps in range(getattr(a, "sweep_passes", 1)):
      for i, (L, ids) in enumerate(zip(lens, seqs)):
        if a.sweep_max and L > a.sweep_max:
            continue
        n_tok = ns[i] if ns else a.sweep_n
        reps = []
        for rep in range(a.sweep_reps):
            r = eng.gen(ids, n_tok, logprobs=TOPK, spec=0)
            probs = []
            for k, row in enumerate(r["rows"]):
                probs += ["step %d: %s" % (k, x) for x in row_problems(row)]
            if r.get("error"):
                probs.append("error: " + str(r["error"])[:300])
            if not r["tokens"]:
                probs.append("no tokens")
            reps.append({"tokens": r["tokens"], "rows": r["rows"], "problems": probs,
                         "ttft_s": (r["t_first"] - r["t_submit"]) if r.get("t_first") else None})
        same = all(x["tokens"] == reps[0]["tokens"] and rows_bitwise(x["rows"], reps[0]["rows"])[0] ==
                   len(reps[0]["rows"]) for x in reps[1:])
        e = {"len": L, "reps": reps, "problems": sorted({p for x in reps for p in x["problems"]}),
             "repeat_bit_identical": same, "pass": ps, "n": n_tok}
        if ps == 0:
            first[i] = reps[0]
        else:
            f = first[i]
            e["pass_vs_first_bit_identical"] = (reps[0]["tokens"] == f["tokens"] and
                                                rows_bitwise(reps[0]["rows"], f["rows"])[0] == len(f["rows"]))
        out.append(e)
        log("  pass %d len %5d n %3d  %s%s%s" % (ps, L, n_tok, "OK" if not e["problems"] else "PROBLEMS: " +
                                                "; ".join(e["problems"][:3]), "" if same else "  (repeat differs)",
                                                "" if e.get("pass_vs_first_bit_identical", True) else
                                                "  (DIFFERS from pass 0)"))
        if getattr(a, "sweep_stop", False) and (e["problems"] or not e.get("pass_vs_first_bit_identical", True)):
            log("  SWEEP STOP at pass %d len %d (--sweep-stop: first problem / pass difference)" % (ps, L))
            return out
    return out


def ph_needle65k(a, eng, prompts, run_dir):
    """~65K-token needle (long/needle65k-dXX.ids, one passphrase per depth); --needle-depths 10,50,90"""
    # m3 (V1b/V1c): --needle-set DIR reads EVAL/DIR/manifest.json and runs EVERY entry; an entry may list several
    # "needles" (found = all of them in the answer, "found_each" per needle) or none (just run, e.g. prompt 19)
    nset = getattr(a, "needle_set", "long")
    man = json.load(open(EVAL / nset / "manifest.json"))
    want = {int(x) for x in a.needle_depths.split(",")}
    out = []
    for m in man:
        if nset == "long" and int(round(m["depth"] * 100)) not in want:
            continue
        ids = read_ids(EVAL / nset / m["file"])[0]
        hit0 = eng.prefix_hit_tokens() if hasattr(eng, "prefix_hit_tokens") else None
        # m3 (CHECKPOINT-5 A2.5 speed): an entry may set "ban_eos": true and "logprobs": -1 (no top-20 rows)
        r = eng.gen(ids, m["gen"], logprobs=m.get("logprobs", TOPK), spec=0, ban_eos=bool(m.get("ban_eos")))
        hit1 = eng.prefix_hit_tokens() if hit0 is not None else None
        u = r.get("usage") or {}
        cached = {"status_hit_tokens_delta": (hit1 - hit0) if hit0 is not None and hit1 is not None else None,
                  "usage_cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}
        text = detok([x for x in r["tokens"] if x is not None]) if r["tokens"] and None not in r["tokens"] \
            else r.get("text", "")
        probs = [x for row in r["rows"] for x in row_problems(row)]
        nl = m.get("needles", [m["needle"]] if "needle" in m else [])
        e = {"file": m["file"], "depth": m["depth"], "prompt_tokens": len(ids), "needle": m.get("needle"), "text": text,
             "needles": nl, "found_each": [x in text for x in nl],
             "found": all(x in text for x in nl) if nl else None, "error": r.get("error"), "problems": probs,
             "tokens": r["tokens"], "rows": r["rows"],
             "ttft_s": (r["t_first"] - r["t_submit"]) if r.get("t_first") else None, "cached": cached,
             "decode_tps": ((len(r["tokens"]) - 1) / (r["t_last"] - r["t_first"]))
             if r.get("t_first") and r.get("t_last") and len(r["tokens"]) > 1 and r["t_last"] > r["t_first"] else None}
        out.append(e)
        log("  %s (%d tokens) depth %s: %s  found=%s %s  cached %s/%s  decode %s tok/s (%d tokens)  TTFT %s s%s" % (
            m["file"], len(ids), m["depth"], repr(text[:120]), e["found"], e["found_each"],
            cached["status_hit_tokens_delta"], cached["usage_cached_tokens"], f(e["decode_tps"], 2), len(r["tokens"]),
                                                            f(e["ttft_s"], 1), "  ERROR " + str(e["error"])[:200]
                                                            if e["error"] else ""))
    return out


def speed_stats(r):
    n = len(r["tokens"])
    d = (r["t_last"] - r["t_first"]) if r.get("t_first") and r.get("t_last") else None
    s = {"tokens": n, "ttft_s": (r["t_first"] - r["t_submit"]) if r.get("t_first") else None,
         "decode_tps": (n - 1) / d if d and n > 1 else None, "prompt_len": r["prompt_len"], "error": r.get("error")}
    if r.get("done"):
        dn = r["done"]
        s["engine_decode_tps"] = 1000.0 * dn["generated"] / dn["decode_ms"] if dn["decode_ms"] > 0 else None
        s["engine_prompt_tps"] = (1000.0 * (dn["prompt"] - dn["reused"]) / dn["prompt_ms"]) if dn["prompt_ms"] > 0 \
            else None
        s["drafts"] = "%d/%d" % (dn["accepted"], dn["offered"])
        s["experts_vram"] = "%d/%d" % (dn["hits"], dn["lookups"])
    return s


def ph_speed1(a, eng, prompts, run_dir):
    P = {p["key"]: p for p in prompts}
    out = []
    variants = [("engine default", {})]
    if eng.kind == "maya":
        variants.append(("spec=0", {"spec": 0}))
    eng.gen(P["01-en-explain"]["ids"], 32, logprobs=-1, ban_eos=True)       # warm-up
    for label, opt in variants:
        for k in SPEED1_PROMPTS:
            r = eng.gen(P[k]["ids"], a.speed_n, logprobs=-1, ban_eos=True, **opt)
            s = dict(speed_stats(r), prompt=k, variant=label)
            out.append(s)
            log("  %-15s %-16s %4d tok  %6.1f tok/s" % (label, k, s["tokens"], s["decode_tps"] or 0))
    return out


def ph_speed4(a, eng, prompts, run_dir):
    if eng.kind == "maya" and not eng.multi:
        return {"skipped": "maya engine started without --parallel 4"}
    P = {p["key"]: p for p in prompts}
    out = []
    variants = [("engine default", {})]
    if eng.kind == "maya":
        variants.append(("spec=0", {"spec": 0}))
    for label, opt in variants:
        for rep in range(2):
            rs = eng.gen_many([(P[k]["ids"], a.speed_n, dict(logprobs=-1, ban_eos=True, **opt))
                               for k in SPEED4_PROMPTS])
            per = [speed_stats(r) for r in rs]
            t0 = min(r["t_first"] for r in rs if r.get("t_first"))
            t1 = max(r["t_last"] for r in rs if r.get("t_last"))
            agg = sum(len(r["tokens"]) - 1 for r in rs) / (t1 - t0)
            out.append({"variant": label, "rep": rep, "aggregate_tps": agg, "per_stream": per,
                        "mean_stream_tps": sum(x["decode_tps"] or 0 for x in per) / len(per)})
            log("  %-15s rep %d  aggregate %.1f tok/s  per stream %s" % (
                label, rep, agg, " ".join("%.1f" % (x["decode_tps"] or 0) for x in per)))
    return out


def ph_prefill(a, eng, prompts, run_dir):
    texts = "\n\n".join((EVAL / "texts" / f).read_text(encoding="utf-8")
                        for f in ("GPL-3", "MPL-2.0", "Apache-2.0", "textwrap.py", "heapq.py", "decoder.py"))
    body = tok().encode(texts, add_special_tokens=False).ids
    while len(body) < 33000:
        body = body + body
    rng = random.Random(int(now()))
    sizes = [2048, 8192] + ([16384, 32768] if a.long else [])
    out = []
    eng.gen(nonce_ids(rng, 40) + body[:512], 1, logprobs=-1)        # warm-up
    for n in sizes:
        for rep in range(2):
            nz = nonce_ids(rng, 24)
            ids = (nz + body[len(nz):n])[:n]
            r = eng.gen(ids, 1, logprobs=-1)
            s = speed_stats(r)
            s["prefill_tps"] = n / s["ttft_s"] if s["ttft_s"] else None
            s["size"], s["rep"] = n, rep
            out.append(s)
            log("  prompt %6d rep %d  TTFT %.2f s  %.0f tok/s%s" % (
                n, rep, s["ttft_s"] or 0, s["prefill_tps"] or 0,
                ("  (engine %.0f)" % s["engine_prompt_tps"]) if s.get("engine_prompt_tps") else ""))
    return out


def mt_tokenize(msgs):
    """Mia's encoding.encode_messages (chat mode) tokenised like mkprompts.tokenize_prompt (control-token spans by id,
    the text between them with the plain tokenizer, added tokens removed)"""
    global _MT
    if "_MT" not in globals():
        from tokenizers import Tokenizer
        sys.path.insert(0, str(EVAL / "vendor"))
        import encoding as enc  # noqa: E402  (Mia's encoding.py, stdlib only)
        raw = json.load(open(TOKJ, encoding="utf-8"))
        special = {t["content"]: t["id"] for t in raw["added_tokens"]}
        pj = dict(raw, added_tokens=[], padding=None, truncation=None)
        plain = Tokenizer.from_str(json.dumps(pj, ensure_ascii=False))
        plain = plain.compile() if hasattr(plain, "compile") else plain
        _MT = (enc, special, plain)
    enc, special, plain = _MT
    prompt = enc.encode_messages(msgs, thinking_mode="chat")
    ids, cur = [], 0
    for st, en in prompt.special_spans:
        if st > cur:
            ids += plain.encode(prompt[cur:st], add_special_tokens=False).ids
        ids.append(special[prompt[st:en]])
        cur = en
    if cur < len(prompt):
        ids += plain.encode(prompt[cur:], add_special_tokens=False).ids
    return ids, special


def ph_multiturn(a, eng, prompts, run_dir):
    """m3 V8 (CHECKPOINT-4 B.3): --mt-set DIR reads EVAL/DIR/mt.json {"conversations": [{"name", "gen", "turns": [user
    text...], "facts": [strings the LAST answer must hold]}]}. Each turn's prompt = Mia's chat template over the user
    turns and the engine's OWN earlier answers (decoded text before the end token). Logs per turn: prompt ids (also
    written to RUN/mt-prompts/NAME-tTURN.ids), tokens, top-20 rows, cached tokens (status delta + usage)."""
    spec = json.load(open(EVAL / a.mt_set / "mt.json"))
    pdir = run_dir / "mt-prompts"
    pdir.mkdir(exist_ok=True)
    out = []
    for cv in spec["conversations"]:
        msgs, turns = [], []
        for ti, utext in enumerate(cv["turns"]):
            msgs.append({"role": "user", "content": utext})
            ids, special = mt_tokenize(msgs)
            (pdir / ("%s-t%d.ids" % (cv["name"], ti + 1))).write_text(",".join(map(str, ids)) + "\n")
            hit0 = eng.prefix_hit_tokens() if hasattr(eng, "prefix_hit_tokens") else None
            r = eng.gen(ids, cv["gen"], logprobs=TOPK, spec=0)
            hit1 = eng.prefix_hit_tokens() if hit0 is not None else None
            u = r.get("usage") or {}
            toks = [x for x in r["tokens"] if x is not None]
            stops = {special.get("<｜end▁of▁sentence｜>")}
            body = toks[:next((i for i, x in enumerate(toks) if x in stops), len(toks))]
            text = detok(body)
            msgs.append({"role": "assistant", "content": text})
            t = {"turn": ti + 1, "prompt_tokens": len(ids), "user": utext, "answer": text, "tokens": r["tokens"],
                 "rows": r["rows"], "error": r.get("error"), "ended": len(body) < len(toks),
                 "problems": [x for row in r["rows"] for x in row_problems(row)],
                 "cached": {"status_hit_tokens_delta": (hit1 - hit0) if hit0 is not None and hit1 is not None else None,
                            "usage_cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens")},
                 "ttft_s": (r["t_first"] - r["t_submit"]) if r.get("t_first") else None}
            turns.append(t)
            log("  %s turn %d (%d prompt tokens, cached %s/%s): %s%s" % (
                cv["name"], ti + 1, len(ids), t["cached"]["status_hit_tokens_delta"], t["cached"]["usage_cached_tokens"],
                repr(text[:160]), "  ERROR " + str(t["error"])[:200] if t["error"] else ""))
        last = turns[-1]["answer"]
        found = [f in last for f in cv.get("facts", [])]
        out.append({"name": cv["name"], "turns": turns, "facts": cv.get("facts", []), "found_each": found,
                    "found": all(found) if found else None})
        log("  %s: facts %s found %s" % (cv["name"], cv.get("facts"), found))
    return out


PHASES = {"correct": ph_correct, "forced": ph_forced, "ppl": ph_ppl, "speed1": ph_speed1, "speed4": ph_speed4,
          "prefill": ph_prefill, "sweep": ph_sweep, "needle65k": ph_needle65k, "multiturn": ph_multiturn}


# ---------------------------------------------------------------------------------------------------------- metrics
def row_dist(row, by_id):
    """top-k of a row as {key: logprob}; key = token id, or its text when one side has no ids (max-merged, as the
    OpenAI server merges tokens that decode to the same text)"""
    d = {}
    for i, s, v in row["top"]:
        if v is None or not math.isfinite(v):
            continue
        if by_id:
            k = i
        else:
            k = s if s is not None else piece(i)
        if k not in d or v > d[k]:
            d[k] = v
    return d


def has_ids(run_rows):
    return all(t[0] is not None for r in run_rows if r for t in r["top"][:1])


def kl_topk(P, Q):
    """KL(P||Q) from two top-k lists (logprobs). Q's missing entries get min(Q's k-th prob, Q's leftover mass) - an
    upper bound for that probability, so the estimate leans low; the leftover masses are one more bucket."""
    p = {k: math.exp(v) for k, v in P.items()}
    q_known = {k: math.exp(v) for k, v in Q.items()}
    q_rest_all = max(0.0, 1.0 - sum(q_known.values()))
    q_floor = min(min(q_known.values()) if q_known else 1e-9, q_rest_all) or 1e-12
    kl, qsum = 0.0, 0.0
    for k, pk in p.items():
        qk = q_known.get(k, q_floor)
        qsum += qk
        kl += pk * (math.log(pk) - math.log(max(qk, 1e-12)))
    pr = max(0.0, 1.0 - sum(p.values()))
    qr = max(1e-9, 1.0 - qsum)
    if pr > 1e-9:
        kl += pr * (math.log(pr) - math.log(qr))
    return max(kl, 0.0)


def top1(d):
    return max(d.items(), key=lambda x: x[1])[0] if d else None


def q(xs, f):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    return xs[min(len(xs) - 1, int(f * len(xs)))]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def compare_rows(ref_rows, test_rows, by_id, targets=None):
    """position-aligned rows -> agreement and KL stats"""
    kls, agree, n, dl, tgt_lp_r, tgt_lp_t = [], 0, 0, [], [], []
    for k, (r, t) in enumerate(zip(ref_rows, test_rows)):
        if not r or not t or not r["top"] or not t["top"]:
            continue
        P, Q = row_dist(r, by_id), row_dist(t, by_id)
        n += 1
        a1 = top1(P)
        agree += a1 == top1(Q)
        kls.append(kl_topk(P, Q))
        if a1 in Q:
            dl.append(abs(P[a1] - Q[a1]))
    return {"positions": n, "top1_agree": agree / n if n else None, "kl_mean": mean(kls), "kl_median": q(kls, 0.5),
            "kl_p95": q(kls, 0.95), "kl_max": max(kls) if kls else None, "abs_dlogprob_ref_top1_mean": mean(dl)}


def capped_nll(rows, by_id):
    """mean NLL of each row's target: its logprob if in the top-k, else the k-th logprob (lower bound); + coverage"""
    nll, hit = [], 0
    for x in rows:
        row, tgt = x["row"], x["target"]
        if not row or tgt is None or not row["top"]:
            continue
        d = row_dist(row, by_id)
        key = tgt if by_id else piece(tgt)
        if key in d:
            hit += 1
            nll.append(-d[key])
        else:
            nll.append(-min(d.values()))
    return {"n": len(nll), "capped_nll": mean(nll), "capped_ppl": math.exp(mean(nll)) if nll else None,
            "target_in_top20": hit / len(nll) if nll else None}


def run_has_ids(R):
    # m3 fix (2026-12-19, E3): look at the first row of ANY phase that holds rows (correct, then ppl, forced,
    # needle65k); before, a run without a "correct" phase defaulted to "ids present", and with a server whose top-k
    # carries text only every ppl target then counted as a miss capped at the top-1 logprob (wrong low PPL)
    ph = R["phases"]
    rows = [row for r in (ph.get("correct") or {}).values() for row in r.get("rows", [])]
    rows += [x["row"] for s in (ph.get("ppl") or []) for x in s.get("rows", [])]
    rows += [x["row"] for p in ((ph.get("forced") or {}).get("prompts") or {}).values() for x in p.get("rows", [])]
    rows += [row for e in (ph.get("needle65k") or []) if isinstance(e, dict) for row in e.get("rows", [])]
    for row in rows:
        if row and row.get("top"):
            return row["top"][0][0] is not None
    return True


def row_key(row):
    """a row as an exactly comparable value: chosen token, its logprob, the top-k as sorted (key, value) pairs"""
    if row is None:
        return None
    return (row.get("tok"), row.get("lp"),
            tuple(sorted(((repr(i if i is not None else s), v) for i, s, v in row.get("top", [])))))


def rows_bitwise(ra, rb):
    """(identical rows, rows compared, max |dlogprob| over shared keys, first non-identical index)"""
    ident, n, mx, first = 0, 0, 0.0, None
    for k, (x, y) in enumerate(zip(ra, rb)):
        if x is None or y is None:
            continue
        n += 1
        if row_key(x) == row_key(y):
            ident += 1
            continue
        if first is None:
            first = k
        dx = {repr(i if i is not None else s_): v for i, s_, v in x.get("top", [])}
        dy = {repr(i if i is not None else s_): v for i, s_, v in y.get("top", [])}
        for kk in set(dx) & set(dy):
            if dx[kk] is not None and dy[kk] is not None:
                mx = max(mx, abs(dx[kk] - dy[kk]))
    return ident, n, mx, first


def bit_identity(A, B):
    """run-to-run bit identity of the top-20 rows: greedy rows while both runs chose the same tokens, forced and
    ppl rows (same contexts by construction), sweep rows"""
    res = {"greedy": {}, "totals": {}}
    tot = {"identical": 0, "compared": 0, "max_abs_dlogprob": 0.0}

    def add(name, ra, rb):
        i, n, mx, first = rows_bitwise(ra, rb)
        tot["identical"] += i
        tot["compared"] += n
        tot["max_abs_dlogprob"] = max(tot["max_abs_dlogprob"], mx)
        return {"identical": i, "compared": n, "max_abs_dlogprob": mx, "first_nonidentical": first}

    pa, pb = A["phases"].get("correct", {}), B["phases"].get("correct", {})
    for k in pa:
        if k not in pb:
            continue
        ta, tb = pa[k]["tokens"], pb[k]["tokens"]
        m = 0
        while m < min(len(ta), len(tb)) and ta[m] == tb[m]:
            m += 1
        e = add("greedy " + k, pa[k]["rows"][:m + 1], pb[k]["rows"][:m + 1])
        e["first_token_divergence"] = None if (m == len(ta) == len(tb)) else m
        res["greedy"][k] = e
    fa, fb = A["phases"].get("forced"), B["phases"].get("forced")
    # m3 (V4): A forced on its own greedy ("self") and B forced --forced-from A have different forced_from strings
    # but the same contexts; compare whenever every shared prompt's forced continuation is the same token list.
    same_cont = bool(fa and fb) and all(fa["prompts"][k].get("cont") == fb["prompts"][k].get("cont")
                                        for k in fa["prompts"] if k in fb["prompts"])
    if fa and fb and (fa.get("forced_from") == fb.get("forced_from") or same_cont):
        ra, rb = [], []
        for k in fa["prompts"]:
            if k in fb["prompts"]:
                n = min(len(fa["prompts"][k]["rows"]), len(fb["prompts"][k]["rows"]))
                ra += [x["row"] for x in fa["prompts"][k]["rows"][:n]]
                rb += [x["row"] for x in fb["prompts"][k]["rows"][:n]]
        res["forced"] = add("forced", ra, rb)
    la, lb = A["phases"].get("ppl"), B["phases"].get("ppl")
    if la and lb:
        res["ppl"] = add("ppl", [x["row"] for s_ in la for x in s_["rows"]], [x["row"] for s_ in lb for x in s_["rows"]])
    sa, sb = A["phases"].get("sweep"), B["phases"].get("sweep")
    if sa and sb:
        db = {e["len"]: e for e in sb}
        ra, rb, tokdiff = [], [], []
        for e in sa:
            if e["len"] in db:
                x, y = e["reps"][0], db[e["len"]]["reps"][0]
                if x["tokens"] != y["tokens"]:
                    tokdiff.append(e["len"])
                ra += x["rows"]
                rb += y["rows"]
        res["sweep"] = add("sweep", ra, rb)
        res["sweep"]["lengths_with_token_difference"] = tokdiff
    res["totals"] = tot
    res["all_identical"] = tot["compared"] > 0 and tot["identical"] == tot["compared"] and \
        all(v["first_token_divergence"] is None for v in res["greedy"].values())
    return res


DEFAULT_BARS = "kl_mean=0.01,top1=0.97,ppl_delta=0.005"


def ab_verdict(C, bars):
    """CHECKPOINT-1 C thresholds (default): mean KL < 0.01 nats, top-1 > 97 %, capped PPL within +0.5 %"""
    b = dict((k, float(v)) for k, v in (x.split("=") for x in bars.split(",")))
    out = {"bars": b, "checks": {}}
    fo = (C.get("forced") or {}).get("all") or {}
    if "kl_mean" in b and fo.get("kl_mean") is not None:
        out["checks"]["kl_mean"] = {"value": fo["kl_mean"], "bar": "< %g" % b["kl_mean"], "pass": fo["kl_mean"] < b["kl_mean"]}
    if "top1" in b and fo.get("top1_agree") is not None:
        out["checks"]["top1"] = {"value": fo["top1_agree"], "bar": "> %g" % b["top1"], "pass": fo["top1_agree"] > b["top1"]}
    pp = C.get("ppl")
    if "ppl_delta" in b and pp and pp["ref_all"]["capped_ppl"] and pp["test_all"]["capped_ppl"]:
        d = pp["test_all"]["capped_ppl"] / pp["ref_all"]["capped_ppl"] - 1
        pp["capped_ppl_delta"] = d
        out["checks"]["ppl_delta"] = {"value": d, "bar": "<= +%g" % b["ppl_delta"], "pass": d <= b["ppl_delta"]}
    if fo.get("kl_p95") is not None:
        out["kl_p95"] = fo["kl_p95"]
    out["pass"] = bool(out["checks"]) and all(c["pass"] for c in out["checks"].values())
    return out


def compare(a):
    A = json.load(open(pathlib.Path(a.ref) / "run.json"))
    B = json.load(open(pathlib.Path(a.test) / "run.json"))
    by_id = run_has_ids(A) and run_has_ids(B)
    C = {"ref": a.ref, "test": a.test, "key": "token id" if by_id else "decoded token text", "prompts": {}}
    pa, pb = A["phases"].get("correct", {}), B["phases"].get("correct", {})
    man = {p["key"]: p for p in load_prompts()}
    for k in pa:
        if k not in pb:
            continue
        ta, tb = pa[k]["tokens"], pb[k]["tokens"]
        m = 0
        while m < min(len(ta), len(tb)) and ta[m] == tb[m]:
            m += 1
        e = {"greedy_match_prefix": m, "ref_len": len(ta), "test_len": len(tb),
             "greedy_rows_until_divergence": compare_rows(pa[k]["rows"][:m + 1], pb[k]["rows"][:m + 1], by_id),
             "ref_text": pa[k].get("text", ""), "test_text": pb[k].get("text", ""), "kind": man[k]["kind"]}
        if "needle_found" in pa[k] or "needle_found" in pb[k]:
            e["needle_ref"], e["needle_test"] = pa[k].get("needle_found"), pb[k].get("needle_found")
        C["prompts"][k] = e
    fa, fb = A["phases"].get("forced"), B["phases"].get("forced")
    if fa and fb:
        if fa["forced_from"] != fb["forced_from"] and not (
                pathlib.Path(fb["forced_from"]).resolve() == pathlib.Path(a.ref).resolve() and fa["forced_from"] == "self"):
            C["forced_warning"] = "the two runs were forced on different continuations: %s vs %s" % (
                fa["forced_from"], fb["forced_from"])
        allr, allt, per = [], [], {}
        for k in fa["prompts"]:
            if k not in fb["prompts"]:
                continue
            ra = [x["row"] for x in fa["prompts"][k]["rows"]]
            rb = [x["row"] for x in fb["prompts"][k]["rows"]]
            n = min(len(ra), len(rb))
            per[k] = compare_rows(ra[:n], rb[:n], by_id)
            allr += ra[:n]
            allt += rb[:n]
        C["forced"] = {"all": compare_rows(allr, allt, by_id), "per_prompt": per}
        kinds = {}
        for k, v in per.items():
            kinds.setdefault(man[k]["kind"], []).append(k)
        C["forced"]["per_kind"] = {}
        for kd, ks in kinds.items():
            rr, tt = [], []
            for k in ks:
                ra = [x["row"] for x in fa["prompts"][k]["rows"]]
                rb = [x["row"] for x in fb["prompts"][k]["rows"]]
                n = min(len(ra), len(rb))
                rr += ra[:n]
                tt += rb[:n]
            C["forced"]["per_kind"][kd] = compare_rows(rr, tt, by_id)
    la, lb = A["phases"].get("ppl"), B["phases"].get("ppl")
    if la and lb:
        C["ppl"] = {"ref": [], "test": [], "rows": []}
        ra_all, rb_all = [], []
        for sa, sb in zip(la, lb):
            C["ppl"]["ref"].append(dict(capped_nll(sa["rows"], by_id), source=sa["source"]))
            C["ppl"]["test"].append(dict(capped_nll(sb["rows"], by_id), source=sb["source"]))
            ra_all += sa["rows"]
            rb_all += sb["rows"]
        C["ppl"]["ref_all"] = capped_nll(ra_all, by_id)
        C["ppl"]["test_all"] = capped_nll(rb_all, by_id)
        C["ppl"]["rows_vs_ref"] = compare_rows([x["row"] for x in ra_all], [x["row"] for x in rb_all], by_id)
    C["speed"] = {"ref": speed_summary(A), "test": speed_summary(B)}
    C["vram_peak_mib"] = {"ref": A.get("vram_peak_mib", {}).get("all"), "test": B.get("vram_peak_mib", {}).get("all")}
    C["rss_peak_kib"] = {"ref": A.get("rss_peak_kib", {}).get("all"), "test": B.get("rss_peak_kib", {}).get("all")}
    C["aer"] = {"ref": A.get("aer", {}).get("diff"), "test": B.get("aer", {}).get("diff"),
                "blocked": [A.get("blocked"), B.get("blocked")]}
    C["bit_identity"] = bit_identity(A, B)
    C["ab"] = ab_verdict(C, a.bars)
    sa, sb = A["phases"].get("sweep"), B["phases"].get("sweep")
    if sa or sb:
        C["sweep_problems"] = {"ref": {e["len"]: e["problems"] for e in sa or [] if e["problems"]},
                               "test": {e["len"]: e["problems"] for e in sb or [] if e["problems"]}}
    na, nb = A["phases"].get("needle65k"), B["phases"].get("needle65k")
    if na or nb:
        C["needle65k"] = {"ref": [(e["depth"], e["found"]) for e in na or []],
                          "test": [(e["depth"], e["found"]) for e in nb or []]}
    out = pathlib.Path(a.out or (pathlib.Path(a.test) / ("compare-vs-" + pathlib.Path(a.ref).name)))
    out.mkdir(parents=True, exist_ok=True)
    json.dump(C, open(out / "compare.json", "w"), indent=1, ensure_ascii=False)
    (out / "compare.md").write_text(compare_md(A, B, C), encoding="utf-8")
    log("wrote", out / "compare.md")
    return 0


def speed_summary(R):
    s = {}
    ph = R["phases"]
    if isinstance(ph.get("speed1"), list):
        for v in sorted({x["variant"] for x in ph["speed1"]}):
            xs = [x["decode_tps"] for x in ph["speed1"] if x["variant"] == v]
            s["decode1 " + v] = mean(xs)
    if isinstance(ph.get("speed4"), list):
        for v in sorted({x["variant"] for x in ph["speed4"]}):
            s["decode4 aggregate " + v] = mean([x["aggregate_tps"] for x in ph["speed4"] if x["variant"] == v])
            s["decode4 per-stream " + v] = mean([x["mean_stream_tps"] for x in ph["speed4"] if x["variant"] == v])
    if isinstance(ph.get("prefill"), list):
        for n in sorted({x["size"] for x in ph["prefill"]}):
            s["prefill %d" % n] = mean([x["prefill_tps"] for x in ph["prefill"] if x["size"] == n])
    s["load_s"] = R.get("load_s")
    return s


def f(x, d=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return ("%." + str(d) + "f") % x
    return str(x)


def compare_md(A, B, C):
    L = ["# Eval compare: %s (test) vs %s (ref)" % (B["name"], A["name"]), "",
         "Runs: `%s` vs `%s`. Rows matched by %s. KL is KL(ref||test) estimated from the two top-20 lists "
         "(see evalh.py kl_topk). All numbers below come from the two run.json files." % (C["ref"], C["test"], C["key"]),
         ""]
    if C.get("forced_warning"):
        L += ["**WARNING:** " + C["forced_warning"], ""]
    bi = C["bit_identity"]
    t = bi["totals"]
    L += ["## Run-to-run bit identity (top-20 rows, exact)", "",
          "**%s**: %d of %d rows identical, max |dlogprob| on shared entries %s nats." % (
              "ALL IDENTICAL" if bi["all_identical"] else "NOT identical", t["identical"], t["compared"],
              f(t["max_abs_dlogprob"], 6)), "",
          "| part | identical / compared | max abs dlogprob | first non-identical row | first token divergence |",
          "|---|---:|---:|---:|---:|"]
    for k, e in bi["greedy"].items():
        if e["identical"] != e["compared"] or e["first_token_divergence"] is not None:
            L.append("| greedy %s | %d / %d | %s | %s | %s |" % (k, e["identical"], e["compared"],
                                                              f(e["max_abs_dlogprob"], 6), e["first_nonidentical"],
                                                              e["first_token_divergence"]))
    ng = sum(1 for e in bi["greedy"].values() if e["identical"] == e["compared"] and
             e["first_token_divergence"] is None)
    L.append("| greedy, prompts fully identical | %d of %d prompts | | | |" % (ng, len(bi["greedy"])))
    for part in ("forced", "ppl", "sweep"):
        if part in bi:
            e = bi[part]
            L.append("| %s | %d / %d | %s | %s | %s |" % (part, e["identical"], e["compared"],
                                                          f(e["max_abs_dlogprob"], 6), e["first_nonidentical"],
                                                          e.get("lengths_with_token_difference", "")))
    ab = C["ab"]
    L += ["", "## A/B verdict (bars %s)" % ", ".join("%s=%g" % kv for kv in ab["bars"].items()), "",
          "| check | value | bar | result |", "|---|---:|---|---|"]
    for k, c in ab["checks"].items():
        L.append("| %s | %s | %s | %s |" % (k, f(c["value"], 5), c["bar"], "PASS" if c["pass"] else "**FAIL**"))
    L += ["", "KL p95: %s. Overall: **%s**." % (f(ab.get("kl_p95"), 5), "PASS" if ab["pass"] else "FAIL"), ""]
    if C.get("sweep_problems") is not None:
        L += ["## Prompt-length sweep", "", "Lengths with problems (non-finite / impossible logprobs, errors): ref %s, "
              "test %s." % (C["sweep_problems"]["ref"] or "none", C["sweep_problems"]["test"] or "none"), ""]
    if C.get("needle65k"):
        L += ["## 65K needle (depth, found)", "", "ref %s, test %s" % (C["needle65k"]["ref"], C["needle65k"]["test"]),
              ""]
    if "forced" in C:
        a = C["forced"]["all"]
        L += ["## Teacher-forced agreement (same contexts)", "",
              "| slice | positions | top-1 agree | KL mean | KL median | KL p95 | KL max | mean abs dlogprob(ref top-1) |",
              "|---|---:|---:|---:|---:|---:|---:|---:|",
              "| **all** | %d | %s | %s | %s | %s | %s | %s |" % (a["positions"], f(a["top1_agree"]), f(a["kl_mean"], 4),
                                                            f(a["kl_median"], 4), f(a["kl_p95"], 4), f(a["kl_max"], 3),
                                                            f(a["abs_dlogprob_ref_top1_mean"], 4))]
        for kd, a in sorted(C["forced"]["per_kind"].items()):
            L.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (kd, a["positions"], f(a["top1_agree"]),
                                                                  f(a["kl_mean"], 4), f(a["kl_median"], 4),
                                                                  f(a["kl_p95"], 4), f(a["kl_max"], 3),
                                                                  f(a["abs_dlogprob_ref_top1_mean"], 4)))
        L.append("")
    if "ppl" in C:
        L += ["## Perplexity text (teacher-forced, capped at the 20th logprob)", "",
              "| sequence | ref capped PPL | test capped PPL | ref target in top-20 | test target in top-20 |",
              "|---|---:|---:|---:|---:|"]
        for r, t in zip(C["ppl"]["ref"], C["ppl"]["test"]):
            L.append("| %s | %s | %s | %s | %s |" % (r["source"], f(r["capped_ppl"]), f(t["capped_ppl"]),
                                                     f(r["target_in_top20"]), f(t["target_in_top20"])))
        r, t = C["ppl"]["ref_all"], C["ppl"]["test_all"]
        L.append("| **all** | %s | %s | %s | %s |" % (f(r["capped_ppl"]), f(t["capped_ppl"]), f(r["target_in_top20"]),
                                                       f(t["target_in_top20"])))
        v = C["ppl"]["rows_vs_ref"]
        L += ["", "Same rows, test vs ref: top-1 agree %s, KL mean %s, p95 %s." % (
            f(v["top1_agree"]), f(v["kl_mean"], 4), f(v["kl_p95"], 4)), ""]
    L += ["## Free greedy answers", "",
          "| prompt | kind | identical prefix | ref len | test len | top-1 agree before divergence | needle ref/test |",
          "|---|---|---:|---:|---:|---:|---|"]
    for k, e in C["prompts"].items():
        nd = ("%s / %s" % (e.get("needle_ref"), e.get("needle_test"))) if "needle_ref" in e else ""
        L.append("| %s | %s | %d | %d | %d | %s | %s |" % (k, e["kind"], e["greedy_match_prefix"], e["ref_len"],
                                                          e["test_len"],
                                                          f(e["greedy_rows_until_divergence"]["top1_agree"]), nd))
    L += ["", "## Speed (client-side; maya also engine-side in run.json)", "", "| metric | ref | test |", "|---|---:|---:|"]
    keys = list(dict.fromkeys(list(C["speed"]["ref"]) + list(C["speed"]["test"])))
    for k in keys:
        L.append("| %s | %s | %s |" % (k, f(C["speed"]["ref"].get(k), 1), f(C["speed"]["test"].get(k), 1)))
    L += ["", "Peak VRAM MiB per GPU: ref %s, test %s. Peak host RSS: ref %s KiB, test %s KiB." % (
        C["vram_peak_mib"]["ref"], C["vram_peak_mib"]["test"], C["rss_peak_kib"]["ref"], C["rss_peak_kib"]["test"]),
          "AER change: ref %s, test %s. Blocked: %s." % (C["aer"]["ref"] or "none", C["aer"]["test"] or "none",
                                                        C["aer"]["blocked"]), "",
          "## Answers side by side (first 600 characters; judge coherence by reading)", ""]
    for k, e in C["prompts"].items():
        L += ["### %s" % k, "", "ref:", "", "```", e["ref_text"][:600], "```", "", "test:", "", "```",
              e["test_text"][:600], "```", ""]
    return "\n".join(L)


def write_report(run_dir, R):
    L = ["# Eval run %s (%s)" % (R["name"], R["kind"]), "",
         "Started %s, finished %s on %s. Load %s s. Command: `%s`" % (R.get("started"), R.get("finished"), R["host"],
                                                                   f(R.get("load_s"), 0), " ".join(R["argv"])), ""]
    if R.get("error"):
        L += ["**ERROR:** " + R["error"], ""]
    if R.get("blocked"):
        L += ["**BLOCKED: new uncorrectable AER error or Xid during the run** (see run.json aer.tripped)", ""]
    ph = R["phases"]
    if "correct" in ph:
        L += ["## Greedy answers", "", "| prompt | tokens | needle | start of the answer |", "|---|---:|---|---|"]
        for k, r in ph["correct"].items():
            L.append("| %s | %d | %s | %s |" % (k, len(r["tokens"]), r.get("needle_found", ""),
                                                 r.get("text", "")[:90].replace("\n", " ").replace("|", "/")))
        L.append("")
    if "forced" in ph and "correct" in ph and ph["forced"]["forced_from"] == "self":
        # (self-consistency: the decode path's rows vs 1-token prompt reads of the same contexts)
        rr, tt = [], []
        for k, v in ph["forced"]["prompts"].items():
            g = ph["correct"][k]["rows"]
            n = min(len(g), len(v["rows"]))
            rr += g[:n]
            tt += [x["row"] for x in v["rows"][:n]]
        c = compare_rows(rr, tt, run_has_ids(R))
        L += ["Self-consistency (decode steps vs teacher-forced reads of the same contexts): %d positions, top-1 agree "
              "%s, KL mean %s, max %s." % (c["positions"], f(c["top1_agree"]), f(c["kl_mean"], 5), f(c["kl_max"], 4)),
              ""]
    if "ppl" in ph:
        by = run_has_ids(R)
        L += ["## Perplexity text (capped at the 20th logprob)", "", "| sequence | capped PPL | target in top-20 |",
              "|---|---:|---:|"]
        allr = []
        for s in ph["ppl"]:
            c = capped_nll(s["rows"], by)
            allr += s["rows"]
            L.append("| %s @%d | %s | %s |" % (s["source"], s["offset"], f(c["capped_ppl"]), f(c["target_in_top20"])))
        c = capped_nll(allr, by)
        L += ["| **all** | %s | %s |" % (f(c["capped_ppl"]), f(c["target_in_top20"])), ""]
    sp = speed_summary(R)
    L += ["## Speed (client-side)", "", "| metric | value |", "|---|---:|"] + \
         ["| %s | %s |" % (k, f(v, 1)) for k, v in sp.items()] + [""]
    if isinstance(ph.get("speed1"), list):
        L += ["| decode 1-stream | variant | tokens | client tok/s | engine tok/s | drafts | experts in VRAM |",
              "|---|---|---:|---:|---:|---|---|"]
        for x in ph["speed1"]:
            L.append("| %s | %s | %d | %s | %s | %s | %s |" % (x["prompt"], x["variant"], x["tokens"],
                                                             f(x["decode_tps"], 1), f(x.get("engine_decode_tps"), 1),
                                                             x.get("drafts", ""), x.get("experts_vram", "")))
        L.append("")
    if isinstance(ph.get("prefill"), list):
        L += ["| prefill | rep | TTFT s | client tok/s | engine tok/s |", "|---:|---:|---:|---:|---:|"]
        for x in ph["prefill"]:
            L.append("| %d | %d | %s | %s | %s |" % (x["size"], x["rep"], f(x["ttft_s"], 2), f(x["prefill_tps"], 0),
                                                     f(x.get("engine_prompt_tps"), 0)))
        L.append("")
    if isinstance(ph.get("sweep"), list):
        bad = [e for e in ph["sweep"] if e["problems"]]
        nrep = [e["len"] for e in ph["sweep"] if not e["repeat_bit_identical"]]
        L += ["## Prompt-length sweep", "", "%d lengths (%s..%s), %d with problems%s; repeat not bit-identical at: %s." % (
            len(ph["sweep"]), ph["sweep"][0]["len"] if ph["sweep"] else "-", ph["sweep"][-1]["len"] if ph["sweep"] else "-",
            len(bad), (": " + "; ".join("%d: %s" % (e["len"], ", ".join(e["problems"][:2])) for e in bad[:20]))
            if bad else "", nrep or "none"), ""]
    if isinstance(ph.get("needle65k"), list):
        L += ["## 65K needle", "", "| file | prompt tokens | found | TTFT s | answer |", "|---|---:|---|---:|---|"]
        for e in ph["needle65k"]:
            L.append("| %s | %d | %s | %s | %s |" % (e["file"], e["prompt_tokens"], e["found"], f(e["ttft_s"], 1),
                                                     (e["text"] or str(e["error"]))[:80].replace("\n", " ").replace("|", "/")))
        L.append("")
    if R.get("pin"):
        L += ["Code: %s HEAD %s, lib1cat_sm70.so %s, onecat %s." % (R["pin"]["repo"], R["pin"]["head"],
                                                                 R["pin"]["lib1cat_sm70.so"], R["pin"]["onecat"]), ""]
    if R.get("comm") is not None:
        L += ["Comm check: %s (%s)." % ("OK" if R["comm"]["ok"] else "FAILED " + R["comm"]["why"], R["comm"]["line"]), ""]
    if R.get("gate3") is not None:
        g = R["gate3"]
        L += ["GATE 3 watcher: rc %s%s; counter increases %s; switch-B events: %s." % (
            g["rc"], (" (" + g["why"] + ")") if g["why"] else "", g["increases"] or "none",
            "; ".join(g["switchB_events"]) or "none"), ""]
    vd = R.get("vram_detail") or {}
    if vd:
        L += ["VRAM sampling every %s ms: %d samples; samples above 30,720 MiB: %s. Max VmHWM of the engine tree: %s KiB." % (
            R.get("vram_ms", "?"), vd.get("samples", 0), vd.get("over_bar") or "none", R.get("rss_vmhwm_max_kib")), ""]
    L += ["## Resources", "", "| phase | peak VRAM MiB per GPU | peak host RSS GiB |", "|---|---|---:|"]
    for k, v in R.get("vram_peak_mib", {}).items():
        r = (R.get("rss_peak_kib") or {}).get(k)
        L.append("| %s | %s | %s |" % (k, " ".join("%s:%s" % x for x in v.items()), f(r / 2**20, 2) if r else "-"))
    au = R.get("aer", {})
    L += ["", "AER devices: %s. Counter change over the run: %s. Last Xid before: `%s`, after: `%s`." % (
        " ".join(au.get("devices", [])), au.get("diff") or "none", au.get("xid_before", ""), au.get("xid_after", "")),
          ""]
    (run_dir / "report.md").write_text("\n".join(L), encoding="utf-8")


def gpu_cmd(a):
    """any GPU command under the RULES.md gate: lock, idle GPUs, AER guard (kills it on a new uncorrectable / Xid),
    AER before / after and peak VRAM into OUT_DIR"""
    out = pathlib.Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    g3 = None
    if a.gate3:
        g3 = Gate3Watcher("evalcmd-%s-%s" % (out.name, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())),
                          out / "gate3.log", lambda: trip(), root=a.gate3_root, snaps=a.gate3_dir,
                          journal=a.gate3_root == "/sys/bus/pci/devices")
        why = g3.preflight()
        if why:
            log("REFUSED:", why)
            return 99 if "BLOCKED" in why else 98
    lockfd = gpu_gate(a)
    devs = pcie_chain()
    vram = VramSampler()
    vram.start()
    holder = {}

    def trip():
        log("GUARD: new uncorrectable AER error or Xid - killing the command")
        if "p" in holder:
            kill_tree(holder["p"])

    guard = AerGuard(devs, trip)
    (out / "aer_before.txt").write_text(json.dumps(guard.before, indent=1) + "\nlast Xid: " + guard.xid0 + "\n\n" +
                                        kernel_tail())
    guard.start()
    if g3:
        g3.start()
    t0 = now()
    with open(out / "cmd.log", "a") as lg:
        lg.write("cmd: %s\nstart %s\n" % (" ".join(a.command), time.strftime("%F %T %Z")))
        lg.flush()
        holder["p"] = subprocess.Popen(a.command, stdout=lg, stderr=subprocess.STDOUT, start_new_session=True,
                                       env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
        rc = holder["p"].wait()
        lg.write("exit %d after %.1f s\n" % (rc, now() - t0))
    while group_alive(holder["p"].pid) or compute_apps():     # (never release the lock while anything runs)
        log("waiting for the command's processes / GPU apps:", compute_apps().replace("\n", "; "))
        if group_alive(holder["p"].pid):
            os.killpg(holder["p"].pid, signal.SIGKILL)
        time.sleep(5)
    guard.halt = True
    if g3:
        g3.halt = True
    time.sleep(1.5)
    vram.stop()
    after = aer_snapshot(devs)
    (out / "aer_after.txt").write_text(json.dumps(after, indent=1) + "\nlast Xid: " + last_xid() + "\n\n" +
                                       kernel_tail())
    summ = {"cmd": a.command, "rc": rc, "seconds": now() - t0, "aer_diff": aer_diff(guard.before, after),
            "tripped": guard.tripped, "vram_peak_mib": vram.peaks(), "gate3": g3.summary() if g3 else None}
    json.dump(summ, open(out / "gpu_cmd.json", "w"), indent=1)
    lockfd.close()
    log("exit %d, AER change %s, tripped %s, peak VRAM %s" % (rc, summ["aer_diff"] or "none", bool(guard.tripped),
                                                            summ["vram_peak_mib"]))
    if g3 and g3.rc:
        return g3.rc
    return 2 if guard.tripped else rc


def build_parser():
    """goal: the CLI parser on its own, so tools/optb/goal/goal.py builds evalh run arguments the same way"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gpu-cmd", help="run a GPU command under the RULES.md gate: gpu-cmd --out DIR -- CMD ...")
    g.add_argument("--out", required=True)
    g.add_argument("--busy-wait-s", type=int, default=10800)
    g.add_argument("--gate3", action="store_true", help="also run the GATE 3 watcher (off by default: ft-step.sh "
                   "runs its own inside gpu-cmd)")
    g.add_argument("--gate3-root", default="/sys/bus/pci/devices")
    g.add_argument("--gate3-dir", default=GATE3_SNAPS)
    g.add_argument("command", nargs="+")
    r = sub.add_parser("run")
    r.add_argument("--kind", choices=("maya", "openai"), required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--out")
    r.add_argument("--phases", default="correct,forced,ppl,speed1,speed4,prefill")
    r.add_argument("--forced-from")
    r.add_argument("--forced-n", type=int, default=64)
    r.add_argument("--speed-n", type=int, default=256)
    r.add_argument("--long", action="store_true")
    r.add_argument("--no-lock", action="store_true", help="tests with a mock engine only: no GPU lock / busy check")
    r.add_argument("--busy-wait-s", type=int, default=10800)
    r.add_argument("--bin")
    r.add_argument("--pack")
    r.add_argument("--env-file", help="maya: shell exports (author.env)")
    r.add_argument("--set", action="append", default=[], metavar="K=V")
    r.add_argument("--parallel", type=int, default=1)
    r.add_argument("--url", default="http://127.0.0.1:8095")
    r.add_argument("--model")
    r.add_argument("--launch", help="openai: command that starts the server (killed at the end)")
    r.add_argument("--pid", type=int, help="openai, server started elsewhere: its pid for the RSS sampling")
    r.add_argument("--ready-timeout", type=int, default=3600)
    r.add_argument("--no-gate3", dest="gate3", action="store_false",
                   help="skip the GATE 3 watcher (mock dry-runs only; default ON for every run)")
    r.add_argument("--gate3-root", default="/sys/bus/pci/devices", help="sysfs root (a fake tree for dry-runs)")
    r.add_argument("--gate3-dir", default=GATE3_SNAPS, help="shared history / BLOCKED marker dir (m4/snaps)")
    r.add_argument("--vram-ms", type=int, default=100)
    r.add_argument("--comm-check", action="store_true",
                   help="1CatRT: engine.log must show [A*] Comm : pcie_host_mapped_ll [ACTIVE] (else kill, rc 97)")
    r.add_argument("--comm-timeout", type=int, default=180)
    r.add_argument("--pin-repo", help="refuse unless this git tree is clean; log HEAD + lib/bin sha256")
    r.add_argument("--pin-sha-file", help="with --pin-repo: HEAD must equal this file's commit (pushed.sha)")
    r.add_argument("--forced-all", action="store_true", help="force every position (no reuse of greedy rows)")
    r.add_argument("--ppl-stride", type=int, default=1, help="score every Nth position of the ppl texts")
    r.add_argument("--ppl-set", default="ppl", help="ppl window set: EVAL/DIR/ppl.ids + ppl.json (default ppl)")
    r.add_argument("--sweep-n", type=int, default=4, help="tokens written per sweep length")
    r.add_argument("--sweep-reps", type=int, default=2)
    r.add_argument("--sweep-max", type=int, default=0, help="skip sweep lengths above this (0: all up to 8192)")
    r.add_argument("--sweep-set", default="sweep", help="sweep directory under the eval dir (m3 V7: sweep-v7)")
    r.add_argument("--sweep-passes", type=int, default=1, help="whole-sweep passes in one process (V7: 2)")
    r.add_argument("--sweep-stop", action="store_true", help="end the sweep at the first problem or pass difference")
    r.add_argument("--needle-depths", default="50", help="65K needle depths in %%: 10,50,90")
    r.add_argument("--needle-set", default="long", help="needle directory under the eval dir (m3: needle-m3/v1b)")
    r.add_argument("--mt-set", default="mt-m3/v8", help="multiturn phase: conversation spec EVAL/DIR/mt.json (m3 V8)")
    r.add_argument("rest", nargs="*", help="maya: extra engine arguments (after --)")
    c = sub.add_parser("compare")
    c.add_argument("ref")
    c.add_argument("test")
    c.add_argument("--out")
    c.add_argument("--bars", default=DEFAULT_BARS, help="A/B bars (CHECKPOINT-1 C): " + DEFAULT_BARS)
    p = sub.add_parser("report")
    p.add_argument("run_dir")
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.cmd == "gpu-cmd":
        return gpu_cmd(a)
    if a.cmd == "run":
        if a.kind == "maya" and not (a.bin and a.pack):
            ap.error("--kind maya needs --bin and --pack")
        return run(a)
    if a.cmd == "compare":
        return compare(a)
    d = pathlib.Path(a.run_dir)
    write_report(d, json.load(open(d / "run.json")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
