#!/usr/bin/env python3
"""goal.py: W11 goal harness for DeepSeek-V4.1-Flash-1214 on 1CatRT (lab-notes/optb/goal/PLAN.md).

Built on evalh.py (vendored here with two hooks; same GPU lock, GATE 3 watcher, comm check, code pin, 100-ms VRAM,
RSS, AER guard) and the M3 launch (tools/optb/dsv41_mia_tp4.sh serve + a config env file such as
tools/optb/m3val/m3-config.env). One server launch = one run = one ledger line.

  goal.py run     --config CFG.json --name NAME --suite speed|quality|both [--ref RUN_DIR] [--gpu-approved]
  goal.py ccc     --control A.json --candidate B.json --name GROUP [--gpu-approved]  control, candidate, control
  goal.py ingest  RUN_DIR --config-name NAME [--ref RUN_DIR] [--suite ...] [--ledger PATH]  row from an old run.json
  goal.py plan    [--decode ...] [--prefill ...] [--gen 128]      speed sample plan + THEORETICAL duration
  goal.py envcheck [--max-load 3.0]                               the environment check alone (rc 0 ok, 96 refused)
  goal.py selftest                                                the answer checker on fixed strings (no engine)
  goal_summary.py [--ledger PATH]                                 best-so-far table from the ledger

Speed suite (phase "gspeed", prompts EVAL/goal/speed from mkgoal.py, exact token lengths with the real tokenizer):
  per context L: cold samples (a variant with its own nonce right after the template start: no prefix can be
  reused; cached tokens logged from the stream usage and /v1/1cat/status) then warm samples (the last cold prompt
  again: prefix-snapshot hit, cached tokens logged). Every sample writes GEN+1 tokens, EOS banned, logprobs off.
  decode tok/s = GEN / (last - first token time) (as m3/amend2/speed_gate.py); prefill tok/s = L / TTFT of the
  cold samples whose cached tokens are 0; TTFT cold and warm. Medians, with all values kept.
  Default plan: decode 512:6, 4096:6, 16384:6, 65536:6 and prefill 2048:3, 16384:3, 65536:2 (cold samples count as
  decode samples too; a prefill-only length gets one warm sample for the warm TTFT).
Quality suite (evalh phases correct, forced, ppl, needle65k, sanity): the 20 V4 prompts with top-20 rows (6K needle
  = prompt 20), teacher-forced rows on --ref's greedy continuation (--forced-n 32 --forced-all, as V4), the 6
  capped-PPL texts, the 66K three-passphrase needle (EVAL/needle-m3/v1b, + prompt 19), 16 checked sanity answers.
  With --ref: evalh compare (bit identity, KL mean/p95, top-1, capped PPL delta) and a verdict:
    lossless config ("lossless": true): PASS iff greedy tokens identical on every prompt, same sanity answers,
      same needle results;
    otherwise: evalh A/B bars (default kl_mean=0.01, top1=0.97, ppl_delta=0.005) AND needles not worse AND sanity
      score >= ref - --sanity-slack (default 1).
Environment check (before the lock, again under the lock before the engine starts, and at the end): 1-min load
  <= --max-load (default 3.0), no foreign GPU compute process, plus MemAvailable, the top CPU processes and the AER
  counters of the CPU->GPU chain recorded; MemAvailable sampled every 1 s for the whole run. Refusal: rc 96.
Exit codes: 0 ok, 1 error, 96 environment refused, 97 comm check, 98 GATE 3 limit, 99 BLOCKED (stop ALL GPU work).
GPU runs need --gpu-approved (adds OPTB_GPU_GATE=APPROVED to the launch); only with the coordinator's gate.
"""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
import pathlib
import re
import shlex
import statistics
import subprocess
import sys
import threading
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evalh  # noqa: E402  (vendored copy, see README.md)

BENCH = pathlib.Path(os.path.expanduser("~/ai-lab/bench/2026-12-18-optb"))
DEF_EVAL = BENCH / "eval"
DEF_GOAL = BENCH / "goal"
DEF_LEDGER = DEF_GOAL / "ledger.jsonl"
DEF_DECODE = "512:6,4096:6,16384:6,65536:6"
DEF_PREFILL = "2048:3,16384:3,65536:2"
# plan presets: "default" = quick checks; "final" = the numbers reported to the user (coordinator 2026-12-19:
# final ledger numbers come from "final" runs only; 3 cold 64K samples so a CCC can judge 64K prefill)
PRESETS = {"default": {"decode": DEF_DECODE, "prefill": DEF_PREFILL},
           "final": {"decode": DEF_DECODE, "prefill": "2048:3,16384:3,65536:3"}}


def resolve_plan(a):
    """--preset, then explicit --decode / --prefill override it (a run with an override is not "final")"""
    pr = PRESETS[a.preset]
    a.decode = a.decode or pr["decode"]
    a.prefill = a.prefill or pr["prefill"]
    a.plan_name = a.preset if (a.decode, a.prefill) == (pr["decode"], pr["prefill"]) else a.preset + "+override"
EOS_TEXT = "<｜end▁of▁sentence｜>"
log = evalh.log


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256(path):
    try:
        return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def label(L):
    return "%dK" % (L // 1024) if L >= 1024 and L % 1024 == 0 else str(L)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


# ------------------------------------------------------------------------------------------------------ config
FORBIDDEN_KEYS = ("OPTB_GPU_GATE", "LOGDIR", "PORT", "CUDA_DEVICE_ORDER")


def load_config(path):
    c = json.load(open(path))
    c["_path"] = str(pathlib.Path(path).resolve())
    c["repo"] = os.path.expanduser(c["repo"]) if c.get("repo") else None
    env = {}
    if c.get("env_file"):
        ef = pathlib.Path(c["repo"]) / c["env_file"]
        for ln in ef.read_text().splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#") and "=" in ln:
                k, v = ln.split("=", 1)
                env[k.strip()] = v.strip()
        c["_env_file_sha256"] = sha256(ef)
    env.update({k: str(v) for k, v in (c.get("env") or {}).items()})
    c["_env"] = env
    return c


def rules_check(c, a):
    """RULES.md items a config must not change on its own"""
    env = c["_env"]
    bad = [k for k in FORBIDDEN_KEYS if k in env]
    if bad:
        return "config sets %s (the harness owns these)" % bad
    if env.get("NCCL_P2P_DISABLE", "1") != "1":
        return "NCCL_P2P_DISABLE must stay 1 (RULES.md)"
    if env.get("ONECAT_HIER_TP4", "0") not in ("", "0") and "ONECAT_HIER_TP4" not in (a.rules_ok or []):
        return "ONECAT_HIER_TP4 stays OFF (RULES.md); --rules-ok ONECAT_HIER_TP4 only after a posted gate"
    return None


def launch_cmd(c, run_dir, port, approved):
    if c.get("mock_launch"):                          # tests only: a CPU mock server
        return c["mock_launch"].format(port=port, run_dir=run_dir, py=sys.executable, here=HERE)
    parts = ["env"] + (["OPTB_GPU_GATE=APPROVED"] if approved else [])
    parts += ["CUDA_DEVICE_ORDER=PCI_BUS_ID", "NCCL_P2P_DISABLE=1", "PORT=%d" % port]
    parts += ["%s=%s" % (k, shlex.quote(v)) for k, v in c["_env"].items() if k != "NCCL_P2P_DISABLE"]
    parts += ["LOGDIR=" + shlex.quote(str(run_dir / "launcher")), "bash",
              shlex.quote(str(pathlib.Path(c["repo"]) / c.get("launcher", "tools/optb/dsv41_mia_tp4.sh"))), "serve"]
    return " ".join(parts)


def git(repo, *args):
    if not repo:
        return None
    r = subprocess.run(["git", "-C", repo] + list(args), capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def branch_of(repo, head, given=None):
    if given:
        return given
    if not repo or not head:
        return None
    pts = git(repo, "for-each-ref", "--points-at", head, "--format=%(refname:short)", "refs/heads")
    return ",".join(pts.split()) if pts else git(repo, "rev-parse", "--abbrev-ref", "HEAD")


# ------------------------------------------------------------------------------------------- environment check
def gpu_apps():
    try:
        r = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        return [x.strip() for x in r.stdout.splitlines() if x.strip()]
    except (OSError, subprocess.TimeoutExpired):
        return None


def meminfo(key="MemAvailable"):
    for ln in open("/proc/meminfo"):
        if ln.startswith(key + ":"):
            return int(ln.split()[1])
    return None


def env_state():
    la = open("/proc/loadavg").read().split()
    top = subprocess.run(["ps", "-eo", "pid,pcpu,rss,comm", "--sort=-pcpu"], capture_output=True, text=True).stdout
    try:                        # [correctable, nonfatal, fatal] per device of the CPU->GPU chain (details: aer_*.txt)
        aer = {d: [v.get("correctable"), v.get("nonfatal"), v.get("fatal")]
               for d, v in evalh.aer_snapshot(evalh.pcie_chain()).items()}
    except Exception as e:      # (no GPUs on a test box)
        aer = {"error": "%s: %s" % (type(e).__name__, e)}
    return {"t": utc(), "load1": float(la[0]), "load5": float(la[1]), "load15": float(la[2]),
            "memavailable_kib": meminfo(), "gpu_apps": gpu_apps(), "top_cpu": top.splitlines()[:6], "aer": aer}


def env_refusal(st, a):
    why = []
    if st["load1"] > a.max_load:
        why.append("1-min load %.2f > %.2f" % (st["load1"], a.max_load))
    if st["gpu_apps"] and not a.no_lock:            # (mock runs on a shared box: recorded, not a reason)
        why.append("foreign GPU processes: %s" % "; ".join(st["gpu_apps"]))
    return "; ".join(why)


class MemSampler(threading.Thread):
    def __init__(self, path):
        super().__init__(daemon=True)
        self.path, self.halt, self.vals = path, False, []

    def run(self):
        with open(self.path, "w") as fo:
            while not self.halt:
                v = meminfo()
                self.vals.append(v)
                fo.write("%d %d\n" % (int(time.time()), v))
                fo.flush()
                time.sleep(1)

    def summary(self):
        v = [x for x in self.vals if x]
        return {"samples": len(v), "baseline_kib": v[0] if v else None, "min_kib": min(v) if v else None,
                "drop_gib": round((v[0] - min(v)) / 1048576, 2) if v else None}


def cmd_envcheck(a):
    st = env_state()
    why = env_refusal(st, a)
    print(json.dumps(dict(st, refused=why or None), indent=1))
    return 96 if why else 0


# --------------------------------------------------------------------------------------------- speed suite
def parse_lens(s):
    return {int(k): int(v) for k, v in (x.split(":") for x in s.split(",") if x)} if s else {}


def speed_plan(decode, prefill, warm_ttft=1):
    plan = []
    for L in sorted(set(decode) | set(prefill)):
        cold = prefill.get(L, 1)
        warm = max(decode.get(L, 0) - cold, 0) if L in decode else 0
        if L in prefill and warm == 0:
            warm = warm_ttft
        plan.append({"ctx": L, "cold": cold, "warm": warm})
    return plan


def plan_estimate(plan, gen, pf=99.0, dec=24.0, granule=512):
    """THEORETICAL duration from the M3 eager baseline (prefill ~99 tok/s, decode ~24 tok/s, speed-gate.txt)"""
    t = 0.0
    for p in plan:
        t += p["cold"] * (p["ctx"] / pf + gen / dec) + p["warm"] * (min(granule, p["ctx"]) / pf + gen / dec)
    return t


def cmd_plan(a):
    resolve_plan(a)
    print("preset %s: decode %s, prefill %s" % (a.plan_name, a.decode, a.prefill))
    plan = speed_plan(parse_lens(a.decode), parse_lens(a.prefill), a.warm_ttft)
    for p in plan:
        print("ctx %6d  cold %d  warm %d" % (p["ctx"], p["cold"], p["warm"]))
    print("THEORETICAL duration at the M3 eager baseline (prefill 99 tok/s, decode 24 tok/s, warm prefill <= 512 "
          "tokens): %.0f min + load ~4 min" % (plan_estimate(plan, a.gen) / 60))
    return 0


def speed_sample(eng, ids, ctx, kind, variant, gen):
    hit0 = eng.prefix_hit_tokens() if hasattr(eng, "prefix_hit_tokens") else None
    r = eng.gen(ids, gen + 1, logprobs=-1, ban_eos=True)
    hit1 = eng.prefix_hit_tokens() if hit0 is not None else None
    u = r.get("usage") or {}
    n = len(r["tokens"])
    ttft = (r["t_first"] - r["t_submit"]) if r.get("t_first") else None
    span = (r["t_last"] - r["t_first"]) if r.get("t_first") and r.get("t_last") else None
    s = {"ctx": ctx, "prompt_tokens": len(ids), "kind": kind, "variant": variant, "lp": False, "tokens": n,
         "ttft_s": ttft, "decode_tps": (n - 1) / span if span and n > 1 else None,
         "cached_usage": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
         "cached_status": (hit1 - hit0) if hit0 is not None and hit1 is not None else None,
         "error": r.get("error"), "t_submit": r["t_submit"]}
    if n != gen + 1 and not s["error"]:
        s["error"] = "wrote %d of %d tokens" % (n, gen + 1)
    s["prefill_tps"] = ctx / ttft if ttft else None
    return s


def ph_gspeed(a, eng, prompts, run_dir):
    g = a.goal_speed
    d = evalh.EVAL / "goal" / "speed"
    man = json.load(open(d / "manifest.json"))
    out = {"plan": g["plan"], "gen": g["gen"], "set": str(d), "manifest_sha256": sha256(d / "manifest.json"),
           "samples": []}
    eng.gen(evalh.read_ids(d / man["warmup"]["file"])[0], 16, logprobs=-1, ban_eos=True)     # warm-up, not a sample
    for p in g["plan"]:
        vs = man["lengths"][str(p["ctx"])]
        if p["cold"] > len(vs):
            raise RuntimeError("plan wants %d cold samples at %d, the set has %d variants" % (p["cold"], p["ctx"],
                                                                                              len(vs)))
        last = None
        for v in range(p["cold"]):
            ids = evalh.read_ids(d / vs[v]["file"])[0]
            assert len(ids) == p["ctx"], (vs[v]["file"], len(ids))
            out["samples"].append(speed_sample(eng, ids, p["ctx"], "cold", v, g["gen"]))
            last = (ids, v)
        for _ in range(p["warm"]):
            out["samples"].append(speed_sample(eng, last[0], p["ctx"], "warm", last[1], g["gen"]))
        S = [s for s in out["samples"] if s["ctx"] == p["ctx"]]
        log("  ctx %6d: decode %s tok/s | cold TTFT %s s, cached %s | warm TTFT %s s, cached %s%s" % (
            p["ctx"], ["%.2f" % s["decode_tps"] for s in S if s["decode_tps"]],
            ["%.1f" % s["ttft_s"] for s in S if s["kind"] == "cold" and s["ttft_s"]],
            [cached(s) for s in S if s["kind"] == "cold"],
            ["%.2f" % s["ttft_s"] for s in S if s["kind"] == "warm" and s["ttft_s"]],
            [cached(s) for s in S if s["kind"] == "warm"],
            ("  ERRORS " + str([s["error"] for s in S if s["error"]])) if any(s["error"] for s in S) else ""))
        json.dump(out, open(run_dir / "gspeed.partial.json", "w"))
    return out


def cached(s):
    return s["cached_usage"] if s.get("cached_usage") is not None else s.get("cached_status")


def samples_from_run(R, gspeed_only=False):
    """speed samples from any evalh run.json: gspeed, needle65k entries (m3 speed19 / V1b), prefill, speed1
    (goal runs use gspeed only; the quality phases' requests carry logprobs and are not speed samples)"""
    ph, S = R.get("phases") or {}, []
    g = ph.get("gspeed")
    if isinstance(g, dict):
        S += [dict(s, source="gspeed") for s in g["samples"]]
    if gspeed_only:
        return S
    for e in ph.get("needle65k") or []:
        if not isinstance(e, dict):
            continue
        c = e.get("cached") or {}
        cu, cs = c.get("usage_cached_tokens"), c.get("status_hit_tokens_delta")
        known = cu if cu is not None else cs
        S.append({"ctx": e["prompt_tokens"], "prompt_tokens": e["prompt_tokens"], "source": "needle65k:" + e["file"],
                  "kind": "cold" if known == 0 else ("warm" if known else "unknown"), "lp": bool(e.get("rows")),
                  "tokens": len(e.get("tokens") or []), "ttft_s": e.get("ttft_s"), "decode_tps": e.get("decode_tps"),
                  "cached_usage": cu, "cached_status": cs, "error": e.get("error"),
                  "prefill_tps": e["prompt_tokens"] / e["ttft_s"] if e.get("ttft_s") else None})
    for e in ph.get("prefill") or []:
        if isinstance(e, dict):
            S.append({"ctx": e["size"], "prompt_tokens": e["size"], "source": "prefill", "kind": "cold", "lp": False,
                      "tokens": e.get("tokens"), "ttft_s": e.get("ttft_s"), "decode_tps": None, "cached_usage": None,
                      "cached_status": None, "error": e.get("error"), "prefill_tps": e.get("prefill_tps")})
    for e in ph.get("speed1") or []:
        if isinstance(e, dict):
            S.append({"ctx": e["prompt_len"], "prompt_tokens": e["prompt_len"], "source": "speed1:" + e["prompt"],
                      "kind": "cold", "lp": False, "tokens": e["tokens"], "ttft_s": None, "decode_tps": e["decode_tps"],
                      "cached_usage": None, "cached_status": None, "error": e.get("error"), "prefill_tps": None})
    return S


def speed_metrics(S, min_decode=6, decode_plan=None):
    """per context: decode median (logprobs-off samples without error), prefill median and cold TTFT (cold samples
    with 0 cached tokens; unknown cache state counts as cold only when the source says cold), warm TTFT + cached"""
    m, flags = {}, []
    for L in sorted({s["ctx"] for s in S}):
        X = [s for s in S if s["ctx"] == L and not s.get("error")]
        dec = [s["decode_tps"] for s in X if not s["lp"] and s.get("decode_tps")]
        cold = [s for s in X if s["kind"] == "cold" and s.get("ttft_s")]
        cold_ok = [s for s in cold if not cached(s)]
        warm = [s for s in X if s["kind"] == "warm" and s.get("ttft_s")]
        lab = label(L)
        if dec:
            m["decode_c1@" + lab] = {"median": med(dec), "n": len(dec), "min": min(dec), "max": max(dec),
                                     "values": [round(x, 3) for x in dec]}
            if len(dec) < min_decode and (decode_plan is None or L in decode_plan):
                flags.append("decode@%s: %d samples < %d" % (lab, len(dec), min_decode))
        if cold_ok:
            pf = [s["prompt_tokens"] / s["ttft_s"] for s in cold_ok]
            m["prefill@" + lab] = {"median": med(pf), "n": len(pf), "values": [round(x, 3) for x in pf]}
            m["ttft_cold@" + lab] = {"median": med([s["ttft_s"] for s in cold_ok]), "n": len(cold_ok),
                                     "values": [round(s["ttft_s"], 3) for s in cold_ok]}
        if len(cold_ok) < len(cold):
            flags.append("cold@%s: %d sample(s) had cached tokens %s (left out of prefill)" % (
                lab, len(cold) - len(cold_ok), [cached(s) for s in cold if cached(s)]))
        if warm:
            m["ttft_warm@" + lab] = {"median": med([s["ttft_s"] for s in warm]), "n": len(warm),
                                     "values": [round(s["ttft_s"], 3) for s in warm],
                                     "cached_median": med([cached(s) for s in warm])}
            if any(not cached(s) for s in warm):
                flags.append("warm@%s: %d sample(s) with 0/unknown cached tokens" % (
                    lab, sum(1 for s in warm if not cached(s))))
        errs = [s["error"] for s in S if s["ctx"] == L and s.get("error")]
        if errs:
            flags.append("ctx %d: %d request error(s): %s" % (L, len(errs), errs[:3]))
    return m, flags


# ------------------------------------------------------------------------------------------- quality suite
NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def answer_part(text, thinking):
    t = (text or "").replace(EOS_TEXT, "")
    if "</think>" in t:
        return t.rsplit("</think>", 1)[1].strip(), None
    if thinking == "thinking":
        return None, "no </think> (reasoning truncated or missing)"
    return t.strip(), None


def check_answer(text, chk, thinking="chat"):
    """(ok, extracted answer, why). number: the expected value equals the first or the last number of the answer
    ("where": "last": the last only); time: first HH:MM; word: first word, case-insensitive; letter: first standalone
    A-D; contains: substring"""
    ans, why = answer_part(text, thinking)
    if ans is None:
        return False, None, why
    k, exp = chk["kind"], chk["expect"]
    got = None
    if k == "number":
        nums = NUM_RE.findall(ans.replace(",", "").replace("$", ""))
        if nums:
            cand = [nums[-1]] if chk.get("where") == "last" else [nums[0], nums[-1]]
            got = next((x for x in cand if float(x) == float(exp)), cand[0])
    elif k == "time":
        mm = re.search(r"(?<!\d)(\d{1,2}):(\d{2})(?!\d)", ans)
        got = "%02d:%s" % (int(mm.group(1)), mm.group(2)) if mm else None
    elif k == "word":
        mm = re.search(r"[A-Za-z]+", ans)
        got = mm.group(0).lower() if mm else None
        exp = exp.lower()
    elif k == "letter":
        mm = re.search(r"(?<![A-Za-z])([A-D])(?![A-Za-z])", ans)
        got = mm.group(1) if mm else None
    elif k == "contains":
        got = exp if exp in ans else ans[:40]
    else:
        raise ValueError("unknown check kind " + k)
    ok = got is not None and (float(got) == float(exp) if k == "number" else got == exp)
    return ok, got, "" if ok else "expected %r, got %r" % (exp, got)


def ph_sanity(a, eng, prompts, run_dir):
    d = evalh.EVAL / "goal" / "sanity"
    man = json.load(open(d / "manifest.json"))
    out = []
    for m in man:
        ids = evalh.read_ids(d / m["file"])[0]
        r = eng.gen(ids, m["gen"], logprobs=evalh.TOPK, spec=0)
        toks = r["tokens"]
        text = evalh.detok([x for x in toks if x is not None]) if toks and None not in toks else r.get("text", "")
        ok, got, why = check_answer(text, m["check"], m["thinking"])
        out.append({"key": m["key"], "thinking": m["thinking"], "expect": m["check"]["expect"], "answer": got,
                    "ok": ok, "why": why, "text": text, "tokens": toks, "rows": r["rows"], "error": r.get("error"),
                    "problems": [x for row in r["rows"] for x in evalh.row_problems(row)]})
        log("  %-16s %s  answer %r  %s" % (m["key"], "OK  " if ok else "FAIL", got, why))
    return out


def all_rows(R):
    ph = R.get("phases") or {}
    rows = [row for r in (ph.get("correct") or {}).values() for row in r.get("rows", [])]
    rows += [x["row"] for s in (ph.get("ppl") or []) for x in s.get("rows", []) if x.get("row")]
    rows += [x["row"] for p in ((ph.get("forced") or {}).get("prompts") or {}).values() for x in p.get("rows", [])
             if x.get("row")]
    rows += [row for e in (ph.get("needle65k") or []) if isinstance(e, dict) for row in e.get("rows", [])]
    rows += [row for e in (ph.get("sanity") or []) for row in e.get("rows", [])]
    return rows


def request_errors(R):
    ph = R.get("phases") or {}
    n = sum(1 for r in (ph.get("correct") or {}).values() if r.get("error"))
    n += sum(1 for s in (ph.get("ppl") or []) for x in s.get("rows", []) if x.get("error"))
    n += sum(1 for p in ((ph.get("forced") or {}).get("prompts") or {}).values() for x in p.get("rows", [])
             if x.get("error"))
    n += sum(1 for e in (ph.get("needle65k") or []) if isinstance(e, dict) and e.get("error"))
    n += sum(1 for e in (ph.get("sanity") or []) if e.get("error"))
    return n


def quality_core(R):
    """the absolute part of a quality row (no reference)"""
    ph = R.get("phases") or {}
    q = {}
    by_id = evalh.run_has_ids(R)
    if ph.get("ppl"):
        texts, allr = [], []
        for s in ph["ppl"]:
            c = evalh.capped_nll(s["rows"], by_id)
            texts.append({"source": s["source"], "offset": s.get("offset"), "capped_ppl": c["capped_ppl"],
                          "target_in_top20": c["target_in_top20"], "n": c["n"]})
            allr += s["rows"]
        c = evalh.capped_nll(allr, by_id)
        q["ppl"] = {"texts": texts, "capped_ppl_all": c["capped_ppl"], "target_in_top20_all": c["target_in_top20"],
                    "n": c["n"], "key": "token id" if by_id else "decoded token text"}
    cor = ph.get("correct") or {}
    if cor:
        q["correct_prompts"] = len(cor)
        nd = [r.get("needle_found") for r in cor.values() if "needle_found" in r]
        q["needle6k_found"] = all(nd) if nd else None
    nl = [e for e in (ph.get("needle65k") or []) if isinstance(e, dict) and e.get("needles")]
    if nl:
        q["needle_long"] = [{"file": e["file"], "prompt_tokens": e["prompt_tokens"], "found_each": e["found_each"],
                             "found": e["found"]} for e in nl]
        q["needle_long_found"] = all(e["found"] for e in nl)
    san = ph.get("sanity") or []
    if san:
        q["sanity"] = {"ok": sum(1 for e in san if e["ok"]), "n": len(san),
                       "failed": [(e["key"], e["answer"]) for e in san if not e["ok"]]}
    q["problem_rows"] = sum(1 for row in all_rows(R) if row and evalh.row_problems(row))
    q["request_errors"] = request_errors(R)
    return q


def quality_vs_ref(R, run_dir, ref_dir, bars, out=None):
    """evalh compare REF RUN -> OUT (default RUN_DIR/compare-vs-REFNAME) and the numbers of a quality row"""
    ns = argparse.Namespace(ref=str(ref_dir), test=str(run_dir), bars=bars,
                            out=str(out or pathlib.Path(run_dir) / ("compare-vs-" + pathlib.Path(ref_dir).name)))
    evalh.compare(ns)
    C = json.load(open(pathlib.Path(ns.out) / "compare.json"))
    Rr = json.load(open(pathlib.Path(ref_dir) / "run.json"))
    fo = (C.get("forced") or {}).get("all") or {}
    bi = C.get("bit_identity") or {}
    g = bi.get("greedy") or {}
    tot = bi.get("totals") or {}
    v = {"ref": str(pathlib.Path(ref_dir).resolve()), "compare": ns.out, "kl_mean": fo.get("kl_mean"),
         "kl_p95": fo.get("kl_p95"), "top1": fo.get("top1_agree"), "forced_positions": fo.get("positions"),
         "ppl_delta": (C.get("ppl") or {}).get("capped_ppl_delta"),
         "bit_identical_rows": [tot.get("identical"), tot.get("compared")],
         "max_abs_dlogprob": tot.get("max_abs_dlogprob"),
         "greedy_identical_prompts": [sum(1 for e in g.values() if e.get("first_token_divergence") is None), len(g)],
         "all_identical": bi.get("all_identical"), "ab": C.get("ab"), "forced_warning": C.get("forced_warning")}
    rq = quality_core(Rr)
    v["ref_core"] = {k: rq.get(k) for k in ("needle6k_found", "needle_long_found", "sanity")}
    sa = {e["key"]: e["answer"] for e in (R["phases"].get("sanity") or [])}
    sr = {e["key"]: e["answer"] for e in (Rr["phases"].get("sanity") or [])}
    v["sanity_same_answers"] = (sa == sr) if sa and sr else None
    return v


def quality_verdict(q, lossless, slack):
    vr = q.get("vs_ref")
    if not vr:
        return {"verdict": "recorded (no reference)", "checks": {}}
    rc = vr["ref_core"]
    ch = {}

    def not_worse(key):
        if rc.get(key) is None or q.get(key) is None:
            return None
        return bool(q[key]) or not rc[key]
    ch["needle6k_not_worse"] = not_worse("needle6k_found")
    ch["needle_long_not_worse"] = not_worse("needle_long_found")
    if q.get("sanity") and rc.get("sanity"):
        ch["sanity"] = q["sanity"]["ok"] >= rc["sanity"]["ok"] - (0 if lossless else slack)
    ch["no_problem_rows"] = q.get("problem_rows", 0) == 0 and q.get("request_errors", 0) == 0
    if lossless:
        gi = vr["greedy_identical_prompts"]
        ch["greedy_identical"] = gi[1] > 0 and gi[0] == gi[1]
        if vr.get("sanity_same_answers") is not None:
            ch["sanity_same_answers"] = vr["sanity_same_answers"]
        kind = "lossless"
    else:
        ch["ab_bars"] = bool((vr.get("ab") or {}).get("pass"))
        kind = "lossy (A/B bars)"
    known = [x for x in ch.values() if x is not None]
    return {"verdict": ("PASS" if known and all(known) else "FAIL") + " " + kind, "checks": ch}


# ------------------------------------------------------------------------------------------------- ledger
def ledger_append(path, line):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fo:
        fcntl.flock(fo, fcntl.LOCK_EX)
        fo.write(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n")
        fo.flush()
        fcntl.flock(fo, fcntl.LOCK_UN)
    log("ledger +1 line:", path)


def build_line(suite, cfg_name, cfg, R, run_dir, rc, metrics, flags, quality, extra=None):
    pin = R.get("pin") or {}
    repo = pin.get("repo") or (cfg or {}).get("repo")
    head = pin.get("head") or git(repo, "rev-parse", "HEAD")
    vd = R.get("vram_detail") or {}
    run_dir = pathlib.Path(run_dir).resolve()
    line = {"ts": utc(), "suite": suite, "config": cfg_name, "config_file": (cfg or {}).get("_path"),
            "lossless": (cfg or {}).get("lossless"), "notes": (cfg or {}).get("notes"),
            "repo": repo, "branch": branch_of(repo, head, (cfg or {}).get("branch")), "commit": head,
            "lib_sha256": pin.get("lib1cat_sm70.so"),
            # a config may run a binary from a shared cargo target dir (env ONECAT=...): hash that file
            "onecat_sha256": sha256((cfg or {}).get("_env", {}).get("ONECAT")) if ((cfg or {}).get("_env") or {}).get(
                "ONECAT") else pin.get("onecat"),
            "onecat_path": ((cfg or {}).get("_env") or {}).get("ONECAT"),
            "env": (cfg or {}).get("_env"), "env_file_sha256": (cfg or {}).get("_env_file_sha256"),
            "env_onecat": R.get("env_onecat"), "launch": R.get("launch"), "run_started": R.get("started"),
            "run_finished": R.get("finished"), "load_s": R.get("load_s"), "rc": rc, "refused": R.get("refused"),
            "error": R.get("error"), "blocked": R.get("blocked"), "killed_by": R.get("killed_by"),
            "metrics": metrics, "speed_flags": flags, "quality": quality,
            "resources": {"vram_peak_mib": (R.get("vram_peak_mib") or {}).get("all"),
                          "vram_samples": vd.get("samples"), "vram_over_30720": vd.get("over_bar"),
                          "vmhwm_max_kib": R.get("rss_vmhwm_max_kib"),
                          "memavailable": (R.get("goal") or {}).get("memavail")},
            "env_check": {k: (R.get("goal") or {}).get(k) for k in ("pre_lock", "under_lock", "end")},
            "aer_diff": (R.get("aer") or {}).get("diff"),
            "gate3": {k: (R.get("gate3") or {}).get(k) for k in ("rc", "increases", "switchB_events")}
            if R.get("gate3") else None,
            "logs": {"run_dir": str(run_dir), "run_json": str(run_dir / "run.json"),
                     "report": str(run_dir / "report.md"), "engine_log": str(run_dir / "engine.log"),
                     "launcher_logdir": str(run_dir / "launcher"), "gate3_log": str(run_dir / "gate3.log"),
                     "vram_csv": str(run_dir / "vram-100ms.csv"), "memavail": str(run_dir / "memavail.txt")}}
    line["verdict"] = (quality or {}).get("verdict", {}).get("verdict") if quality else None
    line["plan"] = (R.get("goal") or {}).get("plan")      # "final" rows are the numbers for the user
    if extra:
        line.update(extra)
    return line


# -------------------------------------------------------------------------------------------------- runs
def phases_for(suite):
    sp, qu = ["gspeed"], ["correct", "forced", "ppl", "needle65k", "sanity"]
    return {"speed": sp, "quality": qu, "both": sp + qu}[suite]


def one_run(a, cfg, name, suite, ref=None, extra_line=None):
    """one server launch through evalh.run; returns (rc, ledger line)"""
    run_dir = (pathlib.Path(a.out_root) / name).resolve()
    if (run_dir / "run.json").exists():
        raise SystemExit("REFUSED: %s exists (pick a new --name)" % run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    why = rules_check(cfg, a)
    if why:
        raise SystemExit("REFUSED: " + why)
    goal = {"suite": suite, "config": cfg["name"], "plan": getattr(a, "plan_name", None),
            "decode": a.decode, "prefill": a.prefill}
    # environment check before taking the lock (wait up to --env-wait-s for the box to calm down)
    t0 = time.time()
    while True:
        st = env_state()
        why = env_refusal(st, a)
        if not why or time.time() - t0 >= a.env_wait_s:
            break
        log("environment not ready (%s); re-check in 30 s" % why)
        time.sleep(30)
    goal["pre_lock"] = st
    R = {"name": name, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "goal": goal, "phases": {}}
    if why:
        R["refused"] = "environment: " + why
        json.dump(R, open(run_dir / "run.json", "w"), indent=1)
        log("REFUSED:", R["refused"])
        line = build_line(suite, cfg["name"], cfg, R, run_dir, 96, {}, [], None, extra_line)
        ledger_append(a.ledger, line)
        return 96, line
    argv = ["run", "--kind", "openai", "--name", name, "--out", str(run_dir), "--url", "http://127.0.0.1:%d" % a.port,
            "--launch", launch_cmd(cfg, run_dir, a.port, a.gpu_approved), "--phases", ",".join(phases_for(suite)),
            "--busy-wait-s", "0", "--needle-set", a.needle_set, "--forced-n", str(a.forced_n), "--forced-all"]
    if not a.no_comm_check:
        argv.append("--comm-check")
    if cfg.get("pin"):
        (run_dir / "pin.sha").write_text(cfg["pin"] + "\n")
        argv += ["--pin-repo", cfg["repo"], "--pin-sha-file", str(run_dir / "pin.sha")]
    if a.no_lock:
        argv.append("--no-lock")
    if a.no_gate3:
        argv.append("--no-gate3")
    if a.gate3_root:
        argv += ["--gate3-root", a.gate3_root]
    if a.gate3_dir:
        argv += ["--gate3-dir", a.gate3_dir]
    if ref and suite != "speed":
        argv += ["--forced-from", str(ref)]
    ns = evalh.build_parser().parse_args(argv)
    ns.goal_speed = {"plan": speed_plan(parse_lens(a.decode), parse_lens(a.prefill), a.warm_ttft), "gen": a.gen}
    mem = MemSampler(run_dir / "memavail.txt")

    def pre(Rx):
        st2 = env_state()
        goal["under_lock"] = st2
        Rx["goal"] = goal
        w = env_refusal(st2, a)
        if w:
            return "environment (under the lock): " + w
        mem.start()
        return None

    def post(Rx):
        mem.halt = True
        goal["end"] = env_state()
        goal["memavail"] = mem.summary()
        Rx["goal"] = goal

    ns.pre_hook, ns.post_hook = pre, post
    try:
        rc = evalh.run(ns)
    except SystemExit as e:                 # code pin / iommu / busy GPUs inside evalh: a refusal, not a crash
        mem.halt = True
        rc = 96
        Rx = {"name": name, "refused": re.sub(r"^REFUSED: ", "", str(e.code)), "goal": goal, "phases": {}}
        json.dump(Rx, open(run_dir / "run.json", "w"), indent=1)
        log("REFUSED:", e.code)
    R = json.load(open(run_dir / "run.json"))
    R.setdefault("goal", goal)
    metrics, flags = speed_metrics(samples_from_run(R, gspeed_only=True), decode_plan=parse_lens(a.decode)) \
        if suite != "quality" else ({}, [])
    quality = None
    if suite != "speed" and R.get("phases"):
        quality = quality_core(R)
        if ref:
            quality["vs_ref"] = quality_vs_ref(R, run_dir, ref, a.bars)
        quality["verdict"] = quality_verdict(quality, bool(cfg.get("lossless")), a.sanity_slack)
    line = build_line(suite, cfg["name"], cfg, R, run_dir, rc, metrics, flags, quality, extra_line)
    ledger_append(a.ledger, line)
    json.dump(line, open(run_dir / "goal-row.json", "w"), indent=1, ensure_ascii=False)
    print_row(line)
    return rc, line


def print_row(line):
    print("== %s  config %s  commit %s  rc %s%s" % (line["suite"], line["config"], (line["commit"] or "-")[:9],
                                                  line["rc"], ("  REFUSED: " + line["refused"]) if line["refused"] else ""))
    for k, v in sorted((line.get("metrics") or {}).items(), key=lambda kv: (kv[0].split("@")[0], metric_len(kv[0]))):
        print("   %-22s median %10.3f  n %d  %s" % (k, v["median"], v["n"], v.get("values")))
    for fl in line.get("speed_flags") or []:
        print("   flag:", fl)
    q = line.get("quality")
    if q:
        p = q.get("ppl") or {}
        print("   capped PPL all %s, target in top-20 %s; needle6k %s; long needle %s; sanity %s; problem rows %s; "
              "request errors %s" % (fmt(p.get("capped_ppl_all"), 4), fmt(p.get("target_in_top20_all"), 3),
                                     q.get("needle6k_found"), q.get("needle_long_found"),
                                     "%d/%d" % (q["sanity"]["ok"], q["sanity"]["n"]) if q.get("sanity") else None,
                                     q.get("problem_rows"), q.get("request_errors")))
        for t in p.get("texts") or []:
            print("     %-32s @%-5s capped PPL %8.3f  top-20 %.3f" % (t["source"], t["offset"], t["capped_ppl"],
                                                                     t["target_in_top20"]))
        vr = q.get("vs_ref")
        if vr:
            print("   vs %s: KL mean %s p95 %s, top-1 %s, PPL delta %s, bit-identical rows %s/%s, greedy-identical "
                  "prompts %s/%s" % (vr["ref"], fmt(vr["kl_mean"], 5), fmt(vr["kl_p95"], 5), fmt(vr["top1"], 4),
                                     fmt(vr["ppl_delta"], 5), *vr["bit_identical_rows"],
                                     *vr["greedy_identical_prompts"]))
        print("   verdict:", q["verdict"])


def fmt(x, d):
    return "-" if x is None else ("%." + str(d) + "f") % x


def metric_len(k):
    t = k.split("@")[1]
    return int(t[:-1]) * 1024 if t.endswith("K") else int(t)


def cmd_run(a):
    resolve_plan(a)
    cfg = load_config(a.config)
    ref = a.ref or (os.path.expanduser(cfg["ref"]) if cfg.get("ref") else None)   # config default reference
    rc, _ = one_run(a, cfg, a.name, a.suite, ref)
    return rc


def ccc_compare(m1, mc, m2, min_effect, min_n=3):
    """candidate vs the two controls, per metric. better / worse only when (1) every arm has >= min_n samples,
    (2) |delta vs the control mean| > max(control drift, min_effect), and (3) the candidate median lies outside the
    range of all control samples; otherwise "within noise" (or "not judged (n < 3)"). TTFT: lower is better."""
    out = {}
    for k in sorted(mc):
        if k not in m1 or k not in m2:
            continue
        c1, cc, c2 = m1[k]["median"], mc[k]["median"], m2[k]["median"]
        base = (c1 + c2) / 2
        if not base:
            continue
        drift = abs(c2 - c1) / base
        delta = cc / base - 1
        sign = -1 if k.startswith("ttft") else 1
        thr = max(drift, min_effect)
        ctrl = list(m1[k].get("values") or [c1]) + list(m2[k].get("values") or [c2])
        outside = cc > max(ctrl) or cc < min(ctrl)
        n = (m1[k]["n"], mc[k]["n"], m2[k]["n"])
        if min(n) < min_n:
            v = "not judged (n < %d)" % min_n
        elif delta * sign > thr and outside:
            v = "better"
        elif delta * sign < -thr and outside:
            v = "worse"
        else:
            v = "within noise"
        out[k] = {"control1": c1, "candidate": cc, "control2": c2, "delta": delta, "control_drift": drift,
                  "threshold": thr, "outside_control_range": outside, "n": n, "result": v}
    return out


def cmd_ccc(a):
    resolve_plan(a)
    A, B = load_config(a.control), load_config(a.candidate)
    group = a.name
    order = [("control1", A), ("candidate", B), ("control2", A)]
    lines = {}
    for i, (role, cfg) in enumerate(order, 1):
        log("=== CCC %s: %d/3 %s (%s)" % (group, i, role, cfg["name"]))
        rc, line = one_run(a, cfg, "%s-%d-%s" % (group, i, role), "speed", None,
                           {"ccc_group": group, "ccc_role": role})
        lines[role] = line
        if rc != 0:
            log("CCC stopped at %s: rc %d" % (role, rc))
            ledger_append(a.ledger, {"ts": utc(), "suite": "ccc", "ccc_group": group, "config": B["name"],
                                     "control": A["name"], "rc": rc, "verdict": "incomplete (rc %d at %s)" % (rc, role),
                                     "runs": {k: v["logs"]["run_dir"] for k, v in lines.items()}})
            return rc
    cmp = ccc_compare(lines["control1"]["metrics"], lines["candidate"]["metrics"], lines["control2"]["metrics"],
                      a.min_effect, a.ccc_min_n)
    res = [v["result"] for v in cmp.values()]
    verdict = "%d better, %d worse, %d within noise, %d not judged (min effect %.1f %%)" % (
        res.count("better"), res.count("worse"), res.count("within noise"),
        sum(1 for x in res if x.startswith("not judged")), 100 * a.min_effect)
    line = {"ts": utc(), "suite": "ccc", "ccc_group": group, "config": B["name"], "control": A["name"], "rc": 0,
            "commit": lines["candidate"]["commit"], "control_commit": lines["control1"]["commit"],
            "branch": lines["candidate"]["branch"], "comparison": cmp, "verdict": verdict,
            "runs": {k: v["logs"]["run_dir"] for k, v in lines.items()}}
    ledger_append(a.ledger, line)
    out = pathlib.Path(a.out_root) / (group + "-ccc.json")
    json.dump(line, open(out, "w"), indent=1)
    print("== CCC %s: %s vs control %s -> %s" % (group, B["name"], A["name"], verdict))
    for k, v in cmp.items():
        print("   %-22s c1 %9.3f  cand %9.3f  c2 %9.3f  delta %+6.2f %%  drift %5.2f %%  %s" % (
            k, v["control1"], v["candidate"], v["control2"], 100 * v["delta"], 100 * v["control_drift"], v["result"]))
    return 0


def cmd_ingest(a):
    run_dir = pathlib.Path(a.run_dir).resolve()
    R = json.load(open(run_dir / "run.json"))
    cfg = {"name": a.config_name, "lossless": a.lossless, "branch": a.branch, "_path": None, "notes": a.notes}
    suite = a.suite
    metrics, flags = speed_metrics(samples_from_run(R)) if suite != "quality" else ({}, [])
    quality = None
    if suite != "speed":
        quality = quality_core(R)
        if a.ref:
            # (never write into the ingested run's own directory: it may belong to another agent)
            out = pathlib.Path(a.compare_out or DEF_GOAL / "ingest" / ("%s-vs-%s" % (run_dir.name,
                                                                                   pathlib.Path(a.ref).name)))
            quality["vs_ref"] = quality_vs_ref(R, run_dir, a.ref, a.bars, out)
        quality["verdict"] = quality_verdict(quality, bool(a.lossless), a.sanity_slack)
    rc = 99 if R.get("blocked") else (1 if R.get("error") else 0)
    line = build_line(suite, a.config_name, cfg, R, run_dir, rc, metrics, flags, quality,
                      {"source": "ingest " + str(run_dir)})
    print_row(line)
    if not a.no_ledger:
        ledger_append(a.ledger, line)
    return 0


def cmd_selftest(a):
    T = [("391", {"kind": "number", "expect": "391"}, "chat", True),
         ("17 x 23 = 391", {"kind": "number", "expect": "391"}, "chat", True),
         ("392", {"kind": "number", "expect": "391"}, "chat", False),
         ("The answer is **15**.", {"kind": "number", "expect": "15"}, "chat", True),
         ("It arrives at 12:15.", {"kind": "time", "expect": "12:15"}, "chat", True),
         ("9:05", {"kind": "time", "expect": "09:05"}, "chat", True),
         ("12:51", {"kind": "time", "expect": "12:15"}, "chat", False),
         ("Desserts" + EOS_TEXT, {"kind": "word", "expect": "desserts"}, "chat", True),
         ("**B**", {"kind": "letter", "expect": "B"}, "chat", True),
         ("A) [1, 5, 3]", {"kind": "letter", "expect": "B"}, "chat", False),
         ("北京。", {"kind": "contains", "expect": "北京"}, "chat", True),
         ("so 12 pens cost 4 x 2 = 8 dollars.</think>\n\n12 pens cost $8.\n\n8", {"kind": "number", "expect": "8",
                                                                                "where": "last"}, "thinking", True),
         ("3 for 2, so 12 pens cost 8", {"kind": "number", "expect": "8", "where": "last"}, "thinking", False),
         ("</think>Alice is 20 years old.\n\n**20**", {"kind": "number", "expect": "20", "where": "last"},
          "thinking", True),
         ("$1,024", {"kind": "number", "expect": "1024"}, "chat", True)]
    bad = 0
    for text, chk, th, want in T:
        ok, got, why = check_answer(text, chk, th)
        flag = "ok " if ok == want else "BAD"
        bad += ok != want
        print("%s %-58r -> ok=%s got=%r %s" % (flag, text[:58], ok, got, why))
    print("selftest: %d of %d as expected" % (len(T) - bad, len(T)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--eval-dir", default=str(DEF_EVAL), help="prompt sets (prompts/, ppl/, goal/, needle-m3/)")
        p.add_argument("--ledger", default=str(DEF_LEDGER))
        p.add_argument("--bars", default=evalh.DEFAULT_BARS)
        p.add_argument("--sanity-slack", type=int, default=1, help="lossy configs: sanity may be this many below ref")

    def runopts(p):
        common(p)
        p.add_argument("--out-root", default=str(DEF_GOAL / "runs"))
        p.add_argument("--port", type=int, default=8095)
        p.add_argument("--gpu-approved", action="store_true", help="add OPTB_GPU_GATE=APPROVED (coordinator gate)")
        p.add_argument("--max-load", type=float, default=3.0)
        p.add_argument("--env-wait-s", type=int, default=0, help="before the lock: wait this long for a calm box")
        p.add_argument("--preset", choices=sorted(PRESETS), default="default",
                       help="speed plan: default (quick checks) or final (numbers for the user)")
        p.add_argument("--decode", help="ctx:samples,... (decode c1); overrides the preset")
        p.add_argument("--prefill", help="ctx:cold samples,... (prefill + cold TTFT); overrides the preset")
        p.add_argument("--warm-ttft", type=int, default=1, help="warm samples at a prefill-only length")
        p.add_argument("--gen", type=int, default=128, help="decode intervals per speed sample (writes gen+1)")
        p.add_argument("--forced-n", type=int, default=32)
        p.add_argument("--needle-set", default="needle-m3/v1b")
        p.add_argument("--min-effect", type=float, default=0.02, help="CCC: smallest change called better/worse")
        p.add_argument("--ccc-min-n", type=int, default=3, help="CCC: samples per arm needed for a better/worse call")
        p.add_argument("--rules-ok", action="append", help="an env switch a posted RULES.md gate allows")
        p.add_argument("--no-comm-check", action="store_true", help="tests only")
        p.add_argument("--no-lock", action="store_true", help="tests only (mock server, no GPU)")
        p.add_argument("--no-gate3", action="store_true", help="tests only")
        p.add_argument("--gate3-root")
        p.add_argument("--gate3-dir")

    r = sub.add_parser("run")
    runopts(r)
    r.add_argument("--config", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--suite", choices=("speed", "quality", "both"), required=True)
    r.add_argument("--ref", help="quality reference run dir (run.json with correct/forced/ppl rows)")
    c = sub.add_parser("ccc")
    runopts(c)
    c.add_argument("--control", required=True)
    c.add_argument("--candidate", required=True)
    c.add_argument("--name", required=True)
    i = sub.add_parser("ingest")
    common(i)
    i.add_argument("run_dir")
    i.add_argument("--config-name", required=True)
    i.add_argument("--suite", choices=("speed", "quality", "both"), default="both")
    i.add_argument("--ref")
    i.add_argument("--branch")
    i.add_argument("--notes")
    i.add_argument("--lossless", action="store_true")
    i.add_argument("--compare-out")
    i.add_argument("--no-ledger", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--preset", choices=sorted(PRESETS), default="default")
    p.add_argument("--decode")
    p.add_argument("--prefill")
    p.add_argument("--warm-ttft", type=int, default=1)
    p.add_argument("--gen", type=int, default=128)
    e = sub.add_parser("envcheck")
    e.add_argument("--max-load", type=float, default=3.0)
    e.add_argument("--no-lock", action="store_true")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if getattr(a, "eval_dir", None):
        evalh.EVAL = pathlib.Path(a.eval_dir).resolve()
        os.environ["EVALH_EVAL_DIR"] = str(evalh.EVAL)
    evalh.PHASES["gspeed"] = ph_gspeed
    evalh.PHASES["sanity"] = ph_sanity
    return {"run": cmd_run, "ccc": cmd_ccc, "ingest": cmd_ingest, "plan": cmd_plan, "envcheck": cmd_envcheck,
            "selftest": cmd_selftest}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
