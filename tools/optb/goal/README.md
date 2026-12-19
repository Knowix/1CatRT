# W11 goal harness (tools/optb/goal)

The measuring stick for the W11 goal (lab-notes/optb/goal/PLAN.md): DeepSeek-V4.1-Flash-1214 on 4x V100 as fast as
possible, with quality close to the original. One server launch = one run = one JSON line in the ledger
`~/ai-lab/bench/2026-12-18-optb/goal/ledger.jsonl`. Owner: agent "eval". CPU-tested only; no GPU run yet.

Built on `evalh.py` (the M3 eval harness) and the M3 launch (`tools/optb/dsv41_mia_tp4.sh serve` + an env file
such as `tools/optb/m3val/m3-config.env`). Every GPU rule of evalh applies unchanged: `~/ai-lab/optb/gpu.lock` for
the whole run, iommu=pt, the GATE 3 AER watcher on the shared `m4/snaps` history (BLOCKED marker, rc 99/98), the
comm check (rc 97), the code pin, 100-ms VRAM sampling, RSS/VmHWM, the AER guard. **GPU runs only with the
coordinator's gate, and only with `--gpu-approved`** (which adds `OPTB_GPU_GATE=APPROVED`; without it the launcher
refuses).

## Files

| file | what |
|---|---|
| `goal.py` | `run`, `ccc`, `ingest`, `plan`, `envcheck`, `selftest` |
| `goal_summary.py` | best-so-far table (markdown) from a ledger |
| `mkgoal.py EVALDIR` | builds `EVALDIR/goal/speed` (exact-length prompts) and `EVALDIR/goal/sanity` (checked answers) |
| `evalh.py` | vendored copy of `~/ai-lab/bench/2026-12-18-optb/eval/evalh.py` (= `evalh-next.py`, md5 2099e818..., with the E3 fix) plus three marked "goal:" changes: `EVALH_EVAL_DIR` override, `pre_hook`/`post_hook` in `run()` (environment check under the lock, rc 96), `build_parser()` split out of `main()` |
| `mock_engines.py` | CPU mock server (from the eval dir) plus a prefix cache, cached-token reporting and set prefill/decode speeds |
| `gate3_fake.py` | fake sysfs AER tree for the tests |
| `configs/m3-eager.json` | the W11 baseline: M3 pre-registered config + amendments 1-2, eager |
| `configs/test/mock-*.json` | TEST ONLY mock configs (`mock_launch`) |
| `test_goal.sh [OUT]` | every check below, CPU only |

Prompt data lives in the eval dir (`--eval-dir`, default `~/ai-lab/bench/2026-12-18-optb/eval`): `prompts/` (V4's 20),
`ppl/` (6 capped-PPL texts), `needle-m3/v1b` (V1b's p19 + 65,967-token three-passphrase needle), `goal/speed`,
`goal/sanity` (from `mkgoal.py`, built 2026-12-19 13:1x UTC).

## Config

```json
{"name": "m3-eager", "repo": "~/ai-lab/optb/wt-integ", "pin": "<full commit sha>",
 "launcher": "tools/optb/dsv41_mia_tp4.sh", "env_file": "tools/optb/m3val/m3-config.env",
 "env": {"GRAPHS": "1"}, "lossless": true, "notes": "..."}
```

`env_file` (relative to `repo`) is read first, then `env` overrides it. The launch string is
`env [OPTB_GPU_GATE=APPROVED] CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_P2P_DISABLE=1 PORT=... <env> LOGDIR=RUN/launcher bash
REPO/LAUNCHER serve`. Refused: a config that sets OPTB_GPU_GATE, LOGDIR, PORT or CUDA_DEVICE_ORDER, sets
NCCL_P2P_DISABLE to anything but 1, or turns ONECAT_HIER_TP4 on without `--rules-ok ONECAT_HIER_TP4` (only after a
posted gate). `pin`: evalh refuses a dirty tree or HEAD != pin (rc 96 here). `lossless` picks the quality verdict.

Configs (2026-12-19, coordinator): `m3-eager` = baseline, pinned to optb/integ **0f0bd3261** in `wt-integ` (the
hygiene merge of 463039e71); `fast-graphs-hostgap` = candidate, `wt-hostgap` at f42822c16, GRAPHS=1,
ONECAT_DSV41_HOSTGAP=1, onecat from `~/ai-lab/optb/target-hostgap` (env ONECAT; its sha256 is hashed into the
ledger, since evalh's pin only hashes REPO/crates/target), lossless claim; `option-x` = M3 config with the official
FP8 dense (launcher variables DENSE_SOURCE=official, OFFICIAL_DENSE_DIR=.../official-dense), lossy arm. All three
have `"ref": v4r-a` (used when `--ref` is not given). A config's optional `"ref"` is the default quality reference.

## Commands

```bash
cd ~/ai-lab/optb/wt-goal/tools/optb/goal; PY=~/ai-lab/scratch/maya-ds/.venv/bin/python
$PY -I goal.py plan                                   # sample plan + THEORETICAL duration
$PY -I goal.py envcheck                               # rc 0, or 96 with the reason
# one config, speed suite (GPU: only with the coordinator's gate)
$PY -I goal.py run --config configs/m3-eager.json --name base-s1 --suite speed --gpu-approved   # quick
$PY -I goal.py run --config configs/m3-eager.json --name base-f1 --suite speed --preset final --gpu-approved
# quality suite against a reference run (V4-format run.json: correct/forced/ppl rows; e.g. the official-model
# reference of W10, or the control config's own quality run)
$PY -I goal.py run --config CAND.json --name cand-q1 --suite quality --ref ~/ai-lab/bench/2026-12-18-optb/goal/runs/base-q1 --gpu-approved
# control - candidate - control (three launches, speed suite)
$PY -I goal.py ccc --control configs/m3-eager.json --candidate configs/fast-graphs-hostgap.json --name ccc-fgh1 --preset final --gpu-approved
$PY -I goal.py run --config configs/option-x.json --name optx-q1 --suite quality --gpu-approved     # ref v4r-a from the config
# a row from an existing evalh run (no GPU)
$PY -I goal.py ingest ~/ai-lab/bench/2026-12-18-optb/eval/runs/v4r-b --config-name m3-eager --suite quality --ref ~/ai-lab/bench/2026-12-18-optb/eval/runs/v4r-a --lossless
$PY -I goal_summary.py                                # best-so-far table of the real ledger
bash test_goal.sh                                     # all CPU checks (~15 min)
```

Plan presets: `--preset default` (quick checks: prefill 2048:3,16384:3,65536:2) and `--preset final` (prefill
2048:3,16384:3,65536:3, so a CCC can judge 64K prefill; THEORETICAL ~47 min + load per launch). **Final ledger
numbers for the user come from `final` runs only**: every ledger line has `plan` (`default`, `final`, or
`...+override` when `--decode/--prefill` were given), and `goal_summary.py` prints a FINAL best-so-far table from
`plan == "final"` rows before the all-plans table.

Other options: `--decode 512:6,4096:6,16384:6,65536:6`, `--prefill ...` (override the preset), `--gen 128`,
`--max-load 3.0`, `--env-wait-s 0`, `--min-effect 0.02` and `--ccc-min-n 3` (CCC), `--bars kl_mean=0.01,top1=0.97,ppl_delta=0.005`,
`--sanity-slack 1`, `--forced-n 32`, `--needle-set needle-m3/v1b`, `--port 8095`, `--ledger`, `--out-root`
(default `~/ai-lab/bench/2026-12-18-optb/goal/runs`). Test-only: `--no-lock --no-gate3 --gate3-root --gate3-dir
--no-comm-check`.

Exit codes: 0 ok, 1 error, 96 environment / pin / busy-GPU refusal, 97 comm check, 98 GATE 3 limit, 99 BLOCKED
(stop ALL GPU work and report).

## Speed suite (phase `gspeed`)

Prompts: `goal/speed/L{512,2048,4096,16384,65536}-v{0..3}.ids`, chat template, **exactly L tokens with the real
tokenizer** (nonce line, haystack of the 65K needle cut on a token boundary, a " ." filler of one token per unit,
"summarise the text above"). Each variant has its own nonce right after the template start, so nothing but the
first ~3 tokens can be reused from a prefix cache.

Per context L: `cold` samples (variant 0, 1, ...) then `warm` samples (the last cold prompt again). Each sample
writes gen+1 = 129 tokens, EOS banned, logprobs off; a 16-token warm-up request on a 256-token prompt comes first.
Per sample: TTFT (submit -> first streamed token), decode tok/s = gen / (last - first token time) (as
`m3/amend2/speed_gate.py`), cached tokens from the stream usage (`prompt_tokens_details.cached_tokens`) and from the
`/v1/1cat/status` hit-token delta. Row metrics (median, n, all values):

- `decode_c1@L`: every sample at L without error (cold and warm; decode does not depend on how the prompt was read)
- `prefill@L` = L / TTFT and `ttft_cold@L`: cold samples with 0 cached tokens only (others are flagged and left out)
- `ttft_warm@L` with the median cached tokens; a warm sample with 0 cached tokens is flagged

Default plan (`goal.py plan`): 512 1 cold + 5 warm; 2048 3 cold + 1 warm; 4096 1 + 5; 16384 3 + 3; 65536 2 + 4 =>
>= 6 decode samples at 512 / 4K / 16K / 64K, 3/3/2 cold prefill samples at 2K/16K/64K. THEORETICAL duration at the
M3 eager baseline (prefill 99 tok/s, decode 24 tok/s): ~36 min + ~4 min load; decode at 64K will be slower than
24 tok/s, so this is a lower bound. A CCC is three such launches.

## Quality suite (phases correct, forced, ppl, needle65k, sanity)

- `correct`: V4's 20 prompts, greedy, top-20 rows (prompt 20 = the 6,050-token needle).
- `forced`: teacher-forced rows on `--ref`'s greedy continuation (`--forced-n 32 --forced-all`, as V4; without
  `--ref` the run's own).
- `ppl`: the 6 capped-PPL texts (`ppl/`, 6 x 255 positions).
- `needle65k` with `needle-m3/v1b`: p19 + the 65,967-token needle with 3 passphrases (found = all 3).
- `sanity`: 16 short questions with checked answers (arithmetic, time, primes, an equation, Python/C/JS output, a
  bug-spotting letter, a reversed word, a weekday, 2 Chinese, 2 in thinking mode with up to 1,536 tokens). Rules in
  `goal.py check_answer`: a number answer passes when the first or the last number equals the expected value (thinking
  mode: the last one, after `</think>`; no `</think>` = fail).

Quality row: per-text and pooled capped PPL + target-in-top-20 (evalh `capped_nll`, text keys when the server has no
ids: the E3 fix), needle 6K found, long needle found, sanity x/16, rows with non-finite/impossible values, request
errors. With `--ref`: evalh `compare` (written to `RUN/compare-vs-REF/`): KL mean/p95 and top-1 on the forced rows,
capped PPL delta, bit-identical rows, greedy-identical prompts. Verdict:

- `"lossless": true`: **PASS lossless** iff greedy tokens identical on every prompt, the same sanity answers,
  needles not worse, no problem rows.
- otherwise: **PASS lossy** iff the A/B bars hold (default KL mean < 0.01, top-1 > 0.97, capped PPL delta <= +0.5 %),
  needles not worse, sanity >= ref - 1, no problem rows.
- no `--ref`: "recorded (no reference)".

## Environment check

Before the lock (optionally waiting `--env-wait-s`), again under the lock just before the engine starts, and at the
end: 1-min load must be <= `--max-load` (3.0) and no foreign GPU compute process may exist; also recorded: load
5/15, MemAvailable, the top CPU processes, AER [correctable, nonfatal, fatal] of each device on the CPU->GPU chain.
MemAvailable every 1 s for the whole run (`RUN/memavail.txt`; baseline, min, drop in the ledger).

## Ledger line (`ledger.jsonl`)

`ts, suite (speed|quality|both|ccc), config, config_file, lossless, notes, repo, branch, commit, lib_sha256,
onecat_sha256, env (config env), env_file_sha256, env_onecat (process env), launch, run_started, run_finished,
load_s, rc, refused, error, blocked, killed_by, metrics, speed_flags, quality, verdict, resources (VRAM peak per GPU,
samples, samples over 30,720 MiB, VmHWM, MemAvailable), env_check (pre_lock, under_lock, end), aer_diff, gate3 (rc,
increases, switch-B events), logs (run_dir, run.json, report.md, engine.log, launcher LOGDIR, gate3.log,
vram-100ms.csv, memavail.txt)`; CCC lines add `ccc_group, ccc_role`, and one `suite: ccc` line holds the comparison
(per metric: control1, candidate, control2, delta vs the control mean, control drift, result. better / worse only
when every arm has >= 3 samples, |delta| > max(control drift, --min-effect) and the candidate median lies outside
the range of all control samples; else within noise, or "not judged (n < 3)"; TTFT lower is better). Lines are appended under flock.

## Checks run (CPU only, 2026-12-19; `test_goal.sh`, output `~/ai-lab/bench/2026-12-18-optb/goal/test-goal.out`)

Reproduction by `goal.py ingest` of existing run.json files (no GPU), against the published numbers:

| run | goal.py | published |
|---|---|---|
| speed-old (92422c80d) | prefill@7588 99.074 [93.385, 99.074, 99.115]; decode 22.887 [22.957, 22.887, 20.722] | 99.07 / 22.89 (`m3/amend2/speed-gate.txt`) |
| speed-new (463039e71) | prefill@7588 99.323 [91.66, 99.323, 99.374]; decode 23.783 [21.646, 24.51, 23.783] | 99.32 / 23.78 |
| v1b-r3 | prefill@65967 99.516 (TTFT 662.880 s), p19 TTFT 80.943 s, long needle found | 99.52, 662.9 s, 80.9 s, 3/3 (M3-REPORT A2.4/A2.5) |
| v4r-a | capped PPL 1.172 / 1.284 / 1.492 / 1.186 / 8.756 / 12.804, all 2.5857, top-20 0.920, needle 6K found | same (M3-REPORT V4 (iii)) |
| v4r-b vs v4r-a | 4,481/4,481 rows identical, greedy 20/20, KL 0, top-1 1.0000 -> PASS lossless | same (A2.2) |
| e3-ppl | C3 1.341 / 0.988, C4 1.294 / 0.984 | same (E3) |

v1b-r3's decode numbers are left out (its requests carried top-20 logprobs); speed-old/new have 3 decode samples,
so the row is flagged "< 6".

Mock runs (`configs/test`, fake AER tree, no lock; box load 30-40 from other agents' builds): both suites rc 0;
CCC mock-a / mock-fast (decode +15 %) / mock-a (`mock-ccc2`, after the noise-aware rule): decode "better" at every
context (+8.5 to +13.7 %), 0 worse, prefill and TTFT "within noise" or "not judged (n < 3)" (the 1-sample cold
lengths and the 2-sample 64K prefill; the first version of the rule had called prefill@512 / ttft_cold@512 "worse"
on one sample each, -2.2 %, which is why the rule now needs n >= 3 and a candidate outside the control range;
`--ccc-min-n`, or `--prefill 2048:3,16384:3,65536:3` to have 64K prefill judged, ~11 min more per launch);
mock-fast vs mock-a quality:
PASS lossless (4,874/4,874 rows); mock-noisy (noise 0.15) vs mock-a: KL 0.0075, top-1 0.977, PPL delta +0.63 % ->
FAIL lossy; `--max-load 0.01` -> rc 96; switch-B +3 during a run -> rc 98; nonfatal +1 -> rc 99 + BLOCKED in the fake
tree, next run refused rc 99; wrong pin -> rc 96. The real `m4/snaps` was never used.
