# V9b run instructions (auditor CHECKPOINT-4 B.3; CHECKPOINT-6 section 1 binding; GATE 5 allows V9b at <= 4,096 context)

V9b: routed EP4 **4-rank sum vs the all-expert reference on layers 1, 14, 20 and 39**, bar 1e-3, GPU 0 only like
GATE 3 step 09, with **real router outputs for real tokens**. The same capture run also writes the V9c-s in-situ
Engram dump (CHECKPOINT-6 section 2, optb/v9c-tools).

Branch `optb/v9b-tools` (based on optb/integ 463039e71) adds:
| Piece | What |
|---|---|
| `deepseek_v41/diag_capture.rs` | Shared shape of the diagnostic capture hooks. See `lab-notes/optb/m2/v9b/HOOK-SHAPE.md` for how it fits with `engram_dump.rs` on optb/v9c-tools. **`check_at_load` (init.rs `new_with_pp`) fails the load if `ONECAT_DSV41_MOE_DUMP_DIR` or `ONECAT_DSV41_ENGRAM_DUMP_DIR` is set while CUDA graphs are on**, or if a value does not parse. `note_step` (prepare_step) keeps the step's first token ids and positions while a capture is armed |
| `deepseek_v41/moe_dump.rs` + 1 line in `forward.rs` | Capture hook, **off unless `ONECAT_DSV41_MOE_DUMP_DIR` is set**. After a chosen layer's routed MoE, each rank writes the FP16 block input (`d_block_in`), the router's global ids and weights, its own routed partial (`d_moe_out_fp32`), and the token ids and positions of the kept rows. This happens once per (rank, layer): on the first forward with >= 2 tokens, which is the prompt's first prefill chunk. `onecat bench` sends `--prompt` before its warmup streams, and init runs no dummy forward. Files are never overwritten. One log line per capture: `diag capture written capture=moe layer= rank= rows= num_tokens= pos0= tok0= dir=` |
| `exl3_gpu_check.rs::exl3_v9b_routed_layers` (`#[ignore]`) | The replay on one GPU. For each layer and each EP4 rank 0..3 in turn, it uses the engine's loader and LPT-by-bytes placement (`load_exl3_layer_experts`, the same `RankSlice` call as `weights.rs`) and the engine's `exl3_routed_forward`, on the captured inputs. It writes step 09's file names per layer and records `cudaMemGetInfo` used per rank (`vram_by_rank` in moe.json). It fails if used > 30,720 MiB |
| `exl3_gpu_check.rs::exl3_v9b_plan` (`#[ignore]`, CPU) | Working set from checkpoint metadata only |
| `exl3_integ_layer_dump` (step 09) | **Unchanged** |
| `tools/optb/v9b_check.py` | CPU side: every section-1 condition, one verdict. Reference = step 09's path (`integ_layer_check.decode`, float64 `dense_ref.py`) |
| `tools/optb/v9b_mock.py` | The CPU-mock dry run: positive + one planted fault per condition |
| `tools/optb/v9b-run.sh` | The driver used below |

No csrc change, so the identity set I (same lib hash, V4 run A on the merged head bit-identical to v4r-a on 4,481
rows) applies to the merged head.

## CHECKPOINT-6 section 1, condition by condition

`v9b_check.py` prints one `V9B Cn OK|FAIL ...` line per item and ends with one verdict. Exit codes:
- 0 PASS;
- 1 FAIL, or a condition not checked;
- 2 missing input;
- 3 REPORT: only C9 failed. Report the count and the largest difference to the auditor; this is not a pass.

| # | Condition | Where it is checked |
|---|---|---|
| C1 | GATE 3 run rules; capture = M3 config + the dump variables only, and the launch line shows it | `vrun.sh` launch lines in `$V/vrun.log`: capture and hookoff on the same commit and M3 config (GRAPHS=0); capture overrides are only `ONECAT_DSV41_(MOE\|ENGRAM)_DUMP_*`; hookoff has none. `v9b-run.sh` unsets any inherited dump variable. The engine refuses the load if graphs are on |
| C2 | 16 capture lines, 512 tokens in the step, 64 rows, row 0 = position 0 | The step log's `capture=moe` lines: one per (layer, rank), `num_tokens=512 rows=64 pos0=0`. Also the files: meta, and `pos_rR.i32` = 0..63. Checked right after `capture` (`--lines-only`) and again in `check` |
| C3 | 4 ranks captured identical input, ids and weights, bit for bit, every layer | x / ids / w / tok / pos files of ranks 0-3 compared as bytes |
| C4 | Hook on vs hook off: 48/48 greedy rows | `v9b-run.sh cmp` = `vrun.sh cmp v9b-capture v9b-hookoff` (compare_lp, top-20 bits); want 48 compared, 48 bit-identical |
| C5 | Local sets partition 0..383; engine's sets equal the replay's | replay `moe.json` sets; capture `meta_rR.json` `local_experts`; also "the replay used the captured x/ids/w" |
| C6 | Each rank < 2e-3; replay sum < 1e-3; **engine's own 4-rank sum < 1e-3 (the M3 evidence)** | the replay ranks and the engine ranks each against their local-expert reference; both sums against the all-expert reference |
| C7 | Worst single row of either sum < 2e-3 | per-row rel of the replay sum and of the engine sum |
| C8 | Every rank owns >= 1 chosen slot in the checked rows, every layer; distinct experts reported | chosen slots per rank in rows 0..`--tokens`-1 (else raise `TOKENS=`) |
| C9 | Replay vs engine: 0 differing values | float32 bits of the replay partials vs `y_rR.f32`. Non-zero -> **REPORT** (count, largest abs difference) |
| C10 | Every GPU <= 30,720 MiB in both runs; replay used memory per rank logged | `vram_peak_mib` in `gpu_cmd.json` of capture, hookoff and replay; `vram_by_rank` from replay `moe.json` printed |

M3-CONFIG.md belongs to m3. GATE 6 / CHECKPOINT-6 want every diagnostic variable listed there as "unset in every
M3 step except the named capture step": `ONECAT_DSV41_MOE_DUMP_*`, `ONECAT_DSV41_ENGRAM_DUMP_*` and
`ONECAT_DSV41_OP_PROF`. This branch does not edit that file. m3 should add the line in the integ merge.

## Commands (the M3 agent, after the ONE merge push of optb/v9b-tools + optb/v9c-tools into optb/integ, and the rebuild)

All paths are defaults of `v9b-run.sh`: `W=~/ai-lab/optb/wt-integ`, `V=~/ai-lab/bench/2026-12-18-optb/m3/validation`,
output `V9=$V/v9b`.
```
T=~/ai-lab/optb/wt-integ/tools/optb
bash $T/v9b-run.sh plan      # CPU, optional: re-logs the working-set table below for the merged build
bash $T/v9b-run.sh capture   # GPU 0-3: one M3-config step (vrun.sh v9b-capture, prompt 03), MoE + Engram hooks on;
                             #   then C2/C3 from the log and files, and the per-GPU peak
bash $T/v9b-run.sh hookoff   # GPU 0-3: the same step, same binary and M3 config, no dump variable; peak; 0 capture lines
bash $T/v9b-run.sh cmp       # CPU: "V9B_HOOK hook-on vs hook-off: 48/48 bit-identical" wanted
bash $T/v9b-run.sh replay    # GPU 0 only, evalh gpu-cmd + ft-step.sh like step 09; peak
bash $T/v9b-run.sh check     # CPU, float64 reference, 16 rows x 4 layers, 4 jobs -> "V9B PASS layers [1, 14, 20, 39] ..."
bash $T/v9b-run.sh insitu    # CPU: V9c-s, tools/optb/v9c/run_v9c.sh insitu $V9/capture-engram (Engram agent's verdict)
```

`capture` expands to the following (M3 config plus four diagnostic variables; nothing else changes):
```
M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-capture 3 \
  ONECAT_DSV41_MOE_DUMP_DIR=$V9/capture ONECAT_DSV41_MOE_DUMP_LAYERS=1,14,20,39 ONECAT_DSV41_MOE_DUMP_ROWS=64 \
  ONECAT_DSV41_ENGRAM_DUMP_DIR=$V9/capture-engram
```
and `hookoff` to `M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-hookoff 3`. `capture` refuses if
`$V9/capture` or `$V9/capture-engram` exists.

`replay` runs:
```
env CUDA_VISIBLE_DEVICES=0 ONECAT_EXL3_DIR=/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3 ONECAT_INTEG_GPU=0 \
  ONECAT_EXL3_KSPLIT=1 ONECAT_V9B_CAPTURE=$V9/capture ONECAT_V9B_LAYERS=1,14,20,39 ONECAT_INTEG_CHECK_OUT=$V9/replay \
  <onecat_models test bin> --ignored --exact deepseek_v41::exl3_gpu_check::exl3_v9b_routed_layers --nocapture --test-threads 1
```
inside `evalh.py gpu-cmd --out $V9/runs/v9b-replay -- ... bash ft-step.sh v9b-replay -- ...`.

`check` runs:
```
python3 -I $T/v9b_check.py --mia .../mia-exl3 --ref-module ~/ai-lab/bench/2026-12-18-optb/dense/dense_ref.py \
  --replay $V9/replay --capture $V9/capture --layers 1,14,20,39 --tokens 16 --jobs 4 --cache $V9/refcache \
  --json $V9/v9b-check.json --step-log $V/steps/v9b-capture/step.log --vrun-log $V/vrun.log \
  --prompt-ids $E/prompts/03-en-summary.ids \
  --hook-cmp $V/cmp-v9b-capture-vs-v9b-hookoff.json --bar-mib 30720 \
  --gpu-json capture=$V/runs/v9b-capture/gpu_cmd.json --gpu-json hookoff=$V/runs/v9b-hookoff/gpu_cmd.json \
  --gpu-json replay=$V9/runs/v9b-replay/gpu_cmd.json
```
`--prompt-ids` is informational only: the engine tokenizes the prompt text, so the captured tokens are printed
next to the ids file, not judged.

## Numbers (logs in `~/ai-lab/bench/2026-12-18-optb/m2/v9b/` = `M/`; copies in `lab-notes/optb/m2/v9b/logs`)

**Working set on GPU 0** (`M/plan.log`, CPU, metadata of the real checkpoint, 64 tokens, ksplit 1).

The replay holds one rank's experts at a time:

| layer | expert parts per rank, MiB | workspace | I/O | largest rank total |
|---|---|---|---|---|
| 1 | 631.27 to 632.67 | 23.44 MiB | 1.88 MiB | 658.00 MiB |
| 14 | 631.27 to 631.97 | 23.44 MiB | 1.88 MiB | 657.29 MiB |
| 20 | 631.27 to 632.67 | 23.44 MiB | 1.88 MiB | 658.00 MiB |
| 39 | 631.27 to 631.97 | 23.44 MiB | 1.88 MiB | 657.29 MiB |
| 0 (step 09 calibration) | 631.27 to 631.97 | | | 657.29 MiB |

- Every layer: 96 experts per rank, and the local sets partition 0..383.
- **THEORETICAL projection of the GPU 0 peak**: 658.00 MiB of buffers + ~359 MiB of CUDA context and session ≈
  **1,017 MiB**, against the 30,720 MiB bar.
  - The ~359 MiB comes from GATE 3 step 09's measured peak of 992 MiB with layer 0's largest rank (631.97 MiB of
    experts + ~1.5 MiB workspace at 4 tokens).
- The replay test logs the real value per rank (`used_mib_after_forward` in `replay/L*/moe.json`), and ft-step.sh
  logs the 100 ms peak.

**CPU-mock dry run, round 2** (`M/r2/dryrun.log`, 2026-12-19 11:39-11:46 UTC). Mock tokens, mock expert % 4
placement, real Mia experts of layers 1 and 39, 2 rows, mock "GPU" outputs in float32. It also writes mock run
evidence: capture lines, launch lines, compare JSON and gpu_cmd.json. Each case must give the expected exit code
**and exactly the expected set of failed conditions**. Result: `V9B_DRYRUN PASS`, 15/15.

| case | rc want / got | failed want = got | key line |
|---|---|---|---|
| positive | 0 / 0 | none | replay and engine sum rel 1.988e-06 (L1) / 2.060e-06 (L39); worst row 2.051e-06 / 2.087e-06; replay vs engine 0/40960 differ |
| N1 rank 2 drops token 0 | 1 / 1 | C6 C7 C9 | sum rel 5.119e-01; replay vs engine 5120 differ, largest 4.235e-01 |
| N2 rank 3 captured a different x bit | 1 / 1 | C3 | |
| N3 expert 0 owned by no rank | 1 / 1 | C5 C6 | |
| N4 replay outputs x (1 + 3e-3) | 1 / 1 | C6 C7 C9 | sum rel 3.000e-03 |
| N5 one engine value off by 1 ulp | **3 / 3 (REPORT)** | C9 | "1/40960 float32 values differ, largest abs diff 1.490e-08" |
| N6 one small row bad in both replay and engine | 1 / 1 | **C7 only** | worst row 3.000e-03 at row 1 while the sums stay at 1.051e-04 |
| N7 one capture line missing | 1 / 1 | C2 | |
| N8 pos0 = 1 | 1 / 1 | C2 | |
| N9 hook on vs off 47/48 | 1 / 1 | C4 | |
| N10 one GPU at 30,721 MiB | 1 / 1 | C10 | |
| N11 an extra non-dump override on the capture line | 1 / 1 | C1 | |
| N12 `--tokens 1`: rank 3 has no slot on L39 row 0 | 1 / 1 | C8 | "chosen slots per rank {0: 2, 1: 2, 2: 2, 3: 0}" |
| `--lines-only` positive / N7 | 0 / 0, 1 / 1 | | |

Round 1 (`M/dryrun.log`, 4 cases) is superseded.

**CPU checks, round 2** (`M/r2/rust_checks.out`). No GPU: CUDA_VISIBLE_DEVICES was empty for every step.
- clippy `-D warnings` with the base `init.rs:709` lint allowed: rc 0.
- Release build: rc 0.
- 6/6 unit tests: `diag_capture_{cfg_parse, layer_list, refuses_graphs, specs_distinct, step_rows_and_claim}` and
  `moe_dump_capture_round_trip`.
- fmt and hygiene: only the base violations of 463039e71 remain:
  - init.rs fmt drift and the init.rs:709 lint;
  - the LOC caps on init.rs, engram_host.rs, dense_gpu_check.rs and engram_tests.rs;
  - dense_fmt.rs:381 `.expect`.
  m3's hygiene fixes are due in the same merge push.

**Trial merge with optb/v9c-tools at 1b625a2b3** (`M/r2/trial.out`):
- `git merge-tree`: clean.
- On the merged tree: clippy rc 0, and 8/8 unit tests including the Engram agent's 2 `engram_dump` tests.

Reference cost, measured in the dry runs: 12 experts in 52-57 s with 4 jobs (round 1). Round 2 took 62 s (L1) and
161 s (L39) for 12 experts each, with other work on the lab: `uptime` at 11:39:44 UTC showed load 9.12 / 11.76 / 10.92. One float64 expert decode takes 17.1 s
single-threaded (measured 2026-12-19 on the lab). So `check` at 16 tokens (at most 96 distinct experts per layer)
takes about 7 min per layer, ~30 min for all 4 (THEORETICAL, from those two measurements). Re-runs hit `--cache`.

## Not covered on the CPU

- The engine hooks, the load-time refusal inside a real engine load, and the replay test have not run (no GPU in this
  task).
- Their file formats are covered by the CPU round-trip test `moe_dump_capture_round_trip`, which writes with the
  hook's writer and reads with the replay's reader, bit for bit.
- The refusal rule is covered by `diag_capture_refuses_graphs`, which calls the same `check` that `check_at_load`
  calls.
- The capture assumes every TP4 rank runs the MoE on the same tokens: the block all-reduce sums `[num_tokens, H]`.
  `check` verifies this per layer (C3: the 4 captures must be bit-identical).
