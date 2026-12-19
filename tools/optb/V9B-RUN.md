# V9b run instructions (auditor CHECKPOINT-4 B.3; GATE 5 allows V9b at <= 4,096 context)

V9b: routed EP4 **4-rank sum vs the all-expert reference on layers 1, 14, 20 and 39**, bar 1e-3, GPU 0 only like
GATE 3 step 09, with **real router outputs for real tokens**.

Branch `optb/v9b-tools` (based on optb/integ 463039e71) adds:
| Piece | What |
|---|---|
| `deepseek_v41/moe_dump.rs` + 2 lines in `forward.rs` | Capture hook, **off unless `ONECAT_DSV41_MOE_DUMP_DIR` is set**. After a chosen layer's routed MoE, each rank writes the FP16 block input (`d_block_in`), the router's global ids and weights, and its own routed partial (`d_moe_out_fp32`). This happens once per (rank, layer): on the first forward with >= 2 tokens, which is the prompt's first prefill chunk. `onecat bench` sends `--prompt` before its warmup streams, and init runs no dummy forward. It syncs the stream, so eager only; the M3 config runs GRAPHS=0. Files are never overwritten |
| `exl3_gpu_check.rs::exl3_v9b_routed_layers` (`#[ignore]`) | The replay on one GPU. For each layer and each EP4 rank 0..3 in turn, it uses the engine's loader and LPT-by-bytes placement (`load_exl3_layer_experts`, the same `RankSlice` call as `weights.rs`) and the engine's `exl3_routed_forward`, on the captured inputs. It writes step 09's file names per layer and records `cudaMemGetInfo` used per rank. It fails if used > 30,720 MiB |
| `exl3_gpu_check.rs::exl3_v9b_plan` (`#[ignore]`, CPU) | Working set from checkpoint metadata only |
| `exl3_integ_layer_dump` (step 09) | **Unchanged** |
| `tools/optb/v9b_check.py` | CPU side. Reference = step 09's path: `integ_layer_check.decode` with float64 `dense_ref.py`. Details below |
| `tools/optb/v9b_mock.py` | The CPU-mock dry run |
| `tools/optb/v9b-run.sh` | The driver used below |

What `v9b_check.py` checks, per layer:
- the 4 ranks' local sets partition 0..383;
- each rank vs its local-expert reference, rel < 2e-3 (step 09's per-rank bar);
- **the sum of the 4 ranks vs the all-expert reference, rel < 1e-3**;
- with the capture:
  - the 4 ranks captured bit-identical x / ids / w, and the replay used them;
  - the engine's own local sets equal the replay's;
  - the engine's in-situ 4-rank sum is held to the same 1e-3 bar;
  - replay vs engine differing float32 values are reported; 0 is expected.

## Commands (the M3 agent, after merging optb/v9b-tools into optb/integ and rebuilding)

All paths are defaults of `v9b-run.sh` (`W=~/ai-lab/optb/wt-integ`, output `V9=~/ai-lab/bench/2026-12-18-optb/m3/validation/v9b`).
```
T=~/ai-lab/optb/wt-integ/tools/optb
bash $T/v9b-run.sh plan      # CPU, optional: re-logs the working-set table below for the merged build
bash $T/v9b-run.sh capture   # GPU 0-3, one M3-config engine step (vrun.sh v9b-capture, prompt 03, 714 tokens)
bash $T/v9b-run.sh replay    # GPU 0 only, evalh gpu-cmd + ft-step.sh like step 09
bash $T/v9b-run.sh check     # CPU, float64 reference, 16 tokens x 4 layers, 4 jobs -> "V9B PASS layers [1, 14, 20, 39]"
```

`capture` expands to the following (M3 config plus three diagnostic variables; nothing else changes):
```
M3CFG=$T/m3val/m3-config.env bash $T/m3val/vrun.sh v9b-capture 3 \
  ONECAT_DSV41_MOE_DUMP_DIR=$V9/capture ONECAT_DSV41_MOE_DUMP_LAYERS=1,14,20,39 ONECAT_DSV41_MOE_DUMP_ROWS=64
```
Expect 16 lines `routed-MoE capture written` (4 ranks x 4 layers), and `"num_tokens": 512` in every
`capture/L*/meta_r*.json`: prompt 03's first prefill chunk, 64 rows kept with position 0 first. `capture` refuses if
`$V9/capture` already exists.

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
  --json $V9/v9b-check.json
```
Exit 0 = PASS, 1 = FAIL, 2 = missing input.

## Numbers (logs in `~/ai-lab/bench/2026-12-18-optb/m2/v9b/` = `M/`)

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

**CPU-mock dry run** (`M/dryrun.log`; mock tokens and mock expert % 4 placement on real Mia experts of layers 1 and 39;
the mock "GPU" outputs are float32):

| case | expected rc | got | key line |
|---|---|---|---|
| positive | 0 | 0 | sum rel 2.087e-06 (L1), 2.191e-06 (L39); replay vs engine 0/40960 differ |
| N1: rank 2 drops token 0 | 1 | 1 | rank 2 rel 6.839e-01; sum 3.653e-01 FAIL |
| N2: rank 3 captured a different x bit | 1 | 1 | "4 ranks captured identical x/ids/w bits: False" |
| N3: expert 0 owned by no rank | 1 | 1 | partition False; rank 0 rel 8.909e-01 |
| N4: replay outputs x (1 + 2e-3) | 1 | 1 | sum rel 2.000e-03 > 1e-3 |

Reference cost, measured in the dry run: 12 experts in 52-57 s with 4 jobs. One float64 expert decode takes 17.1 s
single-threaded (measured 2026-12-19 on the lab). So `check` at 16 tokens (at most 96 distinct experts per layer)
takes about 7 min per layer, ~30 min for all 4 (THEORETICAL, from those two measurements). Re-runs hit `--cache`.

## Not covered on the CPU

- The engine hook and the replay test have not run (no GPU in this task).
- Their file formats are covered by the CPU round-trip test `moe_dump_capture_round_trip`, which writes with the
  hook's writer and reads with the replay's reader, bit for bit.
- The capture assumes every TP4 rank runs the MoE on the same tokens: the block all-reduce sums `[num_tokens, H]`.
  `check` verifies this per layer (the 4 captures must be bit-identical).
