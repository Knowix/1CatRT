# V9c parts 1-2 and E2: Engram output against DeepSeek's reference

Auditor rows: CHECKPOINT-4 B.3 (V9c), CHECKPOINT-5 section 2 (E2), RULES.md GATE 5 (context <= 4,096 while V4 (i)
is open). Branch `optb/v9c-tools` (base optb/integ 463039e71). GPU 0 only. Not in the serving path.

## Pieces

| file | what |
|---|---|
| `crates/onecat-models/src/deepseek_v41/engram_v9c_check.rs` | `#[ignore]` test `engram_v9c_dump`: the engine's own Engram path (host hashing + RAM cache + table reads, row upload, Q5_K decode, wkv FP8 GEMM per TP rank in QPN8 layout, gate) for layers 1 and 14 on given token ids, dumped. Two passes per run: `prefill` (512-token chunks) and `decode` (chunks, then 8 single-token steps) |
| `engram.rs`, `weights.rs` | refactor only: `run_engram`'s three steps and the load-time wkv prepack moved into `engram_decode_rows`, `engram_wkv_gemm`, `engram_gate`, `engram_prepack_wkv_qpn8`, so the test calls the same code as the engine. No behaviour change |
| `engram_v9c_ref.py` | CPU reference. Runs DeepSeek's `inference/engram.py` (`NgramHashState`) and `inference/model.py` (`Engram.forward`) unmodified, at deepseek-ai/DeepSeek-V4.1-Flash-1214 rev `1589ebaad349c28fa53ee02584ff0b48c1728522`, git blob ids checked on every run (below). Embedding lookup = the same Q5_K rows the engine reads, decoded in ggml's order (decoder checked bit for bit against ggml on `q5k_fixture.bin` every run). wkv / q_weight / k_weight from `engram_small.safetensors` |
| `engram_v9c_compare.py` | verdicts (bars below) and the cache-size bit A/B |
| `engram_v9c_mock.py`, `dryrun_cpu.sh` | CPU mock dumps (NumPy emulation of the engine numerics, NOT the engine) with injected faults, to show the tools read the layout and catch faults |
| `run_v9c.sh` | the run for the M3 agent: `gpu TAG` (four gated jobs) then `cpu TAG` (reference + verdicts) |

Pinned reference files (`~/ai-lab/bench/2026-12-18-optb/engram/v9c/ref-1589ebaa/`, fetched with
`engram_v9c_ref.py fetch DIR` from `huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/resolve/<rev>/inference/`):

| file | git blob id |
|---|---|
| model.py | 46cc8310bb64852f3c36c9cc5dd13d47acabf6ee |
| engram.py | a36bc6c6b8cbf2d3dbac850863c23b55a7ecb5c7 |
| kernel.py | 6fa7bd5aafbe1bc62887080963cc9fdd838d89f5 |
| config.json | 7a915cc69e21abbc6d7fb939cef5d09c72aa0d24 |

`kernel.py` (TileLang, GPU) is not executed: model.py's `linear()` calls its `act_quant` + `fp8_gemm`, which the
reference replaces with CPU stand-ins (modes below); `image_processor` / `vision` are stubbed (not on this path).

## Reference modes

* `exact`: no activation quantisation, wkv applied in float64 to the engine's FP16 rows; key/value stay float64 until
  model.py's `.float()`. Writes `ref_exact.f32`, `ref_kv.f64`, `ref_kvabs.f64`.
* `enginekv`: `fp8_gemm` returns the engine's own `kv.f16`, so only model.py's gate and residual update remain.
  Writes `ref_enginekv.f32`.
* `native` (information): DeepSeek's own numerics emulated (BF16 rows, UE8M0 power-of-two activation scales per 32,
  E4M3 activations, BF16 GEMM output). Writes `ref_native.f32`.

## Bars (fixed before GPU data)

| | check | bar |
|---|---|---|
| R | uploaded rows = table rows at DeepSeek's `engram.py` ids | bit-exact |
| E | engine FP16 rows = ggml Q5_K -> FP32 -> FP16 of those rows | bit-exact |
| O | max abs(h_out - ref_exact), all tokens x 4 hc copies x 5120 | <= 1e-3 (the auditor's bar, as written) |
| K | abs(kv - kv_ref) <= ulp16(kv_ref) + 2^-25 (1+g) sum abs(e) + g sum abs(e w), g = K 2^-24 / (1 - K 2^-24), K = 6144: the worst-case bound for FP16 weights, FP32 accumulation in any order, FP16 output | ratio <= 1 |
| G | max abs(h_out - ref_enginekv) | <= 1e-3 |
| bits | prompt 19, cache bits 10 vs 24: every stream digest identical (and files, for full dumps) | bit-identical |

`VERDICT_auditor` = R, E, O. `VERDICT_split` = R, E, K, G. Both are always printed and stored in `verdict.json`;
`--verdict auditor|split` sets the exit code (default auditor).

**Why two verdicts (needs an auditor ruling before the run).** The engine stores key/value in FP16 (gemm_fp8
writes FP16). The value column reaches about 190 in magnitude, where FP16 rounding alone is up to 0.06. On the clean CPU
mock, which emulates exactly that storage, O comes out 3.0e-3 / 4.0e-3 (E2 mock, layers 14 / 1) and
3.0e-3 / 1.7e-2 (prompt-19 mock) against the float64 reference, while K (<= 0.22 of the bound) and G (<= 7.9e-6)
pass: see `logs/dryrun1.log`. So O measures FP16 storage as well as engine correctness. For scale: DeepSeek's own
FP8-activation / BF16 path (`native`) is 0.11 to 0.16 from `exact` on the same mocks. Mock numbers say nothing about the engine; the GPU run gives the real ones.

## Limits

* The Engram block's input h is synthetic (deterministic noise, std 1, per layer/position/copy/dim), not the
  model's residual stream: on one GPU the 4-rank model cannot run. Rows, embeddings, wkv, gate code and history
  are the engine's; h_in is dumped, so the reference uses the same values.
* TP4 is emulated on GPU 0: all four ranks' wkv shards are loaded and prepacked; each rank's GEMM writes straight into
  its slot of the all-gather layout. The all-gather itself (comm) is not exercised.
* Part 2 uses the first 4,096 tokens of prompt 19 (7,588 tokens), per GATE 5. The full prompt needs
  `ONECAT_V9C_NTOK=0` and is only allowed after V4 (i) closes.

## Run (M3 agent, GPU 0, when the coordinator relays the lock)

```bash
cd ~/ai-lab/optb/wt-v9c                              # branch optb/v9c-tools, clean tree
bash tools/optb/v9c/run_v9c.sh gpu v9c-1 2>&1 | tee ~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/gpu-v9c-1.log
bash tools/optb/v9c/run_v9c.sh cpu v9c-1 2>&1 | tee ~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/cpu-v9c-1.log
```

The test binary is `~/ai-lab/optb/target-v9c/release/deps/onecat_models-<hash>` (newest; override with `BIN=`),
built by `~/ai-lab/bench/2026-12-18-optb/engram/v9c/tools/build.sh`. Each GPU case goes through
`engram/tools/gpu_gate.py` -> `eval/evalh.py gpu-cmd` (gpu.lock, empty nvidia-smi, AER + kernel log before and
after, kill switch), `CUDA_VISIBLE_DEVICES=0`. The script stops at the first failed or tripped case. Dumps
go to `~/ai-lab/bench/2026-12-18-optb/engram/v9c/gpu/<TAG>/<case>/dump/` (v9c1 and e2: about 0.25 GB each with the reference files, estimate).
GPU work: 2 x 64 tokens and 2 x 4,096 tokens of two Engram layers; VRAM estimate (THEORETICAL) under 1 GiB: 4 x 2 wkv shards of 39 MB + 160 MiB workspace + step buffers.

One case by hand:

```bash
B=~/ai-lab/bench/2026-12-18-optb/engram; W=~/ai-lab/optb/wt-v9c
BIN=$(ls -t ~/ai-lab/optb/target-v9c/release/deps/onecat_models-* | grep -v '\.d$' | head -1)
LD_LIBRARY_PATH=$W/build/cpp:/usr/local/cuda-12.8/lib64 CUDA_VISIBLE_DEVICES=0 \
ONECAT_ENGRAM_DIR=$HOME/ai-lab/optb/engram-sidecar ONECAT_V9C_IDS=$HOME/ai-lab/bench/2026-12-18-optb/eval/ppl/ppl.ids \
ONECAT_V9C_LINE=5 ONECAT_V9C_NTOK=64 ONECAT_V9C_OUT=$B/v9c/gpu/manual/e2/dump \
$B/venv/bin/python -I $B/tools/gpu_gate.py --out $B/v9c/gpu/manual/e2/gate --busy-wait-s 3600 -- \
  $BIN --ignored --exact deepseek_v41::engram_v9c_check::engram_v9c_dump --nocapture --test-threads 1
```

Test settings (env): `ONECAT_V9C_TP` (4), `_CHUNK` (512), `_TAIL` (8), `_QPN8` (1), `_WS_MIB` (160), `_HSIGMA`
(1.0), `_DUMP` (full|digest), `_PASSES` (prefill,decode), `_LINE` (0), `_NTOK` (0 = all), `_GPU` (0).

## CPU dry run

`bash tools/optb/v9c/dryrun_cpu.sh OUTDIR`: clean mocks of E2 and prompt 19 must pass `check --verdict split`;
faults row / emb / hash / rank / scale must fail it; bits must pass on two clean mocks (cache labels 24 / 10) and fail
on a one-bit h_out flip. Result: `~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/dryrun1.log` (DRYRUN PASS, 9 of 9 cases as expected).
