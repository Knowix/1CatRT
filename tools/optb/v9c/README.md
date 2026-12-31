# V9c parts 1-2, E2 and V9c-s: Engram output against DeepSeek's reference

Auditor rows: CHECKPOINT-4 B.3 (V9c), CHECKPOINT-5 section 2 (E2), **CHECKPOINT-6 section 2 (binding verdict,
V9c-s, cache test on all of prompt 19)**, RULES.md GATE 6. Branch `optb/v9c-tools` (base optb/integ 463039e71).

## Pieces

| file | what |
|---|---|
| `crates/onecat-models/src/deepseek_v41/engram_v9c_check.rs` | `#[ignore]` test `engram_v9c_dump` (GPU 0): the engine's own Engram path (host hashing + RAM cache + table reads, row upload, Q5_K decode, wkv FP8 GEMM per TP rank in QPN8 layout, gate) for layers 1 and 14 on given token ids, dumped. Two passes per run: `prefill` (512-token chunks) and `decode` (chunks, then 8 single-token steps) |
| `engram.rs`, `weights.rs` | refactor (straight move, read by the auditor): `run_engram`'s three steps and the load-time wkv prepack moved into `engram_decode_rows`, `engram_wkv_gemm`, `engram_gate`, `engram_prepack_wkv_qpn8`, so the test calls the engine's code |
| `engram_dump.rs` + one call each in `engram.rs` (`run_engram`), `forward.rs` (step prepare, graph capture), `verify.rs` (verify graph capture) | **V9c-s** in-situ dump hook, off by default (below) |
| `engram_v9c_ref.py` | CPU reference. Runs DeepSeek's `inference/engram.py` (`NgramHashState`) and `inference/model.py` (`Engram.forward`) unmodified, at deepseek-ai/DeepSeek-V4.1-Flash-1214 rev `1589ebaad349c28fa53ee02584ff0b48c1728522`, git blob ids checked on every run (below). Embedding lookup = the same Q5_K rows the engine reads, decoded in ggml's order (decoder checked bit for bit against ggml on `q5k_fixture.bin` every run). wkv / q_weight / k_weight from `engram_small.safetensors`. `distinct`: rows per layer a token list asks for (cache-test evidence) |
| `engram_v9c_compare.py` | `check` (the binding verdict), `bits` (cache test), `insitu` (V9c-s: ranks bit-identical, prepares the check) |
| `engram_v9c_mock.py`, `dryrun_cpu.sh` | CPU mock dumps (NumPy emulation of the engine numerics, NOT the engine) with planted faults and tripwire cases |
| `run_v9c.sh` | the runs: `gpu TAG`, `cpu TAG`, `insitu DIR` |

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
  model.py's `.float()`. Writes `ref_exact.f32`, `ref_kv.f64`, `ref_kvabs.f64` (sum abs(e w)).
* `enginekv`: `fp8_gemm` returns the engine's own `kv.f16`, so only model.py's gate and residual update remain.
  Writes `ref_enginekv.f32`.
* `native` (information): DeepSeek's own numerics emulated (BF16 rows, UE8M0 power-of-two activation scales per 32,
  E4M3 activations, BF16 GEMM output). Writes `ref_native.f32`.

## Verdict (auditor CHECKPOINT-6 section 2, binding; fixed before GPU data)

Per pass and layer; e = FP16 rows, w = dequantised wkv, kv_ref = float64 GEMM, K = 6144, u = 2^-24,
g = Ku/(1-Ku), half16 = half an FP16 step at the reference value.

| | check | bar |
|---|---|---|
| R | uploaded rows = table rows at DeepSeek's `engram.py` ids | bit-exact |
| E | engine FP16 rows = ggml Q5_K -> FP32 -> FP16 of those rows | bit-exact |
| K | abs(kv - kv_ref) / (2 half16 + 2^-25 (1+g) sum abs(e) + g sum abs(e w)), every value | <= 1 |
| G | max abs(h_out - ref_enginekv) | <= 1e-3 |
| O | max abs(h_out - ref_exact) | <= 0.0625 |
| T1 | tripwire: values with abs(kv - kv_ref) > 2 (half16 + 2^-25 sum abs(e) + sqrt(K) u sum abs(e w)) | 0 |
| T2 | tripwire: share of values with abs(kv - kv_ref) > half16 | <= 5 % |
| bits | cache test: prompt 19, cache bits 10 vs 24, every stream digest identical | bit-identical |
| ranks | V9c-s: all ranks hold the same bits in all five files, same tokens and positions | bit-identical |

`check` exit code = this verdict: 0 PASS; 1 FAIL (R, E, K, G or O fails); 3 TRIPPED (R, E, K, G, O pass but a
tripwire trips): **the result goes to the auditor; it is not a pass**; 2 input error. The CHECKPOINT-4 literal bar
(output <= 1e-3 from float64) is printed as an information line only. Each check also prints the token provenance:
ids file, sha256, line, "first N ids of that line: True/False", and for ppl.ids the window from ppl.json (E2 must show
`README.zh-CN.md (prose lines) @400`). The M3 report wording is in CHECKPOINT-6 section 2.

## V9c-s: in-situ dump (inside the V9b capture run, no extra GPU run)

Hook `engram_dump.rs`, same style as the V9b hook (`moe_dump.rs` on optb/v9b-tools e3d1fd0c6):

* `ONECAT_DSV41_ENGRAM_DUMP_DIR` (off when unset or empty), `ONECAT_DSV41_ENGRAM_DUMP_ROWS` (64),
  `ONECAT_DSV41_ENGRAM_DUMP_MIN_TOKENS` (2), read once (OnceLock). When unset every entry point returns after that
  read, before any CUDA call.
* Arms once per (rank, layer): the first forward with >= MIN_TOKENS tokens, no image tokens, and positions 0..rows at
  rows 0..rows (the first prefill chunk). Files are created new, never overwritten.
* Refuses to arm once a CUDA-graph capture was prepared in the process (`note_graph_capture()` in
  `prepare_graph_capture` and `prepare_verify_capture`; logs once). `engram_dump::graphs_seen()` is there for the
  V9b hook to use the same guard when graphs are ever turned on (CHECKPOINT-6 section 1).
* Writes per rank `rank<R>/layer<LL>/{raw.u8, emb.f16, kv.f16, h_in.f32, h_out.f32, meta.json}`: the rows, the FP16
  embeddings, the key/value **after the real all-gather, as the gate reads it** (first gate span, re-laid
  token-major), the hidden state before and after the gate. meta.json holds token ids, positions, gather layout.
* Merge with optb/v9b-tools: separate files, no shared hunk (`mod.rs` adds `mod engram_dump;` after `mod engram;`,
  v9b adds `mod moe_dump;` after `mod moe;`; `forward.rs` hunks are at the step prepare, the Engram call and the graph
  capture, v9b's is after `run_moe_block`).

Launch: in the V9b capture step (`tools/optb/v9b-run.sh capture`, the `vrun.sh v9b-capture 3 ...` line) add
`ONECAT_DSV41_ENGRAM_DUMP_DIR=$V9/capture-engram` next to the three `ONECAT_DSV41_MOE_DUMP_*` variables (it must
not exist yet). The step log then shows 8 lines "in-situ Engram dump written" (2 layers x 4 ranks). Then, CPU only:

```bash
bash ~/ai-lab/optb/wt-integ/tools/optb/v9c/run_v9c.sh insitu ~/ai-lab/bench/2026-12-18-optb/m3/validation/v9b/capture-engram \
  2>&1 | tee ~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/insitu-v9b.log
```

(`W=` selects the worktree whose tools run; default `~/ai-lab/optb/wt-v9c`.) Output: `ranks.json` (rank identity),
`check/verdict.json`.

## Limits of parts 1-2 and E2 (accepted by CHECKPOINT-6 for these runs; V9c-s closes them)

* The Engram input h is synthetic (deterministic noise, std 1, per layer/position/copy/dim); h_in is dumped, so the
  reference uses the same values. The engine's loop around the gate is not the code the test runs.
* TP4 is emulated on GPU 0: each rank's GEMM writes straight into its slot of the all-gather layout; no all-gather.

## Run parts 1-2 and E2 (M3 agent, GPU 0, when the coordinator relays the lock)

```bash
cd ~/ai-lab/optb/wt-v9c                              # branch optb/v9c-tools, clean tree
bash tools/optb/v9c/run_v9c.sh gpu v9c-1 2>&1 | tee ~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/gpu-v9c-1.log
bash tools/optb/v9c/run_v9c.sh cpu v9c-1 2>&1 | tee ~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/cpu-v9c-1.log
```

GPU cases: `v9c1` (prompt 19, first 64 tokens, full dump), `e2` (ppl.ids line 5 = README.zh-CN @400, first 64,
full), `v9c2-b24` / `v9c2-b10` (prompt 19, **all 7,588 tokens**, digest dump, cache bits 24 / 10;
`V9C_CACHE_NTOK=` overrides). The cpu step runs the reference and `check` on v9c1 and e2, `bits` on the cache pair,
and `distinct` over the same 7,588 tokens: CPU dry run 2 measured 142,018 (layer 1) and 142,017 (layer 14) distinct
rows, against 1,024 entries of the 10-bit cache (from DeepSeek's hashing; the log of the real run prints it again).

If parts 1-2 and E2 run from `wt-v9c` before the merge, they stand for the merged head only if
`git diff <this commit> <merged head>` is empty for `engram.rs`, `engram_host.rs`, `engram_v9c_check.rs` and
`weights.rs` (CHECKPOINT-6).

The test binary is `~/ai-lab/optb/target-v9c/release/deps/onecat_models-<hash>` (newest; override with `BIN=`),
built by `~/ai-lab/bench/2026-12-18-optb/engram/v9c/tools/build.sh`. Each GPU case goes through
`engram/tools/gpu_gate.py` -> `eval/evalh.py gpu-cmd` (gpu.lock, empty nvidia-smi, AER + kernel log before and
after, kill switch), `CUDA_VISIBLE_DEVICES=0`. The script stops at the first failed or tripped case. Dumps go to
`~/ai-lab/bench/2026-12-18-optb/engram/v9c/gpu/<TAG>/<case>/dump/` (v9c1 and e2: about 0.25 GB each with the
reference files, estimate). VRAM estimate (THEORETICAL) under 1 GiB: 4 x 2 wkv shards of 39 MB + 160 MiB workspace
+ step buffers.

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

`bash tools/optb/v9c/dryrun_cpu.sh OUTDIR`. Expected: clean E2 and prompt-19 mocks 0; planted faults (one row byte,
one embedding bit, hash shift, TP rank swap, value x 1.05) 1; trip1 (one key value inside K but past tripwire 1) 3;
trip2 (key columns rounded toward zero) 3; bits on two clean mocks 0, on a one-bit h_out flip 1; in situ (4-rank mock
of prompt 03): ranks 0 and check 0, one bit differing on rank 2: ranks 1; distinct rows of prompt 19 printed.
Result: `~/ai-lab/bench/2026-12-18-optb/engram/v9c/logs/dryrun2.log`, DRYRUN PASS, 14 of 14 as expected. The
planted wrong scale puts 324,355 (layer 1) and 324,315 (layer 14) of 1,638,400 values over tripwire 1; clean mocks
have 0.109 % to 0.411 % of values above half a step, 0 over tripwire 1 (largest ratio 0.48), K ratio at most 0.22, G at most 7.9e-6, O 3.0e-3 to 1.7e-2 (ceiling 0.0625). (`dryrun1.log` is the earlier run under the superseded bars.)
