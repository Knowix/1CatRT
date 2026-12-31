# 1CatRT vs VoltaXceed on one GGUF Q4_K_M file

Issue #94. Measured 2026-12-31. **Every number here is under a 150 W cap (owner setting) per GPU.**
The issue asked for default power limits (250 W on this card). The owner's cap overrides that, so these are not
stock-power results. VoltaXceed's published numbers are at 250–300 W and cannot be compared with these.

## Verdict

- **One GPU, one chat: 1CatRT is faster.** Decode is 1.16× VoltaXceed after a 512-token prompt and 5.96× after a
  16,384-token prompt. Prefill is close: 1.04× at 512 and 0.94× at 16,384.
- **One GPU, concurrent chats: VoltaXceed is ahead.** 1CatRT decode is 0.96× at two chats (ranges overlap) and
  0.84× at four.
- **Four GPUs: split.** 1CatRT decode is 1.94× (512), 11.0× (16,384), 1.52× (two chats) and 1.06× (four chats).
  Its prefill is only 0.50–0.63× VoltaXceed's, and about half of 1CatRT's own one-GPU speed at 512 tokens.
- **Biggest gap:** single-stream decode after 16,384 tokens, 91.4 against 15.3 tok/s on one GPU. It is a missing
  Volta code path in VoltaXceed, not a general engine difference (see "What limits each engine").
- **Correctness:** neither engine reproduces llama.cpp exactly. On the prefill-path probe all three have nearly
  the same perplexity (5.68, 5.70, 5.68).

Decode tok/s, median of 5 runs, 150 W cap (owner setting), 0 errors in 160 requests:

| Prompt and load | 1CatRT, 1 GPU | VoltaXceed, 1 GPU | Ratio | 1CatRT, TP4 | VoltaXceed, PP4 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 tokens, 1 chat | 103.3 | 89.3 | 1.16× | 170.2 | 87.6 | 1.94× |
| 16,384 tokens, 1 chat | 91.4 | 15.3 | 5.96× | 158.7 | 14.4 | 11.00× |
| 512 tokens, 2 chats | 132.5 | 137.7 | 0.96× | 205.3 | 135.4 | 1.52× |
| 512 tokens, 4 chats | 196.0 | 232.3 | 0.84× | 252.2 | 239.0 | 1.06× |

Prefill tok/s, same runs:

| Prompt and load | 1CatRT, 1 GPU | VoltaXceed, 1 GPU | Ratio | 1CatRT, TP4 | VoltaXceed, PP4 | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 tokens, 1 chat | 2907 | 2784 | 1.04× | 1426 | 2815 | 0.51× |
| 16,384 tokens, 1 chat | 2331 | 2485 | 0.94× | 1556 | 2478 | 0.63× |
| 512 tokens, 2 chats | 2857 | 2754 | 1.04× | 1429 | 2822 | 0.51× |
| 512 tokens, 4 chats | 2894 | 2589 | 1.12× | 1410 | 2824 | 0.50× |

Ranges, TTFT, power and clocks are in "Full tables" below.

## Setup

| Item | Value |
| --- | --- |
| Model file | `Qwen2.5-7B-Instruct-Q4_K_M.gguf`, 4,683,074,240 bytes, [bartowski/Qwen2.5-7B-Instruct-GGUF](https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF) at `8911e8a47f92bac19d6f5c64a2e2095bd2f7d031` |
| SHA-256 | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`, the same file for all engines |
| 1CatRT | `b00ca452e3fae0e7f54470ffede29b8206594e34`, unmodified |
| VoltaXceed | [`a6c9bd90625829d0bf18b74847721974bc1e2ef3`](https://github.com/wjsghk7664/VoltaXceed/tree/a6c9bd90625829d0bf18b74847721974bc1e2ef3) (v1.1.1), unmodified, its `voltaxceed-dense` build profile |
| llama.cpp (reference) | `b5ad2700f9058378b30c948320a6632a82d4044a`, CUDA build |
| GPUs | 4× Tesla V100-PCIE-32GB, no NVLink, 150 W cap (owner setting), default application clocks |
| Software | driver 580.196.07, CUDA 12.8 toolkit, sm_70 builds, Rust 1.95.0, GCC 13.3.0 |
| Settings | greedy, no speculation, fp16 KV cache, 20,480-token context, 4 slots |

1CatRT repacks the GGUF into its own `.1cw` container at first start. The weight blocks stay native GGUF Q4_K_M.

**Parallel modes on four GPUs.** 1CatRT runs tensor parallel over all four (TP4), exchanging through host-mapped
memory. VoltaXceed refuses `--tp 4` for this file ("mixed Q/K/V/Gate attention quantization types (attn_q=Q4_K,
attn_k=Q4_K, attn_v=Q6_K)") and recommends its pipeline mode, so it runs PP4 (8+8+8+4 layers) through pinned host
memory. PP4 does not speed up a single stream by design. No GPU peer-to-peer copies were used, by house rule.
Hosts with NVLink or peer-to-peer copies may give different four-GPU results.

## Method

- Prompts are token IDs cut from *Moby-Dick* (Project Gutenberg 2701). Both engines get the same IDs. Every run
  uses a different window, so no prompt repeats, and both servers reported no prefix reuse beyond one token.
- Each request generates exactly 256 tokens. A shorter answer counts as an error. There were none.
- Five rounds per GPU count. Each round starts both engines from cold, warms them up with an unused prompt set and
  flips the order.
- Decode tok/s = tokens after each chat's first one, over the time from the first token to the last. Prefill
  tok/s = all prompt tokens over the time until the last chat has its first token, so it includes HTTP and scheduling.
  With several chats, the decode time can include prefill of the later ones. TTFT is the slowest chat's.
- VoltaXceed reported an accepted length of exactly 1 for every request, and 1CatRT's plan says "Spec: off", so
  neither speculated.
- `nvidia-smi` was sampled every 200 ms or so. The script never sets a power limit or clock, and neither engine's
  source does.

## What limits each engine

- **1CatRT, one GPU: power.** It averages 148–149 W against the 150 W cap. The driver reports the power cap as active in
  42–66% of samples, and the SM clock drops to a median of 982–1237 MHz from 1380 MHz.
- **VoltaXceed, one GPU: also power, except for decode after a long prompt.** There the card draws about 83 W at
  1380 MHz, so power is not the limit. Its built-in decode profiler (`AXD_PROFILE_DECODE=1`, one 512-token and one
  16,384-token request together) puts 77% of the step in global attention. In its source, the attention kernels that
  split a long KV cache over many blocks require compute capability 7.5 or newer
  (`src/dense/kern/gpu_dense_ops.cuh`, `cached_cc_full >= 75`). From reading the source, a V100 falls back to a
  generic kernel with one block per attention head, so 28 blocks for 80 SMs. INT8 KV and its `CX_DECODE_SPLIT=16` option do not fix this: 15.8 tok/s with
  either (3 runs each, `results/diagnostic-voltaxceed.jsonl`).
- **1CatRT TP4: not power.** The cards draw 73–106 W at a steady 1380 MHz. TP4 prefill is slower than one GPU, which
  points at the exchange through host memory over PCIe. That is an inference: it was not profiled.
- **README check.** The 1CatRT README lists 179.1 tok/s for this model and format on one V100. This test got 103.3.
  The README gives no power limit or prompt length, so the difference is unexplained beyond the power cap.
  For scale, llama.cpp decoded the short correctness prompts at a median of 104.8 tok/s by its own timing (not a
  controlled speed test).

## Correctness

Twenty greedy prompts (chat template, up to 256 tokens), compared as text. Positions are the first differing output token.

| Pair | Identical | First difference, median (range) |
| --- | ---: | ---: |
| 1CatRT vs VoltaXceed, 1 GPU | 9/20 | 53 (0–199) |
| 1CatRT vs llama.cpp, 1 GPU | 5/20 | 53 (0–199) |
| VoltaXceed vs llama.cpp, 1 GPU | 9/20 | 88 (0–178) |
| 1CatRT TP4 vs VoltaXceed PP4 | 9/20 | 24 (0–147) |
| 1CatRT, 1 GPU vs TP4 | 8/20 | not computed |
| VoltaXceed, 1 GPU vs PP4 | 20/20 | none |

The outputs differ, so 512 next-token predictions on a fixed slice of the same book were compared (one GPU):

| Engine | Perplexity, 449 shared positions | Top-1 agreement with llama.cpp | Mean absolute logprob difference |
| --- | ---: | ---: | ---: |
| 1CatRT | 5.6807 | 494/512 | 0.0481 |
| VoltaXceed | 5.7002 | 499/512 | 0.0292 |
| llama.cpp | 5.6839 | 512/512 | 0 |

This is a limited check. The APIs return only the top 20 tokens, so perplexity covers the 449 positions where all
three list the true token, and it is lower than full perplexity. Each prediction is the first token after a prompt,
so it tests the **prefill** kernels. 1CatRT decodes with a different kernel (INT8 activations), which only the greedy
test covers. VoltaXceed was closer to llama.cpp on both tests.

## Reproduce

```bash
# build both engines (CUDA 12.8, sm_70)
cmake -S csrc/sm70 -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/cpp
ONECAT_SM70_LIB_DIR=$PWD/build/cpp cargo build --manifest-path crates/Cargo.toml --release --locked --bin onecat
# in VoltaXceed:
cmake -S . -B build-dense -G Ninja -DCMAKE_BUILD_TYPE=Release -DVX_WERROR=ON -DCX_FORK_PROFILE=voltaxceed-dense
cmake --build build-dense --target vx

cd bench/voltaxceed-94
cargo build --release --locked --manifest-path client/Cargo.toml
export GGUF=.../Qwen2.5-7B-Instruct-Q4_K_M.gguf ONECAT=.../onecat VX=.../build-dense/vx LLAMA=.../llama-server
export LD_LIBRARY_PATH=.../1CatRT/build/cpp OUT=$PWD/my-results
GPUS=1 ./run.sh speed; GPUS=1 ./run.sh correct; GPUS=1 ./run.sh probe
GPUS=4 ./run.sh speed; GPUS=4 ./run.sh correct
./run.sh retok; ./run.sh summary
```

`run.sh` holds the exact server flags, and the first line of each file in `results/logs/` shows them expanded.
To rebuild the tables from the published data, `gunzip -k results/*.gz`, then `OUT=$PWD/results ./run.sh summary`.

| File in `results/` | Content |
| --- | --- |
| `cells-*gpu.jsonl` | every timed run: per-request times, token counts, server telemetry, output text |
| `correct-*gpu.jsonl` | greedy outputs with token IDs |
| `probe.jsonl.gz` | top-20 next-token logprobs |
| `telemetry-*gpu.csv.gz` | time, GPU, SM MHz, memory MHz, °C, W, limit W, utilization %, throttle bits, MiB |
| `diagnostic-voltaxceed.jsonl`, `logs/`, `run.log` | the long-prompt diagnosis, first-round server logs, run log (paths shortened, request lines removed) |

## Limits of this test

One model, one quant format, one host and one 150 W power setting. No sampling, no speculation, no prefix reuse. VoltaXceed's
own FITQ and VTQ formats, and 1CatRT's AWQ and GPTQ paths, were not tested. Nothing else used the GPUs during the
runs, but other CPU jobs on the host were not excluded. The two engines' outputs differ, so the decoded
text differs, but the token counts do not.

## Full tables

150 W cap (owner setting). Medians with [lowest–highest] of five runs.

### 1 GPU

| Cell | Metric | 1CatRT median [range] | VoltaXceed median [range] | 1CatRT / VoltaXceed | runs | errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| single-512 | decode tok/s | 103.3 [103.0–103.7] | 89.3 [88.8–89.5] | 1.16× | 5+5 | 0+0 |
| single-512 | prefill tok/s | 2907 [2854–3004] | 2784 [2747–2815] | 1.04× | 5+5 | 0+0 |
| single-512 | TTFT ms | 176.1 [170.4–179.4] | 183.9 [181.9–186.4] | 0.96× | 5+5 | 0+0 |
| single-512 | output tok/s incl. prefill | 96.8 [96.6–97.2] | 84.2 [83.7–84.4] | 1.15× | 5+5 | 0+0 |
| single-16384 | decode tok/s | 91.4 [91.2–91.8] | 15.3 [15.3–15.3] | 5.96× | 5+5 | 0+0 |
| single-16384 | prefill tok/s | 2331 [2321–2350] | 2485 [2450–2518] | 0.94× | 5+5 | 0+0 |
| single-16384 | TTFT ms | 7029.0 [6971.9–7058.9] | 6594.0 [6505.5–6687.7] | 1.07× | 5+5 | 0+0 |
| single-16384 | output tok/s incl. prefill | 26.1 [26.0–26.3] | 11.0 [11.0–11.1] | 2.36× | 5+5 | 0+0 |
| conc-2 | decode tok/s | 132.5 [131.9–138.5] | 137.7 [136.3–144.4] | 0.96× | 5+5 | 0+0 |
| conc-2 | prefill tok/s | 2857 [2784–3150] | 2754 [2460–2792] | 1.04× | 5+5 | 0+0 |
| conc-2 | TTFT ms | 358.4 [325.1–367.8] | 371.8 [366.7–416.3] | 0.96× | 5+5 | 0+0 |
| conc-2 | output tok/s incl. prefill | 127.2 [126.5–127.7] | 130.4 [129.1–131.8] | 0.98× | 5+5 | 0+0 |
| conc-4 | decode tok/s | 196.0 [188.9–196.9] | 232.3 [231.4–242.9] | 0.84× | 5+5 | 0+0 |
| conc-4 | prefill tok/s | 2894 [2696–3038] | 2589 [2403–2598] | 1.12× | 5+5 | 0+0 |
| conc-4 | TTFT ms | 707.7 [674.2–759.5] | 790.9 [788.3–852.1] | 0.89× | 5+5 | 0+0 |
| conc-4 | output tok/s incl. prefill | 185.0 [183.6–187.1] | 222.9 [219.0–223.9] | 0.83× | 5+5 | 0+0 |

| Cell | Engine | GPU | power W mean / max | limit W | SM MHz median [range] | max °C | throttle reasons, share of samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| single-512 | 1catrt | 0 | 148 / 156 | 150.00 | 1177 [757–1192] | 69 | SW power cap 66%, none 33% |
| single-512 | voltaxceed | 0 | 147 / 186 | 150.00 | 1245 [982–1335] | 69 | SW power cap 35%, none 64% |
| single-16384 | 1catrt | 0 | 148 / 209 | 150.00 | 982 [742–1230] | 70 | SW power cap 42%, none 57% |
| single-16384 | voltaxceed | 0 | 100 / 214 | 150.00 | 1380 [697–1380] | 71 | SW power cap 12%, none 87% |
| conc-2 | 1catrt | 0 | 149 / 203 | 150.00 | 1207 [675–1230] | 70 | SW power cap 62%, none 37% |
| conc-2 | voltaxceed | 0 | 150 / 235 | 150.00 | 1245 [855–1305] | 68 | SW power cap 41%, none 58% |
| conc-4 | 1catrt | 0 | 149 / 166 | 150.00 | 1237 [720–1260] | 71 | SW power cap 55%, none 44% |
| conc-4 | voltaxceed | 0 | 150 / 176 | 150.00 | 1185 [877–1207] | 69 | SW power cap 68%, none 31% |

### 4 GPUs

| Cell | Metric | 1CatRT median [range] | VoltaXceed median [range] | 1CatRT / VoltaXceed | runs | errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| single-512 | decode tok/s | 170.2 [169.9–170.4] | 87.6 [87.4–88.7] | 1.94× | 5+5 | 0+0 |
| single-512 | prefill tok/s | 1426 [1425–1427] | 2815 [2811–2823] | 0.51× | 5+5 | 0+0 |
| single-512 | TTFT ms | 359.0 [358.7–359.2] | 181.9 [181.4–182.1] | 1.97× | 5+5 | 0+0 |
| single-512 | output tok/s incl. prefill | 137.9 [137.7–138.0] | 82.7 [82.6–83.7] | 1.67× | 5+5 | 0+0 |
| single-16384 | decode tok/s | 158.7 [158.4–158.9] | 14.4 [14.4–14.7] | 11.00× | 5+5 | 0+0 |
| single-16384 | prefill tok/s | 1556 [1555–1559] | 2478 [2468–2492] | 0.63× | 5+5 | 0+0 |
| single-16384 | TTFT ms | 10529.6 [10512.5–10538.5] | 6612.3 [6575.6–6637.6] | 1.59× | 5+5 | 0+0 |
| single-16384 | output tok/s incl. prefill | 21.1 [21.1–21.1] | 10.5 [10.5–10.7] | 2.00× | 5+5 | 0+0 |
| conc-2 | decode tok/s | 205.3 [204.5–239.7] | 135.4 [135.3–135.5] | 1.52× | 5+5 | 0+0 |
| conc-2 | prefill tok/s | 1429 [1428–1498] | 2822 [2814–2848] | 0.51× | 5+5 | 0+0 |
| conc-2 | TTFT ms | 716.5 [683.6–717.1] | 362.9 [359.6–363.8] | 1.97× | 5+5 | 0+0 |
| conc-2 | output tok/s incl. prefill | 180.1 [179.5–182.2] | 129.7 [129.5–129.7] | 1.39× | 5+5 | 0+0 |
| conc-4 | decode tok/s | 252.2 [251.9–277.3] | 239.0 [238.8–239.1] | 1.06× | 5+5 | 0+0 |
| conc-4 | prefill tok/s | 1410 [1408–1454] | 2824 [2822–2829] | 0.50× | 5+5 | 0+0 |
| conc-4 | TTFT ms | 1452.1 [1408.4–1454.1] | 725.2 [724.0–725.9] | 2.00× | 5+5 | 0+0 |
| conc-4 | output tok/s incl. prefill | 232.5 [232.3–234.8] | 230.1 [229.9–230.2] | 1.01× | 5+5 | 0+0 |

| Cell | Engine | GPU | power W mean / max | limit W | SM MHz median [range] | max °C | throttle reasons, share of samples |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| single-512 | 1catrt | 0 | 106 / 118 | 150.00 | 1380 [1380–1380] | 58 | none 100% |
| single-512 | 1catrt | 1 | 101 / 111 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| single-512 | 1catrt | 2 | 105 / 117 | 150.00 | 1380 [1380–1380] | 55 | none 100% |
| single-512 | 1catrt | 3 | 99 / 111 | 150.00 | 1380 [1380–1380] | 55 | none 100% |
| single-512 | voltaxceed | 0 | 65 / 163 | 150.00 | 1230 [1230–1230] | 57 | none 100% |
| single-512 | voltaxceed | 1 | 62 / 175 | 150.00 | 1230 [1125–1230] | 56 | SW power cap 1%, none 98% |
| single-512 | voltaxceed | 2 | 66 / 177 | 150.00 | 1230 [1230–1357] | 55 | SW power cap 1%, none 98% |
| single-512 | voltaxceed | 3 | 58 / 74 | 150.00 | 1230 [1230–1267] | 54 | none 100% |
| single-16384 | 1catrt | 0 | 86 / 146 | 150.00 | 1380 [1380–1380] | 59 | none 100% |
| single-16384 | 1catrt | 1 | 73 / 138 | 150.00 | 1380 [1380–1380] | 57 | none 100% |
| single-16384 | 1catrt | 2 | 74 / 146 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| single-16384 | 1catrt | 3 | 75 / 142 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| single-16384 | voltaxceed | 0 | 52 / 228 | 150.00 | 1230 [765–1357] | 59 | SW power cap 3%, none 96% |
| single-16384 | voltaxceed | 1 | 49 / 239 | 150.00 | 1230 [802–1365] | 59 | SW power cap 2%, none 97% |
| single-16384 | voltaxceed | 2 | 52 / 264 | 150.00 | 1230 [780–1357] | 56 | SW power cap 3%, none 96% |
| single-16384 | voltaxceed | 3 | 47 / 218 | 150.00 | 1230 [862–1342] | 56 | SW power cap 2%, none 97% |
| conc-2 | 1catrt | 0 | 96 / 109 | 150.00 | 1380 [1380–1380] | 59 | none 100% |
| conc-2 | 1catrt | 1 | 90 / 104 | 150.00 | 1380 [1380–1380] | 57 | none 100% |
| conc-2 | 1catrt | 2 | 95 / 107 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| conc-2 | 1catrt | 3 | 91 / 104 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| conc-2 | voltaxceed | 0 | 64 / 118 | 150.00 | 1230 [1117–1230] | 55 | SW power cap 2%, none 97% |
| conc-2 | voltaxceed | 1 | 63 / 174 | 150.00 | 1230 [1215–1230] | 53 | SW power cap 2%, none 97% |
| conc-2 | voltaxceed | 2 | 65 / 165 | 150.00 | 1230 [1162–1357] | 53 | none 100% |
| conc-2 | voltaxceed | 3 | 59 / 143 | 150.00 | 1230 [1230–1342] | 52 | none 100% |
| conc-4 | 1catrt | 0 | 89 / 99 | 150.00 | 1380 [1380–1380] | 60 | none 100% |
| conc-4 | 1catrt | 1 | 85 / 96 | 150.00 | 1380 [1380–1380] | 57 | none 100% |
| conc-4 | 1catrt | 2 | 88 / 101 | 150.00 | 1380 [1380–1380] | 56 | none 100% |
| conc-4 | 1catrt | 3 | 85 / 96 | 150.00 | 1380 [1380–1380] | 57 | none 100% |
| conc-4 | voltaxceed | 0 | 66 / 187 | 150.00 | 1230 [1170–1230] | 56 | SW power cap 1%, none 99% |
| conc-4 | voltaxceed | 1 | 63 / 169 | 150.00 | 1230 [1177–1230] | 54 | SW power cap 2%, none 98% |
| conc-4 | voltaxceed | 2 | 69 / 180 | 150.00 | 1230 [1192–1230] | 53 | SW power cap 3%, none 97% |
| conc-4 | voltaxceed | 3 | 60 / 135 | 150.00 | 1230 [1230–1230] | 52 | none 100% |

