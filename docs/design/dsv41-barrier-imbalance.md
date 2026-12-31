# DeepSeek-V4.1 barrier wait: attribution and barrier-aware expert placement (#90)

Stage 1: attribution from saved traces and a CPU replay of saved router logs. **Nothing here was run on a GPU.** Times marked *predicted* come from cost fits, not from a run with the new placement.

## 1. Result

- The wait comes from routed experts. In the MoE all-reduce the ranks wait for whichever GPU drew the most (and highest-bit) experts in that layer. The GPUs themselves run at the same speed.
- Better whole-expert placement is the only fix found that costs no VRAM. Held-out replay predicts **16-21 % less routed-expert wait** at 4 ranks. **The 20 % goal is met at some row counts and not at others**; at 1 row (drafting off) one cost fit says 20-21 % and the other 16-17 %.
- In step time that is about 0.2-0.25 ms at 1 row and 0.4 ms at 2 rows, near 1 % of a step. An earlier placement map with a slightly weaker objective showed no measurable speed gain in one GPU A/B, so a GPU A/B has to decide whether this is worth enabling.

## 2. Attribution

Setup: Mia EXL3 1.55 bpw, 4 V100 32 GB, TP4 attention/dense, EP4 routed experts, hierarchical P2P all-reduce, 150 W cap. Wait = time inside a collective's kernels before the last rank arrives, mean over ranks. All recorded wait is assigned to a collective in both modes.

| per step or round | drafting off (126 steps) | drafting on (61 rounds, target graph) |
|---|---|---|
| total wait | 2.031 ms | 2.611 ms |
| by rank 0/1/2/3 | 1.994 / 2.074 / 2.103 / 1.953 | 2.633 / 2.381 / 2.740 / 2.689 |
| **MoE all-reduce** | **1.567 ms, 77.1 %** | **2.127 ms, 81.5 %** |
| - from routed GEMV | 1.423 | 2.081 |
| - from other MoE kernels | 0.129 | 0.039 |
| attention all-reduce | 0.394 ms, 19.4 % | 0.374 ms, 14.3 % |
| - of which layer 0 | 0.248 | 0.224 |
| embedding all-reduce | 0.064 ms, 3.2 % | 0.039 ms, 1.5 % |
| Engram gather | 0.006 ms, 0.3 % | 0.006 ms, 0.2 % |
| no kernel between two collectives | - | 0.064 ms, 2.4 % |

Share of barriers in which rank 0/1/2/3 arrives last:

| | off | on |
|---|---|---|
| MoE | 25.7 / 20.7 / 25.8 / 27.8 % | 24.1 / 27.3 / 23.9 / 24.7 % |
| attention | 24.7 / 36.6 / 21.0 / 17.7 % | 20.9 / 38.0 / 21.3 / 19.9 % |

MoE wait by layer group (every layer of this model is MoE, there is no dense-FFN layer):

| ms | 0 | 1-9 | 10-19 | 20-29 | 30-39 |
|---|---|---|---|---|---|
| off | 0.039 | 0.348 | 0.399 | 0.390 | 0.391 |
| on | 0.058 | 0.474 | 0.548 | 0.508 | 0.539 |

Work before the MoE barrier (routed GEMV, ms per step): off 3.076 / 2.964 / 3.038 / 3.148 per rank, but 4.485 when the busiest rank of each layer is summed; on 5.057 / 5.315 / 5.107 / 5.099 against 7.229. No rank is slow overall: the load is uneven layer by layer. The rank with the most GEMV time arrives last in 92.7 % (off) and 96.0 % (on) of MoE barriers.

Other candidates:

- **GPU speed, clocks, power.** Identical attention and dense kernels differ by at most 0.5 % between GPUs, small router kernels by up to about 2.5 %. Clocks were 1357-1380 MHz, power at most 129 W, no throttle reason logged. The 150 W cap is not a cause.
- **Interconnect.** After the last rank arrives the transfer takes 25-59 us (median) and ranks finish within 4-6 us of each other. The switch layout sets that transfer time, not who waits.
- **Engram host reads.** 30-39 us per step on every rank, equal between ranks.
- **Attention, layer 0.** One gap of about 4.3-4.6 ms per traced step sits near the same graph node, and an untraced step is about as much shorter. We read this as a tracer artefact (inferred). The rest of the attention wait is spread evenly over the layers. Without the layer-0 part, the MoE all-reduce is 88-89 % of the wait.

## 3. Earlier work

- **`ep_opt.rs` / PR #11 (slot placement).** Generic in rank count, keeps LPT bytes. It counts slots of single tokens. The traces show GEMV time also follows expert bits (one-expert w1/w3 GEMVs cluster near 35/44/52/60 us, read as the four bit classes), and with drafting on a step runs 2-5 rows and decodes a shared expert once. Its single GPU A/B: 24.20 ms per token against 24.11 and 24.24 without the map, that is no gain.
- **PR #16 (split every expert over the ranks).** Removes this imbalance: slowest-rank routed MoE x0.656 at 1 row, x0.720 at 2, x0.834 at 3, x0.922 at 4, no gain at 8; prefill x1.219 slower. It needs 337.5 MiB more per card, because every rank stores the scale vectors of every expert. That breaks the rule of this issue (no extra VRAM). Sharing those vectors between w1 and w3 is not possible: they differ.

## 4. What this change adds

`dsv41_ep_place --objective barrier` (`onecat_exl3::ep_balance`) writes a placement map; the engine reads it with the existing switch `ONECAT_EXL3_PLACEMENT=<map>`. **Off by default**: without the switch the LPT placement is used as before.

- Counts experts picked together in windows of 1, 2, 3 and 4 consecutive tokens, each expert once per window.
- Weights pairs by expert bits.
- Blends the counts with co-routing predicted from the similarity of router-gate rows, because a log leaves most pairs unseen.
- Swaps experts of identical size only: every rank keeps its exact LPT bytes and expert count, so VRAM, KV pool, kernels and transfers do not change.
- Scores itself on held-out prompts and writes no map without a predicted gain (`--min-cut-pct` sets a higher bar).

At load the engine logs `EXL3 routed experts: placement map loaded` with `tp`, `moved_experts`, MiB per rank for the map and for LPT, and the map's hash. It now refuses a map that puts more bytes on any rank than that same rank holds under LPT (before: than the fullest rank); setting `ONECAT_EXL3_PLACEMENT_SLACK_MIB` keeps the old rule.

## 5. Held-out replay

15,254 logged tokens, 29 prompts, 6,110 decode tokens. Eight folds; prompts that share text stay in one fold. Cut in predicted routed wait against LPT, smooth fit / floor fit:

| ranks | 1 row | 2 rows | 3 rows | 4 rows |
|---|---|---|---|---|
| 2 | 16.8 / 19.6 % | 17.2 / 16.3 % | 18.3 / 17.3 % | 19.2 / 18.3 % |
| 3 | 20.9 / 18.8 % | 18.5 / 20.2 % | 18.1 / 17.8 % | 18.3 / 17.3 % |
| **4** | **20.8 / 16.8 %** | **20.4 / 21.2 %** | **19.1 / 20.1 %** | **18.7 / 18.5 %** |
| 4, second fold split | 20.2 / 16.3 % | 20.0 / 20.7 % | 18.8 / 19.7 % | 18.5 / 18.2 % |
| 4, third fold split | 19.5 / 15.7 % | 18.8 / 19.4 % | 17.5 / 18.1 % | 17.1 / 16.7 % |
| 8 | 11.4 / 11.1 % | 18.7 / 15.2 % | 20.4 / 18.2 % | 20.1 / 19.8 % |

Predicted busiest-rank time at 4 ranks, summed over layers: 4.86 -> 4.61 ms (smooth) or 4.89 -> 4.68 ms (floor) at 1 row; 6.48 -> 6.07 or 6.34 -> 5.96 ms at 2 rows.

Limits of these figures:

- The settings (windows, blend, weights) were chosen on the same logs, so the figures lean slightly optimistic.
- The cost fits are not exact: they predict 10-20 % more wait than traced at 1 row and 5-17 % more at 2-5 rows. They were fitted to traces of a 4-rank machine; rows for 2, 3 and 8 ranks use the same per-GPU fit.
- The slot objective of `ep_opt.rs` reaches 19.5 / 15.8 % at 1 row and 17.7 / 18.7 % at 2 rows in the same kind of replay (measured in a prototype with a different fold split). The new objective adds about 1-3 points.
- More logs help: with 25 / 50 / 100 % of the training prompts the cut at 1 row was 11 / 15.5 / 17 % (log only, no gate blend).

## 6. Who benefits

- **Rank count.** Any `--tp`; nothing assumes four. Tests cover 2, 3, 4, 6 and 8 ranks. A map is bound to its rank count and the engine refuses another one.
- **Topology.** Independent of it: NVLink SXM2, PCIe behind any switch layout, or a mix. The map changes who owns an expert, not what is sent, so there is nothing to detect. The faster the interconnect, the larger the share of a step this wait takes.
- **Split.** Only whole-expert placement (`ONECAT_EXL3_EXPERT_SPLIT=ep`, the default above 2 ranks). With 1 or 2 ranks the default split gives every rank a slice of each expert and there is no such imbalance; 2-rank users gain only if they chose `ep`.
- **Workload.** Decode of 1-4 rows: one or few streams, drafting on or off. Large batches and prefill even out on their own and gain little.
- **Model.** DeepSeek-V4.1 EXL3 checkpoints. Each quantization needs its own map, made from its own router logs.

## 7. Reproduce

```bash
# 1. Router logs: a run with drafting and CUDA graphs off.
ONECAT_DSV41_ROUTE_LOG_DIR=<log dir> onecat serve ...
# 2. Map for this rank count (CPU only, about 6 core-minutes; --threads sets the core count).
dsv41_ep_place --exl3-dir <checkpoint> --log-dir <log dir> --objective barrier --tp <ranks> \
  --out barrier.map --report barrier.txt
# 3. Use it.
ONECAT_EXL3_PLACEMENT=barrier.map onecat serve ...
# Replay test on real logs (skipped without these variables).
EP_REPLAY_EXL3_DIR=<checkpoint> EP_REPLAY_LOG_DIRS=<log dir> \
  cargo test --manifest-path crates/Cargo.toml -p onecat-exl3 --release --test ep_balance_replay
```
