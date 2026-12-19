# M3 configuration, pre-registered (GATE 4 condition 2, auditor CHECKPOINT-4 C.2)

Registered 2026-12-19 ~07:10 UTC by m3, before V7. The bar (<= 30,720 MiB per GPU for the whole run), the
correctness steps (V7, V1b, V4, V8, V9b/c, V1c, V5) and the speed (V6) all come from THIS configuration. Machine
form: `tools/optb/m3val/m3-config.env` (same commit). A change needs a new pre-registration commit and re-runs every
step it touches.

| item | value | evidence for the choice (logs under ~/ai-lab/bench/2026-12-18-optb/m3/validation/) |
|---|---|---|
| model | Mia EXL3 1.55 bpw DeepSeek-V4.1-Flash-1214, `/srv/models/DeepSeek-V4.1-Flash-1214/mia-exl3` | SHA256 OK with the coordinator's README waiver (RULES.md) |
| layout | TP4 one process, routed experts EP4 (96 per GPU per layer, LPT), all 40 layers on GPU 0-3, no PP | V9a `v9a.log` |
| context | `--max-context 262144` (target of B.1; one full context resident: `kv_full_ctx_slots=3` at V1a) | `steps/v1a-p01` |
| prefill chunk | 512 | |
| streams | 1 (`MAX_CONC=1`, bench `--concurrency 1`) | |
| prefix cache | ON, prefix snapshot slots chosen by the engine (50 % rule of init.rs): 76 at the V1a load | `steps/v1a-p01` KV sizing line |
| KV headroom | 2,048 MiB (>= 1,774 + 32 measured run-time dip + 64; the extra ~178 MiB is margin for the first runs past 32K, where the indexer stride changes) | GATE 3 run 2 trace; V1a lowest engine free 2,016 MiB |
| lm_head INT8/INT4 copies | OFF (`LMHEAD_COPIES=none`); MTP/DSpark off | GATE 3 run 1 vs run 2: top-20 bit-identical |
| embedding | vocab-parallel (`VP_EMBED=1`, pack `~/ai-lab/optb/integ-packs/mia-tp4-vp`, sha256 rank0 02d4f313..., rank1 00da2a72..., rank2 65068a85..., rank3 98a86d1d..., stage_info 247c5fcf...) | `steps/vp-p01`: bit-identical to run 2, +946 MiB free |
| dense | FP8_BLOCK32 from Mia's EXL3 dense (`DENSE_SOURCE=mia`); lm_head FP16 sharded | |
| Engram | Q5_K table read in place from `/srv/models/DeepSeek-V4.1-Flash-1214/engram-q5k/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00006-of-00006.gguf` (135,172,021,792 B, tensor `per_layer_token_embd.weight`), sidecar `~/ai-lab/optb/engram-sidecar` (engram-01.json b382a042..., engram-14.json 91dddf2a..., engram_hash 52baa162..., engram_small b0b2c97c...); cache bits 24 | |
| CUDA graphs | OFF (eager). V2: graphs are not bit-identical past the 128-token window: decode graphs replay with max_kv_len = --max-context (capture time), which sizes the indexer's compressed length / score stride (mla_dcp.rs:74-95); proven by elimination (graph at --max-context 768 == eager; eager 16K == eager 768) | `cmp-v2-*.json`, `cmp-v2diag-*.json` |
| comm | TP4 host-mapped LL (`[A4] Comm : pcie_host_mapped_ll [ACTIVE]`), patched library (PR 7), NCCL_P2P_DISABLE=1, ONECAT_HIER_TP4 unset; PR 8, PR 9, DOT out | V3: patched == unpatched bit for bit |
| EXL3 kernels | ONECAT_EXL3_KSPLIT=1, ONECAT_EXL3_MOE_TOKEN_CHUNK=256, ONECAT_EXL3_EXPERT_SPLIT=ep | |
| code | optb/integ, model code of 5eb0eeed5 (this commit adds only this file, m3-config.env and vrun.sh's M3CFG) | |
| library | `build/cpp/lib1cat_sm70.so` sha256 4a219f9acfcf1035e058c9e402f41936731272644216007977b5ea76616e3849 | `pin-build-*.log` |
| binary | `crates/target/release/onecat` sha256 e281386c547387a2d476a79a1ab065f76fe7ef69c98af7ba488a547ffd17ac06 | `pin-build-*.log` (no-op build after this commit) |

Known deviations to state in the M3 report: graphs off (eager speed); the engine banner names MXFP4 although the
experts are EXL3 (CHECKPOINT-4 A.3); vocab-parallel embedding adds one FP16 all-reduce of the step's hidden per step.

## Amendment 1 (2026-12-19, after V1b run 1): REQ_TIMEOUT_S=7200

V1b run 1 (eval runs/v1b) lost its 65,967-token needle request: the stream closed with no token exactly 600 s after it was
sent while the engine was still in prefill (DSV41 VRAM "periodic" step=256 at 07:29:45, close at 07:30:01). Cause:
onecat serve --request-timeout-s defaults to 600 s; eager prefill runs ~99 tok/s, so 66K needs ~670 s. No engine error,
no non-finite value. The launcher now passes --request-timeout-s REQ_TIMEOUT_S, and m3-config.env sets 7200 s (V1c
stops at 90 min by B.3). Server-side timeout only: no model, memory or numerical setting changes.

## Amendment 2 (2026-12-19, CHECKPOINT-5 A2): ONECAT_DSV41_DETERMINISTIC_TOPK=1

V4 (i) failed past 4,096 tokens of context (4,307 of 4,481 rows identical; prompts 19 and 20 differ). Diagnosis on
the diag branch optb/diag-4k (5eaac3421, fb3bd987c; never merged), CHECKPOINT-5 A1:
- Op: the indexer's local top-k (`onecat_attn_mla_index_topk_local`, `mla_indexer_topk.cu`). For decode-sized
  batches (rows <= 32) and a score stride above 4,096 it runs the 3-launch multi-CTA path
  (`mla_indexer_topk_mcta.cuh`, 20 CTAs per row). Its emit kernel gives the above-pivot entries their output slots
  with `idx_warp_alloc`, a global atomicAdd on `meta[5]`, so the order of the local (score, id) pairs depends on CTA
  scheduling. With DCP 4 the pairs are all-gathered and the exact merge takes tied entries in input order, so the
  selected set changes when the 512th score is tied. The score stride equals the compressed length on the ratio-1
  layers 20-39, so the switch happens exactly past 4,096 tokens.
- Class and set D: see the M3 report (A1).

This amendment adds `OnecatMlaTopkLocalDesc.flags` (C ABI, appended; 0 = the old behaviour) with
`ONECAT_MLA_TOPK_FLAG_DETERMINISTIC`, which keeps the single-CTA kernels (fixed scan order). The engine sets it on
every indexer top-k call when `ONECAT_DSV41_DETERMINISTIC_TOPK=1` is in the environment at load and logs the value per
rank ("indexer top-k flags"). m3-config.env sets it. Not read in any kernel; no other numerical or memory change.
Re-runs (CHECKPOINT-5 A2): set D, V4 (A and B), the carry-over check against the old V4-A, V1b, and the speed cost.

## Diagnostic variables (2026-12-19, CHECKPOINT-6 section 1)

`ONECAT_DSV41_MOE_DUMP_DIR` (and the other `ONECAT_DSV41_MOE_DUMP_*` variables), `ONECAT_DSV41_ENGRAM_DUMP_DIR` and
`ONECAT_DSV41_OP_PROF` (if it is ever merged) are unset in every M3 step except the named V9b capture step (V9b with the
V9c-s in-situ dump). Each step's launch line prints all `ONECAT_*` variables; that line is the per-step proof. The
hooks are inert when unset, and the load fails if a dump variable is set while graphs are on
(`deepseek_v41/diag_capture.rs`).

## Amendment 3 (2026-12-19, CHECKPOINT-8 section 1): GRAPHS=1 and ONECAT_DSV41_HOSTGAP=1 - graphs part withdrawn, see "Amendment 3, revised"

The "fast configuration": CUDA graphs on and the Engram host fetch hidden between decode steps. Code: optb/integ
0f0bd3261 fast-forwarded to f42822c16 (the merge of optb/decode-hostgap 111cd11e6; 6 files, +71/-9, all in
`crates/onecat-models/src/deepseek_v41/`, no `csrc/` change, so lib1cat_sm70.so and the kernels are the pin's).

- `GRAPHS=1`: the decode graph (bucket [1], single-token steps only) is captured at load at MAX_CONTEXT = 262,144.
  The V2 mismatch of the old pin was the indexer top-k multi-CTA path, which amendment 2 removes; graphs therefore
  need `ONECAT_DSV41_DETERMINISTIC_TOPK=1`, which stays on.
- `ONECAT_DSV41_HOSTGAP=1` (read as `== "1"`; 0 or unset = old behaviour): the same Engram rows go into the same
  buffers on the same stream before the kernel that reads them; only when the host waits changes.

Gates on the perf window (CHECKPOINT-8 section 1; all bit-identical, 48 of 48 per prompt, prompts 01 and 03):
- G-a PASSED 14:40: GA-p01/p03 (graphs, 16,384 capture) = GAE (eager 16,384) and = P0 (eager 262,144), 48 of 48 each
  (`perf/runlist.log` lines 193-197, `perf/cmp-GA-p0{1,3}-vs-{GAE,P0}-p0{1,3}.json`).
- G-b PASSED 14:48: GB-p01/p03 (graphs, 262,144 capture) = P0-p01/p03, 48 of 48 each (`perf/runlist.log` lines 246-248,
  `perf/cmp-GB-p0{1,3}-vs-P0-p0{1,3}.json`).
- HG PASSED 15:11: HG-off-p01 = v1a-p01; HG-on = HG-off on prompts 01 and 03; 48 of 48 each; the engine logs
  hostgap=true on 4 of 4 ranks in the on runs (`perf/runlist.log` lines 277, 304, 357, 362).
- FC: FC-1 = FCC-1 and = P0-p01; FC-2 = FCC-2 and = P0-p03; FCC-1 = v1a-p01; 48 of 48 each (`perf/runlist.log`
  lines 389, 473-476). FC binary: `~/ai-lab/optb/target-hostgap/release/onecat` sha256 760c8384b61e6043... (f42822c16).
- Premise P (only single-token steps run in the graph): YES, from the code path and the capture list, not from a
  launch count (graph launches are not counted). GB-p01 engine log: `[10] Graphs : buckets=[1]` and READY
  `buckets=[1]`; graph replay only for pure decode batches (`single_node_dispatch.rs:306`, `is_pure_decode`) and,
  with MAX_CONC=1, a decode batch has `max_q_len` 1 (`scheduler/batch.rs:757`) (perf agent, relayed by the
  coordinator 2026-12-19 ~15:45 UTC).
- Memory: graph growth 10,485,760 B on 4 of 4 ranks (GB, FC-1, FC-2); peaks 30,480-30,488 MiB (FC-1, FC-2, GB);
  0 samples above 30,720 MiB in every window step; engine lowest free 2,006.2 MiB in GB, FC-1 and FC-2 (bar 1,774)
  (`perf/runlist.log` lines 214, 238, 398-406, 426-434).
- Context at load (GB, FC-1, FC-2): effective_max_ctx=262144, kv_full_ctx_slots=3, usable_blocks=59,864,
  prefix_gdn_slots=76: the same as eager (3, 59,864, 76) (`perf/runlist.log` lines 215, 239, 402-407, 430-435).
- Speed (QUIET on, FCC controls on both sides, FC; 6 samples per arm and tier; `perf/runlist.log` lines 477-480):
  tier 512: eager 41.18-41.26 ms (median 41.23) -> fast 30.63-30.76 ms (median 30.69), -25.5 %, 24.3 -> 32.6 tok/s;
  tier 3,968: 41.34-41.53 (median 41.37) -> 30.79-30.97 (median 30.86), -25.4 %, 24.2 -> 32.4 tok/s; ranges do
  not overlap; control drift 0.05 ms. Above the 10 % bar of CHECKPOINT-8.
- Eager 262,144 vs 16,384 gap (CHECKPOINT-8 section 0): quiet eager at 262,144 (FCC-1, FCC-2) is 41.18-41.53 ms,
  within 5 % of V1a's 41.25 ms; the 44.0-44.6 ms of P0 were not quiet. No escalation (coordinator).

Runs on this commit (CHECKPOINT-8 "lighter route", m3/a3/a3-runlist.sh; pushed.sha moves only after all pass): A3-1
V4 run A = v4r-a on 4,481 of 4,481 rows; A3-2 prompt 19 x3 = a2-setD-p19x3 and 3 of 3 run to run; A3-3 V7 sweep
(pass 2 = pass 1 on 104 of 104, finite, pass 1 = v7-sweep at <= 4,096 tokens); A3-4 needle-m3/v1b + the crossing
prompt len16376-g16 = v1b-r3 and A3-5; A3-5 the crossing prompt eager. Results: M3 report, section "Amendment 3".

Under this amendment: V1a is re-established by FC-1, V2 is replaced by G-a and G-b, V7 / V1b / V4 are re-run as
A3-3 / A3-4 / A3-1, every other M3 result stands. V1c, V5 and V6 run once after adoption; V5 runs all arms eager
(GRAPHS=0, 16,384 context). Graphs equal eager up to 65,967 tokens; V1c at 249,870 tokens has no eager reference.

## Amendment 3, revised (2026-12-19, CHECKPOINT-8 section 1 fall-back 3): host gap alone, GRAPHS back to 0

The graphs part of amendment 3 failed its first run on a87123022 (stop rule of CHECKPOINT-8 section 1):
- A3-1 (V4 run A, both settings on, `eval/runs/a3-v4a`) against `v4r-a`: 4,351 of 4,481 rows identical. Only the
  greedy decode rows of the two prompts above 4,096 tokens differ: 19-long-8k from row 3 (context 7,591; 125 of
  128 rows), 20-needle from row 4 (context 6,054; 5 of 9), max |dlogprob| 0.5625; tokens unchanged. Forced rows
  616 of 616 and PPL rows 1,530 of 1,530 identical; 18 of 20 prompts fully identical.
- Bisect A3-1b (graphs only, `ONECAT_DSV41_HOSTGAP=0`, `eval/runs/a3-v4a-gonly`): the same rows differ (max 0.5703),
  so the cause is the graphs. A3-1 and A3-1b also differ from each other on prompt 19 from row 3 (4,357 of 4,481):
  graph decode above 4,096 tokens is not reproducible run to run. The window gates G-a and G-b used prompts 01 and 03
  only (under 4,096 tokens), where graphs are bit-identical.
- Graphs stay off (the V2 verdict stands) and come back later as their own amendment with its own re-runs.

What stays: `ONECAT_DSV41_HOSTGAP=1` (code f42822c16, 6 files in `deepseek_v41/`, no `csrc/` change).
- Gate HG (perf window, QUIET on): HG-off-p01 = v1a-p01; HG-on = HG-off on prompts 01 and 03, 48 of 48 each;
  hostgap=true logged on 4 of 4 ranks (`perf/runlist.log` lines 277, 304, 357, 362).
- Speed (same window, 6 samples per arm and tier): TPOT 40.88 -> 40.73 ms at 512 and 41.02 -> 40.89 ms at 3,968
  (median, -0.3 % / -0.4 %), ranges overlap: within noise, no measured gain (`perf/runlist.log`).
- Runs on this commit (`m3/a3/a3-runlist.sh MODE=hg`): V4 run A = v4r-a on 4,481 of 4,481 rows; V7 sweep (pass 2 =
  pass 1 on 104 lengths, finite, pass 1 = v7-sweep at <= 4,096 tokens). pushed.sha moves only after both pass. V1b is
  not repeated: chunks above 32 tokens already took the background path.
