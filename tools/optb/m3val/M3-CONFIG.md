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
