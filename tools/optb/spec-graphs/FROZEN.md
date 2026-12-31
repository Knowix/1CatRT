# DSV41 spec graphs: what a capture freezes

Branch `optb/spec-graphs` (off `optb/spec` 9a1482b92). Code: `crates/onecat-models/src/deepseek_v41/spec_graph.rs`.
Off by default: `ONECAT_DSV41_SPEC_GRAPHS=1` needs `ONECAT_DSV41_SPEC=dspark` and CUDA graphs on (GRAPHS=1).
Any other combination with graphs on is refused at load, as before. With the switch set and graphs off, the rounds stay
eager and a warning is logged.

## What runs where

Per `(bucket, K)` tier the engine captures three graphs through the `ModelRunner` MTP hooks
(`capture_mtp_bucket_lockstep`: prepare, warm-up forward, sync, barrier, capture, barrier on every TP rank):

| phase  | key base  | prepare (host, before capture)                                           | captured forward                                     |
|--------|-----------|---------------------------------------------------------------------------|------------------------------------------------------|
| draft  | `0x10000` | dummy draft meta for `bucket` rows (`dspark_stage_draft_meta`)            | `run_dspark_draft_forward_raw(bucket, K)`            |
| verify | `0x20000` | `prepare_verify_capture(bucket, K+1)` at kv_len `min(graph_max_kv_len, 16,384)`: Engram channel memset, `verify_save_c2 = true`, direct aux capture of `bucket*(K+1)` rows | `forward_prepared_layer_range` over all layers (no `spec_after_forward`) |
| sync   | `0x30000` | `d_ctx_slots = -1`, `d_ctx_positions = 0` for `bucket*(K+1)` rows          | `run_dspark_ctx_commit_raw(bucket*(K+1))`            |

A round (`spec_graph_round`) replays them in this order. The host keeps:

1. `slots.begin_round` (physical slots), draft meta upload (real sequences, then dummy rows up to the bucket);
2. draft graph; D2H of the `B*K` drafts; stream sync;
3. `build_verify_step`; `prepare_verify_replay` (tokens, positions, seq lens, block table, state slots, Engram rows,
   padded to `bucket*(K+1)`); verify graph;
4. `snapshot_verify_c2_by_slot` (D2D copies keyed by the host's slot list);
5. `spec_finish_verify` (shared with the eager round): greedy top-1 of the `B*(K+1)` rows on every rank (all_gather +
   reduce), D2H, the exact FP16 logits if the engine samples; stream sync.

The sync (`execute_mtp_sync`, at the next round) keeps the host commit (`commit_verify_accept`: slot hand-over, c2 and
Engram rollback copies), then uploads the ctx rows padded to `bucket*(K+1)` and replays the sync graph. If the round
before it ran eager, the sync runs the eager ctx commit.

Plain decode steps (right after prefill, the last token, near max_context) replay the decode graphs. In this mode,
`prepare_graph_capture` also arms the direct aux capture of the `bucket` rows and the ctx commit, so both are recorded
into the decode graph. `prepare_graph_replay` uploads the step's ctx rows (physical slot and position per sequence, -1
padding). The drafter context therefore gets the same rows as on the eager path (`spec_dspark_prepare_aux` +
`spec_after_forward`).

## Eager fallbacks (per round, counted in the final `DSV41 spec graph rounds` log line)

- no engine bucket (more sequences than the largest MTP bucket, or the engine's own kv check);
- K differs from the captured width (the scheduler trims K near max_context or near max_tokens);
- `B > bucket`, `bucket > 16` draft rows, or `bucket*(K+1) > 512` aux rows;
- **kv cap**: some sequence has `base_kv_len + K + 1 > min(graph_max_kv_len, 16,384)` (`eager_over_cap`);
- any of the three graphs of the tier missing (a failed capture marks the tier failed in the engine).

## Host decisions frozen at capture

These are taken once on the host while recording and replayed as they were. Each one holds for every replay of that
tier because the shape (rows, K, kv cap) is the tier's.

| decision | where | frozen value / why it holds |
|---|---|---|
| kv length of attention and indexer kernels (grid sizes, Mode A vs Mode B top-k path, candidate pruning above 16,384) | `GraphCaptureDims.max_kv_len` | capture at `min(graph_max_kv_len, 16,384)`, replay only when every row fits (`eager_over_cap` otherwise). Same rule as amend3b's decode cap: a capture above 16,384 switched L24/28/32/36 to candidate pruning on every step |
| row count of every kernel (EXL3 MoE chunking, dense `m <= 8` paths, `mla_proj` token-count branches, lm_head row tiles) | `dims.num_tokens` | `bucket*(K+1)` (verify), `bucket` (decode), `bucket*5` (draft). Padded rows go to the dummy slot / dummy KV block. When `B < bucket`, eager runs fewer rows, so a kernel picked by row count can differ from eager: the gate runs B = bucket = 1 |
| fused LL all-reduce + mHC (`can_fuse_ll_ar_mhc(comm, t)`) | moe.rs | needs NVLink P2P: off on the PCIe V100 box, both paths use `ops_comm::all_reduce` on pcie_host_mapped_ll (graph-safe) |
| VP embedding (`embed_vp`) vs full table | forward ingress, draft forward | set at load |
| `step_image_runs` (vision token runs) | `prepare_verify_replay` clears it | verify and decode steps carry no image tokens |
| Engram rows | `prepare_engram_rows` (host lookup, H2D before launch) | uploaded every replay; the graph reads the device rows |
| `verify_save_c2` (c2 history per verify row) and QPN4 certify vs FP16 lm_head | `run_final_stage_lm_head` | `true` in both eager and graph verify; QPN4 certify depends only on the load and on rows in 1..=512 |
| `try_fuse_p2p_ll_verify_top1x` | lm_head | needs the P2P-LL handle (NVLink): not taken on PCIe; the top-1 runs outside the graph |
| local-argmax-ready flag | lm_head | sharded lm_head (TP4) always has local argmax |
| aux capture count and direct mode (layers 37-39) | `dspark.aux_capture_count / direct` | `bucket*(K+1)` direct (verify), `bucket` direct (decode); reset at every prepare |
| Markov head path (`markov_force_gather`, P2P-LL single kernel vs local argmax + all_gather) | draft forward | `markov_force_gather = true` for the EXL3 drafter: local argmax + all_gather + pick |
| Col main_proj all_gather per row | `dspark_main_proj_col` | one all_gather per row, `bucket*(K+1)` rows in the sync graph, `bucket` in the decode graph |
| dummy state slot / dummy KV block of padded rows | step_io padding, draft meta | set at load |
| ctx ring rows of padded entries | `d_ctx_slots = -1` | the ring write skips negative slots |

Graph safety of the captured code (unchanged from `optb/spec`): no host sync and no host reads inside
`run_dspark_draft_forward_raw`, `run_dspark_ctx_commit_raw` or the target forward. EXL3 MoE is shape-static
(it syncs only at load). The collectives are `pcie_host_mapped_ll` all_reduce / all_gather, which the decode graphs
already contain.

## Memory order

`init.rs` sizes the prefix rings and the KV pool with `ONECAT_DSV41_KV_HEADROOM_MIB + reserve`. The reserve is the
drafter's planned bytes on the rank (`plan_mtp_rank`, from headers only), plus the `install_dspark` buffers, plus
32 MiB slack (`dspark_reserve.rs`). The drafter still loads at the end of init: it needs the finished rank. It loads
into the reserve, so the headroom keeps its meaning. With spec off the reserve is zero. On this branch use headroom
2,048, not the 2,944 of the dspark-gpu run list, which compensated for the old order. A log line compares reserved
with measured (free drop over the load).

## Merge notes

- amend3b f45df5023 caps `graph_max_kv_len` at 16,384 in `init.rs`. The spec cap here is
  `min(graph_max_kv_len, 16,384)`, so it agrees with amend3b before and after the merge.
- amend3b adds a hostgap branch to `prepare_graph_replay`. The spec decode-replay call sits right after
  `spec_map_step`, before that branch.
- `init.rs`: this branch adds 6 lines; the pre-existing unformatted `info!` line next to them is left as it is
  (amend3b reformats it, and touching it here made the merge conflict). Trial merges (local, `git merge-tree`):
  with amend3b f45df5023 and with fc-hier 2d058c04f, no conflict. The amend3b merge: init.rs 1,039 lines
  (allowlist cap 1,050), forward.rs 782, `cargo fmt --check`, strict clippy and the hygiene script all pass,
  onecat-models lib tests 151 passed. amend3b + fc-hier together: `cargo check --workspace --all-targets` passes.
- forward.rs: the PP4 stage helpers (P2P-LL warm-up, fused verify tokens, async-Engram replay, verify logits, Engram
  split layer) moved to `stage_graph.rs` unchanged, to keep forward.rs under 800 lines.
