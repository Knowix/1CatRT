// SPDX-License-Identifier: Apache-2.0
// 1CatRT — CPU-side EXL3 checkpoint support (no CUDA dependency, unit-testable anywhere):
//   st          sharded safetensors index/header parsing, completeness checks, pread
//   exl3        EXL3 linear grouping/validation, strip-major trellis permutation
//   dsv41       DeepSeek-V4.1 (Mia-AiLab EXL3) name mapping, roles, TP rules
//   dense       dense EXL3 slice -> had128 chunks, bounded-RAM trellis window reads
//   plan        PP x TP topology, expert placement, exact per-GPU weight bytes
//   expert_pack rank-local flat expert buffers + kernel tables, bounded-RAM streaming
//   route_log   router-id log format (W9) and per-layer routes
//   placement   EP placement map file (expert -> rank per layer), LPT map, byte budget
//   ep_opt      EP placement optimizer by routing frequency and co-routing
//   ep_balance  EP placement for the shortest barrier wait at 1-4 rows, and its replay scores
//   mtp         DSpark drafter (`mtp.*`) load plan: roles, EP experts, dense FP8 jobs, per-rank bytes
//   engram_gguf Engram rows read in place from a Q5_K GGUF (pread + RAM cache + reference dequant)

pub mod dense;
pub mod dsv41;
pub mod engram_gguf;
pub mod ep_balance;
pub mod ep_opt;
pub mod exl3;
pub mod expert_pack;
pub mod mtp;
pub mod mtp_raw;
pub mod placement;
pub mod plan;
pub mod route_log;
pub mod st;
