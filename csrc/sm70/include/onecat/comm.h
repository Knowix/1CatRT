// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L1 Multi-GPU NVLink P2P & Multi-Node NCCL/IB Collectives C
// ABI.
#ifndef ONECAT_COMM_H
#define ONECAT_COMM_H

#include "onecat/types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ONECAT_NCCL_ID_BYTES 128u

// Generates a 128-byte NCCL unique ID on rank 0 for out-of-band broadcast.
OnecatStatus onecat_comm_get_nccl_unique_id(
    uint8_t out_id[ONECAT_NCCL_ID_BYTES]);

// Initializes a communicator supporting both intra-node Full-Mesh NVLink P2P
// and (when world_size > local_size or requested) NCCL over 56G FDR IB.
// `unique_id` may be NULL only when world_size == 1 or intra-node
// single-process P2P.
OnecatStatus onecat_comm_create(OnecatSession sess, int32_t rank,
                                int32_t world_size, int32_t local_rank,
                                int32_t local_world_size,
                                const uint8_t* unique_id_128b,
                                const char* ipc_shm_prefix,
                                OnecatComm* out_comm);

// Multi-GPU single-process NVLink P2P communicator (zero IPC latency, ideal for
// 1-node 4xV100 Rust multi-thread TP4 with 100+ GB/s P2P broadcast &
// AllReduce!).
OnecatStatus onecat_comm_create_local_p2p(const OnecatSession* sessions,
                                          int32_t world_size,
                                          OnecatComm* out_comms);

void onecat_comm_destroy(OnecatComm comm);
int32_t onecat_comm_rank(OnecatComm comm);
int32_t onecat_comm_world_size(OnecatComm comm);
bool onecat_comm_has_nvlink_p2p(OnecatComm comm);

// Switch-aware pair-first TP4 all_gather / all_to_all status (PCIe two-switch
// boxes, ONECAT_HIER_GATHER). mode: 0 = off (flat path), 1 = cross hop via
// pinned host RAM, 2 = cross hop via direct cross-switch P2P. position: 0..3
// (pairs {0,1} and {2,3} share a switch), -1 when off. aborted: a spin timed out.
OnecatStatus onecat_comm_hier_gather_status(OnecatComm comm, int32_t* out_mode,
                                            int32_t* out_position,
                                            uint32_t* out_aborted);

// Pipelined pair-first TP4 bulk collectives for prefill-sized calls (PCIe
// two-switch boxes, ONECAT_PREFILL_COMM). mode: 0 = off (flat path), 1 = host
// (all hops via pinned host RAM), 2 = pair (in-pair push-only P2P, cross via
// pinned host RAM). piece_bytes: message size per link. aborted: a spin timed out.
OnecatStatus onecat_comm_prefill_comm_status(OnecatComm comm, int32_t* out_mode,
                                             int32_t* out_piece_bytes,
                                             uint32_t* out_aborted);

// Switch-aware hierarchical TP4 AllReduce status (PCIe two-switch boxes).
// mode: 0 = off (flat path), 1 = level 2 via pinned host RAM, 2 = level 2 via
// direct cross-switch P2P. exact: FP32 pair partials. position: 0..3 (pairs
// {0,1} and {2,3} share a switch), -1 when off. aborted: a spin timed out.
OnecatStatus onecat_comm_hier_status(OnecatComm comm, int32_t* out_mode,
                                         int32_t* out_exact,
                                         int32_t* out_position,
                                         uint32_t* out_aborted);

// Pair-first DCP O+LSE hops on the switch-aware gather path (DeepSeek V4.1
// TP4, ONECAT_DSV41_DCP_PAIRFIRST=1). cross == 0: send slots rank_q and rank_y
// of `send_buf` (slots `stride_bytes` apart, `slice_bytes` used per slot) to
// the in-pair partner, receive its slots for me and for my cross partner into
// slots 0 and 1 of `recv_buf`. cross != 0: exchange slot 0 with the cross
// partner. Returns ONECAT_ERR_UNSUPPORTED (no error text) when the path is off
// or the call does not fit; the caller then keeps the all_to_all path.
OnecatStatus onecat_comm_hier_pf_exchange(OnecatComm comm, const void* send_buf,
                                          void* recv_buf, size_t slice_bytes,
                                          size_t stride_bytes, int32_t cross,
                                          OnecatStream stream);
// In-pair partner, cross partner and diagonal ranks of this rank for the
// pair-first hops; ONECAT_ERR_UNSUPPORTED when the gather path is off.
OnecatStatus onecat_comm_hier_pf_peers(OnecatComm comm, int32_t* out_q,
                                       int32_t* out_x, int32_t* out_y);

// High-speed NVLink P2P / NCCL AllReduce (sum) in FP16 or FP32.
OnecatStatus onecat_comm_all_reduce(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t count,
                                    OnecatDtype dtype, OnecatStream stream);

// recv = sum over the ranks of (send_fp32 + add_fp16), in one call: the kernels of the
// packed FP32 wire (ONECAT_HIER_TP4_F32PACK=1) and of the tag-free wire
// (ONECAT_HIER_TP4_BARE=1) add the FP16 values while they load their input. Same bits as
// onecat_tensor_add_fp32_fp16 followed by onecat_comm_all_reduce.
// `add_fp16` must not overlap `recv_fp32`. Returns ONECAT_ERR_UNSUPPORTED (no error text,
// nothing launched) when both are off or the call does not fit the hierarchical path;
// the caller then keeps the two separate calls.
OnecatStatus onecat_comm_hier_all_reduce_add_fp32(OnecatComm comm, const float* send_fp32,
                                                  const void* add_fp16, float* recv_fp32,
                                                  size_t count, OnecatStream stream);

// Broadcast raw bytes from `root_rank` across peers (used by .1cw weight loader
// for 100+ GB/s NVLink shared-weight replication).
OnecatStatus onecat_comm_broadcast(OnecatComm comm, void* buf, size_t nbytes,
                                   int32_t root_rank, OnecatStream stream);

// AllGather along leading dimension (`send_count` elements per rank).
OnecatStatus onecat_comm_all_gather(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t send_count,
                                    OnecatDtype dtype, OnecatStream stream);

// AllReduce that runs beside compute (ONECAT_HOST_REDUCE on, host-mapped TP2 / TP4), same bits as
// onecat_comm_all_reduce. begin starts it after the work already on `stream`; finish makes `stream` wait for the sum in
// `slot`. count: a multiple of 8. Between the two calls neither buffer may be touched. At most two sums are open at once
// per rank. Same calls in the same order on every rank. Not for streams that capture a graph.
OnecatStatus onecat_comm_host_reduce_begin(OnecatComm comm, const void* send_buf, void* recv_buf,
                                           size_t count, OnecatDtype dtype, OnecatStream stream,
                                           int32_t* out_slot);
OnecatStatus onecat_comm_host_reduce_finish(OnecatComm comm, int32_t slot, OnecatStream stream);

// AllGather that runs beside compute (ONECAT_HOST_REDUCE on, host-mapped TP2 / TP4): the copy engines move the
// slices through pinned host memory on streams of their own. begin starts it after the work already on `stream`;
// finish makes `stream` wait for it. recv_buf gets `slice_bytes` of every rank in rank order. Between the two calls
// neither buffer may be touched and no other gather may begin on this rank. Same calls in the same order on every rank.
// `max_bytes` = largest slice, 0 when the path is off.
OnecatStatus onecat_comm_host_gather_max_bytes(OnecatComm comm, size_t* out_bytes);
OnecatStatus onecat_comm_host_gather_begin(OnecatComm comm, const void* send_buf, void* recv_buf,
                                           size_t slice_bytes, OnecatStream stream);
OnecatStatus onecat_comm_host_gather_finish(OnecatComm comm, OnecatStream stream);

// All-to-All personalized exchange: rank `r` sends slice `p` (`slice_count`
// elements of `dtype`) from `send_buf` to rank `p` and receives rank `p`'s
// slice for `r` into slice `p` of `recv_buf`.
OnecatStatus onecat_comm_all_to_all(OnecatComm comm, const void* send_buf,
                                    void* recv_buf, size_t slice_count,
                                    OnecatDtype dtype, OnecatStream stream);

// Row-owned residual transports (ONECAT_DSV41_ROW_OWNED; comm/nvlink_row_owned.cuh). TP4 over host-mapped PCIe
// only. The rows of a step are dealt out in groups of 16: row r belongs to rank (r / 16) % 4, which keeps it as row
// (r / 64) * 16 + r % 16 of its `packed` buffer. Both calls take the rows [first_row, num_rows) of a step of num_rows rows
// (multiples of 16, equal on every rank); `rows` points at row first_row, `packed` at the rank's packed row 0. Packed rows
// of the step before first_row are not touched. The two buffers must not overlap.
// `ready` = 1 when the calls may be used; the query also loads their kernels on this device.
OnecatStatus onecat_comm_row_owned_ready(OnecatComm comm, int32_t* out_ready);

// Writes the sum over all ranks of this rank's rows into `packed`. Same bits as onecat_comm_all_reduce of the whole step
// for these rows. FP16 or FP32.
OnecatStatus onecat_comm_reduce_scatter_rows(OnecatComm comm, const void* rows, void* packed, int64_t first_row,
                                             int64_t num_rows, int64_t row_elems, OnecatDtype dtype,
                                             OnecatStream stream);

// Writes every rank's packed rows into `rows`, in step order.
OnecatStatus onecat_comm_all_gather_rows(OnecatComm comm, const void* packed, void* rows, int64_t first_row,
                                         int64_t num_rows, int64_t row_bytes, OnecatStream stream);

// 1-hop bidirectional NVLink P2P pair exchange (`self <-> peer_rank`).
// When `self_dst != NULL && self_dst != send_buf`, copies `send_buf` into
// `self_dst` in the same register pass as the NVLink push (zero extra reads).
OnecatStatus onecat_comm_pair_exchange(OnecatComm comm, const void* send_buf,
                                       void* recv_buf, void* self_dst,
                                       size_t nbytes, int32_t peer_rank,
                                       OnecatStream stream);

// Point-to-point Send/Recv (for multi-node PP4xTP4 over 56G FDR IB).
OnecatStatus onecat_comm_send(OnecatComm comm, const void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);
OnecatStatus onecat_comm_recv(OnecatComm comm, void* buf, size_t nbytes,
                              int32_t peer_rank, OnecatStream stream);

// Fused P2P AllReduce / DirectPush + Residual Add + RMSNorm descriptor.
typedef struct OnecatCommRmsNormDesc {
  void* hidden_inout;
  void* residual_inout;    // Input/output residual (or residual_out for overwrite_res)
  const void* norm_weight;
  void* k16_output;        // Optional K16 output (NULL when unused)
  int32_t num_tokens;
  int32_t hidden_size;
  float eps;
  bool gemma_style;
  bool recv_only;
} OnecatCommRmsNormDesc;

OnecatStatus onecat_comm_all_reduce_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_barrier(OnecatComm comm, OnecatStream stream);

// Direct-push NVLink mailbox + 1-stage fused push-AllReduce-RMSNorm (SM70).
OnecatStatus onecat_comm_get_direct_push_mailbox(
    OnecatComm comm, void** out_slot0_peers, void** out_slot1_peers,
    uint32_t** out_push_gen, int32_t* out_world_size, int32_t* out_rank,
    int64_t* out_max_elems);

OnecatStatus onecat_comm_1stage_push_rms_norm_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

OnecatStatus onecat_comm_prefill_push_rs_rms_norm_ag_fp16(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

// Wave-3 Low-Latency NVLink P2P Collectives & Mailbox Primitives.
OnecatStatus onecat_comm_1stage_push_rms_norm_fp16_overwrite_res(
    OnecatComm comm, const OnecatCommRmsNormDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + multi-stream wide residual
// write + optional dual-read RMSNorm (FP16).
typedef struct OnecatCommWideResDesc {
  const void* streams_in;       // [num_tokens, num_streams, hidden_size] FP16
  void* streams_out;            // [num_tokens, num_streams, hidden_size] FP16 (may alias streams_in)
  const void* update_partial;   // [num_tokens, hidden_size] FP16 rank-local partial update
  const float* write_logit;     // [num_streams] FP32
  const float* retention_logit; // [num_streams] FP32
  const float* read_logit1;     // [num_streams] FP32 (NULL to skip read1)
  const void* norm_weight1;     // [hidden_size] FP16
  void* out1;                   // [num_tokens, hidden_size] FP16
  const float* read_logit2;     // [num_streams] FP32 (NULL to skip read2)
  const void* norm_weight2;     // [hidden_size] FP16
  void* out2;                   // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_streams;
  int32_t hidden_size;
  float max_forget;
  float eps1;
  float eps2;
} OnecatCommWideResDesc;

OnecatStatus onecat_comm_1stage_push_wide_res_rmsnorm_fp16(
    OnecatComm comm, const OnecatCommWideResDesc* desc, OnecatStream stream);

// 1-stage zero-barrier sentinel-push AllReduce + deterministic FP32 MoE
// route-sum + RMSNorm (FP16 output, decode M <= 32, top_k <= 32).
typedef struct OnecatCommMoeRouteSumRmsNormDesc {
  const float* down_f32;        // [num_tokens, top_k, hidden_size] FP32
  const int32_t* expert_ids;    // [num_tokens, top_k] INT32
  const float* expert_weights;  // [num_tokens, top_k] FP32
  const void* norm_weight;      // [hidden_size] FP16
  void* output;                 // [num_tokens, hidden_size] FP16
  int32_t num_tokens;
  int32_t num_experts;
  int32_t top_k;
  int32_t hidden_size;
  float eps;
} OnecatCommMoeRouteSumRmsNormDesc;

OnecatStatus onecat_comm_1stage_push_moe_route_sum_rms_norm_fp16(
    OnecatComm comm, const OnecatCommMoeRouteSumRmsNormDesc* desc,
    OnecatStream stream);

OnecatStatus onecat_comm_top1x_argmax(OnecatComm comm, const void* local_packed,
                                      int32_t* out_ids, int32_t num_rows,
                                      OnecatStream stream);

OnecatStatus onecat_p2p_ll_init(OnecatComm comm, void** out_handle);
void onecat_p2p_ll_release(void* handle);
OnecatStatus onecat_p2p_ll_get_bufs(void* handle, void* out_bufs);

OnecatStatus onecat_p2p_ll_top1x(void* handle,
                                 const void* local_vals_or_packed,
                                 const int32_t* local_ids, int32_t* out_ids,
                                 void* out_gather_packed, int32_t num_rows,
                                 OnecatStream stream);

typedef struct OnecatP2pArConvRmsNormDesc {
  const void* partial;
  const void* delta;
  const void* base;
  const void* residual_f32;
  const void* norm_weight;
  const void* row_scales;
  void* out_norm;
  void* out_res_f32;
  int32_t num_tokens;
  int32_t hidden_size;  // <= 0 defaults to 2048
  int32_t block_size;
  int32_t d_stride0;
  int32_t d_stride1;
  float residual_scale;
  float eps;
} OnecatP2pArConvRmsNormDesc;

OnecatStatus onecat_p2p_ll_ar_conv_rmsnorm(
    void* handle, const OnecatP2pArConvRmsNormDesc* desc, OnecatStream stream);

#ifdef __cplusplus
}
#endif

#endif  // ONECAT_COMM_H
