// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — Switch, routing and C API of the host-staged prefill collectives of a local P2P group:
// the CPU-assisted AllReduce (host_reduce.cpp) and the AllGather beside compute (host_gather.cpp).
#include "comm/nvlink_comm_common.cuh"

#include <cstdio>
#include <cstdlib>

namespace onecat::comm {

// ONECAT_HOST_REDUCE: unset, empty or 0 = off, 1 = on, 64..4096 = on with chunks of that many KiB.
OnecatStatus host_reduce_init(P2PGroup& g) {
  const char* v = std::getenv("ONECAT_HOST_REDUCE");
  if (!v || !*v || std::strcmp(v, "0") == 0) return ONECAT_OK;
  size_t chunk = HostReduce::kDefaultChunkBytes;
  if (std::strcmp(v, "1") != 0) {
    char* end = nullptr;
    const unsigned long kib = std::strtoul(v, &end, 10);
    if (*end != '\0' || kib < 64 || kib > 4096) {
      detail::set_last_error("ONECAT_HOST_REDUCE must be 0, 1 or 64..4096 (KiB per chunk), got '%s'", v);
      return ONECAT_ERR_INVALID_ARG;
    }
    chunk = static_cast<size_t>(kib) * 1024u;
  }
  const bool fits = g.host_mapped && !g.all_p2p && (g.world_size == 2 || g.world_size == 4);
  if (fits) {
    g.host_reduce = HostReduce::create(g.device_ids, g.world_size, chunk);
    g.host_gather = HostGather::create(g.device_ids, g.world_size, chunk);
    if (!g.host_reduce || !g.host_gather) {
      detail::set_last_error("ONECAT_HOST_REDUCE needs AVX2, F16C, stream memory operations and pinned host RAM");
      return ONECAT_ERR_UNSUPPORTED;
    }
  }
  std::fprintf(stderr, "[1cat-comm] all_reduce above %zu values through CPU sums (ONECAT_HOST_REDUCE): %s, chunks of %zu KiB\n",
               kOneShotMaxElems, fits ? "on" : "off (needs world_size 2 or 4 over host-mapped PCIe)", chunk / 1024u);
  return ONECAT_OK;
}

// all_reduce calls of this rank that went through the CPU sums, for tests; -1 = the path is off.
long long host_reduce_calls(OnecatComm comm) {
  if (!comm || !comm->p2p_group || !comm->p2p_group->host_reduce) return -1;
  return static_cast<long long>(comm->p2p_group->host_reduce->calls(comm->rank));
}

// UNSUPPORTED (no error text, nothing started) = the caller keeps the flat kernel: a graph cannot hold the
// stream memory operations of this path, and the sums take whole vectors of 8 values.
OnecatStatus host_reduce_all_reduce(P2PGroup& g, int32_t rank, const void* send, void* recv, size_t count,
                                    OnecatDtype dtype, cudaStream_t stream) {
  if ((count & 7u) != 0u) return ONECAT_ERR_UNSUPPORTED;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  ONECAT_CUDA_CHECK(cudaStreamIsCapturing(stream, &cap));
  if (cap != cudaStreamCaptureStatusNone) return ONECAT_ERR_UNSUPPORTED;
  return g.host_reduce->all_reduce(rank, send, recv, count, dtype, stream);
}

}  // namespace onecat::comm

extern "C" {

OnecatStatus onecat_comm_host_reduce_begin(OnecatComm comm, const void* send_buf, void* recv_buf,
                                           size_t count, OnecatDtype dtype, OnecatStream stream,
                                           int32_t* out_slot) {
  if (!comm || !send_buf || !recv_buf || !out_slot || !comm->p2p_group || !comm->p2p_group->host_reduce) {
    onecat::detail::set_last_error("onecat_comm_host_reduce_begin: null argument or ONECAT_HOST_REDUCE off");
    return ONECAT_ERR_INVALID_ARG;
  }
  return comm->p2p_group->host_reduce->begin(comm->rank, send_buf, recv_buf, count, dtype,
                                             onecat::detail::unwrap_stream(stream), out_slot);
}

OnecatStatus onecat_comm_host_reduce_finish(OnecatComm comm, int32_t slot, OnecatStream stream) {
  if (!comm || !comm->p2p_group || !comm->p2p_group->host_reduce) {
    onecat::detail::set_last_error("onecat_comm_host_reduce_finish: null argument or ONECAT_HOST_REDUCE off");
    return ONECAT_ERR_INVALID_ARG;
  }
  return comm->p2p_group->host_reduce->finish(comm->rank, slot, onecat::detail::unwrap_stream(stream));
}

OnecatStatus onecat_comm_host_gather_max_bytes(OnecatComm comm, size_t* out_bytes) {
  if (!comm || !out_bytes) {
    onecat::detail::set_last_error("onecat_comm_host_gather_max_bytes: invalid args");
    return ONECAT_ERR_INVALID_ARG;
  }
  const bool on = comm->p2p_group && comm->p2p_group->host_gather;
  *out_bytes = on ? onecat::comm::HostGather::kMaxSliceBytes : 0u;
  return ONECAT_OK;
}

OnecatStatus onecat_comm_host_gather_begin(OnecatComm comm, const void* send_buf, void* recv_buf,
                                           size_t slice_bytes, OnecatStream stream) {
  if (!comm || !send_buf || !recv_buf || !comm->p2p_group || !comm->p2p_group->host_gather) {
    onecat::detail::set_last_error("onecat_comm_host_gather_begin: null argument or ONECAT_HOST_REDUCE off");
    return ONECAT_ERR_INVALID_ARG;
  }
  return comm->p2p_group->host_gather->begin(comm->rank, send_buf, recv_buf, slice_bytes,
                                             onecat::detail::unwrap_stream(stream));
}

OnecatStatus onecat_comm_host_gather_finish(OnecatComm comm, OnecatStream stream) {
  if (!comm || !comm->p2p_group || !comm->p2p_group->host_gather) {
    onecat::detail::set_last_error("onecat_comm_host_gather_finish: null argument or ONECAT_HOST_REDUCE off");
    return ONECAT_ERR_INVALID_ARG;
  }
  return comm->p2p_group->host_gather->finish(comm->rank, onecat::detail::unwrap_stream(stream));
}

}  // extern "C"
