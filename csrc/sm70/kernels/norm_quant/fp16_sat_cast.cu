// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.0.0 — L2 saturating FP32 <-> FP16 casts for FP16-wire all-reduces.
//   - onecat_tensor_fp32_to_fp16_sat : x -> clamp(x, +-65,504) -> FP16 (round to nearest even)
//   - onecat_tensor_fp16_to_fp32_sat : FP16 -> FP32 (exact), +-inf -> +-65,504
// Used around an FP16 all-reduce of an FP32 partial (each rank's partial rounded to
// FP16 with saturation, summed in FP32 in rank order by the all-reduce, the FP16 sum
// widened back). With the flat FP16 all-reduce (FP32 rank-order accumulate, RN to
// FP16) the pair reproduces maya-volta-deepseek's DS4_AR_F16 numerics for every
// finite input: a sum past +-65,520 rounds to +-inf in the all-reduce and is mapped
// back to +-65,504 here, which is what saturating before the rounding gives.
// Deliberate difference: NaN stays NaN (it is not clamped), so a bad partial is
// still visible to the engine's non-finite checks.
// Optional `sat_count` (device u32, may be NULL): += number of saturated elements.
// STRICT HYGIENE: Zero Torch / ATen / c10 / Python. Zero env lookups. lmem == 0.

#include "../common/sm70_common.cuh"

namespace {

using onecat::sm70::ceil_div;
using onecat::sm70::check_kernel_launch;

constexpr float kFp16Max = 65504.0f;
constexpr int kThreads = 256;
constexpr size_t kMaxBlocks = 1280;  // 80 SMs x 16

__device__ __forceinline__ float sat_fp16_range(float x, uint32_t& n) {
  if (x > kFp16Max) {
    ++n;
    return kFp16Max;
  }
  if (x < -kFp16Max) {
    ++n;
    return -kFp16Max;
  }
  return x;  // in range, or NaN (both comparisons false)
}

__device__ __forceinline__ float unsat_inf(float x, uint32_t& n) {
  if (isinf(x)) {
    ++n;
    return copysignf(kFp16Max, x);
  }
  return x;
}

__device__ __forceinline__ void flush_count(uint32_t* sat_count, uint32_t n) {
  if (sat_count != nullptr && n != 0u) atomicAdd(sat_count, n);
}

template <bool Vec4>
__global__ __launch_bounds__(kThreads) void fp32_to_fp16_sat_kernel(
    const float* __restrict__ src, __half* __restrict__ dst, size_t count,
    uint32_t* __restrict__ sat_count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t n = 0u;
  if constexpr (Vec4) {
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d4 = reinterpret_cast<uint2*>(dst);
    for (size_t i = tid; i < (count >> 2); i += stride) {
      const float4 v = s4[i];
      const __half2 a = __floats2half2_rn(sat_fp16_range(v.x, n), sat_fp16_range(v.y, n));
      const __half2 b = __floats2half2_rn(sat_fp16_range(v.z, n), sat_fp16_range(v.w, n));
      d4[i] = make_uint2(*reinterpret_cast<const uint32_t*>(&a),
                         *reinterpret_cast<const uint32_t*>(&b));
    }
  } else {
    for (size_t i = tid; i < count; i += stride) {
      dst[i] = __float2half_rn(sat_fp16_range(src[i], n));
    }
  }
  flush_count(sat_count, n);
}

template <bool Vec4>
__global__ __launch_bounds__(kThreads) void fp16_to_fp32_sat_kernel(
    const __half* __restrict__ src, float* __restrict__ dst, size_t count,
    uint32_t* __restrict__ sat_count) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  uint32_t n = 0u;
  if constexpr (Vec4) {
    const uint2* s4 = reinterpret_cast<const uint2*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (size_t i = tid; i < (count >> 2); i += stride) {
      const uint2 u = s4[i];
      const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
      const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
      d4[i] = make_float4(unsat_inf(a.x, n), unsat_inf(a.y, n), unsat_inf(b.x, n),
                          unsat_inf(b.y, n));
    }
  } else {
    for (size_t i = tid; i < count; i += stride) {
      dst[i] = unsat_inf(__half2float(src[i]), n);
    }
  }
  flush_count(sat_count, n);
}

unsigned grid_for(size_t items) {
  const size_t b = ceil_div<size_t>(items, static_cast<size_t>(kThreads));
  return static_cast<unsigned>(b < kMaxBlocks ? (b == 0 ? 1 : b) : kMaxBlocks);
}

bool vec4_ok(const void* a, const void* b, size_t count) {
  // float4 needs 16-byte alignment, the FP16 side (uint2) 8-byte alignment.
  return (count & 3u) == 0u && (reinterpret_cast<uintptr_t>(a) & 15u) == 0u &&
         (reinterpret_cast<uintptr_t>(b) & 7u) == 0u;
}

OnecatStatus check_args(const void* src, const void* dst, const char* what) {
  if (src == nullptr || dst == nullptr) {
    onecat::detail::set_last_error("%s: null pointer", what);
    return ONECAT_ERR_INVALID_ARG;
  }
  return ONECAT_OK;
}

}  // namespace

extern "C" OnecatStatus onecat_tensor_fp32_to_fp16_sat(const float* src_fp32,
                                                       void* dst_fp16, size_t count,
                                                       uint32_t* sat_count,
                                                       OnecatStream stream) {
  constexpr const char* kWhat = "onecat_tensor_fp32_to_fp16_sat";
  if (count == 0) return ONECAT_OK;
  const OnecatStatus st = check_args(src_fp32, dst_fp16, kWhat);
  if (st != ONECAT_OK) return st;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  auto* dst = static_cast<__half*>(dst_fp16);
  if (vec4_ok(src_fp32, dst_fp16, count)) {
    fp32_to_fp16_sat_kernel<true>
        <<<grid_for(count >> 2), kThreads, 0, cu_stream>>>(src_fp32, dst, count, sat_count);
  } else {
    fp32_to_fp16_sat_kernel<false>
        <<<grid_for(count), kThreads, 0, cu_stream>>>(src_fp32, dst, count, sat_count);
  }
  return check_kernel_launch(kWhat);
}

extern "C" OnecatStatus onecat_tensor_fp16_to_fp32_sat(const void* src_fp16,
                                                       float* dst_fp32, size_t count,
                                                       uint32_t* sat_count,
                                                       OnecatStream stream) {
  constexpr const char* kWhat = "onecat_tensor_fp16_to_fp32_sat";
  if (count == 0) return ONECAT_OK;
  const OnecatStatus st = check_args(src_fp16, dst_fp32, kWhat);
  if (st != ONECAT_OK) return st;
  onecat::detail::ScopedDevice dev_guard(onecat::detail::unwrap_stream_device(stream));
  if (dev_guard.err != cudaSuccess) return onecat::detail::check_cuda(dev_guard.err, kWhat);
  const cudaStream_t cu_stream = onecat::detail::unwrap_stream(stream);
  const auto* src = static_cast<const __half*>(src_fp16);
  if (vec4_ok(dst_fp32, src_fp16, count)) {
    fp16_to_fp32_sat_kernel<true>
        <<<grid_for(count >> 2), kThreads, 0, cu_stream>>>(src, dst_fp32, count, sat_count);
  } else {
    fp16_to_fp32_sat_kernel<false>
        <<<grid_for(count), kThreads, 0, cu_stream>>>(src, dst_fp32, count, sat_count);
  }
  return check_kernel_launch(kWhat);
}
