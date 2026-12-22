// SPDX-License-Identifier: Apache-2.0
// 1CatRT optb/w29-lend-drafter — L0 virtual memory: fixed virtual ranges, movable physical chunks.
// The driver's VMM calls are fetched once through cudaGetDriverEntryPointByVersion, so the library keeps linking
// only the runtime. Used by the DeepSeek-V4.1 drafter loan (ONECAT_DSV41_SPEC_LEND): the same 2 MiB chunks are
// mapped either behind the top blocks of the KV pool or behind the drafter's weights; addresses never change.
#include "runtime/internal.hpp"

#include <cuda.h>

#include <cstdint>
#include <mutex>

namespace {

struct VmmApi {
  decltype(&cuDeviceGetAttribute) attr = nullptr;
  decltype(&cuMemGetAllocationGranularity) gran = nullptr;
  decltype(&cuMemAddressReserve) reserve = nullptr;
  decltype(&cuMemAddressFree) addr_free = nullptr;
  decltype(&cuMemCreate) create = nullptr;
  decltype(&cuMemRelease) release = nullptr;
  decltype(&cuMemMap) map = nullptr;
  decltype(&cuMemUnmap) unmap = nullptr;
  decltype(&cuMemSetAccess) access = nullptr;
  bool ok = false;
};

template <class F>
bool load_entry(const char* name, F* out) {
  cudaDriverEntryPointQueryResult q = cudaDriverEntryPointSymbolNotFound;
  void* fn = nullptr;
  const cudaError_t e = cudaGetDriverEntryPointByVersion(name, &fn, 12000, cudaEnableDefault, &q);
  if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || fn == nullptr) {
    return false;
  }
  *out = reinterpret_cast<F>(fn);
  return true;
}

const VmmApi& api() {
  static VmmApi a;
  static std::once_flag once;
  std::call_once(once, [] {
    a.ok = load_entry("cuDeviceGetAttribute", &a.attr) &&
           load_entry("cuMemGetAllocationGranularity", &a.gran) &&
           load_entry("cuMemAddressReserve", &a.reserve) &&
           load_entry("cuMemAddressFree", &a.addr_free) &&
           load_entry("cuMemCreate", &a.create) && load_entry("cuMemRelease", &a.release) &&
           load_entry("cuMemMap", &a.map) && load_entry("cuMemUnmap", &a.unmap) &&
           load_entry("cuMemSetAccess", &a.access);
  });
  return a;
}

CUmemAllocationProp device_prop(int32_t device_id) {
  CUmemAllocationProp p = {};
  p.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  p.location.id = device_id;
  return p;
}

OnecatStatus drv(CUresult r, const char* what) {
  if (r == CUDA_SUCCESS) {
    return ONECAT_OK;
  }
  onecat::detail::set_last_error("%s: CUDA driver error %d", what, static_cast<int>(r));
  return r == CUDA_ERROR_OUT_OF_MEMORY ? ONECAT_ERR_OOM : ONECAT_ERR_CUDA;
}

OnecatStatus need_api(const char* what) {
  if (api().ok) {
    return ONECAT_OK;
  }
  onecat::detail::set_last_error("%s: no CUDA driver VMM entry points", what);
  return ONECAT_ERR_UNSUPPORTED;
}

}  // namespace

extern "C" {

OnecatStatus onecat_vmm_granularity(int32_t device_id, size_t* out_bytes) {
  if (!out_bytes || device_id < 0) {
    onecat::detail::set_last_error("onecat_vmm_granularity: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_bytes = 0;
  if (const OnecatStatus s = need_api("onecat_vmm_granularity"); s != ONECAT_OK) {
    return s;
  }
  int supported = 0;
  if (const OnecatStatus s =
          drv(api().attr(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device_id),
              "onecat_vmm_granularity: attribute");
      s != ONECAT_OK) {
    return s;
  }
  if (!supported) {
    onecat::detail::set_last_error("onecat_vmm_granularity: device %d has no VMM", device_id);
    return ONECAT_ERR_UNSUPPORTED;
  }
  const CUmemAllocationProp p = device_prop(device_id);
  return drv(api().gran(out_bytes, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "onecat_vmm_granularity");
}

OnecatStatus onecat_vmm_reserve(int32_t device_id, size_t nbytes, void** out_va) {
  if (!out_va || nbytes == 0 || device_id < 0) {
    onecat::detail::set_last_error("onecat_vmm_reserve: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_va = nullptr;
  size_t g = 0;
  if (const OnecatStatus s = onecat_vmm_granularity(device_id, &g); s != ONECAT_OK) {
    return s;
  }
  if (nbytes % g != 0) {
    onecat::detail::set_last_error("onecat_vmm_reserve: %zu bytes is not a multiple of %zu", nbytes, g);
    return ONECAT_ERR_INVALID_ARG;
  }
  CUdeviceptr va = 0;
  const OnecatStatus s = drv(api().reserve(&va, nbytes, g, 0, 0), "onecat_vmm_reserve");
  if (s == ONECAT_OK) {
    *out_va = reinterpret_cast<void*>(va);
  }
  return s;
}

void onecat_vmm_unreserve(void* va, size_t nbytes) {
  if (va != nullptr && nbytes != 0 && api().ok) {
    (void)api().addr_free(reinterpret_cast<CUdeviceptr>(va), nbytes);
  }
}

OnecatStatus onecat_vmm_chunk_create(int32_t device_id, size_t nbytes, uint64_t* out_handle) {
  if (!out_handle || nbytes == 0 || device_id < 0) {
    onecat::detail::set_last_error("onecat_vmm_chunk_create: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  *out_handle = 0;
  if (const OnecatStatus s = need_api("onecat_vmm_chunk_create"); s != ONECAT_OK) {
    return s;
  }
  const CUmemAllocationProp p = device_prop(device_id);
  CUmemGenericAllocationHandle h = 0;
  const OnecatStatus s = drv(api().create(&h, nbytes, &p, 0), "onecat_vmm_chunk_create");
  if (s == ONECAT_OK) {
    *out_handle = static_cast<uint64_t>(h);
  }
  return s;
}

void onecat_vmm_chunk_release(uint64_t handle) {
  if (handle != 0 && api().ok) {
    (void)api().release(static_cast<CUmemGenericAllocationHandle>(handle));
  }
}

OnecatStatus onecat_vmm_map(int32_t device_id, void* va, size_t nbytes, uint64_t handle) {
  if (va == nullptr || nbytes == 0 || handle == 0 || device_id < 0) {
    onecat::detail::set_last_error("onecat_vmm_map: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (const OnecatStatus s = need_api("onecat_vmm_map"); s != ONECAT_OK) {
    return s;
  }
  const auto ptr = reinterpret_cast<CUdeviceptr>(va);
  if (const OnecatStatus s =
          drv(api().map(ptr, nbytes, 0, static_cast<CUmemGenericAllocationHandle>(handle), 0),
              "onecat_vmm_map");
      s != ONECAT_OK) {
    return s;
  }
  CUmemAccessDesc acc = {};
  acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  acc.location.id = device_id;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
  const OnecatStatus s = drv(api().access(ptr, nbytes, &acc, 1), "onecat_vmm_map: access");
  if (s != ONECAT_OK) {
    (void)api().unmap(ptr, nbytes);
  }
  return s;
}

OnecatStatus onecat_vmm_unmap(void* va, size_t nbytes) {
  if (va == nullptr || nbytes == 0) {
    onecat::detail::set_last_error("onecat_vmm_unmap: bad argument");
    return ONECAT_ERR_INVALID_ARG;
  }
  if (const OnecatStatus s = need_api("onecat_vmm_unmap"); s != ONECAT_OK) {
    return s;
  }
  return drv(api().unmap(reinterpret_cast<CUdeviceptr>(va), nbytes), "onecat_vmm_unmap");
}

}  // extern "C"
