# SPDX-License-Identifier: Apache-2.0
# 1CatRT 2.0.0 — Pure C++20 / CUDA 12.8 SM70 Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Volta SM70 AOT target before project() initializes CUDA language flags.
set(CMAKE_CUDA_ARCHITECTURES 70 CACHE STRING "Target CUDA architectures (SM70 Volta)" FORCE)

project(onecat_sm70 VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

# Opt-in: also build sass-exempt/lib1cat_sm70.so, a copy with barrier `exempt` marks in its SASS control
# codes (docs/design/sm70-sass-exempt.md). The normal library stays unpatched, but is built without PTX and
# without compression, so that the copy holds nothing the driver could compile instead of the patched code.
option(ONECAT_SASS_EXEMPT "Experiment, do not ship: build a second lib1cat_sm70.so with SASS exempt marks" OFF)
set(ONECAT_LIB_ARCH "70")
set(ONECAT_LIB_CUDA_FLAGS "")
if(ONECAT_SASS_EXEMPT)
  set(ONECAT_LIB_ARCH "70-real")
  set(ONECAT_LIB_CUDA_FLAGS "-no-compress")
  find_program(ONECAT_SASS_BIN NAMES onecat-sass
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/../../crates/target/release"
    DOC "onecat-sass patcher (cargo build --release -p onecat-sass)")
  if(NOT ONECAT_SASS_BIN)
    message(FATAL_ERROR "ONECAT_SASS_EXEMPT needs onecat-sass: cargo build --manifest-path crates/Cargo.toml --release -p onecat-sass")
  endif()
endif()

# L0 Runtime sources
set(ONECAT_RUNTIME_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/error.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abi_layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/device_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sm_partition.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vram_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vmm.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pinned_ring.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/graph_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abort_coordinator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_trace.cpp"
)

# L1 Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cpp"
)

# L2 Capability-family AOT SM70 kernel sources
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

add_library(1cat_sm70 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_KERNEL_SRCS}
)

set_target_properties(1cat_sm70 PROPERTIES
  OUTPUT_NAME "1cat_sm70"
  CUDA_ARCHITECTURES "${ONECAT_LIB_ARCH}"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(1cat_sm70
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(1cat_sm70 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 ${ONECAT_LIB_CUDA_FLAGS} -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(1cat_sm70 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "70"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      1cat_sm70
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

# Manual 4-GPU pair-first TP4 all_gather / all_to_all harness (not a CTest:
# needs four PCIe-switch V100s, the lab GPU lock and the GATE 3 watcher).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_gather.cu")
  add_executable(bench_hier_gather "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_gather.cu")
  target_include_directories(bench_hier_gather PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_hier_gather PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(bench_hier_gather PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_hier_gather PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual 4-GPU pair-first DCP O+LSE exchange harness (rungs P1-P3; not a CTest: needs four
# PCIe-switch V100s, the lab GPU lock and the GATE 3 watcher).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_pf.cu")
  add_executable(bench_hier_pf "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_pf.cu")
  target_include_directories(bench_hier_pf PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_hier_pf PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(bench_hier_pf PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_hier_pf PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual 4-GPU hierarchical TP4 AllReduce harness (not a CTest: needs four
# PCIe-switch V100s, the lab GPU lock and AER watch; see its header).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_tp4.cu")
  add_executable(bench_hier_tp4 "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_hier_tp4.cu")
  target_include_directories(bench_hier_tp4 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_hier_tp4 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(bench_hier_tp4 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_hier_tp4 PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_hier_gather_plan "tests/test_hier_gather_plan")
onecat_add_test_if_exists(test_exl3_moe "tests/test_exl3_moe")
onecat_add_test_if_exists(test_exl3_decode2 "tests/test_exl3_decode2")
onecat_add_test_if_exists(test_prefill_comm_plan "tests/test_prefill_comm_plan")
onecat_add_test_if_exists(test_exl3_layout "tests/test_exl3_layout")
onecat_add_test_if_exists(test_row_owned_plan "tests/test_row_owned_plan")

# Manual 4-GPU prefill bulk comm harness (not a CTest: needs four PCIe-switch V100s,
# the lab GPU lock and the GATE 3 watcher; see lab-notes optb/prefill-comm).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_prefill_comm.cu")
  add_executable(bench_prefill_comm "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_prefill_comm.cu")
  target_include_directories(bench_prefill_comm PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(bench_prefill_comm PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(bench_prefill_comm PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(bench_prefill_comm PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()
onecat_add_test_if_exists(test_hier_tp4_cap "tests/test_hier_tp4_cap")
onecat_add_test_if_exists(test_hier_multirow_plan "tests/test_hier_multirow_plan")
onecat_add_test_if_exists(test_hier_pf_plan "tests/test_hier_pf_plan")
onecat_add_test_if_exists(test_fp16_rows_route "tests/test_fp16_rows_route")

# Manual single-GPU row-count identity + timing test of the FP16 GEMMs of a DeepSeek-V4.1 decode step
# (not a CTest: GPU, lab lock + pre-flight; lab-notes optb/w20-spec/rollback/ROWS.md).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fp16_rows_bits.cu")
  add_executable(test_fp16_rows_bits "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_fp16_rows_bits.cu")
  target_include_directories(test_fp16_rows_bits PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(test_fp16_rows_bits PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(test_fp16_rows_bits PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_fp16_rows_bits PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual single-GPU bit test of ONECAT_DSV41_KV_FP4_EMUL (not a CTest: GPU, lab lock + pre-flight): the library
# kernel, row and ring mode, against the host build of dsv41_kv_quant_emul.cuh. The host side alone is checked
# against W10's oracle off the lab (lab-notes optb/kv-fp4/kvq_check.py, g++ -DKVQ_HOST_ONLY).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kv_quant_emul.cu")
  add_executable(test_kv_quant_emul "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_kv_quant_emul.cu")
  target_include_directories(test_kv_quant_emul PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/attention")
  target_compile_options(test_kv_quant_emul PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(test_kv_quant_emul PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_kv_quant_emul PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual programs of ONECAT_DSV41_ROW_OWNED (not CTests: GPU, lab lock + pre-flight). test_row_owned_bits: one GPU,
# mHC update of all rows against four calls of 128 packed rows. bench_row_owned, test_row_owned_chain: four GPUs over host memory,
# the transports alone and between the flat collectives.
foreach(row_owned_prog test_row_owned_bits bench_row_owned test_row_owned_chain)
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/${row_owned_prog}.cu")
    continue()
  endif()
  add_executable(${row_owned_prog} "${CMAKE_CURRENT_SOURCE_DIR}/tests/${row_owned_prog}.cu")
  target_include_directories(${row_owned_prog} PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(${row_owned_prog} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(${row_owned_prog} PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(${row_owned_prog} PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endforeach()

# Manual single-GPU lever-3 kernel test (auditor L3-2; not a CTest: it uses a GPU and runs only
# under the lab GPU lock with the pre-flight; see lab-notes optb/prefill-comm/LEVER3-RUNLIST.md).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mla_dcp_localkv.cu")
  add_executable(test_mla_dcp_localkv "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mla_dcp_localkv.cu")
  target_include_directories(test_mla_dcp_localkv PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(test_mla_dcp_localkv PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(test_mla_dcp_localkv PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_mla_dcp_localkv PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual single-GPU W18 no-DCP attention accuracy/timing test (not a CTest: GPU, lab lock + pre-flight;
# see lab-notes optb/w18-nodcp/PROPOSAL.md step G1).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mla_nodcp.cu")
  add_executable(test_mla_nodcp "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_mla_nodcp.cu")
  target_include_directories(test_mla_nodcp PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(test_mla_nodcp PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(test_mla_nodcp PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_mla_nodcp PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# Manual single-GPU W18 test of ONECAT_DSV41_WORKSPACE_MIB=96 on the indexer above 87K tokens (not a CTest: GPU,
# lab lock + pre-flight; see lab-notes optb/w18-nodcp/ws96/ws96-unit.sh).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_idx_ws96.cu")
  add_executable(test_idx_ws96 "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_idx_ws96.cu")
  target_include_directories(test_idx_ws96 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_compile_options(test_idx_ws96 PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>)
  set_target_properties(test_idx_ws96 PROPERTIES CUDA_ARCHITECTURES "70" BUILD_RPATH "\$ORIGIN")
  target_link_libraries(test_idx_ws96 PRIVATE 1cat_sm70 CUDA::cudart pthread m)
endif()

# ---- Opt-in SASS exempt artifact, its hardware probe and its benchmark (manual, one GPU, lab lock) ----
if(ONECAT_SASS_EXEMPT)
  set(_sass_dir "${CMAKE_CURRENT_BINARY_DIR}/sass-exempt")
  set(_sass_exempt "${ONECAT_SASS_BIN}" exempt --ptxas "${CUDAToolkit_BIN_DIR}/ptxas")
  file(MAKE_DIRECTORY "${_sass_dir}")

  add_custom_command(OUTPUT "${_sass_dir}/lib1cat_sm70.so"
    COMMAND ${_sass_exempt} "$<TARGET_FILE:1cat_sm70>" "${_sass_dir}/lib1cat_sm70.so"
            --json "${_sass_dir}/exempt.json"
    COMMAND "${ONECAT_SASS_BIN}" diff "$<TARGET_FILE:1cat_sm70>" "${_sass_dir}/lib1cat_sm70.so"
    DEPENDS 1cat_sm70 "${ONECAT_SASS_BIN}"
    COMMENT "Marking sm_70 SASS (exempt)" VERBATIM)

  # Four arms of one executable: as built, marked, and both again with BAR.SYNC made deferred.
  add_executable(probe_sass_exempt "${CMAKE_CURRENT_SOURCE_DIR}/tests/probe_sass_exempt.cu")
  set_target_properties(probe_sass_exempt PROPERTIES CUDA_ARCHITECTURES "70-real")
  target_compile_options(probe_sass_exempt PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -no-compress -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  target_link_libraries(probe_sass_exempt PRIVATE CUDA::cudart)
  set(_probe "${_sass_dir}/probe")
  add_custom_command(OUTPUT "${_probe}-defer-exempt"
    COMMAND ${_sass_exempt} --barriers all "$<TARGET_FILE:probe_sass_exempt>" "${_probe}-plain-exempt"
    COMMAND "${ONECAT_SASS_BIN}" defer-probe "$<TARGET_FILE:probe_sass_exempt>" "${_probe}-defer"
    COMMAND ${_sass_exempt} "${_probe}-defer" "${_probe}-defer-exempt"
    DEPENDS probe_sass_exempt "${ONECAT_SASS_BIN}"
    COMMENT "Marking the SASS probe" VERBATIM)
  add_custom_target(sass_exempt ALL DEPENDS "${_sass_dir}/lib1cat_sm70.so" "${_probe}-defer-exempt")

  add_executable(bench_sass_exempt "${CMAKE_CURRENT_SOURCE_DIR}/tests/bench_sass_exempt.cu")
  target_include_directories(bench_sass_exempt PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
  target_compile_options(bench_sass_exempt PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets --expt-relaxed-constexpr>)
  target_link_libraries(bench_sass_exempt PRIVATE 1cat_sm70 CUDA::cudart)
  add_library(d2h_hash_preload MODULE "${CMAKE_CURRENT_SOURCE_DIR}/tests/d2h_hash_preload.cpp")
  target_link_libraries(d2h_hash_preload PRIVATE CUDA::cudart dl)
endif()

# ---- Build-Time Hygiene & SM70 Silicon Audit Target ----
get_filename_component(ONECAT_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(ONECAT_BIN
  NAMES onecat
  HINTS
    "${ONECAT_REPO_ROOT}/crates/target/release"
    "${ONECAT_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary"
)
if(NOT ONECAT_BIN)
  set(ONECAT_BIN "onecat" CACHE FILEPATH "Path to compiled 1CatRT 2.0.0 pure-Rust onecat binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${ONECAT_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${ONECAT_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:1cat_sm70>:$ENV{LD_LIBRARY_PATH}"
          "${ONECAT_BIN}" audit-ptx "$<TARGET_FILE:1cat_sm70>" --strict
  DEPENDS 1cat_sm70
  WORKING_DIRECTORY "${ONECAT_REPO_ROOT}"
  COMMENT "Running 1Cat v2 source/ELF hygiene gate & SM70 PTX/SASS zero-spill audit"
  VERBATIM
)
