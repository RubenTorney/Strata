# Opt-in DeepSeek-V4.1 engine path (strata-dsv41, zero ggml when STRATA_OWN_CPU_QUANT=ON and STRATA_BUILD_TESTS=OFF).
# Included from engine/CMakeLists.txt only when STRATA_BUILD_DSV41=ON and NOT STRATA_HIP_GFX906.

add_library(strata_dsv41_kernels STATIC
    src/dsv41/vendor/exl3.cu
    src/dsv41/vendor/sampler.cu
    src/dsv41/vendor/moe_win.cu
    src/dsv41/vendor/exl3_cpu.cpp
    src/dsv41/vendor/draft_policy.cpp)
if(NOT STRATA_ENABLE_HIP)   # pre-sm_80 NVIDIA decode kernels exl3.cu dispatches to
  target_sources(strata_dsv41_kernels PRIVATE src/dsv41/vendor/exl3_legacy.cu)
endif()
target_include_directories(strata_dsv41_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
target_link_libraries(strata_dsv41_kernels PUBLIC ${_strata_gpu_runtime_target})

add_library(strata_dsv41_iqv STATIC
    src/dsv41/cpu/iq2v_rows.cpp
    src/dsv41/cpu/iq3v_rows.cpp)
target_include_directories(strata_dsv41_iqv PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
if(MSVC)
  target_sources(strata_dsv41_iqv PRIVATE src/dsv41/cpu/iq2v_rows_z.cpp src/dsv41/cpu/iq3v_rows_z.cpp)
  set_source_files_properties(src/dsv41/cpu/iq2v_rows.cpp src/dsv41/cpu/iq3v_rows.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX2;/fp:strict" COMPILE_DEFINITIONS "STRATA_IQV_SPLIT=1")
  set_source_files_properties(src/dsv41/cpu/iq2v_rows_z.cpp src/dsv41/cpu/iq3v_rows_z.cpp
      PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/fp:strict")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set_source_files_properties(src/dsv41/cpu/iq2v_rows.cpp src/dsv41/cpu/iq3v_rows.cpp
      PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()

add_executable(strata-dsv41
    src/dsv41/ds4_main.cpp
    src/dsv41/ds4_model.cu
    src/dsv41/ds4_kernels.cu
    src/dsv41/ds4_vision.cu
    src/dsv41/ds4_gguf.cu
    src/dsv41/ds4_gguf_cpu.cpp
    src/dsv41/ds4_iq.cu
    src/dsv41/ds4_iq_cpu.cpp
    src/dsv41/ds4_lane_parity.cpp
    src/dsv41/ds4_lt.cu
    src/dsv41/ds4_host_ar.cpp
    src/dsv41/ds4_part_net.cpp
    src/dsv41/ds4_gg_cpu.cpp
    src/dsv41/ds4_packinfo.cpp
    src/platform/io_priority.cpp)
if(MSVC)
  set_source_files_properties(src/dsv41/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
  set_source_files_properties(src/dsv41/ds4_lane_parity.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
strata_utf8_manifest(strata-dsv41)

# Commit ID readable via --version (set -DSTRATA_BUILD_ID=... for trees without .git)
if(NOT STRATA_BUILD_ID AND EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID)
  file(STRINGS ${CMAKE_CURRENT_SOURCE_DIR}/BUILD_ID STRATA_BUILD_ID LIMIT_COUNT 1)
endif()
if(NOT STRATA_BUILD_ID)
  execute_process(COMMAND git -C ${CMAKE_CURRENT_SOURCE_DIR} rev-parse --short=9 HEAD
                  OUTPUT_VARIABLE STRATA_BUILD_ID OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
endif()
if(NOT STRATA_BUILD_ID)
  set(STRATA_BUILD_ID unknown)
endif()
set_source_files_properties(src/dsv41/ds4_main.cpp PROPERTIES COMPILE_DEFINITIONS "DS4_BUILD_ID=\"${STRATA_BUILD_ID}\";STRATA_RELEASE=\"${PROJECT_VERSION}\"")

target_include_directories(strata-dsv41 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${_strata_gpu_include_directories}
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
    ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
if(STRATA_ENABLE_HIP)
  target_link_libraries(strata-dsv41 PRIVATE strata_prefill)
endif()
target_link_libraries(strata-dsv41 PRIVATE
    strata_dsv41_kernels
    strata_dsv41_iqv
    strata_spec
    ${_strata_gpu_runtime_target}
    ${_strata_gpu_blas_target})
find_package(Threads REQUIRED)
target_link_libraries(strata-dsv41 PRIVATE Threads::Threads)
if(WIN32 AND STRATA_ENABLE_HIP)
  target_link_libraries(strata-dsv41 PRIVATE strata_core)
endif()
if(STRATA_NATIVE_EXPERTS)
  target_link_libraries(strata-dsv41 PRIVATE strata_kernels_cpu)
  target_compile_definitions(strata-dsv41 PRIVATE STRATA_DSV41_TQ_CPU=1)
endif()

if(STRATA_ENABLE_HIP)
  set(_ds4_test_lang HIP)
elseif(STRATA_ENABLE_CUDA)
  set(_ds4_test_lang CUDA)
else()
  set(_ds4_test_lang CXX)
endif()

# Zero-ggml microbenchmarks & unit tests
if(STRATA_NATIVE_EXPERTS)
  add_executable(ds4_lane_bench EXCLUDE_FROM_ALL
      tests/dsv41/ds4_lane_bench.cpp
      src/dsv41/ds4_gguf_cpu.cpp
      src/dsv41/ds4_iq_cpu.cpp
      src/dsv41/ds4_gg_cpu.cpp)
  target_include_directories(ds4_lane_bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
  target_link_libraries(ds4_lane_bench PRIVATE strata_dsv41_kernels strata_dsv41_iqv strata_kernels_cpu Threads::Threads)
  target_compile_definitions(ds4_lane_bench PRIVATE STRATA_DSV41_TQ_CPU=1)

  set_source_files_properties(tests/dsv41/dq_dense_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
  add_executable(ds4_dq_test EXCLUDE_FROM_ALL
      tests/dsv41/dq_dense_test.cpp
      src/dsv41/ds4_kernels.cu
      src/dsv41/ds4_host_ar.cpp
      src/dsv41/ds4_iq.cu
      src/dsv41/ds4_gguf.cu)
  target_include_directories(ds4_dq_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
      ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
  if(STRATA_ENABLE_HIP)
    target_link_libraries(ds4_dq_test PRIVATE strata_prefill)
  endif()
  target_link_libraries(ds4_dq_test PRIVATE ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target} Threads::Threads)
  target_compile_definitions(ds4_dq_test PRIVATE DQ_TEST_GGUF=1 DQ_TEST_GEMM=1)
  if(STRATA_ENABLE_HIP)
    target_compile_options(ds4_dq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
  endif()

  # Host-only logic unit tests (zero GPU, zero ggml)
  foreach(_ut slot marks ring_link evt experts_rule path_policy pick_rule)
    add_executable(ds4_${_ut}_test EXCLUDE_FROM_ALL tests/dsv41/${_ut}_test.cpp)
    target_include_directories(ds4_${_ut}_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41)
    target_compile_features(ds4_${_ut}_test PRIVATE cxx_std_17)
  endforeach()
  target_link_libraries(ds4_evt_test PRIVATE Threads::Threads)
endif()


add_executable(ds4_mixed_mx_test EXCLUDE_FROM_ALL
    tests/dsv41/mixed_mx_test.cu
    src/dsv41/ds4_kernels.cu
    src/dsv41/ds4_host_ar.cpp
    src/dsv41/ds4_gguf.cu
    src/dsv41/ds4_gguf_cpu.cpp
    src/dsv41/ds4_iq.cu
    src/dsv41/ds4_iq_cpu.cpp
    src/dsv41/ds4_gg_cpu.cpp)
target_include_directories(ds4_mixed_mx_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${_strata_gpu_include_directories}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
if(STRATA_ENABLE_HIP)
  target_link_libraries(ds4_mixed_mx_test PRIVATE strata_prefill)
endif()
target_link_libraries(ds4_mixed_mx_test PRIVATE strata_dsv41_kernels strata_dsv41_iqv strata_kernels_cpu ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target} Threads::Threads)
target_compile_definitions(ds4_mixed_mx_test PRIVATE STRATA_DSV41_TQ_CPU=1)


add_executable(ds4_route_guard_test EXCLUDE_FROM_ALL tests/dsv41/ds4_route_guard_test.cu src/dsv41/ds4_kernels.cu src/dsv41/ds4_host_ar.cpp)
target_include_directories(ds4_route_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_strata_gpu_include_directories})
target_link_libraries(ds4_route_guard_test PRIVATE strata_dsv41_kernels ${_strata_gpu_runtime_target} Threads::Threads)

if(NOT STRATA_ENABLE_HIP)
  add_executable(ds4_sampler_stat EXCLUDE_FROM_ALL src/dsv41/sampler_stat_main.cu)
  target_include_directories(ds4_sampler_stat PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
      ${_strata_gpu_include_directories})
  target_compile_options(ds4_sampler_stat PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:SHELL:-include ds4_launch.h>)
  target_link_libraries(ds4_sampler_stat PRIVATE ${_strata_gpu_runtime_target})
endif()

# Oracle tests that link ggml-cpu / ggml-base (only when configured with STRATA_BUILD_TESTS=ON)
if(TARGET ggml-cpu AND STRATA_NATIVE_EXPERTS)
  add_executable(ds4_gg_bench EXCLUDE_FROM_ALL tests/dsv41/gg_dot_bench.cpp src/dsv41/ds4_gg_cpu.cpp)
  target_include_directories(ds4_gg_bench PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}/src/dsv41
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml)
  target_link_libraries(ds4_gg_bench PRIVATE strata_kernels_cpu Threads::Threads)
  target_compile_definitions(ds4_gg_bench PRIVATE STRATA_DSV41_TQ_CPU=1)

  add_executable(ds4_gguf_test EXCLUDE_FROM_ALL
      tests/dsv41/ds4_gguf_test.cu
      src/dsv41/ds4_gguf.cu
      src/dsv41/ds4_gguf_cpu.cpp
      src/dsv41/ds4_iq.cu
      src/dsv41/ds4_iq_cpu.cpp
      src/dsv41/ds4_kernels.cu
      src/dsv41/ds4_gg_cpu.cpp)
  target_include_directories(ds4_gguf_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
      ${CMAKE_CURRENT_SOURCE_DIR}/src/prefill)
  if(STRATA_ENABLE_HIP)
    target_link_libraries(ds4_gguf_test PRIVATE strata_prefill)
  endif()
  target_link_libraries(ds4_gguf_test PRIVATE strata_dsv41_kernels strata_dsv41_iqv strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
  target_compile_definitions(ds4_gguf_test PRIVATE STRATA_DSV41_TQ_CPU=1)

  set_source_files_properties(tests/dsv41/iq_expert_test.cpp PROPERTIES LANGUAGE ${_ds4_test_lang})
  add_executable(ds4_iq_test EXCLUDE_FROM_ALL
      tests/dsv41/iq_expert_test.cpp
      src/dsv41/ds4_iq.cu
      src/dsv41/ds4_iq_cpu.cpp
      src/dsv41/ds4_gg_cpu.cpp
      src/dsv41/ds4_tq_cpu.cpp)
  target_include_directories(ds4_iq_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${_strata_gpu_include_directories}
      ${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml
      ${CMAKE_CURRENT_SOURCE_DIR}/src/kernels/cpu)
  target_link_libraries(ds4_iq_test PRIVATE strata_dsv41_iqv strata_kernels_cpu ${_strata_gpu_runtime_target} Threads::Threads)
  target_compile_definitions(ds4_iq_test PRIVATE STRATA_DSV41_TQ_CPU=1)
  if(STRATA_ENABLE_HIP)
    target_compile_options(ds4_iq_test PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
  endif()
endif()

if(STRATA_ENABLE_HIP)
  foreach(_t strata_dsv41_kernels strata-dsv41)
    target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:HIP,CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/include/strata/dsv41/hip_extra.h>")
  endforeach()
endif()
