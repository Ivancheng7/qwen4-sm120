cmake_minimum_required(VERSION 3.28)

# Enforce Blackwell consumer sm_120a architecture
set(CMAKE_CUDA_ARCHITECTURES "120a" CACHE STRING "CUDA architecture (sm_120a)")

project(qwen4_sm120 LANGUAGES CXX CUDA)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Note: nvcc 12.8.93 (cudafe++) + g++-14.3 hits an EDG ICE on libstdc++'s C++20
# stl_construct.h:88 when STL headers like <vector> are parsed under -std=c++20.
# Keep host CXX at C++20 and CUDA .cu compilation at C++17 (full sm_120a support).
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

option(QWEN4_BUILD_CUBLAS_JUDGES "Build optional cuBLASLt referee benchmarks in bench/" ON)

find_package(CUDAToolkit REQUIRED)
# Keep THREADS_PREFER_PTHREAD_FLAG OFF so nvcc never receives raw -pthread
set(THREADS_PREFER_PTHREAD_FLAG OFF)
find_package(Threads REQUIRED)

# Optional cuBLASLt discovery (ONLY for bench/ referees; NEVER linked into core library or inference binaries)
find_library(CUBLASLT_LIB
    NAMES cublasLt
    HINTS ${CUDAToolkit_LIBRARY_DIR}
)

# Common CUDA compilation flags: O3, lineinfo for ncu/nsys, ptxas -v resource report
set(QWEN4_CUDA_FLAGS
    -O3
    -lineinfo
    --ptxas-options=-v
    -Xcompiler=-Wall,-Wextra
)

# ---------------------------------------------------------------------------
# Core zero-cuBLAS kernel library: ONLY links CUDA::cudart + Threads::Threads
# ---------------------------------------------------------------------------
add_library(qwen4_sm120 STATIC
    # Stage 1-5 foundational kernels
    kernels/gemv_bf16_v0_naive.cu
    kernels/gemv_bf16_v1_coalesced.cu
    kernels/gemv_bf16_v2_vec128.cu
    kernels/gemv_bf16_v3_shuffle.cu
    kernels/gemv_bf16_v4_splitk_multirow.cu
    kernels/gemv_lowbit_v5.cu
    kernels/gemm_bf16.cu
    kernels/gemm_lowbit.cu
    kernels/gdn_kernels.cu
    kernels/qsa_kernels.cu
    kernels/fusion_kernels.cu
    kernels/moe_grouped.cu
    kernels/qwen4_engine.cu
    kernels/engram_async_opt.cu
    # Flagship white-box sm_120a kernels (NVFP4 TMA, GDN 8K, FP8 QMMA.SF, DP4A Turbo, MTP, E8P v2, GGUF Real OPT)
    kernels/gemm_nvfp4_wb.cu
    kernels/gdn_prefill_wb.cu
    kernels/q4sm120_hadamard_kernels.cu
    kernels/q4sm120_prefill_fp8.cu
    kernels/q4sm120_decode_turbo.cu
    kernels/q4sm120_mtp.cu
    kernels/q4sm120_e8p_v2.cu
    kernels/mtp_verify.cu
    kernels/qwen4_real_kernels.cu
    kernels/qwen4_real_decode_opt.cu
    kernels/qwen4_real_prefill_opt.cu
    # Deterministic GPU Sampler, Tiered Paged KV, and QSA Indexer
    kernels/q4sm120_sampler.cu
    kernels/q4sm120_paged_kv.cu
    kernels/q4sm120_qsa_indexer.cu
)

set_target_properties(qwen4_sm120 PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(qwen4_sm120
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)

target_compile_options(qwen4_sm120
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${QWEN4_CUDA_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

target_link_libraries(qwen4_sm120
    PUBLIC
        CUDA::cudart
        Threads::Threads
)

# Helper: pure zero-cuBLAS executable (links ONLY qwen4_sm120 + CUDA::cudart + Threads::Threads)
function(qwen4_add_pure_exe TARGET_NAME SOURCE_FILE)
    add_executable(${TARGET_NAME} ${SOURCE_FILE})
    target_include_directories(${TARGET_NAME}
        PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}/bench
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
    )
    target_compile_options(${TARGET_NAME}
        PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:${QWEN4_CUDA_FLAGS}>
            $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
    )
    target_link_libraries(${TARGET_NAME}
        PRIVATE
            qwen4_sm120
            CUDA::cudart
            Threads::Threads
    )
endfunction()

# ---------------------------------------------------------------------------
# Shared C ABI Library for C/C++/Python ctypes bindings (libcudart + pthread ONLY)
# ---------------------------------------------------------------------------
add_library(qwen4_sm120_capi SHARED
    kernels/q4sm120_capi.cu
)
target_compile_definitions(qwen4_sm120_capi PRIVATE Q4SM120_BUILD_SHARED)
target_include_directories(qwen4_sm120_capi
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels
)
target_compile_options(qwen4_sm120_capi
    PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:${QWEN4_CUDA_FLAGS}>
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)
target_link_libraries(qwen4_sm120_capi
    PRIVATE
        qwen4_sm120
        CUDA::cudart
        Threads::Threads
)

# ---------------------------------------------------------------------------
# Flagship Zero-cuBLAS Inference Binaries (libcudart + pthread ONLY)
# ---------------------------------------------------------------------------
qwen4_add_pure_exe(run_q4sm120_final   bench/run_q4sm120_final.cu)
qwen4_add_pure_exe(run_qwen4_real_opt  bench/run_qwen4_real_opt.cu)

# ---------------------------------------------------------------------------
# Flagship Zero-cuBLAS Kernel Benchmarks & Verifiers (libcudart + pthread ONLY)
# ---------------------------------------------------------------------------
qwen4_add_pure_exe(bench_q4sm120_prefill_fp8  bench/bench_q4sm120_prefill_fp8.cu)
qwen4_add_pure_exe(bench_q4sm120_decode_turbo bench/bench_q4sm120_decode_turbo.cu)
qwen4_add_pure_exe(bench_q4sm120_e8p_v2       bench/bench_q4sm120_e8p_v2.cu)
qwen4_add_pure_exe(bench_cpu_suffix_drafter   bench/bench_cpu_suffix_drafter.cu)
qwen4_add_pure_exe(verify_q4sm120_cuda        verify/verify_q4sm120_cuda.cu)
qwen4_add_pure_exe(test_longctx_modules       verify/test_longctx_modules.cu)

# ---------------------------------------------------------------------------
# Optional cuBLASLt Referee Benchmarks (STRICTLY isolated to bench/ judges)
# ---------------------------------------------------------------------------
if(QWEN4_BUILD_CUBLAS_JUDGES AND CUBLASLT_LIB)
    function(qwen4_add_bench TARGET_NAME SOURCE_FILE)
        add_executable(${TARGET_NAME} ${SOURCE_FILE})
        target_include_directories(${TARGET_NAME}
            PRIVATE
                ${CMAKE_CURRENT_SOURCE_DIR}/bench
                ${CMAKE_CURRENT_SOURCE_DIR}/kernels
        )
        target_compile_options(${TARGET_NAME}
            PRIVATE
                $<$<COMPILE_LANGUAGE:CUDA>:${QWEN4_CUDA_FLAGS}>
                $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
        )
        target_link_libraries(${TARGET_NAME}
            PRIVATE
                qwen4_sm120
                CUDA::cudart
                ${CUBLASLT_LIB}
        )
    endfunction()

    # Flagship white-box & MTP referee benchmarks
    qwen4_add_bench(bench_q4sm120_mtp     bench/bench_q4sm120_mtp.cu)
    qwen4_add_bench(bench_nvfp4_wb        bench/bench_nvfp4_wb.cu)
    qwen4_add_bench(bench_gdn_prefill_wb  bench/bench_gdn_prefill_wb.cu)

    # Stage 1-5 referee benchmarks (preserved intact)
    qwen4_add_bench(bench_gemv_v0         bench/bench_gemv_v0.cu)
    qwen4_add_bench(bench_gemv_v1         bench/bench_gemv_v1.cu)
    qwen4_add_bench(bench_gemv_v2         bench/bench_gemv_v2.cu)
    qwen4_add_bench(bench_gemv_v3         bench/bench_gemv_v3.cu)
    qwen4_add_bench(bench_gemv_v4         bench/bench_gemv_v4.cu)
    qwen4_add_bench(bench_gemv_v5         bench/bench_gemv_v5.cu)
    qwen4_add_bench(bench_gemm_bf16       bench/bench_gemm_bf16.cu)
    qwen4_add_bench(bench_gemm_lowbit     bench/bench_gemm_lowbit.cu)
    qwen4_add_bench(bench_gdn             bench/bench_gdn.cu)
    qwen4_add_bench(bench_qsa             bench/bench_qsa.cu)
    qwen4_add_bench(bench_fusion          bench/bench_fusion.cu)
    qwen4_add_bench(bench_moe_system      bench/bench_moe_system.cu)
else()
    message(STATUS "Skipping optional cuBLASLt referee benchmarks (QWEN4_BUILD_CUBLAS_JUDGES=${QWEN4_BUILD_CUBLAS_JUDGES}, CUBLASLT_LIB=${CUBLASLT_LIB})")
endif()
