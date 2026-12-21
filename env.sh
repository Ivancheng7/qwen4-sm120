#!/usr/bin/env bash
# Portable environment configuration for qwen4-sm120 (Blackwell sm_120a, CUDA 12.8+)

_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export QWEN4_ROOT="${QWEN4_ROOT:-${_ENV_DIR}}"
export QWEN4_MODEL_DIR="${QWEN4_MODEL_DIR:-${QWEN4_ROOT}/models}"
export QWEN4_BENCH_DIR="${QWEN4_BENCH_DIR:-$(cd "${QWEN4_ROOT}/.." && pwd)/qwen4-sm120-bench}"

# CUDA 12.8.93 (sm_120a)
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export CUDA_PATH="$CUDA_HOME"
export CUDAToolkit_ROOT="$CUDA_HOME"

# Host compiler: nvcc 12.8 requires g++-14 on Ubuntu 26.04 (system g++ 15.x unsupported)
export CC="${CC:-/usr/bin/gcc-14}"
export CXX="${CXX:-/usr/bin/g++-14}"
export CUDAHOSTCXX="${CUDAHOSTCXX:-/usr/bin/g++-14}"
export CMAKE_CUDA_HOST_COMPILER="${CMAKE_CUDA_HOST_COMPILER:-/usr/bin/g++-14}"
export CMAKE_CUDA_ARCHITECTURES="${CMAKE_CUDA_ARCHITECTURES:-120a}"

# Keep build parallelism light on 15-16 GiB RAM systems
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-2}"
export MAX_JOBS="${MAX_JOBS:-2}"

# Preserve /usr/lib/wsl/lib when running under WSL2
export PATH="$CUDA_HOME/bin:${HOME}/.local/bin:/usr/local/bin:$PATH"
if [[ -d /usr/lib/wsl/lib ]]; then
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64:/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
    export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
