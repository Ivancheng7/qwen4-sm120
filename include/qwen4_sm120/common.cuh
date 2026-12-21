#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdio>

namespace qwen4 {

// Thread-local last CUDA error recorded by non-fatal library error checks (zero std::exit in lib).
inline cudaError_t& last_cuda_error_slot() {
    thread_local cudaError_t err = cudaSuccess;
    return err;
}

inline void set_last_cuda_error(cudaError_t err) {
    last_cuda_error_slot() = err;
}

inline cudaError_t get_last_cuda_error(bool clear = false) {
    cudaError_t err = last_cuda_error_slot();
    if (clear) last_cuda_error_slot() = cudaSuccess;
    return err;
}

inline void clear_last_cuda_error() {
    last_cuda_error_slot() = cudaSuccess;
}

inline cudaError_t take_last_cuda_error() {
    return get_last_cuda_error(/*clear=*/true);
}

// Host helper to precompute -ln(rope_theta) / (rotary_dim / 2) in FP64.
inline double rope_neg_log_theta_step(double rope_theta, int rotary_dim) {
    const double half_rot = static_cast<double>(rotary_dim > 1 ? (rotary_dim >> 1) : 1);
    return -std::log(rope_theta) / half_rot;
}

#ifdef __CUDACC__
// Long-context accurate RoPE sin/cos (FP64 frequency + FP64 Cody-Waite range reduction mod 2*pi
// into [-pi, pi], followed by hardware MUFU __sincosf; 0 B stack frame, 0 spill, accurate up to 1M pos).
__device__ __forceinline__ void rope_sincos_accurate(int pos, double freq, float* s_out, float* c_out) {
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi    = 6.28318530717958647692;
    const double ang_d         = static_cast<double>(pos) * freq;
    const float  ang_r         = static_cast<float>(ang_d - rint(ang_d * kInvTwoPi) * kTwoPi);
    __sincosf(ang_r, s_out, c_out);
}

// Overload preserved for callers that supply a precomputed FP32 frequency.
__device__ __forceinline__ void rope_sincos_accurate(int pos, float freq, float* s_out, float* c_out) {
    rope_sincos_accurate(pos, static_cast<double>(freq), s_out, c_out);
}

// Compute FP64 inverse frequency and sin/cos from a host-precomputed step = -ln(rope_theta) / (rotary_dim/2).
__device__ __forceinline__ void rope_sincos_step_f64(
    int pos,
    int pair_idx,
    double neg_log_theta_step,
    float* s_out,
    float* c_out) {
    const double freq = (pair_idx == 0) ? 1.0 : exp(static_cast<double>(pair_idx) * neg_log_theta_step);
    rope_sincos_accurate(pos, freq, s_out, c_out);
}

// Self-contained FP64 RoPE sin/cos directly from (pos, pair_idx, rotary_dim, rope_theta).
// Safe up to 1M+ positions with rope_theta = 1e7 (phase error < 1e-9 rad vs ~0.06 rad with powf).
__device__ __forceinline__ void rope_sincos_theta_f64(
    int pos,
    int pair_idx,
    int rotary_dim,
    double rope_theta,
    float* s_out,
    float* c_out) {
    const double half_rot = static_cast<double>(rotary_dim >> 1);
    const double neg_step = -log(rope_theta) / half_rot;
    rope_sincos_step_f64(pos, pair_idx, neg_step, s_out, c_out);
}
#endif

}  // namespace qwen4

// Library-safe CUDA error checking macros (ZERO cuBLAS/cuDNN/CUTLASS includes, ZERO std::exit in core lib)
#define CUDA_RETURN_IF_ERROR(call)                                            \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %s (%d)\n",       \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__), static_cast<int>(err__)); \
            ::qwen4::set_last_cuda_error(err__);                              \
            return err__;                                                     \
        }                                                                     \
    } while (0)

#define CUDA_TRY_CLEANUP(call, cleanup_expr)                                  \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %s (%d)\n",       \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__), static_cast<int>(err__)); \
            ::qwen4::set_last_cuda_error(err__);                              \
            cleanup_expr;                                                     \
            return err__;                                                     \
        }                                                                     \
    } while (0)

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %s (%d)\n",       \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__), static_cast<int>(err__)); \
            ::qwen4::set_last_cuda_error(err__);                              \
        }                                                                     \
    } while (0)

namespace qwen4 {

constexpr int div_up(int a, int b) {
    return (a + b - 1) / b;
}

namespace hw {

// Reference hardware ceilings for RTX 5060 Ti 16 GB (used for MBU/MFU reporting in benchmarks).
// Runtime code must query actual GPU attributes via query_device_info() / query_sm_count() / query_l2_bytes().
constexpr const char* kGpuName = "RTX 5060 Ti 16 GB (sm_120)";
constexpr int kSmCount = 36;
constexpr std::size_t kL2Bytes = 32ULL * 1024ULL * 1024ULL;  // 32 MiB L2 reference
constexpr double kBwTheoreticalGbs = 448.0;                  // 128-bit GDDR7 @ 28 Gbps
constexpr double kBwD2dMeasuredGbs = 382.94;                 // float4 D2D measured ceiling
constexpr double kBwMemcpyMeasuredGbs = 387.88;              // cudaMemcpyAsync ceiling
constexpr double kTflopsBf16CublasLt = 48.97;                // 4096^3 cuBLASLt BF16
constexpr double kTflopsFp8Quack = 168.84;                   // 4096^3 QuACK 2x FP8
constexpr double kTflopsNvfp4CublasLt = 352.75;              // 4096^3 cuBLASLt NVFP4

constexpr int kMaxCachedDevices = 64;

struct DeviceInfo {
    int device_id = 0;
    int sm_count = 0;
    int cc_major = 0;
    int cc_minor = 0;
    std::size_t l2_bytes = 0;
    std::size_t total_global_mem = 0;
    std::size_t max_optin_smem_bytes = 0;
    std::size_t recommended_l2_flush_bytes = 0;
};

inline std::size_t compute_l2_flush_bytes(std::size_t l2_bytes) {
    constexpr std::size_t kMinColdFlushBytes = 64ULL * 1024ULL * 1024ULL;  // >= 64 MiB floor
    const std::size_t three_x_l2 = (l2_bytes > 0) ? (l2_bytes * 3ULL) : kMinColdFlushBytes;
    return std::max(kMinColdFlushBytes, three_x_l2);
}

inline cudaError_t query_sm_count(int* out_sm_count, int device = -1) {
    if (!out_sm_count) {
        set_last_cuda_error(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }
    int dev = device;
    if (dev < 0) {
        CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev));
    }
    static std::atomic<int> cache[kMaxCachedDevices];
    if (dev >= 0 && dev < kMaxCachedDevices) {
        const int cached = cache[dev].load(std::memory_order_acquire);
        if (cached > 0) {
            *out_sm_count = cached;
            return cudaSuccess;
        }
    }
    int sm_count = 0;
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
    if (dev >= 0 && dev < kMaxCachedDevices && sm_count > 0) {
        cache[dev].store(sm_count, std::memory_order_release);
    }
    *out_sm_count = sm_count;
    return cudaSuccess;
}

inline cudaError_t query_l2_bytes(std::size_t* out_l2_bytes, int device = -1) {
    if (!out_l2_bytes) {
        set_last_cuda_error(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }
    int dev = device;
    if (dev < 0) {
        CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev));
    }
    static std::atomic<std::size_t> cache[kMaxCachedDevices];
    if (dev >= 0 && dev < kMaxCachedDevices) {
        const std::size_t cached = cache[dev].load(std::memory_order_acquire);
        if (cached > 0) {
            *out_l2_bytes = cached;
            return cudaSuccess;
        }
    }
    int l2_int = 0;
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&l2_int, cudaDevAttrL2CacheSize, dev));
    const std::size_t l2_bytes = (l2_int > 0) ? static_cast<std::size_t>(l2_int) : kL2Bytes;
    if (dev >= 0 && dev < kMaxCachedDevices) {
        cache[dev].store(l2_bytes, std::memory_order_release);
    }
    *out_l2_bytes = l2_bytes;
    return cudaSuccess;
}

inline cudaError_t query_device_info(DeviceInfo* out, int device = -1) {
    if (!out) {
        set_last_cuda_error(cudaErrorInvalidValue);
        return cudaErrorInvalidValue;
    }
    DeviceInfo info{};
    int dev = device;
    if (dev < 0) {
        CUDA_RETURN_IF_ERROR(cudaGetDevice(&dev));
    }
    info.device_id = dev;
    CUDA_RETURN_IF_ERROR(query_sm_count(&info.sm_count, dev));
    CUDA_RETURN_IF_ERROR(query_l2_bytes(&info.l2_bytes, dev));
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&info.cc_major, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&info.cc_minor, cudaDevAttrComputeCapabilityMinor, dev));
    int optin_smem = 0;
    CUDA_RETURN_IF_ERROR(cudaDeviceGetAttribute(&optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
    info.max_optin_smem_bytes = (optin_smem > 0) ? static_cast<std::size_t>(optin_smem) : 0ULL;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        info.total_global_mem = total_b;
    }
    info.recommended_l2_flush_bytes = compute_l2_flush_bytes(info.l2_bytes);
    *out = info;
    return cudaSuccess;
}

}  // namespace hw

}  // namespace qwen4
