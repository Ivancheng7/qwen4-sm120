// =============================================================================
// verify_q4sm120_cuda.cu — Zero-Trust Layer 2 CUDA Bitwise Twin & WHT Verifier
//
// Strictly `libcudart` ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// Built with:
//   nvcc -std=c++17 -O3 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v \
//        -Iinclude verify/verify_q4sm120_cuda.cu -o build/verify_q4sm120_cuda
//
// Modes:
//   dequant  --q4sm120 <file> --tensor <name> --out-f32 <path>
//            Independently parses Q4sm120FileHeader + Q4sm120TensorEntry via
//            q4sm120_format.h, poisons GPU output with 0xFF, runs exact sm_120a
//            dequant kernel (NVFP4 / HQ2_G32 / HQ3_G32), writes FP32 output.
//
//   wht      --block <32|64> --rows <N> --k <K> --in-f32 <in> --out-f32 <out>
//            Runs warp-level __shfl_xor_sync orthonormal Walsh-Hadamard H_B on
//            every K-block of [N, K], writes FP32 output.
//
//   wht-dot  --block <32|64> --rows <N> --k <K> --x-f32 <x> --wrot-f32 <w> --out-f32 <y>
//            Computes y[n] = dot(WHT_cuda(x), W_rot[n]) in registers via
//            __shfl_xor_sync (zero inverse WHT) to prove cross-language dot
//            invariance: dot(WHT_cuda(x), WHT_py(w)) == dot(x, w).
// =============================================================================

#include "qwen4_sm120/q4sm120_format.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        const cudaError_t err__ = (call);                                     \
        if (err__ != cudaSuccess) {                                           \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s -> %s (%d)\n",       \
                         __FILE__, __LINE__, #call,                           \
                         cudaGetErrorString(err__), static_cast<int>(err__)); \
            std::exit(EXIT_FAILURE);                                          \
        }                                                                     \
    } while (0)

// Exact OCP FP4 E2M1 decode (branchless table-free bit decode; identical to LUT)
__device__ __forceinline__ float decode_e2m1(uint32_t nibble) {
    const uint32_t sign = (nibble >> 3) & 1u;
    const uint32_t mag  = nibble & 7u;
    float v = 0.0f;
    switch (mag) {
        case 0u: v = 0.0f; break;
        case 1u: v = 0.5f; break;
        case 2u: v = 1.0f; break;
        case 3u: v = 1.5f; break;
        case 4u: v = 2.0f; break;
        case 5u: v = 3.0f; break;
        case 6u: v = 4.0f; break;
        default: v = 6.0f; break;
    }
    return sign ? -v : v;
}

// Exact UE4M3 / E4M3FN byte decode (exp bias = 7, no Inf, 0x7F/0xFF = NaN)
__device__ __forceinline__ float decode_e4m3fn(uint8_t bits) {
    const uint32_t sign = (bits >> 7) & 1u;
    const uint32_t exp  = (bits >> 3) & 0xFu;
    const uint32_t man  = bits & 0x7u;
    if (exp == 0xFu && man == 0x7u) {
        return __int_as_float(0x7FC00000);  // quiet NaN
    }
    float val = 0.0f;
    if (exp == 0u) {
        // Subnormal: (man / 8.0) * 2^-6 = man / 512.0
        val = static_cast<float>(man) * (1.0f / 512.0f);
    } else {
        // Normal: (1 + man / 8.0) * 2^(exp - 7) = (8 + man) * 2^(exp - 10)
        const float mant = static_cast<float>(8u + man);
        val = ldexpf(mant, static_cast<int>(exp) - 10);
    }
    return sign ? -val : val;
}

// -----------------------------------------------------------------------------
// Kernel 1: NVFP4 Dequant (E2M1 [rows, K/2] + UE4M3 [rows, K/16] + tensor_scale)
// -----------------------------------------------------------------------------
__global__ void dequant_nvfp4_kernel(
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ scales,
    float* __restrict__ out,
    uint64_t rows,
    uint64_t K,
    float tensor_scale) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = rows * K;
    if (idx >= total) return;

    const uint64_t r = idx / K;
    const uint64_t k = idx - r * K;
    const uint8_t packed = data[r * (K >> 1) + (k >> 1)];
    const uint32_t nibble = (k & 1ULL) ? ((packed >> 4) & 0xFu) : (packed & 0xFu);
    const uint8_t s_byte = scales[r * (K >> 4) + (k >> 4)];

    const float w = decode_e2m1(nibble);
    const float s = decode_e4m3fn(s_byte);
    out[idx] = (w * s) * tensor_scale;
}

// -----------------------------------------------------------------------------
// Kernel 2: HQ2_G32 Dequant (4x2b [rows, K/4] + fp16 [rows, K/32] + tensor_scale)
// -----------------------------------------------------------------------------
__global__ void dequant_hq2_g32_kernel(
    const uint8_t* __restrict__ data,
    const uint16_t* __restrict__ scales,
    float* __restrict__ out,
    uint64_t rows,
    uint64_t K,
    float tensor_scale) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = rows * K;
    if (idx >= total) return;

    const uint64_t r = idx / K;
    const uint64_t k = idx - r * K;
    const uint8_t packed = data[r * (K >> 2) + (k >> 2)];
    const uint32_t q = (packed >> (2u * static_cast<uint32_t>(k & 3ULL))) & 3u;
    const __half sh = __ushort_as_half(scales[r * (K >> 5) + (k >> 5)]);
    const float s = __half2float(sh);
    out[idx] = ((static_cast<float>(q) - 1.5f) * s) * tensor_scale;
}

// -----------------------------------------------------------------------------
// Kernel 3: HQ3_G32 Dequant (2+1 bitplanes + fp16 [rows, K/32] + tensor_scale)
// -----------------------------------------------------------------------------
__global__ void dequant_hq3_g32_kernel(
    const uint8_t* __restrict__ data_lo,
    const uint8_t* __restrict__ aux_hi,
    const uint16_t* __restrict__ scales,
    float* __restrict__ out,
    uint64_t rows,
    uint64_t K,
    float tensor_scale) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = rows * K;
    if (idx >= total) return;

    const uint64_t r = idx / K;
    const uint64_t k = idx - r * K;
    const uint8_t lo_b = data_lo[r * (K >> 2) + (k >> 2)];
    const uint8_t hi_b = aux_hi[r * (K >> 3) + (k >> 3)];
    const uint32_t q_lo = (lo_b >> (2u * static_cast<uint32_t>(k & 3ULL))) & 3u;
    const uint32_t q_hi = (hi_b >> static_cast<uint32_t>(k & 7ULL)) & 1u;
    const uint32_t q = q_lo | (q_hi << 2);
    const __half sh = __ushort_as_half(scales[r * (K >> 5) + (k >> 5)]);
    const float s = __half2float(sh);
    out[idx] = ((static_cast<float>(q) - 3.5f) * s) * tensor_scale;
}

// -----------------------------------------------------------------------------
// Warp-Level Orthonormal Walsh-Hadamard Transform (H_32 and H_64)
//   H_1 = [[1]], H_{2n} = [[H_n, H_n], [H_n, -H_n]] / sqrt(2)
//   Exact __shfl_xor_sync butterfly in registers (0 SMEM, 0 spills).
// -----------------------------------------------------------------------------
__device__ __forceinline__ float warp_wht32_unnorm(float v, uint32_t lane) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        v = (lane & static_cast<uint32_t>(offset)) ? (other - v) : (v + other);
    }
    return v;
}

__global__ void wht32_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint64_t rows,
    uint64_t K) {
    const uint64_t blocks_per_row = K / 32ULL;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= rows * blocks_per_row) return;

    const uint64_t r = warp_id / blocks_per_row;
    const uint64_t b = warp_id - r * blocks_per_row;
    const uint64_t base = r * K + b * 32ULL;

    const float v = in[base + lane];
    const float y = warp_wht32_unnorm(v, lane) * 0.17677669529663689f;  // 1 / sqrt(32)
    out[base + lane] = y;
}

__global__ void wht64_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    uint64_t rows,
    uint64_t K) {
    const uint64_t blocks_per_row = K / 64ULL;
    const uint64_t warp_id = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (warp_id >= rows * blocks_per_row) return;

    const uint64_t r = warp_id / blocks_per_row;
    const uint64_t b = warp_id - r * blocks_per_row;
    const uint64_t base = r * K + b * 64ULL;

    float v0 = warp_wht32_unnorm(in[base + lane], lane);
    float v1 = warp_wht32_unnorm(in[base + 32ULL + lane], lane);
    const float y0 = (v0 + v1) * 0.125f;  // exact 1/8 = 1/sqrt(64)
    const float y1 = (v0 - v1) * 0.125f;
    out[base + lane] = y0;
    out[base + 32ULL + lane] = y1;
}

// -----------------------------------------------------------------------------
// Kernel 5: Fused Online WHT(x) Dot W_rot (1 warp per output row, 0 inverse WHT)
// -----------------------------------------------------------------------------
__global__ void wht_dot_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w_rot,
    float* __restrict__ y,
    uint64_t rows,
    uint64_t K,
    uint32_t wht_block) {
    const uint64_t r = (static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (r >= rows) return;

    const float* w_row = w_rot + r * K;
    float acc = 0.0f;

    if (wht_block == 32u) {
        const float inv_s = 0.17677669529663689f;
        for (uint64_t base = 0; base < K; base += 32ULL) {
            const float xr = warp_wht32_unnorm(x[base + lane], lane) * inv_s;
            acc += xr * w_row[base + lane];
        }
    } else {
        for (uint64_t base = 0; base < K; base += 64ULL) {
            const float v0 = warp_wht32_unnorm(x[base + lane], lane);
            const float v1 = warp_wht32_unnorm(x[base + 32ULL + lane], lane);
            const float xr0 = (v0 + v1) * 0.125f;
            const float xr1 = (v0 - v1) * 0.125f;
            acc += xr0 * w_row[base + lane] + xr1 * w_row[base + 32ULL + lane];
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, offset);
    }
    if (lane == 0u) {
        y[r] = acc;
    }
}

// -----------------------------------------------------------------------------
// File I/O Helpers
// -----------------------------------------------------------------------------
std::vector<uint8_t> read_file_range(const std::string& path, uint64_t offset, uint64_t bytes) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "[ERROR] Failed to open %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    std::vector<uint8_t> buf(bytes);
    if (bytes > 0) {
        ifs.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
        ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(bytes));
        if (!ifs) {
            std::fprintf(stderr, "[ERROR] Short read on %s at offset %llu (%llu bytes)\n",
                         path.c_str(), static_cast<unsigned long long>(offset),
                         static_cast<unsigned long long>(bytes));
            std::exit(EXIT_FAILURE);
        }
    }
    return buf;
}

std::vector<float> read_f32_file(const std::string& path, uint64_t expected_elems) {
    auto raw = read_file_range(path, 0, expected_elems * sizeof(float));
    std::vector<float> out(expected_elems);
    if (expected_elems > 0) {
        std::memcpy(out.data(), raw.data(), raw.size());
    }
    return out;
}

void write_f32_file(const std::string& path, const std::vector<float>& vals) {
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) {
        std::fprintf(stderr, "[ERROR] Failed to open output %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
    if (!vals.empty()) {
        ofs.write(reinterpret_cast<const char*>(vals.data()),
                  static_cast<std::streamsize>(vals.size() * sizeof(float)));
    }
    if (!ofs) {
        std::fprintf(stderr, "[ERROR] Write error on %s\n", path.c_str());
        std::exit(EXIT_FAILURE);
    }
}

int cmd_dequant(int argc, char** argv) {
    std::string file_path, tensor_name, out_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--q4sm120" && i + 1 < argc) file_path = argv[++i];
        else if (a == "--tensor" && i + 1 < argc) tensor_name = argv[++i];
        else if (a == "--out-f32" && i + 1 < argc) out_path = argv[++i];
    }
    if (file_path.empty() || tensor_name.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: verify_q4sm120_cuda dequant --q4sm120 <file> --tensor <name> --out-f32 <out>\n");
        return 2;
    }

    auto hdr_raw = read_file_range(file_path, 0, sizeof(qwen4::fmt::Q4sm120FileHeader));
    qwen4::fmt::Q4sm120FileHeader hdr{};
    std::memcpy(&hdr, hdr_raw.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, qwen4::fmt::Q4SM120_MAGIC, 8) != 0 ||
        hdr.version != qwen4::fmt::Q4SM120_VERSION ||
        hdr.tensor_entry_bytes != sizeof(qwen4::fmt::Q4sm120TensorEntry)) {
        std::fprintf(stderr, "[ERROR] Invalid .q4sm120 header\n");
        return 1;
    }

    auto tbl_raw = read_file_range(
        file_path, hdr.table_offset,
        static_cast<uint64_t>(hdr.num_tensors) * sizeof(qwen4::fmt::Q4sm120TensorEntry));

    bool found = false;
    qwen4::fmt::Q4sm120TensorEntry ent{};
    for (uint32_t i = 0; i < hdr.num_tensors; ++i) {
        qwen4::fmt::Q4sm120TensorEntry cur{};
        std::memcpy(&cur, tbl_raw.data() + i * sizeof(cur), sizeof(cur));
        cur.name[qwen4::fmt::Q4SM120_NAME_MAX - 1] = '\0';
        if (tensor_name == cur.name) {
            ent = cur;
            found = true;
            break;
        }
    }
    if (!found) {
        std::fprintf(stderr, "[ERROR] Tensor '%s' not found in %s\n", tensor_name.c_str(), file_path.c_str());
        return 1;
    }

    uint64_t rows = 1, K = 1;
    if (ent.ndim == 3u) {
        rows = static_cast<uint64_t>(ent.shape[0]) * static_cast<uint64_t>(ent.shape[1]);
        K = static_cast<uint64_t>(ent.shape[2]);
    } else if (ent.ndim == 2u) {
        rows = static_cast<uint64_t>(ent.shape[0]);
        K = static_cast<uint64_t>(ent.shape[1]);
    } else {
        rows = 1ULL;
        K = static_cast<uint64_t>(ent.shape[0]);
    }
    const uint64_t total = rows * K;

    auto h_data  = read_file_range(file_path, ent.data_offset, ent.data_bytes);
    auto h_aux   = read_file_range(file_path, ent.aux_offset, ent.aux_bytes);
    auto h_scale = read_file_range(file_path, ent.scale_offset, ent.scale_bytes);

    uint8_t* d_data = nullptr;
    uint8_t* d_aux = nullptr;
    uint8_t* d_scale = nullptr;
    float* d_out = nullptr;

    if (!h_data.empty()) {
        CUDA_CHECK(cudaMalloc(&d_data, h_data.size()));
        CUDA_CHECK(cudaMemcpy(d_data, h_data.data(), h_data.size(), cudaMemcpyHostToDevice));
    }
    if (!h_aux.empty()) {
        CUDA_CHECK(cudaMalloc(&d_aux, h_aux.size()));
        CUDA_CHECK(cudaMemcpy(d_aux, h_aux.data(), h_aux.size(), cudaMemcpyHostToDevice));
    }
    if (!h_scale.empty()) {
        CUDA_CHECK(cudaMalloc(&d_scale, h_scale.size()));
        CUDA_CHECK(cudaMemcpy(d_scale, h_scale.data(), h_scale.size(), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));
    // Anti-hack 0xFF poison (quiet NaN) prior to kernel launch
    CUDA_CHECK(cudaMemset(d_out, 0xFF, total * sizeof(float)));

    constexpr uint32_t kThreads = 256u;
    const uint32_t blocks = static_cast<uint32_t>((total + kThreads - 1ULL) / kThreads);

    if (ent.dtype == qwen4::fmt::Q4SM120_DTYPE_NVFP4) {
        dequant_nvfp4_kernel<<<blocks, kThreads>>>(d_data, d_scale, d_out, rows, K, ent.tensor_scale);
    } else if (ent.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ2_G32) {
        dequant_hq2_g32_kernel<<<blocks, kThreads>>>(
            d_data, reinterpret_cast<const uint16_t*>(d_scale), d_out, rows, K, ent.tensor_scale);
    } else if (ent.dtype == qwen4::fmt::Q4SM120_DTYPE_HQ3_G32) {
        dequant_hq3_g32_kernel<<<blocks, kThreads>>>(
            d_data, d_aux, reinterpret_cast<const uint16_t*>(d_scale), d_out, rows, K, ent.tensor_scale);
    } else {
        std::fprintf(stderr, "[ERROR] Unsupported quantized dtype=%u\n", ent.dtype);
        return 1;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(total);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
    write_f32_file(out_path, h_out);

    if (d_data) cudaFree(d_data);
    if (d_aux) cudaFree(d_aux);
    if (d_scale) cudaFree(d_scale);
    cudaFree(d_out);
    return 0;
}

int cmd_wht(int argc, char** argv) {
    uint32_t block = 64u;
    uint64_t rows = 0, K = 0;
    std::string in_path, out_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block" && i + 1 < argc) block = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) rows = std::stoull(argv[++i]);
        else if (a == "--k" && i + 1 < argc) K = std::stoull(argv[++i]);
        else if (a == "--in-f32" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out-f32" && i + 1 < argc) out_path = argv[++i];
    }
    if ((block != 32u && block != 64u) || rows == 0 || K == 0 || (K % block) != 0 || in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: verify_q4sm120_cuda wht --block <32|64> --rows <N> --k <K> --in-f32 <in> --out-f32 <out>\n");
        return 2;
    }

    const uint64_t total = rows * K;
    auto h_in = read_f32_file(in_path, total);
    float *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in, total * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, total * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), total * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_out, 0xFF, total * sizeof(float)));

    const uint64_t total_warps = rows * (K / block);
    constexpr uint32_t kWarpsPerBlock = 8u;
    const uint32_t grid = static_cast<uint32_t>((total_warps + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
    if (block == 32u) {
        wht32_kernel<<<grid, kWarpsPerBlock * 32u>>>(d_in, d_out, rows, K);
    } else {
        wht64_kernel<<<grid, kWarpsPerBlock * 32u>>>(d_in, d_out, rows, K);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_out(total);
    CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, total * sizeof(float), cudaMemcpyDeviceToHost));
    write_f32_file(out_path, h_out);

    cudaFree(d_in);
    cudaFree(d_out);
    return 0;
}

int cmd_wht_dot(int argc, char** argv) {
    uint32_t block = 64u;
    uint64_t rows = 0, K = 0;
    std::string x_path, w_path, out_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block" && i + 1 < argc) block = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--rows" && i + 1 < argc) rows = std::stoull(argv[++i]);
        else if (a == "--k" && i + 1 < argc) K = std::stoull(argv[++i]);
        else if (a == "--x-f32" && i + 1 < argc) x_path = argv[++i];
        else if (a == "--wrot-f32" && i + 1 < argc) w_path = argv[++i];
        else if (a == "--out-f32" && i + 1 < argc) out_path = argv[++i];
    }
    if ((block != 32u && block != 64u) || rows == 0 || K == 0 || (K % block) != 0 ||
        x_path.empty() || w_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: verify_q4sm120_cuda wht-dot --block <32|64> --rows <N> --k <K> --x-f32 <x> --wrot-f32 <w> --out-f32 <y>\n");
        return 2;
    }

    auto h_x = read_f32_file(x_path, K);
    auto h_w = read_f32_file(w_path, rows * K);
    float *d_x = nullptr, *d_w = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, rows * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), rows * K * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y, 0xFF, rows * sizeof(float)));

    constexpr uint32_t kWarpsPerBlock = 8u;
    const uint32_t grid = static_cast<uint32_t>((rows + kWarpsPerBlock - 1ULL) / kWarpsPerBlock);
    wht_dot_kernel<<<grid, kWarpsPerBlock * 32u>>>(d_x, d_w, d_y, rows, K, block);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y(rows);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, rows * sizeof(float), cudaMemcpyDeviceToHost));
    write_f32_file(out_path, h_y);

    cudaFree(d_x);
    cudaFree(d_w);
    cudaFree(d_y);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: verify_q4sm120_cuda <dequant|wht|wht-dot> [options]\n");
        return 2;
    }
    const std::string mode = argv[1];
    if (mode == "dequant") return cmd_dequant(argc, argv);
    if (mode == "wht")     return cmd_wht(argc, argv);
    if (mode == "wht-dot") return cmd_wht_dot(argc, argv);
    std::fprintf(stderr, "[ERROR] Unknown mode '%s'\n", mode.c_str());
    return 2;
}
