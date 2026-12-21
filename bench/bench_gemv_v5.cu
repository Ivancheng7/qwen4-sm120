#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <cuda_fp8.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kColdGraphIters = 80;
constexpr double kStrictMaxAbsTol = 0.01;
constexpr double kStrictMinCos = 0.99999;

struct ShapeSpec {
    const char* tag;
    int N;
    int K;
};

// =============================================================================
// Exact OCP E4M3FN & E2M1 Host Quantization / Dequantization Helpers
// =============================================================================
constexpr double kE2m1Table[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
};

inline double e4m3_byte_to_double(std::uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double mag = 0.0;
    if (exp == 0) {
        mag = static_cast<double>(mant) / 512.0;  // 2^-9
    } else {
        mag = (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7);
    }
    return sign ? -mag : mag;
}

inline std::uint8_t float_to_e4m3_byte(float v) {
    const float clamped = std::max(-448.0f, std::min(448.0f, v));
    __nv_fp8_e4m3 q(clamped);
    return static_cast<std::uint8_t>(q.__x);
}

inline std::uint8_t float_to_e2m1_nibble(float v) {
    const std::uint8_t sign_bit = (v < 0.0f) ? 8u : 0u;
    const float av = std::fabs(v);
    // Midpoints between {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} with ties-to-even
    std::uint8_t code = 0u;
    if (av < 0.25f) {
        code = 0u;  // 0.0
    } else if (av <= 0.75f) {
        code = (av == 0.25f) ? 0u : (av == 0.75f ? 2u : 1u);
    } else if (av < 1.25f) {
        code = 2u;  // 1.0
    } else if (av <= 1.75f) {
        code = (av == 1.25f) ? 2u : (av == 1.75f ? 4u : 3u);
    } else if (av < 2.5f) {
        code = 4u;  // 2.0
    } else if (av <= 3.5f) {
        code = (av == 2.5f) ? 4u : (av == 3.5f ? 6u : 5u);
    } else if (av < 5.0f) {
        code = 6u;  // 4.0
    } else {
        code = 7u;  // 6.0
    }
    return static_cast<std::uint8_t>(sign_bit | code);
}

void init_random_bf16(
    std::vector<__nv_bfloat16>& h_x,
    std::vector<__nv_bfloat16>& h_W,
    int N,
    int K,
    unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    const float w_scale = 1.0f / std::sqrt(static_cast<float>(K));
    std::uniform_real_distribution<float> dist_w(-w_scale, w_scale);

    h_x.resize(static_cast<std::size_t>(K));
    for (int k = 0; k < K; ++k) {
        h_x[static_cast<std::size_t>(k)] = __float2bfloat16(dist_x(rng));
    }

    h_W.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_W.size(); ++i) {
        h_W[i] = __float2bfloat16(dist_w(rng));
    }
}

void quantize_fp8_per_row(
    const std::vector<__nv_bfloat16>& h_W,
    int N,
    int K,
    std::vector<std::uint8_t>& h_W_fp8,
    std::vector<float>& h_scale_row) {
    h_W_fp8.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    h_scale_row.resize(static_cast<std::size_t>(N));

    for (int r = 0; r < N; ++r) {
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        float amax = 0.0f;
        for (int k = 0; k < K; ++k) {
            amax = std::max(amax, std::fabs(__bfloat162float(h_W[row_off + static_cast<std::size_t>(k)])));
        }
        const float scale = (amax > 0.0f) ? (amax / 448.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        h_scale_row[static_cast<std::size_t>(r)] = scale;
        for (int k = 0; k < K; ++k) {
            const float v = __bfloat162float(h_W[row_off + static_cast<std::size_t>(k)]);
            h_W_fp8[row_off + static_cast<std::size_t>(k)] = float_to_e4m3_byte(v * inv_scale);
        }
    }
}

void quantize_nvfp4_block16(
    const std::vector<__nv_bfloat16>& h_W,
    int N,
    int K,
    std::vector<std::uint8_t>& h_W_fp4,
    std::vector<std::uint8_t>& h_scales,
    float& tensor_scale) {
    float global_amax = 0.0f;
    for (const auto& w : h_W) {
        global_amax = std::max(global_amax, std::fabs(__bfloat162float(w)));
    }
    // Standard Blackwell NVFP4 two-level scaling:
    //   tensor_scale = global_amax / (6.0 * 448.0) maps local block scales into [~1, 448] E4M3 range.
    tensor_scale = (global_amax > 0.0f) ? (global_amax / (6.0f * 448.0f)) : 1.0f;

    const std::size_t row_w_bytes = static_cast<std::size_t>(K >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(K >> 4);
    h_W_fp4.assign(static_cast<std::size_t>(N) * row_w_bytes, 0u);
    h_scales.assign(static_cast<std::size_t>(N) * row_s_bytes, 0u);

    const int num_groups = K >> 4;
    for (int r = 0; r < N; ++r) {
        const std::size_t w_in_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        const std::size_t w_out_off = static_cast<std::size_t>(r) * row_w_bytes;
        const std::size_t s_out_off = static_cast<std::size_t>(r) * row_s_bytes;

        for (int g = 0; g < num_groups; ++g) {
            const int k0 = g << 4;
            float block_amax = 0.0f;
            for (int i = 0; i < 16; ++i) {
                block_amax = std::max(block_amax, std::fabs(__bfloat162float(h_W[w_in_off + static_cast<std::size_t>(k0 + i)])));
            }
            const float ideal_local_scale = (block_amax / 6.0f) / tensor_scale;
            const std::uint8_t sc_byte = float_to_e4m3_byte(ideal_local_scale);
            h_scales[s_out_off + static_cast<std::size_t>(g)] = sc_byte;

            const double s_eff = e4m3_byte_to_double(sc_byte) * static_cast<double>(tensor_scale);
            const double inv_s_eff = (s_eff > 0.0) ? (1.0 / s_eff) : 0.0;

            for (int b = 0; b < 8; ++b) {
                const float v0 = __bfloat162float(h_W[w_in_off + static_cast<std::size_t>(k0 + 2 * b)]);
                const float v1 = __bfloat162float(h_W[w_in_off + static_cast<std::size_t>(k0 + 2 * b + 1)]);
                const std::uint8_t q0 = float_to_e2m1_nibble(static_cast<float>(static_cast<double>(v0) * inv_s_eff));
                const std::uint8_t q1 = float_to_e2m1_nibble(static_cast<float>(static_cast<double>(v1) * inv_s_eff));
                h_W_fp4[w_out_off + static_cast<std::size_t>(g * 8 + b)] =
                    static_cast<std::uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
            }
        }
    }
}

std::vector<double> cpu_gemv_fp8_reference(
    const std::vector<__nv_bfloat16>& h_x,
    const std::vector<std::uint8_t>& h_W_fp8,
    const std::vector<float>& h_scale_row,
    int N,
    int K) {
    std::vector<double> ref(static_cast<std::size_t>(N), 0.0);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) {
            const double w_val = e4m3_byte_to_double(h_W_fp8[row_off + static_cast<std::size_t>(k)]);
            const double x_val = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(k)]));
            acc += w_val * x_val;
        }
        ref[static_cast<std::size_t>(r)] = acc * static_cast<double>(h_scale_row[static_cast<std::size_t>(r)]);
    }
    return ref;
}

std::vector<double> cpu_gemv_nvfp4_reference(
    const std::vector<__nv_bfloat16>& h_x,
    const std::vector<std::uint8_t>& h_W_fp4,
    const std::vector<std::uint8_t>& h_scales,
    float tensor_scale,
    int N,
    int K) {
    std::vector<double> ref(static_cast<std::size_t>(N), 0.0);
    const std::size_t row_w_bytes = static_cast<std::size_t>(K >> 1);
    const std::size_t row_s_bytes = static_cast<std::size_t>(K >> 4);
    const int num_groups = K >> 4;

    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const std::size_t w_off = static_cast<std::size_t>(r) * row_w_bytes;
        const std::size_t s_off = static_cast<std::size_t>(r) * row_s_bytes;
        for (int g = 0; g < num_groups; ++g) {
            const double sc = e4m3_byte_to_double(h_scales[s_off + static_cast<std::size_t>(g)]);
            double g_acc = 0.0;
            for (int b = 0; b < 8; ++b) {
                const std::uint8_t packed = h_W_fp4[w_off + static_cast<std::size_t>(g * 8 + b)];
                const int k0 = g * 16 + b * 2;
                const double w0 = kE2m1Table[packed & 0xFu];
                const double w1 = kE2m1Table[(packed >> 4) & 0xFu];
                const double x0 = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(k0)]));
                const double x1 = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(k0 + 1)]));
                g_acc += w0 * x0 + w1 * x1;
            }
            acc += g_acc * sc;
        }
        ref[static_cast<std::size_t>(r)] = acc * static_cast<double>(tensor_scale);
    }
    return ref;
}

qwen4::judge::AccuracyReport compare_double_vectors(
    const std::vector<double>& a,
    const std::vector<double>& b) {
    qwen4::judge::AccuracyReport rep;
    const std::size_t n = a.size();
    double sum_abs = 0.0;
    double dot = 0.0;
    double norm_a = 0.0;
    double norm_b = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double err = std::fabs(a[i] - b[i]);
        rep.max_abs_err = std::max(rep.max_abs_err, err);
        rep.max_ref_abs = std::max(rep.max_ref_abs, std::fabs(b[i]));
        sum_abs += err;
        dot += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    rep.mean_abs_err = (n > 0) ? (sum_abs / static_cast<double>(n)) : 0.0;
    const double denom = std::sqrt(norm_a) * std::sqrt(norm_b);
    rep.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;
    rep.pass = true;
    return rep;
}

qwen4::judge::AccuracyReport check_strict_lowbit_accuracy(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<double>& ref_fp64) {
    auto rep = qwen4::judge::check_bf16_accuracy(got, ref_fp64, kStrictMinCos, 0.0, kStrictMaxAbsTol);
    rep.pass = (rep.non_finite_count == 0) &&
               (rep.max_abs_err <= kStrictMaxAbsTol) &&
               (rep.cosine_similarity >= kStrictMinCos);
    return rep;
}

// =============================================================================
// Rotating-Slot Cold-L2 CUDA Graph Timer (QuACK-style protocol)
// Cycles through `slots` disjoint weight copies whose total footprint >= 64 MiB
// (> 2x 32 MiB L2) inside a tight CUDA Graph with ZERO inter-kernel L2 flush
// drain barrier, enabling apples-to-apples comparison vs QuACK W4A16 2.79 us.
// =============================================================================
template <typename LaunchSlotFn>
qwen4::judge::TimingStats measure_rotating_cold_l2_graph(
    LaunchSlotFn&& launch_slot_fn,
    int slots,
    cudaStream_t stream,
    int graph_runs = 20) {
    // Warm up GPU clocks
    for (int s = 0; s < slots; ++s) {
        launch_slot_fn(s, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Repeat enough slots per graph so each graph launch takes >= 0.3 ms (clean event resolution)
    const int reps = std::max(1, 256 / slots);
    const int total_launches = reps * slots;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int r = 0; r < reps; ++r) {
        for (int s = 0; s < slots; ++s) {
            launch_slot_fn(s, stream);
        }
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Warm up graph replay enough (~10 launches) to lock GPU boost clock after cudaMalloc/cudaMemcpy
    for (int w = 0; w < 10; ++w) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> starts(graph_runs);
    std::vector<cudaEvent_t> stops(graph_runs);
    for (int i = 0; i < graph_runs; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }
    for (int i = 0; i < graph_runs; ++i) {
        CUDA_CHECK(cudaEventRecord(starts[i], stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(stops[i], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us(graph_runs);
    for (int i = 0; i < graph_runs; ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, starts[i], stops[i]));
        samples_us[i] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(total_launches);
        CUDA_CHECK(cudaEventDestroy(starts[i]));
        CUDA_CHECK(cudaEventDestroy(stops[i]));
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return qwen4::judge::compute_stats(std::move(samples_us), "rotating-cold-L2-graph");
}

struct VariantResult {
    std::string name;
    std::size_t real_bytes = 0;
    qwen4::judge::TimingStats cold_graph;
    qwen4::judge::TimingStats warm_graph;
    qwen4::judge::TimingStats rotating_cold_graph;
    bool has_rotating = false;
};

struct ShapeSummary {
    ShapeSpec spec;
    bool all_acc_pass = false;
    bool repack_bit_exact = false;

    std::size_t bytes_bf16 = 0;
    std::size_t bytes_fp8 = 0;
    std::size_t bytes_nvfp4 = 0;
    std::size_t bytes_nvfp4_repacked = 0;

    qwen4::judge::AccuracyReport acc_fp8_vs_fp64;
    qwen4::judge::AccuracyReport acc_nvfp4_naive_vs_fp64;
    qwen4::judge::AccuracyReport acc_nvfp4_repacked_vs_fp64;
    qwen4::judge::AccuracyReport acc_repacked_vs_naive;
    int repacked_vs_naive_diff_count = 0;

    qwen4::judge::AccuracyReport fidelity_fp8_vs_bf16;
    qwen4::judge::AccuracyReport fidelity_nvfp4_vs_bf16;

    std::string v4_best_label;
    int cublas_algo_idx = 0;
    int cublas_algo_total = 0;

    VariantResult r_cublas;
    VariantResult r_v4;
    VariantResult r_v5a_fp8;
    VariantResult r_v5b_naive;
    VariantResult r_v5c_repacked;
};

inline double calc_bw_gbs(std::size_t bytes, double time_us) {
    return (time_us > 0.0) ? (static_cast<double>(bytes) * 1e-9) / (time_us * 1e-6) : 0.0;
}

inline double calc_mbu_pct(double bw_gbs) {
    return (bw_gbs / qwen4::hw::kBwD2dMeasuredGbs) * 100.0;
}

void run_ncu_mode(const std::vector<ShapeSpec>& shapes) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    for (const auto& sp : shapes) {
        std::vector<__nv_bfloat16> h_x, h_W;
        init_random_bf16(h_x, h_W, sp.N, sp.K, 42u + static_cast<unsigned int>(sp.N));

        std::vector<std::uint8_t> h_W_fp8, h_W_fp4, h_scales, h_repacked;
        std::vector<float> h_scale_row;
        float tensor_scale = 1.0f;
        quantize_fp8_per_row(h_W, sp.N, sp.K, h_W_fp8, h_scale_row);
        quantize_nvfp4_block16(h_W, sp.N, sp.K, h_W_fp4, h_scales, tensor_scale);
        h_repacked.resize(gemv_nvfp4_v5_repacked_bytes(sp.N, sp.K));
        repack_nvfp4_weights_host(h_W_fp4.data(), h_scales.data(), h_repacked.data(), sp.N, sp.K);

        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_y = nullptr;
        std::uint8_t* d_W_fp8 = nullptr;
        float* d_scale_row = nullptr;
        std::uint8_t* d_W_fp4 = nullptr;
        std::uint8_t* d_scales = nullptr;
        std::uint8_t* d_repacked = nullptr;

        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W_fp8, h_W_fp8.size()));
        CUDA_CHECK(cudaMalloc(&d_scale_row, h_scale_row.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_W_fp4, h_W_fp4.size()));
        CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size()));
        CUDA_CHECK(cudaMalloc(&d_repacked, h_repacked.size()));

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_fp8, h_W_fp8.data(), h_W_fp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scale_row, h_scale_row.data(), h_scale_row.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_fp4, h_W_fp4.data(), h_W_fp4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_repacked, h_repacked.data(), h_repacked.size(), cudaMemcpyHostToDevice));

        flusher.flush(stream);
        gemv_fp8_w8a16_v5(d_x, d_W_fp8, d_scale_row, d_y, sp.N, sp.K, stream);
        flusher.flush(stream);
        gemv_nvfp4_w4a16_v5_naive(d_x, d_W_fp4, d_scales, tensor_scale, d_y, sp.N, sp.K, stream);
        flusher.flush(stream);
        gemv_nvfp4_w4a16_v5_repacked(d_x, d_repacked, tensor_scale, d_y, sp.N, sp.K, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::printf("[NCU-MODE] Executed v5a/v5b/v5c kernels (%s: N=%d, K=%d)\n", sp.tag, sp.N, sp.K);

        CUDA_CHECK(cudaFree(d_repacked));
        CUDA_CHECK(cudaFree(d_scales));
        CUDA_CHECK(cudaFree(d_W_fp4));
        CUDA_CHECK(cudaFree(d_scale_row));
        CUDA_CHECK(cudaFree(d_W_fp8));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_x));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

ShapeSummary benchmark_shape(
    const ShapeSpec& sp,
    const qwen4::judge::L2Flusher& flusher,
    cudaStream_t stream) {
    ShapeSummary out;
    out.spec = sp;

    std::vector<__nv_bfloat16> h_x, h_W;
    init_random_bf16(
        h_x, h_W, sp.N, sp.K,
        2026u + static_cast<unsigned int>(sp.N) * 37u + static_cast<unsigned int>(sp.K));

    // Quantize identical BF16 weights -> FP8 E4M3 & NVFP4 E2M1
    std::vector<std::uint8_t> h_W_fp8, h_W_fp4, h_scales, h_repacked;
    std::vector<float> h_scale_row;
    float tensor_scale = 1.0f;

    quantize_fp8_per_row(h_W, sp.N, sp.K, h_W_fp8, h_scale_row);
    quantize_nvfp4_block16(h_W, sp.N, sp.K, h_W_fp4, h_scales, tensor_scale);

    const std::size_t repacked_bytes = gemv_nvfp4_v5_repacked_bytes(sp.N, sp.K);
    h_repacked.resize(repacked_bytes);
    repack_nvfp4_weights_host(h_W_fp4.data(), h_scales.data(), h_repacked.data(), sp.N, sp.K);

    // Bit-exact round-trip check proving repack_nvfp4_weights_host is 100% lossless
    std::vector<std::uint8_t> h_W_fp4_chk(h_W_fp4.size(), 0u);
    std::vector<std::uint8_t> h_scales_chk(h_scales.size(), 0u);
    unpack_nvfp4_weights_host(h_repacked.data(), h_W_fp4_chk.data(), h_scales_chk.data(), sp.N, sp.K);
    out.repack_bit_exact = (h_W_fp4_chk == h_W_fp4) && (h_scales_chk == h_scales);

    // Exact data traffic bytes (W + scales + x + y)
    const std::size_t bytes_x = static_cast<std::size_t>(sp.K) * sizeof(__nv_bfloat16);
    const std::size_t bytes_y = static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16);
    const std::size_t bytes_W_bf16 = static_cast<std::size_t>(sp.N) * static_cast<std::size_t>(sp.K) * sizeof(__nv_bfloat16);
    const std::size_t bytes_W_fp8 = h_W_fp8.size() + h_scale_row.size() * sizeof(float);
    const std::size_t bytes_W_nvfp4 = h_W_fp4.size() + h_scales.size();

    out.bytes_bf16 = bytes_W_bf16 + bytes_x + bytes_y;
    out.bytes_fp8 = bytes_W_fp8 + bytes_x + bytes_y;
    out.bytes_nvfp4 = bytes_W_nvfp4 + bytes_x + bytes_y;
    out.bytes_nvfp4_repacked = repacked_bytes + bytes_x + bytes_y;

    // CPU FP64 exact references
    const auto ref_bf16_fp64 = qwen4::judge::cpu_gemv_bf16_reference(h_x, h_W, sp.N, sp.K);
    const auto ref_fp8_fp64 = cpu_gemv_fp8_reference(h_x, h_W_fp8, h_scale_row, sp.N, sp.K);
    const auto ref_nvfp4_fp64 = cpu_gemv_nvfp4_reference(h_x, h_W_fp4, h_scales, tensor_scale, sp.N, sp.K);

    // Quantization fidelity (exact dequant CPU ref vs raw unquantized BF16 ref)
    out.fidelity_fp8_vs_bf16 = compare_double_vectors(ref_fp8_fp64, ref_bf16_fp64);
    out.fidelity_nvfp4_vs_bf16 = compare_double_vectors(ref_nvfp4_fp64, ref_bf16_fp64);

    // Device allocations
    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_W_bf16 = nullptr;
    __nv_bfloat16* d_y = nullptr;
    __nv_bfloat16* d_y_cublas = nullptr;
    std::uint8_t* d_W_fp8 = nullptr;
    float* d_scale_row = nullptr;
    std::uint8_t* d_W_fp4 = nullptr;
    std::uint8_t* d_scales = nullptr;
    std::uint8_t* d_repacked = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, bytes_x));
    CUDA_CHECK(cudaMalloc(&d_W_bf16, bytes_W_bf16));
    CUDA_CHECK(cudaMalloc(&d_y, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_cublas, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_W_fp8, h_W_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_scale_row, h_scale_row.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W_fp4, h_W_fp4.size()));
    CUDA_CHECK(cudaMalloc(&d_scales, h_scales.size()));
    CUDA_CHECK(cudaMalloc(&d_repacked, repacked_bytes));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_bf16, h_W.data(), bytes_W_bf16, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_fp8, h_W_fp8.data(), h_W_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scale_row, h_scale_row.data(), h_scale_row.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_fp4, h_W_fp4.data(), h_W_fp4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, h_scales.data(), h_scales.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_repacked, h_repacked.data(), repacked_bytes, cudaMemcpyHostToDevice));

    // BF16 cuBLASLt referee
    qwen4::judge::CublasLtGemvBf16 cublas_ref(sp.N, sp.K);
    cublas_ref.select_best_algo(d_x, d_W_bf16, d_y_cublas, flusher, stream);
    out.cublas_algo_idx = cublas_ref.best_candidate_idx();
    out.cublas_algo_total = cublas_ref.num_candidates();

    // Accuracy checks for v5a, v5b, v5c
    auto run_and_fetch = [&](auto&& launch_fn) -> std::vector<__nv_bfloat16> {
        CUDA_CHECK(cudaMemset(d_y, 0xFF, bytes_y));
        launch_fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_out(static_cast<std::size_t>(sp.N));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_y, bytes_y, cudaMemcpyDeviceToHost));
        return h_out;
    };

    auto launch_cb = [&](cudaStream_t s) { cublas_ref.run(d_x, d_W_bf16, d_y_cublas, s); };
    auto launch_v5a = [&](cudaStream_t s) {
        gemv_fp8_w8a16_v5(d_x, d_W_fp8, d_scale_row, d_y, sp.N, sp.K, s);
    };
    auto launch_v5b = [&](cudaStream_t s) {
        gemv_nvfp4_w4a16_v5_naive(d_x, d_W_fp4, d_scales, tensor_scale, d_y, sp.N, sp.K, s);
    };
    auto launch_v5c = [&](cudaStream_t s) {
        gemv_nvfp4_w4a16_v5_repacked(d_x, d_repacked, tensor_scale, d_y, sp.N, sp.K, s);
    };

    const auto h_y_v5a = run_and_fetch(launch_v5a);
    const auto h_y_v5b = run_and_fetch(launch_v5b);
    const auto h_y_v5c = run_and_fetch(launch_v5c);

    out.acc_fp8_vs_fp64 = check_strict_lowbit_accuracy(h_y_v5a, ref_fp8_fp64);
    out.acc_nvfp4_naive_vs_fp64 = check_strict_lowbit_accuracy(h_y_v5b, ref_nvfp4_fp64);
    out.acc_nvfp4_repacked_vs_fp64 = check_strict_lowbit_accuracy(h_y_v5c, ref_nvfp4_fp64);
    out.acc_repacked_vs_naive = qwen4::judge::check_bf16_vs_bf16(h_y_v5c, h_y_v5b);
    out.repacked_vs_naive_diff_count = 0;
    for (int i = 0; i < sp.N; ++i) {
        if (__bfloat162float(h_y_v5c[static_cast<std::size_t>(i)]) !=
            __bfloat162float(h_y_v5b[static_cast<std::size_t>(i)])) {
            ++out.repacked_vs_naive_diff_count;
        }
    }

    out.all_acc_pass = out.repack_bit_exact &&
                       out.acc_fp8_vs_fp64.pass &&
                       out.acc_nvfp4_naive_vs_fp64.pass &&
                       out.acc_nvfp4_repacked_vs_fp64.pass &&
                       (out.acc_repacked_vs_naive.non_finite_count == 0) &&
                       (out.acc_repacked_vs_naive.cosine_similarity >= kStrictMinCos);

    // Select genuinely fastest BF16 v4 config on this shape (Cold L2)
    struct V4Cand {
        const char* label;
        int mode;  // 0=v3, 1=SmallBlk(W=2), 2=MultiRow(R=2), 3=MultiRow(R=4)
    };
    constexpr std::array<V4Cand, 4> kV4Cands = {{
        {"v3(W=8,R=1)", 0},
        {"SmallBlk(W=2)", 1},
        {"MultiRow(R=2)", 2},
        {"MultiRow(R=4)", 3},
    }};

    auto launch_v4_mode = [&](int mode, cudaStream_t s) {
        if (mode == 0) {
            gemv_bf16_v3_shuffle(d_x, d_W_bf16, d_y, sp.N, sp.K, s);
        } else if (mode == 1) {
            gemv_bf16_v4_smallblock(d_x, d_W_bf16, d_y, sp.N, sp.K, 2, s);
        } else if (mode == 2) {
            gemv_bf16_v4_multirow(d_x, d_W_bf16, d_y, sp.N, sp.K, 2, s);
        } else {
            gemv_bf16_v4_multirow(d_x, d_W_bf16, d_y, sp.N, sp.K, 4, s);
        }
    };

    int best_v4_mode = 1;
    double best_v4_us = std::numeric_limits<double>::max();
    for (const auto& c : kV4Cands) {
        auto st = qwen4::judge::measure_cold_l2_graph(
            [&](cudaStream_t s) { launch_v4_mode(c.mode, s); },
            flusher, stream, 4, 24);
        if (st.median_us < best_v4_us) {
            best_v4_us = st.median_us;
            best_v4_mode = c.mode;
            out.v4_best_label = c.label;
        }
    }
    auto launch_v4_best = [&](cudaStream_t s) { launch_v4_mode(best_v4_mode, s); };

    // Benchmark all 5 variants: Cold L2 CUDA Graph (80 iters) + Warm L2 CUDA Graph (400x)
    auto bench_variant = [&](const std::string& name, std::size_t real_bytes, auto&& fn) -> VariantResult {
        VariantResult vr;
        vr.name = name;
        vr.real_bytes = real_bytes;
        vr.cold_graph = qwen4::judge::measure_cold_l2_graph(fn, flusher, stream, 8, kColdGraphIters);
        vr.warm_graph = qwen4::judge::measure_warm_l2_graph(fn, stream, 200, 400, 15);
        return vr;
    };

    out.r_cublas = bench_variant("BF16 cuBLASLt", out.bytes_bf16, launch_cb);
    out.r_v4 = bench_variant("BF16 v4 (" + out.v4_best_label + ")", out.bytes_bf16, launch_v4_best);
    out.r_v5a_fp8 = bench_variant("FP8 W8A16 v5a", out.bytes_fp8, launch_v5a);
    out.r_v5b_naive = bench_variant("NVFP4 Naive v5b", out.bytes_nvfp4, launch_v5b);
    out.r_v5c_repacked = bench_variant("NVFP4 Repack v5c", out.bytes_nvfp4_repacked, launch_v5c);

    // Apples-to-apples QuACK-style Rotating-Slot Cold-L2 Graph (total >= 128 MiB = 4x 32 MiB L2)
    {
        constexpr std::size_t kMinRotateBytes = 128ULL * 1024ULL * 1024ULL;

        // BF16 cuBLASLt & BF16 v4 rotating slots
        const int slots_bf16 = std::max(4, static_cast<int>((kMinRotateBytes + bytes_W_bf16 - 1) / bytes_W_bf16));
        __nv_bfloat16* d_W_bf16_rot = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_bf16_rot, static_cast<std::size_t>(slots_bf16) * bytes_W_bf16));
        for (int i = 0; i < slots_bf16; ++i) {
            CUDA_CHECK(cudaMemcpy(
                d_W_bf16_rot + static_cast<std::size_t>(i) * static_cast<std::size_t>(sp.N) * static_cast<std::size_t>(sp.K),
                d_W_bf16, bytes_W_bf16, cudaMemcpyDeviceToDevice));
        }
        out.r_cublas.rotating_cold_graph = measure_rotating_cold_l2_graph(
            [&](int slot, cudaStream_t s) {
                const __nv_bfloat16* w_ptr =
                    d_W_bf16_rot + static_cast<std::size_t>(slot) * static_cast<std::size_t>(sp.N) * static_cast<std::size_t>(sp.K);
                cublas_ref.run(d_x, w_ptr, d_y_cublas, s);
            },
            slots_bf16, stream);
        out.r_cublas.has_rotating = true;
        out.r_v4.rotating_cold_graph = measure_rotating_cold_l2_graph(
            [&](int slot, cudaStream_t s) {
                const __nv_bfloat16* w_ptr =
                    d_W_bf16_rot + static_cast<std::size_t>(slot) * static_cast<std::size_t>(sp.N) * static_cast<std::size_t>(sp.K);
                if (best_v4_mode == 0) {
                    gemv_bf16_v3_shuffle(d_x, w_ptr, d_y, sp.N, sp.K, s);
                } else if (best_v4_mode == 1) {
                    gemv_bf16_v4_smallblock(d_x, w_ptr, d_y, sp.N, sp.K, 2, s);
                } else if (best_v4_mode == 2) {
                    gemv_bf16_v4_multirow(d_x, w_ptr, d_y, sp.N, sp.K, 2, s);
                } else {
                    gemv_bf16_v4_multirow(d_x, w_ptr, d_y, sp.N, sp.K, 4, s);
                }
            },
            slots_bf16, stream);
        out.r_v4.has_rotating = true;
        CUDA_CHECK(cudaFree(d_W_bf16_rot));

        // FP8 v5a rotating slots
        const int slots_fp8 = std::max(8, static_cast<int>((kMinRotateBytes + h_W_fp8.size() - 1) / h_W_fp8.size()));
        std::uint8_t* d_W_fp8_rot = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_fp8_rot, static_cast<std::size_t>(slots_fp8) * h_W_fp8.size()));
        for (int i = 0; i < slots_fp8; ++i) {
            CUDA_CHECK(cudaMemcpy(
                d_W_fp8_rot + static_cast<std::size_t>(i) * h_W_fp8.size(),
                d_W_fp8, h_W_fp8.size(), cudaMemcpyDeviceToDevice));
        }
        out.r_v5a_fp8.rotating_cold_graph = measure_rotating_cold_l2_graph(
            [&](int slot, cudaStream_t s) {
                gemv_fp8_w8a16_v5(
                    d_x,
                    d_W_fp8_rot + static_cast<std::size_t>(slot) * h_W_fp8.size(),
                    d_scale_row, d_y, sp.N, sp.K, s);
            },
            slots_fp8, stream);
        out.r_v5a_fp8.has_rotating = true;
        CUDA_CHECK(cudaFree(d_W_fp8_rot));

        // NVFP4 Naive v5b rotating slots
        const int slots_fp4 = std::max(8, static_cast<int>((kMinRotateBytes + bytes_W_nvfp4 - 1) / bytes_W_nvfp4));
        std::uint8_t* d_W_fp4_rot = nullptr;
        std::uint8_t* d_sc_rot = nullptr;
        CUDA_CHECK(cudaMalloc(&d_W_fp4_rot, static_cast<std::size_t>(slots_fp4) * h_W_fp4.size()));
        CUDA_CHECK(cudaMalloc(&d_sc_rot, static_cast<std::size_t>(slots_fp4) * h_scales.size()));
        for (int i = 0; i < slots_fp4; ++i) {
            CUDA_CHECK(cudaMemcpy(
                d_W_fp4_rot + static_cast<std::size_t>(i) * h_W_fp4.size(),
                d_W_fp4, h_W_fp4.size(), cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(
                d_sc_rot + static_cast<std::size_t>(i) * h_scales.size(),
                d_scales, h_scales.size(), cudaMemcpyDeviceToDevice));
        }
        out.r_v5b_naive.rotating_cold_graph = measure_rotating_cold_l2_graph(
            [&](int slot, cudaStream_t s) {
                gemv_nvfp4_w4a16_v5_naive(
                    d_x,
                    d_W_fp4_rot + static_cast<std::size_t>(slot) * h_W_fp4.size(),
                    d_sc_rot + static_cast<std::size_t>(slot) * h_scales.size(),
                    tensor_scale, d_y, sp.N, sp.K, s);
            },
            slots_fp4, stream);
        out.r_v5b_naive.has_rotating = true;
        CUDA_CHECK(cudaFree(d_sc_rot));
        CUDA_CHECK(cudaFree(d_W_fp4_rot));

        // NVFP4 Repacked v5c rotating slots
        std::uint8_t* d_rep_rot = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rep_rot, static_cast<std::size_t>(slots_fp4) * repacked_bytes));
        for (int i = 0; i < slots_fp4; ++i) {
            CUDA_CHECK(cudaMemcpy(
                d_rep_rot + static_cast<std::size_t>(i) * repacked_bytes,
                d_repacked, repacked_bytes, cudaMemcpyDeviceToDevice));
        }
        out.r_v5c_repacked.rotating_cold_graph = measure_rotating_cold_l2_graph(
            [&](int slot, cudaStream_t s) {
                gemv_nvfp4_w4a16_v5_repacked(
                    d_x,
                    d_rep_rot + static_cast<std::size_t>(slot) * repacked_bytes,
                    tensor_scale, d_y, sp.N, sp.K, s);
            },
            slots_fp4, stream);
        out.r_v5c_repacked.has_rotating = true;
        CUDA_CHECK(cudaFree(d_rep_rot));
    }

    // Per-shape detailed report
    const double mib_bf16 = static_cast<double>(bytes_W_bf16) / (1024.0 * 1024.0);
    const double mib_fp8 = static_cast<double>(bytes_W_fp8) / (1024.0 * 1024.0);
    const double mib_fp4 = static_cast<double>(bytes_W_nvfp4) / (1024.0 * 1024.0);
    const double mib_rep = static_cast<double>(repacked_bytes) / (1024.0 * 1024.0);

    std::printf("\n========================================================================================================================================\n");
    std::printf("Shape: %s | N=%d, K=%d | Weights: BF16 %.2f MiB -> FP8 %.2f MiB -> NVFP4 %.2f MiB (Repack %.2f MiB, pad=%+lld B)\n",
                sp.tag, sp.N, sp.K, mib_bf16, mib_fp8, mib_fp4, mib_rep,
                static_cast<long long>(repacked_bytes) - static_cast<long long>(bytes_W_nvfp4));
    std::printf("----------------------------------------------------------------------------------------------------------------------------------------\n");

    // Dual Accuracy Table
    std::printf("[1. Kernel Correctness vs CPU FP64 Exact Dequant Reference (Gate: max_abs <= %.2f, cos >= %.5f)]\n",
                kStrictMaxAbsTol, kStrictMinCos);
    std::printf("  Host Repack Round-Trip (bit-exact):  %s\n", out.repack_bit_exact ? "PASS (100% identical)" : "FAIL");
    std::printf("  FP8 W8A16 v5a     vs FP64 FP8-ref:   %-4s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_fp8_vs_fp64.pass ? "PASS" : "FAIL",
                out.acc_fp8_vs_fp64.max_abs_err, out.acc_fp8_vs_fp64.mean_abs_err, out.acc_fp8_vs_fp64.cosine_similarity);
    std::printf("  NVFP4 Naive v5b   vs FP64 FP4-ref:   %-4s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_nvfp4_naive_vs_fp64.pass ? "PASS" : "FAIL",
                out.acc_nvfp4_naive_vs_fp64.max_abs_err, out.acc_nvfp4_naive_vs_fp64.mean_abs_err, out.acc_nvfp4_naive_vs_fp64.cosine_similarity);
    std::printf("  NVFP4 Repack v5c  vs FP64 FP4-ref:   %-4s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_nvfp4_repacked_vs_fp64.pass ? "PASS" : "FAIL",
                out.acc_nvfp4_repacked_vs_fp64.max_abs_err, out.acc_nvfp4_repacked_vs_fp64.mean_abs_err, out.acc_nvfp4_repacked_vs_fp64.cosine_similarity);
    std::printf("  NVFP4 Repack v5c  vs Naive v5b:      %-5s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f (diff=%d/%d)\n",
                (out.repacked_vs_naive_diff_count == 0) ? "EXACT" : "PASS",
                out.acc_repacked_vs_naive.max_abs_err, out.acc_repacked_vs_naive.mean_abs_err,
                out.acc_repacked_vs_naive.cosine_similarity,
                out.repacked_vs_naive_diff_count, sp.N);

    std::printf("\n[2. Quantization Fidelity vs Unquantized Raw BF16 CPU Reference]\n");
    std::printf("  FP8 E4M3 (per-row)      vs Raw BF16: cos=%.6f | max_abs=%.5f | mean_abs=%.5f\n",
                out.fidelity_fp8_vs_bf16.cosine_similarity, out.fidelity_fp8_vs_bf16.max_abs_err, out.fidelity_fp8_vs_bf16.mean_abs_err);
    std::printf("  NVFP4 E2M1 (per-16+ts)  vs Raw BF16: cos=%.6f | max_abs=%.5f | mean_abs=%.5f (tensor_scale=%.3e)\n",
                out.fidelity_nvfp4_vs_bf16.cosine_similarity, out.fidelity_nvfp4_vs_bf16.max_abs_err, out.fidelity_nvfp4_vs_bf16.mean_abs_err,
                static_cast<double>(tensor_scale));

    // Performance Table
    std::printf("\n[3. Performance Leaderboard — Cold L2 Graph (%d iters, 96 MiB flush) + Rotating Cold L2 (>=128 MiB = 4x L2) + Warm L2 Graph]\n",
                kColdGraphIters);
    std::printf("  %-26s | %7s | %8s | %8s | %8s | %7s | %8s | %7s | %8s | %8s | %7s\n",
                "Variant", "Bytes", "ColdMed", "ColdMin", "RealBW", "MBU_D2D",
                "vs cuB", "RotCold", "RotBW", "RotMBU", "WarmMed");
    std::printf("  ---------------------------+---------+----------+----------+----------+---------+----------+---------+----------+----------+--------\n");

    const double cb_cold = out.r_cublas.cold_graph.median_us;
    auto print_row = [&](const VariantResult& vr) {
        const double real_bw = calc_bw_gbs(vr.real_bytes, vr.cold_graph.median_us);
        const double mbu = calc_mbu_pct(real_bw);
        const double vs_cb = cb_cold / vr.cold_graph.median_us;
        const double mb = static_cast<double>(vr.real_bytes) / (1024.0 * 1024.0);
        if (vr.has_rotating) {
            const double rot_bw = calc_bw_gbs(vr.real_bytes, vr.rotating_cold_graph.median_us);
            const double rot_mbu = calc_mbu_pct(rot_bw);
            std::printf("  %-26s | %5.2fMB | %6.2f us | %6.2f us | %6.2fGB | %6.2f%% | %6.2fx  | %5.2f us | %6.2fGB | %6.2f%% | %5.2f us\n",
                        vr.name.c_str(), mb,
                        vr.cold_graph.median_us, vr.cold_graph.min_us,
                        real_bw, mbu, vs_cb,
                        vr.rotating_cold_graph.median_us, rot_bw, rot_mbu,
                        vr.warm_graph.median_us);
        } else {
            std::printf("  %-26s | %5.2fMB | %6.2f us | %6.2f us | %6.2fGB | %6.2f%% | %6.2fx  |     N/A |      N/A |     N/A | %5.2f us\n",
                        vr.name.c_str(), mb,
                        vr.cold_graph.median_us, vr.cold_graph.min_us,
                        real_bw, mbu, vs_cb,
                        vr.warm_graph.median_us);
        }
    };
    print_row(out.r_cublas);
    print_row(out.r_v4);
    print_row(out.r_v5a_fp8);
    print_row(out.r_v5b_naive);
    print_row(out.r_v5c_repacked);

    const double repack_cold_gain = out.r_v5b_naive.cold_graph.median_us / out.r_v5c_repacked.cold_graph.median_us;
    const double repack_rot_gain = out.r_v5b_naive.rotating_cold_graph.median_us / out.r_v5c_repacked.rotating_cold_graph.median_us;
    const double repack_warm_gain = out.r_v5b_naive.warm_graph.median_us / out.r_v5c_repacked.warm_graph.median_us;
    const double eff_bf16_bw_v5c = calc_bw_gbs(out.bytes_bf16, out.r_v5c_repacked.cold_graph.median_us);
    const double eff_bf16_bw_rot = calc_bw_gbs(out.bytes_bf16, out.r_v5c_repacked.rotating_cold_graph.median_us);
    std::printf("  >> Weight Repack (v5c vs v5b): Cold %.3fx | Rotating-Cold %.3fx | Warm %.3fx | Eff BF16 BW: %.1f GB/s (Rot: %.1f GB/s)\n",
                repack_cold_gain, repack_rot_gain, repack_warm_gain, eff_bf16_bw_v5c, eff_bf16_bw_rot);

    CUDA_CHECK(cudaFree(d_repacked));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_W_fp4));
    CUDA_CHECK(cudaFree(d_scale_row));
    CUDA_CHECK(cudaFree(d_W_fp8));
    CUDA_CHECK(cudaFree(d_y_cublas));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_W_bf16));
    CUDA_CHECK(cudaFree(d_x));
    return out;
}

void print_usage(const char* prog) {
    std::printf("Usage: %s [--ncu-mode] [--single-shape N K]\n", prog);
}

}  // namespace

int main(int argc, char** argv) {
    bool ncu_mode = false;
    bool has_single_shape = false;
    int single_N = 0;
    int single_K = 0;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) {
            ncu_mode = true;
        } else if (std::strcmp(argv[i], "--single-shape") == 0 && i + 2 < argc) {
            has_single_shape = true;
            single_N = std::atoi(argv[++i]);
            single_K = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    std::vector<ShapeSpec> shapes;
    if (has_single_shape) {
        shapes.push_back({"Custom", single_N, single_K});
    } else {
        shapes = {
            {"Qwen4-Proj (main)              ", 2048, 2048},
            {"Qwen4-MoE-GateUp               ", 512, 2048},
            {"Qwen4-MoE-Down [vs QuACK 2.79us]", 2048, 512},
            {"Qwen4-Large-Out/Vocab          ", 8192, 2048},
        };
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Lesson 1.6 GEMV v5 Low-Bit (FP8 W8A16 & NVFP4 W4A16) + Weight Repack ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | MaxThr/SM: %d | Regs/SM: %d | L2: %.1f MiB | D2D Ceiling: %.2f GB/s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor, prop.regsPerMultiprocessor,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                qwen4::hw::kBwD2dMeasuredGbs);

    if (ncu_mode) {
        run_ncu_mode(shapes);
        return 0;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher(96ULL * 1024ULL * 1024ULL);

    std::vector<ShapeSummary> summaries;
    bool all_pass = true;
    for (const auto& sp : shapes) {
        auto sum = benchmark_shape(sp, flusher, stream);
        all_pass = all_pass && sum.all_acc_pass;
        summaries.push_back(std::move(sum));
    }

    // Grand Summary Table (Flush Cold L2 Graph)
    std::printf("\n========================================= GRAND SUMMARY — FLUSH COLD L2 GRAPH (96 MiB Flush) =========================================\n");
    std::printf("%-10s | %-4s | %8s | %8s | %8s | %8s | %8s | %8s | %7s | %8s | %7s | %7s\n",
                "Shape", "Acc", "cuB(us)", "v4(us)", "FP8(us)", "FP4N(us)", "FP4R(us)",
                "FP4R BW", "FP4R MBU", "v5c/cuB", "v5c/v5b", "v5c=v5b");
    std::printf("-----------+------+----------+----------+----------+----------+----------+----------+---------+----------+---------+--------\n");
    for (const auto& s : summaries) {
        char shape_buf[24];
        std::snprintf(shape_buf, sizeof(shape_buf), "%dx%d", s.spec.N, s.spec.K);
        const double cb_us = s.r_cublas.cold_graph.median_us;
        const double v4_us = s.r_v4.cold_graph.median_us;
        const double fp8_us = s.r_v5a_fp8.cold_graph.median_us;
        const double fp4n_us = s.r_v5b_naive.cold_graph.median_us;
        const double fp4r_us = s.r_v5c_repacked.cold_graph.median_us;
        const double fp4r_bw = calc_bw_gbs(s.bytes_nvfp4_repacked, fp4r_us);
        const double fp4r_mbu = calc_mbu_pct(fp4r_bw);
        std::printf("%-10s | %-4s | %8.2f | %8.2f | %8.2f | %8.2f | %8.2f | %6.2fGB | %6.2f%% | %7.2fx | %6.3fx | %.4f\n",
                    shape_buf,
                    s.all_acc_pass ? "PASS" : "FAIL",
                    cb_us, v4_us, fp8_us, fp4n_us, fp4r_us,
                    fp4r_bw, fp4r_mbu,
                    cb_us / fp4r_us,
                    fp4n_us / fp4r_us,
                    s.acc_repacked_vs_naive.max_abs_err);
    }

    // Grand Summary Table (Rotating-Slot Cold L2 Graph — QuACK protocol, >=128 MiB cycling, 0 flush barrier)
    std::printf("\n=================================== GRAND SUMMARY — ROTATING-SLOT COLD L2 GRAPH (>=128 MiB = 4x L2) ==================================\n");
    std::printf("%-10s | %8s | %8s | %8s | %7s | %8s | %8s | %8s | %7s | %7s | %7s | %7s\n",
                "Shape", "cuB(us)", "v4(us)", "FP8(us)", "FP8 MBU", "FP4N(us)", "FP4R(us)", "FP4R BW",
                "FP4R MBU", "v5c/cuB", "v5c/v5b", "EffBW");
    std::printf("-----------+----------+----------+----------+---------+----------+----------+----------+---------+---------+---------+--------\n");
    for (const auto& s : summaries) {
        char shape_buf[24];
        std::snprintf(shape_buf, sizeof(shape_buf), "%dx%d", s.spec.N, s.spec.K);
        const double cb_us = s.r_cublas.rotating_cold_graph.median_us;
        const double v4_us = s.r_v4.rotating_cold_graph.median_us;
        const double fp8_us = s.r_v5a_fp8.rotating_cold_graph.median_us;
        const double fp8_mbu = calc_mbu_pct(calc_bw_gbs(s.bytes_fp8, fp8_us));
        const double fp4n_us = s.r_v5b_naive.rotating_cold_graph.median_us;
        const double fp4r_us = s.r_v5c_repacked.rotating_cold_graph.median_us;
        const double fp4r_bw = calc_bw_gbs(s.bytes_nvfp4_repacked, fp4r_us);
        const double fp4r_mbu = calc_mbu_pct(fp4r_bw);
        const double eff_bw = calc_bw_gbs(s.bytes_bf16, fp4r_us);
        std::printf("%-10s | %8.2f | %8.2f | %8.2f | %6.2f%% | %8.2f | %8.2f | %6.2fGB | %6.2f%% | %6.2fx | %6.3fx | %5.0fGB\n",
                    shape_buf,
                    cb_us, v4_us, fp8_us, fp8_mbu, fp4n_us, fp4r_us, fp4r_bw, fp4r_mbu,
                    cb_us / fp4r_us, fp4n_us / fp4r_us, eff_bw);
    }
    std::printf("========================================================================================================================================\n");
    std::printf("Graph mode: %s | Overall Accuracy Gate: %s\n",
                summaries.front().r_v5c_repacked.cold_graph.mode,
                all_pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
