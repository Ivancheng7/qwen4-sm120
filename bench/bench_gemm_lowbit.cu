#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemm.cuh"

#include <cublasLt.h>
#include <cuda_fp8.h>

#include <algorithm>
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

struct GemmShape {
    const char* tag;
    int M;
    int N;
    int K;
    double quack_fp8_ref_tf;
    double quack_nvfp4_ref_tf;
};

constexpr double kE2m1Table[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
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
        mag = static_cast<double>(mant) / 512.0;
    } else {
        mag = (1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7);
    }
    return sign ? -mag : mag;
}

inline double ue8m0_byte_to_double(std::uint8_t b) {
    if (b == 255u) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::ldexp(1.0, static_cast<int>(b) - 127);
}

inline std::uint8_t float_to_e4m3_byte(float v) {
    const float clamped = std::max(-448.0f, std::min(448.0f, v));
    __nv_fp8_e4m3 q(clamped);
    return static_cast<std::uint8_t>(q.__x);
}

inline std::uint8_t float_to_e2m1_nibble(float v) {
    const std::uint8_t sign_bit = (v < 0.0f) ? 8u : 0u;
    const float av = std::fabs(v);
    std::uint8_t code = 0u;
    if (av < 0.25f) {
        code = 0u;
    } else if (av <= 0.75f) {
        code = (av == 0.25f) ? 0u : (av == 0.75f ? 2u : 1u);
    } else if (av < 1.25f) {
        code = 2u;
    } else if (av <= 1.75f) {
        code = (av == 1.25f) ? 2u : (av == 1.75f ? 4u : 3u);
    } else if (av < 2.5f) {
        code = 4u;
    } else if (av <= 3.5f) {
        code = (av == 2.5f) ? 4u : (av == 3.5f ? 6u : 5u);
    } else if (av < 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return static_cast<std::uint8_t>(sign_bit | code);
}

// Fast deterministic PRNG (keeps 4096^3 host setup under ~0.1s)
struct FastRng {
    std::uint32_t s;
    explicit FastRng(std::uint32_t seed) : s(seed ? seed : 0x12345678u) {}
    inline std::uint32_t next_u32() {
        std::uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    // Uniform float in [-1, 1]
    inline float next_sym() {
        return (static_cast<float>(next_u32() & 0xFFFFu) / 32767.5f) - 1.0f;
    }
};

// =============================================================================
// cuBLASLt 12.8 Standard FP8 E4M3 Referee (strictly isolated in bench/)
// Computes D[M, N] = alpha * (A_fp8[M, K] @ B_fp8[N, K]^T) -> BF16
// =============================================================================
class CublasLtGemmFp8 {
public:
    CublasLtGemmFp8(int M, int N, int K, std::size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL)
        : M_(M), N_(N), K_(K), workspace_bytes_(workspace_bytes) {
        CUBLAS_CHECK(cublasLtCreate(&handle_));
        CUDA_CHECK(cudaMalloc(&d_workspace_, workspace_bytes_));

        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));

        std::int8_t fast_accum = 1;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc_, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_a_, CUDA_R_8F_E4M3, K_, N_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_b_, CUDA_R_8F_E4M3, K_, M_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_c_, CUDA_R_16BF, N_, M_, N_));

        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes_, sizeof(workspace_bytes_)));

        constexpr int kMaxCandidates = 16;
        candidates_.resize(kMaxCandidates);
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle_, op_desc_, layout_a_, layout_b_, layout_c_, layout_c_,
            pref_, kMaxCandidates, candidates_.data(), &returned);
        if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            // Fallback without FAST_ACCUM if needed
            fast_accum = 0;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                op_desc_, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_accum, sizeof(fast_accum)));
            CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
                handle_, op_desc_, layout_a_, layout_b_, layout_c_, layout_c_,
                pref_, kMaxCandidates, candidates_.data(), &returned));
        }
        if (returned <= 0) {
            std::fprintf(stderr, "[CUBLAS ERROR] No FP8 heuristic for M=%d, N=%d, K=%d\n", M_, N_, K_);
            std::exit(EXIT_FAILURE);
        }
        candidates_.resize(static_cast<std::size_t>(returned));
        best_idx_ = 0;
    }

    ~CublasLtGemmFp8() {
        if (pref_) cublasLtMatmulPreferenceDestroy(pref_);
        if (layout_c_) cublasLtMatrixLayoutDestroy(layout_c_);
        if (layout_b_) cublasLtMatrixLayoutDestroy(layout_b_);
        if (layout_a_) cublasLtMatrixLayoutDestroy(layout_a_);
        if (op_desc_) cublasLtMatmulDescDestroy(op_desc_);
        if (d_workspace_) cudaFree(d_workspace_);
        if (handle_) cublasLtDestroy(handle_);
    }

    CublasLtGemmFp8(const CublasLtGemmFp8&) = delete;
    CublasLtGemmFp8& operator=(const CublasLtGemmFp8&) = delete;

    void select_best_algo(
        const std::uint8_t* d_A,
        const std::uint8_t* d_B,
        __nv_bfloat16* d_D,
        float alpha,
        const qwen4::judge::L2Flusher& flusher,
        cudaStream_t stream) {
        double best_us = std::numeric_limits<double>::max();
        int best = 0;
        const int eval_iters = (static_cast<double>(M_) * N_ * K_ >= 3e10) ? 4 : 8;
        for (int idx = 0; idx < static_cast<int>(candidates_.size()); ++idx) {
            best_idx_ = idx;
            auto st = qwen4::judge::measure_cold_l2_events(
                [&](cudaStream_t s) { run(d_A, d_B, d_D, alpha, s); },
                flusher, stream, /*warmup=*/1, /*iters=*/eval_iters);
            if (st.median_us < best_us) {
                best_us = st.median_us;
                best = idx;
            }
        }
        best_idx_ = best;
    }

    void run(
        const std::uint8_t* d_A,
        const std::uint8_t* d_B,
        __nv_bfloat16* d_D,
        float alpha,
        cudaStream_t stream) const {
        const float beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(
            handle_,
            op_desc_,
            &alpha,
            d_B, layout_a_,
            d_A, layout_b_,
            &beta,
            d_D, layout_c_,
            d_D, layout_c_,
            &candidates_[static_cast<std::size_t>(best_idx_)].algo,
            d_workspace_,
            workspace_bytes_,
            stream));
    }

    int num_candidates() const { return static_cast<int>(candidates_.size()); }
    int best_candidate_idx() const { return best_idx_; }

private:
    int M_ = 0;
    int N_ = 0;
    int K_ = 0;
    std::size_t workspace_bytes_ = 0;
    cublasLtHandle_t handle_ = nullptr;
    cublasLtMatmulDesc_t op_desc_ = nullptr;
    cublasLtMatrixLayout_t layout_a_ = nullptr;
    cublasLtMatrixLayout_t layout_b_ = nullptr;
    cublasLtMatrixLayout_t layout_c_ = nullptr;
    cublasLtMatmulPreference_t pref_ = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> candidates_;
    int best_idx_ = 0;
    void* d_workspace_ = nullptr;
};

// =============================================================================
// Data Generation & Exact CPU FP64 Reference Spot/Full Checkers
// =============================================================================

void init_fp8_data(
    std::vector<std::uint8_t>& h_A_fp8,
    std::vector<std::uint8_t>& h_B_fp8,
    std::vector<std::uint8_t>& h_A_ue8m0,
    std::vector<std::uint8_t>& h_B_ue8m0,
    int M,
    int N,
    int K,
    std::uint32_t seed) {
    FastRng rng(seed);
    // Pre-build a 256-entry lookup table of valid non-NaN E4M3 bytes in [-2.0, 2.0]
    std::uint8_t fp8_lut[256];
    for (int i = 0; i < 256; ++i) {
        const float v = (static_cast<float>(i) / 127.5f - 1.0f) * 2.0f;
        fp8_lut[i] = float_to_e4m3_byte(v);
    }

    h_A_fp8.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_A_fp8.size(); ++i) {
        h_A_fp8[i] = fp8_lut[rng.next_u32() & 255u];
    }

    h_B_fp8.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_B_fp8.size(); ++i) {
        h_B_fp8[i] = fp8_lut[rng.next_u32() & 255u];
    }

    // Non-trivial UE8M0 scales spanning 2^-2 .. 2^+2 (125..129) to rigorously test block_scale lanes
    const int k_sf = K >> 5;
    h_A_ue8m0.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_A_ue8m0.size(); ++i) {
        h_A_ue8m0[i] = static_cast<std::uint8_t>(125u + (rng.next_u32() % 5u));
    }

    h_B_ue8m0.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_B_ue8m0.size(); ++i) {
        h_B_ue8m0[i] = static_cast<std::uint8_t>(125u + (rng.next_u32() % 5u));
    }
}

void init_nvfp4_data(
    std::vector<std::uint8_t>& h_A_fp4,
    std::vector<std::uint8_t>& h_A_sf,
    std::vector<std::uint8_t>& h_B_fp4,
    std::vector<std::uint8_t>& h_B_sf,
    int M,
    int N,
    int K,
    std::uint32_t seed) {
    FastRng rng(seed);
    // Valid positive UE4M3 scale lookup (range ~0.25 .. 2.0, never NaN, never negative)
    std::uint8_t sf_lut[32];
    for (int i = 0; i < 32; ++i) {
        const float s = 0.25f + (static_cast<float>(i) / 31.0f) * 1.75f;
        sf_lut[i] = float_to_e4m3_byte(s);
    }

    h_A_fp4.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 1));
    for (std::size_t i = 0; i < h_A_fp4.size(); ++i) {
        h_A_fp4[i] = static_cast<std::uint8_t>(rng.next_u32() & 0xFFu);
    }

    h_B_fp4.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 1));
    for (std::size_t i = 0; i < h_B_fp4.size(); ++i) {
        h_B_fp4[i] = static_cast<std::uint8_t>(rng.next_u32() & 0xFFu);
    }

    const int k_sf = K >> 4;
    h_A_sf.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_A_sf.size(); ++i) {
        h_A_sf[i] = sf_lut[rng.next_u32() & 31u];
    }

    h_B_sf.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_B_sf.size(); ++i) {
        h_B_sf[i] = sf_lut[rng.next_u32() & 31u];
    }
}

// Quantize realistic continuous BF16 matrices to NVFP4 block-16 to report quantization fidelity
void test_nvfp4_quantization_fidelity(cudaStream_t stream) {
    constexpr int M = 128, N = 256, K = 512;
    FastRng rng(4242u);
    const float b_scale = 1.0f / std::sqrt(static_cast<float>(K));
    std::vector<float> h_A_f(M * K), h_B_f(N * K);
    float amax_a = 0.0f, amax_b = 0.0f;
    for (float& v : h_A_f) {
        v = rng.next_sym();
        amax_a = std::max(amax_a, std::fabs(v));
    }
    for (float& v : h_B_f) {
        v = rng.next_sym() * b_scale;
        amax_b = std::max(amax_b, std::fabs(v));
    }

    const float ts_a = amax_a / (6.0f * 448.0f);
    const float ts_b = amax_b / (6.0f * 448.0f);
    const float alpha = ts_a * ts_b;

    auto quant_mat = [](const std::vector<float>& src, int rows, int cols, float ts,
                        std::vector<std::uint8_t>& codes, std::vector<std::uint8_t>& scales) {
        const int groups = cols >> 4;
        codes.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols >> 1), 0u);
        scales.assign(static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups), 0u);
        for (int r = 0; r < rows; ++r) {
            for (int g = 0; g < groups; ++g) {
                float bmax = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    bmax = std::max(bmax, std::fabs(src[static_cast<std::size_t>(r) * cols + g * 16 + i]));
                }
                const std::uint8_t sb = float_to_e4m3_byte((bmax / 6.0f) / ts);
                scales[static_cast<std::size_t>(r) * groups + g] = sb;
                const double seff = e4m3_byte_to_double(sb) * static_cast<double>(ts);
                const double inv = (seff > 0.0) ? (1.0 / seff) : 0.0;
                for (int b = 0; b < 8; ++b) {
                    const float v0 = src[static_cast<std::size_t>(r) * cols + g * 16 + 2 * b];
                    const float v1 = src[static_cast<std::size_t>(r) * cols + g * 16 + 2 * b + 1];
                    const std::uint8_t q0 = float_to_e2m1_nibble(static_cast<float>(v0 * inv));
                    const std::uint8_t q1 = float_to_e2m1_nibble(static_cast<float>(v1 * inv));
                    codes[static_cast<std::size_t>(r) * (cols >> 1) + g * 8 + b] =
                        static_cast<std::uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
                }
            }
        }
    };

    std::vector<std::uint8_t> h_Aq, h_As, h_Bq, h_Bs;
    quant_mat(h_A_f, M, K, ts_a, h_Aq, h_As);
    quant_mat(h_B_f, N, K, ts_b, h_Bq, h_Bs);

    std::uint8_t *d_Aq = nullptr, *d_As = nullptr, *d_Bq = nullptr, *d_Bs = nullptr;
    __nv_bfloat16* d_D = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Aq, h_Aq.size()));
    CUDA_CHECK(cudaMalloc(&d_As, h_As.size()));
    CUDA_CHECK(cudaMalloc(&d_Bq, h_Bq.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs, h_Bs.size()));
    CUDA_CHECK(cudaMalloc(&d_D, static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_Aq, h_Aq.data(), h_Aq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As, h_As.data(), h_As.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bq, h_Bq.data(), h_Bq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs, h_Bs.data(), h_Bs.size(), cudaMemcpyHostToDevice));

    gemm_nvfp4_v7_mxf4(d_Aq, d_As, d_Bq, d_Bs, d_D, M, N, K, alpha, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_D(M * N);
    CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, M * N * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    std::vector<double> ref_fp32(M * N, 0.0);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(h_A_f[m * K + k]) * static_cast<double>(h_B_f[n * K + k]);
            }
            ref_fp32[m * N + n] = acc;
        }
    }
    auto fid = qwen4::judge::check_bf16_accuracy(h_D, ref_fp32, 0.96, 0.50, 0.50);
    std::printf("  NVFP4 W4A4 End-to-End Quantization Fidelity vs Unquantized FP32 (128x256x512): cos=%.6f | mean_abs=%.5f | max_abs=%.5f\n",
                fid.cosine_similarity, fid.mean_abs_err, fid.max_abs_err);

    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_Bs));
    CUDA_CHECK(cudaFree(d_Bq));
    CUDA_CHECK(cudaFree(d_As));
    CUDA_CHECK(cudaFree(d_Aq));
}

qwen4::judge::AccuracyReport check_fp8_unit_fp64(
    const std::vector<std::uint8_t>& h_A,
    const std::vector<std::uint8_t>& h_B,
    const std::vector<__nv_bfloat16>& h_D,
    int M,
    int N,
    int K,
    float alpha,
    bool full_check) {
    std::vector<__nv_bfloat16> got;
    std::vector<double> ref;

    if (full_check) {
        const std::size_t total = static_cast<std::size_t>(M) * static_cast<std::size_t>(N);
        got = h_D;
        ref.resize(total);
        for (int m = 0; m < M; ++m) {
            const std::size_t a_off = static_cast<std::size_t>(m) * K;
            for (int n = 0; n < N; ++n) {
                const std::size_t b_off = static_cast<std::size_t>(n) * K;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    acc += e4m3_byte_to_double(h_A[a_off + k]) * e4m3_byte_to_double(h_B[b_off + k]);
                }
                ref[static_cast<std::size_t>(m) * N + n] = acc * static_cast<double>(alpha);
            }
        }
    } else {
        const int samples = std::min(512, M * N);
        got.resize(static_cast<std::size_t>(samples));
        ref.resize(static_cast<std::size_t>(samples));
        std::mt19937 rng(12345u + static_cast<unsigned int>(M + N));
        std::uniform_int_distribution<int> dm(0, M - 1);
        std::uniform_int_distribution<int> dn(0, N - 1);
        for (int s = 0; s < samples; ++s) {
            const int m = dm(rng);
            const int n = dn(rng);
            const std::size_t a_off = static_cast<std::size_t>(m) * K;
            const std::size_t b_off = static_cast<std::size_t>(n) * K;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += e4m3_byte_to_double(h_A[a_off + k]) * e4m3_byte_to_double(h_B[b_off + k]);
            }
            ref[static_cast<std::size_t>(s)] = acc * static_cast<double>(alpha);
            got[static_cast<std::size_t>(s)] = h_D[static_cast<std::size_t>(m) * N + n];
        }
    }
    return qwen4::judge::check_bf16_accuracy(got, ref, 0.9998, 0.02, 0.05);
}

qwen4::judge::AccuracyReport check_mxfp8_fp64(
    const std::vector<std::uint8_t>& h_A,
    const std::vector<std::uint8_t>& h_Asf,
    const std::vector<std::uint8_t>& h_B,
    const std::vector<std::uint8_t>& h_Bsf,
    const std::vector<__nv_bfloat16>& h_D,
    int M,
    int N,
    int K,
    float alpha,
    bool full_check) {
    const int groups = K >> 5;  // K / 32
    auto eval_elem = [&](int m, int n) -> double {
        const std::size_t a_off = static_cast<std::size_t>(m) * K;
        const std::size_t b_off = static_cast<std::size_t>(n) * K;
        const std::size_t as_off = static_cast<std::size_t>(m) * groups;
        const std::size_t bs_off = static_cast<std::size_t>(n) * groups;
        double acc = 0.0;
        for (int g = 0; g < groups; ++g) {
            const double sa = ue8m0_byte_to_double(h_Asf[as_off + g]);
            const double sb = ue8m0_byte_to_double(h_Bsf[bs_off + g]);
            double g_acc = 0.0;
            const int k0 = g << 5;
            for (int i = 0; i < 32; ++i) {
                g_acc += e4m3_byte_to_double(h_A[a_off + k0 + i]) * e4m3_byte_to_double(h_B[b_off + k0 + i]);
            }
            acc += g_acc * sa * sb;
        }
        return acc * static_cast<double>(alpha);
    };

    std::vector<__nv_bfloat16> got;
    std::vector<double> ref;
    if (full_check) {
        got = h_D;
        ref.resize(static_cast<std::size_t>(M) * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                ref[static_cast<std::size_t>(m) * N + n] = eval_elem(m, n);
            }
        }
    } else {
        const int samples = std::min(512, M * N);
        got.resize(static_cast<std::size_t>(samples));
        ref.resize(static_cast<std::size_t>(samples));
        std::mt19937 rng(23456u + static_cast<unsigned int>(M + N));
        std::uniform_int_distribution<int> dm(0, M - 1);
        std::uniform_int_distribution<int> dn(0, N - 1);
        for (int s = 0; s < samples; ++s) {
            const int m = dm(rng);
            const int n = dn(rng);
            ref[static_cast<std::size_t>(s)] = eval_elem(m, n);
            got[static_cast<std::size_t>(s)] = h_D[static_cast<std::size_t>(m) * N + n];
        }
    }
    return qwen4::judge::check_bf16_accuracy(got, ref, 0.9998, 0.02, 0.05);
}

qwen4::judge::AccuracyReport check_nvfp4_fp64(
    const std::vector<std::uint8_t>& h_A,
    const std::vector<std::uint8_t>& h_Asf,
    const std::vector<std::uint8_t>& h_B,
    const std::vector<std::uint8_t>& h_Bsf,
    const std::vector<__nv_bfloat16>& h_D,
    int M,
    int N,
    int K,
    float alpha,
    bool full_check) {
    const int groups = K >> 4;  // K / 16
    const int row_bytes = K >> 1;
    auto eval_elem = [&](int m, int n) -> double {
        const std::size_t a_off = static_cast<std::size_t>(m) * row_bytes;
        const std::size_t b_off = static_cast<std::size_t>(n) * row_bytes;
        const std::size_t as_off = static_cast<std::size_t>(m) * groups;
        const std::size_t bs_off = static_cast<std::size_t>(n) * groups;
        double acc = 0.0;
        for (int g = 0; g < groups; ++g) {
            const double sa = e4m3_byte_to_double(h_Asf[as_off + g]);
            const double sb = e4m3_byte_to_double(h_Bsf[bs_off + g]);
            double g_acc = 0.0;
            const int b0 = g * 8;
            for (int b = 0; b < 8; ++b) {
                const std::uint8_t pa = h_A[a_off + b0 + b];
                const std::uint8_t pb = h_B[b_off + b0 + b];
                g_acc += kE2m1Table[pa & 0xFu] * kE2m1Table[pb & 0xFu] +
                         kE2m1Table[(pa >> 4) & 0xFu] * kE2m1Table[(pb >> 4) & 0xFu];
            }
            acc += g_acc * sa * sb;
        }
        return acc * static_cast<double>(alpha);
    };

    std::vector<__nv_bfloat16> got;
    std::vector<double> ref;
    if (full_check) {
        got = h_D;
        ref.resize(static_cast<std::size_t>(M) * N);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                ref[static_cast<std::size_t>(m) * N + n] = eval_elem(m, n);
            }
        }
    } else {
        const int samples = std::min(512, M * N);
        got.resize(static_cast<std::size_t>(samples));
        ref.resize(static_cast<std::size_t>(samples));
        std::mt19937 rng(34567u + static_cast<unsigned int>(M + N));
        std::uniform_int_distribution<int> dm(0, M - 1);
        std::uniform_int_distribution<int> dn(0, N - 1);
        for (int s = 0; s < samples; ++s) {
            const int m = dm(rng);
            const int n = dn(rng);
            ref[static_cast<std::size_t>(s)] = eval_elem(m, n);
            got[static_cast<std::size_t>(s)] = h_D[static_cast<std::size_t>(m) * N + n];
        }
    }
    return qwen4::judge::check_bf16_accuracy(got, ref, 0.9998, 0.02, 0.05);
}

inline double calc_tflops(int M, int N, int K, double time_us) {
    if (time_us <= 0.0) return 0.0;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops * 1e-12) / (time_us * 1e-6);
}

bool run_edge_case_checks(cudaStream_t stream) {
    // M=137, N=263, K=192 exercises: odd M/N, non-multiple-of-128 K (K%64==0, K%128==64)
    constexpr int M = 137, N = 263, K = 192;
    const float alpha = 1.0f / std::sqrt(static_cast<float>(K));

    std::vector<std::uint8_t> h_A8, h_B8, h_As8, h_Bs8;
    init_fp8_data(h_A8, h_B8, h_As8, h_Bs8, M, N, K, 8881u);

    std::vector<std::uint8_t> h_A4, h_As4, h_B4, h_Bs4;
    init_nvfp4_data(h_A4, h_As4, h_B4, h_Bs4, M, N, K, 9991u);

    std::uint8_t *d_A8 = nullptr, *d_B8 = nullptr, *d_As8 = nullptr, *d_Bs8 = nullptr;
    std::uint8_t *d_A4 = nullptr, *d_B4 = nullptr, *d_As4 = nullptr, *d_Bs4 = nullptr;
    __nv_bfloat16* d_D = nullptr;
    const std::size_t bytes_D = static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16);

    CUDA_CHECK(cudaMalloc(&d_A8, h_A8.size()));
    CUDA_CHECK(cudaMalloc(&d_B8, h_B8.size()));
    CUDA_CHECK(cudaMalloc(&d_As8, h_As8.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs8, h_Bs8.size()));
    CUDA_CHECK(cudaMalloc(&d_A4, h_A4.size()));
    CUDA_CHECK(cudaMalloc(&d_B4, h_B4.size()));
    CUDA_CHECK(cudaMalloc(&d_As4, h_As4.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs4, h_Bs4.size()));
    CUDA_CHECK(cudaMalloc(&d_D, bytes_D));

    CUDA_CHECK(cudaMemcpy(d_A8, h_A8.data(), h_A8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B8, h_B8.data(), h_B8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As8, h_As8.data(), h_As8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs8, h_Bs8.data(), h_Bs8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A4, h_A4.data(), h_A4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B4, h_B4.data(), h_B4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As4, h_As4.data(), h_As4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs4, h_Bs4.data(), h_Bs4.size(), cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> h_D(M * N);
    auto run_fetch = [&](auto&& launch) {
        CUDA_CHECK(cudaMemset(d_D, 0xFF, bytes_D));
        launch();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, bytes_D, cudaMemcpyDeviceToHost));
    };

    std::printf("\n====================================================================================================================\n");
    std::printf("Edge-Case Full-Matrix Correctness Checks (M=%d, N=%d, K=%d — ALL %d elements vs Exact CPU FP64)\n",
                M, N, K, M * N);
    std::printf("--------------------------------------------------------------------------------------------------------------------\n");

    run_fetch([&]() { gemm_fp8_v6_mxf8_unit(d_A8, d_B8, d_D, M, N, K, alpha, stream); });
    auto rep_v6a = check_fp8_unit_fp64(h_A8, h_B8, h_D, M, N, K, alpha, true);
    std::printf("  2.7 v6a 2x FP8 Unit-Scale    | max_abs=%.6f | mean_abs=%.6f | cos=%.7f | %s\n",
                rep_v6a.max_abs_err, rep_v6a.mean_abs_err, rep_v6a.cosine_similarity,
                rep_v6a.pass ? "PASS" : "FAIL");

    run_fetch([&]() { gemm_mxfp8_v6_blockscaled(d_A8, d_As8, d_B8, d_Bs8, d_D, M, N, K, alpha, stream); });
    auto rep_v6b = check_mxfp8_fp64(h_A8, h_As8, h_B8, h_Bs8, h_D, M, N, K, alpha, true);
    std::printf("  2.7 v6b MXFP8 Block-Scaled   | max_abs=%.6f | mean_abs=%.6f | cos=%.7f | %s\n",
                rep_v6b.max_abs_err, rep_v6b.mean_abs_err, rep_v6b.cosine_similarity,
                rep_v6b.pass ? "PASS" : "FAIL");

    run_fetch([&]() { gemm_nvfp4_v7_mxf4(d_A4, d_As4, d_B4, d_Bs4, d_D, M, N, K, alpha, stream); });
    auto rep_v7 = check_nvfp4_fp64(h_A4, h_As4, h_B4, h_Bs4, h_D, M, N, K, alpha, true);
    std::printf("  2.8 v7  NVFP4 W4A4 (mxf4)    | max_abs=%.6f | mean_abs=%.6f | cos=%.7f | %s\n",
                rep_v7.max_abs_err, rep_v7.mean_abs_err, rep_v7.cosine_similarity,
                rep_v7.pass ? "PASS" : "FAIL");

    test_nvfp4_quantization_fidelity(stream);

    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_Bs4));
    CUDA_CHECK(cudaFree(d_As4));
    CUDA_CHECK(cudaFree(d_B4));
    CUDA_CHECK(cudaFree(d_A4));
    CUDA_CHECK(cudaFree(d_Bs8));
    CUDA_CHECK(cudaFree(d_As8));
    CUDA_CHECK(cudaFree(d_B8));
    CUDA_CHECK(cudaFree(d_A8));

    return rep_v6a.pass && rep_v6b.pass && rep_v7.pass;
}

void run_ncu_mode(const std::vector<GemmShape>& shapes) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    for (const auto& sp : shapes) {
        std::vector<std::uint8_t> h_A8, h_B8, h_As8, h_Bs8, h_A4, h_As4, h_B4, h_Bs4;
        init_fp8_data(h_A8, h_B8, h_As8, h_Bs8, sp.M, sp.N, sp.K, 101u + static_cast<std::uint32_t>(sp.M));
        init_nvfp4_data(h_A4, h_As4, h_B4, h_Bs4, sp.M, sp.N, sp.K, 202u + static_cast<std::uint32_t>(sp.M));

        std::uint8_t *d_A8 = nullptr, *d_B8 = nullptr, *d_As8 = nullptr, *d_Bs8 = nullptr;
        std::uint8_t *d_A4 = nullptr, *d_B4 = nullptr, *d_As4 = nullptr, *d_Bs4 = nullptr;
        __nv_bfloat16* d_D = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A8, h_A8.size()));
        CUDA_CHECK(cudaMalloc(&d_B8, h_B8.size()));
        CUDA_CHECK(cudaMalloc(&d_As8, h_As8.size()));
        CUDA_CHECK(cudaMalloc(&d_Bs8, h_Bs8.size()));
        CUDA_CHECK(cudaMalloc(&d_A4, h_A4.size()));
        CUDA_CHECK(cudaMalloc(&d_B4, h_B4.size()));
        CUDA_CHECK(cudaMalloc(&d_As4, h_As4.size()));
        CUDA_CHECK(cudaMalloc(&d_Bs4, h_Bs4.size()));
        CUDA_CHECK(cudaMalloc(&d_D, static_cast<std::size_t>(sp.M) * sp.N * sizeof(__nv_bfloat16)));

        CUDA_CHECK(cudaMemcpy(d_A8, h_A8.data(), h_A8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B8, h_B8.data(), h_B8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_As8, h_As8.data(), h_As8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Bs8, h_Bs8.data(), h_Bs8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_A4, h_A4.data(), h_A4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B4, h_B4.data(), h_B4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_As4, h_As4.data(), h_As4.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Bs4, h_Bs4.data(), h_Bs4.size(), cudaMemcpyHostToDevice));

        const float alpha = 1.0f / std::sqrt(static_cast<float>(sp.K));
        flusher.flush(stream);
        gemm_fp8_v6_mxf8_unit(d_A8, d_B8, d_D, sp.M, sp.N, sp.K, alpha, stream);
        flusher.flush(stream);
        gemm_mxfp8_v6_blockscaled(d_A8, d_As8, d_B8, d_Bs8, d_D, sp.M, sp.N, sp.K, alpha, stream);
        flusher.flush(stream);
        gemm_nvfp4_v7_mxf4(d_A4, d_As4, d_B4, d_Bs4, d_D, sp.M, sp.N, sp.K, alpha, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::printf("[NCU-MODE] Executed v6a/v6b/v7 (%s: %dx%dx%d)\n", sp.tag, sp.M, sp.N, sp.K);

        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_Bs4));
        CUDA_CHECK(cudaFree(d_As4));
        CUDA_CHECK(cudaFree(d_B4));
        CUDA_CHECK(cudaFree(d_A4));
        CUDA_CHECK(cudaFree(d_Bs8));
        CUDA_CHECK(cudaFree(d_As8));
        CUDA_CHECK(cudaFree(d_B8));
        CUDA_CHECK(cudaFree(d_A8));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

bool benchmark_shape(
    const GemmShape& sp,
    const qwen4::judge::L2Flusher& flusher,
    cudaStream_t stream) {
    const float alpha_fp8 = 1.0f / std::sqrt(static_cast<float>(sp.K));
    const float alpha_fp4 = 1.0f / (6.0f * std::sqrt(static_cast<float>(sp.K)));

    std::vector<std::uint8_t> h_A8, h_B8, h_As8, h_Bs8;
    init_fp8_data(h_A8, h_B8, h_As8, h_Bs8, sp.M, sp.N, sp.K,
                  2026u + static_cast<std::uint32_t>(sp.M) * 19u + static_cast<std::uint32_t>(sp.N));

    std::vector<std::uint8_t> h_A4, h_As4, h_B4, h_Bs4;
    init_nvfp4_data(h_A4, h_As4, h_B4, h_Bs4, sp.M, sp.N, sp.K,
                    4052u + static_cast<std::uint32_t>(sp.M) * 29u + static_cast<std::uint32_t>(sp.N));

    const std::size_t num_D = static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N);
    const std::size_t bytes_D = num_D * sizeof(__nv_bfloat16);

    std::uint8_t *d_A8 = nullptr, *d_B8 = nullptr, *d_As8 = nullptr, *d_Bs8 = nullptr;
    std::uint8_t *d_A4 = nullptr, *d_B4 = nullptr, *d_As4 = nullptr, *d_Bs4 = nullptr;
    __nv_bfloat16 *d_D = nullptr, *d_ref_cb = nullptr;

    CUDA_CHECK(cudaMalloc(&d_A8, h_A8.size()));
    CUDA_CHECK(cudaMalloc(&d_B8, h_B8.size()));
    CUDA_CHECK(cudaMalloc(&d_As8, h_As8.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs8, h_Bs8.size()));
    CUDA_CHECK(cudaMalloc(&d_A4, h_A4.size()));
    CUDA_CHECK(cudaMalloc(&d_B4, h_B4.size()));
    CUDA_CHECK(cudaMalloc(&d_As4, h_As4.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs4, h_Bs4.size()));
    CUDA_CHECK(cudaMalloc(&d_D, bytes_D));
    CUDA_CHECK(cudaMalloc(&d_ref_cb, bytes_D));

    CUDA_CHECK(cudaMemcpy(d_A8, h_A8.data(), h_A8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B8, h_B8.data(), h_B8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As8, h_As8.data(), h_As8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs8, h_Bs8.data(), h_Bs8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A4, h_A4.data(), h_A4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B4, h_B4.data(), h_B4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As4, h_As4.data(), h_As4.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs4, h_Bs4.data(), h_Bs4.size(), cudaMemcpyHostToDevice));

    // Live cuBLASLt 12.8 FP8 referee
    CublasLtGemmFp8 cb_fp8(sp.M, sp.N, sp.K);
    cb_fp8.select_best_algo(d_A8, d_B8, d_ref_cb, alpha_fp8, flusher, stream);

    CUDA_CHECK(cudaMemset(d_ref_cb, 0xFF, bytes_D));
    cb_fp8.run(d_A8, d_B8, d_ref_cb, alpha_fp8, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_ref_cb(num_D);
    CUDA_CHECK(cudaMemcpy(h_ref_cb.data(), d_ref_cb, bytes_D, cudaMemcpyDeviceToHost));

    std::vector<__nv_bfloat16> h_got(num_D);
    auto run_fetch = [&](auto&& fn) {
        CUDA_CHECK(cudaMemset(d_D, 0xFF, bytes_D));
        fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_D, bytes_D, cudaMemcpyDeviceToHost));
    };

    auto launch_cb_fp8 = [&](cudaStream_t s) { cb_fp8.run(d_A8, d_B8, d_ref_cb, alpha_fp8, s); };
    auto launch_v6a = [&](cudaStream_t s) { gemm_fp8_v6_mxf8_unit(d_A8, d_B8, d_D, sp.M, sp.N, sp.K, alpha_fp8, s); };
    auto launch_v6b = [&](cudaStream_t s) {
        gemm_mxfp8_v6_blockscaled(d_A8, d_As8, d_B8, d_Bs8, d_D, sp.M, sp.N, sp.K, alpha_fp8, s);
    };
    auto launch_v7 = [&](cudaStream_t s) {
        gemm_nvfp4_v7_mxf4(d_A4, d_As4, d_B4, d_Bs4, d_D, sp.M, sp.N, sp.K, alpha_fp4, s);
    };

    // Accuracy checks
    run_fetch(launch_v6a);
    auto acc_v6a_cb = qwen4::judge::check_bf16_vs_bf16(h_got, h_ref_cb);
    auto acc_v6a_fp64 = check_fp8_unit_fp64(h_A8, h_B8, h_got, sp.M, sp.N, sp.K, alpha_fp8, false);
    const bool pass_v6a = acc_v6a_cb.pass && acc_v6a_fp64.pass;

    run_fetch(launch_v6b);
    auto acc_v6b_fp64 = check_mxfp8_fp64(h_A8, h_As8, h_B8, h_Bs8, h_got, sp.M, sp.N, sp.K, alpha_fp8, false);
    const bool pass_v6b = acc_v6b_fp64.pass;

    run_fetch(launch_v7);
    auto acc_v7_fp64 = check_nvfp4_fp64(h_A4, h_As4, h_B4, h_Bs4, h_got, sp.M, sp.N, sp.K, alpha_fp4, false);
    const bool pass_v7 = acc_v7_fp64.pass;

    // Cold L2 CUDA Graph benchmarks
    const double total_flops = 2.0 * static_cast<double>(sp.M) * static_cast<double>(sp.N) * static_cast<double>(sp.K);
    const int graph_iters = (total_flops >= 5e10) ? 20 : 40;
    const int warmup = 6;

    auto t_cb_fp8 = qwen4::judge::measure_cold_l2_graph(launch_cb_fp8, flusher, stream, warmup, graph_iters);
    auto t_v6a = qwen4::judge::measure_cold_l2_graph(launch_v6a, flusher, stream, warmup, graph_iters);
    auto t_v6b = qwen4::judge::measure_cold_l2_graph(launch_v6b, flusher, stream, warmup, graph_iters);
    auto t_v7 = qwen4::judge::measure_cold_l2_graph(launch_v7, flusher, stream, warmup, graph_iters);

    const double tf_cb_fp8 = calc_tflops(sp.M, sp.N, sp.K, t_cb_fp8.median_us);
    const double tf_v6a = calc_tflops(sp.M, sp.N, sp.K, t_v6a.median_us);
    const double tf_v6b = calc_tflops(sp.M, sp.N, sp.K, t_v6b.median_us);
    const double tf_v7 = calc_tflops(sp.M, sp.N, sp.K, t_v7.median_us);

    std::printf("\n========================================================================================================================================\n");
    std::printf("Shape: %s | M=%d, N=%d, K=%d (%.2f GFLOPs) | cuBLASLt FP8 algo=%d/%d | QuACK targets: FP8 %.2f TF, NVFP4 %.2f TF\n",
                sp.tag, sp.M, sp.N, sp.K, total_flops * 1e-9,
                cb_fp8.best_candidate_idx(), cb_fp8.num_candidates(),
                sp.quack_fp8_ref_tf, sp.quack_nvfp4_ref_tf);
    std::printf("----------------------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("  %-30s | %9s | %9s | %9s | %10s | %10s | %9s | %9s | %s\n",
                "Variant", "ColdMed", "ColdMin", "TFLOPS", "vs cuB-FP8", "vs Ceiling", "MaxAbs", "CosSim", "Gate");
    std::printf("  -------------------------------+-----------+-----------+-----------+------------+------------+-----------+-----------+-----\n");

    std::printf("  %-30s | %6.1f us | %6.1f us | %6.2f TF | %9s | %6.2f%%*   | %9s | %9s | %s\n",
                "cuBLASLt 12.8 FP8 (Referee)",
                t_cb_fp8.median_us, t_cb_fp8.min_us, tf_cb_fp8, "100.0%",
                (tf_cb_fp8 / qwen4::hw::kTflopsFp8Quack) * 100.0,
                "0.000000", "1.0000000", "REF");

    std::printf("  %-30s | %6.1f us | %6.1f us | %6.2f TF | %8.2f%% | %6.2f%%*   | %9.6f | %9.7f | %s\n",
                "2.7 v6a 2x FP8 (mxf8 unit)",
                t_v6a.median_us, t_v6a.min_us, tf_v6a,
                (tf_v6a / tf_cb_fp8) * 100.0,
                (tf_v6a / qwen4::hw::kTflopsFp8Quack) * 100.0,
                acc_v6a_cb.max_abs_err, acc_v6a_cb.cosine_similarity,
                pass_v6a ? "PASS" : "FAIL");

    std::printf("  %-30s | %6.1f us | %6.1f us | %6.2f TF | %8.2f%% | %6.2f%%*   | %9.6f | %9.7f | %s\n",
                "2.7 v6b MXFP8 (per-32 UE8M0)",
                t_v6b.median_us, t_v6b.min_us, tf_v6b,
                (tf_v6b / tf_cb_fp8) * 100.0,
                (tf_v6b / qwen4::hw::kTflopsFp8Quack) * 100.0,
                acc_v6b_fp64.max_abs_err, acc_v6b_fp64.cosine_similarity,
                pass_v6b ? "PASS" : "FAIL");

    std::printf("  %-30s | %6.1f us | %6.1f us | %6.2f TF | %8.2f%% | %6.2f%%**  | %9.6f | %9.7f | %s\n",
                "2.8 v7  NVFP4 W4A4 (mxf4)",
                t_v7.median_us, t_v7.min_us, tf_v7,
                (tf_v7 / tf_cb_fp8) * 100.0,
                (tf_v7 / qwen4::hw::kTflopsNvfp4CublasLt) * 100.0,
                acc_v7_fp64.max_abs_err, acc_v7_fp64.cosine_similarity,
                pass_v7 ? "PASS" : "FAIL");

    std::printf("  (*FP8 ceiling = QuACK %.2f TF; **NVFP4 ceiling = cuBLASLt %.2f TF, QuACK 309.43 TF)\n",
                qwen4::hw::kTflopsFp8Quack, qwen4::hw::kTflopsNvfp4CublasLt);

    CUDA_CHECK(cudaFree(d_ref_cb));
    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_Bs4));
    CUDA_CHECK(cudaFree(d_As4));
    CUDA_CHECK(cudaFree(d_B4));
    CUDA_CHECK(cudaFree(d_A4));
    CUDA_CHECK(cudaFree(d_Bs8));
    CUDA_CHECK(cudaFree(d_As8));
    CUDA_CHECK(cudaFree(d_B8));
    CUDA_CHECK(cudaFree(d_A8));

    return pass_v6a && pass_v6b && pass_v7;
}

}  // namespace

int main(int argc, char** argv) {
    bool ncu_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) {
            ncu_mode = true;
        }
    }

    const std::vector<GemmShape> shapes = {
        {"Qwen4 Prefill Mid", 512, 2048, 2048, 159.34, 282.99},
        {"Qwen4 Prefill Large", 2048, 2048, 2048, 77.36, 154.90},
        {"Peak Compute Ceiling", 4096, 4096, 4096, 168.84, 309.43},
    };

    if (ncu_mode) {
        run_ncu_mode(shapes);
        return EXIT_SUCCESS;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("========================================================================================================================================\n");
    std::printf("qwen4-sm120 Level-2 Milestone B Judge (2.7 2x FP8 & 2.8 Native NVFP4 W4A4, Zero cuBLAS)\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2) | Ceilings: FP8 %.2f TF (QuACK), NVFP4 %.2f TF (cuBLASLt)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                qwen4::hw::kTflopsFp8Quack, qwen4::hw::kTflopsNvfp4CublasLt);
    std::printf("========================================================================================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    bool all_pass = run_edge_case_checks(stream);
    for (const auto& sp : shapes) {
        if (!benchmark_shape(sp, flusher, stream)) {
            all_pass = false;
        }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));

    std::printf("\n========================================================================================================================================\n");
    std::printf("MILESTONE B OVERALL GATE (2.7 2x FP8 & 2.8 NVFP4 W4A4): %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("========================================================================================================================================\n");
    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
