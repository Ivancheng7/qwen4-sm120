#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemm.cuh"
#include "../kernels/gemm_nvfp4_wb.cuh"

#include <cublasLt.h>
#include <cuda_fp4.h>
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
#include <vector>

namespace {

struct GemmShape {
    const char* tag;
    int M;
    int N;
    int K;
};

constexpr double kE2m1Table[16] = {
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

inline double e4m3_byte_to_double(std::uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int exp = (b >> 3) & 0xF;
    const int mant = b & 0x7;
    if (exp == 15 && mant == 7) return std::numeric_limits<double>::quiet_NaN();
    double mag = (exp == 0) ? (static_cast<double>(mant) / 512.0)
                            : ((1.0 + static_cast<double>(mant) / 8.0) * std::ldexp(1.0, exp - 7));
    return sign ? -mag : mag;
}

inline std::uint8_t float_to_e4m3_byte(float v) {
    const float clamped = std::max(-448.0f, std::min(448.0f, v));
    __nv_fp8_e4m3 q(clamped);
    return static_cast<std::uint8_t>(q.__x);
}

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
};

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
    std::uint8_t sf_lut[32];
    for (int i = 0; i < 32; ++i) {
        const float s = 0.25f + (static_cast<float>(i) / 31.0f) * 1.75f;
        sf_lut[i] = float_to_e4m3_byte(s);
    }

    h_A_fp4.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K >> 1));
    for (std::size_t i = 0; i < h_A_fp4.size(); ++i) h_A_fp4[i] = static_cast<std::uint8_t>(rng.next_u32() & 0xFFu);

    h_B_fp4.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K >> 1));
    for (std::size_t i = 0; i < h_B_fp4.size(); ++i) h_B_fp4[i] = static_cast<std::uint8_t>(rng.next_u32() & 0xFFu);

    const int k_sf = K >> 4;
    h_A_sf.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_A_sf.size(); ++i) h_A_sf[i] = sf_lut[rng.next_u32() & 31u];

    h_B_sf.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(k_sf));
    for (std::size_t i = 0; i < h_B_sf.size(); ++i) h_B_sf[i] = sf_lut[rng.next_u32() & 31u];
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
    const int groups = K >> 4;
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
        const int samples = std::min(1024, M * N);
        got.resize(static_cast<std::size_t>(samples));
        ref.resize(static_cast<std::size_t>(samples));
        std::mt19937 rng(34567u + static_cast<unsigned int>(M + N + K));
        std::uniform_int_distribution<int> dm(0, M - 1);
        std::uniform_int_distribution<int> dn(0, N - 1);
        for (int s = 0; s < samples; ++s) {
            const int m = dm(rng);
            const int n = dn(rng);
            ref[static_cast<std::size_t>(s)] = eval_elem(m, n);
            got[static_cast<std::size_t>(s)] = h_D[static_cast<std::size_t>(m) * N + n];
        }
    }
    return qwen4::judge::check_bf16_accuracy(got, ref, 0.9999, 0.05, 0.25);
}

inline double calc_tflops(int M, int N, int K, double time_us) {
    if (time_us <= 0.0) return 0.0;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops * 1e-12) / (time_us * 1e-6);
}

// =============================================================================
// Live cuBLASLt 12.8 NVFP4 Referee (strictly isolated in bench/)
// =============================================================================
class CublasLtGemmNvfp4 {
public:
    CublasLtGemmNvfp4(int M, int N, int K, std::size_t ws_bytes = 64ULL * 1024ULL * 1024ULL)
        : M_(M), N_(N), K_(K), ws_bytes_(ws_bytes) {
        CUBLAS_CHECK(cublasLtCreate(&handle_));
        CUDA_CHECK(cudaMalloc(&d_ws_, ws_bytes_));

        auto round_up = [](std::size_t x, std::size_t m) { return ((x + m - 1) / m) * m; };
        const std::size_t sa_bytes = round_up(M_, 128) * round_up((K_ + 15) / 16, 4);
        const std::size_t sb_bytes = round_up(N_, 128) * round_up((K_ + 15) / 16, 4);
        CUDA_CHECK(cudaMalloc(&d_sfA_, sa_bytes));
        CUDA_CHECK(cudaMalloc(&d_sfB_, sb_bytes));
        CUDA_CHECK(cudaMemset(d_sfA_, 0x38, sa_bytes));  // 1.0 in E4M3
        CUDA_CHECK(cudaMemset(d_sfB_, 0x38, sb_bytes));

        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op_desc_, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t trans_a = CUBLAS_OP_T;
        cublasOperation_t trans_b = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)));

        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sfB_, sizeof(d_sfB_)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op_desc_, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sfA_, sizeof(d_sfA_)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_a_, CUDA_R_4F_E2M1, K_, N_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_b_, CUDA_R_4F_E2M1, K_, M_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_c_, CUDA_R_16BF, N_, M_, N_));

        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes_, sizeof(ws_bytes_)));

        constexpr int kMaxCand = 16;
        candidates_.resize(kMaxCand);
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            handle_, op_desc_, layout_a_, layout_b_, layout_c_, layout_c_,
            pref_, kMaxCand, candidates_.data(), &returned));
        if (returned <= 0) {
            std::fprintf(stderr, "[CUBLAS ERROR] No NVFP4 heuristic for %dx%dx%d\n", M_, N_, K_);
            std::exit(EXIT_FAILURE);
        }
        candidates_.resize(static_cast<std::size_t>(returned));
        best_idx_ = 0;
    }

    ~CublasLtGemmNvfp4() {
        if (pref_) cublasLtMatmulPreferenceDestroy(pref_);
        if (layout_c_) cublasLtMatrixLayoutDestroy(layout_c_);
        if (layout_b_) cublasLtMatrixLayoutDestroy(layout_b_);
        if (layout_a_) cublasLtMatrixLayoutDestroy(layout_a_);
        if (op_desc_) cublasLtMatmulDescDestroy(op_desc_);
        if (d_sfB_) cudaFree(d_sfB_);
        if (d_sfA_) cudaFree(d_sfA_);
        if (d_ws_) cudaFree(d_ws_);
        if (handle_) cublasLtDestroy(handle_);
    }

    void select_best_algo(
        const std::uint8_t* d_A,
        const std::uint8_t* d_B,
        __nv_bfloat16* d_D,
        float alpha,
        const qwen4::judge::L2Flusher& flusher,
        cudaStream_t stream) {
        double best_us = std::numeric_limits<double>::max();
        int best = 0;
        for (int idx = 0; idx < static_cast<int>(candidates_.size()); ++idx) {
            best_idx_ = idx;
            auto st = qwen4::judge::measure_cold_l2_events(
                [&](cudaStream_t s) { run(d_A, d_B, d_D, alpha, s); },
                flusher, stream, 1, 6);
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
            handle_, op_desc_, &alpha,
            d_B, layout_a_, d_A, layout_b_,
            &beta, d_D, layout_c_, d_D, layout_c_,
            &candidates_[static_cast<std::size_t>(best_idx_)].algo,
            d_ws_, ws_bytes_, stream));
    }

    int best_idx() const { return best_idx_; }
    int num_cands() const { return static_cast<int>(candidates_.size()); }

private:
    int M_, N_, K_;
    std::size_t ws_bytes_;
    cublasLtHandle_t handle_ = nullptr;
    cublasLtMatmulDesc_t op_desc_ = nullptr;
    cublasLtMatrixLayout_t layout_a_ = nullptr;
    cublasLtMatrixLayout_t layout_b_ = nullptr;
    cublasLtMatrixLayout_t layout_c_ = nullptr;
    cublasLtMatmulPreference_t pref_ = nullptr;
    std::vector<cublasLtMatmulHeuristicResult_t> candidates_;
    int best_idx_ = 0;
    void* d_ws_ = nullptr;
    void* d_sfA_ = nullptr;
    void* d_sfB_ = nullptr;
};

bool run_adversarial_check(int M, int N, int K, const char* label, cudaStream_t stream) {
    const float alpha = 1.0f / (6.0f * std::sqrt(static_cast<float>(K)));
    std::vector<std::uint8_t> h_A, h_As, h_B, h_Bs;
    init_nvfp4_data(h_A, h_As, h_B, h_Bs, M, N, K, 9991u + static_cast<std::uint32_t>(K));

    std::uint8_t *d_A = nullptr, *d_As = nullptr, *d_B = nullptr, *d_Bs = nullptr;
    __nv_bfloat16* d_D = nullptr;
    const std::size_t bytes_D = static_cast<std::size_t>(M) * N * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_As, h_As.size()));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs, h_Bs.size()));
    CUDA_CHECK(cudaMalloc(&d_D, bytes_D));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As, h_As.data(), h_As.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs, h_Bs.data(), h_Bs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_D, 0xFF, bytes_D));

    gemm_nvfp4_wb(d_A, d_As, d_B, d_Bs, d_D, M, N, K, alpha, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_D(static_cast<std::size_t>(M) * N);
    CUDA_CHECK(cudaMemcpy(h_D.data(), d_D, bytes_D, cudaMemcpyDeviceToHost));

    auto rep = check_nvfp4_fp64(h_A, h_As, h_B, h_Bs, h_D, M, N, K, alpha, true);
    std::printf("  %-34s (%dx%dx%d, ALL %d elems) | max_abs=%.6f | mean_abs=%.6f | cos=%.7f | %s\n",
                label, M, N, K, M * N, rep.max_abs_err, rep.mean_abs_err, rep.cosine_similarity,
                rep.pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_Bs));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_As));
    CUDA_CHECK(cudaFree(d_A));
    return rep.pass;
}

bool benchmark_shape(const GemmShape& sp, const qwen4::judge::L2Flusher& flusher, cudaStream_t stream) {
    const float alpha = 1.0f / (6.0f * std::sqrt(static_cast<float>(sp.K)));
    std::vector<std::uint8_t> h_A, h_As, h_B, h_Bs;
    init_nvfp4_data(h_A, h_As, h_B, h_Bs, sp.M, sp.N, sp.K,
                    4052u + static_cast<std::uint32_t>(sp.M) * 29u + static_cast<std::uint32_t>(sp.N));

    const std::size_t num_D = static_cast<std::size_t>(sp.M) * sp.N;
    const std::size_t bytes_D = num_D * sizeof(__nv_bfloat16);

    std::uint8_t *d_A = nullptr, *d_As = nullptr, *d_B = nullptr, *d_Bs = nullptr;
    __nv_bfloat16 *d_D_v7 = nullptr, *d_D_wb = nullptr, *d_D_cb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
    CUDA_CHECK(cudaMalloc(&d_As, h_As.size()));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size()));
    CUDA_CHECK(cudaMalloc(&d_Bs, h_Bs.size()));
    CUDA_CHECK(cudaMalloc(&d_D_v7, bytes_D));
    CUDA_CHECK(cudaMalloc(&d_D_wb, bytes_D));
    CUDA_CHECK(cudaMalloc(&d_D_cb, bytes_D));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_As, h_As.data(), h_As.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_Bs, h_Bs.data(), h_Bs.size(), cudaMemcpyHostToDevice));

    // Accuracy checks: wb vs exact CPU FP64 AND wb vs v7 element-by-element!
    CUDA_CHECK(cudaMemset(d_D_v7, 0xFF, bytes_D));
    CUDA_CHECK(cudaMemset(d_D_wb, 0xFF, bytes_D));
    gemm_nvfp4_v7_mxf4(d_A, d_As, d_B, d_Bs, d_D_v7, sp.M, sp.N, sp.K, alpha, stream);
    gemm_nvfp4_wb(d_A, d_As, d_B, d_Bs, d_D_wb, sp.M, sp.N, sp.K, alpha, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_v7(num_D), h_wb(num_D);
    CUDA_CHECK(cudaMemcpy(h_v7.data(), d_D_v7, bytes_D, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_wb.data(), d_D_wb, bytes_D, cudaMemcpyDeviceToHost));

    auto acc_fp64 = check_nvfp4_fp64(h_A, h_As, h_B, h_Bs, h_wb, sp.M, sp.N, sp.K, alpha, false);
    auto acc_vs_v7 = qwen4::judge::check_bf16_vs_bf16(h_wb, h_v7);
    const bool pass = acc_fp64.pass && (acc_vs_v7.cosine_similarity >= 0.9999);

    // Live cuBLASLt NVFP4 referee
    CublasLtGemmNvfp4 cb(sp.M, sp.N, sp.K);
    cb.select_best_algo(d_A, d_B, d_D_cb, alpha, flusher, stream);

    const double total_flops = 2.0 * static_cast<double>(sp.M) * sp.N * sp.K;
    const int graph_iters = (total_flops >= 5e10) ? 20 : 40;
    const int warmup = 6;

    auto launch_v7 = [&](cudaStream_t s) { gemm_nvfp4_v7_mxf4(d_A, d_As, d_B, d_Bs, d_D_v7, sp.M, sp.N, sp.K, alpha, s); };
    auto launch_wb = [&](cudaStream_t s) { gemm_nvfp4_wb(d_A, d_As, d_B, d_Bs, d_D_wb, sp.M, sp.N, sp.K, alpha, s); };
    auto launch_cb = [&](cudaStream_t s) { cb.run(d_A, d_B, d_D_cb, alpha, s); };

    auto t_v7 = qwen4::judge::measure_cold_l2_graph(launch_v7, flusher, stream, warmup, graph_iters);
    auto t_wb = qwen4::judge::measure_cold_l2_graph(launch_wb, flusher, stream, warmup, graph_iters);
    auto t_cb = qwen4::judge::measure_cold_l2_graph(launch_cb, flusher, stream, warmup, graph_iters);

    const double tf_v7 = calc_tflops(sp.M, sp.N, sp.K, t_v7.median_us);
    const double tf_wb = calc_tflops(sp.M, sp.N, sp.K, t_wb.median_us);
    const double tf_cb = calc_tflops(sp.M, sp.N, sp.K, t_cb.median_us);

    std::printf("\n==================================================================================================================================\n");
    std::printf("Shape: %s | M=%d, N=%d, K=%d (%.2f GFLOPs) | cuBLASLt NVFP4 algo=%d/%d\n",
                sp.tag, sp.M, sp.N, sp.K, total_flops * 1e-9, cb.best_idx(), cb.num_cands());
    std::printf("----------------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("  %-28s | %9s | %9s | %9s | %9s | %9s | %9s | %9s | %s\n",
                "Variant", "ColdMed", "ColdMin", "TFLOPS", "vs v7", "vs cuBLT", "MaxAbs", "CosSim", "Gate");
    std::printf("  -----------------------------+-----------+-----------+-----------+-----------+-----------+-----------+-----------+-----\n");
    std::printf("  %-28s | %6.1f us | %6.1f us | %6.2f TF | %8.2fx | %7.2f%% | %9s | %9s | %s\n",
                "cuBLASLt 12.8 NVFP4 (Ref)", t_cb.median_us, t_cb.min_us, tf_cb,
                tf_cb / tf_v7, 100.0, "-", "-", "REF");
    std::printf("  %-28s | %6.1f us | %6.1f us | %6.2f TF | %8.2fx | %7.2f%% | %9s | %9s | %s\n",
                "2.8 v7 Baseline (LDGSTS)", t_v7.median_us, t_v7.min_us, tf_v7,
                1.0, (tf_v7 / tf_cb) * 100.0, "-", "-", "BASE");
    std::printf("  %-28s | %6.1f us | %6.1f us | %6.2f TF | %8.2fx | %7.2f%% | %9.6f | %9.7f | %s\n",
                "v8 WB Breakthrough (TMA+WS)", t_wb.median_us, t_wb.min_us, tf_wb,
                tf_wb / tf_v7, (tf_wb / tf_cb) * 100.0,
                acc_fp64.max_abs_err, acc_fp64.cosine_similarity, pass ? "PASS" : "FAIL");
    std::printf("  [wb vs v7 full-matrix diff: max_abs=%.6f, cos=%.7f]\n",
                acc_vs_v7.max_abs_err, acc_vs_v7.cosine_similarity);

    CUDA_CHECK(cudaFree(d_D_cb));
    CUDA_CHECK(cudaFree(d_D_wb));
    CUDA_CHECK(cudaFree(d_D_v7));
    CUDA_CHECK(cudaFree(d_Bs));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_As));
    CUDA_CHECK(cudaFree(d_A));
    return pass;
}

void run_ncu_mode(const std::vector<GemmShape>& shapes) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;
    for (const auto& sp : shapes) {
        std::vector<std::uint8_t> h_A, h_As, h_B, h_Bs;
        init_nvfp4_data(h_A, h_As, h_B, h_Bs, sp.M, sp.N, sp.K, 123u + sp.M);
        std::uint8_t *d_A = nullptr, *d_As = nullptr, *d_B = nullptr, *d_Bs = nullptr;
        __nv_bfloat16* d_D = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, h_A.size()));
        CUDA_CHECK(cudaMalloc(&d_As, h_As.size()));
        CUDA_CHECK(cudaMalloc(&d_B, h_B.size()));
        CUDA_CHECK(cudaMalloc(&d_Bs, h_Bs.size()));
        CUDA_CHECK(cudaMalloc(&d_D, static_cast<std::size_t>(sp.M) * sp.N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_As, h_As.data(), h_As.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Bs, h_Bs.data(), h_Bs.size(), cudaMemcpyHostToDevice));
        const float alpha = 1.0f / (6.0f * std::sqrt(static_cast<float>(sp.K)));
        flusher.flush(stream);
        gemm_nvfp4_wb(d_A, d_As, d_B, d_Bs, d_D, sp.M, sp.N, sp.K, alpha, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::printf("[NCU-MODE] Executed gemm_nvfp4_wb (%s: %dx%dx%d)\n", sp.tag, sp.M, sp.N, sp.K);
        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_Bs));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_As));
        CUDA_CHECK(cudaFree(d_A));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

}  // namespace

int main(int argc, char** argv) {
    bool ncu_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) ncu_mode = true;
    }

    const std::vector<GemmShape> shapes = {
        {"Qwen4 Prefill Mid", 512, 2048, 2048},
        {"Qwen4 Prefill Large", 2048, 2048, 2048},
        {"Peak Compute Ceiling", 4096, 4096, 4096},
    };

    if (ncu_mode) {
        run_ncu_mode(shapes);
        return EXIT_SUCCESS;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("==================================================================================================================================\n");
    std::printf("qwen4-sm120 White-Box Breakthrough Judge: NVFP4 W4A4 GEMM (v8 WB vs v7 vs cuBLASLt 12.8)\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("==================================================================================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    std::printf("\nAdversarial Non-Aligned Full-Matrix Accuracy Checks (vs Exact CPU FP64):\n");
    bool all_pass = true;
    all_pass &= run_adversarial_check(137, 263, 192, "Fallback Path (K%256!=0)", stream);
    all_pass &= run_adversarial_check(137, 263, 256, "TMA SF=16 Path (Odd M/N)", stream);
    all_pass &= run_adversarial_check(137, 263, 512, "TMA SF=32 Path (Odd M/N)", stream);

    for (const auto& sp : shapes) {
        all_pass &= benchmark_shape(sp, flusher, stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n==================================================================================================================================\n");
    std::printf("WHITE-BOX NVFP4 WB OVERALL GATE: %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("==================================================================================================================================\n");
    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
