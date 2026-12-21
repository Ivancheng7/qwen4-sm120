#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemm.cuh"

#include <cublasLt.h>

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
};

// =============================================================================
// cuBLASLt BF16 GEMM Referee (strictly isolated inside bench/)
// Computes D[M, N] = A[M, K] @ B[N, K]^T (all row-major, FP32 accumulation).
// In column-major view:
//   D_cm[N, M] = B_cm[K, N]^T @ A_cm[K, M]
//   -> op(A_cb)=T with A_cb=B (K x N, ld=K)
//   -> op(B_cb)=N with B_cb=A (K x M, ld=K)
//   -> C_cb=D_cb=D (N x M, ld=N)
// =============================================================================
class CublasLtGemmBf16 {
public:
    CublasLtGemmBf16(int M, int N, int K, bool allow_empty = false, std::size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL)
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

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_a_, CUDA_R_16BF, K_, N_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_b_, CUDA_R_16BF, K_, M_, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_c_, CUDA_R_16BF, N_, M_, N_));

        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes_, sizeof(workspace_bytes_)));

        constexpr int kMaxCandidates = 16;
        candidates_.resize(kMaxCandidates);
        int returned = 0;
        const cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
            handle_, op_desc_, layout_a_, layout_b_, layout_c_, layout_c_,
            pref_, kMaxCandidates, candidates_.data(), &returned);
        if (st != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            if (allow_empty) {
                candidates_.clear();
                best_idx_ = -1;
                return;
            }
            std::fprintf(stderr, "[CUBLAS ERROR] No heuristic for BF16 GEMM M=%d, N=%d, K=%d (status=%s)\n",
                         M_, N_, K_, qwen4::judge::cublas_status_to_string(st));
            std::exit(EXIT_FAILURE);
        }
        candidates_.resize(static_cast<std::size_t>(returned));
        best_idx_ = 0;
    }

    ~CublasLtGemmBf16() {
        if (pref_) cublasLtMatmulPreferenceDestroy(pref_);
        if (layout_c_) cublasLtMatrixLayoutDestroy(layout_c_);
        if (layout_b_) cublasLtMatrixLayoutDestroy(layout_b_);
        if (layout_a_) cublasLtMatrixLayoutDestroy(layout_a_);
        if (op_desc_) cublasLtMatmulDescDestroy(op_desc_);
        if (d_workspace_) cudaFree(d_workspace_);
        if (handle_) cublasLtDestroy(handle_);
    }

    CublasLtGemmBf16(const CublasLtGemmBf16&) = delete;
    CublasLtGemmBf16& operator=(const CublasLtGemmBf16&) = delete;

    void select_best_algo(
        const __nv_bfloat16* d_A,
        const __nv_bfloat16* d_B,
        __nv_bfloat16* d_D,
        const qwen4::judge::L2Flusher& flusher,
        cudaStream_t stream) {
        double best_us = std::numeric_limits<double>::max();
        int best = 0;
        const int eval_iters = (static_cast<double>(M_) * N_ * K_ >= 3e10) ? 3 : 6;
        for (int idx = 0; idx < static_cast<int>(candidates_.size()); ++idx) {
            best_idx_ = idx;
            auto st = qwen4::judge::measure_cold_l2_events(
                [&](cudaStream_t s) { run(d_A, d_B, d_D, s); },
                flusher, stream, /*warmup=*/1, /*iters=*/eval_iters);
            if (st.median_us < best_us) {
                best_us = st.median_us;
                best = idx;
            }
        }
        best_idx_ = best;
    }

    void run(
        const __nv_bfloat16* d_A,
        const __nv_bfloat16* d_B,
        __nv_bfloat16* d_D,
        cudaStream_t stream) const {
        const float alpha = 1.0f;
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
    bool has_algo() const { return !candidates_.empty() && best_idx_ >= 0; }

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

void init_random_bf16_matrix(
    std::vector<__nv_bfloat16>& h_A,
    std::vector<__nv_bfloat16>& h_B,
    int M,
    int N,
    int K,
    unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_a(-1.0f, 1.0f);
    const float b_scale = 1.0f / std::sqrt(static_cast<float>(K));
    std::uniform_real_distribution<float> dist_b(-b_scale, b_scale);

    h_A.resize(static_cast<std::size_t>(M) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_A.size(); ++i) {
        h_A[i] = __float2bfloat16(dist_a(rng));
    }

    h_B.resize(static_cast<std::size_t>(N) * static_cast<std::size_t>(K));
    for (std::size_t i = 0; i < h_B.size(); ++i) {
        h_B[i] = __float2bfloat16(dist_b(rng));
    }
}

// Fast spot-check of 256 deterministic coordinates against CPU FP64 exact reference
qwen4::judge::AccuracyReport spot_check_fp64(
    const std::vector<__nv_bfloat16>& h_A,
    const std::vector<__nv_bfloat16>& h_B,
    const std::vector<__nv_bfloat16>& h_D,
    int M,
    int N,
    int K) {
    const int samples = std::min(256, M * N);
    std::vector<__nv_bfloat16> got_sub(static_cast<std::size_t>(samples));
    std::vector<double> ref_sub(static_cast<std::size_t>(samples));

    std::mt19937 rng(99991u + static_cast<unsigned int>(M * 17 + N * 31));
    std::uniform_int_distribution<int> dm(0, M - 1);
    std::uniform_int_distribution<int> dn(0, N - 1);

    for (int s = 0; s < samples; ++s) {
        const int m = dm(rng);
        const int n = dn(rng);
        double acc = 0.0;
        const std::size_t a_off = static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
        const std::size_t b_off = static_cast<std::size_t>(n) * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(__bfloat162float(h_A[a_off + static_cast<std::size_t>(k)])) *
                   static_cast<double>(__bfloat162float(h_B[b_off + static_cast<std::size_t>(k)]));
        }
        ref_sub[static_cast<std::size_t>(s)] = acc;
        got_sub[static_cast<std::size_t>(s)] =
            h_D[static_cast<std::size_t>(m) * static_cast<std::size_t>(N) + static_cast<std::size_t>(n)];
    }
    return qwen4::judge::check_bf16_accuracy(got_sub, ref_sub, 0.9998, 0.02, 0.05);
}

inline double calc_tflops(int M, int N, int K, double time_us) {
    if (time_us <= 0.0) return 0.0;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return (flops * 1e-12) / (time_us * 1e-6);
}

bool run_edge_case_checks(cudaStream_t stream) {
    const std::vector<GemmShape> edges = {
        {"Edge (K%8==0, odd M/N)", 137, 263, 144},
        {"Edge (odd M/N/K)", 73, 131, 99},
    };
    bool all_ok = true;
    std::printf("\n====================================================================================================================\n");
    std::printf("Edge-Case Correctness Checks (Non-Tile-Multiple Boundaries, All 2.1~2.6 vs cuBLASLt + FP64)\n");
    std::printf("--------------------------------------------------------------------------------------------------------------------\n");

    for (const auto& sp : edges) {
        std::vector<__nv_bfloat16> h_A, h_B;
        init_random_bf16_matrix(h_A, h_B, sp.M, sp.N, sp.K, 777u + static_cast<unsigned int>(sp.K));

        const std::size_t bytes_A = h_A.size() * sizeof(__nv_bfloat16);
        const std::size_t bytes_B = h_B.size() * sizeof(__nv_bfloat16);
        const std::size_t bytes_D = static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16);

        __nv_bfloat16* d_A = nullptr;
        __nv_bfloat16* d_B = nullptr;
        __nv_bfloat16* d_D = nullptr;
        __nv_bfloat16* d_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
        CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
        CUDA_CHECK(cudaMalloc(&d_D, bytes_D));
        CUDA_CHECK(cudaMalloc(&d_ref, bytes_D));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

        CublasLtGemmBf16 cb(sp.M, sp.N, sp.K, /*allow_empty=*/true);
        const bool use_cb = cb.has_algo();
        std::vector<__nv_bfloat16> h_ref_cb;
        std::vector<double> h_ref_fp64;
        if (use_cb) {
            cb.run(d_A, d_B, d_ref, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            h_ref_cb.resize(static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N));
            CUDA_CHECK(cudaMemcpy(h_ref_cb.data(), d_ref, bytes_D, cudaMemcpyDeviceToHost));
        } else {
            h_ref_fp64.resize(static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N));
            for (int m = 0; m < sp.M; ++m) {
                const std::size_t a_off = static_cast<std::size_t>(m) * sp.K;
                for (int n = 0; n < sp.N; ++n) {
                    const std::size_t b_off = static_cast<std::size_t>(n) * sp.K;
                    double acc = 0.0;
                    for (int k = 0; k < sp.K; ++k) {
                        acc += static_cast<double>(__bfloat162float(h_A[a_off + k])) *
                               static_cast<double>(__bfloat162float(h_B[b_off + k]));
                    }
                    h_ref_fp64[static_cast<std::size_t>(m) * sp.N + n] = acc;
                }
            }
        }

        using Fn = void (*)(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, cudaStream_t);
        struct Entry {
            const char* name;
            Fn fn;
        };
        const Entry entries[] = {
            {"2.1 v0 Naive", gemm_bf16_v0_naive},
            {"2.2 v1 SMEM Tile", gemm_bf16_v1_smem_tile},
            {"2.3 v2 2D RegTile", gemm_bf16_v2_reg_tile},
            {"2.4 v3 XOR Swizzle", gemm_bf16_v3_swizzle},
            {"2.5 v4 cp.async Pipe", gemm_bf16_v4_cpasync_pipe},
            {"2.6 v5 PTX mma.sync", gemm_bf16_v5_mma},
        };

        for (const auto& e : entries) {
            CUDA_CHECK(cudaMemset(d_D, 0xFF, bytes_D));
            e.fn(d_A, d_B, d_D, sp.M, sp.N, sp.K, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> h_got(static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_D, bytes_D, cudaMemcpyDeviceToHost));

            if (use_cb) {
                auto rep_cb = qwen4::judge::check_bf16_vs_bf16(h_got, h_ref_cb);
                auto rep_fp64 = spot_check_fp64(h_A, h_B, h_got, sp.M, sp.N, sp.K);
                const bool ok = rep_cb.pass && rep_fp64.pass;
                if (!ok) all_ok = false;
                std::printf("  %-24s | M=%3d N=%3d K=%3d | vs cuB: max=%.5f cos=%.7f | vs FP64: max=%.5f cos=%.7f | %s\n",
                            e.name, sp.M, sp.N, sp.K,
                            rep_cb.max_abs_err, rep_cb.cosine_similarity,
                            rep_fp64.max_abs_err, rep_fp64.cosine_similarity,
                            ok ? "PASS" : "FAIL");
            } else {
                auto rep_full = qwen4::judge::check_bf16_accuracy(h_got, h_ref_fp64, 0.9998, 0.02, 0.05);
                if (!rep_full.pass) all_ok = false;
                std::printf("  %-24s | M=%3d N=%3d K=%3d | vs Full-FP64 (odd dim): max=%.5f cos=%.7f | %s\n",
                            e.name, sp.M, sp.N, sp.K,
                            rep_full.max_abs_err, rep_full.cosine_similarity,
                            rep_full.pass ? "PASS" : "FAIL");
            }
        }

        CUDA_CHECK(cudaFree(d_ref));
        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_A));
    }
    return all_ok;
}

void run_ncu_mode(const std::vector<GemmShape>& shapes) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    for (const auto& sp : shapes) {
        std::vector<__nv_bfloat16> h_A, h_B;
        init_random_bf16_matrix(h_A, h_B, sp.M, sp.N, sp.K, 101u + static_cast<unsigned int>(sp.M));
        const std::size_t bytes_A = h_A.size() * sizeof(__nv_bfloat16);
        const std::size_t bytes_B = h_B.size() * sizeof(__nv_bfloat16);
        const std::size_t bytes_D = static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16);

        __nv_bfloat16* d_A = nullptr;
        __nv_bfloat16* d_B = nullptr;
        __nv_bfloat16* d_D = nullptr;
        CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
        CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
        CUDA_CHECK(cudaMalloc(&d_D, bytes_D));
        CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

        flusher.flush(stream);
        gemm_bf16_v5_mma(d_A, d_B, d_D, sp.M, sp.N, sp.K, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::printf("[NCU-MODE] Executed gemm_bf16_v5_mma (%s: %dx%dx%d)\n", sp.tag, sp.M, sp.N, sp.K);

        CUDA_CHECK(cudaFree(d_D));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_A));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

bool benchmark_shape(
    const GemmShape& sp,
    const qwen4::judge::L2Flusher& flusher,
    cudaStream_t stream) {
    std::vector<__nv_bfloat16> h_A, h_B;
    init_random_bf16_matrix(
        h_A, h_B, sp.M, sp.N, sp.K,
        2026u + static_cast<unsigned int>(sp.M) * 13u + static_cast<unsigned int>(sp.N) * 7u);

    const std::size_t num_D = static_cast<std::size_t>(sp.M) * static_cast<std::size_t>(sp.N);
    const std::size_t bytes_A = h_A.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_B = h_B.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_D = num_D * sizeof(__nv_bfloat16);

    __nv_bfloat16* d_A = nullptr;
    __nv_bfloat16* d_B = nullptr;
    __nv_bfloat16* d_D = nullptr;
    __nv_bfloat16* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_A));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_B));
    CUDA_CHECK(cudaMalloc(&d_D, bytes_D));
    CUDA_CHECK(cudaMalloc(&d_ref, bytes_D));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_B, cudaMemcpyHostToDevice));

    CublasLtGemmBf16 cb(sp.M, sp.N, sp.K);
    cb.select_best_algo(d_A, d_B, d_ref, flusher, stream);

    // Reference output from cuBLASLt
    CUDA_CHECK(cudaMemset(d_ref, 0xFF, bytes_D));
    cb.run(d_A, d_B, d_ref, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_ref(num_D);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, bytes_D, cudaMemcpyDeviceToHost));

    const double total_flops = 2.0 * static_cast<double>(sp.M) * static_cast<double>(sp.N) * static_cast<double>(sp.K);
    const bool huge = (total_flops >= 5e10);  // 4096^3 = 137 GFLOPs

    const int fast_graph_iters = huge ? 12 : 30;
    const int fast_warmup = huge ? 3 : 6;
    const int simt_graph_iters = huge ? 6 : 16;

    auto cb_timing = qwen4::judge::measure_cold_l2_graph(
        [&](cudaStream_t s) { cb.run(d_A, d_B, d_ref, s); },
        flusher, stream, fast_warmup, fast_graph_iters);
    const double cb_tf = calc_tflops(sp.M, sp.N, sp.K, cb_timing.median_us);

    struct VariantSpec {
        const char* name;
        void (*fn)(const __nv_bfloat16*, const __nv_bfloat16*, __nv_bfloat16*, int, int, int, cudaStream_t);
        int speed_tier;  // 0=naive, 1=smem, 2=simt-fast, 3=tensor-core
    };
    const VariantSpec variants[] = {
        {"2.1 v0 Naive", gemm_bf16_v0_naive, 0},
        {"2.2 v1 SMEM Tile (32x32)", gemm_bf16_v1_smem_tile, 1},
        {"2.3 v2 2D RegTile (8x8)", gemm_bf16_v2_reg_tile, 2},
        {"2.4 v3 XOR Swizzle", gemm_bf16_v3_swizzle, 2},
        {"2.5 v4 cp.async Pipe", gemm_bf16_v4_cpasync_pipe, 2},
        {"2.6 v5 PTX mma.sync", gemm_bf16_v5_mma, 3},
    };

    std::printf("\n========================================================================================================================================\n");
    std::printf("Shape: %s | M=%d, N=%d, K=%d (%.2f GFLOPs) | cuBLASLt best algo=%d/%d\n",
                sp.tag, sp.M, sp.N, sp.K, total_flops * 1e-9,
                cb.best_candidate_idx(), cb.num_candidates());
    std::printf("----------------------------------------------------------------------------------------------------------------------------------------\n");
    std::printf("  %-26s | %10s | %10s | %8s | %8s | %8s | %8s | %9s | %9s | %s\n",
                "Variant", "ColdMed", "ColdMin", "TFLOPS", "MFU(49T)", "vs cuB", "vs v0", "MaxAbs", "CosSim", "Gate");
    std::printf("  ---------------------------+------------+------------+----------+----------+----------+----------+-----------+-----------+-----\n");

    std::printf("  %-26s | %7.1f us | %7.1f us | %6.2f TF | %6.2f%% | %7s | %8s | %9s | %9s | %s\n",
                "cuBLASLt 12.8 (Referee)",
                cb_timing.median_us, cb_timing.min_us,
                cb_tf, (cb_tf / qwen4::hw::kTflopsBf16CublasLt) * 100.0,
                "100.0%", "-", "0.000000", "1.0000000", "REF");

    bool all_pass = true;
    double v0_med_us = 0.0;
    std::vector<__nv_bfloat16> h_got(num_D);

    for (const auto& v : variants) {
        // Accuracy verification
        CUDA_CHECK(cudaMemset(d_D, 0xFF, bytes_D));
        v.fn(d_A, d_B, d_D, sp.M, sp.N, sp.K, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_D, bytes_D, cudaMemcpyDeviceToHost));

        auto acc_cb = qwen4::judge::check_bf16_vs_bf16(h_got, h_ref);
        auto acc_fp64 = spot_check_fp64(h_A, h_B, h_got, sp.M, sp.N, sp.K);
        const bool ok = acc_cb.pass && acc_fp64.pass;
        if (!ok) all_pass = false;

        // Cold L2 Timing (keep naive short on 4096^3 while still strictly cold-L2)
        qwen4::judge::TimingStats ts;
        auto launcher = [&](cudaStream_t s) { v.fn(d_A, d_B, d_D, sp.M, sp.N, sp.K, s); };
        if (v.speed_tier == 0) {
            ts = qwen4::judge::measure_cold_l2_events(launcher, flusher, stream, 1, huge ? 2 : 5);
            v0_med_us = ts.median_us;
        } else if (v.speed_tier == 1) {
            ts = qwen4::judge::measure_cold_l2_events(launcher, flusher, stream, 1, huge ? 3 : 8);
        } else if (v.speed_tier == 2) {
            ts = qwen4::judge::measure_cold_l2_graph(launcher, flusher, stream, 2, simt_graph_iters);
        } else {
            ts = qwen4::judge::measure_cold_l2_graph(launcher, flusher, stream, fast_warmup, fast_graph_iters);
        }

        const double tf = calc_tflops(sp.M, sp.N, sp.K, ts.median_us);
        const double mfu = (tf / qwen4::hw::kTflopsBf16CublasLt) * 100.0;
        const double vs_cb = (cb_tf > 0.0) ? (tf / cb_tf) * 100.0 : 0.0;
        const double vs_v0 = (v0_med_us > 0.0 && ts.median_us > 0.0) ? (v0_med_us / ts.median_us) : 1.0;

        std::printf("  %-26s | %7.1f us | %7.1f us | %6.2f TF | %6.2f%% | %6.2f%% | %6.2fx | %9.6f | %9.7f | %s\n",
                    v.name,
                    ts.median_us, ts.min_us,
                    tf, mfu, vs_cb, vs_v0,
                    acc_cb.max_abs_err, acc_cb.cosine_similarity,
                    ok ? "PASS" : "FAIL");
    }

    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_D));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_A));
    return all_pass;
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
    std::printf("========================================================================================================================================\n");
    std::printf("qwen4-sm120 Level-2 Milestone A Judge (2.1 ~ 2.6 BF16 GEMM Evolution, Zero cuBLAS)\n");
    std::printf("Device: %s (sm_%d%d, %d SMs, %.1f MiB L2) | Ceiling: cuBLASLt BF16 %.2f TF\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                qwen4::hw::kTflopsBf16CublasLt);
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
    std::printf("MILESTONE A OVERALL GATE (2.1 ~ 2.6 BF16 GEMM): %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("========================================================================================================================================\n");
    return all_pass ? EXIT_SUCCESS : EXIT_FAILURE;
}
