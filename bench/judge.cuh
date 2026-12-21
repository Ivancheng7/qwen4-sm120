#pragma once

#include "qwen4_sm120/common.cuh"

#include <cublasLt.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace qwen4::judge {

inline const char* cublas_status_to_string(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
        default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

#define CUBLAS_CHECK(call)                                                          \
    do {                                                                            \
        const cublasStatus_t st__ = (call);                                         \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                        \
            std::fprintf(stderr, "[CUBLAS ERROR] %s:%d: %s -> %s (%d)\n",           \
                         __FILE__, __LINE__, #call,                                 \
                         ::qwen4::judge::cublas_status_to_string(st__),             \
                         static_cast<int>(st__));                                   \
            std::exit(EXIT_FAILURE);                                                \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// Cold L2 Flusher (96 MiB = 3x 32 MiB L2 on RTX 5060 Ti)
// Performs vectorized 16B read-modify-write across 96 MiB to guarantee full
// eviction of both read-allocate and write-allocate L2 cache lines.
// ---------------------------------------------------------------------------
static __global__ void l2_flush_kernel(uint4* __restrict__ buf, std::size_t count, unsigned int mask) {
    const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < count; i += stride) {
        uint4 v = buf[i];
        v.x ^= mask;
        buf[i] = v;
    }
}

class L2Flusher {
public:
    explicit L2Flusher(std::size_t bytes = 96ULL * 1024ULL * 1024ULL)
        : bytes_(bytes), count_(bytes / sizeof(uint4)) {
        CUDA_CHECK(cudaMalloc(&d_buf_, count_ * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_buf_, 0x5A, count_ * sizeof(uint4)));
    }

    ~L2Flusher() {
        if (d_buf_ != nullptr) {
            cudaFree(d_buf_);
        }
    }

    L2Flusher(const L2Flusher&) = delete;
    L2Flusher& operator=(const L2Flusher&) = delete;

    void flush(cudaStream_t stream) const {
        constexpr int kThreads = 256;
        constexpr int kBlocks = 512;
        l2_flush_kernel<<<kBlocks, kThreads, 0, stream>>>(d_buf_, count_, 0x9E3779B9u);
        CUDA_CHECK(cudaGetLastError());
    }

    std::size_t bytes() const { return bytes_; }

private:
    std::size_t bytes_ = 0;
    std::size_t count_ = 0;
    uint4* d_buf_ = nullptr;
};

// ---------------------------------------------------------------------------
// Timing Statistics & WDDM-Jitter-Eliminating Benchmarks
// ---------------------------------------------------------------------------
struct TimingStats {
    double min_us = 0.0;
    double median_us = 0.0;
    double p95_us = 0.0;
    double mean_us = 0.0;
    int iters = 0;
    const char* mode = "";
};

inline TimingStats compute_stats(std::vector<double> samples_us, const char* mode) {
    TimingStats s;
    s.iters = static_cast<int>(samples_us.size());
    s.mode = mode;
    if (samples_us.empty()) {
        return s;
    }
    std::sort(samples_us.begin(), samples_us.end());
    s.min_us = samples_us.front();
    const std::size_t n = samples_us.size();
    if (n % 2 == 1) {
        s.median_us = samples_us[n / 2];
    } else {
        s.median_us = 0.5 * (samples_us[n / 2 - 1] + samples_us[n / 2]);
    }
    const std::size_t p95_idx = std::min(n - 1, static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(n))) - 1);
    s.p95_us = samples_us[p95_idx];
    const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    s.mean_us = sum / static_cast<double>(n);
    return s;
}

// Mode 1: Cold L2 batched GPU Event timing (all iterations queued back-to-back, single sync)
template <typename LaunchFn>
TimingStats measure_cold_l2_events(
    LaunchFn&& launch_fn,
    const L2Flusher& flusher,
    cudaStream_t stream,
    int warmup_iters = 10,
    int measure_iters = 60) {
    for (int i = 0; i < warmup_iters; ++i) {
        flusher.flush(stream);
        launch_fn(stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> starts(measure_iters);
    std::vector<cudaEvent_t> stops(measure_iters);
    for (int i = 0; i < measure_iters; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }

    for (int i = 0; i < measure_iters; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaEventRecord(starts[i], stream));
        launch_fn(stream);
        CUDA_CHECK(cudaEventRecord(stops[i], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us(measure_iters);
    for (int i = 0; i < measure_iters; ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, starts[i], stops[i]));
        samples_us[i] = static_cast<double>(ms) * 1000.0;
        CUDA_CHECK(cudaEventDestroy(starts[i]));
        CUDA_CHECK(cudaEventDestroy(stops[i]));
    }
    return compute_stats(std::move(samples_us), "cold-L2-events");
}

// Mode 2: Cold L2 CUDA Graph timing (captures N unrolled [flush -> start -> kernel -> stop]
// inside one graph using external event nodes to eliminate WDDM launch jitter cleanly;
// falls back to two-graph differential if external event nodes are unsupported).
template <typename LaunchFn>
TimingStats measure_cold_l2_graph(
    LaunchFn&& launch_fn,
    const L2Flusher& flusher,
    cudaStream_t stream,
    int warmup_iters = 8,
    int graph_iters = 40) {
    for (int i = 0; i < warmup_iters; ++i) {
        flusher.flush(stream);
        launch_fn(stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> starts(graph_iters);
    std::vector<cudaEvent_t> stops(graph_iters);
    for (int i = 0; i < graph_iters; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    bool external_events_ok = true;

    cudaError_t err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
    if (err != cudaSuccess) {
        external_events_ok = false;
    } else {
        for (int i = 0; i < graph_iters; ++i) {
            flusher.flush(stream);
            if (cudaEventRecordWithFlags(starts[i], stream, cudaEventRecordExternal) != cudaSuccess) {
                external_events_ok = false;
                break;
            }
            launch_fn(stream);
            if (cudaEventRecordWithFlags(stops[i], stream, cudaEventRecordExternal) != cudaSuccess) {
                external_events_ok = false;
                break;
            }
        }
        cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (end_err != cudaSuccess || graph == nullptr) {
            external_events_ok = false;
        }
    }

    std::vector<double> samples_us;
    if (external_events_ok) {
        if (cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
            // Warm up graph replay once before recording final timestamps
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            samples_us.resize(graph_iters);
            for (int i = 0; i < graph_iters; ++i) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, starts[i], stops[i]) != cudaSuccess) {
                    external_events_ok = false;
                    break;
                }
                samples_us[i] = static_cast<double>(ms) * 1000.0;
            }
            CUDA_CHECK(cudaGraphExecDestroy(exec));
        } else {
            external_events_ok = false;
        }
    }
    if (graph != nullptr) {
        cudaGraphDestroy(graph);
    }
    for (int i = 0; i < graph_iters; ++i) {
        CUDA_CHECK(cudaEventDestroy(starts[i]));
        CUDA_CHECK(cudaEventDestroy(stops[i]));
    }

    if (external_events_ok && !samples_us.empty()) {
        return compute_stats(std::move(samples_us), "cold-L2-graph(ext-ev)");
    }

    // Fallback: two-graph differential [Graph(G*(flush+kernel)) - Graph(G*flush)] / G
    auto time_graph = [&](bool include_kernel, int reps) -> std::vector<double> {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t gx = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < reps; ++i) {
            flusher.flush(stream);
            if (include_kernel) {
                launch_fn(stream);
            }
        }
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));

        CUDA_CHECK(cudaGraphLaunch(gx, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        constexpr int kRuns = 10;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        std::vector<double> out(kRuns);
        for (int r = 0; r < kRuns; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            CUDA_CHECK(cudaGraphLaunch(gx, stream));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            out[r] = static_cast<double>(ms) * 1000.0 / static_cast<double>(reps);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaGraphExecDestroy(gx));
        CUDA_CHECK(cudaGraphDestroy(g));
        return out;
    };

    const int kReps = 20;
    auto both = time_graph(true, kReps);
    auto flush_only = time_graph(false, kReps);
    const double flush_med = compute_stats(flush_only, "").median_us;
    std::vector<double> diff;
    diff.reserve(both.size());
    for (double v : both) {
        diff.push_back(std::max(0.0, v - flush_med));
    }
    return compute_stats(std::move(diff), "cold-L2-graph(diff)");
}

// Mode 3: Warm L2 CUDA Graph timing (NO L2 flush — exposes L2 residency illusion!)
template <typename LaunchFn>
TimingStats measure_warm_l2_graph(
    LaunchFn&& launch_fn,
    cudaStream_t stream,
    int warmup_iters = 20,
    int batch_per_graph = 100,
    int graph_runs = 15) {
    for (int i = 0; i < warmup_iters; ++i) {
        launch_fn(stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < batch_per_graph; ++i) {
        launch_fn(stream);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Warm up the graph itself
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<cudaEvent_t> starts(graph_runs);
    std::vector<cudaEvent_t> stops(graph_runs);
    for (int r = 0; r < graph_runs; ++r) {
        CUDA_CHECK(cudaEventCreate(&starts[r]));
        CUDA_CHECK(cudaEventCreate(&stops[r]));
    }
    for (int r = 0; r < graph_runs; ++r) {
        CUDA_CHECK(cudaEventRecord(starts[r], stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(stops[r], stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<double> samples_us(graph_runs);
    for (int r = 0; r < graph_runs; ++r) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, starts[r], stops[r]));
        samples_us[r] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(batch_per_graph);
        CUDA_CHECK(cudaEventDestroy(starts[r]));
        CUDA_CHECK(cudaEventDestroy(stops[r]));
    }

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return compute_stats(std::move(samples_us), "warm-L2-graph");
}

// ---------------------------------------------------------------------------
// Layered Accuracy Referee (FP64 accumulation)
// ---------------------------------------------------------------------------
struct AccuracyReport {
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double max_ref_abs = 0.0;
    double cosine_similarity = 0.0;
    int non_finite_count = 0;
    bool pass = false;
};

inline std::vector<double> cpu_gemv_bf16_reference(
    const std::vector<__nv_bfloat16>& h_x,
    const std::vector<__nv_bfloat16>& h_W,
    int N,
    int K) {
    std::vector<double> ref(static_cast<std::size_t>(N), 0.0);
    for (int r = 0; r < N; ++r) {
        double acc = 0.0;
        const std::size_t row_off = static_cast<std::size_t>(r) * static_cast<std::size_t>(K);
        for (int k = 0; k < K; ++k) {
            const double w_val = static_cast<double>(__bfloat162float(h_W[row_off + static_cast<std::size_t>(k)]));
            const double x_val = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(k)]));
            acc += w_val * x_val;
        }
        ref[static_cast<std::size_t>(r)] = acc;
    }
    return ref;
}

inline AccuracyReport check_bf16_accuracy(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<double>& ref,
    double min_cosine = 0.9995,
    double rel_tol_of_max_ref = 0.02,
    double abs_floor = 0.05) {
    AccuracyReport rep;
    const std::size_t n = ref.size();
    if (got.size() != n || n == 0) {
        rep.pass = false;
        return rep;
    }

    double sum_abs_err = 0.0;
    double dot = 0.0;
    double norm_got = 0.0;
    double norm_ref = 0.0;

    for (std::size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(__bfloat162float(got[i]));
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++rep.non_finite_count;
            continue;
        }
        const double err = std::abs(g - r);
        rep.max_abs_err = std::max(rep.max_abs_err, err);
        rep.max_ref_abs = std::max(rep.max_ref_abs, std::abs(r));
        sum_abs_err += err;
        dot += g * r;
        norm_got += g * g;
        norm_ref += r * r;
    }

    rep.mean_abs_err = sum_abs_err / static_cast<double>(n);
    const double denom = std::sqrt(norm_got) * std::sqrt(norm_ref);
    rep.cosine_similarity = (denom > 0.0) ? (dot / denom) : ((norm_got == 0.0 && norm_ref == 0.0) ? 1.0 : 0.0);

    const double max_allowed_abs = std::max(abs_floor, rel_tol_of_max_ref * rep.max_ref_abs);
    rep.pass = (rep.non_finite_count == 0) &&
               (rep.cosine_similarity >= min_cosine) &&
               (rep.max_abs_err <= max_allowed_abs);
    return rep;
}

inline AccuracyReport check_bf16_vs_bf16(
    const std::vector<__nv_bfloat16>& got,
    const std::vector<__nv_bfloat16>& ref_bf16) {
    std::vector<double> ref_d(ref_bf16.size());
    for (std::size_t i = 0; i < ref_bf16.size(); ++i) {
        ref_d[i] = static_cast<double>(__bfloat162float(ref_bf16[i]));
    }
    return check_bf16_accuracy(got, ref_d);
}

// ---------------------------------------------------------------------------
// Roofline / MBU / MFU Calculator for BF16 GEMV y[N] = W[N, K] @ x[K]
// ---------------------------------------------------------------------------
struct GemvRoofline {
    std::size_t min_bytes = 0;
    double flops = 0.0;
    double arithmetic_intensity = 0.0;
    double bw_gbs = 0.0;
    double mbu_d2d_pct = 0.0;
    double mbu_theo_pct = 0.0;
    double gflops = 0.0;
    double mfu_bf16_pct = 0.0;
};

inline GemvRoofline compute_gemv_bf16_roofline(int N, int K, double time_us) {
    GemvRoofline r;
    r.min_bytes = (static_cast<std::size_t>(N) * static_cast<std::size_t>(K) +
                   static_cast<std::size_t>(K) +
                   static_cast<std::size_t>(N)) *
                  sizeof(__nv_bfloat16);
    r.flops = 2.0 * static_cast<double>(N) * static_cast<double>(K);
    r.arithmetic_intensity = r.flops / static_cast<double>(r.min_bytes);
    if (time_us > 0.0) {
        const double sec = time_us * 1e-6;
        r.bw_gbs = (static_cast<double>(r.min_bytes) * 1e-9) / sec;
        r.mbu_d2d_pct = (r.bw_gbs / hw::kBwD2dMeasuredGbs) * 100.0;
        r.mbu_theo_pct = (r.bw_gbs / hw::kBwTheoreticalGbs) * 100.0;
        r.gflops = (r.flops * 1e-9) / sec;
        r.mfu_bf16_pct = ((r.gflops * 1e-3) / hw::kTflopsBf16CublasLt) * 100.0;
    }
    return r;
}

// ---------------------------------------------------------------------------
// cuBLASLt BF16 GEMV Referee (isolated strictly inside bench/)
// Computes y[N] = W[N, K] @ x[K] where W is row-major [N, K].
// Memory view in col-major: W_cm is [K, N] (ld=K), so op(A)=T gives [N, K];
// B = x is [K, 1] (ld=K), op(B)=N; D = y is [N, 1] (ld=N).
// ---------------------------------------------------------------------------
class CublasLtGemvBf16 {
public:
    CublasLtGemvBf16(int N, int K, std::size_t workspace_bytes = 32ULL * 1024ULL * 1024ULL)
        : N_(N), K_(K), workspace_bytes_(workspace_bytes) {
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
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_b_, CUDA_R_16BF, K_, 1, K_));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&layout_c_, CUDA_R_16BF, N_, 1, N_));

        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref_));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref_, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &workspace_bytes_, sizeof(workspace_bytes_)));

        constexpr int kMaxCandidates = 16;
        candidates_.resize(kMaxCandidates);
        int returned = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            handle_, op_desc_, layout_a_, layout_b_, layout_c_, layout_c_,
            pref_, kMaxCandidates, candidates_.data(), &returned));
        if (returned <= 0) {
            std::fprintf(stderr, "[CUBLAS ERROR] No heuristic found for BF16 GEMV N=%d, K=%d\n", N_, K_);
            std::exit(EXIT_FAILURE);
        }
        candidates_.resize(static_cast<std::size_t>(returned));
        best_idx_ = 0;
    }

    ~CublasLtGemvBf16() {
        if (pref_) cublasLtMatmulPreferenceDestroy(pref_);
        if (layout_c_) cublasLtMatrixLayoutDestroy(layout_c_);
        if (layout_b_) cublasLtMatrixLayoutDestroy(layout_b_);
        if (layout_a_) cublasLtMatrixLayoutDestroy(layout_a_);
        if (op_desc_) cublasLtMatmulDescDestroy(op_desc_);
        if (d_workspace_) cudaFree(d_workspace_);
        if (handle_) cublasLtDestroy(handle_);
    }

    CublasLtGemvBf16(const CublasLtGemvBf16&) = delete;
    CublasLtGemvBf16& operator=(const CublasLtGemvBf16&) = delete;

    // Pick the genuinely fastest cuBLASLt heuristic under Cold L2 for fair refereeing
    void select_best_algo(
        const __nv_bfloat16* d_x,
        const __nv_bfloat16* d_W,
        __nv_bfloat16* d_y,
        const L2Flusher& flusher,
        cudaStream_t stream) {
        double best_us = std::numeric_limits<double>::max();
        int best = 0;
        for (int idx = 0; idx < static_cast<int>(candidates_.size()); ++idx) {
            best_idx_ = idx;
            auto st = measure_cold_l2_events(
                [&](cudaStream_t s) { run(d_x, d_W, d_y, s); },
                flusher, stream, /*warmup=*/2, /*iters=*/8);
            if (st.median_us < best_us) {
                best_us = st.median_us;
                best = idx;
            }
        }
        best_idx_ = best;
    }

    void run(
        const __nv_bfloat16* d_x,
        const __nv_bfloat16* d_W,
        __nv_bfloat16* d_y,
        cudaStream_t stream) const {
        const float alpha = 1.0f;
        const float beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(
            handle_,
            op_desc_,
            &alpha,
            d_W, layout_a_,
            d_x, layout_b_,
            &beta,
            d_y, layout_c_,
            d_y, layout_c_,
            &candidates_[static_cast<std::size_t>(best_idx_)].algo,
            d_workspace_,
            workspace_bytes_,
            stream));
    }

    int num_candidates() const { return static_cast<int>(candidates_.size()); }
    int best_candidate_idx() const { return best_idx_; }

private:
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

}  // namespace qwen4::judge
