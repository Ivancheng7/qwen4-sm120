#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct ShapeSpec {
    const char* tag;
    int N;
    int K;
};

struct ShapeSummary {
    ShapeSpec spec;
    bool pass_v3_ref = false;
    bool pass_v3_cublas = false;
    qwen4::judge::AccuracyReport acc_v3_ref;
    qwen4::judge::AccuracyReport acc_v3_cublas;
    qwen4::judge::AccuracyReport acc_v3_v2;
    qwen4::judge::AccuracyReport acc_v2_ref;
    qwen4::judge::AccuracyReport acc_v1_ref;
    qwen4::judge::AccuracyReport acc_v0_ref;
    qwen4::judge::AccuracyReport acc_cublas_ref;
    qwen4::judge::TimingStats v0_cold_ev;
    qwen4::judge::TimingStats v0_cold_graph;
    qwen4::judge::TimingStats v1_cold_ev;
    qwen4::judge::TimingStats v1_cold_graph;
    qwen4::judge::TimingStats v2_cold_ev;
    qwen4::judge::TimingStats v2_cold_graph;
    qwen4::judge::TimingStats v2_warm_graph;
    qwen4::judge::TimingStats v3_cold_ev;
    qwen4::judge::TimingStats v3_cold_graph;
    qwen4::judge::TimingStats v3_warm_graph;
    qwen4::judge::TimingStats cublas_cold_ev;
    qwen4::judge::TimingStats cublas_cold_graph;
    qwen4::judge::TimingStats cublas_warm_graph;
    int cublas_algo_idx = 0;
    int cublas_algo_total = 0;
};

void init_random_bf16(
    std::vector<__nv_bfloat16>& h_x,
    std::vector<__nv_bfloat16>& h_W,
    int N,
    int K,
    unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    // Scale W by 1/sqrt(K) so y = W @ x has O(1) variance (realistic post-RMSNorm linear)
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

void run_ncu_mode(const std::vector<ShapeSpec>& shapes) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    qwen4::judge::L2Flusher flusher;

    for (const auto& sp : shapes) {
        std::vector<__nv_bfloat16> h_x, h_W;
        init_random_bf16(h_x, h_W, sp.N, sp.K, 42u + static_cast<unsigned int>(sp.N));

        __nv_bfloat16* d_x = nullptr;
        __nv_bfloat16* d_W = nullptr;
        __nv_bfloat16* d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // 1 cold-L2 launch for clean ncu capture
        flusher.flush(stream);
        gemv_bf16_v3_shuffle(d_x, d_W, d_y, sp.N, sp.K, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::printf("[NCU-MODE] Executed gemv_bf16_v3_shuffle (%s: N=%d, K=%d)\n", sp.tag, sp.N, sp.K);

        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_W));
        CUDA_CHECK(cudaFree(d_x));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

ShapeSummary benchmark_shape(
    const ShapeSpec& sp,
    const qwen4::judge::L2Flusher& flusher,
    cudaStream_t stream,
    int measure_iters) {
    ShapeSummary out;
    out.spec = sp;

    std::vector<__nv_bfloat16> h_x, h_W;
    init_random_bf16(
        h_x, h_W, sp.N, sp.K,
        1337u + static_cast<unsigned int>(sp.N) * 31u + static_cast<unsigned int>(sp.K));

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_W = nullptr;
    __nv_bfloat16* d_y_v0 = nullptr;
    __nv_bfloat16* d_y_v1 = nullptr;
    __nv_bfloat16* d_y_v2 = nullptr;
    __nv_bfloat16* d_y_v3 = nullptr;
    __nv_bfloat16* d_y_cublas = nullptr;

    const std::size_t bytes_x = h_x.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_W = h_W.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_y = static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16);

    CUDA_CHECK(cudaMalloc(&d_x, bytes_x));
    CUDA_CHECK(cudaMalloc(&d_W, bytes_W));
    CUDA_CHECK(cudaMalloc(&d_y_v0, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_v1, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_v2, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_v3, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_cublas, bytes_y));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytes_W, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_y_v0, 0, bytes_y));
    CUDA_CHECK(cudaMemset(d_y_v1, 0, bytes_y));
    CUDA_CHECK(cudaMemset(d_y_v2, 0, bytes_y));
    CUDA_CHECK(cudaMemset(d_y_v3, 0, bytes_y));
    CUDA_CHECK(cudaMemset(d_y_cublas, 0, bytes_y));

    // 1. Accuracy check: v3, v2, v1, v0, cuBLASLt vs CPU FP64 gold reference & v3 vs cuBLASLt/v2
    qwen4::judge::CublasLtGemvBf16 cublas_ref(sp.N, sp.K);
    cublas_ref.select_best_algo(d_x, d_W, d_y_cublas, flusher, stream);
    out.cublas_algo_idx = cublas_ref.best_candidate_idx();
    out.cublas_algo_total = cublas_ref.num_candidates();

    gemv_bf16_v0_naive(d_x, d_W, d_y_v0, sp.N, sp.K, stream);
    gemv_bf16_v1_coalesced(d_x, d_W, d_y_v1, sp.N, sp.K, stream);
    gemv_bf16_v2_vec128(d_x, d_W, d_y_v2, sp.N, sp.K, stream);
    gemv_bf16_v3_shuffle(d_x, d_W, d_y_v3, sp.N, sp.K, stream);
    cublas_ref.run(d_x, d_W, d_y_cublas, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_y_v0(static_cast<std::size_t>(sp.N));
    std::vector<__nv_bfloat16> h_y_v1(static_cast<std::size_t>(sp.N));
    std::vector<__nv_bfloat16> h_y_v2(static_cast<std::size_t>(sp.N));
    std::vector<__nv_bfloat16> h_y_v3(static_cast<std::size_t>(sp.N));
    std::vector<__nv_bfloat16> h_y_cublas(static_cast<std::size_t>(sp.N));
    CUDA_CHECK(cudaMemcpy(h_y_v0.data(), d_y_v0, bytes_y, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y_v1.data(), d_y_v1, bytes_y, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y_v2.data(), d_y_v2, bytes_y, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y_v3.data(), d_y_v3, bytes_y, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_y_cublas.data(), d_y_cublas, bytes_y, cudaMemcpyDeviceToHost));

    const auto ref_fp64 = qwen4::judge::cpu_gemv_bf16_reference(h_x, h_W, sp.N, sp.K);
    out.acc_v0_ref = qwen4::judge::check_bf16_accuracy(h_y_v0, ref_fp64);
    out.acc_v1_ref = qwen4::judge::check_bf16_accuracy(h_y_v1, ref_fp64);
    out.acc_v2_ref = qwen4::judge::check_bf16_accuracy(h_y_v2, ref_fp64);
    out.acc_v3_ref = qwen4::judge::check_bf16_accuracy(h_y_v3, ref_fp64);
    out.acc_cublas_ref = qwen4::judge::check_bf16_accuracy(h_y_cublas, ref_fp64);
    out.acc_v3_cublas = qwen4::judge::check_bf16_vs_bf16(h_y_v3, h_y_cublas);
    out.acc_v3_v2 = qwen4::judge::check_bf16_vs_bf16(h_y_v3, h_y_v2);
    out.pass_v3_ref = out.acc_v3_ref.pass;
    out.pass_v3_cublas = out.acc_v3_cublas.pass;

    // 2. Timing: head-to-head v0 vs v1 vs v2 vs v3 vs cuBLASLt under Cold L2 (+ Warm L2 for v2/v3/cuBLASLt)
    auto launch_v0 = [&](cudaStream_t s) { gemv_bf16_v0_naive(d_x, d_W, d_y_v0, sp.N, sp.K, s); };
    auto launch_v1 = [&](cudaStream_t s) { gemv_bf16_v1_coalesced(d_x, d_W, d_y_v1, sp.N, sp.K, s); };
    auto launch_v2 = [&](cudaStream_t s) { gemv_bf16_v2_vec128(d_x, d_W, d_y_v2, sp.N, sp.K, s); };
    auto launch_v3 = [&](cudaStream_t s) { gemv_bf16_v3_shuffle(d_x, d_W, d_y_v3, sp.N, sp.K, s); };
    auto launch_cublas = [&](cudaStream_t s) { cublas_ref.run(d_x, d_W, d_y_cublas, s); };

    out.v0_cold_ev = qwen4::judge::measure_cold_l2_events(launch_v0, flusher, stream, 10, measure_iters);
    out.v0_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v0, flusher, stream, 6, 40);

    out.v1_cold_ev = qwen4::judge::measure_cold_l2_events(launch_v1, flusher, stream, 10, measure_iters);
    out.v1_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v1, flusher, stream, 6, 40);

    out.v2_cold_ev = qwen4::judge::measure_cold_l2_events(launch_v2, flusher, stream, 10, measure_iters);
    out.v2_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v2, flusher, stream, 6, 40);
    out.v2_warm_graph = qwen4::judge::measure_warm_l2_graph(launch_v2, stream, 40, 400, 15);

    out.v3_cold_ev = qwen4::judge::measure_cold_l2_events(launch_v3, flusher, stream, 10, measure_iters);
    out.v3_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v3, flusher, stream, 6, 40);
    out.v3_warm_graph = qwen4::judge::measure_warm_l2_graph(launch_v3, stream, 40, 400, 15);

    out.cublas_cold_ev = qwen4::judge::measure_cold_l2_events(launch_cublas, flusher, stream, 10, measure_iters);
    out.cublas_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_cublas, flusher, stream, 6, 40);
    out.cublas_warm_graph = qwen4::judge::measure_warm_l2_graph(launch_cublas, stream, 40, 400, 15);

    // 3. Detailed per-shape report
    const double w_mib = static_cast<double>(bytes_W) / (1024.0 * 1024.0);
    const int blocks_v3 = qwen4::div_up(sp.N, 8);
    const double waves_v3 = static_cast<double>(blocks_v3) / static_cast<double>(qwen4::hw::kSmCount);
    const int k_iters_v3 = qwen4::div_up(sp.K >> 3, 32);

    const auto rf_v0_ev = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v0_cold_ev.median_us);
    const auto rf_v0_gr = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v0_cold_graph.median_us);
    const auto rf_v1_ev = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v1_cold_ev.median_us);
    const auto rf_v1_gr = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v1_cold_graph.median_us);
    const auto rf_v2_ev = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v2_cold_ev.median_us);
    const auto rf_v2_gr = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v2_cold_graph.median_us);
    const auto rf_v2_wm = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v2_warm_graph.median_us);
    const auto rf_v3_ev = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v3_cold_ev.median_us);
    const auto rf_v3_gr = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v3_cold_graph.median_us);
    const auto rf_v3_wm = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v3_warm_graph.median_us);
    const auto rf_cb_ev = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.cublas_cold_ev.median_us);
    const auto rf_cb_gr = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.cublas_cold_graph.median_us);
    const auto rf_cb_wm = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.cublas_warm_graph.median_us);

    std::printf("\n========================================================================================================\n");
    std::printf("Shape: %s | N=%d, K=%d | W=%.2f MiB | MinTraffic=%.3f MB | AI=%.3f FLOP/B\n",
                sp.tag, sp.N, sp.K, w_mib,
                static_cast<double>(rf_v3_gr.min_bytes) * 1e-6,
                rf_v3_gr.arithmetic_intensity);
    std::printf("Grid: %d blks x 256 thr (%d/%d SMs, %.2f blk/SM) | K-loop iters/warp=%d | v2 SMEM=1024B -> v3 SMEM=0B | cuBLASLt #%d/%d\n",
                blocks_v3, std::min(blocks_v3, qwen4::hw::kSmCount), qwen4::hw::kSmCount, waves_v3,
                k_iters_v3, out.cublas_algo_idx, out.cublas_algo_total);
    std::printf("--------------------------------------------------------------------------------------------------------\n");
    std::printf("[Accuracy]\n");
    std::printf("  v3 vs CPU FP64 ref  : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f | max|ref|=%.4f\n",
                out.acc_v3_ref.pass ? "PASS" : "FAIL",
                out.acc_v3_ref.max_abs_err, out.acc_v3_ref.mean_abs_err,
                out.acc_v3_ref.cosine_similarity, out.acc_v3_ref.max_ref_abs);
    std::printf("  v3 vs cuBLASLt      : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_v3_cublas.pass ? "PASS" : "FAIL",
                out.acc_v3_cublas.max_abs_err, out.acc_v3_cublas.mean_abs_err, out.acc_v3_cublas.cosine_similarity);
    std::printf("  v3 vs v2 (same loop): %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_v3_v2.pass ? "PASS" : "FAIL",
                out.acc_v3_v2.max_abs_err, out.acc_v3_v2.mean_abs_err, out.acc_v3_v2.cosine_similarity);
    std::printf("  v2 vs CPU FP64 ref  : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_v2_ref.pass ? "PASS" : "FAIL",
                out.acc_v2_ref.max_abs_err, out.acc_v2_ref.mean_abs_err, out.acc_v2_ref.cosine_similarity);
    std::printf("  v1 vs CPU FP64 ref  : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_v1_ref.pass ? "PASS" : "FAIL",
                out.acc_v1_ref.max_abs_err, out.acc_v1_ref.mean_abs_err, out.acc_v1_ref.cosine_similarity);
    std::printf("  v0 vs CPU FP64 ref  : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_v0_ref.pass ? "PASS" : "FAIL",
                out.acc_v0_ref.max_abs_err, out.acc_v0_ref.mean_abs_err, out.acc_v0_ref.cosine_similarity);
    std::printf("  cuBLASLt vs CPU ref : %s | max_abs=%.6f | mean_abs=%.6f | cos=%.7f\n",
                out.acc_cublas_ref.pass ? "PASS" : "FAIL",
                out.acc_cublas_ref.max_abs_err, out.acc_cublas_ref.mean_abs_err, out.acc_cublas_ref.cosine_similarity);

    std::printf("[Performance] (D2D ceiling = %.2f GB/s | Theoretical GDDR7 = %.1f GB/s | L2 flush = %zu MiB)\n",
                qwen4::hw::kBwD2dMeasuredGbs, qwen4::hw::kBwTheoreticalGbs,
                flusher.bytes() / (std::size_t{1024} * std::size_t{1024}));
    std::printf("  %-34s | %9s | %9s | %9s | %9s | %8s | %8s | %8s\n",
                "Kernel / Mode", "med(us)", "min(us)", "p95(us)", "BW(GB/s)", "MBU_D2D", "MBU_448", "GFLOP/s");
    std::printf("  -----------------------------------+-----------+-----------+-----------+-----------+----------+----------+---------\n");
    auto print_row = [](const char* label, const qwen4::judge::TimingStats& ts, const qwen4::judge::GemvRoofline& rf) {
        std::printf("  %-34s | %9.2f | %9.2f | %9.2f | %9.2f | %7.2f%% | %7.2f%% | %8.2f\n",
                    label, ts.median_us, ts.min_us, ts.p95_us,
                    rf.bw_gbs, rf.mbu_d2d_pct, rf.mbu_theo_pct, rf.gflops);
    };
    print_row("v0 Naive           [Cold L2 Event]", out.v0_cold_ev, rf_v0_ev);
    print_row("v0 Naive           [Cold L2 Graph]", out.v0_cold_graph, rf_v0_gr);
    print_row("v1 Coalesced       [Cold L2 Event]", out.v1_cold_ev, rf_v1_ev);
    print_row("v1 Coalesced       [Cold L2 Graph]", out.v1_cold_graph, rf_v1_gr);
    print_row("v2 Vec128 (SMEM)   [Cold L2 Event]", out.v2_cold_ev, rf_v2_ev);
    print_row("v2 Vec128 (SMEM)   [Cold L2 Graph]", out.v2_cold_graph, rf_v2_gr);
    print_row("v2 Vec128 (SMEM)   [Warm L2 Graph]", out.v2_warm_graph, rf_v2_wm);
    print_row("v3 Shuffle (0SMEM) [Cold L2 Event]", out.v3_cold_ev, rf_v3_ev);
    print_row("v3 Shuffle (0SMEM) [Cold L2 Graph]", out.v3_cold_graph, rf_v3_gr);
    print_row("v3 Shuffle (0SMEM) [Warm L2 Graph]", out.v3_warm_graph, rf_v3_wm);
    print_row("cuBLASLt           [Cold L2 Event]", out.cublas_cold_ev, rf_cb_ev);
    print_row("cuBLASLt           [Cold L2 Graph]", out.cublas_cold_graph, rf_cb_gr);
    print_row("cuBLASLt           [Warm L2 Graph]", out.cublas_warm_graph, rf_cb_wm);

    const double v3_over_v2_gr = out.v2_cold_graph.median_us / out.v3_cold_graph.median_us;
    const double v3_over_v2_ev = out.v2_cold_ev.median_us / out.v3_cold_ev.median_us;
    const double v3_over_v2_wm = out.v2_warm_graph.median_us / out.v3_warm_graph.median_us;
    const double v3_over_v0_gr = out.v0_cold_graph.median_us / out.v3_cold_graph.median_us;
    const double v3_pct_cublas = (rf_v3_gr.bw_gbs / rf_cb_gr.bw_gbs) * 100.0;
    const double v3_warm_ratio = out.v3_cold_graph.median_us / out.v3_warm_graph.median_us;

    std::printf("  -> Cold L2 Graph: v3/v2 = %.3fx (Event: %.3fx) | v3/v0 = %.2fx | v3 = %.2f%% of cuBLASLt | MBU_D2D = %.2f%% (MBU_448 = %.2f%%)\n",
                v3_over_v2_gr, v3_over_v2_ev, v3_over_v0_gr, v3_pct_cublas,
                rf_v3_gr.mbu_d2d_pct, rf_v3_gr.mbu_theo_pct);
    std::printf("  -> Warm L2 Graph: v3/v2 = %.3fx (%.2f us -> %.2f us | %.2f GB/s -> %.2f GB/s) | v3 Warm/Cold = %.2fx\n",
                v3_over_v2_wm, out.v2_warm_graph.median_us, out.v3_warm_graph.median_us,
                rf_v2_wm.bw_gbs, rf_v3_wm.bw_gbs, v3_warm_ratio);

    CUDA_CHECK(cudaFree(d_y_cublas));
    CUDA_CHECK(cudaFree(d_y_v3));
    CUDA_CHECK(cudaFree(d_y_v2));
    CUDA_CHECK(cudaFree(d_y_v1));
    CUDA_CHECK(cudaFree(d_y_v0));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_x));

    return out;
}

void print_usage(const char* prog) {
    std::printf("Usage: %s [--ncu-mode] [--single-shape N K] [--iters M]\n", prog);
}

}  // namespace

int main(int argc, char** argv) {
    bool ncu_mode = false;
    bool has_single_shape = false;
    int single_N = 0;
    int single_K = 0;
    int measure_iters = 60;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) {
            ncu_mode = true;
        } else if (std::strcmp(argv[i], "--single-shape") == 0 && i + 2 < argc) {
            has_single_shape = true;
            single_N = std::atoi(argv[++i]);
            single_K = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            measure_iters = std::atoi(argv[++i]);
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
            {"Qwen4-Proj (main)", 2048, 2048},
            {"Qwen4-MoE-GateUp ", 512, 2048},
            {"Qwen4-MoE-Down   ", 2048, 512},
        };
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Lesson 1.4 GEMV BF16 v3 Warp Shuffle (__shfl_xor_sync) ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | L2: %.1f MiB | GlobalMem: %.1f MiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));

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
        auto sum = benchmark_shape(sp, flusher, stream, measure_iters);
        all_pass = all_pass && sum.pass_v3_ref && sum.pass_v3_cublas;
        summaries.push_back(std::move(sum));
    }

    std::printf("\n================================================== SUMMARY (Cold L2 Graph) ==================================================\n");
    std::printf("%-11s | %-4s | %7s | %7s | %7s | %7s | %8s | %7s | %7s | %8s | %6s | %6s | %7s\n",
                "Shape", "Acc", "v0(us)", "v1(us)", "v2(us)", "v3(us)", "v3 GB/s", "v3 MBU",
                "cuB(us)", "cuB GB/s", "v3/v2", "v3/v0", "v3/cuB");
    std::printf("------------+------+---------+---------+---------+---------+----------+---------+---------+----------+--------+--------+--------\n");
    for (const auto& s : summaries) {
        const auto rf_v3 = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.v3_cold_graph.median_us);
        const auto rf_cb = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.cublas_cold_graph.median_us);
        char shape_buf[32];
        std::snprintf(shape_buf, sizeof(shape_buf), "%dx%d", s.spec.N, s.spec.K);
        std::printf("%-11s | %-4s | %7.2f | %7.2f | %7.2f | %7.2f | %8.2f | %6.2f%% | %7.2f | %8.2f | %5.3fx | %5.2fx | %6.2f%%\n",
                    shape_buf,
                    (s.pass_v3_ref && s.pass_v3_cublas) ? "PASS" : "FAIL",
                    s.v0_cold_graph.median_us,
                    s.v1_cold_graph.median_us,
                    s.v2_cold_graph.median_us,
                    s.v3_cold_graph.median_us, rf_v3.bw_gbs, rf_v3.mbu_d2d_pct,
                    s.cublas_cold_graph.median_us, rf_cb.bw_gbs,
                    s.v2_cold_graph.median_us / s.v3_cold_graph.median_us,
                    s.v0_cold_graph.median_us / s.v3_cold_graph.median_us,
                    (rf_v3.bw_gbs / rf_cb.bw_gbs) * 100.0);
    }

    std::printf("\n================================== SUMMARY (Warm L2 Graph: v2 SMEM vs v3 Shuffle) ==================================\n");
    std::printf("%-11s | %7s | %8s | %7s | %8s | %7s | %8s | %7s\n",
                "Shape", "v2(us)", "v2 GB/s", "v3(us)", "v3 GB/s", "cuB(us)", "cuB GB/s", "v3/v2");
    std::printf("------------+---------+----------+---------+----------+---------+----------+--------\n");
    for (const auto& s : summaries) {
        const auto rf_v2w = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.v2_warm_graph.median_us);
        const auto rf_v3w = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.v3_warm_graph.median_us);
        const auto rf_cbw = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.cublas_warm_graph.median_us);
        char shape_buf[32];
        std::snprintf(shape_buf, sizeof(shape_buf), "%dx%d", s.spec.N, s.spec.K);
        std::printf("%-11s | %7.2f | %8.2f | %7.2f | %8.2f | %7.2f | %8.2f | %6.3fx\n",
                    shape_buf,
                    s.v2_warm_graph.median_us, rf_v2w.bw_gbs,
                    s.v3_warm_graph.median_us, rf_v3w.bw_gbs,
                    s.cublas_warm_graph.median_us, rf_cbw.bw_gbs,
                    s.v2_warm_graph.median_us / s.v3_warm_graph.median_us);
    }
    std::printf("====================================================================================================================\n");
    std::printf("Graph modes: v0=%s | v1=%s | v2=%s | v3=%s | cuBLASLt=%s\n",
                summaries.front().v0_cold_graph.mode,
                summaries.front().v1_cold_graph.mode,
                summaries.front().v2_cold_graph.mode,
                summaries.front().v3_cold_graph.mode,
                summaries.front().cublas_cold_graph.mode);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
