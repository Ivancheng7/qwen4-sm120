#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/gemv.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr std::array<int, 5> kSplitKValues = {1, 2, 4, 8, 16};
constexpr std::array<int, 3> kMultiRowValues = {1, 2, 4};
constexpr std::array<int, 2> kSmallBlockWarps = {4, 2};
constexpr std::array<int, 4> kComboSplitKValues = {2, 4, 8, 16};
constexpr int kColdGraphIters = 80;

struct ShapeSpec {
    const char* tag;
    int N;
    int K;
};

struct SplitKPoint {
    int split_k = 1;
    qwen4::judge::TimingStats e2e_cold_graph;     // [flush -> start -> partial + reduce -> stop]
    qwen4::judge::TimingStats partial_cold_graph; // [flush -> start -> partial only -> stop]
    qwen4::judge::TimingStats reduce_warm_graph;  // 400x batched warm-L2 graph (0.005 us resolution)
    qwen4::judge::AccuracyReport acc_ref;
    qwen4::judge::AccuracyReport acc_cublas;
};

struct MultiRowPoint {
    int rows_per_warp = 1;
    qwen4::judge::TimingStats cold_graph;
    qwen4::judge::TimingStats warm_graph;
    qwen4::judge::AccuracyReport acc_ref;
    qwen4::judge::AccuracyReport acc_cublas;
};

struct BonusPoint {
    std::string label;
    qwen4::judge::TimingStats cold_graph;
    qwen4::judge::AccuracyReport acc_ref;
    qwen4::judge::AccuracyReport acc_cublas;
};

struct ShapeSummary {
    ShapeSpec spec;
    bool all_acc_pass = false;

    // Baselines (Cold L2 Graph)
    qwen4::judge::TimingStats v0_cold_graph;
    qwen4::judge::TimingStats v1_cold_graph;
    qwen4::judge::TimingStats v2_cold_graph;
    qwen4::judge::TimingStats v3_cold_graph;
    qwen4::judge::TimingStats v3_warm_graph;
    qwen4::judge::TimingStats cublas_cold_graph;
    qwen4::judge::TimingStats cublas_warm_graph;
    int cublas_algo_idx = 0;
    int cublas_algo_total = 0;

    // Experiment A: Pure Split-K curve (S = 1, 2, 4, 8, 16)
    std::vector<SplitKPoint> splitk_points;

    // Experiment B: Pure Multi-Row x reuse (R = 1, 2, 4)
    std::vector<MultiRowPoint> multirow_points;

    // Bonus exploration: Small-Block (W=4, 2) + Split-K+MultiRow (R=2, S=2,4,8,16)
    std::vector<BonusPoint> bonus_points;

    // Best v4 config across all v4 variants (Cold L2 Graph median)
    std::string v4_best_label;
    double v4_best_us = 0.0;
};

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
        float* d_ws = nullptr;
        const std::size_t ws_bytes = gemv_bf16_v4_splitk_workspace_bytes(sp.N, 16);

        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y, static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        flusher.flush(stream);
        gemv_bf16_v4_multirow(d_x, d_W, d_y, sp.N, sp.K, 2, stream);
        flusher.flush(stream);
        gemv_bf16_v4_multirow(d_x, d_W, d_y, sp.N, sp.K, 4, stream);
        flusher.flush(stream);
        gemv_bf16_v4_splitk(d_x, d_W, d_y, sp.N, sp.K, 4, d_ws, stream);
        flusher.flush(stream);
        gemv_bf16_v4_smallblock(d_x, d_W, d_y, sp.N, sp.K, 4, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::printf("[NCU-MODE] Executed v4 kernels (%s: N=%d, K=%d)\n", sp.tag, sp.N, sp.K);

        CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_y));
        CUDA_CHECK(cudaFree(d_W));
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
        1337u + static_cast<unsigned int>(sp.N) * 31u + static_cast<unsigned int>(sp.K));

    const std::size_t bytes_x = h_x.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_W = h_W.size() * sizeof(__nv_bfloat16);
    const std::size_t bytes_y = static_cast<std::size_t>(sp.N) * sizeof(__nv_bfloat16);
    const std::size_t max_ws_bytes = gemv_bf16_v4_splitk_workspace_bytes(sp.N, 16);

    __nv_bfloat16* d_x = nullptr;
    __nv_bfloat16* d_W = nullptr;
    __nv_bfloat16* d_y = nullptr;
    __nv_bfloat16* d_y_cublas = nullptr;
    float* d_ws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x, bytes_x));
    CUDA_CHECK(cudaMalloc(&d_W, bytes_W));
    CUDA_CHECK(cudaMalloc(&d_y, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_y_cublas, bytes_y));
    CUDA_CHECK(cudaMalloc(&d_ws, max_ws_bytes));

    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), bytes_x, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), bytes_W, cudaMemcpyHostToDevice));

    // Reference: CPU FP64 + cuBLASLt (best cold-L2 heuristic)
    qwen4::judge::CublasLtGemvBf16 cublas_ref(sp.N, sp.K);
    cublas_ref.select_best_algo(d_x, d_W, d_y_cublas, flusher, stream);
    out.cublas_algo_idx = cublas_ref.best_candidate_idx();
    out.cublas_algo_total = cublas_ref.num_candidates();

    CUDA_CHECK(cudaMemset(d_y_cublas, 0, bytes_y));
    cublas_ref.run(d_x, d_W, d_y_cublas, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_y_cublas(static_cast<std::size_t>(sp.N));
    CUDA_CHECK(cudaMemcpy(h_y_cublas.data(), d_y_cublas, bytes_y, cudaMemcpyDeviceToHost));
    const auto ref_fp64 = qwen4::judge::cpu_gemv_bf16_reference(h_x, h_W, sp.N, sp.K);
    const auto acc_cublas_ref = qwen4::judge::check_bf16_accuracy(h_y_cublas, ref_fp64);

    std::vector<__nv_bfloat16> h_y_tmp(static_cast<std::size_t>(sp.N));
    auto eval_accuracy = [&](auto&& launch_fn, bool poison_ws) {
        CUDA_CHECK(cudaMemset(d_y, 0xFF, bytes_y));
        if (poison_ws) {
            // Fill workspace with 0xFF (NaN pattern) to prove zero cudaMemset dependency
            CUDA_CHECK(cudaMemset(d_ws, 0xFF, max_ws_bytes));
        }
        launch_fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_y_tmp.data(), d_y, bytes_y, cudaMemcpyDeviceToHost));
        return std::make_pair(
            qwen4::judge::check_bf16_accuracy(h_y_tmp, ref_fp64),
            qwen4::judge::check_bf16_vs_bf16(h_y_tmp, h_y_cublas));
    };

    bool all_ok = acc_cublas_ref.pass;

    // -------------------------------------------------------------------------
    // Baselines: v0, v1, v2, v3, cuBLASLt
    // -------------------------------------------------------------------------
    auto launch_v0 = [&](cudaStream_t s) { gemv_bf16_v0_naive(d_x, d_W, d_y, sp.N, sp.K, s); };
    auto launch_v1 = [&](cudaStream_t s) { gemv_bf16_v1_coalesced(d_x, d_W, d_y, sp.N, sp.K, s); };
    auto launch_v2 = [&](cudaStream_t s) { gemv_bf16_v2_vec128(d_x, d_W, d_y, sp.N, sp.K, s); };
    auto launch_v3 = [&](cudaStream_t s) { gemv_bf16_v3_shuffle(d_x, d_W, d_y, sp.N, sp.K, s); };
    auto launch_cb = [&](cudaStream_t s) { cublas_ref.run(d_x, d_W, d_y_cublas, s); };

    const auto acc_v3 = eval_accuracy(launch_v3, false);
    all_ok = all_ok && acc_v3.first.pass && acc_v3.second.pass;

    out.v0_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v0, flusher, stream, 6, kColdGraphIters);
    out.v1_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v1, flusher, stream, 6, kColdGraphIters);
    out.v2_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v2, flusher, stream, 6, kColdGraphIters);
    out.v3_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_v3, flusher, stream, 6, kColdGraphIters);
    out.v3_warm_graph = qwen4::judge::measure_warm_l2_graph(launch_v3, stream, 40, 400, 15);
    out.cublas_cold_graph = qwen4::judge::measure_cold_l2_graph(launch_cb, flusher, stream, 6, kColdGraphIters);
    out.cublas_warm_graph = qwen4::judge::measure_warm_l2_graph(launch_cb, stream, 40, 400, 15);

    // -------------------------------------------------------------------------
    // Experiment A: Pure Split-K sweep (S = 1, 2, 4, 8, 16; R = 1, W = 8)
    // -------------------------------------------------------------------------
    for (int s_val : kSplitKValues) {
        SplitKPoint pt;
        pt.split_k = s_val;
        auto launch_sk = [&, s_val](cudaStream_t s) {
            gemv_bf16_v4_splitk(d_x, d_W, d_y, sp.N, sp.K, s_val, (s_val > 1 ? d_ws : nullptr), s);
        };
        auto acc = eval_accuracy(launch_sk, s_val > 1);
        pt.acc_ref = acc.first;
        pt.acc_cublas = acc.second;
        all_ok = all_ok && pt.acc_ref.pass && pt.acc_cublas.pass;

        if (s_val == 1) {
            pt.e2e_cold_graph = out.v3_cold_graph;
            pt.partial_cold_graph = out.v3_cold_graph;
        } else {
            auto launch_part = [&, s_val](cudaStream_t s) {
                gemv_bf16_v4_splitk_partial(d_x, d_W, d_ws, sp.N, sp.K, s_val, s);
            };
            auto launch_red = [&, s_val](cudaStream_t s) {
                gemv_bf16_v4_splitk_reduce(d_ws, d_y, sp.N, s_val, s);
            };
            pt.e2e_cold_graph =
                qwen4::judge::measure_cold_l2_graph(launch_sk, flusher, stream, 6, kColdGraphIters);
            pt.partial_cold_graph =
                qwen4::judge::measure_cold_l2_graph(launch_part, flusher, stream, 6, kColdGraphIters);
            // In real Split-K execution, workspace sits hot in L2 immediately after Stage 1.
            // Batching 400x in a CUDA Graph avoids the ~2.048 us single-event timer quantization floor.
            pt.reduce_warm_graph =
                qwen4::judge::measure_warm_l2_graph(launch_red, stream, 40, 400, 15);
        }
        out.splitk_points.push_back(std::move(pt));
    }

    // -------------------------------------------------------------------------
    // Experiment B: Pure Multi-Row x Register Reuse (R = 1, 2, 4; S = 1, W = 8)
    // -------------------------------------------------------------------------
    for (int r_val : kMultiRowValues) {
        MultiRowPoint pt;
        pt.rows_per_warp = r_val;
        auto launch_mr = [&, r_val](cudaStream_t s) {
            gemv_bf16_v4_multirow(d_x, d_W, d_y, sp.N, sp.K, r_val, s);
        };
        auto acc = eval_accuracy(launch_mr, false);
        pt.acc_ref = acc.first;
        pt.acc_cublas = acc.second;
        all_ok = all_ok && pt.acc_ref.pass && pt.acc_cublas.pass;

        if (r_val == 1) {
            pt.cold_graph = out.v3_cold_graph;
            pt.warm_graph = out.v3_warm_graph;
        } else {
            pt.cold_graph =
                qwen4::judge::measure_cold_l2_graph(launch_mr, flusher, stream, 6, kColdGraphIters);
            pt.warm_graph = qwen4::judge::measure_warm_l2_graph(launch_mr, stream, 40, 400, 15);
        }
        out.multirow_points.push_back(std::move(pt));
    }

    // -------------------------------------------------------------------------
    // Bonus Exploration: Small-Block (W=4, 2) + Combined Split-K & Multi-Row (R=2)
    // -------------------------------------------------------------------------
    for (int w_val : kSmallBlockWarps) {
        BonusPoint bp;
        bp.label = "SmallBlk(W=" + std::to_string(w_val) + ",R=1,S=1)";
        auto launch_sb = [&, w_val](cudaStream_t s) {
            gemv_bf16_v4_smallblock(d_x, d_W, d_y, sp.N, sp.K, w_val, s);
        };
        auto acc = eval_accuracy(launch_sb, false);
        bp.acc_ref = acc.first;
        bp.acc_cublas = acc.second;
        all_ok = all_ok && bp.acc_ref.pass && bp.acc_cublas.pass;
        bp.cold_graph =
            qwen4::judge::measure_cold_l2_graph(launch_sb, flusher, stream, 6, kColdGraphIters);
        out.bonus_points.push_back(std::move(bp));
    }

    for (int s_val : kComboSplitKValues) {
        BonusPoint bp;
        bp.label = "SplitK+MR(S=" + std::to_string(s_val) + ",R=2)";
        auto launch_combo = [&, s_val](cudaStream_t s) {
            gemv_bf16_v4_splitk_multirow(d_x, d_W, d_y, sp.N, sp.K, s_val, 2, d_ws, s);
        };
        auto acc = eval_accuracy(launch_combo, true);
        bp.acc_ref = acc.first;
        bp.acc_cublas = acc.second;
        all_ok = all_ok && bp.acc_ref.pass && bp.acc_cublas.pass;
        bp.cold_graph =
            qwen4::judge::measure_cold_l2_graph(launch_combo, flusher, stream, 6, kColdGraphIters);
        out.bonus_points.push_back(std::move(bp));
    }

    out.all_acc_pass = all_ok;

    // Pick best v4 configuration (Cold L2 Graph median, tie-break by mean)
    out.v4_best_label = "v3(S=1,R=1)";
    out.v4_best_us = out.v3_cold_graph.median_us;
    double best_mean_us = out.v3_cold_graph.mean_us;
    auto consider_best = [&](const std::string& name, const qwen4::judge::TimingStats& ts) {
        if (ts.median_us < out.v4_best_us - 1e-6 ||
            (std::abs(ts.median_us - out.v4_best_us) <= 1e-6 && ts.mean_us < best_mean_us)) {
            out.v4_best_us = ts.median_us;
            best_mean_us = ts.mean_us;
            out.v4_best_label = name;
        }
    };
    for (const auto& pt : out.splitk_points) {
        if (pt.split_k > 1) {
            consider_best("SplitK(S=" + std::to_string(pt.split_k) + ")", pt.e2e_cold_graph);
        }
    }
    for (const auto& pt : out.multirow_points) {
        if (pt.rows_per_warp > 1) {
            consider_best("MultiRow(R=" + std::to_string(pt.rows_per_warp) + ")", pt.cold_graph);
        }
    }
    for (const auto& bp : out.bonus_points) {
        consider_best(bp.label, bp.cold_graph);
    }

    // -------------------------------------------------------------------------
    // Per-Shape Detailed Report
    // -------------------------------------------------------------------------
    const double w_mib = static_cast<double>(bytes_W) / (1024.0 * 1024.0);
    const auto rf_v3 = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.v3_cold_graph.median_us);
    const auto rf_cb = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, out.cublas_cold_graph.median_us);

    std::printf("\n================================================================================================================================\n");
    std::printf("Shape: %s | N=%d, K=%d | W=%.2f MiB | MinTraffic=%.3f MB | AI=%.3f FLOP/B | cuBLASLt #%d/%d (%.2f us, %.2f GB/s)\n",
                sp.tag, sp.N, sp.K, w_mib,
                static_cast<double>(rf_v3.min_bytes) * 1e-6,
                rf_v3.arithmetic_intensity,
                out.cublas_algo_idx, out.cublas_algo_total,
                out.cublas_cold_graph.median_us, rf_cb.bw_gbs);
    std::printf("--------------------------------------------------------------------------------------------------------------------------------\n");

    // Accuracy Regression Table
    std::printf("[Accuracy Regression] (workspace pre-poisoned with 0xFF NaN before every Split-K check)\n");
    auto print_acc = [](const char* label, const qwen4::judge::AccuracyReport& r_fp64, const qwen4::judge::AccuracyReport& r_cb) {
        std::printf("  %-24s | vs FP64: %-4s (max=%.6f, cos=%.7f) | vs cuBLASLt: %-4s (max=%.6f, cos=%.7f)\n",
                    label,
                    r_fp64.pass ? "PASS" : "FAIL", r_fp64.max_abs_err, r_fp64.cosine_similarity,
                    r_cb.pass ? "PASS" : "FAIL", r_cb.max_abs_err, r_cb.cosine_similarity);
    };
    for (const auto& pt : out.multirow_points) {
        if (pt.rows_per_warp == 1) continue;
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "MultiRow(R=%d)", pt.rows_per_warp);
        print_acc(lbl, pt.acc_ref, pt.acc_cublas);
    }
    for (const auto& pt : out.splitk_points) {
        if (pt.split_k == 1) continue;
        char lbl[32];
        std::snprintf(lbl, sizeof(lbl), "SplitK(S=%d)", pt.split_k);
        print_acc(lbl, pt.acc_ref, pt.acc_cublas);
    }
    for (const auto& bp : out.bonus_points) {
        print_acc(bp.label.c_str(), bp.acc_ref, bp.acc_cublas);
    }

    // Experiment A Table: Split-K Curve (S = 1, 2, 4, 8, 16)
    std::printf("\n[Experiment A — Pure Split-K Curve: S = 1, 2, 4, 8, 16 (R=1, W=8, Cold L2 CUDA Graph, %d iters)]\n",
                kColdGraphIters);
    std::printf("  %3s | %11s | %5s | %6s | %6s | %8s | %8s | %8s | %7s | %8s | %7s | %6s | %6s\n",
                "S", "Grid(bx,by)", "Blks", "Kvec/S", "Lanes",
                "E2E(us)", "Mean(us)", "BW(GB/s)", "MBU_D2D",
                "Part(us)", "Red(us)", "Red%", "vs S=1");
    std::printf("  ----+-------------+-------+--------+--------+----------+----------+----------+---------+----------+---------+--------+-------\n");
    const int bx_r1 = qwen4::div_up(sp.N, 8);
    const int k_vec_total = sp.K >> 3;
    const double s1_us = out.splitk_points.front().e2e_cold_graph.median_us;
    for (const auto& pt : out.splitk_points) {
        const auto rf = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, pt.e2e_cold_graph.median_us);
        const int total_blks = bx_r1 * pt.split_k;
        const double kvec_per_s = static_cast<double>(k_vec_total) / static_cast<double>(pt.split_k);
        const int active_lanes = std::min(32, std::max(1, k_vec_total / pt.split_k));
        char grid_buf[24];
        std::snprintf(grid_buf, sizeof(grid_buf), "(%d,%d)", bx_r1, pt.split_k);
        const double part_us = pt.partial_cold_graph.median_us;
        const double red_us = (pt.split_k == 1) ? 0.0 : pt.reduce_warm_graph.median_us;
        const double red_pct = (pt.e2e_cold_graph.median_us > 0.0)
                                   ? (100.0 * red_us / pt.e2e_cold_graph.median_us)
                                   : 0.0;
        const double speedup = s1_us / pt.e2e_cold_graph.median_us;
        std::printf("  %3d | %11s | %5d | %6.1f | %3d/32 | %8.2f | %8.2f | %8.2f | %6.2f%% | %8.2f | %7.2f | %5.1f%% | %5.3fx\n",
                    pt.split_k, grid_buf, total_blks, kvec_per_s, active_lanes,
                    pt.e2e_cold_graph.median_us, pt.e2e_cold_graph.mean_us,
                    rf.bw_gbs, rf.mbu_d2d_pct,
                    part_us, red_us, red_pct, speedup);
    }

    // Experiment B Table: Multi-Row x Register Reuse (R = 1, 2, 4)
    std::printf("\n[Experiment B — Pure Multi-Row x Register Reuse: R = 1(v3), 2, 4 (S=1, W=8)]\n");
    std::printf("  %3s | %6s | %7s | %8s | %8s | %8s | %7s | %7s | %8s | %8s | %7s\n",
                "R", "Blks", "Blk/SM",
                "Cold(us)", "Mean(us)", "ColdBW", "MBU_D2D", "C vs R1",
                "Warm(us)", "WarmBW", "W vs R1");
    std::printf("  ----+--------+---------+----------+----------+----------+---------+---------+----------+----------+--------\n");
    const double r1_cold_us = out.multirow_points.front().cold_graph.median_us;
    const double r1_warm_us = out.multirow_points.front().warm_graph.median_us;
    for (const auto& pt : out.multirow_points) {
        const int blks = qwen4::div_up(sp.N, 8 * pt.rows_per_warp);
        const double blk_per_sm = static_cast<double>(blks) / static_cast<double>(qwen4::hw::kSmCount);
        const auto rf_c = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, pt.cold_graph.median_us);
        const auto rf_w = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, pt.warm_graph.median_us);
        std::printf("  %3d | %6d | %7.2f | %8.2f | %8.2f | %8.2f | %6.2f%% | %6.3fx | %8.2f | %8.2f | %6.3fx\n",
                    pt.rows_per_warp, blks, blk_per_sm,
                    pt.cold_graph.median_us, pt.cold_graph.mean_us,
                    rf_c.bw_gbs, rf_c.mbu_d2d_pct, r1_cold_us / pt.cold_graph.median_us,
                    pt.warm_graph.median_us, rf_w.bw_gbs, r1_warm_us / pt.warm_graph.median_us);
    }

    // Bonus Table
    std::printf("\n[Bonus Exploration — Small-Block (0 Reduce) & Split-K + Multi-Row (R=2) (Cold L2 Graph)]\n");
    std::printf("  %-24s | %8s | %8s | %8s | %9s | %7s | %7s | %8s\n",
                "Variant", "med(us)", "mean(us)", "min(us)", "BW(GB/s)", "MBU_D2D", "vs v3", "vs cuB");
    std::printf("  -------------------------+----------+----------+----------+-----------+---------+---------+---------\n");
    for (const auto& bp : out.bonus_points) {
        const auto rf = qwen4::judge::compute_gemv_bf16_roofline(sp.N, sp.K, bp.cold_graph.median_us);
        std::printf("  %-24s | %8.2f | %8.2f | %8.2f | %9.2f | %6.2f%% | %6.3fx | %7.2f%%\n",
                    bp.label.c_str(),
                    bp.cold_graph.median_us, bp.cold_graph.mean_us, bp.cold_graph.min_us,
                    rf.bw_gbs, rf.mbu_d2d_pct,
                    out.v3_cold_graph.median_us / bp.cold_graph.median_us,
                    (rf.bw_gbs / rf_cb.bw_gbs) * 100.0);
    }

    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_y_cublas));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_W));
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
            {"Qwen4-MoE-GateUp (Target)", 512, 2048},
            {"Qwen4-Proj (main)        ", 2048, 2048},
            {"Qwen4-MoE-Down           ", 2048, 512},
        };
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Lesson 1.5 GEMV BF16 v4 Split-K & Multi-Row Register Reuse ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | MaxThr/SM: %d | MaxBlk/SM: %d | Regs/SM: %d | L2: %.1f MiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor, prop.maxBlocksPerMultiProcessor,
                prop.regsPerMultiprocessor,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0));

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

    // Grand Evolution Summary Table (v0 -> v1 -> v2 -> v3 -> v4 best vs cuBLASLt)
    std::printf("\n=============================================== GRAND EVOLUTION (Cold L2 CUDA Graph) ===============================================\n");
    std::printf("%-10s | %-4s | %7s | %7s | %7s | %7s | %7s | %8s | %7s | %-21s | %7s | %8s | %6s | %7s\n",
                "Shape", "Acc", "v0(us)", "v1(us)", "v2(us)", "v3(us)", "v4(us)", "v4 GB/s", "v4 MBU",
                "v4 Best Config", "cuB(us)", "cuB GB/s", "v4/v3", "v4/cuB");
    std::printf("-----------+------+---------+---------+---------+---------+---------+----------+---------+-----------------------+---------+----------+--------+--------\n");
    for (const auto& s : summaries) {
        const auto rf_v4 = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.v4_best_us);
        const auto rf_cb = qwen4::judge::compute_gemv_bf16_roofline(s.spec.N, s.spec.K, s.cublas_cold_graph.median_us);
        char shape_buf[32];
        std::snprintf(shape_buf, sizeof(shape_buf), "%dx%d", s.spec.N, s.spec.K);
        std::printf("%-10s | %-4s | %7.2f | %7.2f | %7.2f | %7.2f | %7.2f | %8.2f | %6.2f%% | %-21s | %7.2f | %8.2f | %5.3fx | %6.2f%%\n",
                    shape_buf,
                    s.all_acc_pass ? "PASS" : "FAIL",
                    s.v0_cold_graph.median_us,
                    s.v1_cold_graph.median_us,
                    s.v2_cold_graph.median_us,
                    s.v3_cold_graph.median_us,
                    s.v4_best_us,
                    rf_v4.bw_gbs,
                    rf_v4.mbu_d2d_pct,
                    s.v4_best_label.c_str(),
                    s.cublas_cold_graph.median_us,
                    rf_cb.bw_gbs,
                    s.v3_cold_graph.median_us / s.v4_best_us,
                    (rf_v4.bw_gbs / rf_cb.bw_gbs) * 100.0);
    }
    std::printf("====================================================================================================================================\n");
    std::printf("Graph mode: %s | Overall Accuracy Gate: %s\n",
                summaries.front().v3_cold_graph.mode,
                all_pass ? "PASS" : "FAIL");

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
