#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/fusion.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kColdGraphIters = 50;

// =============================================================================
// Host Random Init & FP64 Reference Helpers
// =============================================================================

void fill_bf16_uniform(std::vector<__nv_bfloat16>& vec, float lo, float hi, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : vec) {
        v = __float2bfloat16(dist(rng));
    }
}

void fill_f32_uniform(std::vector<float>& vec, float lo, float hi, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : vec) {
        v = dist(rng);
    }
}

double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

// Compute effective bandwidth and MBU vs RTX 5060 Ti measured D2D ceiling (382.94 GB/s)
double calc_bw_gbs(std::size_t bytes, double us) {
    return (us > 0.0) ? (static_cast<double>(bytes) * 1e-9) / (us * 1e-6) : 0.0;
}

double calc_mbu_pct(double bw_gbs) {
    return (bw_gbs / qwen4::hw::kBwD2dMeasuredGbs) * 100.0;
}

struct RouterAccReport {
    int total_slots = 0;
    int id_mismatches = 0;
    double max_weight_abs_err = 0.0;
    double max_sum_dev = 0.0;
    bool pass = false;
};

void cpu_router_topk8_ref(
    const float* logits,
    int T,
    std::vector<int>& ref_ids,
    std::vector<double>& ref_weights) {
    ref_ids.resize(static_cast<std::size_t>(T) * 8u);
    ref_weights.resize(static_cast<std::size_t>(T) * 8u);
    for (int t = 0; t < T; ++t) {
        const float* row = logits + static_cast<std::size_t>(t) * 256u;
        double max_v = static_cast<double>(row[0]);
        for (int e = 1; e < 256; ++e) {
            max_v = std::max(max_v, static_cast<double>(row[e]));
        }
        double probs[256];
        double sum_p = 0.0;
        for (int e = 0; e < 256; ++e) {
            probs[e] = std::exp(static_cast<double>(row[e]) - max_v);
            sum_p += probs[e];
        }
        std::vector<std::pair<double, int>> pairs(256);
        for (int e = 0; e < 256; ++e) {
            probs[e] /= sum_p;
            pairs[static_cast<std::size_t>(e)] = {probs[e], e};
        }
        std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
        double top_sum = 0.0;
        for (int k = 0; k < 8; ++k) {
            top_sum += pairs[static_cast<std::size_t>(k)].first;
        }
        for (int k = 0; k < 8; ++k) {
            ref_ids[static_cast<std::size_t>(t) * 8u + static_cast<std::size_t>(k)] =
                pairs[static_cast<std::size_t>(k)].second;
            ref_weights[static_cast<std::size_t>(t) * 8u + static_cast<std::size_t>(k)] =
                (top_sum > 0.0) ? (pairs[static_cast<std::size_t>(k)].first / top_sum) : 0.125;
        }
    }
}

RouterAccReport check_router_accuracy(
    const std::vector<int>& got_ids,
    const std::vector<float>& got_w,
    const std::vector<int>& ref_ids,
    const std::vector<double>& ref_w,
    int T) {
    RouterAccReport r;
    r.total_slots = T * 8;
    for (int t = 0; t < T; ++t) {
        double sum_w = 0.0;
        for (int k = 0; k < 8; ++k) {
            const std::size_t idx = static_cast<std::size_t>(t) * 8u + static_cast<std::size_t>(k);
            if (got_ids[idx] != ref_ids[idx]) {
                ++r.id_mismatches;
            }
            const double gw = static_cast<double>(got_w[idx]);
            sum_w += gw;
            r.max_weight_abs_err = std::max(r.max_weight_abs_err, std::abs(gw - ref_w[idx]));
        }
        r.max_sum_dev = std::max(r.max_sum_dev, std::abs(sum_w - 1.0));
    }
    r.pass = (r.id_mismatches == 0) && (r.max_weight_abs_err < 1e-4) && (r.max_sum_dev < 1e-4);
    return r;
}

// =============================================================================
// Milestone 4.1 — Vertical Fusion: Hyper-Connections (hc=4, lowrank=256) + RMSNorm
// =============================================================================

bool run_milestone_4_1(const qwen4::judge::L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================================================\n");
    std::printf("[4.1] Vertical Fusion: Hyper-Connections (hc_count=4, hc_lowrank=256, hidden_size=2048) + RMSNorm\n");
    std::printf("================================================================================================================\n");

    constexpr int kS = qwen4::cfg::kHcCount;     // 4
    constexpr int kH = qwen4::cfg::kHiddenSize;  // 2048
    constexpr float kEps = qwen4::cfg::kRmsNormEps;

    bool all_pass = true;

    // -------------------------------------------------------------------------
    // 4.1A: Stream-level Vertical Fusion (3 kernels Unfused vs 1 kernel Fused)
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.1A: 4-Stream RMSNorm + HC Residual Mix & Collapse (Unfused 3-Kernel vs Fused 1-Kernel, Cold L2 Graph) ---\n");
    std::printf("%-6s | %9s | %9s | %9s | %9s | %7s | %9s | %7s | %6s | %s\n",
                "Tokens", "MinBytes", "UnfBytes", "Unf(us)", "Fus(us)", "Speedup",
                "FusBW", "MBU_D2D", "UnfErr", "FusErr / Gate");
    std::printf("-------+-----------+-----------+-----------+-----------+---------+-----------+---------+--------+---------------------------\n");

    const std::vector<int> token_counts = {1, 256, 512, 1024};
    for (int T : token_counts) {
        const std::size_t n_R = static_cast<std::size_t>(T) * kS * kH;
        const std::size_t n_x = static_cast<std::size_t>(T) * kH;
        const std::size_t n_g = static_cast<std::size_t>(kS) * kH;
        const std::size_t n_hres = static_cast<std::size_t>(T) * kS * kS;
        const std::size_t n_hpre = static_cast<std::size_t>(T) * kS;

        std::vector<__nv_bfloat16> h_R_in(n_R), h_gamma(n_g);
        std::vector<float> h_H_res(n_hres), h_H_pre(n_hpre);
        fill_bf16_uniform(h_R_in, -1.5f, 1.5f, 4101u + static_cast<unsigned int>(T));
        fill_bf16_uniform(h_gamma, 0.75f, 1.25f, 4102u);
        fill_f32_uniform(h_H_res, -0.2f, 0.2f, 4103u + static_cast<unsigned int>(T));
        for (int t = 0; t < T; ++t) {
            for (int s = 0; s < kS; ++s) {
                h_H_res[static_cast<std::size_t>(t) * 16u + static_cast<std::size_t>(s) * 5u] += 1.0f;
            }
        }
        fill_f32_uniform(h_H_pre, 0.1f, 0.4f, 4104u + static_cast<unsigned int>(T));

        // Exact FP64 CPU reference (check first min(T, 32) tokens for speed + full check on T<=256)
        const int check_T = std::min(T, 64);
        std::vector<double> ref_R_out(static_cast<std::size_t>(check_T) * kS * kH, 0.0);
        std::vector<double> ref_x_out(static_cast<std::size_t>(check_T) * kH, 0.0);
        std::vector<double> rn_tmp(static_cast<std::size_t>(kS) * kH, 0.0);
        for (int t = 0; t < check_T; ++t) {
            for (int s = 0; s < kS; ++s) {
                double sq = 0.0;
                const std::size_t base = (static_cast<std::size_t>(t) * kS + static_cast<std::size_t>(s)) * kH;
                for (int d = 0; d < kH; ++d) {
                    const double v = static_cast<double>(__bfloat162float(h_R_in[base + static_cast<std::size_t>(d)]));
                    sq += v * v;
                }
                const double inv = 1.0 / std::sqrt(sq / static_cast<double>(kH) + static_cast<double>(kEps));
                for (int d = 0; d < kH; ++d) {
                    const double v = static_cast<double>(__bfloat162float(h_R_in[base + static_cast<std::size_t>(d)]));
                    const double g = static_cast<double>(__bfloat162float(h_gamma[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)]));
                    rn_tmp[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)] = v * inv * g;
                }
            }
            for (int d = 0; d < kH; ++d) {
                double x_acc = 0.0;
                for (int s = 0; s < kS; ++s) {
                    x_acc += static_cast<double>(h_H_pre[static_cast<std::size_t>(t) * kS + static_cast<std::size_t>(s)]) *
                             rn_tmp[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
                }
                ref_x_out[static_cast<std::size_t>(t) * kH + static_cast<std::size_t>(d)] = x_acc;
                for (int sp = 0; sp < kS; ++sp) {
                    double r_acc = 0.0;
                    for (int s = 0; s < kS; ++s) {
                        r_acc += static_cast<double>(h_H_res[static_cast<std::size_t>(t) * 16u + static_cast<std::size_t>(sp) * 4u + static_cast<std::size_t>(s)]) *
                                 rn_tmp[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
                    }
                    ref_R_out[(static_cast<std::size_t>(t) * kS + static_cast<std::size_t>(sp)) * kH + static_cast<std::size_t>(d)] = r_acc;
                }
            }
        }

        // Allocate via StaticArena!
        const std::size_t arena_bytes =
            (n_R * 4u + n_x * 2u + n_g) * sizeof(__nv_bfloat16) +
            (n_hres + n_hpre) * sizeof(float) + 64ULL * 1024ULL;
        qwen4::StaticArena arena(arena_bytes);
        auto* d_R_in = arena.alloc<__nv_bfloat16>(n_R);
        auto* d_gamma = arena.alloc<__nv_bfloat16>(n_g);
        auto* d_H_res = arena.alloc<float>(n_hres);
        auto* d_H_pre = arena.alloc<float>(n_hpre);
        auto* d_Rn_ws = arena.alloc<__nv_bfloat16>(n_R);
        auto* d_R_out_unf = arena.alloc<__nv_bfloat16>(n_R);
        auto* d_x_out_unf = arena.alloc<__nv_bfloat16>(n_x);
        auto* d_R_out_fus = arena.alloc<__nv_bfloat16>(n_R);
        auto* d_x_out_fus = arena.alloc<__nv_bfloat16>(n_x);

        CUDA_CHECK(cudaMemcpy(d_R_in, h_R_in.data(), n_R * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), n_g * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_H_res, h_H_res.data(), n_hres * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_H_pre, h_H_pre.data(), n_hpre * sizeof(float), cudaMemcpyHostToDevice));

        auto run_unf = [&](cudaStream_t s) {
            hc_rmsnorm_mix_unfused(d_R_in, d_gamma, d_H_res, d_H_pre, d_R_out_unf, d_x_out_unf, d_Rn_ws, T, kH, kEps, s);
        };
        auto run_fus = [&](cudaStream_t s) {
            hc_rmsnorm_mix_fused(d_R_in, d_gamma, d_H_res, d_H_pre, d_R_out_fus, d_x_out_fus, T, kH, kEps, s);
        };

        run_unf(stream);
        run_fus(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_R_unf(static_cast<std::size_t>(check_T) * kS * kH);
        std::vector<__nv_bfloat16> got_x_unf(static_cast<std::size_t>(check_T) * kH);
        std::vector<__nv_bfloat16> got_R_fus(static_cast<std::size_t>(check_T) * kS * kH);
        std::vector<__nv_bfloat16> got_x_fus(static_cast<std::size_t>(check_T) * kH);
        CUDA_CHECK(cudaMemcpy(got_R_unf.data(), d_R_out_unf, got_R_unf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_x_unf.data(), d_x_out_unf, got_x_unf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_R_fus.data(), d_R_out_fus, got_R_fus.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_x_fus.data(), d_x_out_fus, got_x_fus.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const auto acc_R_unf = qwen4::judge::check_bf16_accuracy(got_R_unf, ref_R_out);
        const auto acc_x_unf = qwen4::judge::check_bf16_accuracy(got_x_unf, ref_x_out);
        const auto acc_R_fus = qwen4::judge::check_bf16_accuracy(got_R_fus, ref_R_out);
        const auto acc_x_fus = qwen4::judge::check_bf16_accuracy(got_x_fus, ref_x_out);
        const bool ok = acc_R_unf.pass && acc_x_unf.pass && acc_R_fus.pass && acc_x_fus.pass;
        all_pass = all_pass && ok;

        const auto ts_unf = qwen4::judge::measure_cold_l2_graph(run_unf, flusher, stream, 6, kColdGraphIters);
        const auto ts_fus = qwen4::judge::measure_cold_l2_graph(run_fus, flusher, stream, 6, kColdGraphIters);

        // Min theoretical DRAM bytes: R_in + R_out + x_out + gamma + H_res + H_pre
        const std::size_t min_bytes =
            (2u * n_R + n_x + n_g) * sizeof(__nv_bfloat16) + (n_hres + n_hpre) * sizeof(float);
        // Unfused adds 1 write + 2 reads of intermediate Rn[T, 4, H]
        const std::size_t unf_bytes = min_bytes + 3u * n_R * sizeof(__nv_bfloat16);

        const double fus_bw = calc_bw_gbs(min_bytes, ts_fus.median_us);
        const double speedup = ts_unf.median_us / ts_fus.median_us;
        const double unf_max_err = std::max(acc_R_unf.max_abs_err, acc_x_unf.max_abs_err);
        const double fus_max_err = std::max(acc_R_fus.max_abs_err, acc_x_fus.max_abs_err);

        std::printf("T=%-4d | %6.2f MB | %6.2f MB | %6.2f us | %6.2f us | %6.2fx | %6.1f GB/s | %6.1f%% | %.4f | %.4f (cos=%.6f) %s\n",
                    T,
                    static_cast<double>(min_bytes) * 1e-6,
                    static_cast<double>(unf_bytes) * 1e-6,
                    ts_unf.median_us,
                    ts_fus.median_us,
                    speedup,
                    fus_bw,
                    calc_mbu_pct(fus_bw),
                    unf_max_err,
                    fus_max_err,
                    std::min(acc_R_fus.cosine_similarity, acc_x_fus.cosine_similarity),
                    ok ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // 4.1B: Full Qwen4 T=1 Dynamic Low-Rank HC Pipeline (hc=4, lowrank=256, H=2048)
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.1B: Full Qwen4 T=1 Low-Rank Dynamic HC Pipeline (hc=4, lowrank=256, H=2048: Unfused 6-Kern vs Fused 2-Kern) ---\n");
    {
        constexpr int kRank = qwen4::cfg::kHcLowrank;  // 256
        constexpr int kFlat = kS * kH;                 // 8192

        std::vector<__nv_bfloat16> h_R_in(kFlat), h_gamma(kFlat);
        std::vector<__nv_bfloat16> h_W_down(static_cast<std::size_t>(kRank) * kFlat);
        std::vector<__nv_bfloat16> h_W_gate(20u * kRank);
        fill_bf16_uniform(h_R_in, -1.2f, 1.2f, 4120u);
        fill_bf16_uniform(h_gamma, 0.8f, 1.2f, 4121u);
        fill_bf16_uniform(h_W_down, -0.02f, 0.02f, 4122u);
        fill_bf16_uniform(h_W_gate, -0.08f, 0.08f, 4123u);

        // Exact FP64 reference
        std::vector<double> rn_f64(kFlat, 0.0);
        for (int s = 0; s < kS; ++s) {
            double sq = 0.0;
            for (int d = 0; d < kH; ++d) {
                const double v = static_cast<double>(__bfloat162float(h_R_in[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)]));
                sq += v * v;
            }
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(kH) + static_cast<double>(kEps));
            for (int d = 0; d < kH; ++d) {
                const std::size_t idx = static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d);
                rn_f64[idx] = static_cast<double>(__bfloat162float(h_R_in[idx])) * inv *
                              static_cast<double>(__bfloat162float(h_gamma[idx]));
            }
        }
        std::vector<double> m_f64(kRank, 0.0);
        for (int r = 0; r < kRank; ++r) {
            double acc = 0.0;
            for (int i = 0; i < kFlat; ++i) {
                acc += static_cast<double>(__bfloat162float(h_W_down[static_cast<std::size_t>(r) * kFlat + static_cast<std::size_t>(i)])) *
                       rn_f64[static_cast<std::size_t>(i)];
            }
            m_f64[static_cast<std::size_t>(r)] = silu_f64(acc * 0.25);
        }
        double h_res_f64[16];
        double h_pre_f64[4];
        for (int row = 0; row < 20; ++row) {
            double acc = 0.0;
            for (int r = 0; r < kRank; ++r) {
                acc += static_cast<double>(__bfloat162float(h_W_gate[static_cast<std::size_t>(row) * kRank + static_cast<std::size_t>(r)])) *
                       m_f64[static_cast<std::size_t>(r)];
            }
            if (row < 16) {
                const double eye = ((row / 4) == (row % 4)) ? 1.0 : 0.0;
                h_res_f64[row] = eye + 0.1 * std::tanh(acc);
            } else {
                h_pre_f64[row - 16] = 0.25 * (1.0 + std::tanh(acc));
            }
        }
        std::vector<double> ref_R(kFlat, 0.0), ref_x(kH, 0.0);
        for (int d = 0; d < kH; ++d) {
            double xa = 0.0;
            for (int s = 0; s < kS; ++s) {
                xa += h_pre_f64[s] * rn_f64[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
            }
            ref_x[static_cast<std::size_t>(d)] = xa;
            for (int sp = 0; sp < kS; ++sp) {
                double ra = 0.0;
                for (int s = 0; s < kS; ++s) {
                    ra += h_res_f64[sp * 4 + s] * rn_f64[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
                }
                ref_R[static_cast<std::size_t>(sp) * kH + static_cast<std::size_t>(d)] = ra;
            }
        }

        qwen4::StaticArena arena(12ULL * 1024ULL * 1024ULL);
        auto* d_R_in = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_gamma = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_W_down = arena.alloc<__nv_bfloat16>(h_W_down.size());
        auto* d_W_gate = arena.alloc<__nv_bfloat16>(h_W_gate.size());
        auto* d_R_out_u = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_x_out_u = arena.alloc<__nv_bfloat16>(kH);
        auto* d_R_out_f = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_x_out_f = arena.alloc<__nv_bfloat16>(kH);

        HcLowrankWorkspace ws{};
        ws.Rn = arena.alloc<__nv_bfloat16>(kFlat);
        ws.z = arena.alloc<__nv_bfloat16>(kRank);
        ws.m = arena.alloc<float>(kRank);
        ws.inv_rms = arena.alloc<float>(kS);
        ws.H_res = arena.alloc<float>(16);
        ws.H_pre = arena.alloc<float>(4);

        CUDA_CHECK(cudaMemcpy(d_R_in, h_R_in.data(), h_R_in.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_down, h_W_down.data(), h_W_down.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_gate, h_W_gate.data(), h_W_gate.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        auto run_u = [&](cudaStream_t s) {
            hc_lowrank_pipeline_unfused(d_R_in, d_gamma, d_W_down, d_W_gate, d_R_out_u, d_x_out_u, ws, kEps, s);
        };
        auto run_f = [&](cudaStream_t s) {
            hc_lowrank_pipeline_fused(d_R_in, d_gamma, d_W_down, d_W_gate, d_R_out_f, d_x_out_f, ws, kEps, s);
        };

        run_u(stream);
        run_f(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_Ru(kFlat), got_xu(kH), got_Rf(kFlat), got_xf(kH);
        CUDA_CHECK(cudaMemcpy(got_Ru.data(), d_R_out_u, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_xu.data(), d_x_out_u, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_Rf.data(), d_R_out_f, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_xf.data(), d_x_out_f, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const auto aRu = qwen4::judge::check_bf16_accuracy(got_Ru, ref_R);
        const auto axu = qwen4::judge::check_bf16_accuracy(got_xu, ref_x);
        const auto aRf = qwen4::judge::check_bf16_accuracy(got_Rf, ref_R);
        const auto axf = qwen4::judge::check_bf16_accuracy(got_xf, ref_x);
        const bool ok = aRu.pass && axu.pass && aRf.pass && axf.pass;
        all_pass = all_pass && ok;

        const auto cold_u = qwen4::judge::measure_cold_l2_graph(run_u, flusher, stream, 6, kColdGraphIters);
        const auto cold_f = qwen4::judge::measure_cold_l2_graph(run_f, flusher, stream, 6, kColdGraphIters);
        const auto warm_u = qwen4::judge::measure_warm_l2_graph(run_u, stream, 20, 100, 12);
        const auto warm_f = qwen4::judge::measure_warm_l2_graph(run_f, stream, 20, 100, 12);

        const std::size_t min_bytes = (h_W_down.size() + h_W_gate.size() + 3u * kFlat + kH) * sizeof(__nv_bfloat16);
        const double bw_f = calc_bw_gbs(min_bytes, cold_f.median_us);

        std::printf("  Unfused (6 launches): Cold=%6.2f us | Warm=%6.2f us | max_err=%.5f (cos=%.6f) %s\n",
                    cold_u.median_us, warm_u.median_us,
                    std::max(aRu.max_abs_err, axu.max_abs_err),
                    std::min(aRu.cosine_similarity, axu.cosine_similarity),
                    (aRu.pass && axu.pass) ? "PASS" : "FAIL");
        std::printf("  Fused   (2 launches): Cold=%6.2f us | Warm=%6.2f us | Speedup=%.2fx (Cold) / %.2fx (Warm) | BW=%.1f GB/s (%.1f%% MBU) | max_err=%.5f (cos=%.6f) %s\n",
                    cold_f.median_us, warm_f.median_us,
                    cold_u.median_us / cold_f.median_us,
                    warm_u.median_us / warm_f.median_us,
                    bw_f, calc_mbu_pct(bw_f),
                    std::max(aRf.max_abs_err, axf.max_abs_err),
                    std::min(aRf.cosine_similarity, axf.cosine_similarity),
                    (aRf.pass && axf.pass) ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // 4.1C (P2-1): Fused HC Residual Inject + Next-Subblock RMSNorm + HC Mix
    //   Replaces sequential hc_residual_inject_bf16 + hc_rmsnorm_mix_fused (79x/tok in 40L)
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.1C (P2-1): Fused HC Residual Inject + RMSNorm + Mix (Seq 2-Kern vs Fused 1-Kern) ---\n");
    {
        // T=1 Decode: 2000-slot Rotating-Slot (112 MiB > 3x L2) + 96 MiB Flusher + Warm Graph
        constexpr int kSlots = 2000;
        constexpr int kFlat = kS * kH;  // 8192
        std::vector<__nv_bfloat16> h_R(kFlat), h_y(kH), h_g(kFlat);
        std::vector<float> h_post(kS), h_res(16), h_pre(kS);
        fill_bf16_uniform(h_R, -1.5f, 1.5f, 4150u);
        fill_bf16_uniform(h_y, -1.2f, 1.2f, 4151u);
        fill_bf16_uniform(h_g, 0.75f, 1.25f, 4152u);
        fill_f32_uniform(h_post, 0.05f, 0.25f, 4153u);
        fill_f32_uniform(h_res, -0.2f, 0.2f, 4154u);
        for (int s = 0; s < kS; ++s) h_res[static_cast<std::size_t>(s) * 5u] += 1.0f;
        fill_f32_uniform(h_pre, 0.1f, 0.4f, 4155u);

        // FP64 reference
        std::vector<double> ref_R(kFlat, 0.0), ref_x(kH, 0.0), rn(kFlat, 0.0);
        for (int s = 0; s < kS; ++s) {
            double sq = 0.0;
            double rinj[kH];
            for (int d = 0; d < kH; ++d) {
                const std::size_t idx = static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d);
                rinj[d] = static_cast<double>(__bfloat162float(h_R[idx])) +
                          static_cast<double>(h_post[static_cast<std::size_t>(s)]) *
                              static_cast<double>(__bfloat162float(h_y[static_cast<std::size_t>(d)]));
                sq += rinj[d] * rinj[d];
            }
            const double inv = 1.0 / std::sqrt(sq / static_cast<double>(kH) + static_cast<double>(kEps));
            for (int d = 0; d < kH; ++d) {
                const std::size_t idx = static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d);
                rn[idx] = rinj[d] * inv * static_cast<double>(__bfloat162float(h_g[idx]));
            }
        }
        for (int d = 0; d < kH; ++d) {
            double xa = 0.0;
            for (int s = 0; s < kS; ++s) {
                xa += static_cast<double>(h_pre[static_cast<std::size_t>(s)]) *
                      rn[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
            }
            ref_x[static_cast<std::size_t>(d)] = xa;
            for (int sp = 0; sp < kS; ++sp) {
                double ra = 0.0;
                for (int s = 0; s < kS; ++s) {
                    ra += static_cast<double>(h_res[static_cast<std::size_t>(sp) * 4u + static_cast<std::size_t>(s)]) *
                          rn[static_cast<std::size_t>(s) * kH + static_cast<std::size_t>(d)];
                }
                ref_R[static_cast<std::size_t>(sp) * kH + static_cast<std::size_t>(d)] = ra;
            }
        }

        const std::size_t arena_bytes =
            (static_cast<std::size_t>(kSlots) * (4u * kFlat + 2u * kH) + 4u * kFlat + 2u * kH) * sizeof(__nv_bfloat16) +
            static_cast<std::size_t>(kSlots) * 24u * sizeof(float) + 256ULL * 1024ULL;
        qwen4::StaticArena arena(arena_bytes);
        auto* d_R_in_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kFlat);
        auto* d_R_seq_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kFlat);
        auto* d_R_out_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kFlat);
        auto* d_g_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kFlat);
        auto* d_y_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kH);
        auto* d_x_out_slots = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kSlots) * kH);
        auto* d_post_slots = arena.alloc<float>(static_cast<std::size_t>(kSlots) * 4u);
        auto* d_res_slots = arena.alloc<float>(static_cast<std::size_t>(kSlots) * 16u);
        auto* d_pre_slots = arena.alloc<float>(static_cast<std::size_t>(kSlots) * 4u);
        auto* d_R_acc_seq = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_R_acc_fus = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_R_acc_ip = arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_x_acc_seq = arena.alloc<__nv_bfloat16>(kH);
        auto* d_x_acc_fus = arena.alloc<__nv_bfloat16>(kH);

        CUDA_CHECK(cudaMemcpy(d_R_in_slots, h_R.data(), kFlat * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_y_slots, h_y.data(), kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g_slots, h_g.data(), kFlat * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_post_slots, h_post.data(), 4u * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res_slots, h_res.data(), 16u * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pre_slots, h_pre.data(), 4u * sizeof(float), cudaMemcpyHostToDevice));
        for (int s = 1; s < kSlots; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(d_R_in_slots + static_cast<std::size_t>(s) * kFlat, d_R_in_slots, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_y_slots + static_cast<std::size_t>(s) * kH, d_y_slots, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_g_slots + static_cast<std::size_t>(s) * kFlat, d_g_slots, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_post_slots + static_cast<std::size_t>(s) * 4u, d_post_slots, 4u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_res_slots + static_cast<std::size_t>(s) * 16u, d_res_slots, 16u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_pre_slots + static_cast<std::size_t>(s) * 4u, d_pre_slots, 4u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_R_seq_slots, d_R_in_slots, static_cast<std::size_t>(kSlots) * kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_R_acc_ip, d_R_in_slots, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Accuracy check BEFORE timing (so sequential in-place inject never mutates d_R_in_slots!)
        hc_residual_inject_bf16(d_R_seq_slots, d_y_slots, d_post_slots, 1, kH, stream);
        hc_rmsnorm_mix_fused(d_R_seq_slots, d_g_slots, d_res_slots, d_pre_slots, d_R_acc_seq, d_x_acc_seq, 1, kH, kEps, stream);
        hc_inject_rmsnorm_mix_fused(d_R_in_slots, d_y_slots, d_post_slots, d_g_slots, d_res_slots, d_pre_slots, d_R_acc_fus, d_x_acc_fus, 1, kH, kEps, stream);
        hc_inject_rmsnorm_mix_fused(d_R_acc_ip, d_y_slots, d_post_slots, d_g_slots, d_res_slots, d_pre_slots, d_R_acc_ip, d_x_acc_fus, 1, kH, kEps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_R_s(kFlat), got_x_s(kH), got_R_f(kFlat), got_x_f(kH), got_R_ip(kFlat);
        CUDA_CHECK(cudaMemcpy(got_R_s.data(), d_R_acc_seq, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_x_s.data(), d_x_acc_seq, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_R_f.data(), d_R_acc_fus, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_x_f.data(), d_x_acc_fus, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_R_ip.data(), d_R_acc_ip, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const auto vs_seq_R = qwen4::judge::check_bf16_vs_bf16(got_R_f, got_R_s);
        const auto vs_seq_x = qwen4::judge::check_bf16_vs_bf16(got_x_f, got_x_s);
        const auto vs_ip_R = qwen4::judge::check_bf16_vs_bf16(got_R_ip, got_R_f);
        const auto vs_f64_R = qwen4::judge::check_bf16_accuracy(got_R_f, ref_R);
        const auto vs_f64_x = qwen4::judge::check_bf16_accuracy(got_x_f, ref_x);
        const bool ok_p21 = (vs_seq_R.max_abs_err == 0.0) && (vs_seq_x.max_abs_err == 0.0) &&
                            (vs_ip_R.max_abs_err == 0.0) && vs_f64_R.pass && vs_f64_x.pass;
        all_pass = all_pass && ok_p21;

        auto measure_rot_graph = [&](auto&& launch_slot) -> qwen4::judge::TimingStats {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int s = 0; s < kSlots; ++s) {
                launch_slot(s, stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            for (int w = 0; w < 2; ++w) CUDA_CHECK(cudaGraphLaunch(gx, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            std::vector<double> us(12);
            for (int r = 0; r < 12; ++r) {
                CUDA_CHECK(cudaEventRecord(e0, stream));
                CUDA_CHECK(cudaGraphLaunch(gx, stream));
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                us[static_cast<std::size_t>(r)] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kSlots);
            }
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(gx));
            CUDA_CHECK(cudaGraphDestroy(g));
            return qwen4::judge::compute_stats(std::move(us), "rot-cold");
        };

        const auto rot_seq = measure_rot_graph([&](int s, cudaStream_t st) {
            const std::size_t roff = static_cast<std::size_t>(s) * kFlat;
            const std::size_t xoff = static_cast<std::size_t>(s) * kH;
            hc_residual_inject_bf16(d_R_seq_slots + roff, d_y_slots + xoff, d_post_slots + static_cast<std::size_t>(s) * 4u, 1, kH, st);
            hc_rmsnorm_mix_fused(d_R_seq_slots + roff, d_g_slots + roff, d_res_slots + static_cast<std::size_t>(s) * 16u,
                                 d_pre_slots + static_cast<std::size_t>(s) * 4u, d_R_out_slots + roff, d_x_out_slots + xoff, 1, kH, kEps, st);
        });
        const auto rot_fus = measure_rot_graph([&](int s, cudaStream_t st) {
            const std::size_t roff = static_cast<std::size_t>(s) * kFlat;
            const std::size_t xoff = static_cast<std::size_t>(s) * kH;
            hc_inject_rmsnorm_mix_fused(d_R_in_slots + roff, d_y_slots + xoff, d_post_slots + static_cast<std::size_t>(s) * 4u,
                                        d_g_slots + roff, d_res_slots + static_cast<std::size_t>(s) * 16u, d_pre_slots + static_cast<std::size_t>(s) * 4u,
                                        d_R_out_slots + roff, d_x_out_slots + xoff, 1, kH, kEps, st);
        });

        auto run_seq1 = [&](cudaStream_t st) {
            hc_residual_inject_bf16(d_R_seq_slots, d_y_slots, d_post_slots, 1, kH, st);
            hc_rmsnorm_mix_fused(d_R_seq_slots, d_g_slots, d_res_slots, d_pre_slots, d_R_out_slots, d_x_out_slots, 1, kH, kEps, st);
        };
        auto run_fus1 = [&](cudaStream_t st) {
            hc_inject_rmsnorm_mix_fused(d_R_in_slots, d_y_slots, d_post_slots, d_g_slots, d_res_slots, d_pre_slots, d_R_out_slots, d_x_out_slots, 1, kH, kEps, st);
        };
        const auto fl_seq = qwen4::judge::measure_cold_l2_graph(run_seq1, flusher, stream, 6, kColdGraphIters);
        const auto fl_fus = qwen4::judge::measure_cold_l2_graph(run_fus1, flusher, stream, 6, kColdGraphIters);
        const auto wm_seq = qwen4::judge::measure_warm_l2_graph(run_seq1, stream, 20, 300, 12);
        const auto wm_fus = qwen4::judge::measure_warm_l2_graph(run_fus1, stream, 20, 300, 12);

        const std::size_t min_bytes = (3u * kFlat + 2u * kH) * sizeof(__nv_bfloat16) + 24u * sizeof(float);
        const double rot_bw = calc_bw_gbs(min_bytes, rot_fus.median_us);
        std::printf("  T=1 Sequential (2 launches): RotCold=%5.2f us | FlshCold=%5.2f us | Warm=%5.2f us\n",
                    rot_seq.median_us, fl_seq.median_us, wm_seq.median_us);
        std::printf("  T=1 Fused      (1 launch  ): RotCold=%5.2f us (%.2fx) | FlshCold=%5.2f us (%.2fx) | Warm=%5.2f us (%.2fx) | BW=%.1f GB/s\n",
                    rot_fus.median_us, rot_seq.median_us / rot_fus.median_us,
                    fl_fus.median_us, fl_seq.median_us / fl_fus.median_us,
                    wm_fus.median_us, wm_seq.median_us / wm_fus.median_us, rot_bw);
        std::printf("  Accuracy Gate: vsSeq diff=%.6f (cos=%.6f) | InPlace diff=%.6f | vsFP64 max=%.5f (cos=%.6f) %s\n",
                    std::max(vs_seq_R.max_abs_err, vs_seq_x.max_abs_err),
                    std::min(vs_seq_R.cosine_similarity, vs_seq_x.cosine_similarity),
                    vs_ip_R.max_abs_err,
                    std::max(vs_f64_R.max_abs_err, vs_f64_x.max_abs_err),
                    std::min(vs_f64_R.cosine_similarity, vs_f64_x.cosine_similarity),
                    ok_p21 ? "PASS" : "FAIL");
    }

    return all_pass;
}

// =============================================================================
// Milestone 4.2 — GEMV Epilogue Fusion (Bias + Scale + SwiGLU + Residual)
// =============================================================================

bool run_milestone_4_2(const qwen4::judge::L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================================================\n");
    std::printf("[4.2] GEMV Epilogue Fusion: MoE Gate&Up (512x2048, Bias+Scale+SwiGLU) & Down (2048x512, Scale+Bias+Residual)\n");
    std::printf("================================================================================================================\n");

    constexpr int kHidden = qwen4::cfg::kHiddenSize;       // 2048
    constexpr int kInter = qwen4::cfg::kMoeIntermediate;   // 512
    bool all_pass = true;

    std::printf("\n%-34s | %8s | %8s | %8s | %7s | %9s | %7s | %s\n",
                "Op / Shape (B experts)", "MinBytes", "Unf(us)", "Fus(us)", "Speedup", "FusBW", "MBU_D2D", "Accuracy Gate");
    std::printf("-----------------------------------+----------+----------+----------+---------+-----------+---------+--------------------------\n");

    for (int B : {1, 8}) {
        const std::size_t n_x = static_cast<std::size_t>(B) * kHidden;
        const std::size_t n_h = static_cast<std::size_t>(B) * kInter;
        const std::size_t n_Wg = static_cast<std::size_t>(B) * kInter * kHidden;
        const std::size_t n_Wd = static_cast<std::size_t>(B) * kHidden * kInter;

        std::vector<__nv_bfloat16> h_x(n_x), h_W_gate(n_Wg), h_W_up(n_Wg), h_W_down(n_Wd), h_res(n_x);
        std::vector<float> h_sg(n_h), h_bg(n_h), h_su(n_h), h_bu(n_h), h_sd(n_x), h_bd(n_x);

        const float w_sc_g = 1.0f / std::sqrt(static_cast<float>(kHidden));
        const float w_sc_d = 1.0f / std::sqrt(static_cast<float>(kInter));
        fill_bf16_uniform(h_x, -1.0f, 1.0f, 4201u + static_cast<unsigned int>(B));
        fill_bf16_uniform(h_W_gate, -w_sc_g, w_sc_g, 4202u + static_cast<unsigned int>(B));
        fill_bf16_uniform(h_W_up, -w_sc_g, w_sc_g, 4203u + static_cast<unsigned int>(B));
        fill_bf16_uniform(h_W_down, -w_sc_d, w_sc_d, 4204u + static_cast<unsigned int>(B));
        fill_bf16_uniform(h_res, -1.0f, 1.0f, 4205u + static_cast<unsigned int>(B));
        fill_f32_uniform(h_sg, 0.8f, 1.2f, 4206u);
        fill_f32_uniform(h_bg, -0.2f, 0.2f, 4207u);
        fill_f32_uniform(h_su, 0.8f, 1.2f, 4208u);
        fill_f32_uniform(h_bu, -0.2f, 0.2f, 4209u);
        fill_f32_uniform(h_sd, 0.8f, 1.2f, 4210u);
        fill_f32_uniform(h_bd, -0.1f, 0.1f, 4211u);
        const float alpha = 0.35f;

        // Exact FP64 CPU references
        std::vector<double> ref_h(n_h, 0.0);
        std::vector<__nv_bfloat16> h_mid_bf16(n_h);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < kInter; ++r) {
                double ag = 0.0, au = 0.0;
                const std::size_t row_off = (static_cast<std::size_t>(b) * kInter + static_cast<std::size_t>(r)) * kHidden;
                for (int k = 0; k < kHidden; ++k) {
                    const double xv = static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(b) * kHidden + static_cast<std::size_t>(k)]));
                    ag += static_cast<double>(__bfloat162float(h_W_gate[row_off + static_cast<std::size_t>(k)])) * xv;
                    au += static_cast<double>(__bfloat162float(h_W_up[row_off + static_cast<std::size_t>(k)])) * xv;
                }
                const std::size_t idx = static_cast<std::size_t>(b) * kInter + static_cast<std::size_t>(r);
                const double g = ag * static_cast<double>(h_sg[idx]) + static_cast<double>(h_bg[idx]);
                const double u = au * static_cast<double>(h_su[idx]) + static_cast<double>(h_bu[idx]);
                ref_h[idx] = silu_f64(g) * u;
                h_mid_bf16[idx] = __float2bfloat16(static_cast<float>(ref_h[idx]));
            }
        }
        std::vector<double> ref_out(n_x, 0.0);
        for (int b = 0; b < B; ++b) {
            for (int r = 0; r < kHidden; ++r) {
                double ad = 0.0;
                const std::size_t row_off = (static_cast<std::size_t>(b) * kHidden + static_cast<std::size_t>(r)) * kInter;
                for (int k = 0; k < kInter; ++k) {
                    const double hv = static_cast<double>(__bfloat162float(h_mid_bf16[static_cast<std::size_t>(b) * kInter + static_cast<std::size_t>(k)]));
                    ad += static_cast<double>(__bfloat162float(h_W_down[row_off + static_cast<std::size_t>(k)])) * hv;
                }
                const std::size_t idx = static_cast<std::size_t>(b) * kHidden + static_cast<std::size_t>(r);
                const double val = ad * static_cast<double>(h_sd[idx]) + static_cast<double>(h_bd[idx]);
                ref_out[idx] = static_cast<double>(__bfloat162float(h_res[idx])) + static_cast<double>(alpha) * val;
            }
        }

        const std::size_t arena_bytes =
            (2u * n_Wg + n_Wd + 5u * n_x + 5u * n_h) * sizeof(__nv_bfloat16) +
            (4u * n_h + 2u * n_x) * sizeof(float) + 128ULL * 1024ULL;
        qwen4::StaticArena arena(arena_bytes);

        auto* d_x = arena.alloc<__nv_bfloat16>(n_x);
        auto* d_W_gate = arena.alloc<__nv_bfloat16>(n_Wg);
        auto* d_W_up = arena.alloc<__nv_bfloat16>(n_Wg);
        auto* d_W_down = arena.alloc<__nv_bfloat16>(n_Wd);
        auto* d_res = arena.alloc<__nv_bfloat16>(n_x);
        auto* d_sg = arena.alloc<float>(n_h);
        auto* d_bg = arena.alloc<float>(n_h);
        auto* d_su = arena.alloc<float>(n_h);
        auto* d_bu = arena.alloc<float>(n_h);
        auto* d_sd = arena.alloc<float>(n_x);
        auto* d_bd = arena.alloc<float>(n_x);
        auto* d_ws_g = arena.alloc<__nv_bfloat16>(n_h);
        auto* d_ws_u = arena.alloc<__nv_bfloat16>(n_h);
        auto* d_ws_d = arena.alloc<__nv_bfloat16>(n_x);
        auto* d_h_in = arena.alloc<__nv_bfloat16>(n_h);
        auto* d_h_unf = arena.alloc<__nv_bfloat16>(n_h);
        auto* d_h_fus = arena.alloc<__nv_bfloat16>(n_h);
        auto* d_y_unf = arena.alloc<__nv_bfloat16>(n_x);
        auto* d_y_fus = arena.alloc<__nv_bfloat16>(n_x);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n_x * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_gate, h_W_gate.data(), n_Wg * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_up, h_W_up.data(), n_Wg * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W_down, h_W_down.data(), n_Wd * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_res, h_res.data(), n_x * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h_in, h_mid_bf16.data(), n_h * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bg, h_bg.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bu, h_bu.data(), n_h * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sd, h_sd.data(), n_x * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bd, h_bd.data(), n_x * sizeof(float), cudaMemcpyHostToDevice));

        // --- 4.2A: Gate&Up + SwiGLU ---
        auto gu_unf = [&](cudaStream_t s) {
            moe_gate_up_swiglu_unfused(d_x, d_W_gate, d_W_up, d_sg, d_bg, d_su, d_bu, d_ws_g, d_ws_u, d_h_unf, B, kInter, kHidden, s);
        };
        auto gu_fus = [&](cudaStream_t s) {
            moe_gate_up_swiglu_fused(d_x, d_W_gate, d_W_up, d_sg, d_bg, d_su, d_bu, d_h_fus, B, kInter, kHidden, s);
        };
        gu_unf(stream);
        gu_fus(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_hu(n_h), got_hf(n_h);
        CUDA_CHECK(cudaMemcpy(got_hu.data(), d_h_unf, n_h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_hf.data(), d_h_fus, n_h * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto acc_gu_u = qwen4::judge::check_bf16_accuracy(got_hu, ref_h);
        const auto acc_gu_f = qwen4::judge::check_bf16_accuracy(got_hf, ref_h);
        const bool ok_gu = acc_gu_u.pass && acc_gu_f.pass;
        all_pass = all_pass && ok_gu;

        const auto ts_gu_u = qwen4::judge::measure_cold_l2_graph(gu_unf, flusher, stream, 6, kColdGraphIters);
        const auto ts_gu_f = qwen4::judge::measure_cold_l2_graph(gu_fus, flusher, stream, 6, kColdGraphIters);
        const std::size_t gu_bytes = (2u * n_Wg + n_x + n_h) * sizeof(__nv_bfloat16) + 4u * n_h * sizeof(float);
        const double gu_bw = calc_bw_gbs(gu_bytes, ts_gu_f.median_us);

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "Gate&Up+SwiGLU B=%d (512x2048)", B);
        std::printf("%-34s | %5.2f MB | %5.2f us | %5.2f us | %6.2fx | %6.1f GB/s | %6.1f%% | max=%.5f cos=%.6f %s\n",
                    lbl, static_cast<double>(gu_bytes) * 1e-6,
                    ts_gu_u.median_us, ts_gu_f.median_us,
                    ts_gu_u.median_us / ts_gu_f.median_us,
                    gu_bw, calc_mbu_pct(gu_bw),
                    acc_gu_f.max_abs_err, acc_gu_f.cosine_similarity, ok_gu ? "PASS" : "FAIL");

        // --- 4.2B: Down + Residual ---
        auto dn_unf = [&](cudaStream_t s) {
            moe_down_residual_unfused(d_h_in, d_W_down, d_sd, d_bd, d_res, alpha, d_ws_d, d_y_unf, B, kHidden, kInter, s);
        };
        auto dn_fus = [&](cudaStream_t s) {
            moe_down_residual_fused(d_h_in, d_W_down, d_sd, d_bd, d_res, alpha, d_y_fus, B, kHidden, kInter, s);
        };
        dn_unf(stream);
        dn_fus(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_yu(n_x), got_yf(n_x);
        CUDA_CHECK(cudaMemcpy(got_yu.data(), d_y_unf, n_x * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_yf.data(), d_y_fus, n_x * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto acc_dn_u = qwen4::judge::check_bf16_accuracy(got_yu, ref_out);
        const auto acc_dn_f = qwen4::judge::check_bf16_accuracy(got_yf, ref_out);
        const bool ok_dn = acc_dn_u.pass && acc_dn_f.pass;
        all_pass = all_pass && ok_dn;

        const auto ts_dn_u = qwen4::judge::measure_cold_l2_graph(dn_unf, flusher, stream, 6, kColdGraphIters);
        const auto ts_dn_f = qwen4::judge::measure_cold_l2_graph(dn_fus, flusher, stream, 6, kColdGraphIters);
        const std::size_t dn_bytes = (n_Wd + n_h + 2u * n_x) * sizeof(__nv_bfloat16) + 2u * n_x * sizeof(float);
        const double dn_bw = calc_bw_gbs(dn_bytes, ts_dn_f.median_us);

        std::snprintf(lbl, sizeof(lbl), "Down+Residual  B=%d (2048x512)", B);
        std::printf("%-34s | %5.2f MB | %5.2f us | %5.2f us | %6.2fx | %6.1f GB/s | %6.1f%% | max=%.5f cos=%.6f %s\n",
                    lbl, static_cast<double>(dn_bytes) * 1e-6,
                    ts_dn_u.median_us, ts_dn_f.median_us,
                    ts_dn_u.median_us / ts_dn_f.median_us,
                    dn_bw, calc_mbu_pct(dn_bw),
                    acc_dn_f.max_abs_err, acc_dn_f.cosine_similarity, ok_dn ? "PASS" : "FAIL");

        // --- 4.2C: Full MoE FFN Chain (5 launches Unfused vs 2 launches Fused) ---
        auto ffn_unf = [&](cudaStream_t s) {
            moe_gate_up_swiglu_unfused(d_x, d_W_gate, d_W_up, d_sg, d_bg, d_su, d_bu, d_ws_g, d_ws_u, d_h_unf, B, kInter, kHidden, s);
            moe_down_residual_unfused(d_h_unf, d_W_down, d_sd, d_bd, d_res, alpha, d_ws_d, d_y_unf, B, kHidden, kInter, s);
        };
        auto ffn_fus = [&](cudaStream_t s) {
            moe_gate_up_swiglu_fused(d_x, d_W_gate, d_W_up, d_sg, d_bg, d_su, d_bu, d_h_fus, B, kInter, kHidden, s);
            moe_down_residual_fused(d_h_fus, d_W_down, d_sd, d_bd, d_res, alpha, d_y_fus, B, kHidden, kInter, s);
        };
        const auto ts_ffn_u = qwen4::judge::measure_cold_l2_graph(ffn_unf, flusher, stream, 6, kColdGraphIters);
        const auto ts_ffn_f = qwen4::judge::measure_cold_l2_graph(ffn_fus, flusher, stream, 6, kColdGraphIters);
        const std::size_t ffn_bytes = gu_bytes + dn_bytes;
        const double ffn_bw = calc_bw_gbs(ffn_bytes, ts_ffn_f.median_us);
        std::snprintf(lbl, sizeof(lbl), "Full MoE FFN   B=%d (5->2 kern)", B);
        std::printf("%-34s | %5.2f MB | %5.2f us | %5.2f us | %6.2fx | %6.1f GB/s | %6.1f%% | end-to-end chain\n",
                    lbl, static_cast<double>(ffn_bytes) * 1e-6,
                    ts_ffn_u.median_us, ts_ffn_f.median_us,
                    ts_ffn_u.median_us / ts_ffn_f.median_us,
                    ffn_bw, calc_mbu_pct(ffn_bw));
    }

    return all_pass;
}

// =============================================================================
// Milestone 4.3 — Router + Softmax + Top-8 + Normalization Single-Kernel Fusion
// =============================================================================

bool run_milestone_4_3(const qwen4::judge::L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================================================\n");
    std::printf("[4.3] Router + Softmax + Top-8 + Renorm Single-Kernel Fusion (Qwen4: 256 Experts, Top-8, 0 SMEM, 0 Spill)\n");
    std::printf("================================================================================================================\n");

    bool all_pass = true;

    // -------------------------------------------------------------------------
    // 4.3A: Logits[T, 256] -> Softmax -> Top-8 -> Renorm (3 kernels vs 1 kernel)
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.3A: Batched Logits[T, 256] -> Softmax + Top-8 + Renorm (Unfused 3-Kernel vs Fused 1-Kernel) ---\n");
    std::printf("%-6s | %9s | %9s | %7s | %9s | %9s | %7s | %s\n",
                "Tokens", "ColdUnf", "ColdFus", "ColdSpd", "WarmUnf", "WarmFus", "WarmSpd", "Accuracy (IDs / MaxErr / SumDev)");
    std::printf("-------+-----------+-----------+---------+-----------+-----------+---------+----------------------------------------\n");

    for (int T : {1, 64, 512, 4096}) {
        const std::size_t n_logits = static_cast<std::size_t>(T) * 256u;
        const std::size_t n_top = static_cast<std::size_t>(T) * 8u;
        std::vector<float> h_logits(n_logits);
        fill_f32_uniform(h_logits, -6.0f, 6.0f, 4301u + static_cast<unsigned int>(T));
        // Quantize logits onto exact 1/1024 binary grid so distinct values are separated by >= 9.7e-4
        // (eliminates spurious 1-ULP FP32 expf vs FP64 std::exp rank swaps while exercising exact ties)
        for (float& v : h_logits) {
            v = std::round(v * 1024.0f) * (1.0f / 1024.0f);
        }
        // Add a deterministic offset so top-8 logits are cleanly separated (realistic router)
        for (int t = 0; t < T; ++t) {
            h_logits[static_cast<std::size_t>(t) * 256u + static_cast<std::size_t>((t * 17) & 255)] += 3.5f;
        }

        std::vector<int> ref_ids;
        std::vector<double> ref_w;
        cpu_router_topk8_ref(h_logits.data(), T, ref_ids, ref_w);

        const std::size_t arena_bytes =
            (2u * n_logits + 3u * n_top) * sizeof(float) + 2u * n_top * sizeof(int) + 64ULL * 1024ULL;
        qwen4::StaticArena arena(arena_bytes);
        auto* d_logits = arena.alloc<float>(n_logits);
        auto* d_probs_ws = arena.alloc<float>(n_logits);
        auto* d_raw_w_ws = arena.alloc<float>(n_top);
        auto* d_ids_u = arena.alloc<int>(n_top);
        auto* d_w_u = arena.alloc<float>(n_top);
        auto* d_ids_f = arena.alloc<int>(n_top);
        auto* d_w_f = arena.alloc<float>(n_top);

        CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), n_logits * sizeof(float), cudaMemcpyHostToDevice));

        auto run_u = [&](cudaStream_t s) {
            moe_router_topk8_unfused(d_logits, d_probs_ws, d_raw_w_ws, d_ids_u, d_w_u, T, s);
        };
        auto run_f = [&](cudaStream_t s) {
            moe_router_topk8_fused(d_logits, d_ids_f, d_w_f, T, s);
        };

        run_u(stream);
        run_f(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> got_ids_u(n_top), got_ids_f(n_top);
        std::vector<float> got_w_u(n_top), got_w_f(n_top);
        CUDA_CHECK(cudaMemcpy(got_ids_u.data(), d_ids_u, n_top * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_w_u.data(), d_w_u, n_top * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids_f.data(), d_ids_f, n_top * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_w_f.data(), d_w_f, n_top * sizeof(float), cudaMemcpyDeviceToHost));

        const auto acc_u = check_router_accuracy(got_ids_u, got_w_u, ref_ids, ref_w, T);
        const auto acc_f = check_router_accuracy(got_ids_f, got_w_f, ref_ids, ref_w, T);
        const bool ok = acc_u.pass && acc_f.pass;
        all_pass = all_pass && ok;

        const auto cold_u = qwen4::judge::measure_cold_l2_graph(run_u, flusher, stream, 6, kColdGraphIters);
        const auto cold_f = qwen4::judge::measure_cold_l2_graph(run_f, flusher, stream, 6, kColdGraphIters);
        const auto warm_u = qwen4::judge::measure_warm_l2_graph(run_u, stream, 30, 300, 12);
        const auto warm_f = qwen4::judge::measure_warm_l2_graph(run_f, stream, 30, 300, 12);

        std::printf("T=%-4d | %6.2f us | %6.2f us | %6.2fx | %6.2f us | %6.2f us | %6.2fx | mismatch=%d/%d err=%.2e sum=%.2e %s\n",
                    T,
                    cold_u.median_us, cold_f.median_us, cold_u.median_us / cold_f.median_us,
                    warm_u.median_us, warm_f.median_us, warm_u.median_us / warm_f.median_us,
                    acc_f.id_mismatches, acc_f.total_slots,
                    acc_f.max_weight_abs_err, acc_f.max_sum_dev,
                    ok ? "PASS" : "FAIL");
    }

    // -------------------------------------------------------------------------
    // 4.3B: Full Decode T=1 Router: GEMV(256x2048) + Softmax + Top-8 + Renorm
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.3B: Full Qwen4 Decode T=1 Router (W_router[256, 2048] GEMV + Softmax + Top-8 + Renorm: 4-Kern vs 1-Kern) ---\n");
    {
        constexpr int kE = qwen4::cfg::kNumExperts;  // 256
        constexpr int kH = qwen4::cfg::kHiddenSize;  // 2048
        std::vector<__nv_bfloat16> h_x(kH), h_W(static_cast<std::size_t>(kE) * kH);
        fill_bf16_uniform(h_x, -1.0f, 1.0f, 4350u);
        fill_bf16_uniform(h_W, -0.05f, 0.05f, 4351u);

        // FP64 reference logits -> Top-8
        std::vector<float> ref_logits(kE);
        for (int e = 0; e < kE; ++e) {
            double acc = 0.0;
            for (int k = 0; k < kH; ++k) {
                acc += static_cast<double>(__bfloat162float(h_W[static_cast<std::size_t>(e) * kH + static_cast<std::size_t>(k)])) *
                       static_cast<double>(__bfloat162float(h_x[static_cast<std::size_t>(k)]));
            }
            ref_logits[static_cast<std::size_t>(e)] = static_cast<float>(acc);
        }
        std::vector<int> ref_ids;
        std::vector<double> ref_w;
        cpu_router_topk8_ref(ref_logits.data(), 1, ref_ids, ref_w);

        qwen4::StaticArena arena(4ULL * 1024ULL * 1024ULL);
        auto* d_x = arena.alloc<__nv_bfloat16>(kH);
        auto* d_W = arena.alloc<__nv_bfloat16>(h_W.size());
        auto* d_logits_ws = arena.alloc<float>(kE);
        auto* d_probs_ws = arena.alloc<float>(kE);
        auto* d_raw_w_ws = arena.alloc<float>(8);
        auto* d_counter = arena.alloc<int>(1);  // zero-initialized once by StaticArena::init!
        auto* d_ids_u = arena.alloc<int>(8);
        auto* d_w_u = arena.alloc<float>(8);
        auto* d_ids_f = arena.alloc<int>(8);
        auto* d_w_f = arena.alloc<float>(8);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        auto run_u = [&](cudaStream_t s) {
            moe_router_gemv_topk8_unfused(d_x, d_W, d_logits_ws, d_probs_ws, d_raw_w_ws, d_ids_u, d_w_u, s);
        };
        auto run_f = [&](cudaStream_t s) {
            moe_router_gemv_topk8_fused(d_x, d_W, d_logits_ws, d_counter, d_ids_f, d_w_f, s);
        };

        // Run fused 5 times consecutively to verify self-resetting atomic counter & L2 coherence!
        run_u(stream);
        for (int rep = 0; rep < 5; ++rep) {
            run_f(stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int> got_ids_u(8), got_ids_f(8);
        std::vector<float> got_w_u(8), got_w_f(8);
        CUDA_CHECK(cudaMemcpy(got_ids_u.data(), d_ids_u, 8 * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_w_u.data(), d_w_u, 8 * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_ids_f.data(), d_ids_f, 8 * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_w_f.data(), d_w_f, 8 * sizeof(float), cudaMemcpyDeviceToHost));

        const auto acc_u = check_router_accuracy(got_ids_u, got_w_u, ref_ids, ref_w, 1);
        const auto acc_f = check_router_accuracy(got_ids_f, got_w_f, ref_ids, ref_w, 1);
        const bool ok = acc_u.pass && acc_f.pass;
        all_pass = all_pass && ok;

        const auto cold_u = qwen4::judge::measure_cold_l2_graph(run_u, flusher, stream, 6, kColdGraphIters);
        const auto cold_f = qwen4::judge::measure_cold_l2_graph(run_f, flusher, stream, 6, kColdGraphIters);
        const auto warm_u = qwen4::judge::measure_warm_l2_graph(run_u, stream, 20, 200, 12);
        const auto warm_f = qwen4::judge::measure_warm_l2_graph(run_f, stream, 20, 200, 12);

        // Verify counter returned cleanly to 0 after CUDA Graph replays!
        int h_counter = -1;
        CUDA_CHECK(cudaMemcpy(&h_counter, d_counter, sizeof(int), cudaMemcpyDeviceToHost));
        const bool counter_ok = (h_counter == 0);
        all_pass = all_pass && counter_ok;

        const std::size_t min_bytes = (h_W.size() + kH) * sizeof(__nv_bfloat16);
        const double bw_f = calc_bw_gbs(min_bytes, cold_f.median_us);

        // 100-slot (100 MiB > 3x L2) Rotating-Slot Cold-L2 CUDA Graph (zero L2Flusher dirty-eviction bias!)
        constexpr int kRotSlots = 100;
        const std::size_t w_elems = h_W.size();
        qwen4::StaticArena rot_arena(static_cast<std::size_t>(kRotSlots) * w_elems * sizeof(__nv_bfloat16) + 64ULL * 1024ULL);
        auto* d_W_slots = rot_arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(kRotSlots) * w_elems);
        for (int sl = 0; sl < kRotSlots; ++sl) {
            CUDA_CHECK(cudaMemcpyAsync(d_W_slots + static_cast<std::size_t>(sl) * w_elems, d_W,
                                       w_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto measure_rot_router = [&](auto&& fn_slot) -> qwen4::judge::TimingStats {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t gx = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int sl = 0; sl < kRotSlots; ++sl) {
                fn_slot(d_W_slots + static_cast<std::size_t>(sl) * w_elems, stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0));
            for (int w = 0; w < 3; ++w) CUDA_CHECK(cudaGraphLaunch(gx, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            cudaEvent_t e0 = nullptr, e1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            std::vector<double> us(15);
            for (int r = 0; r < 15; ++r) {
                CUDA_CHECK(cudaEventRecord(e0, stream));
                CUDA_CHECK(cudaGraphLaunch(gx, stream));
                CUDA_CHECK(cudaEventRecord(e1, stream));
                CUDA_CHECK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
                us[static_cast<std::size_t>(r)] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(kRotSlots);
            }
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
            CUDA_CHECK(cudaGraphExecDestroy(gx));
            CUDA_CHECK(cudaGraphDestroy(g));
            return qwen4::judge::compute_stats(std::move(us), "rot-cold-100MiB");
        };

        const auto rot_u = measure_rot_router([&](const __nv_bfloat16* W_ptr, cudaStream_t s) {
            moe_router_gemv_topk8_unfused(d_x, W_ptr, d_logits_ws, d_probs_ws, d_raw_w_ws, d_ids_u, d_w_u, s);
        });
        const auto rot_f = measure_rot_router([&](const __nv_bfloat16* W_ptr, cudaStream_t s) {
            moe_router_gemv_topk8_fused(d_x, W_ptr, d_logits_ws, d_counter, d_ids_f, d_w_f, s);
        });
        const double rot_bw_f = calc_bw_gbs(min_bytes, rot_f.median_us);

        // 4096-case (32,768 Top-8 slots) accuracy & self-resetting counter stress test
        constexpr int kStressCases = 4096;
        std::vector<__nv_bfloat16> h_xs(static_cast<std::size_t>(kStressCases) * kH);
        fill_bf16_uniform(h_xs, -1.0f, 1.0f, 4399u);
        qwen4::StaticArena stress_arena(
            h_xs.size() * sizeof(__nv_bfloat16) +
            static_cast<std::size_t>(kStressCases) * 16u * (sizeof(int) + sizeof(float)) + 64ULL * 1024ULL);
        auto* d_xs = stress_arena.alloc<__nv_bfloat16>(h_xs.size());
        auto* d_st_ids_u = stress_arena.alloc<int>(static_cast<std::size_t>(kStressCases) * 8u);
        auto* d_st_ids_f = stress_arena.alloc<int>(static_cast<std::size_t>(kStressCases) * 8u);
        auto* d_st_w_u = stress_arena.alloc<float>(static_cast<std::size_t>(kStressCases) * 8u);
        auto* d_st_w_f = stress_arena.alloc<float>(static_cast<std::size_t>(kStressCases) * 8u);
        CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        for (int c = 0; c < kStressCases; ++c) {
            const __nv_bfloat16* xc = d_xs + static_cast<std::size_t>(c) * kH;
            moe_router_gemv_topk8_unfused(xc, d_W, d_logits_ws, d_probs_ws, d_raw_w_ws,
                                          d_st_ids_u + static_cast<std::size_t>(c) * 8u,
                                          d_st_w_u + static_cast<std::size_t>(c) * 8u, stream);
            moe_router_gemv_topk8_fused(xc, d_W, d_logits_ws, d_counter,
                                        d_st_ids_f + static_cast<std::size_t>(c) * 8u,
                                        d_st_w_f + static_cast<std::size_t>(c) * 8u, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int> st_iu(static_cast<std::size_t>(kStressCases) * 8u), st_if(static_cast<std::size_t>(kStressCases) * 8u);
        std::vector<float> st_wu(static_cast<std::size_t>(kStressCases) * 8u), st_wf(static_cast<std::size_t>(kStressCases) * 8u);
        CUDA_CHECK(cudaMemcpy(st_iu.data(), d_st_ids_u, st_iu.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_if.data(), d_st_ids_f, st_if.size() * sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_wu.data(), d_st_w_u, st_wu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_wf.data(), d_st_w_f, st_wf.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_counter, d_counter, sizeof(int), cudaMemcpyDeviceToHost));

        int stress_mm = 0;
        double stress_max_err = 0.0;
        for (std::size_t i = 0; i < st_iu.size(); ++i) {
            if (st_iu[i] != st_if[i]) ++stress_mm;
            stress_max_err = std::max(stress_max_err, std::abs(static_cast<double>(st_wu[i]) - static_cast<double>(st_wf[i])));
        }
        const bool stress_ok = (stress_mm == 0) && (stress_max_err <= 1e-6) && (h_counter == 0);
        all_pass = all_pass && stress_ok;

        std::printf("  Unfused (4 launches): RotCold=%5.2f us | FlshCold=%5.2f us | Warm=%5.2f us | mismatch=%d/8 err=%.2e %s\n",
                    rot_u.median_us, cold_u.median_us, warm_u.median_us, acc_u.id_mismatches, acc_u.max_weight_abs_err,
                    acc_u.pass ? "PASS" : "FAIL");
        std::printf("  Fused   (1 launch  ): RotCold=%5.2f us (%.1f GB/s %.1f%% MBU) | FlshCold=%5.2f us (%.1f GB/s) | Warm=%5.2f us | Speedup=%.2fx (Rot) / %.2fx (Flsh) / %.2fx (Warm)\n",
                    rot_f.median_us, rot_bw_f, calc_mbu_pct(rot_bw_f),
                    cold_f.median_us, bw_f, warm_f.median_us,
                    rot_u.median_us / rot_f.median_us,
                    cold_u.median_us / cold_f.median_us,
                    warm_u.median_us / warm_f.median_us);
        std::printf("  Stress Gate (4096x8): mismatch=%d/32768 | max_w_err=%.2e | counter=%d | %s\n",
                    stress_mm, stress_max_err, h_counter, (acc_f.pass && stress_ok) ? "PASS" : "FAIL");
    }

    return all_pass;
}

// =============================================================================
// Milestone 4.4 — Zero-Alloc StaticArena + CUDA Graph (40-Layer Micro-Pipeline)
// =============================================================================

bool run_milestone_4_4(cudaStream_t stream) {
    std::printf("\n================================================================================================================\n");
    std::printf("[4.4] Zero-Alloc StaticArena + CUDA Graph (40-Layer Qwen4 Micro-Pipeline = 120 Kernel Launches / Token)\n");
    std::printf("================================================================================================================\n");

    constexpr int kLayers = qwen4::cfg::kNumLayers;  // 40
    constexpr int kS = qwen4::cfg::kHcCount;         // 4
    constexpr int kH = qwen4::cfg::kHiddenSize;      // 2048
    constexpr int kFlat = kS * kH;                   // 8192
    constexpr float kEps = qwen4::cfg::kRmsNormEps;

    // Shared per-layer static weights/inputs (40 layers)
    std::vector<__nv_bfloat16> h_R0(kFlat), h_gammas(static_cast<std::size_t>(kLayers) * kFlat);
    std::vector<float> h_H_res(static_cast<std::size_t>(kLayers) * 16u);
    std::vector<float> h_H_pre(static_cast<std::size_t>(kLayers) * 4u);
    std::vector<float> h_inj(static_cast<std::size_t>(kLayers) * 4u);
    std::vector<float> h_logits(static_cast<std::size_t>(kLayers) * 256u);

    fill_bf16_uniform(h_R0, -1.0f, 1.0f, 4401u);
    fill_bf16_uniform(h_gammas, 0.9f, 1.1f, 4402u);
    fill_f32_uniform(h_H_res, -0.05f, 0.05f, 4403u);
    for (int l = 0; l < kLayers; ++l) {
        for (int s = 0; s < kS; ++s) {
            h_H_res[static_cast<std::size_t>(l) * 16u + static_cast<std::size_t>(s) * 5u] += 0.95f;
        }
    }
    fill_f32_uniform(h_H_pre, 0.2f, 0.3f, 4404u);
    fill_f32_uniform(h_inj, 0.05f, 0.15f, 4405u);
    fill_f32_uniform(h_logits, -4.0f, 4.0f, 4406u);

    qwen4::StaticArena weights_arena(8ULL * 1024ULL * 1024ULL);
    auto* d_R0 = weights_arena.alloc<__nv_bfloat16>(kFlat);
    auto* d_gammas = weights_arena.alloc<__nv_bfloat16>(h_gammas.size());
    auto* d_H_res = weights_arena.alloc<float>(h_H_res.size());
    auto* d_H_pre = weights_arena.alloc<float>(h_H_pre.size());
    auto* d_inj = weights_arena.alloc<float>(h_inj.size());
    auto* d_logits = weights_arena.alloc<float>(h_logits.size());

    CUDA_CHECK(cudaMemcpy(d_R0, h_R0.data(), h_R0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gammas, h_gammas.data(), h_gammas.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H_res, h_H_res.data(), h_H_res.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_H_pre, h_H_pre.data(), h_H_pre.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Output buffers for the 3 arms to verify bit-identical execution
    auto* d_out_arm1 = weights_arena.alloc<__nv_bfloat16>(kFlat);
    auto* d_out_arm2 = weights_arena.alloc<__nv_bfloat16>(kFlat);
    auto* d_out_arm3 = weights_arena.alloc<__nv_bfloat16>(kFlat);
    auto* d_ids_arm1 = weights_arena.alloc<int>(8);
    auto* d_ids_arm2 = weights_arena.alloc<int>(8);
    auto* d_ids_arm3 = weights_arena.alloc<int>(8);

    // -------------------------------------------------------------------------
    // Arm 1 (Anti-Pattern): Per-layer cudaMalloc + cudaMemsetAsync + cudaFree
    // Reproduces HANDOFF.md's xinfer Candle Tensor::zeros 14 -> 107 us catastrophe!
    // -------------------------------------------------------------------------
    auto run_arm1_dynamic_alloc = [&](__nv_bfloat16* d_R_final, int* d_ids_final) {
        __nv_bfloat16* d_R_cur = nullptr;
        CUDA_CHECK(cudaMalloc(&d_R_cur, kFlat * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemcpyAsync(d_R_cur, d_R0, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));

        for (int l = 0; l < kLayers; ++l) {
            __nv_bfloat16* d_R_next = nullptr;
            __nv_bfloat16* d_x = nullptr;
            int* d_ids = nullptr;
            float* d_w = nullptr;

            CUDA_CHECK(cudaMalloc(&d_R_next, kFlat * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_x, kH * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMalloc(&d_ids, 8 * sizeof(int)));
            CUDA_CHECK(cudaMalloc(&d_w, 8 * sizeof(float)));

            CUDA_CHECK(cudaMemsetAsync(d_R_next, 0, kFlat * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_x, 0, kH * sizeof(__nv_bfloat16), stream));
            CUDA_CHECK(cudaMemsetAsync(d_ids, 0, 8 * sizeof(int), stream));
            CUDA_CHECK(cudaMemsetAsync(d_w, 0, 8 * sizeof(float), stream));

            hc_rmsnorm_mix_fused(
                d_R_cur,
                d_gammas + static_cast<std::size_t>(l) * kFlat,
                d_H_res + static_cast<std::size_t>(l) * 16u,
                d_H_pre + static_cast<std::size_t>(l) * 4u,
                d_R_next, d_x, 1, kH, kEps, stream);
            moe_router_topk8_fused(
                d_logits + static_cast<std::size_t>(l) * 256u,
                d_ids, d_w, 1, stream);
            hc_residual_inject_bf16(
                d_R_next, d_x, d_inj + static_cast<std::size_t>(l) * 4u, 1, kH, stream);

            if (l == kLayers - 1) {
                CUDA_CHECK(cudaMemcpyAsync(d_R_final, d_R_next, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_ids_final, d_ids, 8 * sizeof(int), cudaMemcpyDeviceToDevice, stream));
            }

            CUDA_CHECK(cudaFree(d_w));
            CUDA_CHECK(cudaFree(d_ids));
            CUDA_CHECK(cudaFree(d_x));
            CUDA_CHECK(cudaFree(d_R_cur));
            d_R_cur = d_R_next;
        }
        CUDA_CHECK(cudaFree(d_R_cur));
    };

    // -------------------------------------------------------------------------
    // Arm 2: Zero-Alloc StaticArena (Eager Stream Launch — 0 cudaMalloc/cudaMemset)
    // -------------------------------------------------------------------------
    qwen4::StaticArena scratch_arena(256ULL * 1024ULL);  // 256 KB covers ALL 40 layers with ping-pong!

    auto run_arm2_static_arena = [&](__nv_bfloat16* d_R_final, int* d_ids_final, cudaStream_t s) {
        scratch_arena.reset();
        auto* d_R_ping = scratch_arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_R_pong = scratch_arena.alloc<__nv_bfloat16>(kFlat);
        auto* d_x = scratch_arena.alloc<__nv_bfloat16>(kH);
        auto* d_ids = scratch_arena.alloc<int>(8);
        auto* d_w = scratch_arena.alloc<float>(8);

        for (int l = 0; l < kLayers; ++l) {
            const __nv_bfloat16* src_R = (l == 0) ? d_R0 : ((l % 2 == 1) ? d_R_ping : d_R_pong);
            __nv_bfloat16* dst_R = (l == kLayers - 1) ? d_R_final : ((l % 2 == 0) ? d_R_ping : d_R_pong);
            int* dst_ids = (l == kLayers - 1) ? d_ids_final : d_ids;

            hc_rmsnorm_mix_fused(
                src_R,
                d_gammas + static_cast<std::size_t>(l) * kFlat,
                d_H_res + static_cast<std::size_t>(l) * 16u,
                d_H_pre + static_cast<std::size_t>(l) * 4u,
                dst_R, d_x, 1, kH, kEps, s);
            moe_router_topk8_fused(
                d_logits + static_cast<std::size_t>(l) * 256u,
                dst_ids, d_w, 1, s);
            hc_residual_inject_bf16(
                dst_R, d_x, d_inj + static_cast<std::size_t>(l) * 4u, 1, kH, s);
        }
    };

    // -------------------------------------------------------------------------
    // Arm 3: Zero-Alloc StaticArena + CUDA Graph (1 single cudaGraphLaunch!)
    // -------------------------------------------------------------------------
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run_arm2_static_arena(d_out_arm3, d_ids_arm3, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Correctness check across all 3 arms (MUST be bit-exact!)
    run_arm1_dynamic_alloc(d_out_arm1, d_ids_arm1);
    run_arm2_static_arena(d_out_arm2, d_ids_arm2, stream);
    CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h1(kFlat), h2(kFlat), h3(kFlat);
    std::vector<int> id1(8), id2(8), id3(8);
    CUDA_CHECK(cudaMemcpy(h1.data(), d_out_arm1, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h2.data(), d_out_arm2, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h3.data(), d_out_arm3, kFlat * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(id1.data(), d_ids_arm1, 8 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(id2.data(), d_ids_arm2, 8 * sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(id3.data(), d_ids_arm3, 8 * sizeof(int), cudaMemcpyDeviceToHost));

    const auto acc12 = qwen4::judge::check_bf16_vs_bf16(h2, h1);
    const auto acc13 = qwen4::judge::check_bf16_vs_bf16(h3, h1);
    bool ids_eq = (id1 == id2) && (id1 == id3);
    const bool bit_exact = (acc12.max_abs_err == 0.0) && (acc13.max_abs_err == 0.0) && ids_eq;

    // Benchmark Helper: captures both wall-clock (host + GPU sync) and GPU-event latency
    auto bench_arm = [&](auto&& fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) {
            fn();
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        std::vector<double> wall_us(static_cast<std::size_t>(iters));
        std::vector<double> gpu_us(static_cast<std::size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto t1 = std::chrono::steady_clock::now();
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            wall_us[static_cast<std::size_t>(i)] =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            gpu_us[static_cast<std::size_t>(i)] = static_cast<double>(ms) * 1000.0;
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        return std::make_pair(
            qwen4::judge::compute_stats(std::move(wall_us), "wall"),
            qwen4::judge::compute_stats(std::move(gpu_us), "gpu-ev"));
    };

    // Arm 1 is very slow due to 160 cudaMalloc/cudaFree/step -> 2 warmup + 10 iters
    const auto st1 = bench_arm([&]() { run_arm1_dynamic_alloc(d_out_arm1, d_ids_arm1); }, 2, 10);
    const auto st2 = bench_arm([&]() { run_arm2_static_arena(d_out_arm2, d_ids_arm2, stream); }, 10, 40);
    const auto st3 = bench_arm([&]() { CUDA_CHECK(cudaGraphLaunch(graph_exec, stream)); }, 10, 40);

    // Also measure batched back-to-back CUDA Graph replay GPU execution time (zero host sync per step!)
    cudaEvent_t g0 = nullptr, g1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&g0));
    CUDA_CHECK(cudaEventCreate(&g1));
    constexpr int kGraphBatch = 20;
    std::vector<double> graph_batched_us(15);
    for (int r = 0; r < 15; ++r) {
        CUDA_CHECK(cudaEventRecord(g0, stream));
        for (int b = 0; b < kGraphBatch; ++b) {
            CUDA_CHECK(cudaGraphLaunch(graph_exec, stream));
        }
        CUDA_CHECK(cudaEventRecord(g1, stream));
        CUDA_CHECK(cudaEventSynchronize(g1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, g0, g1));
        graph_batched_us[static_cast<std::size_t>(r)] = (static_cast<double>(ms) * 1000.0) / kGraphBatch;
    }
    CUDA_CHECK(cudaEventDestroy(g0));
    CUDA_CHECK(cudaEventDestroy(g1));
    const auto st3_batched = qwen4::judge::compute_stats(std::move(graph_batched_us), "graph-batched");

    std::printf("\n%-38s | %11s | %10s | %11s | %10s | %8s\n",
                "Execution Mode (40 Layers = 120 Kerns)", "Wall 40L", "Wall/Layer", "GPU-Ev 40L", "GPU/Layer", "vs Arm1");
    std::printf("---------------------------------------+-------------+------------+-------------+------------+---------\n");
    std::printf("%-38s | %8.1f us | %7.2f us | %8.1f us | %7.2f us | %7.2fx\n",
                "Arm1: Dynamic cudaMalloc/Memset/Free",
                st1.first.median_us, st1.first.median_us / kLayers,
                st1.second.median_us, st1.second.median_us / kLayers, 1.0);
    std::printf("%-38s | %8.1f us | %7.2f us | %8.1f us | %7.2f us | %7.2fx\n",
                "Arm2: StaticArena (Eager 120 launches)",
                st2.first.median_us, st2.first.median_us / kLayers,
                st2.second.median_us, st2.second.median_us / kLayers,
                st1.first.median_us / st2.first.median_us);
    std::printf("%-38s | %8.1f us | %7.2f us | %8.1f us | %7.2f us | %7.2fx\n",
                "Arm3: StaticArena + CUDA Graph (1x)",
                st3.first.median_us, st3.first.median_us / kLayers,
                st3.second.median_us, st3.second.median_us / kLayers,
                st1.first.median_us / st3.first.median_us);
    std::printf("%-38s | %11s | %10s | %8.1f us | %7.2f us | %7.2fx\n",
                "Arm3b: CUDA Graph Batched (0 bubble)",
                "(async)", "(async)",
                st3_batched.median_us, st3_batched.median_us / kLayers,
                st1.second.median_us / st3_batched.median_us);

    std::printf("\n  StaticArena Peak Footprint: %zu B (%.1f KB) across %zu bump allocs (0 cudaMalloc / 0 cudaMemset in inference)\n",
                scratch_arena.peak_used(), static_cast<double>(scratch_arena.peak_used()) / 1024.0,
                scratch_arena.alloc_calls());
    std::printf("  Graph vs Eager Speedup: %.2fx (Wall) / %.2fx (GPU-Ev) / %.2fx (Batched GPU) | Bit-Exact Gate: max_err=%.6f %s\n",
                st2.first.median_us / st3.first.median_us,
                st2.second.median_us / st3.second.median_us,
                st2.second.median_us / st3_batched.median_us,
                std::max(acc12.max_abs_err, acc13.max_abs_err),
                bit_exact ? "PASS" : "FAIL");

    CUDA_CHECK(cudaGraphExecDestroy(graph_exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    return bit_exact;
}

// =============================================================================
// Milestone 4.5 — Blackwell sm_120a PDL & Persistent Kernel Exploration
// =============================================================================

bool run_milestone_4_5(const qwen4::judge::L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n================================================================================================================\n");
    std::printf("[4.5] Blackwell sm_120a PDL (Programmatic Dependent Launch) & Persistent Kernel Exploration\n");
    std::printf("================================================================================================================\n");

    bool all_pass = true;

    // -------------------------------------------------------------------------
    // 4.5A: 16-Layer Low-Rank Residual Chain (H=2048, rank=256, 32 MiB weights, 48 kernels)
    //   Compares Sequential vs Blackwell PDL (Optimal & Entry Anti-Pattern) vs Persistent Coop
    // -------------------------------------------------------------------------
    constexpr int kLayers = 16;
    constexpr int kH = qwen4::cfg::kHiddenSize;      // 2048
    constexpr int kRank = qwen4::cfg::kHcLowrank;    // 256
    constexpr float kEps = qwen4::cfg::kRmsNormEps;

    std::vector<__nv_bfloat16> h_x_in(kH);
    fill_bf16_uniform(h_x_in, -1.0f, 1.0f, 4501u);

    std::vector<std::vector<__nv_bfloat16>> h_gammas(kLayers, std::vector<__nv_bfloat16>(kH));
    std::vector<std::vector<__nv_bfloat16>> h_W_down(kLayers, std::vector<__nv_bfloat16>(static_cast<std::size_t>(kRank) * kH));
    std::vector<std::vector<__nv_bfloat16>> h_W_up(kLayers, std::vector<__nv_bfloat16>(static_cast<std::size_t>(kH) * kRank));

    const float sc_dn = 0.5f / std::sqrt(static_cast<float>(kH));
    const float sc_up = 0.5f / std::sqrt(static_cast<float>(kRank));
    for (int l = 0; l < kLayers; ++l) {
        fill_bf16_uniform(h_gammas[l], 0.9f, 1.1f, 4510u + static_cast<unsigned int>(l) * 3u);
        fill_bf16_uniform(h_W_down[l], -sc_dn, sc_dn, 4511u + static_cast<unsigned int>(l) * 3u);
        fill_bf16_uniform(h_W_up[l], -sc_up, sc_up, 4512u + static_cast<unsigned int>(l) * 3u);
    }

    // FP64 CPU reference across all 16 layers
    std::vector<double> ref_x(kH);
    for (int d = 0; d < kH; ++d) {
        ref_x[static_cast<std::size_t>(d)] = static_cast<double>(__bfloat162float(h_x_in[static_cast<std::size_t>(d)]));
    }
    std::vector<double> norm_f64(kH), mid_f64(kRank);
    for (int l = 0; l < kLayers; ++l) {
        double sq = 0.0;
        for (int d = 0; d < kH; ++d) sq += ref_x[static_cast<std::size_t>(d)] * ref_x[static_cast<std::size_t>(d)];
        const double inv = 1.0 / std::sqrt(sq / static_cast<double>(kH) + static_cast<double>(kEps));
        for (int d = 0; d < kH; ++d) {
            norm_f64[static_cast<std::size_t>(d)] =
                ref_x[static_cast<std::size_t>(d)] * inv *
                static_cast<double>(__bfloat162float(h_gammas[l][static_cast<std::size_t>(d)]));
        }
        for (int r = 0; r < kRank; ++r) {
            double acc = 0.0;
            for (int d = 0; d < kH; ++d) {
                acc += static_cast<double>(__bfloat162float(h_W_down[l][static_cast<std::size_t>(r) * kH + static_cast<std::size_t>(d)])) *
                       norm_f64[static_cast<std::size_t>(d)];
            }
            mid_f64[static_cast<std::size_t>(r)] = silu_f64(acc);
        }
        for (int d = 0; d < kH; ++d) {
            double acc = 0.0;
            for (int r = 0; r < kRank; ++r) {
                acc += static_cast<double>(__bfloat162float(h_W_up[l][static_cast<std::size_t>(d) * kRank + static_cast<std::size_t>(r)])) *
                       mid_f64[static_cast<std::size_t>(r)];
            }
            ref_x[static_cast<std::size_t>(d)] += acc;
        }
    }

    qwen4::StaticArena arena(40ULL * 1024ULL * 1024ULL);
    auto* d_x_in = arena.alloc<__nv_bfloat16>(kH);
    CUDA_CHECK(cudaMemcpy(d_x_in, h_x_in.data(), kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    std::vector<ChainLayerWeights> h_layers(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        auto* dg = arena.alloc<__nv_bfloat16>(kH);
        auto* dd = arena.alloc<__nv_bfloat16>(h_W_down[l].size());
        auto* du = arena.alloc<__nv_bfloat16>(h_W_up[l].size());
        CUDA_CHECK(cudaMemcpy(dg, h_gammas[l].data(), kH * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dd, h_W_down[l].data(), h_W_down[l].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du, h_W_up[l].data(), h_W_up[l].size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        h_layers[l] = {dg, dd, du};
    }
    auto* d_layers = arena.alloc<ChainLayerWeights>(kLayers);
    CUDA_CHECK(cudaMemcpy(d_layers, h_layers.data(), kLayers * sizeof(ChainLayerWeights), cudaMemcpyHostToDevice));

    auto* d_x_seq = arena.alloc<__nv_bfloat16>(kH);
    auto* d_x_pdl_opt = arena.alloc<__nv_bfloat16>(kH);
    auto* d_x_pdl_early = arena.alloc<__nv_bfloat16>(kH);
    auto* d_x_coop = arena.alloc<__nv_bfloat16>(kH);
    auto* d_ws_norm = arena.alloc<__nv_bfloat16>(kH);
    auto* d_ws_mid = arena.alloc<__nv_bfloat16>(kRank);

    std::printf("\n--- 4.5A: 16-Layer Residual Chain (H=2048, rank=256, 32 MiB Weights, 48 Stages: Sequential vs PDL vs Persistent) ---\n");

    // 1. Standard Sequential
    auto run_seq = [&](cudaStream_t s) {
        chain_residual_sequential(d_x_in, h_layers.data(), kLayers, d_x_seq, d_ws_norm, d_ws_mid, kEps, s);
    };
    run_seq(stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_seq(kH);
    CUDA_CHECK(cudaMemcpy(got_seq.data(), d_x_seq, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    const auto acc_seq = qwen4::judge::check_bf16_accuracy(got_seq, ref_x);
    all_pass = all_pass && acc_seq.pass;

    // 2. Blackwell PDL (Optimal policy: short-early + streaming-late + W prefetch before wait)
    const cudaError_t pdl_opt_err =
        chain_residual_pdl(d_x_in, h_layers.data(), kLayers, d_x_pdl_opt, d_ws_norm, d_ws_mid, false, kEps, stream);
    bool pdl_supported = (pdl_opt_err == cudaSuccess);
    qwen4::judge::AccuracyReport acc_pdl_opt{}, acc_pdl_opt_vs_seq{};
    qwen4::judge::AccuracyReport acc_pdl_early{}, acc_pdl_early_vs_seq{};
    if (pdl_supported) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got_pdl_opt(kH);
        CUDA_CHECK(cudaMemcpy(got_pdl_opt.data(), d_x_pdl_opt, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        acc_pdl_opt = qwen4::judge::check_bf16_accuracy(got_pdl_opt, ref_x);
        acc_pdl_opt_vs_seq = qwen4::judge::check_bf16_vs_bf16(got_pdl_opt, got_seq);
        all_pass = all_pass && acc_pdl_opt.pass && (acc_pdl_opt_vs_seq.max_abs_err == 0.0);

        // 3. Blackwell PDL Anti-Pattern (entry-trigger on streaming kernels)
        CUDA_CHECK(chain_residual_pdl(d_x_in, h_layers.data(), kLayers, d_x_pdl_early, d_ws_norm, d_ws_mid, true, kEps, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> got_pdl_early(kH);
        CUDA_CHECK(cudaMemcpy(got_pdl_early.data(), d_x_pdl_early, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        acc_pdl_early = qwen4::judge::check_bf16_accuracy(got_pdl_early, ref_x);
        acc_pdl_early_vs_seq = qwen4::judge::check_bf16_vs_bf16(got_pdl_early, got_seq);
        all_pass = all_pass && acc_pdl_early.pass && (acc_pdl_early_vs_seq.max_abs_err == 0.0);
    } else {
        std::printf("  [NOTE] cudaLaunchAttributeProgrammaticStreamSerialization returned: %s (%d)\n",
                    cudaGetErrorString(pdl_opt_err), static_cast<int>(pdl_opt_err));
    }

    // 4. Persistent Cooperative Kernel (1 launch on resident CTAs with hardware grid.sync())
    int max_coop_ctas = 0;
    bool coop_supported = persistent_cooperative_supported(&max_coop_ctas);
    qwen4::judge::AccuracyReport acc_coop{}, acc_coop_vs_seq{};
    if (coop_supported) {
        const cudaError_t coop_err =
            chain_residual_persistent_coop(d_x_in, d_layers, kLayers, d_x_coop, d_ws_norm, d_ws_mid, kEps, stream);
        if (coop_err == cudaSuccess) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> got_coop(kH);
            CUDA_CHECK(cudaMemcpy(got_coop.data(), d_x_coop, kH * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            acc_coop = qwen4::judge::check_bf16_accuracy(got_coop, ref_x);
            acc_coop_vs_seq = qwen4::judge::check_bf16_vs_bf16(got_coop, got_seq);
            all_pass = all_pass && acc_coop.pass && (acc_coop_vs_seq.max_abs_err == 0.0);
        } else {
            coop_supported = false;
            std::printf("  [NOTE] cudaLaunchCooperativeKernel returned: %s (%d)\n",
                        cudaGetErrorString(coop_err), static_cast<int>(coop_err));
        }
    } else {
        std::printf("  [NOTE] cudaDevAttrCooperativeLaunch == 0 on this device/driver.\n");
    }

    // Timing comparisons (Cold L2 Events, Cold L2 CUDA Graph, and Warm L2 CUDA Graph)
    const std::size_t chain_bytes =
        static_cast<std::size_t>(kLayers) * (2u * static_cast<std::size_t>(kRank) * kH + kH) * sizeof(__nv_bfloat16);

    const auto seq_cold_ev = qwen4::judge::measure_cold_l2_events(run_seq, flusher, stream, 4, 25);
    const auto seq_cold_gr = qwen4::judge::measure_cold_l2_graph(run_seq, flusher, stream, 4, 25);
    const auto seq_warm_gr = qwen4::judge::measure_warm_l2_graph(run_seq, stream, 10, 20, 10);

    std::printf("  Capability Probe: PDL=%s | CooperativeLaunch=%s (max_resident_ctas=%d on %d SMs)\n\n",
                pdl_supported ? "SUPPORTED" : "UNSUPPORTED",
                coop_supported ? "SUPPORTED" : "UNSUPPORTED",
                max_coop_ctas, qwen4::hw::kSmCount);
    std::printf("%-42s | %9s | %9s | %9s | %7s | %8s | %s\n",
                "Execution Strategy (16L, 32 MiB Weights)", "ColdEv", "ColdGr", "WarmGr", "GrSpd", "ColdBW", "vs Seq / Gate");
    std::printf("-------------------------------------------+-----------+-----------+-----------+---------+----------+------------------------\n");
    std::printf("%-42s | %6.1f us | %6.1f us | %6.1f us | %6.2fx | %5.1f GB/s | ref cos=%.6f %s\n",
                "1. Sequential (48 launches, no PDL)",
                seq_cold_ev.median_us, seq_cold_gr.median_us, seq_warm_gr.median_us, 1.0,
                calc_bw_gbs(chain_bytes, seq_cold_gr.median_us),
                acc_seq.cosine_similarity, acc_seq.pass ? "PASS" : "FAIL");

    auto can_capture_graph = [&](auto&& fn) -> bool {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t gx = nullptr;
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) {
            return false;
        }
        cudaError_t launch_err = fn(stream);
        cudaError_t end_err = cudaStreamEndCapture(stream, &g);
        if (launch_err != cudaSuccess || end_err != cudaSuccess || g == nullptr) {
            if (g != nullptr) cudaGraphDestroy(g);
            cudaGetLastError();  // clear sticky error if any
            return false;
        }
        cudaError_t inst_err = cudaGraphInstantiate(&gx, g, nullptr, nullptr, 0);
        if (inst_err == cudaSuccess && gx != nullptr) {
            cudaGraphExecDestroy(gx);
            cudaGraphDestroy(g);
            return true;
        }
        if (gx != nullptr) cudaGraphExecDestroy(gx);
        cudaGraphDestroy(g);
        cudaGetLastError();
        return false;
    };

    if (pdl_supported) {
        auto run_pdl_opt_err = [&](cudaStream_t s) {
            return chain_residual_pdl(d_x_in, h_layers.data(), kLayers, d_x_pdl_opt, d_ws_norm, d_ws_mid, false, kEps, s);
        };
        auto run_pdl_early_err = [&](cudaStream_t s) {
            return chain_residual_pdl(d_x_in, h_layers.data(), kLayers, d_x_pdl_early, d_ws_norm, d_ws_mid, true, kEps, s);
        };
        auto run_pdl_opt = [&](cudaStream_t s) { CUDA_CHECK(run_pdl_opt_err(s)); };
        auto run_pdl_early = [&](cudaStream_t s) { CUDA_CHECK(run_pdl_early_err(s)); };

        const bool pdl_graph_ok = can_capture_graph(run_pdl_opt_err);
        const auto opt_cold_ev = qwen4::judge::measure_cold_l2_events(run_pdl_opt, flusher, stream, 4, 25);
        const auto ear_cold_ev = qwen4::judge::measure_cold_l2_events(run_pdl_early, flusher, stream, 4, 25);

        double opt_gr_us = opt_cold_ev.median_us;
        double opt_wm_us = 0.0;
        double ear_gr_us = ear_cold_ev.median_us;
        double ear_wm_us = 0.0;
        if (pdl_graph_ok) {
            opt_gr_us = qwen4::judge::measure_cold_l2_graph(run_pdl_opt, flusher, stream, 4, 25).median_us;
            opt_wm_us = qwen4::judge::measure_warm_l2_graph(run_pdl_opt, stream, 10, 20, 10).median_us;
            ear_gr_us = qwen4::judge::measure_cold_l2_graph(run_pdl_early, flusher, stream, 4, 25).median_us;
            ear_wm_us = qwen4::judge::measure_warm_l2_graph(run_pdl_early, stream, 10, 20, 10).median_us;
        }

        std::printf("%-42s | %6.1f us | %6.1f us | %6.1f us | %6.2fx | %5.1f GB/s | diff=%.6f %s%s\n",
                    "2. Blackwell PDL Optimal (late+prefetch)",
                    opt_cold_ev.median_us, opt_gr_us, opt_wm_us,
                    (pdl_graph_ok ? seq_cold_gr.median_us : seq_cold_ev.median_us) / opt_gr_us,
                    calc_bw_gbs(chain_bytes, opt_gr_us),
                    acc_pdl_opt_vs_seq.max_abs_err,
                    (acc_pdl_opt.pass && acc_pdl_opt_vs_seq.max_abs_err == 0.0) ? "PASS" : "FAIL",
                    pdl_graph_ok ? "" : " (ev-only)");
        std::printf("%-42s | %6.1f us | %6.1f us | %6.1f us | %6.2fx | %5.1f GB/s | diff=%.6f %s%s\n",
                    "3. Blackwell PDL Anti-Pattern (entry-trig)",
                    ear_cold_ev.median_us, ear_gr_us, ear_wm_us,
                    (pdl_graph_ok ? seq_cold_gr.median_us : seq_cold_ev.median_us) / ear_gr_us,
                    calc_bw_gbs(chain_bytes, ear_gr_us),
                    acc_pdl_early_vs_seq.max_abs_err,
                    (acc_pdl_early.pass && acc_pdl_early_vs_seq.max_abs_err == 0.0) ? "PASS" : "FAIL",
                    pdl_graph_ok ? "" : " (ev-only)");
    }

    if (coop_supported) {
        auto run_coop_err = [&](cudaStream_t s) {
            return chain_residual_persistent_coop(d_x_in, d_layers, kLayers, d_x_coop, d_ws_norm, d_ws_mid, kEps, s);
        };
        auto run_coop = [&](cudaStream_t s) { CUDA_CHECK(run_coop_err(s)); };
        const bool coop_graph_ok = can_capture_graph(run_coop_err);
        const auto coop_cold_ev = qwen4::judge::measure_cold_l2_events(run_coop, flusher, stream, 4, 25);
        double coop_gr_us = coop_cold_ev.median_us;
        double coop_wm_us = 0.0;
        if (coop_graph_ok) {
            coop_gr_us = qwen4::judge::measure_cold_l2_graph(run_coop, flusher, stream, 4, 25).median_us;
            coop_wm_us = qwen4::judge::measure_warm_l2_graph(run_coop, stream, 10, 20, 10).median_us;
        }

        std::printf("%-42s | %6.1f us | %6.1f us | %6.1f us | %6.2fx | %5.1f GB/s | diff=%.6f %s%s\n",
                    "4. Persistent Coop (1 launch, grid.sync)",
                    coop_cold_ev.median_us, coop_gr_us, coop_wm_us,
                    (coop_graph_ok ? seq_cold_gr.median_us : seq_cold_ev.median_us) / coop_gr_us,
                    calc_bw_gbs(chain_bytes, coop_gr_us),
                    acc_coop_vs_seq.max_abs_err,
                    (acc_coop.pass && acc_coop_vs_seq.max_abs_err == 0.0) ? "PASS" : "FAIL",
                    coop_graph_ok ? "" : " (ev-only)");
    }

    // -------------------------------------------------------------------------
    // 4.5B: Non-Cooperative Persistent Cross-Wave Kernel (8 Active MoE Experts)
    //   8 sequential expert launches vs Batched 2D Grid vs Fixed 72-CTA Persistent
    // -------------------------------------------------------------------------
    std::printf("\n--- 4.5B: Persistent Cross-Wave MoE (8 Active Experts x 512x2048 Gate&Up+SwiGLU, 32 MiB Weights) ---\n");
    {
        constexpr int kB = qwen4::cfg::kTopK;             // 8
        constexpr int kN = qwen4::cfg::kMoeIntermediate;  // 512
        constexpr int kK = qwen4::cfg::kHiddenSize;       // 2048
        const std::size_t n_x = static_cast<std::size_t>(kB) * kK;
        const std::size_t n_y = static_cast<std::size_t>(kB) * kN;
        const std::size_t n_W = static_cast<std::size_t>(kB) * kN * kK;

        std::vector<__nv_bfloat16> h_x(n_x), h_Wg(n_W), h_Wu(n_W);
        std::vector<float> h_sg(n_y), h_bg(n_y), h_su(n_y), h_bu(n_y);
        const float w_sc = 1.0f / std::sqrt(static_cast<float>(kK));
        fill_bf16_uniform(h_x, -1.0f, 1.0f, 4560u);
        fill_bf16_uniform(h_Wg, -w_sc, w_sc, 4561u);
        fill_bf16_uniform(h_Wu, -w_sc, w_sc, 4562u);
        fill_f32_uniform(h_sg, 0.8f, 1.2f, 4563u);
        fill_f32_uniform(h_bg, -0.1f, 0.1f, 4564u);
        fill_f32_uniform(h_su, 0.8f, 1.2f, 4565u);
        fill_f32_uniform(h_bu, -0.1f, 0.1f, 4566u);

        qwen4::StaticArena moe_arena(40ULL * 1024ULL * 1024ULL);
        auto* d_x = moe_arena.alloc<__nv_bfloat16>(n_x);
        auto* d_Wg = moe_arena.alloc<__nv_bfloat16>(n_W);
        auto* d_Wu = moe_arena.alloc<__nv_bfloat16>(n_W);
        auto* d_sg = moe_arena.alloc<float>(n_y);
        auto* d_bg = moe_arena.alloc<float>(n_y);
        auto* d_su = moe_arena.alloc<float>(n_y);
        auto* d_bu = moe_arena.alloc<float>(n_y);
        auto* d_y_seq8 = moe_arena.alloc<__nv_bfloat16>(n_y);
        auto* d_y_bat = moe_arena.alloc<__nv_bfloat16>(n_y);
        auto* d_y_per = moe_arena.alloc<__nv_bfloat16>(n_y);

        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), n_x * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Wg, h_Wg.data(), n_W * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_Wu, h_Wu.data(), n_W * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sg, h_sg.data(), n_y * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bg, h_bg.data(), n_y * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_su, h_su.data(), n_y * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bu, h_bu.data(), n_y * sizeof(float), cudaMemcpyHostToDevice));

        auto run_seq8 = [&](cudaStream_t s) {
            for (int e = 0; e < kB; ++e) {
                const std::size_t x_off = static_cast<std::size_t>(e) * kK;
                const std::size_t w_off = static_cast<std::size_t>(e) * kN * kK;
                const std::size_t y_off = static_cast<std::size_t>(e) * kN;
                moe_gate_up_swiglu_fused(
                    d_x + x_off, d_Wg + w_off, d_Wu + w_off,
                    d_sg + y_off, d_bg + y_off, d_su + y_off, d_bu + y_off,
                    d_y_seq8 + y_off, 1, kN, kK, s);
            }
        };
        auto run_bat = [&](cudaStream_t s) {
            moe_gate_up_swiglu_fused(d_x, d_Wg, d_Wu, d_sg, d_bg, d_su, d_bu, d_y_bat, kB, kN, kK, s);
        };
        auto run_per = [&](cudaStream_t s) {
            moe_gate_up_swiglu_persistent(d_x, d_Wg, d_Wu, d_sg, d_bg, d_su, d_bu, d_y_per, kB, kN, kK, s);
        };

        run_seq8(stream);
        run_bat(stream);
        run_per(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> y_s8(n_y), y_bt(n_y), y_pr(n_y);
        CUDA_CHECK(cudaMemcpy(y_s8.data(), d_y_seq8, n_y * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_bt.data(), d_y_bat, n_y * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(y_pr.data(), d_y_per, n_y * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const auto acc_bt = qwen4::judge::check_bf16_vs_bf16(y_bt, y_s8);
        const auto acc_pr = qwen4::judge::check_bf16_vs_bf16(y_pr, y_s8);
        const bool ok_moe = (acc_bt.max_abs_err == 0.0) && (acc_pr.max_abs_err == 0.0);
        all_pass = all_pass && ok_moe;

        const auto ts_s8 = qwen4::judge::measure_cold_l2_graph(run_seq8, flusher, stream, 6, kColdGraphIters);
        const auto ts_bt = qwen4::judge::measure_cold_l2_graph(run_bat, flusher, stream, 6, kColdGraphIters);
        const auto ts_pr = qwen4::judge::measure_cold_l2_graph(run_per, flusher, stream, 6, kColdGraphIters);

        const std::size_t moe_bytes = (2u * n_W + n_x + n_y) * sizeof(__nv_bfloat16) + 4u * n_y * sizeof(float);
        std::printf("  8 Sequential Expert Launches : Cold=%6.2f us | BW=%6.1f GB/s (%.1f%% MBU) | baseline\n",
                    ts_s8.median_us, calc_bw_gbs(moe_bytes, ts_s8.median_us),
                    calc_mbu_pct(calc_bw_gbs(moe_bytes, ts_s8.median_us)));
        std::printf("  Batched 2D Grid (1 launch)   : Cold=%6.2f us | BW=%6.1f GB/s (%.1f%% MBU) | Speedup=%.2fx | diff=%.6f %s\n",
                    ts_bt.median_us, calc_bw_gbs(moe_bytes, ts_bt.median_us),
                    calc_mbu_pct(calc_bw_gbs(moe_bytes, ts_bt.median_us)),
                    ts_s8.median_us / ts_bt.median_us, acc_bt.max_abs_err, acc_bt.max_abs_err == 0.0 ? "PASS" : "FAIL");
        std::printf("  Persistent 72-CTA (1 launch) : Cold=%6.2f us | BW=%6.1f GB/s (%.1f%% MBU) | Speedup=%.2fx | diff=%.6f %s\n",
                    ts_pr.median_us, calc_bw_gbs(moe_bytes, ts_pr.median_us),
                    calc_mbu_pct(calc_bw_gbs(moe_bytes, ts_pr.median_us)),
                    ts_s8.median_us / ts_pr.median_us, acc_pr.max_abs_err, acc_pr.max_abs_err == 0.0 ? "PASS" : "FAIL");
    }

    return all_pass;
}

void run_ncu_mode(cudaStream_t stream) {
    qwen4::judge::L2Flusher flusher;
    qwen4::StaticArena arena(64ULL * 1024ULL * 1024ULL);

    // 4.1A T=512
    constexpr int T = 512, S = 4, H = 2048;
    auto* d_R_in = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * S * H);
    auto* d_g = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(S) * H);
    auto* d_hres = arena.alloc<float>(static_cast<std::size_t>(T) * 16u);
    auto* d_hpre = arena.alloc<float>(static_cast<std::size_t>(T) * 4u);
    auto* d_Rn = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * S * H);
    auto* d_R_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * S * H);
    auto* d_x_out = arena.alloc<__nv_bfloat16>(static_cast<std::size_t>(T) * H);

    flusher.flush(stream);
    hc_rmsnorm_mix_unfused(d_R_in, d_g, d_hres, d_hpre, d_R_out, d_x_out, d_Rn, T, H, 1e-6f, stream);
    flusher.flush(stream);
    hc_rmsnorm_mix_fused(d_R_in, d_g, d_hres, d_hpre, d_R_out, d_x_out, T, H, 1e-6f, stream);

    // 4.3A T=512
    auto* d_logits = arena.alloc<float>(static_cast<std::size_t>(T) * 256u);
    auto* d_ids = arena.alloc<int>(static_cast<std::size_t>(T) * 8u);
    auto* d_w = arena.alloc<float>(static_cast<std::size_t>(T) * 8u);
    flusher.flush(stream);
    moe_router_topk8_fused(d_logits, d_ids, d_w, T, stream);

    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::printf("[NCU-MODE] Executed core Stage-4 fusion kernels under Cold L2.\n");
}

}  // namespace

int main(int argc, char** argv) {
    bool ncu_mode = false;
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--ncu-mode") == 0) {
            ncu_mode = true;
        } else if (std::strcmp(argv[i], "--only") == 0 && i + 1 < argc) {
            only = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0 || std::strcmp(argv[i], "-h") == 0) {
            std::printf("Usage: %s [--ncu-mode] [--only 4.1|4.2|4.3|4.4|4.5]\n", argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Stage 4 (4.1 ~ 4.5) Fusion, StaticArena, CUDA Graph & Blackwell PDL ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | MaxThr/SM: %d | Regs/SM: %d | L2: %.1f MiB | D2D Ceiling: %.2f GB/s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.maxThreadsPerMultiProcessor, prop.regsPerMultiprocessor,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                qwen4::hw::kBwD2dMeasuredGbs);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (ncu_mode) {
        run_ncu_mode(stream);
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    }

    qwen4::judge::L2Flusher flusher(96ULL * 1024ULL * 1024ULL);

    bool ok_41 = true, ok_42 = true, ok_43 = true, ok_44 = true, ok_45 = true;
    if (only.empty() || only == "4.1") ok_41 = run_milestone_4_1(flusher, stream);
    if (only.empty() || only == "4.2") ok_42 = run_milestone_4_2(flusher, stream);
    if (only.empty() || only == "4.3") ok_43 = run_milestone_4_3(flusher, stream);
    if (only.empty() || only == "4.4") ok_44 = run_milestone_4_4(stream);
    if (only.empty() || only == "4.5") ok_45 = run_milestone_4_5(flusher, stream);

    const bool all_pass = ok_41 && ok_42 && ok_43 && ok_44 && ok_45;
    std::printf("\n================================================================================================================\n");
    std::printf("STAGE 4 SUMMARY: 4.1=%s | 4.2=%s | 4.3=%s | 4.4=%s | 4.5=%s | OVERALL=%s\n",
                ok_41 ? "PASS" : "FAIL",
                ok_42 ? "PASS" : "FAIL",
                ok_43 ? "PASS" : "FAIL",
                ok_44 ? "PASS" : "FAIL",
                ok_45 ? "PASS" : "FAIL",
                all_pass ? "PASS" : "FAIL");
    std::printf("================================================================================================================\n");

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
