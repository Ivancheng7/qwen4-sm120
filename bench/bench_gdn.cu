#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using qwen4::judge::AccuracyReport;
using qwen4::judge::L2Flusher;
using qwen4::judge::TimingStats;

constexpr int kHk = qwen4::seq::kGdnNumKeyHeads;    // 16
constexpr int kHv = qwen4::seq::kGdnNumValueHeads;  // 32
constexpr int kD  = qwen4::seq::kGdnKeyHeadDim;     // 128
constexpr int kC  = qwen4::seq::kGdnConvChannels;   // 8192

inline double softplus_f64(double x) {
    return (x > 20.0) ? x : std::log1p(std::exp(x));
}

inline double sigmoid_f64(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

inline double silu_f64(double x) {
    return x / (1.0 + std::exp(-x));
}

AccuracyReport check_f32_accuracy(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    double min_cosine = 0.9995,
    double rel_tol = 0.02,
    double abs_floor = 0.02) {
    AccuracyReport rep;
    const std::size_t n = ref.size();
    if (got.size() != n || n == 0) {
        rep.pass = false;
        return rep;
    }
    double sum_abs = 0.0, dot = 0.0, ng = 0.0, nr = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++rep.non_finite_count;
            continue;
        }
        const double err = std::abs(g - r);
        rep.max_abs_err  = std::max(rep.max_abs_err, err);
        rep.max_ref_abs  = std::max(rep.max_ref_abs, std::abs(r));
        sum_abs += err;
        dot += g * r;
        ng += g * g;
        nr += r * r;
    }
    rep.mean_abs_err      = sum_abs / static_cast<double>(n);
    const double denom    = std::sqrt(ng) * std::sqrt(nr);
    rep.cosine_similarity = (denom > 0.0) ? (dot / denom) : ((ng == 0.0 && nr == 0.0) ? 1.0 : 0.0);
    const double max_ok   = std::max(abs_floor, rel_tol * rep.max_ref_abs);
    rep.pass              = (rep.non_finite_count == 0) &&
                            (rep.cosine_similarity >= min_cosine) &&
                            (rep.max_abs_err <= max_ok);
    return rep;
}

// Exact FP64 sequential GDN reference (matches FLA & Qwen4 asymmetric GVA H_k=16, H_v=32, D=128)
void cpu_gdn_reference(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_k,
    const std::vector<__nv_bfloat16>& h_v,
    const std::vector<double>& h_g,
    const std::vector<double>& h_beta,
    const std::vector<float>* init_state,
    std::vector<double>& out_ref,
    std::vector<double>& state_ref,
    int T,
    int H_k,
    int H_v,
    double scale,
    double eps) {
    const int group = H_v / H_k;
    out_ref.assign(static_cast<std::size_t>(T) * H_v * kD, 0.0);
    state_ref.assign(static_cast<std::size_t>(H_v) * kD * kD, 0.0);
    if (init_state != nullptr) {
        for (std::size_t i = 0; i < state_ref.size(); ++i) {
            state_ref[i] = static_cast<double>((*init_state)[i]);
        }
    }

    std::vector<double> qn(static_cast<std::size_t>(H_k) * kD);
    std::vector<double> kn(static_cast<std::size_t>(H_k) * kD);

    for (int t = 0; t < T; ++t) {
        for (int hk = 0; hk < H_k; ++hk) {
            const std::size_t base = (static_cast<std::size_t>(t) * H_k + hk) * kD;
            double qs = 0.0, ks = 0.0;
            for (int d = 0; d < kD; ++d) {
                const double qv = static_cast<double>(__bfloat162float(h_q[base + d]));
                const double kv = static_cast<double>(__bfloat162float(h_k[base + d]));
                qs += qv * qv;
                ks += kv * kv;
            }
            const double q_inv = 1.0 / std::sqrt(qs + eps);
            const double k_inv = 1.0 / std::sqrt(ks + eps);
            for (int d = 0; d < kD; ++d) {
                qn[static_cast<std::size_t>(hk) * kD + d] =
                    static_cast<double>(__bfloat162float(h_q[base + d])) * q_inv * scale;
                kn[static_cast<std::size_t>(hk) * kD + d] =
                    static_cast<double>(__bfloat162float(h_k[base + d])) * k_inv;
            }
        }

        for (int hv = 0; hv < H_v; ++hv) {
            const int hk         = hv / group;
            const double* q_ptr  = qn.data() + static_cast<std::size_t>(hk) * kD;
            const double* k_ptr  = kn.data() + static_cast<std::size_t>(hk) * kD;
            const double alpha   = std::exp(h_g[static_cast<std::size_t>(t) * H_v + hv]);
            const double beta_v  = h_beta[static_cast<std::size_t>(t) * H_v + hv];
            double* s_head       = state_ref.data() + static_cast<std::size_t>(hv) * kD * kD;
            const std::size_t vo = (static_cast<std::size_t>(t) * H_v + hv) * kD;

            for (int dv = 0; dv < kD; ++dv) {
                double* s_row = s_head + static_cast<std::size_t>(dv) * kD;
                double sk     = 0.0;
                for (int dk = 0; dk < kD; ++dk) {
                    sk += s_row[dk] * k_ptr[dk];
                }
                const double v_val = static_cast<double>(__bfloat162float(h_v[vo + dv]));
                const double delta = beta_v * (v_val - alpha * sk);
                double sq          = 0.0;
                for (int dk = 0; dk < kD; ++dk) {
                    const double ns = alpha * s_row[dk] + delta * k_ptr[dk];
                    s_row[dk]       = ns;
                    sq += ns * q_ptr[dk];
                }
                out_ref[vo + dv] = sq;
            }
        }
    }
}

// =============================================================================
// Benchmark 3.1: GDN Decode State-Resident Fused Recurrence
// =============================================================================
bool run_bench_3_1_decode(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n========================================================================================================\n");
    std::printf("[3.1] GDN Decode — State-Resident Fused Recurrence (Qwen4 GVA: H_k=%d, H_v=%d, D=%d, State=2.0 MiB FP32)\n",
                kHk, kHv, kD);
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    std::mt19937 rng(3101u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_s(-0.25f, 0.25f);
    std::uniform_real_distribution<float> dist_alog(-2.5f, -0.5f);
    std::uniform_real_distribution<float> dist_bias(-1.0f, 0.5f);

    std::vector<__nv_bfloat16> h_q(kHk * kD), h_k(kHk * kD), h_v(kHv * kD);
    std::vector<__nv_bfloat16> h_a(kHv), h_b(kHv);
    std::vector<float> h_A_log(kHv), h_dt_bias(kHv);
    std::vector<float> h_g(kHv), h_beta(kHv);
    std::vector<double> h_g_d(kHv), h_beta_d(kHv);
    std::vector<float> h_state_init(static_cast<std::size_t>(kHv) * kD * kD);

    for (auto& x : h_q) x = __float2bfloat16(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16(dist(rng));
    for (int h = 0; h < kHv; ++h) {
        h_a[h]       = __float2bfloat16(dist(rng));
        h_b[h]       = __float2bfloat16(dist(rng));
        h_A_log[h]   = dist_alog(rng);
        h_dt_bias[h] = dist_bias(rng);
        const double sp = softplus_f64(static_cast<double>(__bfloat162float(h_a[h])) + h_dt_bias[h]);
        h_g_d[h]        = -std::exp(static_cast<double>(h_A_log[h])) * sp;
        h_beta_d[h]     = sigmoid_f64(static_cast<double>(__bfloat162float(h_b[h])));
        h_g[h]          = static_cast<float>(h_g_d[h]);
        h_beta[h]       = static_cast<float>(h_beta_d[h]);
    }
    for (auto& x : h_state_init) x = dist_s(rng);

    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
    std::vector<double> ref_out, ref_state;
    cpu_gdn_reference(h_q, h_k, h_v, h_g_d, h_beta_d, &h_state_init,
                      ref_out, ref_state, 1, kHk, kHv, scale, qwen4::seq::kGdnL2NormEps);

    // Device allocations
    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_a = nullptr, *d_b = nullptr, *d_out = nullptr;
    float *d_A_log = nullptr, *d_dt_bias = nullptr, *d_g = nullptr, *d_beta = nullptr;
    float *d_s_in = nullptr, *d_s_out = nullptr, *d_s_inplace = nullptr;

    const std::size_t qk_bytes = h_q.size() * sizeof(__nv_bfloat16);
    const std::size_t vo_bytes = h_v.size() * sizeof(__nv_bfloat16);
    const std::size_t st_bytes = h_state_init.size() * sizeof(float);

    CUDA_CHECK(cudaMalloc(&d_q, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_k, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_a, kHv * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_b, kHv * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_out, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_A_log, kHv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt_bias, kHv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, kHv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_beta, kHv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_s_in, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_out, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_inplace, st_bytes));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), vo_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), kHv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), kHv * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_A_log, h_A_log.data(), kHv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt_bias, h_dt_bias.data(), kHv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), kHv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), kHv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_in, h_state_init.data(), st_bytes, cudaMemcpyHostToDevice));

    std::vector<__nv_bfloat16> got_out(kHv * kD);
    std::vector<float> got_state(h_state_init.size());

    auto verify_variant = [&](const char* label, auto&& fn, bool inplace) -> bool {
        CUDA_CHECK(cudaMemset(d_out, 0xFF, vo_bytes));
        if (inplace) {
            CUDA_CHECK(cudaMemcpy(d_s_inplace, h_state_init.data(), st_bytes, cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemset(d_s_out, 0xFF, st_bytes));
        }
        fn(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out, vo_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_state.data(), inplace ? d_s_inplace : d_s_out, st_bytes, cudaMemcpyDeviceToHost));
        const auto acc_o = qwen4::judge::check_bf16_accuracy(got_out, ref_out, 0.9999, 0.015, 0.015);
        const auto acc_s = check_f32_accuracy(got_state, ref_state, 0.999999, 1e-4, 1e-4);
        std::printf("  [Acc] %-28s | Out: %-4s (max=%.6f, cos=%.7f) | State: %-4s (max=%.2e, cos=%.7f)\n",
                    label,
                    acc_o.pass ? "PASS" : "FAIL", acc_o.max_abs_err, acc_o.cosine_similarity,
                    acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
        return acc_o.pass && acc_s.pass;
    };

    bool ok = true;
    ok &= verify_variant("gdn_decode_naive_v0", [&](cudaStream_t s) {
        qwen4::seq::gdn_decode_naive_v0(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_in, d_s_out, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, false);
    ok &= verify_variant("gdn_decode_fused (out-of-plc)", [&](cudaStream_t s) {
        qwen4::seq::gdn_decode_fused(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_in, d_s_out, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, false);
    ok &= verify_variant("gdn_decode_fused (in-place)", [&](cudaStream_t s) {
        qwen4::seq::gdn_decode_fused(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_inplace, d_s_inplace, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, true);
    ok &= verify_variant("gdn_decode_precomputed_gate", [&](cudaStream_t s) {
        qwen4::seq::gdn_decode_precomputed_gate(d_q, d_k, d_v, d_g, d_beta, d_s_in, d_s_out, d_out, 1, kHk, kHv, true, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, false);

    // Cold L2 CUDA Graph benchmark
    const double min_bytes = static_cast<double>(2 * st_bytes + 2 * qk_bytes + 2 * vo_bytes + kHv * 12);
    auto t_naive = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_decode_naive_v0(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_in, d_s_out, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, flusher, stream, 6, 40);
    auto t_fused = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_decode_fused(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_in, d_s_out, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, flusher, stream, 10, 80);
    auto t_fused_ip = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_decode_fused(d_q, d_k, d_v, d_a, d_b, d_A_log, d_dt_bias, d_s_inplace, d_s_inplace, d_out, 1, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
    }, flusher, stream, 10, 80);

    auto print_perf = [&](const char* label, const TimingStats& ts) {
        const double bw  = (min_bytes * 1e-9) / (ts.median_us * 1e-6);
        const double mbu = (bw / qwen4::hw::kBwD2dMeasuredGbs) * 100.0;
        std::printf("  [Perf] %-28s | med=%6.2f us | min=%6.2f us | BW=%6.2f GB/s | MBU=%5.1f%% D2D (%s)\n",
                    label, ts.median_us, ts.min_us, bw, mbu, ts.mode);
    };
    print_perf("gdn_decode_naive_v0", t_naive);
    print_perf("gdn_decode_fused (out-of-plc)", t_fused);
    print_perf("gdn_decode_fused (in-place)", t_fused_ip);
    std::printf("  -> Speedup vs naive: %.2fx | Target (HANDOFF.md): Infernix 11.01 us (383.28 GB/s) / FLA 10.10 us\n",
                t_naive.median_us / t_fused.median_us);

    CUDA_CHECK(cudaFree(d_s_inplace));
    CUDA_CHECK(cudaFree(d_s_out));
    CUDA_CHECK(cudaFree(d_s_in));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_dt_bias));
    CUDA_CHECK(cudaFree(d_A_log));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_q));
    return ok;
}

// =============================================================================
// Benchmark 3.2: GDN Causal Short Conv1D (W = 4) + Ring Buffer + Fused SiLU
// =============================================================================
bool run_bench_3_2_conv1d(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n========================================================================================================\n");
    std::printf("[3.2] GDN Causal Conv1D (W=4, C=%d) — 4-Slot Ring Buffer + Fused SiLU (Decode & Prefill)\n", kC);
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    std::mt19937 rng(3201u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    const int T_check = 64;
    const int T_big   = 8192;
    std::vector<__nv_bfloat16> h_w(4 * kC), h_bias(kC);
    std::vector<__nv_bfloat16> h_x_big(static_cast<std::size_t>(T_big) * kC);
    std::vector<__nv_bfloat16> h_init_hist(3 * kC);  // [x_{-3}, x_{-2}, x_{-1}]

    for (auto& v : h_w) v = __float2bfloat16(dist(rng) * 0.5f);
    for (auto& v : h_bias) v = __float2bfloat16(dist(rng) * 0.1f);
    for (auto& v : h_x_big) v = __float2bfloat16(dist(rng));
    for (auto& v : h_init_hist) v = __float2bfloat16(dist(rng));

    // Exact FP64 reference for T_check + 5 steps (testing ring wrap-around + prefill->decode handoff!)
    const int T_total = T_check + 5;
    std::vector<double> ref_y(static_cast<std::size_t>(T_total) * kC);
    for (int t = 0; t < T_total; ++t) {
        for (int c = 0; c < kC; ++c) {
            double acc = static_cast<double>(__bfloat162float(h_bias[c]));
            for (int k = 0; k < 4; ++k) {
                const int pos = t - 3 + k;
                const double xv = (pos >= 0)
                                      ? static_cast<double>(__bfloat162float(h_x_big[static_cast<std::size_t>(pos) * kC + c]))
                                      : static_cast<double>(__bfloat162float(h_init_hist[static_cast<std::size_t>(pos + 3) * kC + c]));
                const double wv = static_cast<double>(__bfloat162float(h_w[static_cast<std::size_t>(k) * kC + c]));
                acc += wv * xv;
            }
            ref_y[static_cast<std::size_t>(t) * kC + c] = silu_f64(acc);
        }
    }

    // Prepare initial 4-slot ring buffer at in_ring_pos = 1 (non-zero to test modular indexing!)
    const int init_ring_pos = 1;
    std::vector<__nv_bfloat16> h_ring_init(4 * kC, __float2bfloat16(0.0f));
    for (int s = 0; s < 3; ++s) {
        const int slot = (init_ring_pos + 1 + s) & 3;
        std::memcpy(h_ring_init.data() + static_cast<std::size_t>(slot) * kC,
                    h_init_hist.data() + static_cast<std::size_t>(s) * kC,
                    static_cast<std::size_t>(kC) * sizeof(__nv_bfloat16));
    }

    __nv_bfloat16 *d_x = nullptr, *d_w = nullptr, *d_bias = nullptr, *d_y = nullptr;
    __nv_bfloat16 *d_ring = nullptr, *d_shift3 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, h_x_big.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bias, h_bias.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_y, h_x_big.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ring, 4 * kC * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_shift3, 3 * kC * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMemcpy(d_x, h_x_big.data(), h_x_big.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool ok = true;

    // 1. Verify Prefill(T_check) + 5 consecutive Decode Ring steps (testing wrap-around & handoff!)
    CUDA_CHECK(cudaMemcpy(d_ring, h_ring_init.data(), 4 * kC * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    qwen4::seq::gdn_conv1d_prefill_silu(d_x, d_w, d_bias, d_ring, d_ring, d_y, T_check, kC, init_ring_pos, stream);
    int rpos = (init_ring_pos + T_check) & 3;
    for (int step = 0; step < 5; ++step) {
        const int t = T_check + step;
        qwen4::seq::gdn_conv1d_decode_ring(d_x + static_cast<std::size_t>(t) * kC, d_w, d_bias, d_ring,
                                           d_y + static_cast<std::size_t>(t) * kC, kC, rpos, stream);
        rpos = (rpos + 1) & 3;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_y(static_cast<std::size_t>(T_total) * kC);
    CUDA_CHECK(cudaMemcpy(got_y.data(), d_y, got_y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    const auto acc_pf_dec = qwen4::judge::check_bf16_accuracy(got_y, ref_y, 0.9999, 0.015, 0.015);
    std::printf("  [Acc] Prefill(64)+5xDecodeRing     | %-4s (max=%.6f, cos=%.7f)\n",
                acc_pf_dec.pass ? "PASS" : "FAIL", acc_pf_dec.max_abs_err, acc_pf_dec.cosine_similarity);
    ok &= acc_pf_dec.pass;

    // 2. Verify Naive 3-slot Shift Decode over 5 steps
    CUDA_CHECK(cudaMemcpy(d_shift3, h_init_hist.data(), 3 * kC * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    for (int step = 0; step < 5; ++step) {
        qwen4::seq::gdn_conv1d_decode_shift_naive(d_x + static_cast<std::size_t>(step) * kC, d_w, d_bias, d_shift3,
                                                  d_y + static_cast<std::size_t>(step) * kC, kC, stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> got_shift(5 * kC);
    std::vector<double> ref_first5(ref_y.begin(), ref_y.begin() + 5 * kC);
    CUDA_CHECK(cudaMemcpy(got_shift.data(), d_y, got_shift.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    const auto acc_shift = qwen4::judge::check_bf16_accuracy(got_shift, ref_first5, 0.9999, 0.015, 0.015);
    std::printf("  [Acc] 5xDecodeShiftNaive (3-slot)  | %-4s (max=%.6f, cos=%.7f)\n",
                acc_shift.pass ? "PASS" : "FAIL", acc_shift.max_abs_err, acc_shift.cosine_similarity);
    ok &= acc_shift.pass;

    // 3. Cold L2 CUDA Graph benchmarks
    // Decode minimum traffic: ring = (1 x + 3 hist + 4 w + 1 b + 1 write_hist + 1 y) = 11 * C * 2 B = 180.2 KB
    //                         shift = (1 x + 3 hist + 4 w + 1 b + 3 write_hist + 1 y) = 13 * C * 2 B = 213.0 KB
    const double ring_bytes  = 11.0 * kC * sizeof(__nv_bfloat16);
    const double shift_bytes = 13.0 * kC * sizeof(__nv_bfloat16);
    auto t_shift = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_conv1d_decode_shift_naive(d_x, d_w, d_bias, d_shift3, d_y, kC, s);
    }, flusher, stream, 10, 80);
    auto t_ring = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_conv1d_decode_ring(d_x, d_w, d_bias, d_ring, d_y, kC, 0, s);
    }, flusher, stream, 10, 80);

    // Prefill T = 2048 & T = 8192
    auto t_pf2k = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_conv1d_prefill_silu(d_x, d_w, d_bias, d_ring, d_ring, d_y, 2048, kC, 0, s);
    }, flusher, stream, 6, 40);
    auto t_pf8k = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
        qwen4::seq::gdn_conv1d_prefill_silu(d_x, d_w, d_bias, d_ring, d_ring, d_y, T_big, kC, 0, s);
    }, flusher, stream, 6, 30);

    const double bw_shift = (shift_bytes * 1e-9) / (t_shift.median_us * 1e-6);
    const double bw_ring  = (ring_bytes * 1e-9) / (t_ring.median_us * 1e-6);
    const double pf2k_b   = (2.0 * 2048.0 * kC + 5.0 * kC) * sizeof(__nv_bfloat16);
    const double pf8k_b   = (2.0 * T_big * kC + 5.0 * kC) * sizeof(__nv_bfloat16);
    const double bw_pf2k  = (pf2k_b * 1e-9) / (t_pf2k.median_us * 1e-6);
    const double bw_pf8k  = (pf8k_b * 1e-9) / (t_pf8k.median_us * 1e-6);

    std::printf("  [Perf] Decode Shift-Naive (3-slot) | med=%6.2f us | min=%6.2f us | effBW=%6.2f GB/s\n",
                t_shift.median_us, t_shift.min_us, bw_shift);
    std::printf("  [Perf] Decode Ring-Fused  (4-slot) | med=%6.2f us | min=%6.2f us | effBW=%6.2f GB/s | %.2fx vs shift\n",
                t_ring.median_us, t_ring.min_us, bw_ring, t_shift.median_us / t_ring.median_us);
    std::printf("  [Perf] Prefill Conv1D+SiLU T=2048  | med=%6.2f us | min=%6.2f us | BW=%6.2f GB/s | MBU=%5.1f%% D2D | %.2f Mtok/s\n",
                t_pf2k.median_us, t_pf2k.min_us, bw_pf2k, (bw_pf2k / qwen4::hw::kBwD2dMeasuredGbs) * 100.0,
                2048.0 / t_pf2k.median_us);
    std::printf("  [Perf] Prefill Conv1D+SiLU T=8192  | med=%6.2f us | min=%6.2f us | BW=%6.2f GB/s | MBU=%5.1f%% D2D | %.2f Mtok/s\n",
                t_pf8k.median_us, t_pf8k.min_us, bw_pf8k, (bw_pf8k / qwen4::hw::kBwD2dMeasuredGbs) * 100.0,
                static_cast<double>(T_big) / t_pf8k.median_us);

    CUDA_CHECK(cudaFree(d_shift3));
    CUDA_CHECK(cudaFree(d_ring));
    CUDA_CHECK(cudaFree(d_y));
    CUDA_CHECK(cudaFree(d_bias));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_x));
    return ok;
}

// =============================================================================
// Benchmark 3.3: GDN Prefill Chunkwise Parallel (BT = 64 WY + sm_120a MMA)
// =============================================================================
bool run_bench_3_3_prefill(const L2Flusher& flusher, cudaStream_t stream) {
    std::printf("\n========================================================================================================\n");
    std::printf("[3.3] GDN Prefill — Chunkwise Parallel (BT=64 WY + sm_120a mma.sync) vs Serial Recurrent (H_k=%d, H_v=%d, D=%d)\n",
                kHk, kHv, kD);
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    const int T_tail = 135;   // Non-multiple of 64 + non-zero initial_state check
    const int T_2k   = 2048;  // Full FP64 CPU accuracy referee
    const int T_8k   = 8192;  // Full Qwen4 Prefill performance target

    std::mt19937 rng(3301u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_g(-0.35f, -0.02f);
    std::uniform_real_distribution<float> dist_beta(0.05f, 0.85f);
    std::uniform_real_distribution<float> dist_s(-0.2f, 0.2f);

    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(T_8k) * kHk * kD);
    std::vector<__nv_bfloat16> h_k(static_cast<std::size_t>(T_8k) * kHk * kD);
    std::vector<__nv_bfloat16> h_v(static_cast<std::size_t>(T_8k) * kHv * kD);
    std::vector<float> h_g(static_cast<std::size_t>(T_8k) * kHv);
    std::vector<float> h_beta(static_cast<std::size_t>(T_8k) * kHv);
    std::vector<float> h_init_state(static_cast<std::size_t>(kHv) * kD * kD);

    for (auto& x : h_q) x = __float2bfloat16(dist(rng));
    for (auto& x : h_k) x = __float2bfloat16(dist(rng));
    for (auto& x : h_v) x = __float2bfloat16(dist(rng));
    for (auto& x : h_g) x = dist_g(rng);
    for (auto& x : h_beta) x = dist_beta(rng);
    for (auto& x : h_init_state) x = dist_s(rng);

    const std::size_t qk_bytes = h_q.size() * sizeof(__nv_bfloat16);
    const std::size_t vo_bytes = h_v.size() * sizeof(__nv_bfloat16);
    const std::size_t gb_bytes = h_g.size() * sizeof(float);
    const std::size_t st_bytes = h_init_state.size() * sizeof(float);
    const std::size_t ws_bytes = qwen4::seq::gdn_prefill_chunkwise_workspace_bytes(T_8k, kHk, kHv);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_out_chunk = nullptr, *d_out_rec = nullptr;
    float *d_g = nullptr, *d_beta = nullptr;
    float *d_s_init = nullptr, *d_s_chunk = nullptr, *d_s_rec = nullptr;
    void* d_ws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_k, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_chunk, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_rec, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_g, gb_bytes));
    CUDA_CHECK(cudaMalloc(&d_beta, gb_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_init, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_chunk, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_rec, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), vo_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), gb_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), gb_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_init, h_init_state.data(), st_bytes, cudaMemcpyHostToDevice));

    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));
    bool ok            = true;

    // Helper: check accuracy against CPU FP64 reference at sequence length T_len
    auto verify_vs_cpu_fp64 = [&](int T_len, bool use_init_state, const char* tag) -> bool {
        std::vector<double> g_d(static_cast<std::size_t>(T_len) * kHv);
        std::vector<double> b_d(static_cast<std::size_t>(T_len) * kHv);
        for (std::size_t i = 0; i < g_d.size(); ++i) {
            g_d[i] = static_cast<double>(h_g[i]);
            b_d[i] = static_cast<double>(h_beta[i]);
        }
        std::vector<double> ref_out, ref_state;
        cpu_gdn_reference(h_q, h_k, h_v, g_d, b_d, use_init_state ? &h_init_state : nullptr,
                          ref_out, ref_state, T_len, kHk, kHv, scale, qwen4::seq::kGdnL2NormEps);

        // Poison workspace & outputs to prove zero stale-memory dependence
        const std::size_t cur_vo_bytes = static_cast<std::size_t>(T_len) * kHv * kD * sizeof(__nv_bfloat16);
        const std::size_t cur_ws_bytes = qwen4::seq::gdn_prefill_chunkwise_workspace_bytes(T_len, kHk, kHv);
        CUDA_CHECK(cudaMemset(d_ws, 0xFF, cur_ws_bytes));
        CUDA_CHECK(cudaMemset(d_out_chunk, 0xFF, cur_vo_bytes));
        CUDA_CHECK(cudaMemset(d_s_chunk, 0xFF, st_bytes));

        qwen4::seq::gdn_prefill_chunkwise(
            d_q, d_k, d_v, d_g, d_beta,
            use_init_state ? d_s_init : nullptr, d_s_chunk, d_out_chunk, d_ws,
            T_len, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_out(static_cast<std::size_t>(T_len) * kHv * kD);
        std::vector<float> got_state(h_init_state.size());
        CUDA_CHECK(cudaMemcpy(got_out.data(), d_out_chunk, cur_vo_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_state.data(), d_s_chunk, st_bytes, cudaMemcpyDeviceToHost));

        const auto acc_o = qwen4::judge::check_bf16_accuracy(got_out, ref_out, 0.9995, 0.025, 0.025);
        const auto acc_s = check_f32_accuracy(got_state, ref_state, 0.9995, 0.025, 0.025);
        std::printf("  [Acc] %-28s | Out: %-4s (max=%.5f, cos=%.7f) | State: %-4s (max=%.5f, cos=%.7f)\n",
                    tag,
                    acc_o.pass ? "PASS" : "FAIL", acc_o.max_abs_err, acc_o.cosine_similarity,
                    acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
        return acc_o.pass && acc_s.pass;
    };

    ok &= verify_vs_cpu_fp64(T_tail, true, "Chunk64 T=135 (tail+initS)");
    ok &= verify_vs_cpu_fp64(T_2k, false, "Chunk64 T=2048 vs CPU FP64");

    // Cross-check T = 8192 Chunkwise vs GPU FP32 Recurrent Baseline
    {
        CUDA_CHECK(cudaMemset(d_ws, 0xFF, ws_bytes));
        qwen4::seq::gdn_prefill_recurrent_naive(
            d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_rec, d_out_rec,
            T_8k, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
        qwen4::seq::gdn_prefill_chunkwise(
            d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_chunk, d_out_chunk, d_ws,
            T_8k, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> got_c(static_cast<std::size_t>(T_8k) * kHv * kD);
        std::vector<__nv_bfloat16> got_r(static_cast<std::size_t>(T_8k) * kHv * kD);
        std::vector<float> st_c(h_init_state.size()), st_r(h_init_state.size());
        CUDA_CHECK(cudaMemcpy(got_c.data(), d_out_chunk, vo_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_r.data(), d_out_rec, vo_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_c.data(), d_s_chunk, st_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(st_r.data(), d_s_rec, st_bytes, cudaMemcpyDeviceToHost));

        std::vector<double> ref_o_d(got_r.size()), ref_s_d(st_r.size());
        for (std::size_t i = 0; i < got_r.size(); ++i) ref_o_d[i] = static_cast<double>(__bfloat162float(got_r[i]));
        for (std::size_t i = 0; i < st_r.size(); ++i) ref_s_d[i] = static_cast<double>(st_r[i]);

        const auto acc_o = qwen4::judge::check_bf16_accuracy(got_c, ref_o_d, 0.9995, 0.025, 0.025);
        const auto acc_s = check_f32_accuracy(st_c, ref_s_d, 0.9995, 0.025, 0.025);
        std::printf("  [Acc] %-28s | Out: %-4s (max=%.5f, cos=%.7f) | State: %-4s (max=%.5f, cos=%.7f)\n",
                    "Chunk64 T=8192 vs GPU Rec",
                    acc_o.pass ? "PASS" : "FAIL", acc_o.max_abs_err, acc_o.cosine_similarity,
                    acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
        ok &= (acc_o.pass && acc_s.pass);
    }

    // Cold L2 CUDA Graph benchmarks at T = 2048 and T = 8192
    auto bench_seq = [&](int T_len, int rec_iters, int chk_iters) {
        auto t_rec = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::gdn_prefill_recurrent_naive(
                d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_rec, d_out_rec,
                T_len, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
        }, flusher, stream, 2, rec_iters);

        auto t_chk = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::gdn_prefill_chunkwise(
                d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_chunk, d_out_chunk, d_ws,
                T_len, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
        }, flusher, stream, 4, chk_iters);

        const double rec_ms   = t_rec.median_us * 1e-3;
        const double chk_ms   = t_chk.median_us * 1e-3;
        const double rec_mtok = static_cast<double>(T_len) / t_rec.median_us;
        const double chk_mtok = static_cast<double>(T_len) / t_chk.median_us;
        std::printf("  [Perf T=%4d] Recurrent-Naive : med=%7.3f ms (min=%7.3f ms) | %5.3f Mtok/s\n",
                    T_len, rec_ms, t_rec.min_us * 1e-3, rec_mtok);
        std::printf("  [Perf T=%4d] Chunk64-WY-MMA  : med=%7.3f ms (min=%7.3f ms) | %5.3f Mtok/s | Speedup=%.2fx\n",
                    T_len, chk_ms, t_chk.min_us * 1e-3, chk_mtok, rec_ms / chk_ms);
    };

    std::printf("  Workspace (T=8192): %.2f MiB (zero dynamic alloc inside launch)\n",
                static_cast<double>(ws_bytes) / (1024.0 * 1024.0));
    bench_seq(T_2k, 10, 30);
    bench_seq(T_8k, 6, 20);
    std::printf("  -> Targets (HANDOFF.md T=8192): FLA 3.49 ms (2.35 Mtok/s) | Infernix 1.563 ms (5.24 Mtok/s)\n");

    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_s_rec));
    CUDA_CHECK(cudaFree(d_s_chunk));
    CUDA_CHECK(cudaFree(d_s_init));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_out_rec));
    CUDA_CHECK(cudaFree(d_out_chunk));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_q));
    return ok;
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== qwen4-sm120 Iron Judge: Stage 3 Milestone A — Gated DeltaNet (3.1 ~ 3.3) ===\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | L2: %.1f MiB | SMEM/SM: %.1f KiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                static_cast<double>(prop.sharedMemPerMultiprocessor) / 1024.0);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    L2Flusher flusher(96ULL * 1024ULL * 1024ULL);

    bool all_pass = true;
    all_pass &= run_bench_3_1_decode(flusher, stream);
    all_pass &= run_bench_3_2_conv1d(flusher, stream);
    all_pass &= run_bench_3_3_prefill(flusher, stream);

    std::printf("\n========================================================================================================\n");
    std::printf("Milestone A (GDN 3.1 ~ 3.3) Overall Accuracy Gate: %s\n", all_pass ? "PASS" : "FAIL");
    std::printf("========================================================================================================\n");

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_pass ? 0 : 2;
}
