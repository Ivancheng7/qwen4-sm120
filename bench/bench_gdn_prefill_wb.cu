#include "gdn_prefill_wb.cuh"
#include "judge.cuh"
#include "qwen4_sm120/common.cuh"
#include "qwen4_sm120/sequence.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

using qwen4::judge::AccuracyReport;
using qwen4::judge::L2Flusher;
using qwen4::judge::TimingStats;
using qwen4::seq::GdnWbPrecision;

constexpr int kHk = qwen4::seq::kGdnNumKeyHeads;    // 16
constexpr int kHv = qwen4::seq::kGdnNumValueHeads;  // 32
constexpr int kD  = qwen4::seq::kGdnKeyHeadDim;     // 128

AccuracyReport check_f32_accuracy(
    const std::vector<float>& got,
    const std::vector<double>& ref,
    double min_cosine = 0.99999,
    double rel_tol = 0.015,
    double abs_floor = 0.015) {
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

// Exact FP64 sequential GDN reference (Qwen4 asymmetric GVA: H_k=16, H_v=32, D=128)
void cpu_gdn_reference(
    const std::vector<__nv_bfloat16>& h_q,
    const std::vector<__nv_bfloat16>& h_k,
    const std::vector<__nv_bfloat16>& h_v,
    const std::vector<float>& h_g,
    const std::vector<float>& h_beta,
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
            const int hk        = hv / group;
            const double* q_ptr = qn.data() + static_cast<std::size_t>(hk) * kD;
            const double* k_ptr = kn.data() + static_cast<std::size_t>(hk) * kD;
            const double alpha  = std::exp(static_cast<double>(h_g[static_cast<std::size_t>(t) * H_v + hv]));
            const double beta_v = static_cast<double>(h_beta[static_cast<std::size_t>(t) * H_v + hv]);
            double* s_head      = state_ref.data() + static_cast<std::size_t>(hv) * kD * kD;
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

const char* prec_name(GdnWbPrecision p) {
    switch (p) {
        case GdnWbPrecision::Fp16CarryTf32: return "WB-F16Carry-TF32";
        case GdnWbPrecision::Fp32AccTf32: return "WB-F32Acc-TF32";
        case GdnWbPrecision::Fp32AccExactCtrl: return "WB-F32Acc-ExactF32";
    }
    return "unknown";
}

}  // namespace

int main() {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("========================================================================================================\n");
    std::printf("qwen4-sm120 White-Box Breakthrough Judge: GDN Prefill (gdn_prefill_wb, Zero-cuBLAS, Zero-Workspace)\n");
    std::printf("Device: %s | CC %d.%d | SMs: %d | L2: %.1f MiB | SMEM/SM: %.1f KiB\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                static_cast<double>(prop.sharedMemPerMultiprocessor) / 1024.0);
    std::printf("Geometry: H_k=%d, H_v=%d, D=%d | Targets (T=8192): Baseline 3.546 ms | Infernix 1.563 ms\n",
                kHk, kHv, kD);
    std::printf("========================================================================================================\n");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    L2Flusher flusher(96ULL * 1024ULL * 1024ULL);

    const int T_8k = 8192;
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
    const std::size_t base_ws_bytes = qwen4::seq::gdn_prefill_chunkwise_workspace_bytes(T_8k, kHk, kHv);

    __nv_bfloat16 *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    __nv_bfloat16 *d_out_wb = nullptr, *d_out_base = nullptr, *d_out_rec = nullptr;
    float *d_g = nullptr, *d_beta = nullptr;
    float *d_s_init = nullptr, *d_s_wb = nullptr, *d_s_base = nullptr, *d_s_rec = nullptr;
    void* d_base_ws = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_k, qk_bytes));
    CUDA_CHECK(cudaMalloc(&d_v, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_wb, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_base, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_out_rec, vo_bytes));
    CUDA_CHECK(cudaMalloc(&d_g, gb_bytes));
    CUDA_CHECK(cudaMalloc(&d_beta, gb_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_init, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_wb, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_base, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_s_rec, st_bytes));
    CUDA_CHECK(cudaMalloc(&d_base_ws, base_ws_bytes));

    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), qk_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_v, h_v.data(), vo_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), gb_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_beta, h_beta.data(), gb_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_s_init, h_init_state.data(), st_bytes, cudaMemcpyHostToDevice));

    const double scale = 1.0 / std::sqrt(static_cast<double>(kD));

    // Precompute exact CPU FP64 references for non-chunk-multiple edge cases (T=300, T=1000) & T=2048
    struct CpuRefCase {
        int T;
        bool use_init_state;
        const char* tag;
        std::vector<double> out_ref;
        std::vector<double> state_ref;
    };
    std::vector<CpuRefCase> cpu_cases = {
        {1, true, "T=1    (single+initS) vs FP64", {}, {}},
        {17, true, "T=17   (1chk+1+initS) vs FP64", {}, {}},
        {300, true, "T=300  (tail+initS)   vs FP64", {}, {}},
        {1000, true, "T=1000 (tail+initS)   vs FP64", {}, {}},
        {2048, false, "T=2048 (full)         vs FP64", {}, {}},
    };
    for (auto& c : cpu_cases) {
        cpu_gdn_reference(h_q, h_k, h_v, h_g, h_beta, c.use_init_state ? &h_init_state : nullptr,
                          c.out_ref, c.state_ref, c.T, kHk, kHv, scale, qwen4::seq::kGdnL2NormEps);
    }

    // Precompute GPU FP32 exact sequential recurrent reference for T=8192
    qwen4::seq::gdn_prefill_recurrent_naive(
        d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_rec, d_out_rec,
        T_8k, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_rec_o8k(static_cast<std::size_t>(T_8k) * kHv * kD);
    std::vector<float> h_rec_s8k(h_init_state.size());
    CUDA_CHECK(cudaMemcpy(h_rec_o8k.data(), d_out_rec, vo_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rec_s8k.data(), d_s_rec, st_bytes, cudaMemcpyDeviceToHost));
    std::vector<double> ref_o8k(h_rec_o8k.size()), ref_s8k(h_rec_s8k.size());
    for (std::size_t i = 0; i < h_rec_o8k.size(); ++i) ref_o8k[i] = static_cast<double>(__bfloat162float(h_rec_o8k[i]));
    for (std::size_t i = 0; i < h_rec_s8k.size(); ++i) ref_s8k[i] = static_cast<double>(h_rec_s8k[i]);

    // -------------------------------------------------------------------------
    // Accuracy Gate (Strict cosine >= 0.99999 on O and S across ALL shapes!)
    // -------------------------------------------------------------------------
    std::printf("\n[Accuracy Gate] Strict cosine >= 0.99999 on O (BF16) and S (FP32):\n");
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    const GdnWbPrecision modes[] = {
        GdnWbPrecision::Fp16CarryTf32,
        GdnWbPrecision::Fp32AccTf32,
        GdnWbPrecision::Fp32AccExactCtrl,
    };

    bool default_pass = true;
    for (GdnWbPrecision mode : modes) {
        bool mode_ok = true;
        std::printf("  Mode: %s (workspace = %zu bytes)\n",
                    prec_name(mode), qwen4::seq::gdn_prefill_wb_workspace_bytes(T_8k, kHk, kHv));
        for (const auto& c : cpu_cases) {
            const std::size_t cur_vo_bytes = static_cast<std::size_t>(c.T) * kHv * kD * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMemset(d_out_wb, 0xFF, cur_vo_bytes));
            CUDA_CHECK(cudaMemset(d_s_wb, 0xFF, st_bytes));
            qwen4::seq::gdn_prefill_wb_ex(
                d_q, d_k, d_v, d_g, d_beta,
                c.use_init_state ? d_s_init : nullptr, d_s_wb, d_out_wb,
                c.T, kHk, kHv, mode, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> got_o(static_cast<std::size_t>(c.T) * kHv * kD);
            std::vector<float> got_s(h_init_state.size());
            CUDA_CHECK(cudaMemcpy(got_o.data(), d_out_wb, cur_vo_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_s_wb, st_bytes, cudaMemcpyDeviceToHost));

            const auto acc_o = qwen4::judge::check_bf16_accuracy(got_o, c.out_ref, 0.99999, 0.015, 0.015);
            const auto acc_s = check_f32_accuracy(got_s, c.state_ref, 0.99999, 0.015, 0.015);
            std::printf("    %-30s | Out: %-4s (max=%.6f, cos=%.7f) | State: %-4s (max=%.6f, cos=%.7f)\n",
                        c.tag,
                        acc_o.pass ? "PASS" : "FAIL", acc_o.max_abs_err, acc_o.cosine_similarity,
                        acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
            mode_ok &= (acc_o.pass && acc_s.pass);
        }

        // T=8192 vs GPU FP32 exact recurrent
        {
            CUDA_CHECK(cudaMemset(d_out_wb, 0xFF, vo_bytes));
            CUDA_CHECK(cudaMemset(d_s_wb, 0xFF, st_bytes));
            qwen4::seq::gdn_prefill_wb_ex(
                d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_wb, d_out_wb,
                T_8k, kHk, kHv, mode, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<__nv_bfloat16> got_o(static_cast<std::size_t>(T_8k) * kHv * kD);
            std::vector<float> got_s(h_init_state.size());
            CUDA_CHECK(cudaMemcpy(got_o.data(), d_out_wb, vo_bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_s_wb, st_bytes, cudaMemcpyDeviceToHost));

            const auto acc_o = qwen4::judge::check_bf16_accuracy(got_o, ref_o8k, 0.99999, 0.015, 0.015);
            const auto acc_s = check_f32_accuracy(got_s, ref_s8k, 0.99999, 0.015, 0.015);
            std::printf("    %-30s | Out: %-4s (max=%.6f, cos=%.7f) | State: %-4s (max=%.6f, cos=%.7f)\n",
                        "T=8192 (full)       vs GPU Rec",
                        acc_o.pass ? "PASS" : "FAIL", acc_o.max_abs_err, acc_o.cosine_similarity,
                        acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
            mode_ok &= (acc_o.pass && acc_s.pass);
        }

        // In-place state alias test (initial_state == final_state) on T=300
        {
            CUDA_CHECK(cudaMemcpy(d_s_wb, h_init_state.data(), st_bytes, cudaMemcpyHostToDevice));
            qwen4::seq::gdn_prefill_wb_ex(
                d_q, d_k, d_v, d_g, d_beta, d_s_wb, d_s_wb, d_out_wb,
                300, kHk, kHv, mode, 0.0f, qwen4::seq::kGdnL2NormEps, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got_s(h_init_state.size());
            CUDA_CHECK(cudaMemcpy(got_s.data(), d_s_wb, st_bytes, cudaMemcpyDeviceToHost));
            const auto acc_s = check_f32_accuracy(got_s, cpu_cases[2].state_ref, 0.99999, 0.015, 0.015);
            std::printf("    %-30s | State (in-place): %-4s (max=%.6f, cos=%.7f)\n",
                        "T=300  (in-place S) vs FP64",
                        acc_s.pass ? "PASS" : "FAIL", acc_s.max_abs_err, acc_s.cosine_similarity);
            mode_ok &= acc_s.pass;
        }

        if (mode == GdnWbPrecision::Fp16CarryTf32) default_pass = mode_ok;
    }

    // -------------------------------------------------------------------------
    // Cold-L2 CUDA Graph Performance Benchmark (2K & 8K)
    // -------------------------------------------------------------------------
    std::printf("\n[Cold-L2 CUDA Graph Benchmark] 96 MiB L2 Flush | Direct Baseline vs Breakthrough Comparison\n");
    std::printf("--------------------------------------------------------------------------------------------------------\n");

    auto bench_seq = [&](int T_len, int iters) {
        auto t_base = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
            qwen4::seq::gdn_prefill_chunkwise(
                d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_base, d_out_base, d_base_ws,
                T_len, kHk, kHv, 0.0f, qwen4::seq::kGdnL2NormEps, s);
        }, flusher, stream, 6, iters);

        const double base_ms = t_base.median_us * 1e-3;
        std::printf("  [T=%4d] 3.3 Baseline (BT=64, 129MB WS) : med=%7.3f ms (min=%7.3f ms) | %5.3f Mtok/s | 1.00x\n",
                    T_len, base_ms, t_base.min_us * 1e-3, static_cast<double>(T_len) / t_base.median_us);

        for (GdnWbPrecision mode : modes) {
            auto t_wb = qwen4::judge::measure_cold_l2_graph([&](cudaStream_t s) {
                qwen4::seq::gdn_prefill_wb_ex(
                    d_q, d_k, d_v, d_g, d_beta, nullptr, d_s_wb, d_out_wb,
                    T_len, kHk, kHv, mode, 0.0f, qwen4::seq::kGdnL2NormEps, s);
            }, flusher, stream, 8, iters);

            const double wb_ms = t_wb.median_us * 1e-3;
            const double mtok  = static_cast<double>(T_len) / t_wb.median_us;
            std::printf("  [T=%4d] %-30s : med=%7.3f ms (min=%7.3f ms) | %5.3f Mtok/s | %.2fx vs 3.3\n",
                        T_len, prec_name(mode), wb_ms, t_wb.min_us * 1e-3, mtok, base_ms / wb_ms);
        }
    };

    bench_seq(2048, 40);
    std::printf("\n");
    bench_seq(8192, 30);
    std::printf("\n  Reference Ceiling (RTX 5060 Ti, T=8192): FLA 3.49 ms | Infernix comp 1.563 ms | Infernix fp16acc 1.096 ms\n");
    std::printf("========================================================================================================\n");
    std::printf("Default gdn_prefill_wb Accuracy Gate (cos >= 0.99999): %s\n", default_pass ? "PASS" : "FAIL");
    std::printf("========================================================================================================\n");

    CUDA_CHECK(cudaFree(d_base_ws));
    CUDA_CHECK(cudaFree(d_s_rec));
    CUDA_CHECK(cudaFree(d_s_base));
    CUDA_CHECK(cudaFree(d_s_wb));
    CUDA_CHECK(cudaFree(d_s_init));
    CUDA_CHECK(cudaFree(d_beta));
    CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_out_rec));
    CUDA_CHECK(cudaFree(d_out_base));
    CUDA_CHECK(cudaFree(d_out_wb));
    CUDA_CHECK(cudaFree(d_v));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return default_pass ? 0 : 2;
}
