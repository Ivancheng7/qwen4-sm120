// =============================================================================
// bench_q4sm120_e8p_v2.cu — Zero-cuBLAS RTX 5060 Ti Verification & Cold-L2 Bench
// for .q4sm120 v2 2 KB SMEM E8P Spherical Lattice (2.125 bpw) + WHT-64
//
// Gates Verified:
//   Gate 1: Bit-exact Python <-> CUDA E8P_G64 dequant on real Qwen4 blk.40 weights
//   Gate 2: Single-matrix E8P_G64 Decode GEMV (512x2048 & 2048x512) vs CPU FP64
//   Gate 3: Fused 2-Launch 8-Expert MoE Decode vs CPU FP64 + Cold-L2 (96 MiB)
//           ABBA CUDA Graph Timing: E8P_G64 (2.125 bpw) vs HQ2_G32 (2.500 bpw)
//   Gate 4: Zero-cuBLAS mma.sync.m16n8k16 Tensor Core Prefill (M=17, 64, 512)
// =============================================================================

#include "q4sm120_e8p_v2.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace qwen4::e8p_v2;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t err__ = (call);                                                               \
        if (err__ != cudaSuccess) {                                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                         \
                    cudaGetErrorString(err__));                                                   \
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

namespace {

// CPU exact reference E4M3FN byte -> float
float cpu_ue4m3_to_float(uint8_t b) {
    int exp = (b >> 3) & 0xF;
    int man = b & 0x7;
    if (exp == 0) return std::ldexp(static_cast<float>(man), -9);
    return std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

// CPU exact orthonormal WHT-64 along K
void cpu_wht64(const std::vector<float>& in, std::vector<float>& out, int M, int K) {
    out = in;
    for (int m = 0; m < M; ++m) {
        for (int b = 0; b < K; b += 64) {
            float* v = &out[static_cast<size_t>(m) * K + b];
            for (int len = 1; len < 64; len <<= 1) {
                for (int i = 0; i < 64; i += (len << 1)) {
                    for (int j = 0; j < len; ++j) {
                        float a = v[i + j];
                        float c = v[i + j + len];
                        v[i + j]       = a + c;
                        v[i + j + len] = a - c;
                    }
                }
            }
            for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
        }
    }
}

// CPU FP64 exact E8P_G64 dequantization
void cpu_dequant_e8p_g64(
    const uint16_t* data,
    const uint8_t* scales,
    float tscale,
    std::vector<double>& out,
    int rows,
    int K) {
    out.resize(static_cast<size_t>(rows) * K);
    const double comb = static_cast<double>(tscale) / 127.0;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < K / 64; ++b) {
            double s = static_cast<double>(cpu_ue4m3_to_float(scales[static_cast<size_t>(r) * (K / 64) + b])) * comb;
            for (int v = 0; v < 8; ++v) {
                uint16_t code = data[static_cast<size_t>(r) * (K / 8) + b * 8 + v];
                uint8_t idx = code & 0xFFu;
                uint8_t sm  = code >> 8;
                uint2 mag = kE8pV2CodebookHost[idx];
                for (int j = 0; j < 8; ++j) {
                    uint32_t word = (j < 4) ? mag.x : mag.y;
                    int val = static_cast<int>((word >> ((j & 3) * 8)) & 0xFFu);
                    if (sm & (1u << j)) val = -val;
                    out[static_cast<size_t>(r) * K + b * 64 + v * 8 + j] = static_cast<double>(val) * s;
                }
            }
        }
    }
}

struct ErrStats {
    double cos_sim;
    double max_abs;
};

ErrStats compare_fp64(const std::vector<double>& ref, const std::vector<float>& got) {
    double dot = 0.0, nr = 0.0, ng = 0.0, mx = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i];
        double g = static_cast<double>(got[i]);
        dot += r * g;
        nr  += r * r;
        ng  += g * g;
        mx = std::max(mx, std::abs(r - g));
    }
    double c = (nr > 0.0 && ng > 0.0) ? (dot / std::sqrt(nr * ng)) : 1.0;
    return {c, mx};
}

__global__ void l2_flush_kernel(uint4* buf, size_t n_u4, uint32_t seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_u4) {
        buf[idx] = make_uint4(seed + static_cast<uint32_t>(idx), seed ^ 0x55AAu, seed, idx);
    }
}

void flush_l2(uint4* d_flush, size_t n_u4, uint32_t iter, cudaStream_t stream) {
    int blocks = static_cast<int>((n_u4 + 255) / 256);
    l2_flush_kernel<<<blocks, 256, 0, stream>>>(d_flush, n_u4, iter * 1337u);
}

float median_vec(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    const char* fixture_path = "/tmp/e8p_v2_real_fixture.bin";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) fixture_path = argv[++i];
    }

    int E_fix = 8, H = 2048, Im = 512, top_k = 8;
    float gate_ts = 1.0f, up_ts = 1.0f, down_ts = 1.0f;

    std::vector<uint16_t> h_e8_gate_d, h_e8_up_d, h_e8_down_d;
    std::vector<uint8_t>  h_e8_gate_s, h_e8_up_s, h_e8_down_s;
    std::vector<uint8_t>  h_hq_gate_d, h_hq_up_d, h_hq_down_d;
    std::vector<uint16_t> h_hq_gate_s, h_hq_up_s, h_hq_down_s;
    std::vector<float>    h_py_deq_gate0;
    bool loaded_real = false;

    FILE* fp = std::fopen(fixture_path, "rb");
    if (fp) {
        char magic[8];
        uint32_t e_u, h_u, im_u;
        float ts3[3];
        if (std::fread(magic, 1, 8, fp) == 8 && std::memcmp(magic, "E8PV2FX\0", 8) == 0 &&
            std::fread(&e_u, 4, 1, fp) == 1 && std::fread(&h_u, 4, 1, fp) == 1 &&
            std::fread(&im_u, 4, 1, fp) == 1 && std::fread(ts3, 4, 3, fp) == 3) {
            E_fix = static_cast<int>(e_u);
            H = static_cast<int>(h_u);
            Im = static_cast<int>(im_u);
            gate_ts = ts3[0]; up_ts = ts3[1]; down_ts = ts3[2];

            h_e8_gate_d.resize(static_cast<size_t>(E_fix) * Im * (H / 8));
            h_e8_gate_s.resize(static_cast<size_t>(E_fix) * Im * (H / 64));
            h_e8_up_d.resize(static_cast<size_t>(E_fix) * Im * (H / 8));
            h_e8_up_s.resize(static_cast<size_t>(E_fix) * Im * (H / 64));
            h_e8_down_d.resize(static_cast<size_t>(E_fix) * H * (Im / 8));
            h_e8_down_s.resize(static_cast<size_t>(E_fix) * H * (Im / 64));

            h_hq_gate_d.resize(static_cast<size_t>(E_fix) * Im * (H / 4));
            h_hq_gate_s.resize(static_cast<size_t>(E_fix) * Im * (H / 32));
            h_hq_up_d.resize(static_cast<size_t>(E_fix) * Im * (H / 4));
            h_hq_up_s.resize(static_cast<size_t>(E_fix) * Im * (H / 32));
            h_hq_down_d.resize(static_cast<size_t>(E_fix) * H * (Im / 4));
            h_hq_down_s.resize(static_cast<size_t>(E_fix) * H * (Im / 32));

            h_py_deq_gate0.resize(static_cast<size_t>(Im) * H);

            size_t ok = 0;
            ok += (std::fread(h_e8_gate_d.data(), 2, h_e8_gate_d.size(), fp) == h_e8_gate_d.size());
            ok += (std::fread(h_e8_gate_s.data(), 1, h_e8_gate_s.size(), fp) == h_e8_gate_s.size());
            ok += (std::fread(h_e8_up_d.data(),   2, h_e8_up_d.size(),   fp) == h_e8_up_d.size());
            ok += (std::fread(h_e8_up_s.data(),   1, h_e8_up_s.size(),   fp) == h_e8_up_s.size());
            ok += (std::fread(h_e8_down_d.data(), 2, h_e8_down_d.size(), fp) == h_e8_down_d.size());
            ok += (std::fread(h_e8_down_s.data(), 1, h_e8_down_s.size(), fp) == h_e8_down_s.size());

            ok += (std::fread(h_hq_gate_d.data(), 1, h_hq_gate_d.size(), fp) == h_hq_gate_d.size());
            ok += (std::fread(h_hq_gate_s.data(), 2, h_hq_gate_s.size(), fp) == h_hq_gate_s.size());
            ok += (std::fread(h_hq_up_d.data(),   1, h_hq_up_d.size(),   fp) == h_hq_up_d.size());
            ok += (std::fread(h_hq_up_s.data(),   2, h_hq_up_s.size(),   fp) == h_hq_up_s.size());
            ok += (std::fread(h_hq_down_d.data(), 1, h_hq_down_d.size(), fp) == h_hq_down_d.size());
            ok += (std::fread(h_hq_down_s.data(), 2, h_hq_down_s.size(), fp) == h_hq_down_s.size());
            ok += (std::fread(h_py_deq_gate0.data(), 4, h_py_deq_gate0.size(), fp) == h_py_deq_gate0.size());
            loaded_real = (ok == 13);
        }
        std::fclose(fp);
    }

    if (!loaded_real) {
        fprintf(stderr, "FATAL: Real fixture %s missing/invalid; run scripts/pack_q4sm120_v2_proto.py first.\n", fixture_path);
        return 1;
    }
    printf("=== bench_q4sm120_e8p_v2 (REAL Qwen4 blk.40 weights, E=%d H=%d Im=%d top_k=%d) ===\n", E_fix, H, Im, top_k);

    // Allocate device buffers
    uint16_t *d_e8_gd, *d_e8_ud, *d_e8_dd;
    uint8_t  *d_e8_gs, *d_e8_us, *d_e8_ds;
    uint8_t  *d_hq_gd, *d_hq_ud, *d_hq_dd;
    uint16_t *d_hq_gs, *d_hq_us, *d_hq_ds;

    CUDA_CHECK(cudaMalloc(&d_e8_gd, h_e8_gate_d.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_e8_gs, h_e8_gate_s.size()));
    CUDA_CHECK(cudaMalloc(&d_e8_ud, h_e8_up_d.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_e8_us, h_e8_up_s.size()));
    CUDA_CHECK(cudaMalloc(&d_e8_dd, h_e8_down_d.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_e8_ds, h_e8_down_s.size()));

    CUDA_CHECK(cudaMalloc(&d_hq_gd, h_hq_gate_d.size()));
    CUDA_CHECK(cudaMalloc(&d_hq_gs, h_hq_gate_s.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_hq_ud, h_hq_up_d.size()));
    CUDA_CHECK(cudaMalloc(&d_hq_us, h_hq_up_s.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_hq_dd, h_hq_down_d.size()));
    CUDA_CHECK(cudaMalloc(&d_hq_ds, h_hq_down_s.size() * 2));

    CUDA_CHECK(cudaMemcpy(d_e8_gd, h_e8_gate_d.data(), h_e8_gate_d.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e8_gs, h_e8_gate_s.data(), h_e8_gate_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e8_ud, h_e8_up_d.data(),   h_e8_up_d.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e8_us, h_e8_up_s.data(),   h_e8_up_s.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e8_dd, h_e8_down_d.data(), h_e8_down_d.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_e8_ds, h_e8_down_s.data(), h_e8_down_s.size(), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_hq_gd, h_hq_gate_d.data(), h_hq_gate_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hq_gs, h_hq_gate_s.data(), h_hq_gate_s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hq_ud, h_hq_up_d.data(),   h_hq_up_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hq_us, h_hq_up_s.data(),   h_hq_up_s.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hq_dd, h_hq_down_d.data(), h_hq_down_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hq_ds, h_hq_down_s.data(), h_hq_down_s.size() * 2, cudaMemcpyHostToDevice));

    bool all_pass = true;

    // -------------------------------------------------------------------------
    // Gate 1: Bit-Exact Python <-> CUDA E8P_G64 Dequant Verification
    // -------------------------------------------------------------------------
    {
        float* d_deq = nullptr;
        CUDA_CHECK(cudaMalloc(&d_deq, static_cast<size_t>(Im) * H * sizeof(float)));
        dequant_e8p_g64_to_f32(d_e8_gd, d_e8_gs, gate_ts, d_deq, Im, H);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_deq(static_cast<size_t>(Im) * H);
        CUDA_CHECK(cudaMemcpy(h_deq.data(), d_deq, h_deq.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_deq));

        std::vector<double> ref_py(h_py_deq_gate0.begin(), h_py_deq_gate0.end());
        std::vector<double> ref_cpu;
        cpu_dequant_e8p_g64(h_e8_gate_d.data(), h_e8_gate_s.data(), gate_ts, ref_cpu, Im, H);
        auto st_py  = compare_fp64(ref_py, h_deq);
        auto st_cpu = compare_fp64(ref_cpu, h_deq);
        bool ok = (st_py.max_abs < 1e-6 && st_cpu.max_abs < 1e-6);
        printf("[Gate 1] E8P_G64 Dequant [512x2048]: vs Python max_abs=%.2e cos=%.7f | vs CPU64 max_abs=%.2e [%s]\n",
               st_py.max_abs, st_py.cos_sim, st_cpu.max_abs, ok ? "PASS" : "FAIL");
        all_pass &= ok;
    }

    // -------------------------------------------------------------------------
    // Gate 2: Single-Matrix E8P_G64 Decode GEMV (Inline WHT-64 + 2 KB SMEM + __dp4a)
    // -------------------------------------------------------------------------
    std::vector<float> h_x(H), h_x512(Im);
    for (int i = 0; i < H; ++i)   h_x[i]    = std::sin(0.0137f * (i + 1)) * 0.75f + std::cos(0.0291f * i) * 0.35f;
    for (int i = 0; i < Im; ++i)  h_x512[i] = std::cos(0.0193f * (i + 3)) * 0.65f - std::sin(0.0411f * i) * 0.25f;

    float *d_x, *d_x512, *d_y512, *d_y2048;
    CUDA_CHECK(cudaMalloc(&d_x, H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x512, Im * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y512, Im * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_y2048, H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), H * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x512, h_x512.data(), Im * sizeof(float), cudaMemcpyHostToDevice));

    {
        // 512 x 2048
        gemv_e8p_g64_wht64_decode(d_x, d_e8_gd, d_e8_gs, gate_ts, d_y512, Im, H);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got512(Im);
        CUDA_CHECK(cudaMemcpy(got512.data(), d_y512, Im * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> x_rot;
        cpu_wht64(h_x, x_rot, 1, H);
        std::vector<double> w_deq;
        cpu_dequant_e8p_g64(h_e8_gate_d.data(), h_e8_gate_s.data(), gate_ts, w_deq, Im, H);
        std::vector<double> ref512(Im, 0.0);
        for (int n = 0; n < Im; ++n)
            for (int k = 0; k < H; ++k) ref512[n] += w_deq[static_cast<size_t>(n) * H + k] * x_rot[k];
        auto st1 = compare_fp64(ref512, got512);

        // 2048 x 512
        gemv_e8p_g64_wht64_decode(d_x512, d_e8_dd, d_e8_ds, down_ts, d_y2048, H, Im);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got2048(H);
        CUDA_CHECK(cudaMemcpy(got2048.data(), d_y2048, H * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> x512_rot;
        cpu_wht64(h_x512, x512_rot, 1, Im);
        cpu_dequant_e8p_g64(h_e8_down_d.data(), h_e8_down_s.data(), down_ts, w_deq, H, Im);
        std::vector<double> ref2048(H, 0.0);
        for (int n = 0; n < H; ++n)
            for (int k = 0; k < Im; ++k) ref2048[n] += w_deq[static_cast<size_t>(n) * Im + k] * x512_rot[k];
        auto st2 = compare_fp64(ref2048, got2048);

        bool ok = (st1.cos_sim >= 0.9999 && st2.cos_sim >= 0.9999);
        printf("[Gate 2] E8P_G64 WHT-64 Decode GEMV: [512x2048] cos=%.6f max=%.4f | [2048x512] cos=%.6f max=%.4f [%s]\n",
               st1.cos_sim, st1.max_abs, st2.cos_sim, st2.max_abs, ok ? "PASS" : "FAIL");
        all_pass &= ok;
    }

    // -------------------------------------------------------------------------
    // Gate 3: Fused 2-Launch 8-Expert MoE Decode Parity + Cold-L2 (96 MiB) ABBA Bench
    // -------------------------------------------------------------------------
    int32_t h_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    float   h_wts[8] = {0.26f, 0.19f, 0.15f, 0.12f, 0.10f, 0.08f, 0.06f, 0.04f};
    int32_t* d_ids;
    float *d_wts, *d_mid, *d_out;
    CUDA_CHECK(cudaMalloc(&d_ids, 8 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, 8 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid, 8 * Im * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, H * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids, 8 * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts, 8 * sizeof(float), cudaMemcpyHostToDevice));

    {
        moe_e8p_g64_8exp_decode(
            d_x, d_ids, d_wts,
            d_e8_gd, d_e8_gs, gate_ts,
            d_e8_ud, d_e8_us, up_ts,
            d_e8_dd, d_e8_ds, down_ts,
            d_mid, d_out, H, Im, top_k);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> got_moe(H);
        CUDA_CHECK(cudaMemcpy(got_moe.data(), d_out, H * sizeof(float), cudaMemcpyDeviceToHost));

        // Exact CPU FP64 8-expert reference
        std::vector<float> x_rot;
        cpu_wht64(h_x, x_rot, 1, H);
        std::vector<double> ref_moe(H, 0.0);
        for (int s = 0; s < top_k; ++s) {
            int eid = h_ids[s];
            std::vector<double> wg, wu, wd;
            cpu_dequant_e8p_g64(h_e8_gate_d.data() + static_cast<size_t>(eid) * Im * (H / 8),
                                h_e8_gate_s.data() + static_cast<size_t>(eid) * Im * (H / 64), gate_ts, wg, Im, H);
            cpu_dequant_e8p_g64(h_e8_up_d.data()   + static_cast<size_t>(eid) * Im * (H / 8),
                                h_e8_up_s.data()   + static_cast<size_t>(eid) * Im * (H / 64), up_ts, wu, Im, H);
            cpu_dequant_e8p_g64(h_e8_down_d.data() + static_cast<size_t>(eid) * H * (Im / 8),
                                h_e8_down_s.data() + static_cast<size_t>(eid) * H * (Im / 64), down_ts, wd, H, Im);
            std::vector<float> mid(Im);
            for (int n = 0; n < Im; ++n) {
                double g = 0.0, u = 0.0;
                for (int k = 0; k < H; ++k) {
                    g += wg[static_cast<size_t>(n) * H + k] * x_rot[k];
                    u += wu[static_cast<size_t>(n) * H + k] * x_rot[k];
                }
                double sig = 1.0 / (1.0 + std::exp(-g));
                mid[n] = static_cast<float>((g * sig) * u);
            }
            std::vector<float> mid_rot;
            cpu_wht64(mid, mid_rot, 1, Im);
            for (int n = 0; n < H; ++n) {
                double d = 0.0;
                for (int k = 0; k < Im; ++k) d += wd[static_cast<size_t>(n) * Im + k] * mid_rot[k];
                ref_moe[n] += static_cast<double>(h_wts[s]) * d;
            }
        }
        auto st = compare_fp64(ref_moe, got_moe);
        bool ok = (st.cos_sim >= 0.9999);
        printf("[Gate 3A] E8P_G64 8-Expert Fused MoE Decode vs CPU64: cos=%.6f max_abs=%.5f [%s]\n",
               st.cos_sim, st.max_abs, ok ? "PASS" : "FAIL");
        all_pass &= ok;

        // Cold-L2 (96 MiB flush) ABBA CUDA Graph Benchmark: E8P_G64 (2.125 bpw) vs HQ2_G32 (2.500 bpw)
        constexpr size_t kFlushBytes = 96ULL * 1024 * 1024;
        uint4* d_flush = nullptr;
        CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        cudaGraph_t g_e8p, g_hq2;
        cudaGraphExec_t ex_e8p, ex_hq2;

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        moe_e8p_g64_8exp_decode(d_x, d_ids, d_wts, d_e8_gd, d_e8_gs, gate_ts, d_e8_ud, d_e8_us, up_ts,
                                d_e8_dd, d_e8_ds, down_ts, d_mid, d_out, H, Im, top_k, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_e8p));
        CUDA_CHECK(cudaGraphInstantiate(&ex_e8p, g_e8p, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        moe_hq2_g32_8exp_decode_ref(d_x, d_ids, d_wts, d_hq_gd, d_hq_gs, d_hq_ud, d_hq_us,
                                    d_hq_dd, d_hq_ds, d_mid, d_out, H, Im, top_k, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g_hq2));
        CUDA_CHECK(cudaGraphInstantiate(&ex_hq2, g_hq2, nullptr, nullptr, 0));

        // Warmup
        for (int i = 0; i < 10; ++i) {
            CUDA_CHECK(cudaGraphLaunch(ex_e8p, stream));
            CUDA_CHECK(cudaGraphLaunch(ex_hq2, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        constexpr int kTrials = 41;
        std::vector<float> t_e8p, t_hq2;
        for (int i = 0; i < kTrials; ++i) {
            // ABBA order
            bool e8_first = (i % 2 == 0);
            for (int p = 0; p < 2; ++p) {
                bool run_e8 = (p == 0) ? e8_first : !e8_first;
                flush_l2(d_flush, kFlushBytes / 16, static_cast<uint32_t>(i * 2 + p + 1), stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                CUDA_CHECK(cudaGraphLaunch(run_e8 ? ex_e8p : ex_hq2, stream));
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (run_e8) t_e8p.push_back(ms * 1000.0f);
                else        t_hq2.push_back(ms * 1000.0f);
            }
        }
        float med_e8p = median_vec(t_e8p);
        float med_hq2 = median_vec(t_hq2);
        // Exact DRAM bytes read for 8 active experts (gate+up+down = 24 matrices x 512 x 2048 = 25,165,824 weights)
        double bytes_e8p = 24.0 * 512.0 * 2048.0 * (2.125 / 8.0);  // 6,684,672 B = 6.375 MiB
        double bytes_hq2 = 24.0 * 512.0 * 2048.0 * (2.500 / 8.0);  // 7,864,320 B = 7.500 MiB
        double bw_e8p = (bytes_e8p / 1e9) / (med_e8p / 1e6);
        double bw_hq2 = (bytes_hq2 / 1e9) / (med_hq2 / 1e6);
        printf("[Gate 3B] Cold-L2 (96 MiB) ABBA 8-Expert MoE Decode (CUDA Graph, %d trials):\n", kTrials);
        printf("  HQ2_G32 (2.500 bpw, 7.500 MiB): median = %6.2f us | %6.1f GB/s\n", med_hq2, bw_hq2);
        printf("  E8P_G64 (2.125 bpw, 6.375 MiB): median = %6.2f us | %6.1f GB/s | vs HQ2 = %.3fx (%.2f us delta)\n",
               med_e8p, bw_e8p, med_hq2 / med_e8p, med_e8p - med_hq2);

        // ---------------------------------------------------------------------
        // Gate 4: Tensor Core (mma.sync.m16n8k16) E8P_G64 Prefill Parity & Speed
        // ---------------------------------------------------------------------
        int test_Ms[3] = {17, 64, 512};
        __nv_bfloat16 *d_sx, *d_sw;
        float *d_px, *d_pc;
        CUDA_CHECK(cudaMalloc(&d_px, 512ULL * H * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sx, 512ULL * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_sw, static_cast<size_t>(Im) * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_pc, 512ULL * Im * sizeof(float)));

        std::vector<float> h_px(512ULL * H);
        for (size_t i = 0; i < h_px.size(); ++i) h_px[i] = std::sin(0.0073f * (i % 4099)) * 0.6f;
        CUDA_CHECK(cudaMemcpy(d_px, h_px.data(), h_px.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<double> w0_deq;
        cpu_dequant_e8p_g64(h_e8_gate_d.data(), h_e8_gate_s.data(), gate_ts, w0_deq, Im, H);

        for (int mi = 0; mi < 3; ++mi) {
            int M = test_Ms[mi];
            CUDA_CHECK(cudaMemset(d_pc, 0xFF, static_cast<size_t>(M) * Im * sizeof(float)));
            gemm_e8p_g64_wht64_prefill_tc(d_px, d_e8_gd, d_e8_gs, gate_ts, d_sx, d_sw, d_pc, M, Im, H, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> got_c(static_cast<size_t>(M) * Im);
            CUDA_CHECK(cudaMemcpy(got_c.data(), d_pc, got_c.size() * sizeof(float), cudaMemcpyDeviceToHost));

            // Parity check on first min(M, 32) rows vs CPU FP64
            int chk_M = std::min(M, 32);
            std::vector<float> x_sub(h_px.begin(), h_px.begin() + static_cast<size_t>(chk_M) * H);
            std::vector<float> x_rot;
            cpu_wht64(x_sub, x_rot, chk_M, H);
            std::vector<double> ref_c(static_cast<size_t>(chk_M) * Im, 0.0);
            for (int m = 0; m < chk_M; ++m)
                for (int n = 0; n < Im; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < H; ++k) acc += static_cast<double>(x_rot[static_cast<size_t>(m) * H + k]) * w0_deq[static_cast<size_t>(n) * H + k];
                    ref_c[static_cast<size_t>(m) * Im + n] = acc;
                }
            std::vector<float> got_sub(got_c.begin(), got_c.begin() + ref_c.size());
            auto st = compare_fp64(ref_c, got_sub);

            // Cold-L2 timing
            std::vector<float> ts_tc;
            for (int t = 0; t < 21; ++t) {
                flush_l2(d_flush, kFlushBytes / 16, static_cast<uint32_t>(500 + mi * 30 + t), stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                gemm_e8p_g64_wht64_prefill_tc(d_px, d_e8_gd, d_e8_gs, gate_ts, d_sx, d_sw, d_pc, M, Im, H, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ts_tc.push_back(ms * 1000.0f);
            }
            float med_us = median_vec(ts_tc);
            double tflops = (2.0 * M * Im * H / 1e12) / (med_us / 1e6);
            bool ok = (st.cos_sim >= 0.9999);
            printf("[Gate 4] E8P_G64 TC-Prefill [M=%3d, N=512, K=2048]: cos=%.6f max=%.4f | Cold-L2=%.2f us (%.2f TF) [%s]\n",
                   M, st.cos_sim, st.max_abs, med_us, tflops, ok ? "PASS" : "FAIL");
            all_pass &= ok;
        }

        CUDA_CHECK(cudaFree(d_px)); CUDA_CHECK(cudaFree(d_sx)); CUDA_CHECK(cudaFree(d_sw)); CUDA_CHECK(cudaFree(d_pc));
        CUDA_CHECK(cudaGraphExecDestroy(ex_e8p)); CUDA_CHECK(cudaGraphExecDestroy(ex_hq2));
        CUDA_CHECK(cudaGraphDestroy(g_e8p)); CUDA_CHECK(cudaGraphDestroy(g_hq2));
        CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
        CUDA_CHECK(cudaStreamDestroy(stream));
        CUDA_CHECK(cudaFree(d_flush));
    }

    CUDA_CHECK(cudaFree(d_e8_gd)); CUDA_CHECK(cudaFree(d_e8_gs));
    CUDA_CHECK(cudaFree(d_e8_ud)); CUDA_CHECK(cudaFree(d_e8_us));
    CUDA_CHECK(cudaFree(d_e8_dd)); CUDA_CHECK(cudaFree(d_e8_ds));
    CUDA_CHECK(cudaFree(d_hq_gd)); CUDA_CHECK(cudaFree(d_hq_gs));
    CUDA_CHECK(cudaFree(d_hq_ud)); CUDA_CHECK(cudaFree(d_hq_us));
    CUDA_CHECK(cudaFree(d_hq_dd)); CUDA_CHECK(cudaFree(d_hq_ds));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x512));
    CUDA_CHECK(cudaFree(d_y512)); CUDA_CHECK(cudaFree(d_y2048));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_out));

    printf("\n[OVERALL VERDICT] %s\n", all_pass ? "ALL GATES PASS" : "FAILED");
    return all_pass ? 0 : 1;
}
