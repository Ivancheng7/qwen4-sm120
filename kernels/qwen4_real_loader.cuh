#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qwen4::real {

// =============================================================================
// GGUF v3 Type Contract (exact subset used by Qwen4-35B-A3B-UD-IQ2_XS)
// =============================================================================
enum class GgmlType : std::uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q8_0    = 8,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ4_NL  = 20,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
};

inline std::size_t ggml_block_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:    return 1;
        case GgmlType::Q4_0:
        case GgmlType::Q8_0:
        case GgmlType::IQ4_NL:  return 32;
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ3_XXS:
        case GgmlType::IQ2_S:
        case GgmlType::IQ4_XS:  return 256;
        default:                return 0;
    }
}

inline std::size_t ggml_type_size(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return 4;
        case GgmlType::F16:
        case GgmlType::BF16:    return 2;
        case GgmlType::Q4_0:    return 18;
        case GgmlType::Q8_0:    return 34;
        case GgmlType::Q4_K:    return 144;
        case GgmlType::Q5_K:    return 176;
        case GgmlType::Q6_K:    return 210;
        case GgmlType::IQ2_XXS: return 66;
        case GgmlType::IQ2_XS:  return 74;
        case GgmlType::IQ3_XXS: return 98;
        case GgmlType::IQ4_NL:  return 18;
        case GgmlType::IQ2_S:   return 82;
        case GgmlType::IQ4_XS:  return 136;
        default:                return 0;
    }
}

inline const char* ggml_type_name(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return "F32";
        case GgmlType::F16:     return "F16";
        case GgmlType::Q8_0:    return "Q8_0";
        case GgmlType::Q5_K:    return "Q5_K";
        case GgmlType::Q6_K:    return "Q6_K";
        case GgmlType::IQ2_XS:  return "IQ2_XS";
        case GgmlType::IQ3_XXS: return "IQ3_XXS";
        case GgmlType::IQ4_NL:  return "IQ4_NL";
        case GgmlType::IQ2_S:   return "IQ2_S";
        case GgmlType::BF16:    return "BF16";
        default:                return "OTHER";
    }
}

inline std::size_t ggml_tensor_bytes(GgmlType t, std::uint64_t ne0, std::uint64_t ne1, std::uint64_t ne2) {
    const std::size_t bs = ggml_block_size(t);
    const std::size_t ts = ggml_type_size(t);
    if (bs == 0 || ts == 0) return 0;
    const std::uint64_t numel = ne0 * ne1 * ne2;
    return static_cast<std::size_t>((numel / bs) * ts);
}

inline std::size_t align_up_sz(std::size_t x, std::size_t a) {
    return (x + a - 1u) & ~(a - 1u);
}

// =============================================================================
// Tensor View (points into our single contiguous GPU StaticArena)
// =============================================================================
struct GgufTensorView {
    const void* d_ptr = nullptr;
    GgmlType type     = GgmlType::F32;
    std::uint64_t ne0 = 0;  // innermost contiguous dim (K for 2D weights [K, N])
    std::uint64_t ne1 = 1;  // rows (N for 2D weights [K, N])
    std::uint64_t ne2 = 1;  // experts (E=256 for 3D MoE tensors [K, N, E])
    std::size_t nbytes = 0;
    bool valid() const { return d_ptr != nullptr && nbytes > 0; }
};

struct Qwen4RealLayerWeights {
    bool is_linear = true;
    bool has_ple   = false;

    // Hyper-Connections (hc = 4)
    GgufTensorView hc_attn_norm;         // F32  [8192]
    GgufTensorView hc_attn_down_inject;  // Q8_0 [8192, 260]
    GgufTensorView hc_attn_up;           // Q6_K [256, 8192]
    GgufTensorView hc_ffn_norm;          // F32  [8192]
    GgufTensorView hc_ffn_down_inject;   // Q8_0 [8192, 260]
    GgufTensorView hc_ffn_up;            // Q6_K [256, 8192]

    // PLE / Engram (Layer 1 only)
    GgufTensorView ple_key;              // BF16 [2048, 8192]
    GgufTensorView ple_value;            // BF16 [2048, 2048]
    GgufTensorView ple_norm_key;         // F32  [8192]
    GgufTensorView ple_norm_query;       // F32  [8192]
    GgufTensorView ple_norm_conv;        // F32  [8192]
    GgufTensorView ple_conv1d;           // F16  [4, 8192]

    // Gated DeltaNet (30 layers: il % 4 != 3)
    GgufTensorView attn_qkv_gate;        // Q5_K [2048, 12288]
    GgufTensorView ssm_beta_alpha;       // Q8_0 [2048, 64]
    GgufTensorView ssm_conv1d;           // F32  [4, 8192]
    GgufTensorView ssm_a;                // F32  [32] (pre-negated -exp(A_log))
    GgufTensorView ssm_dt;               // F32  [32]
    GgufTensorView ssm_norm;             // F32  [128]
    GgufTensorView ssm_out;              // Q6_K [4096, 2048]

    // Qwen Sparse Attention (10 layers: il % 4 == 3)
    GgufTensorView attn_q;               // Q6_K [2048, 8192] ([q_256 | gate_256] x 16)
    GgufTensorView attn_k;               // Q6_K [2048, 512]
    GgufTensorView attn_v;               // Q6_K [2048, 512]
    GgufTensorView attn_output;          // Q6_K [4096, 2048]
    GgufTensorView attn_q_norm;          // F32  [256]
    GgufTensorView attn_k_norm;          // F32  [256]
    GgufTensorView idx_q_proj;           // BF16 [2048, 512]
    GgufTensorView idx_k_proj;           // BF16 [2048, 128]
    GgufTensorView idx_q_norm;           // F32  [128]
    GgufTensorView idx_k_norm;           // F32  [128]

    // MoE (All 40 layers: 256 routed + 1 shared)
    GgufTensorView ffn_gate_inp;         // F32  [2048, 256]
    GgufTensorView ffn_gate_inp_shexp;   // F32  [2048]
    GgufTensorView ffn_gate_exps;        // IQ2_XS / IQ2_S [2048, 512, 256]
    GgufTensorView ffn_up_exps;          // IQ2_XS / IQ2_S [2048, 512, 256]
    GgufTensorView ffn_down_exps;        // IQ2_S / IQ3_XXS [512, 2048, 256]
    GgufTensorView ffn_gate_shexp;       // Q8_0 [2048, 512]
    GgufTensorView ffn_up_shexp;         // Q8_0 [2048, 512]
    GgufTensorView ffn_down_shexp;       // Q8_0 [512, 2048]
};

struct Qwen4RealModel {
    static constexpr int kNumLayers      = 40;
    static constexpr int kHidden         = 2048;
    static constexpr int kHc             = 4;
    static constexpr int kHcDim          = 8192;
    static constexpr int kHcLowRank      = 256;
    static constexpr int kVocabSize      = 248320;
    static constexpr int kNumExperts     = 256;
    static constexpr int kTopK           = 8;
    static constexpr int kMoeInter       = 512;
    static constexpr int kGdnHk          = 16;
    static constexpr int kGdnHv          = 32;
    static constexpr int kGdnHeadDim     = 128;
    static constexpr int kGdnConvK       = 4;
    static constexpr int kQsaHq          = 16;
    static constexpr int kQsaHkv         = 2;
    static constexpr int kQsaHeadDim     = 256;
    static constexpr int kQsaRopeDim     = 64;
    static constexpr int kIdxHq          = 4;
    static constexpr int kIdxHeadDim     = 128;
    static constexpr int kIdxPoolRatio   = 4;
    static constexpr int kIdxBudget      = 2048;
    static constexpr int kPleNgram       = 3;
    static constexpr int kPleHeads       = 16;
    static constexpr int kPleHeadDim     = 128;
    static constexpr int kPleConvK       = 4;

    float rms_norm_eps = 1.0e-6f;
    float rope_theta   = 10000000.0f;
    std::int32_t ple_eos_token_id = 248044;
    std::int32_t ple_layer_id     = 1;
    std::uint64_t ple_multipliers[3]       = {23703573157769ULL, 20109073645365ULL, 8052911324071ULL};
    std::uint64_t ple_head_offsets[16]     = {};
    std::uint64_t ple_head_vocab_sizes[16] = {};

    Qwen4RealLayerWeights layers[kNumLayers];
    GgufTensorView output_hc_norm;   // F32  [8192]
    GgufTensorView output_hc_down;   // Q8_0 [8192, 256]
    GgufTensorView output_hc_up;     // Q8_0 [256, 8192]
    GgufTensorView output_weight;    // Q6_K [2048, 248320]

    // Single contiguous GPU StaticArena for all 40 layers + lm_head (~11.33 GiB)
    void* d_arena          = nullptr;
    std::size_t arena_bytes = 0;

    // SSD-backed disk embeddings (IQ4_NL, zero GPU VRAM & zero RAM balloon)
    int fd_main = -1;
    int fd_ple  = -1;
    std::uint64_t token_embd_file_off = 0;
    std::uint64_t ple_embd_file_off   = 0;
    bool has_ple_table = false;

    double load_seconds = 0.0;

    static inline float fp16_bits_to_f32(std::uint16_t h) {
        const std::uint32_t s = (static_cast<std::uint32_t>(h) & 0x8000u) << 16;
        std::uint32_t e       = (static_cast<std::uint32_t>(h) >> 10) & 0x1Fu;
        std::uint32_t m       = static_cast<std::uint32_t>(h) & 0x03FFu;
        std::uint32_t f       = 0;
        if (e == 0) {
            if (m == 0) {
                f = s;
            } else {
                e = 127 - 14;
                while ((m & 0x0400u) == 0) {
                    m <<= 1;
                    --e;
                }
                m &= 0x03FFu;
                f = s | (e << 23) | (m << 13);
            }
        } else if (e == 31) {
            f = s | 0x7F800000u | (m << 13);
        } else {
            f = s | ((e + (127 - 15)) << 23) | (m << 13);
        }
        float out;
        std::memcpy(&out, &f, sizeof(out));
        return out;
    }

    static inline void dequant_iq4_nl_row_cpu(const std::uint8_t* src, float* dst, int k) {
        static constexpr std::int8_t kIq4Nl[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
        };
        const int nb = k / 32;
        for (int b = 0; b < nb; ++b) {
            const std::uint8_t* blk = src + static_cast<std::size_t>(b) * 18u;
            std::uint16_t d_bits    = 0;
            std::memcpy(&d_bits, blk, 2);
            const float d           = fp16_bits_to_f32(d_bits);
            const std::uint8_t* qs  = blk + 2;
            float* out              = dst + b * 32;
            for (int j = 0; j < 16; ++j) {
                out[j + 0]  = d * static_cast<float>(kIq4Nl[qs[j] & 0x0F]);
                out[j + 16] = d * static_cast<float>(kIq4Nl[qs[j] >> 4]);
            }
        }
    }

    void lookup_token_embd_cpu(std::int32_t token_id, float* out_2048) const {
#if defined(__linux__)
        constexpr std::size_t kRowBytes = (kHidden / 32) * 18u;  // 1152 B
        std::uint8_t buf[kRowBytes];
        const off_t off = static_cast<off_t>(token_embd_file_off +
                                             static_cast<std::uint64_t>(token_id) * kRowBytes);
        const ssize_t r = pread(fd_main, buf, kRowBytes, off);
        if (r != static_cast<ssize_t>(kRowBytes)) {
            std::fprintf(stderr, "ERROR: pread token_embd failed for tok=%d\n", token_id);
            std::memset(out_2048, 0, sizeof(float) * kHidden);
            return;
        }
        dequant_iq4_nl_row_cpu(buf, out_2048, kHidden);
#else
        (void)token_id;
        std::memset(out_2048, 0, sizeof(float) * kHidden);
#endif
    }

    void lookup_ple_embd_cpu(const std::int32_t* all_tokens, int pos, __nv_bfloat16* out_2048) const {
#if defined(__linux__)
        if (!has_ple_table || fd_ple < 0) {
            std::memset(out_2048, 0, sizeof(__nv_bfloat16) * kHidden);
            return;
        }
        std::int64_t ctx[kPleNgram];
        ctx[0] = all_tokens[pos];
        bool cut = false;
        for (int s = 1; s < kPleNgram; ++s) {
            const int prev_pos = pos - s;
            const std::int32_t t = (cut || prev_pos < 0) ? -1 : all_tokens[prev_pos];
            cut = cut || (t < 0) || (t == ple_eos_token_id);
            ctx[s] = cut ? static_cast<std::int64_t>(ple_eos_token_id)
                         : static_cast<std::int64_t>(t);
        }
        constexpr std::size_t kRowBytes = (kPleHeadDim / 32) * 18u;  // 72 B
        std::uint8_t buf[kRowBytes];
        float tmp[kPleHeadDim];
        constexpr int kPerGram = kPleHeads / (kPleNgram - 1);  // 8
        for (int n = 2; n <= kPleNgram; ++n) {
            std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<std::uint64_t>(ctx[j]) * ple_multipliers[j];
            }
            const int base = (n - 2) * kPerGram;
            for (int g = 0; g < kPerGram; ++g) {
                const int h = base + g;
                const std::uint64_t row =
                    (mixed % ple_head_vocab_sizes[h]) + ple_head_offsets[h];
                const off_t off = static_cast<off_t>(ple_embd_file_off + row * kRowBytes);
                const ssize_t r = pread(fd_ple, buf, kRowBytes, off);
                if (r != static_cast<ssize_t>(kRowBytes)) {
                    std::memset(tmp, 0, sizeof(tmp));
                } else {
                    dequant_iq4_nl_row_cpu(buf, tmp, kPleHeadDim);
                }
                __nv_bfloat16* dst = out_2048 + h * kPleHeadDim;
                for (int d = 0; d < kPleHeadDim; ++d) {
                    dst[d] = __float2bfloat16(tmp[d]);
                }
            }
        }
#else
        (void)all_tokens;
        (void)pos;
        std::memset(out_2048, 0, sizeof(__nv_bfloat16) * kHidden);
#endif
    }

    void lookup_ple_embd_f32_cpu(const std::int32_t* all_tokens, int pos, float* out_2048) const {
#if defined(__linux__)
        if (!has_ple_table || fd_ple < 0) {
            std::memset(out_2048, 0, sizeof(float) * kHidden);
            return;
        }
        std::int64_t ctx[kPleNgram];
        ctx[0] = all_tokens[pos];
        bool cut = false;
        for (int s = 1; s < kPleNgram; ++s) {
            const int prev_pos = pos - s;
            const std::int32_t t = (cut || prev_pos < 0) ? -1 : all_tokens[prev_pos];
            cut = cut || (t < 0) || (t == ple_eos_token_id);
            ctx[s] = cut ? static_cast<std::int64_t>(ple_eos_token_id)
                         : static_cast<std::int64_t>(t);
        }
        constexpr std::size_t kRowBytes = (kPleHeadDim / 32) * 18u;  // 72 B
        std::uint64_t rows[kPleHeads];
        constexpr int kPerGram = kPleHeads / (kPleNgram - 1);  // 8
        for (int n = 2; n <= kPleNgram; ++n) {
            std::uint64_t mixed = static_cast<std::uint64_t>(ctx[0]) * ple_multipliers[0];
            for (int j = 1; j < n; ++j) {
                mixed ^= static_cast<std::uint64_t>(ctx[j]) * ple_multipliers[j];
            }
            const int base = (n - 2) * kPerGram;
            for (int g = 0; g < kPerGram; ++g) {
                const int h = base + g;
                rows[h] = (mixed % ple_head_vocab_sizes[h]) + ple_head_offsets[h];
                const off_t off = static_cast<off_t>(ple_embd_file_off + rows[h] * kRowBytes);
                posix_fadvise(fd_ple, off, static_cast<off_t>(kRowBytes), POSIX_FADV_WILLNEED);
            }
        }
        std::uint8_t buf[kRowBytes];
        for (int h = 0; h < kPleHeads; ++h) {
            const off_t off = static_cast<off_t>(ple_embd_file_off + rows[h] * kRowBytes);
            const ssize_t r = pread(fd_ple, buf, kRowBytes, off);
            float* dst = out_2048 + h * kPleHeadDim;
            if (r != static_cast<ssize_t>(kRowBytes)) {
                std::memset(dst, 0, sizeof(float) * kPleHeadDim);
            } else {
                dequant_iq4_nl_row_cpu(buf, dst, kPleHeadDim);
            }
        }
#else
        (void)all_tokens;
        (void)pos;
        std::memset(out_2048, 0, sizeof(float) * kHidden);
#endif
    }

    void free_all() {
        if (d_arena) {
            cudaFree(d_arena);
            d_arena = nullptr;
            arena_bytes = 0;
        }
#if defined(__linux__)
        if (fd_main >= 0) { close(fd_main); fd_main = -1; }
        if (fd_ple >= 0)  { close(fd_ple);  fd_ple = -1; }
#endif
    }

    // Internal GGUF binary parser helpers
    struct RawTensorInfo {
        std::string name;
        GgmlType type     = GgmlType::F32;
        std::uint64_t ne0 = 1;
        std::uint64_t ne1 = 1;
        std::uint64_t ne2 = 1;
        std::uint64_t rel_offset = 0;
        std::size_t nbytes = 0;
    };

    static bool read_exact(FILE* f, void* dst, std::size_t n) {
        return std::fread(dst, 1, n, f) == n;
    }

    static bool read_str(FILE* f, std::string& out) {
        std::uint64_t len = 0;
        if (!read_exact(f, &len, 8)) return false;
        out.resize(static_cast<std::size_t>(len));
        if (len > 0 && !read_exact(f, &out[0], static_cast<std::size_t>(len))) return false;
        return true;
    }

    static bool skip_gguf_val(FILE* f, std::uint32_t vtype) {
        switch (vtype) {
            case 0: case 1: case 7: return std::fseek(f, 1, SEEK_CUR) == 0;
            case 2: case 3:         return std::fseek(f, 2, SEEK_CUR) == 0;
            case 4: case 5: case 6: return std::fseek(f, 4, SEEK_CUR) == 0;
            case 10: case 11: case 12: return std::fseek(f, 8, SEEK_CUR) == 0;
            case 8: {
                std::uint64_t len = 0;
                if (!read_exact(f, &len, 8)) return false;
                return std::fseek(f, static_cast<long>(len), SEEK_CUR) == 0;
            }
            case 9: {
                std::uint32_t et = 0;
                std::uint64_t cnt = 0;
                if (!read_exact(f, &et, 4) || !read_exact(f, &cnt, 8)) return false;
                for (std::uint64_t i = 0; i < cnt; ++i) {
                    if (!skip_gguf_val(f, et)) return false;
                }
                return true;
            }
            default: return false;
        }
    }

    static bool read_u64_array(FILE* f, std::vector<std::uint64_t>& out) {
        std::uint32_t et = 0;
        std::uint64_t cnt = 0;
        if (!read_exact(f, &et, 4) || !read_exact(f, &cnt, 8)) return false;
        out.resize(static_cast<std::size_t>(cnt));
        for (std::uint64_t i = 0; i < cnt; ++i) {
            if (et == 4) {
                std::uint32_t v = 0;
                if (!read_exact(f, &v, 4)) return false;
                out[i] = v;
            } else if (et == 5) {
                std::int32_t v = 0;
                if (!read_exact(f, &v, 4)) return false;
                out[i] = static_cast<std::uint64_t>(v);
            } else if (et == 10) {
                std::uint64_t v = 0;
                if (!read_exact(f, &v, 8)) return false;
                out[i] = v;
            } else if (et == 11) {
                std::int64_t v = 0;
                if (!read_exact(f, &v, 8)) return false;
                out[i] = static_cast<std::uint64_t>(v);
            } else {
                return false;
            }
        }
        return true;
    }

    bool parse_gguf_directory(
        const std::string& path,
        std::vector<RawTensorInfo>& out_tensors,
        std::uint64_t& out_data_offset,
        bool parse_kv) {
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            std::fprintf(stderr, "ERROR: cannot open GGUF: %s\n", path.c_str());
            return false;
        }
        char magic[4] = {};
        std::uint32_t ver = 0;
        std::uint64_t n_tensors = 0, n_kv = 0;
        if (!read_exact(f, magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 ||
            !read_exact(f, &ver, 4) || !read_exact(f, &n_tensors, 8) ||
            !read_exact(f, &n_kv, 8)) {
            std::fclose(f);
            return false;
        }
        std::uint64_t alignment = 32;
        for (std::uint64_t i = 0; i < n_kv; ++i) {
            std::string key;
            std::uint32_t vt = 0;
            if (!read_str(f, key) || !read_exact(f, &vt, 4)) {
                std::fclose(f);
                return false;
            }
            if (key == "general.alignment" && vt == 4) {
                std::uint32_t a = 32;
                read_exact(f, &a, 4);
                alignment = a;
            } else if (parse_kv && key == "qwen4exp.attention.layer_norm_rms_epsilon" && vt == 6) {
                read_exact(f, &rms_norm_eps, 4);
            } else if (parse_kv && key == "qwen4exp.rope.freq_base" && vt == 6) {
                read_exact(f, &rope_theta, 4);
            } else if (parse_kv && key == "qwen4exp.ple.eos_token_id" && (vt == 4 || vt == 5)) {
                read_exact(f, &ple_eos_token_id, 4);
            } else if (parse_kv && key == "qwen4exp.ple.layers" && vt == 9) {
                std::vector<std::uint64_t> arr;
                read_u64_array(f, arr);
                if (!arr.empty()) ple_layer_id = static_cast<std::int32_t>(arr[0]);
            } else if (parse_kv && key == "qwen4exp.ple.layer_multipliers" && vt == 9) {
                std::vector<std::uint64_t> arr;
                read_u64_array(f, arr);
                for (std::size_t j = 0; j < 3 && j < arr.size(); ++j) ple_multipliers[j] = arr[j];
            } else if (parse_kv && key == "qwen4exp.ple.head_offsets" && vt == 9) {
                std::vector<std::uint64_t> arr;
                read_u64_array(f, arr);
                for (std::size_t j = 0; j < 16 && j < arr.size(); ++j) ple_head_offsets[j] = arr[j];
            } else if (parse_kv && key == "qwen4exp.ple.head_vocab_sizes" && vt == 9) {
                std::vector<std::uint64_t> arr;
                read_u64_array(f, arr);
                for (std::size_t j = 0; j < 16 && j < arr.size(); ++j) ple_head_vocab_sizes[j] = arr[j];
            } else {
                if (!skip_gguf_val(f, vt)) {
                    std::fclose(f);
                    return false;
                }
            }
        }

        out_tensors.clear();
        out_tensors.reserve(static_cast<std::size_t>(n_tensors));
        for (std::uint64_t i = 0; i < n_tensors; ++i) {
            RawTensorInfo info;
            std::uint32_t nd = 0;
            std::uint32_t tt = 0;
            if (!read_str(f, info.name) || !read_exact(f, &nd, 4)) {
                std::fclose(f);
                return false;
            }
            std::uint64_t dims[4] = {1, 1, 1, 1};
            for (std::uint32_t d = 0; d < nd; ++d) {
                std::uint64_t v = 1;
                if (!read_exact(f, &v, 8)) { std::fclose(f); return false; }
                if (d < 4) dims[d] = v;
            }
            if (!read_exact(f, &tt, 4) || !read_exact(f, &info.rel_offset, 8)) {
                std::fclose(f);
                return false;
            }
            info.type = static_cast<GgmlType>(tt);
            info.ne0  = dims[0];
            info.ne1  = dims[1];
            info.ne2  = dims[2];
            info.nbytes = ggml_tensor_bytes(info.type, info.ne0, info.ne1, info.ne2);
            out_tensors.push_back(std::move(info));
        }

        const long cur_pos = std::ftell(f);
        std::fclose(f);
        if (cur_pos < 0) return false;
        out_data_offset = align_up_sz(static_cast<std::size_t>(cur_pos), static_cast<std::size_t>(alignment));
        return true;
    }

    GgufTensorView* map_tensor_slot(const std::string& name) {
        if (name == "output_hc_norm.weight") return &output_hc_norm;
        if (name == "output_hc_down.weight") return &output_hc_down;
        if (name == "output_hc_up.weight")   return &output_hc_up;
        if (name == "output.weight")         return &output_weight;

        if (name.rfind("blk.", 0) != 0) return nullptr;
        const std::size_t dot2 = name.find('.', 4);
        if (dot2 == std::string::npos) return nullptr;
        const int il = std::atoi(name.substr(4, dot2 - 4).c_str());
        if (il < 0 || il >= kNumLayers) return nullptr;  // skips blk.40 (MTP)

        Qwen4RealLayerWeights& L = layers[il];
        const std::string suf = name.substr(dot2 + 1);
        if (suf == "hc_attn_norm.weight")         return &L.hc_attn_norm;
        if (suf == "hc_attn_down_inject.weight")  return &L.hc_attn_down_inject;
        if (suf == "hc_attn_up.weight")           return &L.hc_attn_up;
        if (suf == "hc_ffn_norm.weight")          return &L.hc_ffn_norm;
        if (suf == "hc_ffn_down_inject.weight")   return &L.hc_ffn_down_inject;
        if (suf == "hc_ffn_up.weight")            return &L.hc_ffn_up;
        if (suf == "ple_key.weight")              return &L.ple_key;
        if (suf == "ple_value.weight")            return &L.ple_value;
        if (suf == "ple_norm_key.weight")         return &L.ple_norm_key;
        if (suf == "ple_norm_query.weight")       return &L.ple_norm_query;
        if (suf == "ple_norm_conv.weight")        return &L.ple_norm_conv;
        if (suf == "ple_conv1d.weight")           return &L.ple_conv1d;
        if (suf == "attn_qkv_gate.weight")        return &L.attn_qkv_gate;
        if (suf == "ssm_beta_alpha.weight")       return &L.ssm_beta_alpha;
        if (suf == "ssm_conv1d.weight")           return &L.ssm_conv1d;
        if (suf == "ssm_a")                       return &L.ssm_a;
        if (suf == "ssm_dt.bias")                 return &L.ssm_dt;
        if (suf == "ssm_norm.weight")             return &L.ssm_norm;
        if (suf == "ssm_out.weight")              return &L.ssm_out;
        if (suf == "attn_q.weight")               return &L.attn_q;
        if (suf == "attn_k.weight")               return &L.attn_k;
        if (suf == "attn_v.weight")               return &L.attn_v;
        if (suf == "attn_output.weight")          return &L.attn_output;
        if (suf == "attn_q_norm.weight")          return &L.attn_q_norm;
        if (suf == "attn_k_norm.weight")          return &L.attn_k_norm;
        if (suf == "indexer.q_proj.weight")       return &L.idx_q_proj;
        if (suf == "indexer.k_proj.weight")       return &L.idx_k_proj;
        if (suf == "indexer.q_norm.weight")       return &L.idx_q_norm;
        if (suf == "indexer.k_norm.weight")       return &L.idx_k_norm;
        if (suf == "ffn_gate_inp.weight")         return &L.ffn_gate_inp;
        if (suf == "ffn_gate_inp_shexp.weight")   return &L.ffn_gate_inp_shexp;
        if (suf == "ffn_gate_exps.weight")        return &L.ffn_gate_exps;
        if (suf == "ffn_up_exps.weight")          return &L.ffn_up_exps;
        if (suf == "ffn_down_exps.weight")        return &L.ffn_down_exps;
        if (suf == "ffn_gate_shexp.weight")       return &L.ffn_gate_shexp;
        if (suf == "ffn_up_shexp.weight")         return &L.ffn_up_shexp;
        if (suf == "ffn_down_shexp.weight")       return &L.ffn_down_shexp;
        return nullptr;
    }

    // Stream all 40 layers + lm_head directly from SSD into one GPU StaticArena
    // using a 16 MiB staging buffer (peak Host VmRSS < 200 MiB!).
    bool load(const std::string& gguf_main_path, const std::string& gguf_ple_path) {
#if defined(__linux__)
        struct timespec ts0 {}, ts1 {};
        clock_gettime(CLOCK_MONOTONIC, &ts0);
#endif
        for (int il = 0; il < kNumLayers; ++il) {
            layers[il].is_linear = ((il % 4) != 3);
            layers[il].has_ple   = (il == ple_layer_id);
        }

        std::vector<RawTensorInfo> main_tensors;
        std::uint64_t main_data_off = 0;
        if (!parse_gguf_directory(gguf_main_path, main_tensors, main_data_off, true)) {
            return false;
        }
        for (int il = 0; il < kNumLayers; ++il) {
            layers[il].has_ple = (il == ple_layer_id);
        }

        // First pass: calculate GPU StaticArena total size & locate token_embd on disk
        struct LoadItem {
            const RawTensorInfo* info;
            GgufTensorView* slot;
            std::size_t arena_off;
        };
        std::vector<LoadItem> plan;
        plan.reserve(main_tensors.size());
        std::size_t total_bytes = 0;
        for (const auto& t : main_tensors) {
            if (t.name == "token_embd.weight") {
                token_embd_file_off = main_data_off + t.rel_offset;
                continue;
            }
            GgufTensorView* slot = map_tensor_slot(t.name);
            if (!slot) continue;
            total_bytes = align_up_sz(total_bytes, 256u);
            plan.push_back({&t, slot, total_bytes});
            total_bytes += t.nbytes;
        }
        total_bytes = align_up_sz(total_bytes, 256u);

        cudaError_t err = cudaMalloc(&d_arena, total_bytes);
        if (err != cudaSuccess) {
            std::fprintf(stderr, "ERROR: cudaMalloc(%.2f MiB) failed: %s\n",
                         static_cast<double>(total_bytes) / 1048576.0, cudaGetErrorString(err));
            return false;
        }
        arena_bytes = total_bytes;

#if defined(__linux__)
        fd_main = open(gguf_main_path.c_str(), O_RDONLY);
        if (fd_main < 0) {
            std::fprintf(stderr, "ERROR: open(%s) failed\n", gguf_main_path.c_str());
            free_all();
            return false;
        }

        // Single 16 MiB staging buffer keeps Host RAM strictly bounded
        constexpr std::size_t kChunkBytes = 16u * 1024u * 1024u;
        std::vector<std::uint8_t> stage(kChunkBytes);

        for (const auto& item : plan) {
            const RawTensorInfo& t = *item.info;
            std::uint8_t* d_dst = static_cast<std::uint8_t*>(d_arena) + item.arena_off;
            std::size_t done = 0;
            const std::uint64_t file_base = main_data_off + t.rel_offset;
            while (done < t.nbytes) {
                const std::size_t chunk = std::min(kChunkBytes, t.nbytes - done);
                const off_t foff = static_cast<off_t>(file_base + done);
                const ssize_t r  = pread(fd_main, stage.data(), chunk, foff);
                if (r != static_cast<ssize_t>(chunk)) {
                    std::fprintf(stderr, "ERROR: pread failed on %s\n", t.name.c_str());
                    free_all();
                    return false;
                }
                err = cudaMemcpy(d_dst + done, stage.data(), chunk, cudaMemcpyHostToDevice);
                if (err != cudaSuccess) {
                    std::fprintf(stderr, "ERROR: cudaMemcpy failed on %s: %s\n",
                                 t.name.c_str(), cudaGetErrorString(err));
                    free_all();
                    return false;
                }
                // Evict page cache immediately so Linux kernel never spikes WSL2 15 GiB RAM!
                posix_fadvise(fd_main, foff, static_cast<off_t>(chunk), POSIX_FADV_DONTNEED);
                done += chunk;
            }
            item.slot->d_ptr  = d_dst;
            item.slot->type   = t.type;
            item.slot->ne0    = t.ne0;
            item.slot->ne1    = t.ne1;
            item.slot->ne2    = t.ne2;
            item.slot->nbytes = t.nbytes;
        }

        // Open PLE (Engram) split-2 GGUF on disk (0 VRAM, 0 RAM preload)
        if (!gguf_ple_path.empty()) {
            std::vector<RawTensorInfo> ple_tensors;
            std::uint64_t ple_data_off = 0;
            if (parse_gguf_directory(gguf_ple_path, ple_tensors, ple_data_off, false)) {
                for (const auto& t : ple_tensors) {
                    if (t.name == "per_layer_token_embd.weight") {
                        ple_embd_file_off = ple_data_off + t.rel_offset;
                        fd_ple = open(gguf_ple_path.c_str(), O_RDONLY);
                        has_ple_table = (fd_ple >= 0);
                        break;
                    }
                }
            }
        }

        clock_gettime(CLOCK_MONOTONIC, &ts1);
        load_seconds = (ts1.tv_sec - ts0.tv_sec) + 1e-9 * (ts1.tv_nsec - ts0.tv_nsec);
        return true;
#else
        (void)gguf_ple_path;
        return false;
#endif
    }
};

// =============================================================================
// Zero-cuBLAS sm_120a Real-Weight Kernel API (implemented in qwen4_real_kernels.cu)
// Core linkage: libcudart ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// =============================================================================

// 1. Native GGUF Quantized Linear Projection: Y[M, N] = X[M, K] @ W[N, K]^T
//    Supports M == 1 (fast warp-vectorized native GEMV) AND M > 1 (dequant ->
//    zero-cuBLAS BF16 Tensor Core gemm_bf16_v5_mma or native batched GEMV).
void real_linear_f32_in(
    const float* x,                // [M, K] FP32
    const GgufTensorView& w,       // [K, N] in Q8_0 / Q6_K / Q5_K / BF16 / F32
    float* y,                      // [M, N] FP32
    int M,
    __nv_bfloat16* scratch_w_bf16, // optional [N, K] BF16 scratch for M >= 16 TC GEMM
    __nv_bfloat16* scratch_x_bf16, // optional [M, K] BF16 scratch
    __nv_bfloat16* scratch_y_bf16, // optional [M, N] BF16 scratch
    std::size_t scratch_w_elems,
    cudaStream_t stream = 0);

// Raw dequantize [N, K] quantized GGUF weight -> BF16 [N, K] (for verification & TC GEMM)
void real_dequant_to_bf16(
    const GgufTensorView& w,
    __nv_bfloat16* out_bf16,
    int expert_idx = 0,            // for 3D MoE tensors [K, N, E]
    cudaStream_t stream = 0);

// Raw dequantize [N, K] quantized GGUF weight -> FP32 [N, K] (for unit accuracy verification)
void real_dequant_to_f32(
    const GgufTensorView& w,
    float* out_f32,
    int expert_idx = 0,
    cudaStream_t stream = 0);

// 2. Hyper-Connections (hc = 4)
void real_hc_grouped_rmsnorm(
    const float* res_hc,   // [T, 4, 2048]
    const float* w_norm,   // [8192]
    float* xn_out,         // [T, 8192]
    int T,
    float eps,
    cudaStream_t stream = 0);

void real_hc_silu_split_scale(
    const float* lo_inject,  // [T, 260] (or [T, 256] if inject_out == nullptr)
    float* lo_out,           // [T, 256] = silu(lo * 0.25)
    float* inject_out,       // [T, 4]   = inject * 0.25 (optional)
    int T,
    int stride_in,
    cudaStream_t stream = 0);

void real_hc_pre_gate_mean(
    const float* xn,         // [T, 4, 2048]
    const float* gate,       // [T, 4, 2048]
    float* mixed_out,        // [T, 2048]
    int T,
    cudaStream_t stream = 0);

void real_hc_post_combine(
    float* res_hc,           // [T, 4, 2048] in-place += (2*sigmoid(inject)) * block_out
    const float* block_out,  // [T, 2048]
    const float* inject,     // [T, 4]
    int T,
    cudaStream_t stream = 0);

// 3. PLE / Engram (Layer 1)
void real_ple_gate_and_norm(
    const float* key_raw,        // [T, 4, 2048]
    const float* value_raw,      // [T, 2048]
    const float* hidden_hc,      // [T, 4, 2048]
    const float* norm_key,       // [8192]
    const float* norm_query,     // [8192]
    const float* norm_conv,      // [8192]
    float* gated_out,            // [T, 8192]
    float* conv_in_out,          // [T, 8192]
    int T,
    float eps,
    cudaStream_t stream = 0);

void real_ple_dilated_conv_add(
    const float* conv_in,        // [T, 8192]
    const float* gated,          // [T, 8192]
    const __half* conv_w,        // [8192, 4] (gguf shape ne0=4, ne1=8192)
    float* conv_state,           // [9, 8192] in-place updated
    float* res_hc,               // [T, 8192] in-place += gated + silu(conv_out)
    int T,
    cudaStream_t stream = 0);

// 4. Gated DeltaNet (30 layers)
void real_gdn_conv1d_silu_split(
    const float* qkvz,           // [T, 12288] ([q_2048 | k_2048 | v_4096 | z_4096])
    const float* conv_w,         // [8192, 4] (gguf shape ne0=4, ne1=8192)
    float* conv_state,           // [3, 8192] in-place updated
    __nv_bfloat16* q32_out,      // [T, 32, 128] (tiled h_v % 16 for gdn_prefill_wb!)
    __nv_bfloat16* k32_out,      // [T, 32, 128] (tiled h_v % 16)
    __nv_bfloat16* v32_out,      // [T, 32, 128]
    float* z_out,                // [T, 4096]
    int T,
    cudaStream_t stream = 0);

void real_gdn_beta_gate(
    const float* ba,             // [T, 64] ([beta_32 | alpha_32])
    const float* ssm_a,          // [32] (-exp(A_log))
    const float* ssm_dt,         // [32]
    float* g_out,                // [T, 32]
    float* beta_out,             // [T, 32]
    int T,
    cudaStream_t stream = 0);

// Fast state-resident GDN single-token decode (H_k=32 tiled, H_v=32, D=128, FP32 state)
void real_gdn_decode_step(
    const __nv_bfloat16* q32,    // [32, 128]
    const __nv_bfloat16* k32,    // [32, 128]
    const __nv_bfloat16* v32,    // [32, 128]
    const float* g,              // [32]
    const float* beta,           // [32]
    float* state,                // [32, 128, 128] FP32 ([h, dv, dk], dk contiguous)
    __nv_bfloat16* out,          // [32, 128]
    float eps,
    cudaStream_t stream = 0);

void real_gdn_norm_sigmoid_gate(
    const __nv_bfloat16* attn_out, // [T, 32, 128]
    const float* ssm_norm,         // [128]
    const float* z,                // [T, 32, 128]
    float* out_f32,                // [T, 4096]
    int T,
    float eps,
    cudaStream_t stream = 0);

// 5. Qwen Sparse Attention (10 layers)
void real_qsa_qkv_norm_rope_cache(
    const float* q_full,         // [T, 16, 512] ([q_256 | gate_256] per head)
    const float* k_raw,          // [T, 2, 256]
    const float* v_raw,          // [T, 2, 256]
    const float* q_norm_w,       // [256]
    const float* k_norm_w,       // [256]
    float* q_out,                // [T, 16, 256]
    float* gate_out,             // [T, 16, 256]
    __nv_bfloat16* k_cache,      // [max_seq, 2, 256]
    __nv_bfloat16* v_cache,      // [max_seq, 2, 256]
    int T,
    int pos_offset,
    const int* d_pos_offset,     // optional GPU pointer for CUDA Graph replay
    float eps,
    float rope_theta,
    cudaStream_t stream = 0);

void real_qsa_attend_and_gate(
    const float* q,                // [T, 16, 256]
    const __nv_bfloat16* k_cache,  // [max_seq, 2, 256]
    const __nv_bfloat16* v_cache,  // [max_seq, 2, 256]
    const float* gate,             // [T, 16, 256]
    float* out,                    // [T, 4096]
    int T,
    int pos_offset,
    const int* d_pos_offset,       // optional GPU pointer for CUDA Graph replay
    cudaStream_t stream = 0);

// 6. MoE Router + Fused Native 2-bit/3-bit Experts + Shared Expert
void real_moe_router_topk8(
    const float* router_logits,  // [T, 256]
    int* topk_ids,               // [T, 8]
    float* topk_weights,         // [T, 8] (softmax + top8 + renorm to sum=1)
    int T,
    cudaStream_t stream = 0);

// Executes 8 active routed experts (IQ2_XS / IQ2_S / IQ3_XXS) + 1 gated shared expert (Q8_0)
// Optional grouped-prefill scratch (used when T >= 16) avoids redundant expert DRAM reads.
void real_moe_forward(
    const float* x,                    // [T, 2048]
    const int* topk_ids,               // [T, 8]
    const float* topk_weights,         // [T, 8]
    const GgufTensorView& gate_exps,   // [2048, 512, 256] IQ2_XS or IQ2_S
    const GgufTensorView& up_exps,     // [2048, 512, 256] IQ2_XS or IQ2_S
    const GgufTensorView& down_exps,   // [512, 2048, 256] IQ2_S or IQ3_XXS
    const GgufTensorView& gate_shexp,  // [2048, 512] Q8_0
    const GgufTensorView& up_shexp,    // [2048, 512] Q8_0
    const GgufTensorView& down_shexp,  // [512, 2048] Q8_0
    const float* shexp_gate_w,         // [2048] F32
    float* inter_scratch,              // [T, 9, 512] FP32
    float* shexp_gate_scalar,          // [T] FP32
    float* out,                        // [T, 2048] FP32
    int T,
    int* grp_scratch = nullptr,        // optional [257 + 256 + 3*T*8] int32 scratch for T >= 16
    __nv_bfloat16* tc_w = nullptr,
    __nv_bfloat16* tc_x = nullptr,
    __nv_bfloat16* tc_y = nullptr,
    std::size_t tc_w_elems = 0,
    cudaStream_t stream = 0);

// 7. Fast GPU Argmax over [vocab_size] logits
void real_argmax_f32(
    const float* logits,
    int vocab_size,
    int* out_token_id,
    float* out_max_val,
    cudaStream_t stream = 0);

}  // namespace qwen4::real
