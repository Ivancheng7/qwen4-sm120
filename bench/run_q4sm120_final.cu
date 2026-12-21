#include "engine/longctx_adapter.cuh"
#include "engine/request_runner.cuh"
#include "engine/sampler_adapter.cuh"
#include "q4sm120_final_engine.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sys/stat.h>
#endif

// =============================================================================
// run_q4sm120_final — Unified Zero-cuBLAS Qwen4-35B-A3B Inference Binary (sm_120a)
//
// Features:
//   - Chunked Prefill: 2x FP8 QMMA.SF Grouped 256-Expert MoE + W4A16/NVFP4 dense + GDN
//   - Decode: Q8_DP4A MoE Turbo (HQ2/HQ3/E8P) + NVFP4 LM Head + Split-2 Static CUDA Graphs
//   - Speculative Decoding: CPU Suffix Automaton (SAM) + trained blk.40 MTP + bit-exact rewind
//   - Persistent Daemon (proto=2): READY/PING/REQ/REQV2/CANCEL/SESSION_DROP/QUIT
//
// Linkage: libcudart + pthread ONLY (zero cuBLAS / cuDNN / CUTLASS / FlashInfer).
// =============================================================================

namespace {

__global__ void final_l2_flush_kernel(std::uint32_t* buf, std::size_t n, std::uint32_t seed) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = idx; i < n; i += stride) {
        buf[i] = seed ^ static_cast<std::uint32_t>(i);
    }
}

struct ColdL2Flusher {
    std::uint32_t* d_buf = nullptr;
    std::size_t    n = 0;
    std::size_t    flush_bytes = 0;
    int            grid_blocks = 144;
    std::uint32_t  ctr = 1;

    ~ColdL2Flusher() { release(); }

    void release() {
        if (d_buf) {
            cudaFree(d_buf);
            d_buf = nullptr;
        }
        n = 0;
        flush_bytes = 0;
    }

    cudaError_t init(const qwen4::hw::DeviceInfo& info) {
        release();
        flush_bytes = info.recommended_l2_flush_bytes;
        n = flush_bytes / sizeof(std::uint32_t);
        grid_blocks = std::max(info.sm_count * 4, 32);
        CUDA_TRY_CLEANUP(cudaMalloc(&d_buf, flush_bytes), release());
        CUDA_TRY_CLEANUP(cudaMemset(d_buf, 0, flush_bytes), release());
        return cudaSuccess;
    }

    cudaError_t flush(cudaStream_t stream = 0) {
        if (!d_buf || n == 0) return cudaErrorNotReady;
        final_l2_flush_kernel<<<grid_blocks, 256, 0, stream>>>(d_buf, n, ++ctr);
        return cudaGetLastError();
    }
};

double read_vm_hwm_mib() {
#if defined(__linux__)
    std::ifstream ifs("/proc/self/status");
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream iss(line.substr(6));
            double kb = 0.0;
            iss >> kb;
            return kb / 1024.0;
        }
    }
#endif
    return 0.0;
}

double read_vram_used_gib() {
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        return static_cast<double>(total_b - free_b) / (1024.0 * 1024.0 * 1024.0);
    }
    return 0.0;
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    const double idx = p * static_cast<double>(sorted.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

std::vector<int> parse_csv_ids(const std::string& s) {
    std::vector<int> out;
    std::string tok;
    for (char c : s) {
        if ((c >= '0' && c <= '9') || c == '-') {
            tok.push_back(c);
        } else if (!tok.empty()) {
            out.push_back(std::atoi(tok.c_str()));
            tok.clear();
        }
    }
    if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    return out;
}

bool parse_spec_mode_str(const std::string& s, qwen4::q4sm_final::SpecMode* out) {
    if (!out) return false;
    if (s == "off")                  { *out = qwen4::q4sm_final::SpecMode::OFF; return true; }
    if (s == "sam")                  { *out = qwen4::q4sm_final::SpecMode::SAM; return true; }
    if (s == "hybrid")               { *out = qwen4::q4sm_final::SpecMode::HYBRID; return true; }
    if (s == "hybrid-adaptive")      { *out = qwen4::q4sm_final::SpecMode::HYBRID_ADAPTIVE; return true; }
    if (s == "mtp")                  { *out = qwen4::q4sm_final::SpecMode::MTP; return true; }
    return false;
}

qwen4::paged_kv::KvStorageFormat parse_kv_format_str(const std::string& s) {
    if (s == "q4_0" || s == "q4") return qwen4::paged_kv::KvStorageFormat::Q4_0;
    if (s == "bf16")              return qwen4::paged_kv::KvStorageFormat::BF16;
    return qwen4::paged_kv::KvStorageFormat::FP8_E4M3;
}

// Minimal zero-dependency flat JSON object parser for daemon REQV2 metadata.
// Supports string, number, boolean, null, and integer-array values (e.g. eos_ids).
bool parse_reqv2_json(
    const std::string& json_str,
    qwen4::q4sm_final::RequestOptions& opts,
    std::string& err_out) {
    std::size_t i = 0;
    const std::size_t n = json_str.size();
    auto skip_ws = [&]() {
        while (i < n && std::isspace(static_cast<unsigned char>(json_str[i]))) ++i;
    };
    auto parse_string = [&](std::string& out) -> bool {
        skip_ws();
        if (i >= n || json_str[i] != '"') return false;
        ++i;
        out.clear();
        while (i < n) {
            char c = json_str[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= n) return false;
                char esc = json_str[i++];
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    default:   out.push_back(esc); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    };
    auto parse_number_token = [&](std::string& out) -> bool {
        skip_ws();
        const std::size_t start = i;
        while (i < n && (std::isdigit(static_cast<unsigned char>(json_str[i])) ||
                         json_str[i] == '-' || json_str[i] == '+' ||
                         json_str[i] == '.' || json_str[i] == 'e' || json_str[i] == 'E')) {
            ++i;
        }
        if (i == start) return false;
        out = json_str.substr(start, i - start);
        return true;
    };
    auto skip_unknown_value = [&]() -> bool {
        skip_ws();
        if (i >= n) return false;
        if (json_str[i] == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (json_str[i] == '[' || json_str[i] == '{') {
            int depth = 0;
            bool in_str = false;
            while (i < n) {
                char c = json_str[i++];
                if (in_str) {
                    if (c == '\\' && i < n) { ++i; continue; }
                    if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '[' || c == '{') ++depth;
                    else if (c == ']' || c == '}') {
                        if (--depth == 0) return true;
                    }
                }
            }
            return false;
        }
        const std::size_t start = i;
        while (i < n && json_str[i] != ',' && json_str[i] != '}' &&
               !std::isspace(static_cast<unsigned char>(json_str[i]))) {
            ++i;
        }
        return i > start;
    };

    skip_ws();
    if (i >= n || json_str[i] != '{') {
        err_out = "expected_json_object";
        return false;
    }
    ++i;

    bool has_eos_ids_array = false;
    int single_eos_id = -1;

    while (true) {
        skip_ws();
        if (i >= n) { err_out = "unterminated_json"; return false; }
        if (json_str[i] == '}') { ++i; break; }

        std::string key;
        if (!parse_string(key)) { err_out = "invalid_json_key"; return false; }
        skip_ws();
        if (i >= n || json_str[i] != ':') { err_out = "expected_colon"; return false; }
        ++i;
        skip_ws();
        if (i >= n) { err_out = "missing_value"; return false; }

        if (json_str.compare(i, 4, "null") == 0) {
            i += 4;
        } else if (key == "max_tokens") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_max_tokens"; return false; }
            opts.max_tokens = std::atoi(num.c_str());
        } else if (key == "eos_id") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_eos_id"; return false; }
            single_eos_id = std::atoi(num.c_str());
        } else if (key == "eos_ids") {
            if (json_str[i] != '[') { err_out = "invalid_eos_ids"; return false; }
            ++i;
            opts.eos_ids.clear();
            has_eos_ids_array = true;
            while (true) {
                skip_ws();
                if (i >= n) { err_out = "unterminated_eos_ids"; return false; }
                if (json_str[i] == ']') { ++i; break; }
                std::string num;
                if (!parse_number_token(num)) { err_out = "invalid_eos_ids_elem"; return false; }
                opts.eos_ids.push_back(std::atoi(num.c_str()));
                skip_ws();
                if (i < n && json_str[i] == ',') { ++i; continue; }
                if (i < n && json_str[i] == ']') { ++i; break; }
                err_out = "invalid_eos_ids_sep";
                return false;
            }
        } else if (key == "spec") {
            std::string val;
            if (!parse_string(val)) { err_out = "invalid_spec"; return false; }
            if (!parse_spec_mode_str(val, &opts.spec_mode)) {
                err_out = "unsupported_spec";
                return false;
            }
        } else if (key == "temperature") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_temperature"; return false; }
            opts.sampling.temperature = std::strtof(num.c_str(), nullptr);
        } else if (key == "top_p") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_top_p"; return false; }
            opts.sampling.top_p = std::strtof(num.c_str(), nullptr);
        } else if (key == "top_k") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_top_k"; return false; }
            opts.sampling.top_k = std::atoi(num.c_str());
        } else if (key == "min_p") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_min_p"; return false; }
            opts.sampling.min_p = std::strtof(num.c_str(), nullptr);
        } else if (key == "repetition_penalty") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_repetition_penalty"; return false; }
            opts.sampling.repetition_penalty = std::strtof(num.c_str(), nullptr);
        } else if (key == "repetition_window") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_repetition_window"; return false; }
            opts.sampling.repetition_window = std::atoi(num.c_str());
        } else if (key == "seed") {
            std::string num;
            if (!parse_number_token(num)) { err_out = "invalid_seed"; return false; }
            opts.sampling.seed = std::strtoull(num.c_str(), nullptr, 10);
        } else if (key == "session_id") {
            std::string val;
            if (!parse_string(val)) { err_out = "invalid_session_id"; return false; }
            opts.session_id = val;
        } else {
            if (!skip_unknown_value()) { err_out = "invalid_json_value"; return false; }
        }

        skip_ws();
        if (i < n && json_str[i] == ',') { ++i; continue; }
        if (i < n && json_str[i] == '}') { ++i; break; }
        err_out = "expected_comma_or_brace";
        return false;
    }

    if (!has_eos_ids_array && single_eos_id >= 0) {
        opts.eos_ids = {single_eos_id, 248044};
    }
    return true;
}

// Minimal zero-dep .npz writer (uncompressed ZIP of valid NumPy .npy entries) for --dump-golden
std::uint32_t crc32_bytes(const std::uint8_t* data, std::size_t len) {
    static std::uint32_t tbl[256] = {};
    static bool init = false;
    if (!init) {
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            tbl[i] = c;
        }
        init = true;
    }
    std::uint32_t c = 0xFFFFFFFFu;
    for (std::size_t i = 0; i < len; ++i) c = tbl[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

struct NpyBlob {
    std::string name;
    std::vector<std::uint8_t> bytes;
};

NpyBlob make_npy_blob(const std::string& arr_name, const std::string& descr,
                      const std::vector<std::size_t>& shape, const void* payload, std::size_t elem_bytes) {
    std::ostringstream oss;
    oss << "{'descr': '" << descr << "', 'fortran_order': False, 'shape': (";
    std::size_t count = 1;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        count *= shape[i];
        oss << shape[i] << ((shape.size() == 1 || i + 1 < shape.size()) ? ", " : "");
    }
    oss << "), }";
    std::string hdr = oss.str();
    while (((10u + hdr.size() + 1u) & 63u) != 0u) hdr.push_back(' ');
    hdr.push_back('\n');

    NpyBlob b;
    b.name = arr_name + ".npy";
    const std::size_t payload_bytes = count * elem_bytes;
    b.bytes.resize(10u + hdr.size() + payload_bytes);
    const std::uint8_t magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    std::memcpy(b.bytes.data(), magic, 8);
    const std::uint16_t hlen = static_cast<std::uint16_t>(hdr.size());
    std::memcpy(b.bytes.data() + 8, &hlen, 2);
    std::memcpy(b.bytes.data() + 10, hdr.data(), hdr.size());
    if (payload_bytes > 0) std::memcpy(b.bytes.data() + 10 + hdr.size(), payload, payload_bytes);
    return b;
}

bool write_npz_archive(const std::string& path, const std::vector<NpyBlob>& blobs) {
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    auto put16 = [&](std::uint16_t v) { std::fwrite(&v, 2, 1, f); };
    auto put32 = [&](std::uint32_t v) { std::fwrite(&v, 4, 1, f); };

    struct CdRec { std::string name; std::uint32_t crc, sz, off; };
    std::vector<CdRec> cds;
    for (const auto& b : blobs) {
        const std::uint32_t off = static_cast<std::uint32_t>(std::ftell(f));
        const std::uint32_t crc = crc32_bytes(b.bytes.data(), b.bytes.size());
        const std::uint32_t sz  = static_cast<std::uint32_t>(b.bytes.size());
        put32(0x04034B50u); put16(20); put16(0); put16(0); put16(0); put16(0);
        put32(crc); put32(sz); put32(sz);
        put16(static_cast<std::uint16_t>(b.name.size())); put16(0);
        std::fwrite(b.name.data(), 1, b.name.size(), f);
        std::fwrite(b.bytes.data(), 1, b.bytes.size(), f);
        cds.push_back({b.name, crc, sz, off});
    }
    const std::uint32_t cd_off = static_cast<std::uint32_t>(std::ftell(f));
    for (const auto& c : cds) {
        put32(0x02014B50u); put16(20); put16(20); put16(0); put16(0); put16(0); put16(0);
        put32(c.crc); put32(c.sz); put32(c.sz);
        put16(static_cast<std::uint16_t>(c.name.size())); put16(0); put16(0); put16(0); put16(0);
        put32(0); put32(c.off);
        std::fwrite(c.name.data(), 1, c.name.size(), f);
    }
    const std::uint32_t cd_sz = static_cast<std::uint32_t>(std::ftell(f)) - cd_off;
    put32(0x06054B50u); put16(0); put16(0);
    put16(static_cast<std::uint16_t>(cds.size()));
    put16(static_cast<std::uint16_t>(cds.size()));
    put32(cd_sz); put32(cd_off); put16(0);
    std::fclose(f);
    return true;
}

const char* prefill_mode_name(qwen4::q4sm_final::PrefillMode m) {
    switch (m) {
        case qwen4::q4sm_final::PrefillMode::FP8_FAST:   return "fp8";
        case qwen4::q4sm_final::PrefillMode::FP8_W4A16:  return "fp8_w4a16";
        case qwen4::q4sm_final::PrefillMode::BF16_EXACT: return "bf16";
        default: return "fp8_w4a16";
    }
}

const char* spec_mode_name(qwen4::q4sm_final::SpecMode s) {
    switch (s) {
        case qwen4::q4sm_final::SpecMode::OFF:             return "off";
        case qwen4::q4sm_final::SpecMode::SAM:             return "sam";
        case qwen4::q4sm_final::SpecMode::HYBRID:          return "hybrid";
        case qwen4::q4sm_final::SpecMode::MTP:             return "mtp";
        case qwen4::q4sm_final::SpecMode::HYBRID_ADAPTIVE: return "hybrid-adaptive";
        default: return "sam";
    }
}

// =============================================================================
// Mode 1: Real Live Generation (--prompt-ids ... --max-tokens N [--stream])
// =============================================================================
bool run_live_generate(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    const std::string& mtp40_path,
    bool mtp_stream_tap,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    qwen4::q4sm_final::SpecMode spec_mode,
    bool prune_hq3,
    const std::string& kv_mode,
    qwen4::paged_kv::KvStorageFormat kv_fmt,
    int max_sessions,
    const std::vector<int>& prompt_ids,
    int max_tokens,
    int eos_id,
    bool stream_mode) {
    if (prompt_ids.empty()) return false;

    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    const int P = static_cast<int>(prompt_ids.size());
    const int V = model.lm_head.valid() ? static_cast<int>(model.lm_head.shape[0]) : 248320;
    const int chunk_max = std::min(std::max(P, 64), 512);
    const int max_seq   = std::max(P + max_tokens + 64, 4096);
    const bool use_spec = (spec_mode != qwen4::q4sm_final::SpecMode::OFF);
    const bool use_paged = (kv_mode == "paged") || (kv_mode == "auto" && max_seq > 8192);

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, chunk_max, max_seq,
                    /*need_bf16_moe=*/(prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/use_spec,
                    /*alloc_dense_qsa_kv=*/!use_paged) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::Q4sm120Mtp40Model mtp_model;
    qwen4::q4sm_final::Q4sm120Mtp40Runtime mtp_rt;
    const bool want_mtp = (!mtp40_path.empty() &&
                           (spec_mode == qwen4::q4sm_final::SpecMode::MTP ||
                            spec_mode == qwen4::q4sm_final::SpecMode::HYBRID ||
                            spec_mode == qwen4::q4sm_final::SpecMode::HYBRID_ADAPTIVE));
    if (want_mtp) {
        if (!mtp_model.load_from_file(mtp40_path)) return false;
        if (mtp_rt.allocate(std::min(max_seq, 16384), chunk_max) != cudaSuccess) return false;
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, chunk_max)) {
        rt.engram_pool = &engram_pool;
    }
    qwen4::q4sm_final::DefaultGpuSamplerAdapter sampler_adapter;
    rt.sampler_hook = sampler_adapter.make_hook();

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;

    qwen4::q4sm_final::LongCtxSessionAdapter longctx_adapter;
    if (use_paged) {
        if (longctx_adapter.init(model, rt, max_seq, chunk_max, kv_fmt, max_sessions, stream) != cudaSuccess) {
            cudaStreamDestroy(stream);
            return false;
        }
    }

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model          = &model;
    eng.rt             = &rt;
    eng.mtp_model      = mtp_model.loaded ? &mtp_model : nullptr;
    eng.mtp_rt         = mtp_model.loaded ? &mtp_rt : nullptr;
    eng.mtp_stream_tap = mtp_stream_tap;
    eng.prefill_mode   = prefill_mode;
    eng.prune_hq3      = prune_hq3;

    const bool has_ple = (engram_pool.is_open() && model.layers.size() > 1 && model.layers[1].has_ple);
    if (eng.capture_decode_graphs(has_ple, use_spec, stream) != cudaSuccess ||
        rt.reset_states(stream) != cudaSuccess ||
        (mtp_model.loaded && mtp_rt.reset(stream) != cudaSuccess) ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        eng.destroy_graphs();
        cudaStreamDestroy(stream);
        return false;
    }

    __nv_bfloat16* d_R_pre = nullptr;
    if (cudaMalloc(&d_R_pre, static_cast<std::size_t>(chunk_max) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess) {
        eng.destroy_graphs();
        cudaStreamDestroy(stream);
        return false;
    }

    qwen4::drafter::CpuSuffixAutomaton sam(65536u);
    qwen4::q4sm_final::RequestOptions opts{};
    opts.max_tokens = max_tokens;
    opts.eos_ids    = {eos_id, 248044};
    opts.spec_mode  = spec_mode;

    const auto st = qwen4::q4sm_final::execute_request(
        model, rt, eng, sam, d_R_pre, chunk_max, V,
        prompt_ids, opts, /*collect_itl=*/false,
        [](double) {},
        [&](int tok) -> bool {
            if (stream_mode) {
                std::printf("TOKEN %d\n", tok);
                std::fflush(stdout);
            }
            return true;
        },
        stream);

    if (!st.ok) {
        std::fprintf(stderr, "[ERROR] generation failed: %s (%s, prompt=%d, max_seq=%d)\n",
                     st.error_code.c_str(), st.error_detail.c_str(), P, rt.max_seq);
        eng.destroy_graphs();
        cudaFree(d_R_pre);
        cudaStreamDestroy(stream);
        return false;
    }

    std::printf("OUT_IDS: ");
    for (std::size_t i = 0; i < st.generated.size(); ++i) {
        std::printf("%d%s", st.generated[i], (i + 1 < st.generated.size()) ? "," : "\n");
    }
    std::fflush(stdout);

    std::fprintf(
        stderr,
        "[GEN_STATS] prompt=%d gen=%zu | prefill=%s spec=%s tap=%d prune=%d | TTFT=%.2f ms | Decode=%.2f tok/s (%.2f ms) "
        "| T1=%d T3=%d SAM=%d/%d (%.1f%%) MTP=%d/%d (%.1f%%, d1=%d/%d=%.1f%%, d2=%d/%d=%.1f%%, skip=%d) "
        "| EngramL1=%.1f%% | VRAM=%.2f GiB | VmHWM=%.1f MiB\n",
        P, st.generated.size(), prefill_mode_name(prefill_mode), spec_mode_name(spec_mode),
        mtp_stream_tap ? 1 : 0, prune_hq3 ? 1 : 0,
        st.prefill_ms, st.decode_tps, st.decode_ms,
        st.t1_steps, st.t3_steps,
        st.sam_accepted, st.sam_drafted,
        (st.sam_drafted > 0) ? (100.0 * st.sam_accepted / st.sam_drafted) : 0.0,
        st.mtp_accepted, st.mtp_drafted,
        (st.mtp_drafted > 0) ? (100.0 * st.mtp_accepted / st.mtp_drafted) : 0.0,
        st.mtp_d1_acc, st.mtp_calls, (st.mtp_calls > 0) ? (100.0 * st.mtp_d1_acc / st.mtp_calls) : 0.0,
        st.mtp_d2_acc, st.mtp_calls, (st.mtp_calls > 0) ? (100.0 * st.mtp_d2_acc / st.mtp_calls) : 0.0,
        st.mtp_skipped,
        engram_pool.hit_rate_pct(), read_vram_used_gib(), read_vm_hwm_mib());

    eng.destroy_graphs();
    cudaFree(d_R_pre);
    cudaStreamDestroy(stream);
    return true;
}

// =============================================================================
// Mode 4: Persistent Resident Daemon (--daemon, Wire Protocol v2)
//   Startup : READY proto=2 max_seq=<N> features=sampling,cancel,sessions
//   Commands:
//     PING   -> PONG
//     CANCEL -> async-abort active request via dedicated stdin reader thread (no-op if idle)
//     QUIT   -> abort active request and exit 0
//     SESSION_DROP <sid> -> OK | ERROR ...
//     REQ <max_tokens> <eos_id> <spec_mode> <csv_ids>
//     REQV2 <compact_json_meta> -- <csv_ids>
//   Framing:
//     Every REQ/REQV2 emits optional TTFT / TOKEN lines followed by EXACTLY ONE
//     terminal line: either `ERROR <code> [k=v ...]` OR `DONE ... finish_reason=...`.
// =============================================================================
bool run_daemon(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    const std::string& mtp40_path,
    bool mtp_stream_tap,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    bool prune_hq3,
    int max_seq_arg,
    const std::string& kv_mode,
    qwen4::paged_kv::KvStorageFormat kv_fmt,
    int max_sessions) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const auto t_boot0 = std::chrono::steady_clock::now();

    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    const int V         = model.lm_head.valid() ? static_cast<int>(model.lm_head.shape[0]) : 248320;
    const int chunk_max = 512;
    const int max_seq   = std::max(max_seq_arg, 4096);
    const bool use_paged = (kv_mode != "dense");

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, chunk_max, max_seq,
                    /*need_bf16_moe=*/(prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/true,
                    /*alloc_dense_qsa_kv=*/!use_paged) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::Q4sm120Mtp40Model mtp_model;
    qwen4::q4sm_final::Q4sm120Mtp40Runtime mtp_rt;
    if (!mtp40_path.empty()) {
        if (!mtp_model.load_from_file(mtp40_path)) return false;
        if (mtp_rt.allocate(std::min(max_seq, 16384), chunk_max) != cudaSuccess) return false;
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, chunk_max)) {
        rt.engram_pool = &engram_pool;
    }
    qwen4::q4sm_final::DefaultGpuSamplerAdapter sampler_adapter;
    rt.sampler_hook = sampler_adapter.make_hook();

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;

    qwen4::q4sm_final::LongCtxSessionAdapter longctx_adapter;
    if (use_paged) {
        if (longctx_adapter.init(model, rt, max_seq, chunk_max, kv_fmt, max_sessions, stream) != cudaSuccess) {
            cudaStreamDestroy(stream);
            return false;
        }
    }

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model          = &model;
    eng.rt             = &rt;
    eng.mtp_model      = mtp_model.loaded ? &mtp_model : nullptr;
    eng.mtp_rt         = mtp_model.loaded ? &mtp_rt : nullptr;
    eng.mtp_stream_tap = mtp_stream_tap;
    eng.prefill_mode   = prefill_mode;
    eng.prune_hq3      = prune_hq3;

    const bool has_ple = (engram_pool.is_open() && model.layers.size() > 1 && model.layers[1].has_ple);
    if (eng.capture_decode_graphs(has_ple, /*capture_t3=*/true, stream) != cudaSuccess ||
        rt.reset_states(stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        eng.destroy_graphs();
        cudaStreamDestroy(stream);
        return false;
    }

    __nv_bfloat16* d_R_pre = nullptr;
    if (cudaMalloc(&d_R_pre, static_cast<std::size_t>(chunk_max) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess) {
        eng.destroy_graphs();
        cudaStreamDestroy(stream);
        return false;
    }

    qwen4::drafter::CpuSuffixAutomaton sam(65536u);

    const auto t_boot1 = std::chrono::steady_clock::now();
    const double boot_s = std::chrono::duration<double>(t_boot1 - t_boot0).count();
    std::fprintf(
        stderr,
        "[DAEMON_READY] boot=%.2f s | layers=%zu | prefill=%s prune=%d | kv=%s(%s, gpu_pg=%d, host_pg=%d, idx=%d) "
        "| chunk=%d max_seq=%d sessions=%d | T1_graph=%d T3_graph=%d | PLE=%d (L1=%d MiB) | VRAM=%.2f GiB | VmHWM=%.1f MiB\n",
        boot_s, model.layers.size(), prefill_mode_name(prefill_mode), prune_hq3 ? 1 : 0,
        use_paged ? "paged" : "dense",
        use_paged ? qwen4::paged_kv::kv_format_name(kv_fmt) : "bf16",
        use_paged ? longctx_adapter.pool.cfg.kv_config.num_gpu_pages : 0,
        use_paged ? longctx_adapter.pool.cfg.kv_config.num_host_pages : 0,
        use_paged ? (longctx_adapter.has_all_indexers ? 1 : 0) : 0,
        chunk_max, max_seq, max_sessions, eng.t1_graphs_ready ? 1 : 0, eng.t3_graphs_ready ? 1 : 0,
        has_ple ? 1 : 0, engram_l1_mib, read_vram_used_gib(), read_vm_hwm_mib());
    std::fflush(stderr);

    std::printf("READY proto=2 max_seq=%d features=sampling,cancel,sessions\n", max_seq);
    std::fflush(stdout);

    // Dedicated stdin reader thread enables low-latency CANCEL/QUIT during active GPU decode.
    std::mutex q_mtx;
    std::condition_variable q_cv;
    std::deque<std::string> cmd_queue;
    std::atomic<bool> cancel_requested{false};
    std::atomic<bool> req_active{false};
    bool eof_or_quit = false;

    std::thread reader_thread([&]() {
        std::string raw;
        while (std::getline(std::cin, raw)) {
            while (!raw.empty() && (raw.back() == '\r' || raw.back() == '\n' || raw.back() == ' ' || raw.back() == '\t')) {
                raw.pop_back();
            }
            std::size_t lead = 0;
            while (lead < raw.size() && (raw[lead] == ' ' || raw[lead] == '\t')) ++lead;
            if (lead >= raw.size()) continue;
            if (lead > 0) raw.erase(0, lead);

            if (raw == "CANCEL" || raw.rfind("CANCEL ", 0) == 0) {
                if (req_active.load(std::memory_order_acquire)) {
                    cancel_requested.store(true, std::memory_order_release);
                }
                continue;
            }
            if (raw == "QUIT") {
                cancel_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(q_mtx);
                    eof_or_quit = true;
                }
                q_cv.notify_one();
                return;
            }
            {
                std::lock_guard<std::mutex> lk(q_mtx);
                cmd_queue.push_back(std::move(raw));
            }
            q_cv.notify_one();
        }
        cancel_requested.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(q_mtx);
            eof_or_quit = true;
        }
        q_cv.notify_one();
    });

    int req_counter = 0;
    while (true) {
        std::string line;
        {
            std::unique_lock<std::mutex> lk(q_mtx);
            q_cv.wait(lk, [&]() { return !cmd_queue.empty() || eof_or_quit; });
            if (cmd_queue.empty() && eof_or_quit) break;
            line = std::move(cmd_queue.front());
            cmd_queue.pop_front();
        }

        if (line == "PING") {
            std::printf("PONG\n");
            std::fflush(stdout);
            continue;
        }
        if (line == "STATS") {
            qwen4::q4sm_final::SessionPoolMetrics m{};
            if (rt.session_hook.get_stats != nullptr) {
                rt.session_hook.get_stats(rt.session_hook.ctx, &m);
            }
            std::printf(
                "STATS active_sessions=%d cached_prefixes=%d session_swaps=%llu prefix_cache_hits=%llu "
                "prefix_cache_misses=%llu free_gpu_kv_pages=%d free_host_kv_pages=%d kv_gpu_bytes=%zu kv_host_bytes=%zu\n",
                m.active_sessions, m.cached_prefixes,
                static_cast<unsigned long long>(m.session_swaps),
                static_cast<unsigned long long>(m.prefix_cache_hits),
                static_cast<unsigned long long>(m.prefix_cache_misses),
                m.free_gpu_kv_pages, m.free_host_kv_pages, m.total_gpu_bytes, m.total_host_bytes);
            std::fflush(stdout);
            continue;
        }

        std::istringstream iss(line);
        std::string cmd;
        iss >> cmd;

        if (cmd == "SESSION_DROP") {
            std::string sid;
            iss >> sid;
            if (sid.empty()) {
                std::printf("ERROR invalid_request detail=missing_session_id\n");
                std::fflush(stdout);
                continue;
            }
            if (rt.session_hook.drop_session != nullptr) {
                const cudaError_t derr = rt.session_hook.drop_session(rt.session_hook.ctx, sid.c_str());
                if (derr != cudaSuccess) {
                    std::printf("ERROR cuda_error detail=%s\n", cudaGetErrorString(derr));
                    std::fflush(stdout);
                    continue;
                }
            }
            std::printf("OK\n");
            std::fflush(stdout);
            continue;
        }

        if (cmd != "REQ" && cmd != "REQV2") {
            std::fprintf(stderr, "[DAEMON_WARN] unknown command: %s\n", cmd.c_str());
            std::fflush(stderr);
            std::printf("ERROR unknown_command cmd=%s\n", cmd.c_str());
            std::fflush(stdout);
            continue;
        }

        qwen4::q4sm_final::RequestOptions opts{};
        std::vector<int> prompt_ids;

        if (cmd == "REQ") {
            int req_max_tok = 0;
            int req_eos_id  = 248046;
            std::string req_spec_str;
            iss >> req_max_tok >> req_eos_id >> req_spec_str;
            std::string rest;
            std::getline(iss, rest);
            prompt_ids = parse_csv_ids(rest);
            opts.max_tokens = req_max_tok;
            opts.eos_ids    = {req_eos_id, 248044};
            opts.spec_mode  = qwen4::q4sm_final::SpecMode::SAM;
            (void)parse_spec_mode_str(req_spec_str, &opts.spec_mode);
        } else {
            // REQV2 <compact_json_meta> -- <csv_ids>
            const std::size_t body_start = line.find_first_not_of(" \t", 5u);
            const std::size_t sep_pos = (body_start != std::string::npos) ? line.find(" -- ", body_start) : std::string::npos;
            if (body_start == std::string::npos || sep_pos == std::string::npos) {
                std::printf("ERROR invalid_request detail=missing_reqv2_separator\n");
                std::fflush(stdout);
                continue;
            }
            const std::string meta_json = line.substr(body_start, sep_pos - body_start);
            const std::string csv_part  = line.substr(sep_pos + 4u);
            std::string parse_err;
            if (!parse_reqv2_json(meta_json, opts, parse_err)) {
                std::printf("ERROR invalid_request detail=%s\n", parse_err.c_str());
                std::fflush(stdout);
                continue;
            }
            prompt_ids = parse_csv_ids(csv_part);
        }

        ++req_counter;
        if (prompt_ids.empty() || opts.max_tokens <= 0) {
            std::printf("ERROR invalid_request prompt=%zu max_tokens=%d\n", prompt_ids.size(), opts.max_tokens);
            std::fflush(stdout);
            continue;
        }
        if (static_cast<int>(prompt_ids.size()) >= max_seq - 1) {
            std::printf("ERROR prompt_too_long prompt=%zu max_seq=%d\n", prompt_ids.size(), max_seq);
            std::fflush(stdout);
            continue;
        }
        {
            const char* bad_reason = nullptr;
            const auto sp = qwen4::q4sm_final::DefaultGpuSamplerAdapter::to_sampler_params(opts.sampling);
            if (!qwen4::sampler::validate_sampler_params(sp, &bad_reason)) {
                std::printf("ERROR invalid_sampling detail=%s\n", bad_reason ? bad_reason : "invalid");
                std::fflush(stdout);
                continue;
            }
        }

        cancel_requested.store(false, std::memory_order_release);
        req_active.store(true, std::memory_order_release);
        opts.cancel.flag = &cancel_requested;

        const auto st = qwen4::q4sm_final::execute_request(
            model, rt, eng, sam, d_R_pre, chunk_max, V,
            prompt_ids, opts, /*collect_itl=*/false,
            [](double prefill_ms) {
                std::printf("TTFT %.2f\n", prefill_ms);
                std::fflush(stdout);
            },
            [](int tok) -> bool {
                std::printf("TOKEN %d\n", tok);
                std::fflush(stdout);
                return true;
            },
            stream);

        req_active.store(false, std::memory_order_release);

        if (!st.ok) {
            std::printf("ERROR %s prompt=%zu max_seq=%d\n", st.error_code.c_str(), prompt_ids.size(), max_seq);
            std::fflush(stdout);
            continue;
        }

        std::printf(
            "DONE prefill_ms=%.2f decode_ms=%.2f gen=%zu tok_s=%.2f sam_acc=%d sam_tot=%d mtp_acc=%d mtp_tot=%d mtp_skip=%d prefix_matched=%d finish_reason=%s\n",
            st.prefill_ms, st.decode_ms, st.generated.size(), st.decode_tps,
            st.sam_accepted, st.sam_drafted, st.mtp_accepted, st.mtp_drafted, st.mtp_skipped,
            st.matched_prefix_tokens, qwen4::q4sm_final::finish_reason_name(st.finish_reason));
        std::fflush(stdout);

        std::fprintf(
            stderr,
            "[DAEMON_REQ #%d] prompt=%zu gen=%zu spec=%s finish=%s | TTFT=%.2f ms | Decode=%.2f tok/s (%.2f ms) "
            "| T1=%d T3=%d SAM=%d/%d MTP=%d/%d | EngramL1=%.1f%% | VRAM=%.2f GiB\n",
            req_counter, prompt_ids.size(), st.generated.size(), spec_mode_name(opts.spec_mode),
            qwen4::q4sm_final::finish_reason_name(st.finish_reason),
            st.prefill_ms, st.decode_tps, st.decode_ms,
            st.t1_steps, st.t3_steps, st.sam_accepted, st.sam_drafted, st.mtp_accepted, st.mtp_drafted,
            engram_pool.hit_rate_pct(), read_vram_used_gib());
        std::fflush(stderr);
    }

    if (reader_thread.joinable()) reader_thread.join();
    eng.destroy_graphs();
    cudaFree(d_R_pre);
    cudaStreamDestroy(stream);
    return true;
}

// =============================================================================
// Mode 2: Official 40L Benchmark Suite (--bench-pp, --bench-pp2, --bench-tg)
//   - Dynamic runtime GPU/L2 discovery (cold L2 flush >= max(64 MiB, 3x L2))
//   - Cold-start timing breakdown (weight load + runtime alloc + graph capture)
//   - Advancing d_pos TG benchmark + per-token ITL p50/p95/p99 + optional E2E path
//   - True per-launch cold-L2 measurement for blk.40 MTP Draft and KV-only graphs
// =============================================================================
bool run_official_bench(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    const std::string& mtp40_path,
    bool mtp_stream_tap,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    bool prune_hq3,
    int pp1,
    int pp2,
    int tg_len,
    bool bench_e2e,
    const std::string& kv_mode,
    qwen4::paged_kv::KvStorageFormat kv_fmt) {
    const auto t_cold0 = std::chrono::steady_clock::now();

    qwen4::hw::DeviceInfo dev_info{};
    if (qwen4::hw::query_device_info(&dev_info) != cudaSuccess) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev_info.device_id) != cudaSuccess) return false;

    const int max_pp  = std::max({pp1, pp2, 512});
    const int max_seq = std::max(max_pp + tg_len + 2048 + 64, 4096);
    const bool use_paged = (kv_mode == "paged") || (kv_mode == "auto" && max_seq > 8192);

    std::printf("================================================================================\n");
    std::printf("qwen4-sm120 BENCHMARK SUITE (Zero-cuBLAS, sm_120a)\n");
    std::printf("GPU   : %s (SM %d.%d, %d SMs, L2 %.1f MiB, Flush %.1f MiB, %.2f GiB VRAM)\n",
                prop.name, dev_info.cc_major, dev_info.cc_minor, dev_info.sm_count,
                dev_info.l2_bytes / (1024.0 * 1024.0),
                dev_info.recommended_l2_flush_bytes / (1024.0 * 1024.0),
                dev_info.total_global_mem / (1024.0 * 1024.0 * 1024.0));
    std::printf("Model : %s\n", model_path.c_str());
    if (!mtp40_path.empty()) std::printf("MTP40 : %s (stream_tap=%d)\n", mtp40_path.c_str(), mtp_stream_tap ? 1 : 0);
    std::printf("Mode  : prefill=%s | kv=%s(%s) | prune_hq3=%d | engram_l1=%d MiB | bench_e2e=%d\n",
                prefill_mode_name(prefill_mode), use_paged ? "paged" : "dense",
                use_paged ? qwen4::paged_kv::kv_format_name(kv_fmt) : "bf16",
                prune_hq3 ? 1 : 0, engram_l1_mib, bench_e2e ? 1 : 0);
    std::printf("================================================================================\n");

    const auto t_load0 = std::chrono::steady_clock::now();
    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;
    const auto t_load1 = std::chrono::steady_clock::now();
    const double weight_load_ms = std::chrono::duration<double, std::milli>(t_load1 - t_load0).count();

    std::printf("Loaded %zu layers (%zu tensors) | Weight Arena = %.3f GiB | Load = %.2f s\n",
                model.layers.size(), model.entries.size(),
                model.arena_bytes / (1024.0 * 1024.0 * 1024.0), weight_load_ms * 1e-3);

    const int chunk_max = std::min(max_pp, 512);
    const auto t_alloc0 = std::chrono::steady_clock::now();
    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, use_paged ? chunk_max : max_pp, max_seq,
                    /*need_bf16_moe=*/(prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/true,
                    /*alloc_dense_qsa_kv=*/!use_paged) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::Q4sm120Mtp40Model mtp_model;
    qwen4::q4sm_final::Q4sm120Mtp40Runtime mtp_rt;
    if (!mtp40_path.empty()) {
        if (!mtp_model.load_from_file(mtp40_path)) return false;
        if (mtp_rt.allocate(std::min(max_seq, 16384), chunk_max) != cudaSuccess) return false;
        std::printf("Loaded blk.40 MTP sidecar | Arena = %.2f MiB | RT = %.2f MiB\n",
                    mtp_model.raw.arena_bytes / (1024.0 * 1024.0),
                    mtp_rt.total_bytes / (1024.0 * 1024.0));
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, 512)) {
        rt.engram_pool = &engram_pool;
    }

    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) return false;

    qwen4::q4sm_final::LongCtxSessionAdapter longctx_adapter;
    if (use_paged) {
        if (longctx_adapter.init(model, rt, max_seq, chunk_max, kv_fmt, /*max_sessions=*/2, stream) != cudaSuccess) {
            cudaStreamDestroy(stream);
            return false;
        }
        auto* s0 = longctx_adapter.pool.find_session(qwen4::q4sm_final::LongCtxSessionAdapter::kStatelessSessionId);
        if (s0 == nullptr || longctx_adapter.pool.ensure_session_tokens(*s0, max_seq - 32, stream) != cudaSuccess) {
            cudaStreamDestroy(stream);
            return false;
        }
    }
    const auto t_alloc1 = std::chrono::steady_clock::now();
    const double runtime_alloc_ms = std::chrono::duration<double, std::milli>(t_alloc1 - t_alloc0).count();

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model          = &model;
    eng.rt             = &rt;
    eng.mtp_model      = mtp_model.loaded ? &mtp_model : nullptr;
    eng.mtp_rt         = mtp_model.loaded ? &mtp_rt : nullptr;
    eng.mtp_stream_tap = mtp_stream_tap;
    eng.prefill_mode   = prefill_mode;
    eng.prune_hq3      = prune_hq3;

    ColdL2Flusher flusher;
    if (flusher.init(dev_info) != cudaSuccess) {
        cudaStreamDestroy(stream);
        return false;
    }

    std::printf("VRAM Used: %.3f / %.2f GiB | State = %.1f MiB | Scratch = %.1f MiB | Host VmHWM = %.1f MiB\n",
                read_vram_used_gib(), dev_info.total_global_mem / (1024.0 * 1024.0 * 1024.0),
                rt.state_bytes / (1024.0 * 1024.0), rt.scratch_bytes / (1024.0 * 1024.0), read_vm_hwm_mib());

    // 1. Cold-L2 40L Prefill Benchmarks (chunked at chunk_max when paged so 128K uses constant workspace)
    const int pre_buf_toks = use_paged ? chunk_max : max_pp;
    __nv_bfloat16* d_R_pre = nullptr;
    if (cudaMalloc(&d_R_pre, static_cast<std::size_t>(pre_buf_toks) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess) {
        cudaStreamDestroy(stream);
        return false;
    }
    std::vector<int> bench_toks(static_cast<std::size_t>(max_pp));
    for (int i = 0; i < max_pp; ++i) bench_toks[i] = 1000 + (i * 13) % 50000;
    std::vector<int> pre_slice(bench_toks.begin(), bench_toks.begin() + pre_buf_toks);
    if (!model.lookup_embed_batch_to_hc(pre_slice, d_R_pre, stream)) {
        cudaFree(d_R_pre);
        cudaStreamDestroy(stream);
        return false;
    }

    auto run_pp_once = [&](int P) -> bool {
        if (!use_paged) {
            return eng.forward_layers_prefill(d_R_pre, P, 0, bench_toks.data(), stream) == cudaSuccess;
        }
        int pos = 0;
        while (pos < P) {
            const int cur = std::min(chunk_max, P - pos);
            if (eng.forward_layers_prefill(d_R_pre, cur, pos, bench_toks.data(), stream) != cudaSuccess) return false;
            pos += cur;
        }
        return true;
    };

    auto bench_pp = [&](int P) -> bool {
        if (P <= 0) return true;
        if (rt.reset_states(stream) != cudaSuccess) return false;
        if (!run_pp_once(P)) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        const int kTrials = (P > 8192) ? 3 : 5;
        std::vector<double> ms_list;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) != cudaSuccess || cudaEventCreate(&ev1) != cudaSuccess) {
            if (ev0) cudaEventDestroy(ev0);
            if (ev1) cudaEventDestroy(ev1);
            return false;
        }
        bool ok = true;
        for (int it = 0; it < kTrials && ok; ++it) {
            ok = (rt.reset_states(stream) == cudaSuccess) &&
                 (flusher.flush(stream) == cudaSuccess) &&
                 (cudaEventRecord(ev0, stream) == cudaSuccess) &&
                 run_pp_once(P) &&
                 (cudaEventRecord(ev1, stream) == cudaSuccess) &&
                 (cudaEventSynchronize(ev1) == cudaSuccess);
            float ms = 0.0f;
            if (ok) ok = (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess);
            if (ok) ms_list.push_back(static_cast<double>(ms));
        }
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        if (!ok || ms_list.empty()) return false;
        std::sort(ms_list.begin(), ms_list.end());
        const double med = ms_list[ms_list.size() / 2];
        std::printf("  [PREFILL] PP%-4d (40L, %s, Cold-L2 %.0fMiB) : %7.2f ms | %8.1f tok/s\n",
                    P, prefill_mode_name(prefill_mode),
                    flusher.flush_bytes / (1024.0 * 1024.0),
                    med, static_cast<double>(P) / (med * 1e-3));
        return true;
    };
    if (!bench_pp(pp1) || !bench_pp(pp2)) {
        cudaFree(d_R_pre);
        cudaStreamDestroy(stream);
        return false;
    }
    cudaFree(d_R_pre);

    // 2. Cold-L2 Split-2 Static CUDA Graph Decode & Speculative Verify Benchmarks
    if (tg_len > 0) {
        const bool has_ple = (engram_pool.is_open() && model.layers.size() > 1 && model.layers[1].has_ple);
        const auto t_cap0 = std::chrono::steady_clock::now();
        if (eng.capture_decode_graphs(has_ple, /*capture_t3=*/true, stream) != cudaSuccess) {
            cudaStreamDestroy(stream);
            return false;
        }
        const auto t_cap1 = std::chrono::steady_clock::now();
        const double graph_capture_ms = std::chrono::duration<double, std::milli>(t_cap1 - t_cap0).count();
        const double total_cold_ms = std::chrono::duration<double, std::milli>(t_cap1 - t_cold0).count();
        std::printf("  [STARTUP] Cold-Start Breakdown : load=%.1f ms | alloc=%.1f ms | graph_capture=%.1f ms | total=%.1f ms\n",
                    weight_load_ms, runtime_alloc_ms, graph_capture_ms, total_cold_ms);

        if (!model.lookup_embed_token_to_hc(1000, rt.d_R_t1, stream) ||
            !model.lookup_embed_batch_to_hc({1000, 1013, 1026}, rt.d_R_t3, stream)) {
            eng.destroy_graphs();
            cudaStreamDestroy(stream);
            return false;
        }

        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        std::vector<cudaEvent_t> step_ev(static_cast<std::size_t>(tg_len + 1), nullptr);
        for (int s = 0; s <= tg_len; ++s) CUDA_CHECK(cudaEventCreate(&step_ev[s]));
        int* h_pos_seq = nullptr;
        const int pos_seq_cap = std::max(tg_len, 64);
        if (cudaHostAlloc(&h_pos_seq, static_cast<std::size_t>(pos_seq_cap) * sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            for (auto ev : step_ev) if (ev) cudaEventDestroy(ev);
            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            eng.destroy_graphs();
            cudaStreamDestroy(stream);
            return false;
        }

        // Advancing d_pos Graph TG benchmark with per-token ITL telemetry
        for (int ctx_d : {0, 512, 2048}) {
            if (ctx_d + tg_len >= rt.max_seq) continue;
            CUDA_CHECK(rt.reset_states(stream));
            for (int s = 0; s < tg_len; ++s) h_pos_seq[s] = ctx_d + s;
            CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &h_pos_seq[0], sizeof(int), cudaMemcpyHostToDevice, stream));
            for (int w = 0; w < 5; ++w) {
                CUDA_CHECK(cudaGraphLaunch(eng.e_t1_l0, stream));
                CUDA_CHECK(cudaGraphLaunch(eng.e_t1_l1_39, stream));
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            CUDA_CHECK(flusher.flush(stream));
            CUDA_CHECK(cudaEventRecord(step_ev[0], stream));
            for (int s = 0; s < tg_len; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &h_pos_seq[s], sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(eng.e_t1_l0, stream));
                CUDA_CHECK(cudaGraphLaunch(eng.e_t1_l1_39, stream));
                CUDA_CHECK(cudaEventRecord(step_ev[s + 1], stream));
            }
            CUDA_CHECK(cudaEventSynchronize(step_ev[tg_len]));

            float total_ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&total_ms, step_ev[0], step_ev[tg_len]));
            std::vector<double> itl(static_cast<std::size_t>(tg_len));
            for (int s = 0; s < tg_len; ++s) {
                float step_ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&step_ms, step_ev[s], step_ev[s + 1]));
                itl[s] = static_cast<double>(step_ms);
            }
            std::sort(itl.begin(), itl.end());
            const double per_tok = static_cast<double>(total_ms) / tg_len;
            std::printf("  [DECODE ] TG%-3d d=%-4d..%-4d (40L+LM Graph%s) : %6.3f ms/tok | %6.2f tok/s | ITL p50=%.3f p95=%.3f p99=%.3f ms\n",
                        tg_len, ctx_d, ctx_d + tg_len - 1, prune_hq3 ? "+Prune2+1" : "",
                        per_tok, 1000.0 / per_tok,
                        percentile_sorted(itl, 0.50), percentile_sorted(itl, 0.95), percentile_sorted(itl, 0.99));
        }

        // Real End-to-End TG benchmark (real embedding H2D + Pool8 Engram PLE + Graph + D2H sync)
        if (bench_e2e) {
            const int e2e_ctx = 512;
            std::vector<int> e2e_hist(static_cast<std::size_t>(e2e_ctx + tg_len + 4), 1000);
            for (int i = 0; i < e2e_ctx; ++i) e2e_hist[i] = 1000 + (i * 17) % 50000;
            CUDA_CHECK(rt.reset_states(stream));
            CUDA_CHECK(flusher.flush(stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<double> e2e_itl;
            e2e_itl.reserve(static_cast<std::size_t>(tg_len));
            const auto te0 = std::chrono::steady_clock::now();
            for (int s = 0; s < tg_len; ++s) {
                const auto ts0 = std::chrono::steady_clock::now();
                int pred = 1000;
                const int pos = e2e_ctx + s;
                if (eng.step_t1_graph(e2e_hist[pos], pos, e2e_hist.data(), &pred, stream) != cudaSuccess) break;
                e2e_hist[pos + 1] = pred;
                const auto ts1 = std::chrono::steady_clock::now();
                e2e_itl.push_back(std::chrono::duration<double, std::milli>(ts1 - ts0).count());
            }
            const auto te1 = std::chrono::steady_clock::now();
            const double e2e_ms = std::chrono::duration<double, std::milli>(te1 - te0).count();
            std::sort(e2e_itl.begin(), e2e_itl.end());
            const double e2e_per_tok = (e2e_itl.empty()) ? 0.0 : (e2e_ms / static_cast<double>(e2e_itl.size()));
            std::printf("  [DEC_E2E] TG%-3d d=%-4d..%-4d (Embed+Engram+Graph+D2H): %6.3f ms/tok | %6.2f tok/s | ITL p50=%.3f p95=%.3f p99=%.3f ms\n",
                        static_cast<int>(e2e_itl.size()), e2e_ctx, e2e_ctx + static_cast<int>(e2e_itl.size()) - 1,
                        e2e_per_tok, (e2e_per_tok > 0.0) ? (1000.0 / e2e_per_tok) : 0.0,
                        percentile_sorted(e2e_itl, 0.50), percentile_sorted(e2e_itl, 0.95), percentile_sorted(e2e_itl, 0.99));
        }

        // Measure T=3 SAM Speculative Verify Graph latency (advancing d_pos across 32 steps)
        int ctx_d = 512;
        const int n_v = 32;
        for (int s = 0; s < n_v; ++s) h_pos_seq[s] = ctx_d + s * 3;
        CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &h_pos_seq[0], sizeof(int), cudaMemcpyHostToDevice, stream));
        for (int w = 0; w < 5; ++w) {
            CUDA_CHECK(cudaGraphLaunch(eng.e_t3_l0, stream));
            CUDA_CHECK(cudaGraphLaunch(eng.e_t3_l1_39, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(flusher.flush(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int s = 0; s < n_v; ++s) {
            CUDA_CHECK(cudaMemcpyAsync(rt.d_pos, &h_pos_seq[s], sizeof(int), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(eng.e_t3_l0, stream));
            CUDA_CHECK(cudaGraphLaunch(eng.e_t3_l1_39, stream));
        }
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms_t3 = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms_t3, ev0, ev1));
        const double t3_ms = static_cast<double>(ms_t3) / n_v;
        std::printf("  [VERIFY ] T=3 SAM Graph d=512 (40L+3xLM+3xArgmax)  : %6.3f ms/step | max 3-acc = %6.2f tok/s\n",
                    t3_ms, 3000.0 / t3_ms);

        // True per-launch Cold-L2 measurement for blk.40 MTP Draft & KV-only graphs
        if (eng.has_mtp40() && eng.mtp_graphs_ready) {
            constexpr int kMtpTrials = 16;
            for (int s = 0; s < kMtpTrials; ++s) h_pos_seq[s] = ctx_d + s;
            CUDA_CHECK(cudaMemcpyAsync(mtp_rt.d_mtp_pos, &h_pos_seq[0], sizeof(int), cudaMemcpyHostToDevice, stream));
            for (int w = 0; w < 5; ++w) CUDA_CHECK(cudaGraphLaunch(eng.e_mtp_draft, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<double> md_trials, mk_trials;
            md_trials.reserve(kMtpTrials);
            mk_trials.reserve(kMtpTrials);
            for (int s = 0; s < kMtpTrials; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(mtp_rt.d_mtp_pos, &h_pos_seq[s], sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(flusher.flush(stream));
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                CUDA_CHECK(cudaGraphLaunch(eng.e_mtp_draft, stream));
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                md_trials.push_back(static_cast<double>(ms));
            }
            for (int s = 0; s < kMtpTrials; ++s) {
                CUDA_CHECK(cudaMemcpyAsync(mtp_rt.d_mtp_pos, &h_pos_seq[s], sizeof(int), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(flusher.flush(stream));
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                CUDA_CHECK(cudaGraphLaunch(eng.e_mtp_kv, stream));
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                mk_trials.push_back(static_cast<double>(ms));
            }
            std::sort(md_trials.begin(), md_trials.end());
            std::sort(mk_trials.begin(), mk_trials.end());
            std::printf("  [MTP40  ] blk.40 Cold-L2 (per-launch flush, med16) : Draft = %6.3f ms | KV-only = %5.3f ms\n",
                        percentile_sorted(md_trials, 0.50), percentile_sorted(mk_trials, 0.50));
        }

        cudaFreeHost(h_pos_seq);
        for (auto ev : step_ev) if (ev) cudaEventDestroy(ev);
        cudaEventDestroy(ev0);
        cudaEventDestroy(ev1);
        eng.destroy_graphs();
    }

    std::printf("================================================================================\n");
    std::printf("Peak Host VmHWM = %.1f MiB | VRAM = %.3f GiB\n", read_vm_hwm_mib(), read_vram_used_gib());
    std::printf("================================================================================\n");
    cudaStreamDestroy(stream);
    return true;
}

// =============================================================================
// Mode 3b: --dump-equiv <prefix> (Prefill(T) vs T x Decode(1) Parity)
// =============================================================================
bool run_dump_equiv(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    bool prune_hq3,
    const std::vector<int>& prompt_ids_in,
    const std::string& prefix) {
    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    std::vector<int> ids = prompt_ids_in;
    if (ids.empty()) {
        ids.resize(64);
        for (int i = 0; i < 64; ++i) ids[i] = 100 + i * 7;
    }
    const int T = static_cast<int>(ids.size());
    const int L = static_cast<int>(model.layers.size());
    const int V = model.lm_head.valid() ? static_cast<int>(model.lm_head.shape[0]) : 248320;

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, std::max(T, 64), std::max(T + 32, 2048),
                    /*need_bf16_moe=*/(prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/false) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, std::max(T, 64))) {
        rt.engram_pool = &engram_pool;
    }

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model        = &model;
    eng.rt           = &rt;
    eng.prefill_mode = prefill_mode;
    eng.prune_hq3    = prune_hq3;

    __nv_bfloat16 *d_R_in = nullptr, *d_R_work = nullptr;
    float* d_logits_f32 = nullptr;
    if (cudaMalloc(&d_R_in, static_cast<std::size_t>(T) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_R_work, static_cast<std::size_t>(T) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_logits_f32, static_cast<std::size_t>(V) * sizeof(float)) != cudaSuccess) {
        if (d_logits_f32) cudaFree(d_logits_f32);
        if (d_R_work) cudaFree(d_R_work);
        if (d_R_in) cudaFree(d_R_in);
        return false;
    }
    if (!model.lookup_embed_batch_to_hc(ids, d_R_in, 0)) {
        cudaFree(d_logits_f32);
        cudaFree(d_R_work);
        cudaFree(d_R_in);
        return false;
    }

    const std::size_t gdn_elems = static_cast<std::size_t>(rt.num_gdn_layers) * 32u * 128u * 128u;

    auto run_and_save = [&](bool is_prefill, const std::string& out_npz) -> bool {
        if (rt.reset_states(0) != cudaSuccess) return false;
        if (cudaMemcpy(d_R_work, d_R_in,
                       static_cast<std::size_t>(T) * 8192u * sizeof(__nv_bfloat16),
                       cudaMemcpyDeviceToDevice) != cudaSuccess) {
            return false;
        }
        std::vector<float> logits_f32(static_cast<std::size_t>(T) * static_cast<std::size_t>(V));
        if (is_prefill) {
            if (eng.forward_layers_prefill(d_R_work, T, 0, ids.data(), 0) != cudaSuccess) return false;
            for (int t = 0; t < T; ++t) {
                if (eng.forward_lm_head_t1_f32_turbo(d_R_work + static_cast<std::size_t>(t) * 8192u, d_logits_f32, 0) != cudaSuccess) return false;
                if (cudaMemcpy(logits_f32.data() + static_cast<std::size_t>(t) * V,
                               d_logits_f32, static_cast<std::size_t>(V) * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            }
        } else {
            const bool has_ple = engram_pool.is_open();
            for (int t = 0; t < T; ++t) {
                __nv_bfloat16* rt_tok = d_R_work + static_cast<std::size_t>(t) * 8192u;
                if (has_ple) {
                    engram_pool.prefetch_async(ids.data(), t, 1);
                    if (engram_pool.wait_and_h2d(rt.d_ple_emb_t1, 1, 0) != cudaSuccess) return false;
                }
                int gi = 0, qi = 0;
                for (int il = 0; il < L; ++il) {
                    if (eng.forward_layer_t1_turbo(il, rt_tok, gi, qi, nullptr, t, has_ple, 0, nullptr) != cudaSuccess) return false;
                    if (model.layers[il].is_qsa) ++qi; else ++gi;
                }
                if (eng.forward_lm_head_t1_f32_turbo(rt_tok, d_logits_f32, 0) != cudaSuccess) return false;
                if (cudaMemcpy(logits_f32.data() + static_cast<std::size_t>(t) * V,
                               d_logits_f32, static_cast<std::size_t>(V) * sizeof(float),
                               cudaMemcpyDeviceToHost) != cudaSuccess) return false;
            }
        }
        std::vector<float> gdn_f32(gdn_elems);
        if (gdn_elems > 0) {
            if (cudaMemcpy(gdn_f32.data(), rt.gdn_states, gdn_elems * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess) return false;
        }
        std::vector<NpyBlob> blobs;
        blobs.push_back(make_npy_blob("logits", "<f4",
                                      {static_cast<std::size_t>(T), static_cast<std::size_t>(V)},
                                      logits_f32.data(), sizeof(float)));
        if (gdn_elems > 0) {
            blobs.push_back(make_npy_blob("gdn_states", "<f4",
                                          {static_cast<std::size_t>(rt.num_gdn_layers), 32u, 128u, 128u},
                                          gdn_f32.data(), sizeof(float)));
        }
        return write_npz_archive(out_npz, blobs);
    };

    const bool ok1 = run_and_save(true,  prefix + "_prefill.npz");
    const bool ok2 = run_and_save(false, prefix + "_decode.npz");
    cudaFree(d_logits_f32);
    cudaFree(d_R_in);
    cudaFree(d_R_work);
    std::fprintf(stderr,
                 "[DUMP_EQUIV_FINAL] mode=%s T=%d V=%d gdn_layers=%d -> %s_{prefill,decode}.npz (%s) | VmHWM=%.1f MiB\n",
                 prefill_mode_name(prefill_mode), T, V, rt.num_gdn_layers,
                 prefix.c_str(), (ok1 && ok2) ? "OK" : "FAIL", read_vm_hwm_mib());
    return ok1 && ok2;
}

// =============================================================================
// Mode 3: --dump-golden <out_dir> (Compact top64 + PPL + 40L Router Top-8)
// =============================================================================
bool run_dump_golden(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    bool prune_hq3,
    const std::vector<int>& prompt_ids,
    const std::string& out_dir) {
    if (prompt_ids.size() < 2) return false;
#if defined(__linux__)
    mkdir(out_dir.c_str(), 0755);
#endif
    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    const int T = static_cast<int>(prompt_ids.size());
    const int T_eval = T - 1;
    const int L = static_cast<int>(model.layers.size());
    const int V = model.lm_head.valid() ? static_cast<int>(model.lm_head.shape[0]) : 248320;

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, 64, std::max(T + 32, 2048), false, false) != cudaSuccess) return false;

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, 64)) {
        rt.engram_pool = &engram_pool;
    }

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model     = &model;
    eng.rt        = &rt;
    eng.prune_hq3 = prune_hq3;

    int* d_router_step = nullptr;
    float* d_logits_f32 = nullptr;
    if (cudaMalloc(&d_router_step, static_cast<std::size_t>(L) * 8u * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&d_logits_f32, static_cast<std::size_t>(V) * sizeof(float)) != cudaSuccess) {
        if (d_logits_f32) cudaFree(d_logits_f32);
        if (d_router_step) cudaFree(d_router_step);
        return false;
    }

    std::vector<std::int32_t> target_ids(T_eval);
    std::vector<float>        target_log_probs(T_eval);
    std::vector<std::int32_t> top64_ids(static_cast<std::size_t>(T_eval) * 64u);
    std::vector<float>        top64_log_probs(static_cast<std::size_t>(T_eval) * 64u);
    std::vector<float>        top64_logits(static_cast<std::size_t>(T_eval) * 64u);
    std::vector<float>        logsumexp(T_eval);
    std::vector<std::int32_t> router_top8(static_cast<std::size_t>(L) * static_cast<std::size_t>(T_eval) * 8u);
    std::vector<float>        h_logits_f32(static_cast<std::size_t>(V));
    std::vector<int>          h_router_step(static_cast<std::size_t>(L) * 8u);

    double total_nll = 0.0;
    int top1_hits = 0;
    if (rt.reset_states(0) != cudaSuccess) {
        cudaFree(d_logits_f32);
        cudaFree(d_router_step);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < T_eval; ++t) {
        if (!model.lookup_embed_token_to_hc(prompt_ids[t], rt.d_R_t1, 0)) {
            cudaFree(d_logits_f32); cudaFree(d_router_step); return false;
        }
        const bool has_ple = engram_pool.is_open();
        if (has_ple) {
            engram_pool.prefetch_async(prompt_ids.data(), t, 1);
            if (engram_pool.wait_and_h2d(rt.d_ple_emb_t1, 1, 0) != cudaSuccess) {
                cudaFree(d_logits_f32); cudaFree(d_router_step); return false;
            }
        }
        int gi = 0, qi = 0;
        for (int il = 0; il < L; ++il) {
            if (eng.forward_layer_t1_turbo(il, rt.d_R_t1, gi, qi, nullptr, t, has_ple, 0, d_router_step + il * 8) != cudaSuccess) {
                cudaFree(d_logits_f32); cudaFree(d_router_step); return false;
            }
            if (model.layers[il].is_qsa) ++qi; else ++gi;
        }
        if (eng.forward_lm_head_t1_f32_turbo(rt.d_R_t1, d_logits_f32, 0) != cudaSuccess ||
            cudaMemcpy(h_logits_f32.data(), d_logits_f32, static_cast<std::size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(h_router_step.data(), d_router_step, static_cast<std::size_t>(L) * 8u * sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaFree(d_logits_f32); cudaFree(d_router_step); return false;
        }

        for (int il = 0; il < L; ++il) {
            for (int k = 0; k < 8; ++k) {
                router_top8[(static_cast<std::size_t>(il) * T_eval + t) * 8u + k] = h_router_step[il * 8 + k];
            }
        }
        float max_v = -1e30f;
        for (int v = 0; v < V; ++v) if (h_logits_f32[v] > max_v) max_v = h_logits_f32[v];
        double sum_exp = 0.0;
        for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(h_logits_f32[v] - max_v));
        const double lse = static_cast<double>(max_v) + std::log(sum_exp);
        logsumexp[t] = static_cast<float>(lse);

        const int tid = prompt_ids[t + 1];
        target_ids[t] = tid;
        const double t_lp = static_cast<double>(h_logits_f32[tid]) - lse;
        target_log_probs[t] = static_cast<float>(t_lp);
        total_nll -= t_lp;

        std::vector<int> top_idx(64, 0);
        std::vector<float> top_val(64, -1e30f);
        for (int v = 0; v < V; ++v) {
            const float x = h_logits_f32[v];
            if (x > top_val[63]) {
                int pos = 63;
                while (pos > 0 && x > top_val[pos - 1]) {
                    top_val[pos] = top_val[pos - 1]; top_idx[pos] = top_idx[pos - 1]; --pos;
                }
                top_val[pos] = x; top_idx[pos] = v;
            }
        }
        if (top_idx[0] == tid) ++top1_hits;
        for (int k = 0; k < 64; ++k) {
            top64_ids[static_cast<std::size_t>(t) * 64u + k]       = top_idx[k];
            top64_logits[static_cast<std::size_t>(t) * 64u + k]    = top_val[k];
            top64_log_probs[static_cast<std::size_t>(t) * 64u + k] = static_cast<float>(static_cast<double>(top_val[k]) - lse);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ppl = std::exp(total_nll / static_cast<double>(T_eval));

    std::vector<std::int32_t> tok_i32(prompt_ids.begin(), prompt_ids.end());
    std::vector<NpyBlob> blobs;
    blobs.push_back(make_npy_blob("token_ids",        "<i4", {static_cast<std::size_t>(T)},           tok_i32.data(), sizeof(std::int32_t)));
    blobs.push_back(make_npy_blob("target_ids",       "<i4", {static_cast<std::size_t>(T_eval)},      target_ids.data(), sizeof(std::int32_t)));
    blobs.push_back(make_npy_blob("target_log_probs", "<f4", {static_cast<std::size_t>(T_eval)},      target_log_probs.data(), sizeof(float)));
    blobs.push_back(make_npy_blob("top64_ids",        "<i4", {static_cast<std::size_t>(T_eval), 64u}, top64_ids.data(), sizeof(std::int32_t)));
    blobs.push_back(make_npy_blob("top64_log_probs",  "<f4", {static_cast<std::size_t>(T_eval), 64u}, top64_log_probs.data(), sizeof(float)));
    blobs.push_back(make_npy_blob("top64_logits",     "<f4", {static_cast<std::size_t>(T_eval), 64u}, top64_logits.data(), sizeof(float)));
    blobs.push_back(make_npy_blob("logsumexp",        "<f4", {static_cast<std::size_t>(T_eval)},      logsumexp.data(), sizeof(float)));
    blobs.push_back(make_npy_blob("router_top8",      "<i4", {static_cast<std::size_t>(L), static_cast<std::size_t>(T_eval), 8u}, router_top8.data(), sizeof(std::int32_t)));

    const std::string npz_path = out_dir + "/golden.npz";
    const bool ok = write_npz_archive(npz_path, blobs);
    cudaFree(d_logits_f32);
    cudaFree(d_router_step);
    std::fprintf(stderr, "[DUMP_GOLDEN_FINAL] T=%d eval=%d L=%d | PPL=%.5f | Top1=%.2f%% | %.1f ms | VmHWM=%.1f MiB -> %s (%s)\n",
                 T, T_eval, L, ppl, 100.0 * top1_hits / T_eval, elapsed_ms, read_vm_hwm_mib(), npz_path.c_str(), ok ? "OK" : "FAIL");
    return ok;
}

// =============================================================================
// Mode 5: --eval-ppl (Streaming PPL & Top-1 Evaluator)
// =============================================================================
bool run_eval_ppl(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    bool prune_hq3,
    const std::vector<int>& all_ids,
    const std::string& eval_mode,
    int ctx_window) {
    if (all_ids.size() < 2) return false;
    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    const int L = static_cast<int>(model.layers.size());
    const int V = model.lm_head.valid() ? static_cast<int>(model.lm_head.shape[0]) : 248320;
    const int W = std::max(64, std::min(ctx_window, 4096));
    const int chunk_max = std::min(W, 512);
    const bool use_prefill = (eval_mode == "prefill");

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, chunk_max, W + 64,
                    /*need_bf16_moe=*/(use_prefill && prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/false) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, chunk_max)) {
        rt.engram_pool = &engram_pool;
    }
    qwen4::q4sm_final::DefaultGpuSamplerAdapter sampler_adapter;
    rt.sampler_hook = sampler_adapter.make_hook();

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model        = &model;
    eng.rt           = &rt;
    eng.prefill_mode = prefill_mode;
    eng.prune_hq3    = prune_hq3;

    float* d_logits_f32 = nullptr;
    __nv_bfloat16* d_R_pre = nullptr;
    if (cudaMalloc(&d_logits_f32, static_cast<std::size_t>(V) * sizeof(float)) != cudaSuccess) return false;
    if (use_prefill &&
        cudaMalloc(&d_R_pre, static_cast<std::size_t>(chunk_max) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess) {
        cudaFree(d_logits_f32);
        return false;
    }
    std::vector<float> h_logits(static_cast<std::size_t>(V));

    double total_nll = 0.0;
    std::int64_t total_eval = 0;
    std::int64_t total_top1 = 0;
    int num_windows = 0;

    const auto t0 = std::chrono::steady_clock::now();
    const int N_tot = static_cast<int>(all_ids.size());
    for (int win_start = 0; win_start + 1 < N_tot; win_start += W) {
        const int win_len = std::min(W, N_tot - win_start);
        const int eval_len = win_len - 1;
        if (eval_len <= 0) break;
        ++num_windows;
        if (rt.reset_states(0) != cudaSuccess) {
            if (d_R_pre) cudaFree(d_R_pre);
            cudaFree(d_logits_f32);
            return false;
        }
        const int* win_ptr = all_ids.data() + win_start;

        auto score_logits = [&](int target_id) {
            float max_v = -1e30f;
            int best_v = 0;
            for (int v = 0; v < V; ++v) {
                const float x = h_logits[v];
                if (x > max_v) { max_v = x; best_v = v; }
            }
            double sum_exp = 0.0;
            for (int v = 0; v < V; ++v) sum_exp += std::exp(static_cast<double>(h_logits[v] - max_v));
            const double lse = static_cast<double>(max_v) + std::log(sum_exp);
            total_nll -= (static_cast<double>(h_logits[target_id]) - lse);
            ++total_eval;
            if (best_v == target_id) ++total_top1;
        };

        if (!use_prefill) {
            const bool has_ple = engram_pool.is_open();
            for (int t = 0; t < eval_len; ++t) {
                if (!model.lookup_embed_token_to_hc(win_ptr[t], rt.d_R_t1, 0)) {
                    if (d_R_pre) cudaFree(d_R_pre);
                    cudaFree(d_logits_f32);
                    return false;
                }
                if (has_ple) {
                    engram_pool.prefetch_async(win_ptr, t, 1);
                    if (engram_pool.wait_and_h2d(rt.d_ple_emb_t1, 1, 0) != cudaSuccess) {
                        if (d_R_pre) cudaFree(d_R_pre);
                        cudaFree(d_logits_f32);
                        return false;
                    }
                }
                int gi = 0, qi = 0;
                for (int il = 0; il < L; ++il) {
                    if (eng.forward_layer_t1_turbo(il, rt.d_R_t1, gi, qi, nullptr, t, has_ple, 0, nullptr) != cudaSuccess) {
                        if (d_R_pre) cudaFree(d_R_pre);
                        cudaFree(d_logits_f32);
                        return false;
                    }
                    if (model.layers[il].is_qsa) ++qi; else ++gi;
                }
                if (eng.forward_lm_head_t1_f32_turbo(rt.d_R_t1, d_logits_f32, 0) != cudaSuccess ||
                    cudaMemcpy(h_logits.data(), d_logits_f32, static_cast<std::size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                    if (d_R_pre) cudaFree(d_R_pre);
                    cudaFree(d_logits_f32);
                    return false;
                }
                score_logits(win_ptr[t + 1]);
            }
        } else {
            int pos = 0;
            std::vector<int> slice;
            slice.reserve(static_cast<std::size_t>(chunk_max));
            while (pos < eval_len) {
                const int cur = std::min(chunk_max, eval_len - pos);
                slice.assign(win_ptr + pos, win_ptr + pos + cur);
                if (!model.lookup_embed_batch_to_hc(slice, d_R_pre, 0) ||
                    eng.forward_layers_prefill(d_R_pre, cur, pos, win_ptr, 0) != cudaSuccess) {
                    if (d_R_pre) cudaFree(d_R_pre);
                    cudaFree(d_logits_f32);
                    return false;
                }
                for (int j = 0; j < cur; ++j) {
                    if (eng.forward_lm_head_t1_f32_turbo(d_R_pre + static_cast<std::size_t>(j) * 8192u, d_logits_f32, 0) != cudaSuccess ||
                        cudaMemcpy(h_logits.data(), d_logits_f32, static_cast<std::size_t>(V) * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
                        if (d_R_pre) cudaFree(d_R_pre);
                        cudaFree(d_logits_f32);
                        return false;
                    }
                    score_logits(win_ptr[pos + j + 1]);
                }
                pos += cur;
            }
        }
        std::fprintf(stderr, "  [EVAL_PPL] window=%d (%lld/%d tokens) | running_PPL=%.5f | Top1=%.2f%%\n",
                     num_windows, static_cast<long long>(total_eval), N_tot - 1,
                     std::exp(total_nll / static_cast<double>(total_eval)),
                     100.0 * static_cast<double>(total_top1) / static_cast<double>(total_eval));
        std::fflush(stderr);
    }

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
    const double final_ppl = std::exp(total_nll / static_cast<double>(total_eval));
    const double final_top1 = 100.0 * static_cast<double>(total_top1) / static_cast<double>(total_eval);
    std::printf("EVAL_PPL mode=%s prefill=%s tokens=%lld windows=%d ctx=%d nll=%.6f ppl=%.5f top1=%.2f%% time_s=%.2f tok_s=%.1f vram_gib=%.3f vmhwm_mib=%.1f\n",
                eval_mode.c_str(), prefill_mode_name(prefill_mode),
                static_cast<long long>(total_eval), num_windows, W,
                total_nll / static_cast<double>(total_eval), final_ppl, final_top1,
                elapsed_s, static_cast<double>(total_eval) / std::max(elapsed_s, 1e-6),
                read_vram_used_gib(), read_vm_hwm_mib());
    std::fflush(stdout);
    if (d_R_pre) cudaFree(d_R_pre);
    cudaFree(d_logits_f32);
    return true;
}

// =============================================================================
// Mode 6: --dump-imatrix <out.npz> (Streaming WHT-64 Activation Hessian)
// =============================================================================
bool run_dump_imatrix(
    const std::string& model_path,
    const std::string& engram_path,
    int engram_l1_mib,
    qwen4::q4sm_final::PrefillMode prefill_mode,
    const std::vector<int>& all_ids,
    const std::string& out_npz,
    int ctx_window) {
    if (all_ids.size() < 64) return false;
    qwen4::q4sm::Q4sm120Model model;
    if (!model.load_from_file(model_path)) return false;

    const int L = static_cast<int>(model.layers.size());
    const int W = std::max(128, std::min(ctx_window, 2048));
    const int chunk_max = std::min(W, 512);

    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    if (rt.allocate(model, chunk_max, W + 64,
                    /*need_bf16_moe=*/(prefill_mode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
                    /*need_spec_t3=*/false) != cudaSuccess) {
        return false;
    }

    qwen4::q4sm_final::FinalEngramPoolL1 engram_pool;
    if (!engram_path.empty() && engram_pool.open_pool(engram_path, engram_l1_mib, chunk_max)) {
        rt.engram_pool = &engram_pool;
    }
    qwen4::q4sm_final::DefaultGpuSamplerAdapter sampler_adapter;
    rt.sampler_hook = sampler_adapter.make_hook();

    qwen4::q4sm_final::Q4sm120FinalEngine eng{};
    eng.model        = &model;
    eng.rt           = &rt;
    eng.prefill_mode = prefill_mode;

    __nv_bfloat16* d_R_pre = nullptr;
    float* d_imatrix = nullptr;
    if (cudaMalloc(&d_R_pre, static_cast<std::size_t>(chunk_max) * 8192u * sizeof(__nv_bfloat16)) != cudaSuccess ||
        cudaMalloc(&d_imatrix, static_cast<std::size_t>(L) * 2048u * sizeof(float)) != cudaSuccess ||
        cudaMemset(d_imatrix, 0, static_cast<std::size_t>(L) * 2048u * sizeof(float)) != cudaSuccess) {
        if (d_imatrix) cudaFree(d_imatrix);
        if (d_R_pre) cudaFree(d_R_pre);
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::int64_t total_toks = 0;
    const int N_tot = static_cast<int>(all_ids.size());
    std::vector<int> slice;
    slice.reserve(static_cast<std::size_t>(chunk_max));

    for (int win_start = 0; win_start < N_tot; win_start += W) {
        const int win_len = std::min(W, N_tot - win_start);
        if (win_len < 16) break;
        if (rt.reset_states(0) != cudaSuccess) {
            cudaFree(d_R_pre); cudaFree(d_imatrix); return false;
        }
        const int* win_ptr = all_ids.data() + win_start;
        int pos = 0;
        while (pos < win_len) {
            const int cur = std::min(chunk_max, win_len - pos);
            slice.assign(win_ptr + pos, win_ptr + pos + cur);
            if (!model.lookup_embed_batch_to_hc(slice, d_R_pre, 0) ||
                eng.forward_layers_prefill(d_R_pre, cur, pos, win_ptr, 0, d_imatrix) != cudaSuccess) {
                cudaFree(d_R_pre); cudaFree(d_imatrix); return false;
            }
            pos += cur;
            total_toks += cur;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_R_pre); cudaFree(d_imatrix); return false;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();

    std::vector<float> h_im(static_cast<std::size_t>(L) * 2048u);
    if (cudaMemcpy(h_im.data(), d_imatrix, h_im.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaFree(d_R_pre); cudaFree(d_imatrix); return false;
    }
    const float inv_n = 1.0f / static_cast<float>(std::max<std::int64_t>(total_toks, 1));
    double min_v = 1e30, max_v = 0.0, max_ratio = 0.0;
    for (int il = 0; il < L; ++il) {
        double lmin = 1e30, lmax = 0.0;
        for (int j = 0; j < 2048; ++j) {
            float v = h_im[static_cast<std::size_t>(il) * 2048u + j] * inv_n;
            h_im[static_cast<std::size_t>(il) * 2048u + j] = v;
            if (v > 0.0) { lmin = std::min(lmin, static_cast<double>(v)); lmax = std::max(lmax, static_cast<double>(v)); }
            min_v = std::min(min_v, static_cast<double>(v));
            max_v = std::max(max_v, static_cast<double>(v));
        }
        if (lmin > 0.0) max_ratio = std::max(max_ratio, lmax / lmin);
    }

    std::int64_t n_tok_i64 = total_toks;
    std::vector<NpyBlob> blobs;
    blobs.push_back(make_npy_blob("wht64_diag", "<f4", {static_cast<std::size_t>(L), 2048u}, h_im.data(), sizeof(float)));
    blobs.push_back(make_npy_blob("num_tokens", "<i8", {1u}, &n_tok_i64, sizeof(std::int64_t)));
    const bool ok = write_npz_archive(out_npz, blobs);

    std::fprintf(stderr,
                 "[DUMP_IMATRIX] L=%d tokens=%lld | %.2f s (%.1f tok/s) | diag=[%.3e..%.3e] max_layer_ratio=%.1fx | VmHWM=%.1f MiB -> %s (%s)\n",
                 L, static_cast<long long>(total_toks), elapsed_s, static_cast<double>(total_toks) / std::max(elapsed_s, 1e-6),
                 min_v, max_v, max_ratio, read_vm_hwm_mib(), out_npz.c_str(), ok ? "OK" : "FAIL");
    cudaFree(d_R_pre);
    cudaFree(d_imatrix);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const char* env_model_dir = std::getenv("QWEN4_MODEL_DIR");
    std::string model_path = (env_model_dir && env_model_dir[0] != '\0')
        ? (std::string(env_model_dir) + "/qwen4-35b-a3b.q4sm120")
        : std::string("./models/qwen4-35b-a3b.q4sm120");
    std::string engram_path;
    std::string mtp40_path;
    std::string prompt_ids_csv;
    std::string prompt_ids_file;
    std::string dump_equiv_prefix;
    std::string dump_golden_dir;
    std::string dump_imatrix_path;
    qwen4::q4sm_final::PrefillMode prefill_mode = qwen4::q4sm_final::PrefillMode::FP8_W4A16;
    qwen4::q4sm_final::SpecMode    spec_mode    = qwen4::q4sm_final::SpecMode::SAM;
    int engram_l1_mib   = 128;
    int max_tokens      = 0;
    int max_seq_arg     = 8192;
    int eos_id          = 248046;
    int bench_pp        = 0;
    int bench_pp2       = 0;
    int bench_tg        = 0;
    int eval_ppl_ctx    = 2048;
    bool daemon_mode    = false;
    bool stream_mode    = false;
    bool prune_hq3      = false;
    bool eval_ppl_mode  = false;
    bool mtp_stream_tap = true;
    bool bench_e2e      = false;
    int  max_sessions   = 4;
    std::string kv_mode = "auto";
    std::string kv_fmt_str = "fp8_e4m3";
    std::string eval_ppl_path = "decode";

    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        if (a == "-h" || a == "--help") {
            std::printf(
                "Usage: %s [options]\n"
                "  --model <path>           Path to .q4sm120 model (default: $QWEN4_MODEL_DIR/qwen4-35b-a3b.q4sm120 or ./models/qwen4-35b-a3b.q4sm120)\n"
                "  --engram <path>          Path to .engram4k PLE table\n"
                "  --engram-l1-mib <N>      Host L1 Engram cache size in MiB (default: 128)\n"
                "  --mtp40 <path>           Path to trained blk.40 MTP sidecar (.mtp40.q4sm120)\n"
                "  --mtp-stream-tap <0|1>   MTP input stream_tap mode (default: 1)\n"
                "  --daemon                 Persistent stdin/stdout daemon mode (proto=2: READY/PING/STATS/REQ/REQV2/CANCEL/QUIT)\n"
                "  --max-seq <N>            Max sequence length for KV cache (default: 8192; 131072 supported in paged mode)\n"
                "  --kv-mode <mode>         auto | paged | dense (default: auto; paged in daemon and max-seq > 8192)\n"
                "  --kv-format <fmt>        fp8_e4m3 | q4_0 | bf16 (default: fp8_e4m3)\n"
                "  --max-sessions <N>       Max concurrent hybrid sessions in pool (default: 4)\n"
                "  --prefill-mode <mode>    fp8_w4a16 | fp8 | bf16 (default: fp8_w4a16)\n"
                "  --spec <mode>            sam | off | mtp | hybrid | hybrid-adaptive (default: sam)\n"
                "  --prune-hq3              Enable optional HQ3 expert pruning during decode\n"
                "  --prompt-ids <csv>       Comma-separated prompt token IDs\n"
                "  --prompt-ids-file <path> File containing comma-separated prompt token IDs\n"
                "  --max-tokens <N>         Maximum generated tokens\n"
                "  --eos-id <id>            EOS token ID (default: 248046)\n"
                "  --stream                 Stream TOKEN <id> lines to stdout\n"
                "  --bench-pp <N>           Cold-L2 prefill benchmark length 1\n"
                "  --bench-pp2 <N>          Cold-L2 prefill benchmark length 2\n"
                "  --bench-tg <N>           Cold-L2 decode benchmark steps (advancing d_pos + ITL percentiles)\n"
                "  --bench-e2e              Also measure full end-to-end TG (Embed + Engram PLE + Graph + D2H)\n"
                "  --dump-equiv <prefix>    Dump prefill vs decode equivalence .npz pair\n"
                "  --dump-golden <dir>      Dump golden.npz verification archive\n"
                "  --dump-imatrix <npz>     Collect [40,2048] WHT-64 activation Hessian diagonal\n"
                "  --eval-ppl               Run streaming large-sample PPL on --prompt-ids-file\n"
                "  --eval-ppl-mode <m>      decode | prefill (default: decode)\n"
                "  --eval-ppl-ctx <N>       Context window per PPL chunk (default: 2048)\n",
                argv[0]);
            return 0;
        }
        if (a == "--model" && i + 1 < argc)                model_path        = argv[++i];
        else if (a == "--engram" && i + 1 < argc)          engram_path       = argv[++i];
        else if (a == "--engram-l1-mib" && i + 1 < argc)   engram_l1_mib     = std::atoi(argv[++i]);
        else if (a == "--mtp40" && i + 1 < argc)           mtp40_path        = argv[++i];
        else if (a == "--mtp-stream-tap" && i + 1 < argc)  mtp_stream_tap    = (std::atoi(argv[++i]) != 0);
        else if (a == "--prompt-ids" && i + 1 < argc)      prompt_ids_csv    = argv[++i];
        else if (a == "--prompt-ids-file" && i + 1 < argc) prompt_ids_file   = argv[++i];
        else if (a == "--dump-equiv" && i + 1 < argc)      dump_equiv_prefix = argv[++i];
        else if (a == "--dump-golden" && i + 1 < argc)     dump_golden_dir   = argv[++i];
        else if (a == "--dump-imatrix" && i + 1 < argc)    dump_imatrix_path = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc)      max_tokens        = std::atoi(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc)         max_seq_arg       = std::atoi(argv[++i]);
        else if (a == "--kv-mode" && i + 1 < argc)         kv_mode           = argv[++i];
        else if (a == "--kv-format" && i + 1 < argc)       kv_fmt_str        = argv[++i];
        else if (a == "--max-sessions" && i + 1 < argc)    max_sessions      = std::max(1, std::atoi(argv[++i]));
        else if (a == "--eos-id" && i + 1 < argc)          eos_id            = std::atoi(argv[++i]);
        else if (a == "--bench-pp" && i + 1 < argc)        bench_pp          = std::atoi(argv[++i]);
        else if (a == "--bench-pp2" && i + 1 < argc)       bench_pp2         = std::atoi(argv[++i]);
        else if (a == "--bench-tg" && i + 1 < argc)        bench_tg          = std::atoi(argv[++i]);
        else if (a == "--bench-e2e")                       bench_e2e         = true;
        else if (a == "--eval-ppl")                        eval_ppl_mode     = true;
        else if (a == "--eval-ppl-mode" && i + 1 < argc)   eval_ppl_path     = argv[++i];
        else if (a == "--eval-ppl-ctx" && i + 1 < argc)    eval_ppl_ctx      = std::atoi(argv[++i]);
        else if (a == "--daemon")                          daemon_mode       = true;
        else if (a == "--stream")                          stream_mode       = true;
        else if (a == "--prune-hq3")                       prune_hq3         = true;
        else if (a == "--prefill-mode" && i + 1 < argc) {
            std::string m(argv[++i]);
            if (m == "fp8")            prefill_mode = qwen4::q4sm_final::PrefillMode::FP8_FAST;
            else if (m == "fp8_w4a16") prefill_mode = qwen4::q4sm_final::PrefillMode::FP8_W4A16;
            else if (m == "bf16")      prefill_mode = qwen4::q4sm_final::PrefillMode::BF16_EXACT;
        } else if (a == "--spec" && i + 1 < argc) {
            std::string s(argv[++i]);
            (void)parse_spec_mode_str(s, &spec_mode);
        }
    }

    if (!prompt_ids_file.empty()) {
        std::ifstream ifs(prompt_ids_file);
        std::stringstream ss;
        ss << ifs.rdbuf();
        prompt_ids_csv = ss.str();
    }
    const std::vector<int> prompt_ids = parse_csv_ids(prompt_ids_csv);

    const auto kv_fmt = parse_kv_format_str(kv_fmt_str);

    if (daemon_mode) {
        return run_daemon(model_path, engram_path, engram_l1_mib, mtp40_path, mtp_stream_tap,
                          prefill_mode, prune_hq3, max_seq_arg, kv_mode, kv_fmt, max_sessions) ? 0 : 1;
    }
    if (!dump_imatrix_path.empty()) {
        return run_dump_imatrix(model_path, engram_path, engram_l1_mib, prefill_mode,
                                prompt_ids, dump_imatrix_path, eval_ppl_ctx) ? 0 : 1;
    }
    if (eval_ppl_mode) {
        return run_eval_ppl(model_path, engram_path, engram_l1_mib, prefill_mode, prune_hq3,
                            prompt_ids, eval_ppl_path, eval_ppl_ctx) ? 0 : 1;
    }
    if (!dump_equiv_prefix.empty()) {
        return run_dump_equiv(model_path, engram_path, engram_l1_mib, prefill_mode, prune_hq3,
                              prompt_ids, dump_equiv_prefix) ? 0 : 1;
    }
    if (!dump_golden_dir.empty()) {
        return run_dump_golden(model_path, engram_path, engram_l1_mib, prune_hq3,
                               prompt_ids, dump_golden_dir) ? 0 : 1;
    }
    if (bench_pp > 0 || bench_pp2 > 0 || bench_tg > 0) {
        return run_official_bench(model_path, engram_path, engram_l1_mib, mtp40_path, mtp_stream_tap,
                                  prefill_mode, prune_hq3, bench_pp, bench_pp2, bench_tg, bench_e2e,
                                  kv_mode, kv_fmt) ? 0 : 1;
    }
    if (!prompt_ids.empty()) {
        const int mt = (max_tokens > 0) ? max_tokens : 64;
        return run_live_generate(model_path, engram_path, engram_l1_mib, mtp40_path, mtp_stream_tap,
                                 prefill_mode, spec_mode, prune_hq3, kv_mode, kv_fmt, max_sessions,
                                 prompt_ids, mt, eos_id, stream_mode) ? 0 : 1;
    }

    std::fprintf(stderr, "No action specified. Run with --help for options.\n");
    return 1;
}
