#include "qwen4_sm120/q4sm120_api.h"

#include "engine/longctx_adapter.cuh"
#include "engine/request_runner.cuh"
#include "engine/sampler_adapter.cuh"
#include "q4sm120_final_engine.cuh"
#include "qwen4_sm120/common.cuh"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_err_msg;

void set_last_error(const std::string& msg) {
    g_last_err_msg = msg;
}

q4sm120_status_t map_cuda_error(cudaError_t err) {
    if (err == cudaSuccess) return Q4SM120_OK;
    if (err == cudaErrorMemoryAllocation) return Q4SM120_ERR_OOM;
    if (err == cudaErrorInvalidValue) return Q4SM120_ERR_INVALID_ARG;
    return Q4SM120_ERR_CUDA;
}

qwen4::q4sm_final::PrefillMode to_cpp_prefill(q4sm120_prefill_mode_t m) {
    switch (m) {
        case Q4SM120_PREFILL_FP8_FAST:   return qwen4::q4sm_final::PrefillMode::FP8_FAST;
        case Q4SM120_PREFILL_BF16_EXACT: return qwen4::q4sm_final::PrefillMode::BF16_EXACT;
        case Q4SM120_PREFILL_FP8_W4A16:
        default:                         return qwen4::q4sm_final::PrefillMode::FP8_W4A16;
    }
}

qwen4::q4sm_final::SpecMode to_cpp_spec(int32_t s) {
    switch (s) {
        case Q4SM120_SPEC_OFF:             return qwen4::q4sm_final::SpecMode::OFF;
        case Q4SM120_SPEC_HYBRID:          return qwen4::q4sm_final::SpecMode::HYBRID;
        case Q4SM120_SPEC_MTP:             return qwen4::q4sm_final::SpecMode::MTP;
        case Q4SM120_SPEC_HYBRID_ADAPTIVE: return qwen4::q4sm_final::SpecMode::HYBRID_ADAPTIVE;
        case Q4SM120_SPEC_SAM:
        default:                           return qwen4::q4sm_final::SpecMode::SAM;
    }
}

q4sm120_finish_reason_t to_c_finish_reason(qwen4::q4sm_final::FinishReason r) {
    switch (r) {
        case qwen4::q4sm_final::FinishReason::STOP:      return Q4SM120_FINISH_STOP;
        case qwen4::q4sm_final::FinishReason::LENGTH:    return Q4SM120_FINISH_LENGTH;
        case qwen4::q4sm_final::FinishReason::CANCELLED: return Q4SM120_FINISH_CANCELLED;
        case qwen4::q4sm_final::FinishReason::ERROR:
        default:                                         return Q4SM120_FINISH_ERROR;
    }
}

}  // namespace

struct q4sm120_engine {
    std::mutex                             exec_mtx;
    std::atomic<bool>                      cancel_flag{false};
    int                                    device_id = 0;
    int                                    chunk_max = 512;
    int                                    vocab_size = 248320;
    double                                 boot_seconds = 0.0;
    qwen4::q4sm_final::SpecMode            default_spec = qwen4::q4sm_final::SpecMode::SAM;
    qwen4::q4sm::Q4sm120Model              model;
    qwen4::q4sm_final::Q4sm120FinalRuntime rt;
    qwen4::q4sm_final::Q4sm120Mtp40Model   mtp_model;
    qwen4::q4sm_final::Q4sm120Mtp40Runtime mtp_rt;
    qwen4::q4sm_final::FinalEngramPoolL1          engram_pool;
    qwen4::q4sm_final::DefaultGpuSamplerAdapter   sampler_adapter;
    qwen4::q4sm_final::LongCtxSessionAdapter      longctx_adapter;
    qwen4::q4sm_final::Q4sm120FinalEngine         eng{};
    qwen4::drafter::CpuSuffixAutomaton     sam{65536u};
    cudaStream_t                           stream = nullptr;
    __nv_bfloat16*                         d_R_pre = nullptr;

    ~q4sm120_engine() {
        eng.destroy_graphs();
        if (d_R_pre) { cudaFree(d_R_pre); d_R_pre = nullptr; }
        if (stream)  { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

extern "C" {

void q4sm120_engine_config_init(q4sm120_engine_config_t* cfg) {
    if (!cfg) return;
    std::memset(cfg, 0, sizeof(*cfg));
    cfg->struct_size       = static_cast<uint32_t>(sizeof(*cfg));
    cfg->engram_l1_mib     = 128;
    cfg->max_seq           = 8192;
    cfg->chunk_max         = 512;
    cfg->device_id         = -1;
    cfg->prefill_mode      = Q4SM120_PREFILL_FP8_W4A16;
    cfg->default_spec_mode = Q4SM120_SPEC_SAM;
    cfg->prune_hq3         = 0;
    cfg->mtp_stream_tap    = 1;
}

void q4sm120_sampling_params_init(q4sm120_sampling_params_t* params) {
    if (!params) return;
    params->temperature        = 0.0f;
    params->top_k              = 0;
    params->top_p              = 1.0f;
    params->min_p              = 0.0f;
    params->repetition_penalty = 1.0f;
    params->repetition_window  = 64;
    params->seed               = 42ULL;
}

void q4sm120_generate_request_init(q4sm120_generate_request_t* req) {
    if (!req) return;
    std::memset(req, 0, sizeof(*req));
    req->struct_size = static_cast<uint32_t>(sizeof(*req));
    req->max_tokens  = 128;
    req->spec_mode   = -1;
    q4sm120_sampling_params_init(&req->sampling);
}

q4sm120_status_t q4sm120_query_device_info(int32_t device_id, q4sm120_device_info_t* out_info) {
    if (!out_info) {
        set_last_error("out_info is null");
        return Q4SM120_ERR_INVALID_ARG;
    }
    qwen4::hw::DeviceInfo info{};
    const cudaError_t err = qwen4::hw::query_device_info(&info, device_id);
    if (err != cudaSuccess) {
        set_last_error(cudaGetErrorString(err));
        return map_cuda_error(err);
    }
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        free_b = 0;
        total_b = info.total_global_mem;
    }
    out_info->device_id                  = info.device_id;
    out_info->sm_count                   = info.sm_count;
    out_info->cc_major                   = info.cc_major;
    out_info->cc_minor                   = info.cc_minor;
    out_info->l2_bytes                   = static_cast<uint64_t>(info.l2_bytes);
    out_info->total_vram_bytes           = static_cast<uint64_t>(total_b);
    out_info->free_vram_bytes            = static_cast<uint64_t>(free_b);
    out_info->recommended_l2_flush_bytes = static_cast<uint64_t>(info.recommended_l2_flush_bytes);
    return Q4SM120_OK;
}

q4sm120_status_t q4sm120_engine_create(
    const q4sm120_engine_config_t* cfg,
    q4sm120_engine_t** out_engine) {
    if (!cfg || !out_engine || !cfg->model_path || cfg->model_path[0] == '\0') {
        set_last_error("invalid config or missing model_path");
        return Q4SM120_ERR_INVALID_ARG;
    }
    *out_engine = nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    std::unique_ptr<q4sm120_engine> handle(new (std::nothrow) q4sm120_engine());
    if (!handle) {
        set_last_error("host OOM allocating engine handle");
        return Q4SM120_ERR_OOM;
    }

    if (cfg->device_id >= 0) {
        const cudaError_t derr = cudaSetDevice(cfg->device_id);
        if (derr != cudaSuccess) {
            set_last_error(cudaGetErrorString(derr));
            return map_cuda_error(derr);
        }
        handle->device_id = cfg->device_id;
    } else {
        int cur_dev = 0;
        const cudaError_t derr = cudaGetDevice(&cur_dev);
        if (derr != cudaSuccess) {
            set_last_error(cudaGetErrorString(derr));
            return map_cuda_error(derr);
        }
        handle->device_id = cur_dev;
    }

    if (!handle->model.load_from_file(cfg->model_path)) {
        set_last_error(std::string("failed to load model: ") + cfg->model_path);
        return Q4SM120_ERR_IO;
    }

    handle->vocab_size   = handle->model.lm_head.valid() ? static_cast<int>(handle->model.lm_head.shape[0]) : 248320;
    handle->chunk_max    = (cfg->chunk_max > 0) ? cfg->chunk_max : 512;
    const int max_seq    = (cfg->max_seq > 0) ? cfg->max_seq : 8192;
    const auto pmode     = to_cpp_prefill(cfg->prefill_mode);
    handle->default_spec = to_cpp_spec(static_cast<int32_t>(cfg->default_spec_mode));

    {
        const cudaError_t rerr = handle->rt.allocate(
            handle->model, handle->chunk_max, max_seq,
            /*need_bf16_moe=*/(pmode == qwen4::q4sm_final::PrefillMode::BF16_EXACT),
            /*need_spec_t3=*/true,
            /*alloc_dense_qsa_kv=*/false);
        if (rerr != cudaSuccess) {
            set_last_error(std::string("runtime allocation failed: ") + cudaGetErrorString(rerr));
            return map_cuda_error(rerr);
        }
    }

    if (cfg->mtp40_path && cfg->mtp40_path[0] != '\0') {
        if (!handle->mtp_model.load_from_file(cfg->mtp40_path)) {
            set_last_error(std::string("failed to load MTP sidecar: ") + cfg->mtp40_path);
            return Q4SM120_ERR_IO;
        }
        const cudaError_t merr = handle->mtp_rt.allocate(max_seq, handle->chunk_max);
        if (merr != cudaSuccess) {
            set_last_error(std::string("MTP runtime allocation failed: ") + cudaGetErrorString(merr));
            return map_cuda_error(merr);
        }
    }

    if (cfg->engram_path && cfg->engram_path[0] != '\0') {
        const int l1_mib = (cfg->engram_l1_mib >= 0) ? cfg->engram_l1_mib : 128;
        if (!handle->engram_pool.open_pool(cfg->engram_path, l1_mib, handle->chunk_max)) {
            set_last_error(std::string("failed to open engram pool: ") + cfg->engram_path);
            return Q4SM120_ERR_ENGRAM_IO;
        }
        handle->rt.engram_pool = &handle->engram_pool;
    }

    handle->rt.sampler_hook  = handle->sampler_adapter.make_hook();
    handle->eng.model          = &handle->model;
    handle->eng.rt             = &handle->rt;
    handle->eng.mtp_model      = handle->mtp_model.loaded ? &handle->mtp_model : nullptr;
    handle->eng.mtp_rt         = handle->mtp_model.loaded ? &handle->mtp_rt : nullptr;
    handle->eng.mtp_stream_tap = (cfg->mtp_stream_tap != 0);
    handle->eng.prefill_mode   = pmode;
    handle->eng.prune_hq3      = (cfg->prune_hq3 != 0);

    {
        const cudaError_t serr = cudaStreamCreate(&handle->stream);
        if (serr != cudaSuccess) {
            set_last_error(cudaGetErrorString(serr));
            return map_cuda_error(serr);
        }
    }

    {
        auto kv_fmt = (max_seq > 65536)
            ? qwen4::paged_kv::KvStorageFormat::Q4_0
            : qwen4::paged_kv::KvStorageFormat::FP8_E4M3;
        if (const char* env_fmt = std::getenv("QWEN4_KV_FORMAT")) {
            if (std::strcmp(env_fmt, "q4_0") == 0 || std::strcmp(env_fmt, "q4") == 0) {
                kv_fmt = qwen4::paged_kv::KvStorageFormat::Q4_0;
            } else if (std::strcmp(env_fmt, "bf16") == 0) {
                kv_fmt = qwen4::paged_kv::KvStorageFormat::BF16;
            } else if (std::strcmp(env_fmt, "fp8_e4m3") == 0 || std::strcmp(env_fmt, "fp8") == 0) {
                kv_fmt = qwen4::paged_kv::KvStorageFormat::FP8_E4M3;
            }
        }
        const cudaError_t lerr = handle->longctx_adapter.init(
            handle->model, handle->rt, max_seq, handle->chunk_max,
            kv_fmt, /*max_sessions=*/4, handle->stream);
        if (lerr != cudaSuccess) {
            set_last_error(std::string("paged KV + session pool init failed: ") + cudaGetErrorString(lerr));
            return map_cuda_error(lerr);
        }
    }

    const bool has_ple = (handle->engram_pool.is_open() &&
                          handle->model.layers.size() > 1 &&
                          handle->model.layers[1].has_ple);
    {
        const cudaError_t gerr = handle->eng.capture_decode_graphs(has_ple, /*capture_t3=*/true, handle->stream);
        if (gerr != cudaSuccess) {
            set_last_error(std::string("CUDA Graph capture failed: ") + cudaGetErrorString(gerr));
            return map_cuda_error(gerr);
        }
        const cudaError_t rerr = handle->rt.reset_states(handle->stream);
        if (rerr != cudaSuccess) {
            set_last_error(cudaGetErrorString(rerr));
            return map_cuda_error(rerr);
        }
        const cudaError_t yerr = cudaStreamSynchronize(handle->stream);
        if (yerr != cudaSuccess) {
            set_last_error(cudaGetErrorString(yerr));
            return map_cuda_error(yerr);
        }
    }

    {
        const cudaError_t perr = cudaMalloc(
            &handle->d_R_pre, static_cast<std::size_t>(handle->chunk_max) * 8192u * sizeof(__nv_bfloat16));
        if (perr != cudaSuccess) {
            set_last_error(std::string("prefill buffer cudaMalloc failed: ") + cudaGetErrorString(perr));
            return map_cuda_error(perr);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    handle->boot_seconds = std::chrono::duration<double>(t1 - t0).count();
    *out_engine = handle.release();
    return Q4SM120_OK;
}

void q4sm120_engine_destroy(q4sm120_engine_t* engine) {
    if (!engine) return;
    engine->cancel_flag.store(true, std::memory_order_release);
    std::lock_guard<std::mutex> lk(engine->exec_mtx);
    delete engine;
}

void q4sm120_engine_cancel(q4sm120_engine_t* engine) {
    if (!engine) return;
    engine->cancel_flag.store(true, std::memory_order_release);
}

q4sm120_status_t q4sm120_engine_generate_stream(
    q4sm120_engine_t* engine,
    const q4sm120_generate_request_t* req,
    q4sm120_token_callback_t on_token,
    q4sm120_ttft_callback_t on_ttft,
    void* user_data,
    q4sm120_generate_stats_t* out_stats) {
    if (!engine || !req || !req->prompt_ids || req->prompt_len <= 0 || req->max_tokens <= 0) {
        set_last_error("invalid generation request");
        return Q4SM120_ERR_INVALID_ARG;
    }

    std::lock_guard<std::mutex> lk(engine->exec_mtx);
    engine->cancel_flag.store(false, std::memory_order_release);

    const cudaError_t dev_err = cudaSetDevice(engine->device_id);
    if (dev_err != cudaSuccess) {
        set_last_error(cudaGetErrorString(dev_err));
        return map_cuda_error(dev_err);
    }

    std::vector<int> prompt_ids(req->prompt_ids, req->prompt_ids + req->prompt_len);
    qwen4::q4sm_final::RequestOptions opts{};
    opts.max_tokens = req->max_tokens;
    opts.spec_mode  = (req->spec_mode < 0) ? engine->default_spec : to_cpp_spec(req->spec_mode);
    if (req->eos_ids && req->num_eos_ids > 0) {
        opts.eos_ids.assign(req->eos_ids, req->eos_ids + req->num_eos_ids);
    }
    opts.sampling.temperature        = req->sampling.temperature;
    opts.sampling.top_k              = req->sampling.top_k;
    opts.sampling.top_p              = req->sampling.top_p;
    opts.sampling.min_p              = req->sampling.min_p;
    opts.sampling.repetition_penalty = req->sampling.repetition_penalty;
    opts.sampling.repetition_window  = (req->sampling.repetition_window > 0) ? req->sampling.repetition_window : 64;
    opts.sampling.seed               = req->sampling.seed;
    if (req->session_id && req->session_id[0] != '\0') {
        opts.session_id = req->session_id;
    }
    opts.cancel.flag = &engine->cancel_flag;

    const auto st = qwen4::q4sm_final::execute_request(
        engine->model, engine->rt, engine->eng, engine->sam,
        engine->d_R_pre, engine->chunk_max, engine->vocab_size,
        prompt_ids, opts, /*collect_itl=*/false,
        [&](double ttft_ms) {
            if (on_ttft) on_ttft(ttft_ms, user_data);
        },
        [&](int tok_id) -> bool {
            if (on_token) return on_token(static_cast<int32_t>(tok_id), user_data) != 0;
            return true;
        },
        engine->stream);

    if (out_stats) {
        out_stats->prefill_ms       = st.prefill_ms;
        out_stats->decode_ms        = st.decode_ms;
        out_stats->decode_tps       = st.decode_tps;
        out_stats->generated_tokens = static_cast<int32_t>(st.generated.size());
        out_stats->t1_steps         = st.t1_steps;
        out_stats->t3_steps         = st.t3_steps;
        out_stats->sam_accepted     = st.sam_accepted;
        out_stats->sam_drafted      = st.sam_drafted;
        out_stats->mtp_accepted     = st.mtp_accepted;
        out_stats->mtp_drafted      = st.mtp_drafted;
        out_stats->mtp_skipped      = st.mtp_skipped;
        out_stats->finish_reason    = to_c_finish_reason(st.finish_reason);
    }

    if (!st.ok) {
        set_last_error(st.error_code + ": " + st.error_detail);
        if (st.error_code == "prompt_too_long") return Q4SM120_ERR_PROMPT_TOO_LONG;
        if (st.error_code == "engram_io_error") return Q4SM120_ERR_ENGRAM_IO;
        if (st.error_code == "embed_io_error")  return Q4SM120_ERR_IO;
        if (st.error_code == "invalid_request") return Q4SM120_ERR_INVALID_ARG;
        if (st.cuda_err != cudaSuccess)         return map_cuda_error(st.cuda_err);
        return Q4SM120_ERR_INTERNAL;
    }
    if (st.finish_reason == qwen4::q4sm_final::FinishReason::CANCELLED) {
        return Q4SM120_ERR_CANCELLED;
    }
    return Q4SM120_OK;
}

q4sm120_status_t q4sm120_engine_drop_session(q4sm120_engine_t* engine, const char* session_id) {
    if (!engine || !session_id || session_id[0] == '\0') {
        set_last_error("invalid engine or session_id");
        return Q4SM120_ERR_INVALID_ARG;
    }
    std::lock_guard<std::mutex> lk(engine->exec_mtx);
    if (engine->rt.session_hook.drop_session != nullptr) {
        const cudaError_t err = engine->rt.session_hook.drop_session(engine->rt.session_hook.ctx, session_id);
        if (err != cudaSuccess) {
            set_last_error(cudaGetErrorString(err));
            return map_cuda_error(err);
        }
    }
    return Q4SM120_OK;
}

q4sm120_status_t q4sm120_engine_get_session_stats(
    const q4sm120_engine_t* engine,
    q4sm120_session_stats_t* out_stats) {
    if (!engine || !out_stats) {
        set_last_error("invalid engine or out_stats");
        return Q4SM120_ERR_INVALID_ARG;
    }
    std::memset(out_stats, 0, sizeof(*out_stats));
    if (engine->rt.session_hook.get_stats != nullptr) {
        qwen4::q4sm_final::SessionPoolMetrics m{};
        engine->rt.session_hook.get_stats(engine->rt.session_hook.ctx, &m);
        out_stats->active_sessions     = m.active_sessions;
        out_stats->cached_prefixes     = m.cached_prefixes;
        out_stats->free_gpu_kv_pages   = m.free_gpu_kv_pages;
        out_stats->free_host_kv_pages  = m.free_host_kv_pages;
        out_stats->kv_gpu_bytes        = static_cast<uint64_t>(m.total_gpu_bytes);
        out_stats->kv_host_bytes       = static_cast<uint64_t>(m.total_host_bytes);
        out_stats->session_swaps       = m.session_swaps;
        out_stats->prefix_cache_hits   = m.prefix_cache_hits;
        out_stats->prefix_cache_misses = m.prefix_cache_misses;
    }
    return Q4SM120_OK;
}

int32_t q4sm120_engine_max_seq(const q4sm120_engine_t* engine) {
    return engine ? static_cast<int32_t>(engine->rt.max_seq) : 0;
}

int32_t q4sm120_engine_vocab_size(const q4sm120_engine_t* engine) {
    return engine ? static_cast<int32_t>(engine->vocab_size) : 0;
}

double q4sm120_engine_boot_seconds(const q4sm120_engine_t* engine) {
    return engine ? engine->boot_seconds : 0.0;
}

const char* q4sm120_status_string(q4sm120_status_t status) {
    switch (status) {
        case Q4SM120_OK:                  return "OK";
        case Q4SM120_ERR_INVALID_ARG:     return "INVALID_ARG";
        case Q4SM120_ERR_IO:              return "IO_ERROR";
        case Q4SM120_ERR_OOM:             return "OUT_OF_MEMORY";
        case Q4SM120_ERR_CUDA:            return "CUDA_ERROR";
        case Q4SM120_ERR_PROMPT_TOO_LONG: return "PROMPT_TOO_LONG";
        case Q4SM120_ERR_CANCELLED:       return "CANCELLED";
        case Q4SM120_ERR_ENGRAM_IO:       return "ENGRAM_IO_ERROR";
        case Q4SM120_ERR_NOT_READY:       return "NOT_READY";
        case Q4SM120_ERR_INTERNAL:
        default:                          return "INTERNAL_ERROR";
    }
}

const char* q4sm120_last_error_message(void) {
    return g_last_err_msg.c_str();
}

}  // extern "C"
