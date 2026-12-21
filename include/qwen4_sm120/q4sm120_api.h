#ifndef QWEN4_SM120_Q4SM120_API_H
#define QWEN4_SM120_Q4SM120_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  if defined(Q4SM120_BUILD_SHARED)
#    define Q4SM120_API __declspec(dllexport)
#  else
#    define Q4SM120_API
#  endif
#else
#  if defined(__GNUC__) && __GNUC__ >= 4
#    define Q4SM120_API __attribute__((visibility("default")))
#  else
#    define Q4SM120_API
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q4SM120_API_VERSION_MAJOR 1
#define Q4SM120_API_VERSION_MINOR 0

typedef enum q4sm120_status {
    Q4SM120_OK                  = 0,
    Q4SM120_ERR_INVALID_ARG     = 1,
    Q4SM120_ERR_IO              = 2,
    Q4SM120_ERR_OOM             = 3,
    Q4SM120_ERR_CUDA            = 4,
    Q4SM120_ERR_PROMPT_TOO_LONG = 5,
    Q4SM120_ERR_CANCELLED       = 6,
    Q4SM120_ERR_ENGRAM_IO       = 7,
    Q4SM120_ERR_NOT_READY       = 8,
    Q4SM120_ERR_INTERNAL        = 9
} q4sm120_status_t;

typedef enum q4sm120_prefill_mode {
    Q4SM120_PREFILL_FP8_FAST   = 0,
    Q4SM120_PREFILL_FP8_W4A16  = 1,
    Q4SM120_PREFILL_BF16_EXACT = 2
} q4sm120_prefill_mode_t;

typedef enum q4sm120_spec_mode {
    Q4SM120_SPEC_OFF             = 0,
    Q4SM120_SPEC_SAM             = 1,
    Q4SM120_SPEC_HYBRID          = 2,
    Q4SM120_SPEC_MTP             = 3,
    Q4SM120_SPEC_HYBRID_ADAPTIVE = 4
} q4sm120_spec_mode_t;

typedef enum q4sm120_finish_reason {
    Q4SM120_FINISH_STOP      = 0,
    Q4SM120_FINISH_LENGTH    = 1,
    Q4SM120_FINISH_CANCELLED = 2,
    Q4SM120_FINISH_ERROR     = 3
} q4sm120_finish_reason_t;

typedef struct q4sm120_device_info {
    int32_t  device_id;
    int32_t  sm_count;
    int32_t  cc_major;
    int32_t  cc_minor;
    uint64_t l2_bytes;
    uint64_t total_vram_bytes;
    uint64_t free_vram_bytes;
    uint64_t recommended_l2_flush_bytes;
} q4sm120_device_info_t;

typedef struct q4sm120_engine_config {
    uint32_t               struct_size;
    const char*            model_path;
    const char*            engram_path;       /* optional, NULL to disable */
    const char*            mtp40_path;        /* optional, NULL to disable */
    int32_t                engram_l1_mib;     /* default: 128 */
    int32_t                max_seq;           /* default: 8192 */
    int32_t                chunk_max;         /* default: 512 */
    int32_t                device_id;         /* <0 uses current CUDA device */
    q4sm120_prefill_mode_t prefill_mode;      /* default: Q4SM120_PREFILL_FP8_W4A16 */
    q4sm120_spec_mode_t    default_spec_mode; /* default: Q4SM120_SPEC_SAM */
    int32_t                prune_hq3;         /* 0 or 1 */
    int32_t                mtp_stream_tap;    /* default: 1 */
} q4sm120_engine_config_t;

typedef struct q4sm120_sampling_params {
    float    temperature;         /* <= 0.0 for greedy argmax */
    int32_t  top_k;               /* 0 disables */
    float    top_p;               /* 1.0 disables */
    float    min_p;               /* 0.0 disables */
    float    repetition_penalty;  /* 1.0 disables */
    int32_t  repetition_window;   /* default: 64 */
    uint64_t seed;                /* default: 42 */
} q4sm120_sampling_params_t;

typedef struct q4sm120_generate_request {
    uint32_t                  struct_size;
    const int32_t*            prompt_ids;
    int32_t                   prompt_len;
    int32_t                   max_tokens;
    const int32_t*            eos_ids;       /* NULL uses Qwen4 default {248046, 248044} */
    int32_t                   num_eos_ids;
    int32_t                   spec_mode;     /* <0 uses engine default_spec_mode */
    q4sm120_sampling_params_t sampling;
    const char*               session_id;    /* optional, NULL for stateless request */
} q4sm120_generate_request_t;

typedef struct q4sm120_generate_stats {
    double                  prefill_ms;
    double                  decode_ms;
    double                  decode_tps;
    int32_t                 generated_tokens;
    int32_t                 t1_steps;
    int32_t                 t3_steps;
    int32_t                 sam_accepted;
    int32_t                 sam_drafted;
    int32_t                 mtp_accepted;
    int32_t                 mtp_drafted;
    int32_t                 mtp_skipped;
    q4sm120_finish_reason_t finish_reason;
} q4sm120_generate_stats_t;

typedef struct q4sm120_engine q4sm120_engine_t;

/* Token stream callback: return non-zero to continue generation, or 0 to cancel cleanly. */
typedef int (*q4sm120_token_callback_t)(int32_t token_id, void* user_data);

/* Optional TTFT notification callback invoked right after prefill completes. */
typedef void (*q4sm120_ttft_callback_t)(double prefill_ms, void* user_data);

Q4SM120_API void q4sm120_engine_config_init(q4sm120_engine_config_t* cfg);
Q4SM120_API void q4sm120_sampling_params_init(q4sm120_sampling_params_t* params);
Q4SM120_API void q4sm120_generate_request_init(q4sm120_generate_request_t* req);

Q4SM120_API q4sm120_status_t q4sm120_query_device_info(int32_t device_id, q4sm120_device_info_t* out_info);

Q4SM120_API q4sm120_status_t q4sm120_engine_create(
    const q4sm120_engine_config_t* cfg,
    q4sm120_engine_t** out_engine);

Q4SM120_API void q4sm120_engine_destroy(q4sm120_engine_t* engine);

/* Thread-safe asynchronous cancellation of any in-flight generation on this engine. */
Q4SM120_API void q4sm120_engine_cancel(q4sm120_engine_t* engine);

Q4SM120_API q4sm120_status_t q4sm120_engine_generate_stream(
    q4sm120_engine_t* engine,
    const q4sm120_generate_request_t* req,
    q4sm120_token_callback_t on_token,
    q4sm120_ttft_callback_t on_ttft,
    void* user_data,
    q4sm120_generate_stats_t* out_stats);

typedef struct q4sm120_session_stats {
    int32_t  active_sessions;
    int32_t  cached_prefixes;
    int32_t  free_gpu_kv_pages;
    int32_t  free_host_kv_pages;
    uint64_t kv_gpu_bytes;
    uint64_t kv_host_bytes;
    uint64_t session_swaps;
    uint64_t prefix_cache_hits;
    uint64_t prefix_cache_misses;
} q4sm120_session_stats_t;

Q4SM120_API q4sm120_status_t q4sm120_engine_drop_session(
    q4sm120_engine_t* engine,
    const char* session_id);

Q4SM120_API q4sm120_status_t q4sm120_engine_get_session_stats(
    const q4sm120_engine_t* engine,
    q4sm120_session_stats_t* out_stats);

Q4SM120_API int32_t q4sm120_engine_max_seq(const q4sm120_engine_t* engine);
Q4SM120_API int32_t q4sm120_engine_vocab_size(const q4sm120_engine_t* engine);
Q4SM120_API double  q4sm120_engine_boot_seconds(const q4sm120_engine_t* engine);

Q4SM120_API const char* q4sm120_status_string(q4sm120_status_t status);
Q4SM120_API const char* q4sm120_last_error_message(void);

#ifdef __cplusplus
}
#endif

#endif  /* QWEN4_SM120_Q4SM120_API_H */
