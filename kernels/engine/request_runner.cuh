#pragma once

#include "q4sm120_final_engine.cuh"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace qwen4::q4sm_final {

enum class FinishReason : int {
    STOP      = 0,
    LENGTH    = 1,
    CANCELLED = 2,
    ERROR     = 3,
};

inline const char* finish_reason_name(FinishReason r) {
    switch (r) {
        case FinishReason::STOP:      return "stop";
        case FinishReason::LENGTH:    return "length";
        case FinishReason::CANCELLED: return "cancelled";
        case FinishReason::ERROR:     return "error";
        default:                      return "error";
    }
}

struct RequestOptions {
    int              max_tokens = 128;
    std::vector<int> eos_ids    = {248046, 248044};
    SpecMode         spec_mode  = SpecMode::SAM;
    SamplingConfig   sampling{};
    std::string      session_id;
    CancelToken      cancel{};
};

struct RequestStats {
    bool             ok                    = true;
    cudaError_t      cuda_err              = cudaSuccess;
    std::string      error_code;
    std::string      error_detail;
    FinishReason     finish_reason         = FinishReason::STOP;
    int              matched_prefix_tokens = 0;
    double           prefill_ms            = 0.0;
    double           decode_ms             = 0.0;
    double           decode_tps            = 0.0;
    int              t1_steps              = 0;
    int              t3_steps              = 0;
    int              sam_hits              = 0;
    int              sam_drafted           = 0;
    int              sam_accepted          = 0;
    int              mtp_calls             = 0;
    int              mtp_drafted           = 0;
    int              mtp_accepted          = 0;
    int              mtp_d1_acc            = 0;
    int              mtp_d2_acc            = 0;
    int              mtp_skipped           = 0;
    std::vector<int> generated;
    std::vector<double> token_itl_ms;
};

// Shared single-request execution engine used by CLI, persistent daemon, and C ABI.
// Supports both Two-Tier Paged KV + QSA Indexer + HybridSessionPool (128K-native)
// and contiguous dense KV fallback.
template <typename OnTtftFn, typename OnTokenFn>
RequestStats execute_request(
    const qwen4::q4sm::Q4sm120Model& model,
    Q4sm120FinalRuntime& rt,
    const Q4sm120FinalEngine& eng,
    qwen4::drafter::CpuSuffixAutomaton& sam,
    __nv_bfloat16* d_R_pre,
    int chunk_max,
    int V,
    const std::vector<int>& prompt_ids_in,
    const RequestOptions& opts,
    bool collect_itl,
    OnTtftFn&& on_ttft,
    OnTokenFn&& on_token,
    cudaStream_t stream) {
    RequestStats st{};
    auto fail = [&](const char* code, const std::string& detail, cudaError_t cerr = cudaSuccess) -> RequestStats {
        st.ok = false;
        st.cuda_err = cerr;
        st.error_code = code;
        st.error_detail = detail;
        st.finish_reason = FinishReason::ERROR;
        return st;
    };

    if (prompt_ids_in.empty() || opts.max_tokens <= 0) {
        return fail("invalid_request", "prompt_ids empty or max_tokens <= 0");
    }
    if (d_R_pre == nullptr || chunk_max <= 0 || V <= 0) {
        return fail("not_ready", "engine buffers not allocated");
    }

    const int max_seq = rt.max_seq;
    const int P = static_cast<int>(prompt_ids_in.size());
    if (P >= max_seq - 1) {
        return fail("prompt_too_long", "prompt exceeds max_seq capacity");
    }
    int eff_max_tokens = opts.max_tokens;
    if (P + eff_max_tokens > max_seq) {
        eff_max_tokens = std::max(1, max_seq - P);
        std::fprintf(stderr, "[WARN] max_tokens=%d clamped to %d (prompt=%d, max_seq=%d)\n",
                     opts.max_tokens, eff_max_tokens, P, max_seq);
        std::fflush(stderr);
    }

    if (rt.engram_pool != nullptr && rt.engram_pool->is_open()) {
        (void)rt.engram_pool->take_io_errors();
    }

    const bool use_sam = (opts.spec_mode == SpecMode::SAM ||
                          opts.spec_mode == SpecMode::HYBRID ||
                          opts.spec_mode == SpecMode::HYBRID_ADAPTIVE);
    bool use_mtp = ((opts.spec_mode == SpecMode::MTP ||
                     opts.spec_mode == SpecMode::HYBRID ||
                     opts.spec_mode == SpecMode::HYBRID_ADAPTIVE) &&
                    eng.has_mtp40() && eng.mtp_graphs_ready);
    const bool adaptive_mtp = (opts.spec_mode == SpecMode::HYBRID_ADAPTIVE);

    const auto is_eos = [&](int tok) -> bool {
        for (int e : opts.eos_ids) {
            if (tok == e) return true;
        }
        return false;
    };

    const char* sid_cstr = opts.session_id.empty() ? nullptr : opts.session_id.c_str();
    const auto t_pre0 = std::chrono::steady_clock::now();

    // Bind active session & check multi-turn continuation / shared System Prompt Prefix Cache
    int matched_prefix = 0;
    if (rt.session_hook.bound()) {
        const cudaError_t serr = rt.session_hook.bind_session(
            rt.session_hook.ctx, sid_cstr,
            prompt_ids_in.data(), P, &matched_prefix, stream);
        if (serr != cudaSuccess) {
            return fail("cuda_error", cudaGetErrorString(serr), serr);
        }
        matched_prefix = std::max(0, std::min(matched_prefix, P - 1));
        if (matched_prefix > 0) {
            // Trunk prefix/session state restored; disable blk.40 sidecar for this request
            // because blk.40 maintains a separate dense KV cache.
            use_mtp = false;
        } else if (use_mtp) {
            const cudaError_t merr = eng.mtp_rt->reset(stream);
            if (merr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(merr), merr);
        }
    } else {
        const cudaError_t rerr = rt.reset_states(stream);
        if (rerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(rerr), rerr);
        if (use_mtp) {
            const cudaError_t merr = eng.mtp_rt->reset(stream);
            if (merr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(merr), merr);
        }
    }
    st.matched_prefix_tokens = matched_prefix;
    const bool use_spec = (use_sam || use_mtp);

    int start_pos = matched_prefix;
    {
        const cudaError_t perr = cudaMemcpyAsync(rt.d_pos, &start_pos, sizeof(int), cudaMemcpyHostToDevice, stream);
        if (perr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(perr), perr);
    }

    std::vector<int> history;
    history.reserve(static_cast<std::size_t>(P + eff_max_tokens + 16));
    history.assign(prompt_ids_in.begin(), prompt_ids_in.end());

    sam.reset();
    if (use_sam) {
        sam.extend_batch(reinterpret_cast<const int32_t*>(history.data()), history.size());
    }

    // Plan exact page-aligned shared System Prompt prefix checkpoint boundary (< P)
    int prefix_snap_pos = 0;
    if (rt.session_hook.bound() && rt.session_hook.cache_prefix != nullptr &&
        matched_prefix == 0 && P >= 32) {
        prefix_snap_pos = (std::min(P - 1, 8192) / 16) * 16;
    }

    // --- 1. Chunked Prefill [matched_prefix .. P-1] (constant workspace up to 128K+) ---
    int pos = matched_prefix;
    int last_chunk_len = 0;
    std::vector<int> slice;
    slice.reserve(static_cast<std::size_t>(chunk_max));
    while (pos < P) {
        if (opts.cancel.is_cancelled()) {
            (void)cudaStreamSynchronize(stream);
            if (rt.session_hook.bound()) {
                (void)rt.session_hook.save_session(rt.session_hook.ctx, sid_cstr, history.data(), pos, stream);
            }
            st.finish_reason = FinishReason::CANCELLED;
            const auto t_now = std::chrono::steady_clock::now();
            st.prefill_ms = std::chrono::duration<double, std::milli>(t_now - t_pre0).count();
            return st;
        }
        int cur = std::min(chunk_max, P - pos);
        if (prefix_snap_pos > pos && pos + cur > prefix_snap_pos) {
            cur = prefix_snap_pos - pos;
        }
        if (rt.session_hook.ensure_tokens != nullptr) {
            const cudaError_t eerr = rt.session_hook.ensure_tokens(
                rt.session_hook.ctx, sid_cstr, pos + cur + 16, stream);
            if (eerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(eerr), eerr);
        }
        last_chunk_len = cur;
        slice.assign(history.begin() + pos, history.begin() + pos + cur);
        if (!model.lookup_embed_batch_to_hc(slice, d_R_pre, stream)) {
            return fail("embed_io_error", "failed to read token embeddings during prefill");
        }
        if (use_mtp) {
            detail::final_extract_embed_from_hc_kernel<<<dim3(8, cur, 1), 256, 0, stream>>>(
                d_R_pre, eng.mtp_rt->d_mtp_pre_emb, cur);
        }
        const cudaError_t ferr = eng.forward_layers_prefill(d_R_pre, cur, pos, history.data(), stream);
        if (ferr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(ferr), ferr);
        if (use_mtp) {
            const cudaError_t merr = eng.mtp_prefill_chunk(eng.mtp_rt->d_mtp_pre_emb, d_R_pre, cur, pos, stream);
            if (merr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(merr), merr);
        }
        pos += cur;

        if (prefix_snap_pos > 0 && pos == prefix_snap_pos) {
            const cudaError_t cerr = rt.session_hook.cache_prefix(
                rt.session_hook.ctx, sid_cstr, prompt_ids_in.data(), prefix_snap_pos, stream);
            if (cerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(cerr), cerr);
            prefix_snap_pos = 0;
        }
    }

    // LM Head on last prompt token (constant-memory single-token projection; never materializes [P, V])
    {
        const cudaError_t lerr = eng.forward_lm_head_t1_turbo(
            d_R_pre + static_cast<std::size_t>(std::max(0, last_chunk_len - 1)) * 8192u,
            rt.d_logits_t3, stream);
        if (lerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(lerr), lerr);
    }

    SamplingConfig cur_sampling = opts.sampling;
    int next_tok = 0;
    if (!cur_sampling.is_greedy() && rt.sampler_hook.has_sampler()) {
        const int win = std::min(static_cast<int>(history.size()), std::max(0, cur_sampling.repetition_window));
        const int* recent = (win > 0) ? (history.data() + (history.size() - static_cast<std::size_t>(win))) : nullptr;
        const cudaError_t serr = rt.sampler_hook.sample_t1(
            rt.sampler_hook.ctx, rt.d_logits_t3, V, cur_sampling,
            recent, win, &next_tok, nullptr, stream);
        if (serr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(serr), serr);
    } else {
        qwen4::q4sm::argmax_bf16_t1(rt.d_logits_t3, V, rt.d_best_ids, stream);
        const cudaError_t cerr1 = cudaMemcpyAsync(&next_tok, rt.d_best_ids, sizeof(int), cudaMemcpyDeviceToHost, stream);
        if (cerr1 != cudaSuccess) return fail("cuda_error", cudaGetErrorString(cerr1), cerr1);
        const cudaError_t cerr2 = cudaStreamSynchronize(stream);
        if (cerr2 != cudaSuccess) return fail("cuda_error", cudaGetErrorString(cerr2), cerr2);
    }
    ++cur_sampling.step_index;

    if (rt.engram_pool != nullptr && rt.engram_pool->is_open()) {
        if (rt.engram_pool->take_io_errors() > 0u) {
            return fail("engram_io_error", "engram table read error during prefill");
        }
    }

    const auto t_pre1 = std::chrono::steady_clock::now();
    st.prefill_ms = std::chrono::duration<double, std::milli>(t_pre1 - t_pre0).count();
    on_ttft(st.prefill_ms);

    if (opts.cancel.is_cancelled()) {
        if (rt.session_hook.bound()) {
            (void)rt.session_hook.save_session(rt.session_hook.ctx, sid_cstr, history.data(), pos, stream);
        }
        st.finish_reason = FinishReason::CANCELLED;
        return st;
    }

    st.generated.reserve(static_cast<std::size_t>(eff_max_tokens));
    if (collect_itl) st.token_itl_ms.reserve(static_cast<std::size_t>(eff_max_tokens));

    bool stopped_by_eos = false;
    bool stopped_by_cancel = false;
    auto t_last_tok = t_pre1;

    auto emit_tok = [&](int tok) -> bool {
        const auto t_now = std::chrono::steady_clock::now();
        if (collect_itl && !st.generated.empty()) {
            st.token_itl_ms.push_back(std::chrono::duration<double, std::milli>(t_now - t_last_tok).count());
        }
        t_last_tok = t_now;

        st.generated.push_back(tok);
        history.push_back(tok);
        if (use_sam) sam.extend(tok);
        if (!on_token(tok)) {
            stopped_by_cancel = true;
            return true;
        }
        if (is_eos(tok)) {
            stopped_by_eos = true;
            return true;
        }
        return static_cast<int>(st.generated.size()) >= eff_max_tokens;
    };

    bool done = emit_tok(next_tok);

    // --- 2. Split-2 CUDA Graph Decode + Lossless SAM / EWMA-Gated blk.40 MTP T=3 Loop ---
    std::vector<int> temp_hist;
    temp_hist.reserve(static_cast<std::size_t>(P + eff_max_tokens + 16));

    double mtp_ewma         = 0.40;
    int    mtp_cooldown     = 0;
    int    mtp_cooldown_len = 16;
    bool   mtp_in_probe     = false;
    int    mtp_def_start    = 0;
    int    mtp_def_count    = 0;

    auto flush_deferred_mtp = [&]() -> cudaError_t {
        if (use_mtp && mtp_def_count > 0) {
            const cudaError_t ferr = eng.mtp_defer_flush(mtp_def_start, mtp_def_count, stream);
            mtp_def_count = 0;
            return ferr;
        }
        return cudaSuccess;
    };

    const auto t_dec0 = std::chrono::steady_clock::now();
    while (!done && pos < max_seq) {
        if (opts.cancel.is_cancelled()) {
            stopped_by_cancel = true;
            break;
        }

        if (rt.session_hook.ensure_tokens != nullptr) {
            const cudaError_t eerr = rt.session_hook.ensure_tokens(
                rt.session_hook.ctx, sid_cstr, pos + 4, stream);
            if (eerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(eerr), eerr);
        }

        bool ran_t3 = false;
        const bool can_t3 = (use_spec && eng.t3_graphs_ready &&
                             (eff_max_tokens - static_cast<int>(st.generated.size()) >= 2) &&
                             (pos + 3 < max_seq));
        if (can_t3) {
            int d1 = 0, d2 = 0;
            bool have_draft = false;
            bool draft_from_mtp = false;

            if (use_sam) {
                const auto prop = sam.propose_current(/*k=*/2, /*min_match_len=*/3, /*max_query_window=*/32u);
                if (prop.source == qwen4::drafter::DraftSource::CPU_SAM && prop.num_tokens == 2) {
                    d1 = prop.tokens[0];
                    d2 = prop.tokens[1];
                    have_draft = true;
                    draft_from_mtp = false;
                    ++st.sam_hits;
                    st.sam_drafted += 2;
                }
            }

            if (!have_draft && use_mtp) {
                if (adaptive_mtp && mtp_cooldown > 0) {
                    --mtp_cooldown;
                    ++st.mtp_skipped;
                    if (mtp_cooldown == 0) mtp_in_probe = true;
                } else {
                    const cudaError_t derr = flush_deferred_mtp();
                    if (derr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(derr), derr);
                    int mtp_d[2] = {0, 0};
                    const cudaError_t merr = eng.mtp_draft_k2(history.back(), pos, mtp_d, stream);
                    if (merr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(merr), merr);
                    d1 = mtp_d[0];
                    d2 = mtp_d[1];
                    have_draft = true;
                    draft_from_mtp = true;
                    ++st.mtp_calls;
                    st.mtp_drafted += 2;
                }
            }

            if (have_draft) {
                const int tok0 = history.back();
                const int hist_len = static_cast<int>(history.size());
                temp_hist.assign(history.begin(), history.end());
                temp_hist.push_back(d1);
                temp_hist.push_back(d2);

                int emitted[3] = {0, 0, 0};
                int n_emit = 1;
                const cudaError_t verr = eng.step_t3_spec_graph(
                    tok0, d1, d2, pos, temp_hist.data(), emitted, &n_emit, stream,
                    &cur_sampling, nullptr, hist_len);
                if (verr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(verr), verr);
                cur_sampling.step_index += static_cast<std::uint64_t>(n_emit);

                ++st.t3_steps;
                if (draft_from_mtp) {
                    st.mtp_accepted += (n_emit - 1);
                    if (n_emit >= 2) ++st.mtp_d1_acc;
                    if (n_emit >= 3) ++st.mtp_d2_acc;
                    if (adaptive_mtp) {
                        const double step_acc = 0.5 * static_cast<double>(n_emit - 1);
                        mtp_ewma = 0.78 * mtp_ewma + 0.22 * step_acc;
                        if (mtp_in_probe) {
                            mtp_in_probe = false;
                            if (n_emit >= 2) {
                                mtp_cooldown_len = 16;
                                mtp_ewma = std::max(mtp_ewma, 0.44);
                            } else {
                                mtp_cooldown = mtp_cooldown_len;
                                mtp_cooldown_len = std::min(64, mtp_cooldown_len * 2);
                            }
                        } else if (st.mtp_calls >= 6 && mtp_ewma < 0.30) {
                            mtp_cooldown = mtp_cooldown_len;
                            mtp_cooldown_len = std::min(64, mtp_cooldown_len * 2);
                        }
                    }
                } else {
                    st.sam_accepted += (n_emit - 1);
                    if (adaptive_mtp && n_emit >= 2 && (mtp_cooldown > 0 || mtp_in_probe)) {
                        mtp_cooldown = 0;
                        mtp_in_probe = false;
                        mtp_cooldown_len = 16;
                        mtp_ewma = std::max(mtp_ewma, 0.44);
                    }
                }
                if (use_mtp) {
                    const cudaError_t derr = flush_deferred_mtp();
                    if (derr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(derr), derr);
                    const cudaError_t serr = eng.mtp_sync_after_t3(
                        tok0, d1, d2, pos, n_emit, /*slot0_already_exact=*/draft_from_mtp, stream);
                    if (serr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(serr), serr);
                }
                pos += n_emit;
                for (int i = 0; i < n_emit && !done; ++i) {
                    done = emit_tok(emitted[i]);
                }
                ran_t3 = true;
            }
        }

        if (!ran_t3) {
            const int cur_tok = history.back();
            int pred = 0;
            const cudaError_t terr = eng.step_t1_graph(
                cur_tok, pos, history.data(), &pred, stream,
                &cur_sampling, static_cast<int>(history.size()));
            if (terr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(terr), terr);
            ++cur_sampling.step_index;

            if (use_mtp) {
                if (adaptive_mtp) {
                    if (mtp_def_count == 0) mtp_def_start = pos;
                    const cudaError_t aerr = eng.mtp_defer_append_t1(mtp_def_count++, stream);
                    if (aerr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(aerr), aerr);
                    if (mtp_def_count >= Q4sm120Mtp40Runtime::kMaxDeferred) {
                        const cudaError_t derr = flush_deferred_mtp();
                        if (derr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(derr), derr);
                    }
                } else {
                    const cudaError_t serr = eng.mtp_sync_after_t1(cur_tok, pos, stream);
                    if (serr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(serr), serr);
                }
            }
            ++st.t1_steps;
            ++pos;
            done = emit_tok(pred);
        }
    }

    const cudaError_t sync_err = cudaStreamSynchronize(stream);
    if (sync_err != cudaSuccess) return fail("cuda_error", cudaGetErrorString(sync_err), sync_err);

    if (rt.engram_pool != nullptr && rt.engram_pool->is_open()) {
        if (rt.engram_pool->take_io_errors() > 0u) {
            return fail("engram_io_error", "engram table read error during decode");
        }
    }

    // Commit exact processed trunk length (`pos`) to the Multi-Session Hybrid State Pool
    if (rt.session_hook.bound()) {
        const cudaError_t serr = rt.session_hook.save_session(
            rt.session_hook.ctx, sid_cstr, history.data(), pos, stream);
        if (serr != cudaSuccess) return fail("cuda_error", cudaGetErrorString(serr), serr);
    }

    const auto t_dec1 = std::chrono::steady_clock::now();
    st.decode_ms = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
    const int dec_toks = (st.generated.size() > 1) ? static_cast<int>(st.generated.size() - 1) : 0;
    st.decode_tps = (dec_toks > 0 && st.decode_ms > 0.0) ? (dec_toks / (st.decode_ms * 1e-3)) : 0.0;

    if (stopped_by_cancel) {
        st.finish_reason = FinishReason::CANCELLED;
    } else if (stopped_by_eos) {
        st.finish_reason = FinishReason::STOP;
    } else {
        st.finish_reason = FinishReason::LENGTH;
    }
    return st;
}

}  // namespace qwen4::q4sm_final
