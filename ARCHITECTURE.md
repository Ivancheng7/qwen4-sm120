# `qwen4-sm120` Architecture & Repo Map

`qwen4-sm120` is a from-scratch, `libcudart`-only CUDA/PTX inference engine for **Qwen4-35B-A3B** targeting consumer **NVIDIA Blackwell (`sm_120a`)** GPUs with 16 GB VRAM (primary testbed: RTX 5060 Ti 16 GB, WSL2 Ubuntu 26.04, 15 GiB host RAM).

For engineering rules and collaboration workflow see [`AGENTS.md`](AGENTS.md). For settled architectural choices and rationale see [`docs/DECISIONS.md`](docs/DECISIONS.md).

---

## 1. Design Scope & Explicit Non-Goals

### Primary Design Target
- **Single-User, Multi-Session Local Serving**: 2–4 concurrent or interleaved sessions with fast session state swapping and shared system-prompt prefix caching.
- **128K Native Context (1M-Capable Architecture)**: Engineered for 128K active context inside 16 GB VRAM + 15 GiB Host RAM using Qwen4's native hybrid topology (`30× Gated DeltaNet` constant-size FP32 state + `10× QSA` 4:1 compressed Indexer + tiered GPU/Pinned-Host Paged KV), with zero hardcoded sequence-length ceilings and FP64 RoPE phase accuracy up to 1M positions (`rope_theta = 1e7`).
- **Zero Third-Party Compute Libraries in Core Runtime**: `libqwen4_sm120` and flagship inference binaries link only `libcudart` (+ `pthread` for async disk Engram I/O).

### Explicit Non-Goals
- **NOT a datacenter multi-tenant server**: No high-concurrency continuous-batching scheduler (64+ simultaneous tenants), no tensor/pipeline parallelism across multi-GPU clusters.
- **NOT portable to pre-Blackwell or datacenter-only ISA**: Hand-tuned inline PTX (`mma.sync.kind::mxf4nvf4`, `mma.sync.kind::mxf8f6f4`, `UTMALDG`) targets consumer `sm_120a`. Older architectures (`sm_89`/`sm_90`) and datacenter-only `tcgen05` (UMMA) / `wgmma` instructions are out of scope.
- **NOT wrapping third-party kernel libraries**: Never link `cuBLAS`, `cuBLASLt`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, or `PyTorch` into `libqwen4_sm120` or inference binaries. Those libraries are strictly isolated to optional offline referee benchmarks (`bench/`) and verification/packing tools (`verify/`, `scripts/`).

---

## 2. Dependency Boundaries & Link Topology

```mermaid
flowchart LR
    subgraph Core["Core Zero-cuBLAS Library (libqwen4_sm120.a)"]
        INC["include/qwen4_sm120/*.h, *.cuh, *.hpp"]
        KERN["kernels/*.cu, *.cuh"]
        INC --> KERN
    end

    subgraph PureBin["Flagship Inference Binaries"]
        FINAL["bench/run_q4sm120_final.cu"]
        GGUF["bench/run_qwen4_real_opt.cu"]
        VERCU["verify/verify_q4sm120_cuda.cu"]
    end

    subgraph Serving["Serving & Verification Layer (Python)"]
        HTTP["scripts/q4sm120_chat_server.py"]
        VER["verify/verify_q4sm120.py & verify_4layer.py"]
        HARNESS["scripts/check_repo_harness.py & scripts/lint_all.sh"]
    end

    subgraph Judges["Optional Referee Judges (QWEN4_BUILD_CUBLAS_JUDGES)"]
        BENCH["bench/bench_*.cu (cuBLASLt allowed here ONLY)"]
    end

    Core -->|"CUDA::cudart + Threads ONLY"| PureBin
    Core -->|"Optional referee link"| Judges
    PureBin <-->|"Daemon proto / C ABI"| HTTP
    PureBin --> VER
```

---

## 3. Repository Map & Module Ownership

### Active Inference & Core Library (`include/qwen4_sm120/`, `kernels/`)
| Path | Role & Boundary |
| :--- | :--- |
| `include/qwen4_sm120/common.cuh` | Library-safe error propagation (`CUDA_RETURN_IF_ERROR`, `CUDA_TRY_CLEANUP`), runtime GPU attribute queries (`query_sm_count`, `query_l2_bytes`, `query_device_info`), FP64 Cody-Waite RoPE (`rope_sincos_theta_f64`), zero `exit()`. |
| `include/qwen4_sm120/q4sm120_api.h` | Public C ABI header (`q4sm120_engine_get_session_stats`, native 128K Paged KV + Multi-Session) paired with `kernels/q4sm120_capi.cu` (`libqwen4_sm120_capi.so`, `libcudart`+`pthread` only). |
| `include/qwen4_sm120/q4sm120_format.h` | Binary `.q4sm120` and `.engram4k` container contract (4 KiB alignment, tensor directory, checksums). |
| `include/qwen4_sm120/sampler.cuh` | Deterministic GPU sampler (`temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`) & mathematically lossless MTP/SAM speculative rejection sampling (`kernels/q4sm120_sampler.cu`). |
| `include/qwen4_sm120/qsa_indexer.cuh` | True 10L QSA 4:1 compressed-K Indexer + Top-512 sparse attention for decode & chunked prefill (`kernels/q4sm120_qsa_indexer.cu`). |
| `include/qwen4_sm120/cpu_suffix_drafter.hpp` | Lossless CPU Suffix Automaton (SAM) prompt-lookup drafter. |
| `include/qwen4_sm120/mtp_verify.cuh` | Multi-token speculative verification & 30-layer GDN state snapshot/rollback declarations. |
| `include/qwen4_sm120/engram_async_opt.cuh` | Async `O_DIRECT` / `io_uring` Layer-1 Engram streamer + VRAM L1 cache interface. |
| `kernels/q4sm120_final_engine.cuh` | Flagship 40L `.q4sm120` unified engine orchestrating cohesive domain headers in `kernels/engine/` (`engine_hooks.cuh`, `final_kernels.cuh`, `mtp40_runtime.cuh`, `engram_pool.cuh`, `final_runtime.cuh`, `request_runner.cuh`, `sampler_adapter.cuh`, `longctx_adapter.cuh`). |
| `kernels/q4sm120_paged_kv.cuh` | Two-tier GPU hot-page (`768 MiB` cap, `420 MiB` WDDM reserve -> 128K GPU-resident in `Q4_0`) + Pinned Host cold-page Paged KV (`BF16`/`FP8_E4M3`/`Q4_0`, `kernels/q4sm120_paged_kv.cu`). |
| `kernels/q4sm120_session_pool.cuh` | Single-user multi-session (2–4 sessions) hybrid state pool: 30L FP32 GDN async swap + 10L Paged KV + CoW shared System Prompt prefix cache + 2-tier LRU prefix/session page reclamation. |
| `kernels/gemm_nvfp4_wb.cu` | Persistent warp-specialized TMA + `OMMA.SF` (`mxf4nvf4`) NVFP4 GEMM. |
| `kernels/gdn_prefill_wb.cu` | Single-launch chunked Gated DeltaNet prefill kernel (zero workspace, 5-stage `cp.async`). |
| `kernels/q4sm120_prefill_fp8.cu` | 2× FP8 (`QMMA.SF`) grouped 256-expert MoE prefill kernel. |
| `kernels/q4sm120_decode_turbo.cu` | Bandwidth-saturated `Q8_DP4A` MoE + pure-`half2` NVFP4 decode GEMV kernels. |
| `kernels/q4sm120_hadamard_kernels.cu` | Register WHT-64 + fused decode HC/GDN/QSA/Router/MoE kernels. |
| `kernels/q4sm120_e8p_v2.cu` | Clean-room MIT 8-D sign-symmetric VQ (`E8P_G64`, 2 KB SMEM) decode/verify/prefill kernels. |
| `kernels/q4sm120_mtp.cu` | Real `blk.40` MTP drafting, `T=3` speculative verification, and 30-layer zero-bit-diff rollback. |
| `kernels/qwen4_real_kernels.cu` | Same-file zero-cuBLAS GGUF (`UD-IQ2_XS`) reference execution kernels (`qwen4_real_decode_opt.cu`, `qwen4_real_prefill_opt.cu`). |

### Educational Stage 1–5 Kernels (`kernels/`)
`gemv_bf16_v0_naive.cu` through `gemv_lowbit_v5.cu`, `gemm_bf16.cu`, `gemm_lowbit.cu`, `gdn_kernels.cu`, `qsa_kernels.cu`, `fusion_kernels.cu`, `moe_grouped.cu`, `qwen4_engine.cu`, `mtp_verify.cu`, and `engram_async_opt.cu` preserve the single-variable progression referenced by [`LEARNING_TREE.md`](LEARNING_TREE.md).

### Executables, Serving, Verification & Harness
| Path | Role & Boundary |
| :--- | :--- |
| `CMakeLists.txt` | Unified `sm_120a` build separating zero-cuBLAS `qwen4_sm120` + pure inference targets from optional `QWEN4_BUILD_CUBLAS_JUDGES` referees. |
| `bench/run_q4sm120_final.cu` | Flagship CLI + persistent `--daemon` binary for `.q4sm120` + `.engram4k` + `blk.40` MTP. |
| `bench/run_qwen4_real_opt.cu` | Same-file zero-cuBLAS GGUF (`UD-IQ2_XS`) runner for apples-to-apples kernel comparison. |
| `bench/judge.cuh` | Cold-L2 flush + CUDA Graph median/p95/min timing referee harness. |
| `bench/bench_http_vs_oss.py` | Live persistent OpenAI HTTP/SSE comparison driver with per-token ITL p50/p95/p99 telemetry. |
| `bench/bench_six_dim.py` | 6-dimension apples-to-apples benchmark harness (throughput, tail latency, `tok/J`, VRAM+WDDM+RSS, quality hooks, 10-min thermal soak). |
| `scripts/q4sm120_chat_server.py` | OpenAI-compatible HTTP/SSE server & interactive CLI bridge over the persistent daemon. |
| `scripts/pack_q4sm120.py` | Stream packer for official FP8 safetensors -> `.q4sm120` and `.engram4k` (`pack_q4sm120_v2.py` for v2 `E8P_G64`, `pack_q4sm120_mtp40.py` for `blk.40`). |
| `scripts/gen_e8p_codebook.py` | Deterministic clean-room MIT `E8P_G64` codebook generator & SHA-256 verifier. |
| `scripts/make_smoke_q4sm120.py` | Zero-download synthetic 1 MiB `.q4sm120` smoke packer & contract self-test. |
| `scripts/check_repo_harness.py` | Deterministic architectural & code-hygiene guardrail suite with actionable fix hints. |
| `scripts/lint_all.sh` | One-click lint, zero-cuBLAS audit, privacy/secret leak scan, repo hygiene & harness gate. |
| `scripts/ci_check_ptxas_and_symbols.py` | Build-time `ptxas -v` 0-stack/0-spill gate and `nm -u`/`ldd` zero-cuBLAS & zero-`exit` verifier. |
| `scripts/install_git_hooks.sh` | Opt-in local pre-commit hook installer wired to `scripts/check_repo_harness.py`. |
| `verify/verify_q4sm120.py` | 6-layer deterministic verifier (`contract`, `twin`, `sqnr`, `equiv`, `golden`, `smoke`) paired with `verify/verify_q4sm120_cuda.cu` and `scripts/run_q4sm120_6layer_gate.sh`. |
| `verify/eval_long_context.py` | Long-context & quality verifier: 4K–128K NIAH across 0–100% depths, 1K–2K long-gen anti-repetition/JSON/tool-call checks, arithmetic/code regression, and prefill-vs-decode parity. |
| `verify/test_server_protocol.py` | Automated HTTP/SSE protocol, `ERROR` recovery, mid-stream disconnect isolation, cross-token stop, multi-session switching, and 1,000-round soak suite. |
| `verify/test_longctx_modules.cu` | Standalone GPU unit test covering Sampler + Rejection Sampling TVD, tiered Paged KV (`BF16`/`FP8`/`Q4`), QSA Indexer 128K needle recall, and Multi-Session CoW prefix caching. |
| `verify/verify_4layer.py` | Layer-by-layer PyTorch FP32 reference verifier (4 layers × 4 steps). |
| `skills/gpu-kernel-opt/SKILL.md` | Reusable hardware-agnostic SASS + NCU white-box kernel optimization workflow (`scripts/whitebox_diff.py`, `scripts/iron_judge.py`, `scripts/exp_ledger.py`). |
| `docs/whitebox/VERIFICATION_REPORT.md` | Active hardware verification records (`docs/whitebox/`); superseded historical reports are archived under `docs/archive/` (skipped by default). |
| `docs/whitebox/DECODE_E8P_PROFILE_REPORT.md` | 40L `nsys` system timeline (67.6% GPU active / 32.4% host gaps), `ncu` kernel whitebox audit (SMEM bank conflicts, occupancy), Host ASan/TSan & OSS baseline provenance. |
| `docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md` | Final 40L 128K NIAH (9/9 up to `125,222` tok), 8/8 regression, live HTTP multi-session soak, and 6-dimension apples-to-apples scorecard (`Same-File` & `Iso-Quality` vs `ik_llama.cpp`/`llama.cpp`). |

---

## 4. Non-Negotiable Mechanical Invariants

| Invariant | Executable Enforcement |
| :--- | :--- |
| Zero third-party compute libraries (`cuBLAS`/`cuDNN`/`CUTLASS`/`FlashInfer`/`ggml`) in `libqwen4_sm120` & pure binaries | `scripts/check_repo_harness.py`, `scripts/lint_all.sh`, `scripts/ci_check_ptxas_and_symbols.py` |
| `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on all `sm_120a` kernels | `scripts/ci_check_ptxas_and_symbols.py` + `.github/workflows/ci.yml` |
| Zero `exit()` / `abort()` calls in `include/` and `kernels/` | `scripts/check_repo_harness.py` (static) + `scripts/ci_check_ptxas_and_symbols.py` (`nm -u`) |
| Runtime hardware discovery (`query_sm_count`/`query_l2_bytes`) and checked CUDA allocations in core runtime | `scripts/check_repo_harness.py` |
| Zero process jargon (`Phase N`, `P0..P9`, `Wave N`) in new/hardened code, filenames, comments, or identifiers | `scripts/check_repo_harness.py` |
| Zero private local paths, secrets, CRLF line endings (`.py`/`.sh`), or tracked weights (`>10 MiB`) | `scripts/lint_all.sh` |
| Repo Map, `AGENTS.md`, `CLAUDE.md`, and `docs/DECISIONS.md` synchronized with actual files on disk | `scripts/check_repo_harness.py` |
