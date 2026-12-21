<div align="center">

# qwen4-sm120

**From-Scratch, `libcudart`-Only Blackwell (`sm_120a`) CUDA/PTX Inference Engine for `Qwen4-35B-A3B` on a Single 16 GB Consumer GPU**

[![Architecture](https://img.shields.io/badge/CUDA-sm__120a%20Blackwell-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero Third-Party Kernels](https://img.shields.io/badge/Core%20Kernels-Zero%20cuBLAS%20%2F%20CUTLASS%20%2F%20FlashInfer-blue?style=flat-square)](#hard-engineering-invariants)
[![Zero Spills](https://img.shields.io/badge/ptxas-0%20B%20Stack%20%2F%200%20Spills-brightgreen?style=flat-square)](#hard-engineering-invariants)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

**English** | [简体中文](README_CN.md)

</div>

---

`qwen4-sm120` is a from-scratch CUDA/PTX inference engine for **Qwen4-35B-A3B** (40-layer hybrid `30× Gated DeltaNet + 10× QSA Sparse Attention + 256-Expert MoE + 4-Stream Hyper-Connections + 10.7 GiB Layer-1 PLE/Engram`), engineered around consumer **NVIDIA Blackwell (`sm_120a`)** warp-level `mma.sync` (`OMMA.SF` NVFP4 & `QMMA.SF` 2× FP8), TMA (`UTMALDG`), and `IDP.4A` (`__dp4a`).

Every compute kernel in `libqwen4_sm120.a`, `libqwen4_sm120_capi.so`, and all pure inference binaries (`run_q4sm120_final`, `run_qwen4_real_opt`, `verify_q4sm120_cuda`, `test_longctx_modules`) links **only `libcudart` (+ `pthread`)** — zero `cuBLAS`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, or `PyTorch`, strict **zero `exit()`/`abort()`** in core libraries, and **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across all `562` compiled kernels (`nvcc -Xptxas -v`).

- **Architecture & Governance**: [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md) · [`HANDOFF.md`](HANDOFF.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **Verification & Profiling**: [`SIX_DIM_AND_128K_VERIFICATION_REPORT.md`](docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md) · [`DECODE_E8P_PROFILE_REPORT.md`](docs/whitebox/DECODE_E8P_PROFILE_REPORT.md) · [`V2_E8P_MTP_BENCH_REPORT.md`](docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md) · [`VERIFICATION_REPORT.md`](docs/whitebox/VERIFICATION_REPORT.md)

---

## 1. 6-Dimension Apples-to-Apples Scorecard (RTX 5060 Ti 16 GB)

All measurements were independently verified on a single **RTX 5060 Ti 16 GB** (`sm_120a`, 36 SMs, 32 MiB L2, 382.9 GB/s D2D / 448 GB/s GDDR7 peak, Driver `610.88`, CUDA 12.8.93, WSL2 Ubuntu 26.04, 15 GiB host RAM, `oom_kill = 0`). Full provenance and raw tables: [`SIX_DIM_AND_128K_VERIFICATION_REPORT.md`](docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md) & [`DECODE_E8P_PROFILE_REPORT.md`](docs/whitebox/DECODE_E8P_PROFILE_REPORT.md).

### Track A — Same-File GGUF (`Qwen4-35B-A3B-UD-IQ2_XS`, Identical Weights)

| Engine & Git Commit | Explicit Flags | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | Cold Boot | Pure Decode Energy | Peak VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen4_real_opt`** *(ours, zero-cuBLAS)* | `--model shard1 --ple shard2 --ignore-eos` | **1,553.8** | **2,301.5** | 98.4 GPU / 97.0 wall | ~5.5 s | ~`1.1–1.2 tok/J` | **13,677 MiB** (`170 MiB` Host HWM) |
| **`ik_llama.cpp`** (`03a2ac05`) | `-ngl 999 -fa 1 -fmoe 1 -dple -b 2048 -ub 512` | 1,234.6 | 2,098.7 | **102.0** | — | **`1.253 tok/J`** (`80.0 W`) | 14,297 MiB |
| **`llama.cpp`** (`221f47fe`) | `-ngl 99 -fa 1 -b 2048 -ub 512` | **2,655.9** | **2,719.1** | 84.5 | 12.33 s | — | ~14,200 MiB |

### Track B — Iso-Quality Flagship (`qwen4-sm120` `v2.3` + `Engram4K` + `MTP40`, Live HTTP/SSE)

| Dimension | Metric | Measured Result (`qwen4_sm120_v23_hybrid`) | Context & Reference |
| :--- | :--- | ---: | :--- |
| **1. Throughput** | Short `282 -> 128` (HTTP/SSE) | **PP `711.8` / TG `193.7 tok/s`** | **1.90×** `ik_llama.cpp` native `tg128` (`102.0`); CLI Cold-L2 TG32 `d=512..543`: **`158.29 tok/s`** (`T=3 SAM`: `349.85 max`) |
| | Medium `2.8K -> 128` / Long `10K -> 128` | **TG `137.8` / `131.2 tok/s`** | PP `1,154.6` / `1,085.8 tok/s`; flat decode across 10K via QSA Indexer |
| **2. Tail Latency** | Cold Server Boot / TTFT / ITL | Boot **`4.83 s`**, TTFT `p50=704 / p95=720 ms` | vs `llama.cpp` `12.33 s` boot; CLI TG32 ITL `p50=6.21 / p95=6.75 / p99=6.87 ms` |
| **3. Energy** | Power & Decode Efficiency | `114.8 W` mean / **`2.213 tok/J`** (short) | Thermal soak mean `105.7 W` |
| **4. Memory** | VRAM / WDDM / Host RAM | **`15,162 MiB`** (`889 MiB` free @ `125K`, CAPI `Q4_0`) | Peak `15,384 MiB` (`590.5 MiB` WDDM shared delta) when combining `mtp40` + `128K Q4_0` simultaneously (see §4) |
| **5. Quality & 128K** | `eval_long_context.py` (40L CAPI `Q4_0`) | **NIAH `9/9` (100%, `4K -> 125K`)**, **Reg `8/8` (100%)** | `125,222` tok exact passkey (`VEGA-7839-D050`, `915.5 tok/s` PP, `73.7 tok/s` HTTP decode); Long-Gen `2/3` (`0.0%` repeat, valid 16-obj JSON); Prefill/Decode `92.2%–93.8%` Top-1 (`fp8_w4a16`) |
| **6. Thermal Soak** | `120.8 s` Sustained Soak | **`125.5 -> 130.3 tok/s`** (`-3.87%` decay) | **Zero throttling**: peak **`47.0 C`**, steady SM **`2,883 MHz`**, `0` errors |

- **Live Multi-Session & Prefix Caching (40L CAPI, `--max-seq 131072`)**: Shared system-prompt prefix caching (`prefix_matched=64`, `158.0 tok/s`) and session swap-back (`prefix_matched=79`, TTFT `237.9 -> 35.3 ms`, **6.7× faster**); 30-round 4-session live GPU HTTP soak **5/5 PASS** (`session_swaps=26`, `0 errors`, zero SSE disconnect bleed).
- **Atomic `sm_120a` Kernel Highlights (Cold-L2 Flush)**: NVFP4 W4A4 GEMM **`332.30 TF`** (`98.65%` `cuBLASLt 12.8`), 2× FP8 GEMM **`166.63 TF`** (`98.7%` `QuACK`), 2× FP8 256E MoE Prefill **`67.72 TF`** (`5.71×` BF16), GDN 8K Prefill **`0.824 ms`** (`9.94 Mtok/s`, `1.90×` Infernix fp32-acc), NVFP4 248K LM-Head **`425.4 GB/s`** (`95.0%` GDDR7 peak), clean-room MIT `E8P_G64` **`10.462 dB`** SQNR (`-239 MiB` arena).

---

## 2. System Architecture & Hard Engineering Invariants

```mermaid
flowchart LR
    Client["OpenAI API Client / CLI\n(/v1/chat/completions SSE)"] --> Server["scripts/q4sm120_chat_server.py\nC ABI (--backend capi) or proto=2 Daemon"]
    Server <-->|"Direct C ABI / REQV2+CANCEL"| Engine["libqwen4_sm120_capi.so / run_q4sm120_final\n(Zero-cuBLAS libcudart + pthread)"]

    subgraph Storage["4 KiB-Aligned Storage"]
        Q4[".q4sm120 v2.3 (12.15 GiB Arena)\nNVFP4 Dense/LM + WHT-64 HQ3/E8P MoE"]
        ENG[".engram4k (10.73 GiB)\n160M x 128 IQ4_NL O_DIRECT/pread"]
    end

    Q4 --> Core
    ENG -->|"Pool8 + L1 Cache (Overlapped w/ L0)"| Core

    subgraph Core["40-Layer Qwen4-35B-A3B Engine (sm_120a, 128K-Native)"]
        LongCtx["10L QSA Indexer + Two-Tier Q4_0/FP8 Paged KV\n+ HybridSessionPool (30L FP32 GDN + CoW Prefix Cache)"]
        Compute["Prefill (fp8_w4a16) + Split-2 Graph Decode\n+ GPU Sampler / Lossless Rejection Sampling (SAM + blk.40 MTP)"]
    end

    Engine --> LongCtx
    Engine --> Compute
```

### Hard Engineering Invariants
1. **Zero Third-Party Compute Libraries**: `libqwen4_sm120.a`, `libqwen4_sm120_capi.so`, and pure inference binaries link only `libcudart` (+ `pthread`), enforced by `scripts/check_repo_harness.py`, `scripts/lint_all.sh`, and `scripts/ci_check_ptxas_and_symbols.py`.
2. **Zero Register Spills & Strict Zero `exit()`/`abort()`**: All kernels compile with `0 B stack / 0 spill`; core `include/` and `kernels/` have **0** `exit()`/`abort()` symbols and propagate `cudaError_t` explicitly.
3. **Runtime Hardware Discovery**: Core runtime queries SM count and L2 size via `qwen4::hw::query_device_info()` (zero hardcoded single-GPU constants).

---

## 3. Quickstart & Reproduction Commands

- **Tested Hardware & Toolchain**: RTX 5060 Ti 16 GB (`sm_120a`, CUDA **12.8+**, GCC **14**, CMake **3.28+**, Python **3.12+**, WSL2 / Linux). RTX 5070 Ti / 5080 / 5090 are expected to work (untested).

```bash
source env.sh

# 1. Build zero-cuBLAS core library, C ABI shared lib, flagship binary & GPU module tests (-j2 max on 15 GiB WSL2)
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DQWEN4_BUILD_CUBLAS_JUDGES=OFF
cmake --build build -j2 --target qwen4_sm120 qwen4_sm120_capi run_q4sm120_final run_qwen4_real_opt verify_q4sm120_cuda test_longctx_modules

# 2. Zero-download self-tests, Repo Harness & standalone GPU module verification
bash scripts/lint_all.sh
python3 scripts/make_smoke_q4sm120.py --verify
python3 scripts/gen_e8p_codebook.py --verify
python3 verify/test_server_protocol.py
python3 verify/eval_long_context.py --self-test
python3 bench/bench_six_dim.py self-test
CUDA_LAUNCH_BLOCKING=1 ./build/test_longctx_modules

# 3. Launch OpenAI HTTP/SSE server (native C ABI backend, 128K GPU-resident Q4_0 KV)
python3 scripts/q4sm120_chat_server.py --backend capi --capi-lib ./build/libqwen4_sm120_capi.so \
  --model ./models/qwen4-35b-a3b.v2.3.q4sm120 --engram ./models/qwen4-35b-a3b.engram4k \
  --max-seq 131072 --prefill-mode fp8_w4a16 --spec sam --host 127.0.0.1 --port 8080

# 4. Reproduce live 4K->125K NIAH, regression, protocol soak & 6-dimension scorecard
python3 verify/eval_long_context.py --endpoint http://127.0.0.1:8080 --suite niah,regression,long_gen \
  --lengths 4096,16384,32768,65536,125000 --depths 0,50,100 --json-out /tmp/eval_128k.json
python3 verify/test_server_protocol.py --live-url http://127.0.0.1:8080 --soak-rounds 30
python3 bench/bench_six_dim.py run --name qwen4_sm120_v23 --endpoint http://127.0.0.1:8080 \
  --eval-json /tmp/eval_128k.json --soak-seconds 120 --out-json /tmp/six_dim.json
```

*(Weight packing from official FP8 safetensors into `.q4sm120` + `.engram4k` uses `scripts/pack_q4sm120.py` / `scripts/pack_q4sm120_v2.py`; for zero-conversion local `UD-IQ2_XS` GGUF, run `./build/run_qwen4_real_opt --bench-pp 512 --max-tokens 128`.)*

---

## 4. Honest Known Limitations & Explicit Non-Goals

### Explicit Non-Goals
- **Single-User, Multi-Session Local Serving (2–4 Sessions)**: Designed for one local user switching across 2–4 sessions up to 128K context on 16 GB VRAM — **not** a datacenter 64+-tenant continuous-batching server or multi-GPU TP/PP cluster.
- **Consumer Blackwell `sm_120a` Only**: Hand-tuned inline PTX targets consumer `sm_120a` (`mma.sync`, TMA); `sm_89`/`sm_90` and datacenter `tcgen05` (UMMA) / `wgmma` are out of scope.

### Transparent Known Limitations
- **`compute-sanitizer` on WSL2 WDDM**: CUDA 12.8/13.1 `compute-sanitizer` requires a one-time Windows Administrator run of NVIDIA's `EnableDebuggerInterface.bat` to unlock the WDDM debugger interface. Without that host opt-in, verification uses `CUDA_LAUNCH_BLOCKING=1`, `ptxas -v` 0-spill gates, strict `cudaError_t` propagation, Host ASan/UBSan/TSan (`0` errors/races), and native `nsys`/`ncu` profiling.
- **`mtp40` + `128K Q4_0` Simultaneous VRAM Overlap**: Without `mtp40` (`--backend capi --spec sam`), 40L `v2.3` + `125,222`-token `Q4_0` KV uses `15,162 MiB` with **`889 MiB` free** and zero WDDM paging. Loading the `234 MiB` `mtp40` sidecar *together* with full `128K` `Q4_0` KV peaks at `15,384 MiB` on a 16 GB WDDM desktop (`590.5 MiB` WDDM shared-memory delta); disable `mtp40` or cap `--max-seq` for zero shared-memory spillover at 128K.
- **Quantization Perplexity & Tool-Call Format Nuance**: `.q4sm120 v2.3` (`12.15 GiB` arena) retains a `~9%–14%` PPL gap vs `UD-IQ2_XS` due to uniform `NVFP4` dense/LM-head + `2.125 bpw` `E8P_G64` throughput allocation; in `eval_long_context.py` `long_gen`, 1K prose and 16-object JSON pass with `0.0%` repetition while the strict `tool_call_validity` schema check did not match the model's emitted format on that prompt.

---

## 5. Repository Layout & Attribution

```text
qwen4-sm120/
├── CMakeLists.txt                   # sm_120a build (zero-cuBLAS core/CABI vs optional bench judges)
├── AGENTS.md / ARCHITECTURE.md      # Governance rules, Repo Map, module boundaries & Non-Goals
├── HANDOFF.md / docs/DECISIONS.md   # Evergreen 5060 Ti ceilings, Qwen4 contract & ADR-001..009
├── include/qwen4_sm120/             # Public headers (common.cuh, q4sm120_api.h, sampler.cuh, qsa_indexer.cuh, ...)
├── kernels/
│   ├── engine/ & q4sm120_*.{cu,cuh} # [Flagship] Modular 40L .q4sm120 engine, C ABI, Paged KV, Session Pool
│   ├── gemm_nvfp4_wb.cu, gdn_prefill_wb.cu
│   ├── qwen4_real_*.{cu,cuh}        # [Isolated] Same-File GGUF (UD-IQ2_XS) reference engine
│   └── gemv_bf16_v0..v4, ...        # [Isolated] Stage 1–5 educational kernels (LEARNING_TREE.md)
├── bench/                           # run_q4sm120_final, run_qwen4_real_opt, bench_six_dim.py & microbenches
├── verify/                          # 6-layer verifier, eval_long_context.py, test_server_protocol.py, test_longctx_modules.cu
├── scripts/                         # Chat server (C ABI + proto=2), packers, lint_all.sh, check_repo_harness.py
├── skills/gpu-kernel-opt/           # Reusable hardware-agnostic SASS+NCU optimization skill
└── docs/
    ├── whitebox/                    # Active format specs, nsys/ncu profiles & 6-dim/128K verification reports
    ├── visuals/                     # 26 offline interactive GPU kernel visualizations
    └── archive/                     # Historical milestone logs (excluded from default agent context)
```

- **License**: Released under the **[MIT License](LICENSE)**. See **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)** for full upstream attributions (`ggml`/`llama.cpp` MIT tables, clean-room MIT `E8P_G64` codebook generated by `scripts/gen_e8p_codebook.py`, `Qwen4-35B-A3B` upstream weights/tokenizer, and read-only external referees).
