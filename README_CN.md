<div align="center">

# qwen4-sm120

**单张 16 GB 消费级 Blackwell (`sm_120a`) 显卡上，从零手写、仅链接 `libcudart` 的 `Qwen4-35B-A3B` CUDA/PTX 推理引擎**

[![Architecture](https://img.shields.io/badge/CUDA-sm__120a%20Blackwell-76B900?style=flat-square&logo=nvidia)](https://developer.nvidia.com/cuda-toolkit)
[![Zero Third-Party Kernels](https://img.shields.io/badge/核心算子-零%20cuBLAS%20%2F%20CUTLASS%20%2F%20FlashInfer-blue?style=flat-square)](#核心工程红线)
[![Zero Spills](https://img.shields.io/badge/ptxas-0%20B%20Stack%20%2F%200%20Spills-brightgreen?style=flat-square)](#核心工程红线)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

[English](README.md) | **简体中文**

</div>

---

`qwen4-sm120` 是一套面向 **消费级 NVIDIA Blackwell 架构（`sm_120a`）**、从零手写的 **`Qwen4-35B-A3B`** CUDA/PTX 推理引擎（40 层混合架构：`30× Gated DeltaNet + 10× QSA 稀疏注意力 + 256 专家 MoE + 4 流 Hyper-Connections + 10.7 GiB Layer-1 PLE/Engram`），围绕 warp 级 `mma.sync`（`OMMA.SF` NVFP4 与 `QMMA.SF` 2× FP8）、TMA（`UTMALDG`）与 `IDP.4A`（`__dp4a`）全栈协同设计。

`libqwen4_sm120.a`、`libqwen4_sm120_capi.so` 与所有纯推理程序（`run_q4sm120_final`、`run_qwen4_real_opt`、`verify_q4sm120_cuda`、`test_longctx_modules`）**仅链接 `libcudart`（+ `pthread`）**，推理路径**零 `cuBLAS`、`cuDNN`、`CUTLASS`、`FlashInfer`、`ggml` 或 `PyTorch`**，核心库**严格零 `exit()`/`abort()`**，全部 `562` 个已编译内核均通过 `nvcc -Xptxas -v` 验证 **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**。

- **架构与治理**：[`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/DECISIONS.md`](docs/DECISIONS.md) · [`HANDOFF.md`](HANDOFF.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md)
- **实测与剖析报告**：[`SIX_DIM_AND_128K_VERIFICATION_REPORT.md`](docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md) · [`DECODE_E8P_PROFILE_REPORT.md`](docs/whitebox/DECODE_E8P_PROFILE_REPORT.md) · [`V2_E8P_MTP_BENCH_REPORT.md`](docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md) · [`VERIFICATION_REPORT.md`](docs/whitebox/VERIFICATION_REPORT.md)

---

## 1. RTX 5060 Ti 16 GB 六维同台实测成绩单

全部数据均在单张 **RTX 5060 Ti 16 GB**（`sm_120a`，36 SM，32 MiB L2，382.9 GB/s D2D / 448 GB/s GDDR7 理论峰值，Driver `610.88`，CUDA 12.8.93，WSL2 Ubuntu 26.04，15 GiB 主机内存，`oom_kill = 0`）上独立复测。完整原始记录见 [`SIX_DIM_AND_128K_VERIFICATION_REPORT.md`](docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md) 与 [`DECODE_E8P_PROFILE_REPORT.md`](docs/whitebox/DECODE_E8P_PROFILE_REPORT.md)。

### 赛道 A — 同文件 GGUF 严格对比（`Qwen4-35B-A3B-UD-IQ2_XS`，完全相同权重）

| 引擎与 Git Commit | 显式运行参数 | `pp512` (tok/s) | `pp2048` (tok/s) | `tg128` (tok/s) | 冷启动 | 纯 Decode 能效 | 峰值显存 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`qwen4_real_opt`** *(本项目，零 cuBLAS)* | `--model shard1 --ple shard2 --ignore-eos` | **1,553.8** | **2,301.5** | 98.4 GPU / 97.0 wall | ~5.5 s | ~`1.1–1.2 tok/J` | **13,677 MiB** (`170 MiB` Host HWM) |
| **`ik_llama.cpp`** (`03a2ac05`) | `-ngl 999 -fa 1 -fmoe 1 -dple -b 2048 -ub 512` | 1,234.6 | 2,098.7 | **102.0** | — | **`1.253 tok/J`** (`80.0 W`) | 14,297 MiB |
| **`llama.cpp`** (`221f47fe`) | `-ngl 99 -fa 1 -b 2048 -ub 512` | **2,655.9** | **2,719.1** | 84.5 | 12.33 s | — | ~14,200 MiB |

### 赛道 B — 旗舰同质引擎（`qwen4-sm120` `v2.3` + `Engram4K` + `MTP40`，实时 HTTP/SSE）

| 维度 | 指标 | 实测结果（`qwen4_sm120_v23_hybrid`） | 对照与说明 |
| :--- | :--- | ---: | :--- |
| **1. 吞吐** | 短上下文 `282 -> 128` (HTTP/SSE) | **PP `711.8` / TG `193.7 tok/s`** | 为 `ik_llama.cpp` 原生 `tg128` (`102.0`) 的 **1.90×**；CLI 冷 L2 TG32 `d=512..543`：**`158.29 tok/s`**（`T=3 SAM`: `349.85 max`） |
| | 中 `2.8K -> 128` / 长 `10K -> 128` | **TG `137.8` / `131.2 tok/s`** | PP `1,154.6` / `1,085.8 tok/s`；借助 QSA Indexer 在 10K 保持平坦解码 |
| **2. 尾延迟** | 冷启动 / TTFT / ITL | 启动 **`4.83 s`**，TTFT `p50=704 / p95=720 ms` | 对比 `llama.cpp` `12.33 s` 冷启动；CLI TG32 ITL `p50=6.21 / p95=6.75 / p99=6.87 ms` |
| **3. 能效** | 功耗与每焦耳 Token | 平均 `114.8 W` / 短文本 **`2.213 tok/J`** | 热稳态浸泡平均功耗 `105.7 W` |
| **4. 显存/WDDM** | 显存 / WDDM / 主机内存 | **`15,162 MiB`**（`125K` 仍余 `889 MiB`，CAPI `Q4_0`） | 同时加载 `mtp40` + `128K Q4_0` 时峰值 `15,384 MiB`（`590.5 MiB` WDDM 共享增量，见 §4） |
| **5. 质量与 128K** | `eval_long_context.py`（40L CAPI `Q4_0`） | **NIAH `9/9`（100%，`4K -> 125K`）**，**回归 `8/8`（100%）** | `125,222` token 精准召回（`VEGA-7839-D050`，PP `915.5` / HTTP Decode `73.7 tok/s`）；长生成 `2/3`（`0.0%` 复读、16 对象合法 JSON）；Prefill/Decode `92.2%–93.8%` Top-1（`fp8_w4a16`） |
| **6. 热稳态** | `120.8 s` 持续压力浸泡 | **`125.5 -> 130.3 tok/s`**（衰减 `-3.87%`） | **零降频**：峰值温度 **`47.0 C`**，稳态 SM **`2,883 MHz`**，`0` 错误 |

- **实时多会话与前缀缓存（40L CAPI，`--max-seq 131072`）**：共享系统提示词前缀命中（`prefix_matched=64`，`158.0 tok/s`），会话切回命中（`prefix_matched=79`，TTFT `237.9 -> 35.3 ms`，**6.7× 提速**）；30 轮 4 会话真卡 HTTP 浸泡 **5/5 PASS**（`session_swaps=26`，`0` 错误，零 SSE 断连串流污染）。
- **原子 `sm_120a` 内核亮点（冷 L2 清刷）**：NVFP4 W4A4 GEMM **`332.30 TF`**（`98.65%` `cuBLASLt 12.8`）、2× FP8 GEMM **`166.63 TF`**（`98.7%` `QuACK`）、2× FP8 256E MoE Prefill **`67.72 TF`**（`5.71×` BF16）、GDN 8K Prefill **`0.824 ms`**（`9.94 Mtok/s`，`1.90×` Infernix fp32-acc）、NVFP4 248K LM-Head **`425.4 GB/s`**（95.0% GDDR7 峰值）、净室 MIT `E8P_G64` **`10.462 dB`** SQNR（节省 `-239 MiB`）。

---

## 2. 系统架构与核心工程红线

```mermaid
flowchart LR
    Client["OpenAI API 客户端 / CLI\n(/v1/chat/completions SSE)"] --> Server["scripts/q4sm120_chat_server.py\n原生 C ABI (--backend capi) 或 proto=2 Daemon"]
    Server <-->|"直调 C ABI / REQV2+CANCEL"| Engine["libqwen4_sm120_capi.so / run_q4sm120_final\n(零 cuBLAS libcudart + pthread)"]

    subgraph Storage["4 KiB 对齐存储"]
        Q4[".q4sm120 v2.3 (12.15 GiB Arena)\nNVFP4 稠密/LM + WHT-64 HQ3/E8P MoE"]
        ENG[".engram4k (10.73 GiB)\n160M x 128 IQ4_NL O_DIRECT/pread"]
    end

    Q4 --> Core
    ENG -->|"Pool8 + L1 缓存 (与 L0 重叠)"| Core

    subgraph Core["40 层 Qwen4-35B-A3B 引擎 (sm_120a，128K 原生)"]
        LongCtx["10L QSA Indexer + 双层 Q4_0/FP8 Paged KV\n+ HybridSessionPool (30L FP32 GDN + CoW 前缀缓存)"]
        Compute["Prefill (fp8_w4a16) + Split-2 Graph Decode\n+ GPU Sampler / 无损拒绝采样 (SAM + blk.40 MTP)"]
    end

    Engine --> LongCtx
    Engine --> Compute
```

### 核心工程红线
1. **零第三方计算库**：`libqwen4_sm120.a`、`libqwen4_sm120_capi.so` 与纯推理程序仅链接 `libcudart`（+ `pthread`），由 `scripts/check_repo_harness.py`、`scripts/lint_all.sh` 与 `scripts/ci_check_ptxas_and_symbols.py` 机械门禁。
2. **零寄存器溢出与严格零 `exit()`/`abort()`**：全部内核 `0 B stack / 0 spill`；核心 `include/` 与 `kernels/` **0** `exit()`/`abort()` 符号并显式传播 `cudaError_t`。
3. **运行时硬件自探测**：通过 `qwen4::hw::query_device_info()` 动态读取 SM 数量与 L2 大小，禁止硬编码单卡常数。

---

## 3. 快速开始与一键复现命令

- **已验证硬件与工具链**：RTX 5060 Ti 16 GB（`sm_120a`，CUDA **12.8+**，GCC **14**，CMake **3.28+**，Python **3.12+**，WSL2 / Linux）；RTX 5070 Ti / 5080 / 5090 预期兼容（未实测）。

```bash
source env.sh

# 1. 编译零 cuBLAS 核心库、C ABI 动态库、旗舰二进制与 GPU 模块单测（15 GiB WSL2 上限 -j2）
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=120a -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 -DQWEN4_BUILD_CUBLAS_JUDGES=OFF
cmake --build build -j2 --target qwen4_sm120 qwen4_sm120_capi run_q4sm120_final run_qwen4_real_opt verify_q4sm120_cuda test_longctx_modules

# 2. 零下载自检、Repo Harness 门禁与独立 GPU 模块测试
bash scripts/lint_all.sh
python3 scripts/make_smoke_q4sm120.py --verify
python3 scripts/gen_e8p_codebook.py --verify
python3 verify/test_server_protocol.py
python3 verify/eval_long_context.py --self-test
python3 bench/bench_six_dim.py self-test
CUDA_LAUNCH_BLOCKING=1 ./build/test_longctx_modules

# 3. 启动 OpenAI HTTP/SSE 服务（原生 C ABI 后端，128K 全显存驻留 Q4_0 KV）
python3 scripts/q4sm120_chat_server.py --backend capi --capi-lib ./build/libqwen4_sm120_capi.so \
  --model ./models/qwen4-35b-a3b.v2.3.q4sm120 --engram ./models/qwen4-35b-a3b.engram4k \
  --max-seq 131072 --prefill-mode fp8_w4a16 --spec sam --host 127.0.0.1 --port 8080

# 4. 复现实时 4K->125K NIAH、回归测试、多会话浸泡与六维同台基准
python3 verify/eval_long_context.py --endpoint http://127.0.0.1:8080 --suite niah,regression,long_gen \
  --lengths 4096,16384,32768,65536,125000 --depths 0,50,100 --json-out /tmp/eval_128k.json
python3 verify/test_server_protocol.py --live-url http://127.0.0.1:8080 --soak-rounds 30
python3 bench/bench_six_dim.py run --name qwen4_sm120_v23 --endpoint http://127.0.0.1:8080 \
  --eval-json /tmp/eval_128k.json --soak-seconds 120 --out-json /tmp/six_dim.json
```

*(从官方 FP8 safetensors 打包 `.q4sm120` + `.engram4k` 请使用 `scripts/pack_q4sm120.py` / `scripts/pack_q4sm120_v2.py`；免转换直接运行本地 `UD-IQ2_XS` GGUF 请执行 `./build/run_qwen4_real_opt --bench-pp 512 --max-tokens 128`。)*

---

## 4. 坦诚的已知局限与明确的非目标（Non-Goals）

### 明确的非目标
- **单用户多会话本地推理（2–4 会话）**：专为单机单用户 16 GB 显卡上的 2–4 会话切换与 128K 长上下文设计，**非**数据中心 64+ 租户 Continuous Batching 服务器或多卡 TP/PP 集群。
- **仅限消费级 Blackwell `sm_120a`**：手写内联 PTX 专为 `sm_120a`（`mma.sync`、TMA）打造；`sm_89`/`sm_90` 及数据中心 `tcgen05`（UMMA）/`wgmma` 不在支持范围内。

### 已知局限（透明披露）
- **WSL2 WDDM 下的 `compute-sanitizer` 权限门**：CUDA 12.8/13.1 `compute-sanitizer` 需在 Windows 宿主机以管理员运行一次 NVIDIA 的 `EnableDebuggerInterface.bat` 解锁 WDDM 调试接口。未开启前，工程验证采用 `CUDA_LAUNCH_BLOCKING=1`、`ptxas -v` 零溢出门禁、显式 `cudaError_t` 传播、主机侧 ASan/UBSan/TSan（`0` 错误/竞态）以及原生 `nsys`/`ncu` 剖析。
- **`mtp40` 与 `128K Q4_0` 同时开启的显存边界**：关闭 `mtp40`（`--backend capi --spec sam`）时，40L `v2.3` + `125,222` token `Q4_0` KV 仅占 `15,162 MiB`、**剩余 `889 MiB` 显存**且零 WDDM 换页；若同时挂载 `234 MiB` `mtp40` 边车与满额 `128K Q4_0` KV，16 GB WDDM 桌面峰值触达 `15,384 MiB`（探针测得 `590.5 MiB` WDDM 共享内存增量），128K 长上下文场景建议关闭 `mtp40` 或适当收窄 `--max-seq`。
- **量化困惑度与工具调用格式细节**：`.q4sm120 v2.3`（`12.15 GiB` 权重区）因全 `NVFP4` 稠密/LM-Head + `2.125 bpw` `E8P_G64` 吞吐取舍，相对 `UD-IQ2_XS` 存在 `~9%–14%` PPL 差距；`eval_long_context.py` `long_gen` 中 1K 技术散文与 16 对象 JSON 均以 `0.0%` 复读通过，但严格 `tool_call_validity` 校验在该 Prompt 下未匹配模型输出格式。

---

## 5. 仓库结构与开源协议

```text
qwen4-sm120/
├── CMakeLists.txt                   # sm_120a 构建（零 cuBLAS 核心库/C ABI 与可选裁判隔离）
├── AGENTS.md / ARCHITECTURE.md      # 工程红线、仓库地图、模块边界与 Non-Goals
├── HANDOFF.md / docs/DECISIONS.md   # 5060 Ti 物理天花板、Qwen4 张量契约与 ADR-001..009
├── include/qwen4_sm120/             # 公共头文件（common.cuh、q4sm120_api.h、sampler.cuh、qsa_indexer.cuh 等）
├── kernels/
│   ├── engine/ & q4sm120_*.{cu,cuh} # [旗舰引擎] 模块化 40L .q4sm120 引擎、C ABI、Paged KV、Session Pool
│   ├── gemm_nvfp4_wb.cu, gdn_prefill_wb.cu
│   ├── qwen4_real_*.{cu,cuh}        # [隔离] 同文件 GGUF (UD-IQ2_XS) 对照引擎
│   └── gemv_bf16_v0..v4, ...        # [隔离] Stage 1–5 渐进教学内核（对应 LEARNING_TREE.md）
├── bench/                           # run_q4sm120_final、run_qwen4_real_opt、bench_six_dim.py 与微基准
├── verify/                          # 六层校验器、eval_long_context.py、test_server_protocol.py、test_longctx_modules.cu
├── scripts/                         # HTTP 服务（C ABI + proto=2）、权重打包、lint_all.sh、check_repo_harness.py
├── skills/gpu-kernel-opt/           # 可复用硬件无关 SASS+NCU 白盒优化 Skill
└── docs/
    ├── whitebox/                    # 活跃格式规范、nsys/ncu 剖析与六维/128K 验证报告
    ├── visuals/                     # 26 页零外链离线互动图解
    └── archive/                     # 历史阶段报告归档（默认会话不加载）
```

- **开源协议**：采用 **[MIT License](LICENSE)** 开源。第三方声明与净室归属详见 **[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)**。
