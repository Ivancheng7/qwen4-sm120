# qwen4-sm120 开发与学习协作规则

## 项目定位

在 **RTX 5060 Ti 16 GB（`sm_120`，WSL2 Ubuntu 26.04）** 上，从零构建一套 **L3 级零 cuBLAS** 的 `Qwen4-35B-A3B` 自定义 CUDA 内核库与单用户多会话（2–4 会话、128K 原生 / 1M 可扩展）本地推理引擎，同时通过 `LEARNING_TREE.md` 持续沉淀用户的底层 GPU 知识树。

### 权威文档索引（Single Source of Truth）
- **架构地图、模块边界与 Non-Goals**：[`ARCHITECTURE.md`](ARCHITECTURE.md)
- **已落锤架构决策（ADR，勿反复推翻）**：[`docs/DECISIONS.md`](docs/DECISIONS.md)
- **硬件天花板、Qwen4 张量契约与参考源码**：[`HANDOFF.md`](HANDOFF.md)
- **活体学习树与真卡实测证物**：[`LEARNING_TREE.md`](LEARNING_TREE.md)
- **PR 清单与白盒优化流程**：[`CONTRIBUTING.md`](CONTRIBUTING.md)
- **跨工具入口垫片**：[`CLAUDE.md`](CLAUDE.md)（仅指向本文与确定性门禁，不重复写规则）

---

## 核心工程红线

1. **零第三方算子库**：核心计算库 `libqwen4_sm120` 与旗舰推理二进制仅允许链接 `libcudart`（+ `pthread`）；**严禁**在 `include/`、`kernels/` 或核心链接目标中引入 `cuBLAS`、`cuBLASLt`、`cuDNN`、`CUTLASS`、`FlashInfer`、`ggml` 或 `PyTorch`。`cuBLASLt` 与 `PyTorch` 仅允许放在 `bench/`（受 `QWEN4_BUILD_CUBLAS_JUDGES` 隔离）和 `verify/`、`scripts/` 作为裁判或离线打包工具。
2. **硬件架构纪律（`sm_120a`）与可移植性**：
   - 工具链固定 `CUDA_HOME=/usr/local/cuda-12.8`（`nvcc 12.8.93`）+ `CUDAHOSTCXX=/usr/bin/g++-14` + `-arch=sm_120a`（`env.sh`）。
   - 消费级 Blackwell `sm_120` **不支持** `tcgen05`（UMMA）与 `wgmma`；Tensor Core 路径使用 warp 级 `mma.sync`（含 `kind::mxf8f6f4` 2× FP8 与 `kind::mxf4nvf4` NVFP4）+ `ldmatrix` + TMA。
   - **运行时硬件自探测**：核心运行时必须调用 `include/qwen4_sm120/common.cuh` 中的 `qwen4::hw::query_sm_count()` / `query_l2_bytes()` / `query_device_info()`，禁止在新代码里硬编码 `36` SM 或 `32 MiB` L2。
   - **错误处理与零 `exit()`**：`include/` 与 `kernels/` 严禁调用 `exit()` / `_exit()` / `abort()`；CUDA 内存分配与关键运行时调用必须使用 `CUDA_RETURN_IF_ERROR` / `CUDA_TRY_CLEANUP` 显式向上传播错误，禁止吞错继续执行。
3. **编译、同步与性能铁律**：
   - 每个核编译必须输出 `ptxas -v` 资源报告，强制 **`0 B stack frame`、`0 spill stores/loads`**（由 `scripts/ci_check_ptxas_and_symbols.py` 机械门禁）。
   - 性能跑分必须使用冷 L2 清刷（≥ 3× L2 且 ≥ 64 MiB）+ 消除 WDDM 抖动（多轮中位数 / CUDA Graph），并与 `HANDOFF.md` 中的 5060 Ti 实测天花板换算 MBU / MFU。
   - 数值校验使用分层误差（`max_abs_err` + `cosine_similarity`），不强求 `bit-exact`，但不得牺牲正确性换速度。
   - 绝不修改外部只读参考仓库（`$QWEN4_BENCH_DIR` 或 `<external-ref-repo>`，仅只读参考）。
4. **Windows ↔ WSL2 同步与 Build/GPU 互斥锁**：
   - **唯一源码真相（Canonical Source）= Windows 工作区 `<repo-root>`**；WSL2 原生 ext4 副本（`$QWEN4_ROOT`）仅承载 `build*` 与本地大权重（`models/`）。**严禁**直接修改 WSL2 副本里的源码；构建或跑卡前先从 Windows 同步源码到 `$QWEN4_ROOT`。
   - **独占 Build/GPU 锁**：WSL2 主机内存仅 `15 GiB`（触发 `init.scope` `oom_kill=1` 会在 90s 后杀掉整个 WSL），RTX 5060 Ti 仅 `16 GiB` 显存（WDDM 桌面常驻约 `1.5–2.2 GiB`）。所有 `nvcc` 编译上限 `-j2`，同一时间**最多运行 1 个 GPU 任务**。
5. **代码洁癖、上下文瘦身与隐私红线**：
   - **严禁过程黑话**：新增或重构的源码、头文件、脚本、文件名、注释与标识符中，严禁出现阶段/优先级过程标签（如 `Phase 1/2/3/4`、`P0/P1/P2`、`Wave 1/2`）；统一使用领域语义命名。
   - **低噪声上下文**：历史过时报告归档于 `docs/archive/`，默认会话**不要读取 `docs/archive/`**，仅以 `AGENTS.md`、`ARCHITECTURE.md`、`docs/DECISIONS.md` 为当前真相。
   - **零隐私路径泄露**：所有源码、脚本、文档严禁硬编码个人 Windows 用户路径或本地绝对 `/root/...` 路径，统一使用 `<repo-root>`、`$QWEN4_ROOT`、`$QWEN4_BENCH_DIR`、`$QWEN4_MODEL_DIR`。
   - `.py` 与 `.sh` 文件强制使用 **LF** 行尾（禁止 CRLF）。

---

## 确定性 Repo Harness 自检命令

每次提交或交付前，先跑确定性 CPU 静态门禁（无需 GPU，秒级返回精确 `file:line` 与修复指令）：

```bash
# 1. 架构边界、零 exit、硬件可移植性、错误传播、过程黑话与文档同步检查
python3 scripts/check_repo_harness.py

# 2. 全仓 Lint + 零 cuBLAS 审计 + 隐私/密钥防泄露 + Harness 综合门禁
bash scripts/lint_all.sh

# 3. 安装本地 opt-in pre-commit 钩子（提交前自动执行 Harness）
bash scripts/install_git_hooks.sh
```

---

## 常见踩坑速查（Common Traps）

- **工具链版本错配**：必须 `source env.sh`（CUDA 12.8 + `g++-14`）；系统默认 `g++ 15.x` 被 `nvcc 12.8` 拒绝，`/usr/local/cuda-13.1` 会在 glibc 2.43 下报错。
- **CUDA C++ 标准**：`CMakeLists.txt` 刻意将 Host C++ 设为 C++20、CUDA `.cu` 设为 C++17，以规避 `nvcc 12.8.93 (cudafe++)` + `g++-14` 在 `stl_construct.h` 触发的 EDG ICE。
- **WDDM 共享内存静默换页**：16 GB 显存被权重占去 ~14.4 GiB 后，GPU 侧 KV/工作区必须严控在 ~1 GiB 以内；超限会触发 Windows WDDM Shared GPU Memory 跨 PCIe 换页导致吞吐腰斩。
- **单向热 L2 幻觉**：连续微基准若不在每次被测 launch 前清刷 ≥ 3× L2，读出的是 L2 命中带宽而非真实 GDDR7 带宽。
- **WSL2 WDDM `compute-sanitizer` 权限门**：未在 Windows 宿主机以管理员运行一次 `EnableDebuggerInterface.bat` 时，WSL2 下 `compute-sanitizer` 会报 WDDM debugger interface 不可用；常态替代门禁为 `CUDA_LAUNCH_BLOCKING=1` + 显式 `cudaError_t` 传播 + `0xFF` 输出缓冲投毒 + `ptxas -v` 零溢出。

---

## 教学与学习树纪律（`LEARNING_TREE.md`）

本项目是**实战 + 深度学习并重**，禁止一次性塞入多个复杂优化把用户甩在后面：

1. **单变量渐进**：每个核心算子按 `v0 → v1 → v2 → ...` 拆分，每次迭代只引入 **1 个核心硬件优化点**，用极简独立 `.cu` 实现并跑裁判对比前后真数据。
2. **实时维护 `LEARNING_TREE.md`**：
   - `[ ]` 未解锁 | `[?]` 用户提出的不懂/卡壳点（最高优先级，讲透或做小实验证伪后再消）| `[~]` 原理看懂 | `[✓]` 实操已掌握（必须挂钩本机 5060 Ti 实测前后数据）。
   - 每次用户提问卡壳点或完成一轮实测过关，及时同步更新 `LEARNING_TREE.md` 的「我学了什么 / 我不懂什么 / 实操证物」。
3. **验证驱动**：尽量用 5060 Ti 实测数字（`ncu`、`ptxas`、破坏性对比实验）回答疑问，而不是空讲概念。
