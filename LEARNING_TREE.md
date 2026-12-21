# 🌱 Qwen4 `sm_120` 极限内核学习树（RTX 5060 Ti 16 GB）

> **可视化知识网（离线双击即开）**：每次更新本文件时，同步更新同目录的 `LEARNING_GRAPH.html`（Obsidian 风格力导向节点网 + 技能树，100% 离线自包含无 CDN 依赖）与 `docs/visuals/index.html`（全部 26 个离线互动图解）。
>
> **使用规则**：这棵树记录每一轮真实学习轨迹，绝不虚标。
> - `[ ]` 未学懂通关（含 `[🔬 真卡实测 PASS · 待学习]`——代码已在 5060 Ti 真卡 4 门全绿通过，但绝不替用户虚标 `[✓]`，待你亲自吃透原理再点绿！）
> - `[?]` **我不懂 / 卡壳点**（随时追加，最高优先级，讲透并用实验证伪后再消）
> - `[~]` 原理看懂（听懂概念，尚未在本卡实操验证）
> - `[✓]` **实操已学会**（必须附带本机 RTX 5060 Ti 前后实测数据 / `ncu` / `ptxas` 证物）

---

## ❓ 当前待消化疑问池（`[?]` 优先清零区）

- [?] **矩阵乘法时空翻转的账本**：为什么 GPU 定格第 `k` 拍拿 A 竖列 × B 横行？总计算量变了吗？省的是什么？（答：总计算量一模一样 `2N³`，省的是重复去显存搬运的次数，按块从搬 2048 遍降到几十遍！）

---

## 0. 前置锚点：本机硬件物理天花板（已完成基线摸底）

- [✓] **0.1 认识自己的显卡天花板（RTX 5060 Ti `sm_120`）**
  - **已证实硬件基线**：36 SMs，32 MiB L2，GDDR7 理论 `448.0 GB/s` / 实测 D2D **`382.94 GB/s`**（`cudaMemcpyAsync` `387.88 GB/s`）；`cuBLASLt` BF16 `48.97 TF` / FP8 `101.67 TF` / NVFP4 **`352.75 TF`**；`QuACK` 2× FP8 **`168.84 TF`**。
  - **已证实架构边界**：`sm_120` 无数据中心 TMEM，不支持 `tcgen05` / `wgmma`（`DeepGEMM` 实测被 `ptxas` 拒绝），必须走 `mma.sync`（`kind::mxf8f6f4` / `kind::mxf4nvf4`）+ `ldmatrix` + TMA。
- [✓] **0.2 亲手读懂铁面裁判的输出**（`ptxas -v` 寄存器与 spill、冷 L2 清刷、WDDM `~60 µs` 抖动识别、`ncu` Roofline 定性）
  - **已证实证物**：`ptxas -v` 读懂寄存器随身口袋与 `0 B stack / 0 spill` 门禁（`v0` 实测 `36 regs / 0 spill`）；`96 MiB` 冷 L2 清刷揭穿 `cuBLASLt` `2048×2048` 热 L2 `760.34 GB/s`（170% 理论带宽）假象，回归真实 `341.67 GB/s`（89.22% D2D）；CUDA Graph 将 `512×2048` WDDM 尾延迟 `p95` 从 `334.59 µs` 压回 `194.62 µs`。
  - **核心收获**：自主悟出 Prefill（`GEMM`，算力墙）与 Decode（`GEMV`，搬运带宽墙）的本质差异及工业界 **PD 分离** 的第一性原理。

---

## 1. 带宽墙主干：Decode 窄矩阵 GEMV（Qwen4 `2048×2048` / `2048×512`）

> 靶子：GDDR7 实测上限 `382.94 GB/s`（目标 ≥ 85% = `325+ GB/s`）；对比 `QuACK` W4A16 `1×2048×512` `2.79 µs`。

- [✓] **1.1 `v0 Naive GEMV`**：定位未合并访存与低带宽红灯
  - **本机 5060 Ti 实测红灯（Cold L2 CUDA Graph）**：`2048×2048` `190.88 µs` / **`43.99 GB/s`（11.49% MBU，慢 `cuBLASLt` 7.77×）**；`512×2048` `190.91 µs` / **`11.01 GB/s`（2.88% MBU，慢 15.91×）**；`2048×512` `51.58 µs` / **`40.75 GB/s`（10.64% MBU，慢 5.09×）**。
  - **核心定位**：① 1 线程 1 行导致跨行步长 `K×2B` 未合并读（每 32B 快递箱仅用 2B = `6.25%` 利用率，连热 L2 都不变快）；② `N=512`/`2048` 仅起 2/8 Block，36 SM 中 34/28 个闲置摸鱼（解释了权重小 4 倍但耗时一模一样 `190.9 µs`）。
- [✓] **1.2 `v1 Coalescing + Warp-per-Row`**：理解 Global Memory 合并访存与 32 线程事务对齐
  - **本机 5060 Ti 实测飞跃（Cold L2 CUDA Graph，仅改 1 个变量）**：
    - `2048×2048`：`190.88 → 26.62 µs` / **`43.99 → 315.38 GB/s`（82.36% MBU，暴涨 `7.17×`，追到 `cuBLASLt` 92.2%！）**；热 L2 飙至 `1085.37 GB/s` 证明 L1TEX 拥堵已彻底疏通。
    - `512×2048`：`190.50 → 12.29 µs` / **`11.04 → 171.08 GB/s`（44.68% MBU，暴涨 `15.50×`，追到 `cuBLASLt` 97.9%！）**。
    - `2048×512`：`51.23 → 10.18 µs` / **`41.03 → 206.59 GB/s`（53.95% MBU，暴涨 `5.03×`，追平 `cuBLASLt` 99.8%！）**。
  - **体检与残余瓶颈**：`ptxas -v` `39 regs / 1024 B smem / 1 barrier / 0 spill`（PASS）；SASS 仍含 58 条标量 `LDG.E.U16`（留给 `v2 float4`）与 6 条 `BAR.SYNC` + 17 条 SMEM `STS/LDS`（留给 `v3 Shuffle`）。
  - **同步消问收获**：彻底搞懂 Qwen4 每一层的 `主投影 / MoE Gate&Up / MoE Down` 与 **`35B-A3B` 稀疏 MoE**（256 专家大知识库 + 每次仅叫醒 8 位 = 高智商低搬运）。
- [✓] **1.3 `v2 128-bit 向量化（float4/uint4）`**：减少访存指令发射压力
  - **本机 5060 Ti 实测里程碑（Cold L2 CUDA Graph，仅改 1 个变量，首次反超官方 `cuBLASLt`！）**：
    - 🏆 **`512×2048`**：`12.22 → 10.18 µs` / **`171.98 → 206.59 GB/s`（`1.20×`，反超 `cuBLASLt` 达 `107.70%`！）**
    - **`2048×2048`**：`26.59 → 24.59 µs` / **`315.76 → 341.44 GB/s`（89.16% MBU，贴脸 `cuBLASLt` 99.67%！热 L2 飙至 `1529 GB/s` 为官方 2×！）**
    - **`2048×512`**：`10.22 → 10.21 µs` / **`205.94 GB/s`（100.31% `cuBLASLt`，短 K 下暴露 6 次 `BAR.SYNC` 黑板尾开销！）**
  - **体检与 SASS 实锤**：`ptxas -v` 依然保持 **`39 regs`（零增长） / `1024 B smem` / `1 barrier` / `0 spill`**；SASS 确认热路径由 `LDG.E.U16` 切换为 `LDG.E.128`，动态访存指令精准砍 **8.0×**（`128 → 16` 条）。
  - **同步消问收获**：吃透 `128-bit` 硬件满口径原理（`128 ÷ 16 = 8` 颗 BF16，无 256-bit 标量加载指令）、SM 内部硬件交叉开关（Shuffle Unit）与 `__syncthreads()` 栅栏罚站机制。
- [✓] **1.4 `v3 Warp Shuffle 规约（__shfl_xor_sync）`**：寄存器级归约，零 SMEM 同步开销
  - **体检与 SASS 彻底清零**：`ptxas -v` **`40 regs / 0 B smem (1024→0) / 0 barriers (1→0) / 0 spill`**；SASS 确认 **`BAR.SYNC 6 → 0`**、**`STS+LDS 17 → 0`**、**`SHFL.BFLY 0 → 5`**，`v3 vs v2` 逐位零误差（`max_abs = 0.000000`）。
  - **本机 5060 Ti 全线追平/反超 `cuBLASLt`（Cold L2 Graph）**：
    - `2048×2048`：`24.58 µs` / **`341.67 GB/s`（89.22% MBU，`100.07%` `cuBLASLt`）**
    - `512×2048`：`9.86 µs` / **`213.30 GB/s`（55.70% MBU，`121.43%` `cuBLASLt`！）**
    - `2048×512`：`9.89 µs` / **`212.61 GB/s`（55.52% MBU，`102.91%` `cuBLASLt`！）**
  - **冷/热 L2 科学排除法收获**：Warm L2 下短 K `2048×512` 实测猛涨 **`+13.4%`**（`2.33→2.06 µs`, `1022 GB/s`），证明砸黑板实省 `0.14–0.27 µs`；从而用排除法确认两个 2 MiB MoE 形状冷 L2 剩余的 `~4.4 µs` 缺口全在 `1.5 v4`（Split-K 尾波与多行复用）。
- [✓] **1.5 `v4 Split-K & 多行寄存器复用`**：解决小输出维度（`N=512`）喂不满 36 个 SM 的 Tail Effect
  - **本机 5060 Ti 真卡实测曲线与三定律（全 8 核 `40–42 regs / 0 B smem / 0 barriers / 0 spill`，零 `cuBLAS`）**：
    - **① 车间饿死才用 Split-K**：`128×8192`（2 MiB，仅 16 工队饿死 20 SM）切 `S=4/8` 从 `14.90 → 10.27 µs`（**暴涨 `+45%`**，反超 `cuBLASLt` `119%`）；但切到每段 `< 32` 铲（`2048×512` `S=16` 仅 4/32 干活）惨崩 `0.45×`（`22.56 µs`）。
    - **② 车间已满选零门票小工队 `SmallBlk(W=2)`**：`512×2048`（已有 64 工队）硬上 Split-K 被 ~1–2 µs 合账门票倒贴，反而是零门票 `SmallBlk(W=2)` 跑出 **`9.79 µs / 214.69 GB/s`（反杀 `cuBLASLt` 121.6%！）**，`2048×512` 跑出 **`9.86 µs / 213.30 GB/s`（103.9%）**。
    - **③ 超大 N 才用多行复用 `R=4`**：小矩阵 `512×2048` 用 `R=4` 饿死车间跌成 `0.71×`；大矩阵 **`8192×2048`（32 MiB）用 `R=4` 飙至 `379.46–380.01 GB/s`（99.1%–99.2% D2D 硬件物理极限！）**。
  - **同步消问收获**：吃透 `NVFP4`（`E2M1` 4-bit 浮点 + 每 16 数配 1 个 FP8 局部放大镜）与 `W4A16`（Decode）vs `W4A4`（Prefill）的本质区别。
- [✓] **1.6 `v5 Weight Repack + 低比特反量化（FP8 / NVFP4 W4A16）`**：内存排布优先于指令微调，逼近 85%+ MBU
  - **本机 5060 Ti 实测通关证物**：`2048×512` `v5c Tile-4×256` 实测 **`2.70 µs`（220.8 GB/s，正面反超 `QuACK` `2.79 µs`，较未重排 `3.44 µs` 提速 `+27.6%`，`max_abs = 0.000000`）**；`8192×2048` 榨出 **`399.4 GB/s`（`3.66×` BF16 `cuBLASLt`）**；`ptxas` `40–43 regs / 0 spill`，SASS 实锤原生 `F2FP.F16.E2M1`；彻底串通 `1.5` 多行复用（`R=4`）与礼盒打包把 6 条 LDG 砍成 3 条的底层逻辑（配套图解 `docs/visuals/21_v5_lowbit_finale_bench.html`、`22_weight_repack_6to3.html`）。

---

## 2. 算力墙主干：Prefill / Batch Tensor Core GEMM（`sm_120a`）

> 靶子：BF16 `48.97 TF`（`ThunderKittens` 100 行 `48.81 TF`）；2× FP8 `168.84 TF`（`QuACK`）；NVFP4 `309–352 TF`。
> 避坑锚点：`garlic-inference` 标量 FMA 在 `M=64` 塌到 `0.985 TF`。
> 当前总状态：**✅ `2.1–2.8` 全员已通过 RTX 5060 Ti 4 道硬门禁真卡实测 PASS**（`libqwen4_sm120.a` 0 第三方库、12 核全员 `0 B stack / 0 spill`，图解 `docs/visuals/23_stage2_gemm_pipeline.html` 已同步真卡战报；复选框保留 `[ ]` 待你亲自学透再点 `[✓]`）。

- [ ] **2.1 `v0 Naive GEMM`**：理解为什么无复用 GEMM 卡死在带宽墙
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `37 regs / 0 B SMEM / 0 spill`；冷 L2 Graph 实测 `512×2048²` `0.35 TF`、`2048³` `0.34 TF`、`4096³` `0.34 TF`（边界 `137×263×144` / `73×131×99` vs FP64 `cos≥0.9999958 PASS`）；图解 `13`/`20`/`23`。
- [ ] **2.2 `v1 Shared Memory Tiling`**：把全局访存降 `B` 倍，算清 SMEM 容量与 Occupancy 权衡
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `43 regs / 8192 B SMEM / 0 spill`；冷 L2 Graph 实测 `512×2048²` `0.71 TF` (`2.0×`)、`2048³` `0.68 TF`、`4096³` `0.66 TF`（全形状精度 PASS）；图解 `23`。
- [ ] **2.3 `v2 2D Register Tiling（外积累加）`**：把算术强度拉出 SMEM 瓶颈，盯死 `ptxas` 0 spill
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `124 regs / 16384 B SMEM / 0 spill`（`__launch_bounds__(256, 1)` 锁死零溢出）；实测暴涨 19× 至 `512×2048²` `12.41 TF`、`2048³` `12.94 TF`、`4096³` `12.95 TF`；图解 `04`/`20`/`23`。
- [ ] **2.4 `v3 SMEM Swizzle 消除 Bank Conflict`**：用 `ncu` 实测 Bank Conflict 清零前后差异
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `127 regs / 16384 B SMEM / 0 spill`；XOR 零填充错位将算力再推至 `512×2048²` `14.30 TF`、`2048³` **`14.81 TF` (+14.5% vs v2)**、`4096³` `14.06 TF`；图解 `18`/`19`/`20`/`23`。
- [ ] **2.5 `v4 cp.async / TMA 双缓冲软件流水线`**：搬运与计算重叠，掩盖全局访存延迟
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `234 regs / 32768 B SMEM / 0 spill`；实测 `512×2048²` `12.85 TF`、`2048³` `13.07 TF`、`4096³` `12.44 TF`（反直觉教学证物：标量 FMA 下 3-stage 推高寄存器降并发，直到 `2.6` 点亮 MMA 才彻底释放！）；图解 `23`。
- [ ] **2.6 `v5 内联 PTX mma.sync + ldmatrix（BF16）`**：真正点亮 Tensor Core，追向 `45+ TF`
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` **`144 regs / 36864 B SMEM / 0 spill`**；🏆 `2048³` **`45.78 TF` (`375.2 µs`, 101.08% 正面反超 `cuBLASLt` 45.29 TF!)**、`4096³` **`49.97 TF` (`2750.2 µs`, 98.81% cuB / 146.6× vs v0)**、`512×2048²` `40.16 TF`，全档 `max=0.000000, cos=1.0000000 PASS`；图解 `23`。
- [ ] **2.7 `v6 sm_120a 杀手锏：kind::mxf8f6f4（2× FP8）`**：亲手反超 `cuBLASLt 12.8`（`101.67 TF`）冲向 `150+ TF`
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `v6a 142/214r`、`v6b 164/244r`（全员 `0 spill`）；🏆 `4096³` **`v6a 166.63 TF` (`824.8 µs`, 161.96% 暴打 `cuBLASLt FP8 102.88 TF`!, 98.69% QuACK)**、`v6b MXFP8` `118.21 TF` (`114.9%`)、`2048³` `139.81 TF` (`150.0%`)，`v6a max=0.000000, cos=1.0 PASS`；图解 `23`。
- [ ] **2.8 `v7 sm_120a 原生 NVFP4（kind::mxf4nvf4 block-scaled）`**：打通 W4A4 冲向 `260–310+ TF`
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `164 / 252 regs / 0 B stack / 0 spill`；🏆 `4096³` **`212.90 TF` (`645.6 µs`, 206.93% cuBLASLt FP8, `cos=0.9999984 PASS`)**、`2048³` **`167.75 TF`（反超 QuACK `154.90 TF`!）**、`512×2048²` `123.36 TF`（`137×263×192` vs FP64 `cos=0.9999986 PASS`）；图解 `15`/`23`。

---

## 3. Qwen4 序列核心主干：Gated DeltaNet（30/40 层）+ QSA（10/40 层）

> 靶子：GDN Decode `10.1–11.0 µs / 383 GB/s`（`FLA`/`Infernix`），8K Prefill `2.35 → 5.24 Mtok/s`；QSA Decode `17.3 µs`。
> 当前总状态：**✅ `3.1–3.5` 全员已通过 RTX 5060 Ti 4 道硬门禁真卡实测 PASS**（17 核全员 `0 B stack / 0 spill`、0 第三方库，图解 `docs/visuals/24_stage3_gdn_qsa_visual.html` 已同步真卡战报；复选框保留 `[ ]` 待你亲自学透再点 `[✓]`）。

- [ ] **3.1 GDN Decode 状态常驻融合递推核**（`Hk=16, Hv=32, D=128, conv=4`，FP32 状态常驻寄存器/SMEM，0 spill）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `48 regs / 0 B SMEM / 0 spill`；🏆 `gdn_decode_fused` **`10.24 µs`（min `9.09 µs` / `412.04 GB/s` = 107.6% D2D / 92.0% 理论，3.39× vs naive `34.82 µs`，直接反超 `Infernix 11.01 µs`！）**，Out `cos=0.9999986` / State `max=4.41e-8, cos=1.0 PASS`；图解 `24`。
- [ ] **3.2 GDN 因果短卷积融合核**（`W=4` 环形状态缓冲）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` Decode `56 regs` / Prefill `79 regs`（`0 spill`）；Decode 4-slot 环形 **`4.13 µs` (min `3.81 µs`)**，Prefill `2K` **`180.22 µs` (`372.8 GB/s`)** / `8K` **`721.52 µs` (`372.2 GB/s`, 97.2% D2D, `11.35 Mtok/s`)**，`cos=0.9999986 PASS`；图解 `24`。
- [ ] **3.3 GDN Prefill Chunkwise Parallel 核**（分块 WY 表示：块内 Tensor Core GEMM + 块间状态扫描）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `wy_prepare 96r` / `fused_scan_output 240r`（`0 spill`）；`2K` `3.076 →` **`0.936 ms` (`2.188 Mtok/s`, 3.29×)**、`8K` `14.528 →` **`3.546 ms`（min `3.528 ms`, `2.310 Mtok/s`, 4.10×，齐平 `FLA 3.49 ms`!）**，全档 `cos≥0.9999985 PASS`；图解 `24`。
- [ ] **3.4 QSA Indexer 核**（4-token 均值压缩 + 并行 GPU Top-512 选择）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `34/48/39 regs / 1280 B SMEM / 0 spill`（0 H2D/D2H）；16K 压缩 **`14.34 µs` (`365.7 GB/s`, 95.5% D2D)**；打分+原地 Radix Select Top-512：`8K` `12.32 µs` / `16K` `18.43 µs` / `32K` `28.69 µs`，**512/512 精确升序 + 对抗平局全过**；图解 `24`。
- [ ] **3.5 QSA Sparse FlashAttention / FlashDecoding 核**（`Hq=16, Hkv=2, D=256`，Online Softmax + Split-K，不落盘 `N×N`）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `partial_rope 19r` / `splitk 64r` / `flash_prefill 255r`（全员 `0 B stack / 0 spill`）；RoPE `64/256` 后 192 维 EXACT；Sparse Decode `974.06 →` **`26.69 µs` (`36.50×`)**；🏆 **Causal Prefill `2K` `855.9 µs` (`40.15 TF`, 82.0% MFU) 正面反超 `torch_sdpa` (`890.3 µs`) 与 `FlashInfer` (`892.8 µs`)，`4K` `3337.6 µs` (`41.18 TF`)**，`cos=0.9999990 PASS`；图解 `24`。

---

## 4. 算子融合与图级执行主干（消灭碎片读写与 Launch 气泡）

> 避坑锚点：`xinfer` Candle 封装因每步 `Tensor::zeros` 把 `14.27 µs` 拖成 `107.86 µs`。
> 当前总状态：**✅ `4.1–4.5` 全员已通过 RTX 5060 Ti 4 道硬门禁真卡实测 PASS**（全部核 `38–80 regs / 0 B stack / 0 spill`、0 第三方库，图解 `docs/visuals/25_stage4_fusion_pdl_visual.html` 已同步真卡战报；复选框保留 `[ ]` 待你亲自学透再点 `[✓]`）。

- [ ] **4.1 垂直融合：`Hyper-Connections (hc=4, lowrank=256) + RMSNorm`**（`ncu` 验收 DRAM 读写逼近理论最小值）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `80/40 regs / 0 spill`；`4.1A` `T=1` `7.95→4.10 µs` (**1.94×**)、`T=256` `20.45 µs` (`1.43×`)、`T=512` **`37.76 µs` (`1.62×`, `501.4 GB/s`)**、`T=1024` `86.06 µs` (**1.76×**)；`4.1B` 低秩 6→2 核 Cold `24.53→20.54 µs` (**1.19×**) / Warm `1.32×`，`cos=0.999999 PASS`；图解 `25`。
- [ ] **4.2 GEMM Epilogue 融合**（Bias / Scale / SwiGLU / 残差直接在寄存器写回阶段完成）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `40/39 regs / 0 spill`；`B=1` Gate&Up `18.46→14.34 µs` (**1.29×**)、Full FFN (5→2 核) `26.51→22.53 µs` (**1.18×**)；`B=8` Gate&Up **`93.79 µs` (`358.9 GB/s`, 93.7% MBU)**、Down+Res `50.78 µs` (`87.3%`)、Full FFN **`142.78 µs` (`354.7 GB/s`, 92.6% MBU)**，`cos=0.999999 PASS`；图解 `25`。
- [ ] **4.3 Router + Softmax + Top-8 + 归一化单核融合**
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `48/47 regs / 0B SMEM / 0 spill`；`4.3A` `T=1` `6.10→4.10 µs` (**1.49× / Warm 1.68×**)、`T=512` `9.89→6.14 µs` (**1.61× / Warm 1.80×**)、`T=4096` `26.86→16.38 µs` (**1.64×**)，`0/32768` 失配、`err≤1.06e-7 PASS`；`4.3B` 4→1 核全融合 `12.27→10.86 µs` (Warm **1.34×**)；图解 `25`。
- [ ] **4.4 Zero-Alloc 静态显存池（Arena）+ CUDA Graph**（`nsys` 验收零 CPU launch 气泡）
  - **`[🔬 真卡实测 PASS · 待学习]`**：40 层 120 核链（峰值 Arena 仅 `36.3 KB`）：Dynamic `2749.6 µs` (`68.74 µs/L`) → StaticArena Eager **`899.5 µs` (3.06×)** → StaticArena + CUDA Graph **`250.9 µs` (10.96×)** / Batched **`218.0 µs` (12.44× vs Dyn, 3.96× vs Eager!)**，`max_err=0.000000 PASS`；图解 `25`。
- [ ] **4.5 Blackwell PDL（Programmatic Dependent Launch）与 Persistent Kernel 探索**
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `44/38 regs / 0 spill`；实证 `PDL=SUPPORTED | Coop=180 CTAs/36 SMs`；16L 链 Eager `392.7 →` Coop Persistent **`231.9 µs` (1.69×)**，Graph Seq `163.4 µs` vs PDL Opt `163.9` / Bad `164.7 µs`（真卡实证 Graph 下 PDL 同步在 Warm 链反增开销 `99.3→134.5 µs`）；4.5B 8 专家 `98.54 →` Batched 2D **`90.90 µs` (`370.3 GB/s`, 96.7% MBU, 1.08×)**，`diff=0.000000 PASS`；图解 `25`。

---

## 5. 16 GB 整机系统收口主干：4 层微靶场 → 40 层 `Qwen4-35B-A3B` 实跑

> 靶子：`ik_llama.cpp` `95.97 tok/s` Decode、`ExLlamaV3` `4,207.5 tok/s` Prefill、`llama.cpp dio` `1.44 GiB` RAM。
> 当前总状态：**✅ `5.1–5.5` + PyTorch 4 层逐层裁判全员已通过 RTX 5060 Ti 4 道硬门禁真卡实测 PASS**（全库 13 文件 100+ 核 `0 B stack / 0 spill`、0 第三方库、`oom_kill=0`，图解 `docs/visuals/26_stage5_qwen4_40l_system.html` 已同步真卡战报；复选框保留 `[ ]` 待你亲自学透再点 `[✓]`）。

- [ ] **5.1 8 专家 NVFP4 Grouped MoE GEMM**（Token Permute + Grouped GEMM + Unpermute，对标 `CUTLASS 79d` `183 TF` / `Infernix` `383 GB/s`）
  - **`[🔬 真卡实测 PASS · 待学习]`**：`ptxas` `85–127 regs / 0 spill`；🏆 Decode 1-launch **`50.78 µs`（min `48.86 µs`, `313.75 GB/s`, min `326.08 GB/s`, 81.9% D2D，7.99× vs Eager / 1.97× vs Serial Graph，稳入 Infernix 靶区）**；🏆 Prefill `mxf4nvf4` Gate/Up `135.16 TF`、Fused G+U `153.68 TF`、**Down `149.71 TF` (pk `156.6 TF`, 174.3% CUTLASS 79d!)**，T=512 全链 `455.7 µs` (`1123.6 ktok/s`)，`cos≥0.999771–0.9999988 PASS`；图解 `26`。
- [ ] **5.2 4 层完整 Block 纯显存闭环**（`3× GDN + 1× QSA + MoE + HC`，与 PyTorch 逐层误差对齐）
  - **`[🔬 真卡实测 PASS · 待学习]`**：StaticArena `1811.2 MiB`（0 运行时分配），冷 L2 CUDA Graph **`484.51 µs` (min `480.83 µs`)**；🏆 **`verify/verify_4layer.py` PyTorch FP32 逐层裁判 4L×4step OVERALL PASS**（Router Top-8 **16/16 精确匹配**，`R_out` L0–L3 `cos = 0.9999969 / 0.9999941 / 0.9999919 / 0.9999891`）；图解 `26`。
- [ ] **5.3 40 层全量挂载 + DirectIO 异步 N-gram（Engram）查表 + VRAM L1 显存池**
  - **`[🔬 真卡实测 PASS · 待学习]`**：真盘 `O_DIRECT` 打开 `9.835 GiB` `ngram_embedding.safetensors`（`160,003,584` 行 × 128 shards，绕过 Page Cache）+ 64 MiB 16-Head 分区 L1 池：冷随机 `med 3393.6 µs/tok`，Zipfian L1 命中 `5.64%` (`avg 3018.2 µs/tok`)；🏆 **Layer 0–1 异步重叠后主线程关键路径等待仅 `75.40 µs/tok`**，Host `VmRSS 163.5 / Peak 285.3 MiB`；图解 `26`。
- [ ] **5.4 MTP 投机验证 + 30 层 GDN 状态快照回滚（State Rewind）**
  - **`[🔬 真卡实测 PASS · 待学习]`**：`61.875 MiB`（30×GDN FP32 + 30×Conv1D BF16 + `ring_pos`）：Snapshot **`340.93 µs` (`380.61 GB/s`, 99.4% D2D)** | Rewind **`343.60 µs` (`377.65 GB/s`, 98.6% D2D)**；🏆 猜错 2 步回滚重算 vs 真值 **`max_abs=0.000000 | out_bit_diff=0 | state_byte_diff=0`（逐位一致 PASS）**；图解 `26`。
- [ ] **5.5 端到端连贯生成 + 同卡正面对打 `llama.cpp` / `ik_llama.cpp` / `ExLlamaV3`**
  - **`[🔬 真卡实测 PASS · 待学习]`**（诚实口径：精确 Qwen4 维度 GPU 原地合成 40L NVFP4+Q2_G32 10,240 独立专家 + 真盘 `9.835 GiB` `O_DIRECT` Engram）：StaticArena `10.40 GiB` | 总显存 **`12.09 / 15.93 GiB`**（留 3.84 GiB 余量）| Host **`VmRSS 163.5 / Peak 285.3 MiB`（比 `llama.cpp dio` 省 5×）**；🏆 Decode TG128：`d=0` **`181.44 tok/s`**、`d=512` `177.72`、`d=2048` `172.66`、**带真盘 `O_DIRECT` Engram `115.61 tok/s`**（对标 `ik_llama 95.97`）；🏆 Prefill **PP512 `5,238.8` / PP2048 `5,332.5 tok/s`**（对标 `ExLlamaV3 4,208`）；MTP K=2 投影 **`258.74–290.28 tok/s`**；图解 `26`。

---

## 📝 实操学习日志（每过一课自动追加）

| 日期 | 树节点 | 实操改动（单变量） | 本机 5060 Ti 实测前后对比 | 解决的疑问 / 核心收获 |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-14 | `0.1` | 14 个开源项目全量摸底 | D2D `382.9 GB/s`；QuACK FP8 `168.8 TF`；Infernix GDN `11.0 µs`；`ik_llama` `96 tok/s` | 确立 `sm_120` 硬件边界（无 `tcgen05`、有 2× FP8 `mxf8f6f4`）与避坑基准线 |
| 2026-12-15 | `0.2`, `1.1` | 搭建铁面裁判 + `GEMV v0 Naive` 基线 | `2048²` `43.99 GB/s`(11.5%)、`512×2048` `11.01 GB/s`(2.9%) vs `cuBLASLt` `341.7`/`175.2 GB/s`；`ptxas` `36 regs / 0 spill` | 零黑话可视化打通 8 个核心概念；看懂未合并 6.25% 浪费、SM 闲置、冷热 L2 与 `0 spill`；自主串联出 **PD 分离** 底层原因 |
| 2026-12-15 | `1.2` | `v1` 单变量改为 1 Warp 32 线程横读 1 行 + SMEM 规约 | `2048²` `43.99 → 315.38 GB/s` (`7.17×`, 92.2% cuBLASLt)；`512×2048` `11.04 → 171.08 GB/s` (`15.50×`)；`2048×512` `206.59 GB/s` (99.8% cuBLASLt) | 实证 100% 快递箱合并访存 + 唤醒全部 36 SM 的巨大威力；彻底弄懂 Qwen4 主投影/Gate/Down 与 **35B-A3B 稀疏 MoE** 原理 |
| 2026-12-15 | `1.3` | `v2` 单变量升级 `uint4` 128-bit 加载（`LDG.E.128`） | `512×2048` **`206.59 GB/s`（107.7% 首次反超 cuBLASLt！）**；`2048²` **`341.44 GB/s`** (89.2% MBU)；`ptxas` 仍 `39 regs / 0 spill` | 动态加载指令精准砍 8×；吃透 128-bit 硬件口径上限、SM 交叉开关（Shuffle Unit）与 `__syncthreads()` 栅栏罚站原理 |
| 2026-12-15 | `1.4` | `v3` 单变量改用 `__shfl_xor_sync` 砸掉黑板与栅栏 | `SMEM 1024→0 B`、`BAR.SYNC 6→0`；三形状全线反超/追平 `cuBLASLt` (`100.1%`/`121.4%`/`102.9%`)；Warm `2048×512` **`+13.4%` (`1022 GB/s`)** | 用冷/热 L2 双镜实证归约耗时占比，并提前吃透 `1.5` Split-K 甜点曲线与多行寄存器复用（左手攥 1 次 `x` 连炒 4 口锅） |
| 2026-12-15 | `1.5` | `v4` 真卡实测 `Split-K` 曲线 (`S=1..16`) + `MultiRow` (`R=1..4`) + `SmallBlk(W=2)` | `128×8192` Split-K **`+45%`** (`119%` cuB)；`512×2048` `SmallBlk` **`214.7 GB/s` (`121.6%` cuB)**；`8192×2048` `R=4` **`379.5 GB/s` (99.1% 天花板!)** | 真卡证伪纸上猜想，沉淀 3 条实战选型铁律（饿死用 Split-K / 刚满用 SmallBlk / 溢出用 MultiRow），并彻底看懂 `NVFP4 W4A16` |
| 2026-12-15 | `1.6`（实测）& `2.1–5.5`（通宵冲刺） | `v5` NVFP4 W4A16 实测 + 全 2–5 关零 `cuBLAS` 内核/裁判/交叉审查闭环 + 4 页离线图解 `23–26` + `run_all_stages.sh` | `1.6` 真卡 **`2.70 µs` 反超 QuACK (`2.79 µs`)** / `399.4 GB/s` (`0 spill`)；通宵期间曾遇宿主机 WSL2 服务挂起，重启后进入全栈实测 | 完整沉淀全部 26 页零外链互动图解与零 `cuBLAS` 源码底座，严守诚实边界绝不虚标 |
| 2026-12-15 | `2.1–5.5`（全栈 31/31 真卡收官） | 重启 WSL2 后串行编译并跑完 6 大基准 + `verify_4layer.py`（全库 13 文件 100+ 核 `0 B stack / 0 spill`、`0` 第三方库、`oom_kill=0`） | **`2.6` 49.97 TF (2048³超cuB)** · **`2.7` 166.63 TF (162% cuB!)** · **`2.8` 212.90 TF** · **`3.1` 10.24 µs (412 GB/s)** · **`3.5` 40.15 TF 超 FlashInfer** · **`4.4` 12.44× (218 µs)** · **`5.1` 313.8 GB/s / 149.7 TF** · **`5.2` PyTorch 16/16 PASS** · **`5.3` 真盘 9.835 GiB `O_DIRECT` 异步仅 75.4 µs** · **`5.4` 0-bit-diff 回滚** · **`5.5` 40L 181.4 tok/s (带真盘 Engram 115.6) / PP2K 5,332 tok/s / 12.09 GiB VRAM / 163.5 MiB RSS** | 全栈 31/31 节点真卡实测 100% GREEN PASS；严格保持 `1.6` 与 `2.1–5.5` 复选框为 `[ ]`（知识网标青色 `tested`），待你醒来逐关学习消化再亲手点绿 `[✓]`！ |
| 2026-12-18 | `1.6` `[✓]` & `1.6+` (P5 提速消融) | 吃透 `1.6` Weight Repack（6→3）并点绿通关 Stage 1；对 `v5c` 做三项单变量真卡消融（`L1::no_allocate` + `uint2` 写回 + `K≥4096` `<8,8>`，并真卡证伪回退大 `N` `<4,1>`） | LM Head `680.7→672.4 µs` (**`426.2 GB/s`, 95.1% 理论光速!**)；`2048×512` **`2.66 µs`**；40L 纯显存 Decode **`188.80 → 190.50 tok/s`**（`-47.3 µs/tok`，`d=512` `185.58→187.44`，`4L` `484.5→471.0 µs`）；全核 `40–43 regs / 0 spill` + PyTorch 16/16 PASS | **反直觉硬核证伪**：纸上以为大 `N` 砍掉 SMEM/BAR 改 `<4,1>` 更快，真卡反而全面掉速（`-1.8 tok/s`）——因为 `40 regs` 满并发下 `<4,4>`/`<8,8>` 让同 CTA 内 4~8 Warp 连续突发 2.3~4.6 KB 拉满 GDDR7 Row-Buffer 命中率，彻底掩蔽了 1 次 `BAR.SYNC`！ |
| 2026-12-18 | `Decode P1–P7` 全栈冲刺（`[🔬 真卡实测 PASS · 待逐关学]`） | `/swarm` 6 路并行攻克 `P1` (`io_uring` QD=16 Engram)、`P2`（HC/GDN/QSA 融合砍 210 launches）、`P3`（MoE 局部屏障+无 `I2F` FP16x2 解包）、`P4`（Router 64 CTA+轻同步）、`P6`（QSA `HMMA.16816`）、`P7`（真 `T=3` MTP+自适应 `K`），经独立 `verifier` 全门禁复核（`docs/archive/decode_opt_verification.md`） | 40L 纯显存 Decode **`d=0 231.11` / `d=512 228.41` / `d=2048 224.03 tok/s`**（压进 `382.9 GB/s` 物理极限 **90.4%+**！）；真盘 `9.835 GiB O_DIRECT` Engram **`113.2 → 207.64 tok/s` (+83.4%)**；真 40L MTP `T=3` Code/JSON **`291.27 tok/s`**（击穿 `255` 物理墙！Math `K=0` 开销仅 **`+0.21%`**，30L 回滚 `0-bit-diff`）；PyTorch 4L **16/16 PASS**，`0 spill`，`0 cuBLAS`，`oom_kill=0` | 吃透冷/热 L2 三大深坑、P/D 耦合边界、前缀复用（KV+GDN 联合快照）与 GDN 门控 Delta 线性注意力原理；保留 `2.1–5.5` 复选框为 `[ ]`，后续逐关吃透再亲手点绿 `[✓]` |
| 2026-12-20 | `3.4–3.5` / `5.4–5.5` 扩展（`[🔬 真卡实测 PASS · 待学习]`） | 开源加固与 40L 128K 原生多会话闭环（`kernels/engine/longctx_adapter.cuh`、`libqwen4_sm120_capi.so`、`verify/test_longctx_modules.cu`）：FP64 Cody-Waite RoPE、无损随机/投机拒绝采样、GPU+Pinned-Host 分层 Paged KV（`BF16`/`FP8`/`Q4`）、10L QSA Indexer Top-512 与 CoW 多会话前缀缓存；同步确立 Repo Harness 7 道静态门禁（`scripts/check_repo_harness.py`，核心库全仓 0 `exit()`/`abort()`） | 单模块 18/18 新核 **`0 B stack / 0 spill`**、5/5 真卡全绿（QSA **12/12 针全中**，**128K FP64 RoPE `cos=0.9999988`**，40L 快照 `63.101 MiB` 零泄漏）；**40L `v2.3` 实机 128K 多会话（`--max-seq 131072 --kv-mode paged --kv-format fp8_e4m3 --max-sessions 4`）**：总显存 **`14,760 MiB`（剩余 `1,291 MiB` 零 WDDM 换页**，GPU KV+Idx `531.6 MiB` + Pinned Host `1.15 GiB`），共享系统提示前缀命中 **`prefix_matched=64`（`158.04 tok/s`）**，跨会话切回续接命中 **`prefix_matched=79`（TTFT `237.89 → 35.25 ms`, `6.7×` 加速）**；根因定位 `FP8_FAST` 偏置来自 W4A4 静态 `kActScale=1/8` + FP16-carry GDN（`fp8_w4a16` 恢复至 `93.75%` Top-1） | 掌握 16 GB 单卡原生 128K 与多会话前缀复用的物理账本（固定 Graph-safe block table 免重捕、30L GDN 恒定 ~63 MiB 异步换入换出 + 10L Indexer 4:1 压缩 + GPU/Host 分层 Paged KV 避免 WDDM 换页），以及 `FP64` 频率/角度规约在 `rope_theta=1e7` 下的必要性；复选框保持 `[ ]` 待亲自消化 |
| 2026-12-20 | `2.4` / `4.4` / `5.5` 白盒诊断（`[🔬 真卡实测 PASS · 待学习]`） | 40 层全栈 `nsys 2025.5.2` 时间线 + `ncu 2025.4.1`（WDDM 原生可用）微架构白盒体检 + `cpu_suffix_drafter.hpp` ASan/UBSan/TSan 审计（`docs/whitebox/DECODE_E8P_PROFILE_REPORT.md`） | **`nsys` 40L (`v2.3` hybrid, `148.32 tok/s`)**：`311.83 ms` 中 GPU 活跃 **`67.6%`** (`210.72 ms`) / Host 空泡 **`32.4%`** (`101.11 ms`，含 `1.30–1.61 ms/step` `cudaMemcpyAsync` 隐式同步与单 CTA `argmax_bf16_t1_kernel` `129.8 µs/tok`)；**`ncu`**：NVFP4 Decode 已达 **`88.1%` DRAM (`388.5 GB/s`)**，但 `moe_decode_hq_down_reduce_i512` 有 **`917,925` 次 SMEM LD Bank Conflict**（`short_sb=7.02` 将 DRAM 卡死在 **`27.6%` / `121 GB/s`**），FP8 MoE Prefill 有 **`1.20M` LD / `171K` ST Conflict** + 仅 **`16.3%` Occupancy**，`T=3` MTP 核有 `58K–116K` ST Conflict；Host SAM **0 ASan/UBSan/TSan 错误** | 用真卡 `nsys` + `ncu` 实锤：下一步端到端提速的头号金矿不在 NVFP4 GEMV（已 88% 满带宽），而在**消除 MoE/MTP SMEM Bank Conflict（Padding/Swizzle）**、**全 Pinned 标量回传消灭 Host 隐式同步**与**多 CTA 两阶段 Argmax**；复选框保持 `[ ]` 待逐关手拆 |
| 2026-12-20 | `5.5` 128K 与六维硬仗验收（`[🔬 真卡实测 PASS · 待学习]`） | `Q4_0` 全 GPU 驻留 128K KV（`768 MiB` 预算 + `420 MiB` WDDM 安全余量）+ 两级 LRU 前缀/非活跃会话页回收 + 全量 128K NIAH / 30 轮多会话实时 HTTP 压测 / 六维同卡对打 `ik_llama.cpp` 与 `llama.cpp`（`docs/whitebox/SIX_DIM_AND_128K_VERIFICATION_REPORT.md`） | **NIAH `4K–125K` 9/9 = 100%**（`125,222` tok 精确召回 `VEGA-7839-D050`，TTFT `136.78 s` / `915.5 tok/s`，HTTP Decode `73.7 tok/s`，显存 `15,162 MiB` / **`889 MiB` 空闲零换页**）；算数+代码回归 **8/8 (100%)**；`1536t` 长生成 prose+JSON **0% 重复**；30 轮 4 会话实时压测 **5/5 PASS**（`p50=72.6 ms`, `26` 次会话切换 `0` 错误）；**六维对打**：同文件 `UD-IQ2_XS` `PP2048 2,302`（**+9.7%** 超 `ik_llama` `2,099`），旗舰 `v2.3` 短文 **`193.7 tok/s`（1.90× `ik_llama`、`2.213 tok/J`）**、冷启 **`4.83 s`**（vs `llama.cpp 12.33 s`）、`120.8 s` 热稳态 **`125.5→130.3 tok/s`（`0` 降频、`47.0°C`）**；全库 `0 B stack / 0 spill`、`0` 第三方库、严格 `0 exit/abort` | 实证单张 16 GB 消费卡跑通原生 128K + 多会话服务的核心工程定律：`FP8_E4M3` 超过 ~44K 溢出 Host 会被 PCIe 随机读拖慢，切 `Q4_0`（`720 MiB`）+ LRU 前缀页回收可将整段 128K 钉死在 GPU 显存内；同时诚实记录 `mtp40 + 128K Q4_0` 叠加会触碰 WDDM 共享显存边界；复选框保持 `[ ]` 待逐关吸收 |
