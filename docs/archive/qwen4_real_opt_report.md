# White-Box Optimization Report: Zero-cuBLAS `sm_120a` Real-Weight `Qwen4-35B-A3B-UD-IQ2_XS` Engine (Track A Prefill + Track B Decode)

- **Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a` / GB206, 36 SMs, 32 MiB L2, `448.0 GB/s` theoretical GDDR7 / `382.94 GB/s` measured D2D, `48.97 TF` BF16 TC)
- **Host / OS**: WSL2 Ubuntu 26.04 (`15 GiB` Host RAM cap, `CUDA 12.8.93`, `g++-14`, `-arch=sm_120a`)
- **Model**: Real `$QWEN4_BENCH_DIR/models/Qwen4-35B-A3B-UD-IQ2_XS/Qwen4-35B-A3B-UD-IQ2_XS-00001-of-00002.gguf` (`40` active layers + `248,320` `Q6_K` LM Head, plus `10.73 GiB` SSD-resident PLE/Engram `00002-of-00002.gguf`)
- **Core Library Linkage**: **`libcudart` ONLY** — ZERO `cuBLAS`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, `llama.cpp`, or `PyTorch` in the inference path!
- **Methodology**: Universal `gpu-kernel-opt` 4-Beat White-Box Telemetry Workflow (Beat 1 Physical Roofline Floor -> Beat 2 Hard Invariants -> Beat 3 Bilateral SASS+NCU Diff -> Beat 4 Iterative Reflexion & Verification)

---

## 1. Executive Headline: Crushing Both Baseline v0 AND `ik_llama.cpp` Champion

| Metric (Real `Qwen4-35B-A3B-UD-IQ2_XS` on RTX 5060 Ti) | Untouched v0 (`run_qwen4_real`) | `ik_llama.cpp` Champion (`cuBLAS`) | **Ours OPT (`run_qwen4_real_opt`, Zero-cuBLAS)** | **Gain vs v0 / vs `ik_llama.cpp`** |
|---|---:|---:|---:|---:|
| **Decode EN (Wall / GPU)** | `57.2 tok/s` (`17.48 ms`) | `95.97 tok/s` (`10.42 ms`) | **`119.50–122.76 tok/s` wall / `122.04–125.15 tok/s` GPU (`7.99–8.19 ms/tok`)** | **`2.15×` vs v0 \| `+25%–28%` vs `ik_llama.cpp`!** |
| **Decode ZH (Wall / GPU)** | `56.2 tok/s` (`17.79 ms`) | `95.97 tok/s` (`10.42 ms`) | **`117.99–121.41 tok/s` wall / `120.02–123.50 tok/s` GPU (`8.10–8.33 ms/tok`)** | **`2.16×` vs v0 \| `+23%–27%` vs `ik_llama.cpp`!** |
| **Decode Roofline SoL (`t_floor = 6.35 ms` / `157.5 tok/s`)** | `36.3%` SoL (`2.75×` floor) | `60.9%` SoL (`1.64×` floor) | **`77.5%–79.5%` SoL (`1.26×` floor!)** | **Nearly 80% of physical GDDR7 D2D SoL!** |
| **TTFT (`28–30` tok real prompts)** | `149.0 ms` | — | **`46.61–50.76 ms`** | **`3.1×` faster TTFT!** |
| **`PP512` (Real 40-Layer Prefill)** | `402–408 tok/s` (`1,253.3 ms`) | `1,439.4 tok/s` (`355.7 ms`) | **`2,840.89 tok/s` (`180.23 ms`)** | **`7.0×` vs v0 \| `1.97×` vs `ik_llama.cpp`!** |
| **`PP2048` (Real 40-Layer Prefill)** | `~400 tok/s` (`~5,100 ms`) | — | **`2,604.70 tok/s` (`786.27 ms`)** | **`~6.5×` vs v0!** |
| **GPU VRAM Used (`15.928 GiB` total)** | `13.43 GiB` | — | **`13.299 GiB` (`2.629 GiB` free!)** | **`-130 MiB` lower VRAM!** |
| **Peak Host RAM (`VmHWM`) & `oom_kill`** | `137 MiB` / `0` | — | **`141.3 MiB` (`0.138 GiB`) / `oom_kill = 0`** | **< 1% of 15 GiB WSL2 RAM!** |
| **`ptxas -v` Stack / Spills** | `0 B / 0 / 0` | — | **`0 B stack / 0 spill stores / 0 spill loads`** | **100% 0-spill across all kernels!** |

---

## 2. Beat 1 — Physical Roofline Floor & Bottleneck Coordinates

From `docs/whitebox/real_iq2xs_sass_ncu_diff.md` (`scripts/whitebox_diff.py floor --hw-preset rtx5060ti_sm120`):
- **Decode-1 Logical Active Traffic**: `2,430.55 MB/tok` (`984.9 MB Q6_K` + `519.1 MB Q5_K` + `323.4 MB Q8_0` + `318.2 MB` routed `IQ2_S/IQ2_XS/IQ3_XXS` + `125.8 MB` 30× GDN FP32 state + `159.2 MB` F32/BF16) -> **`t_floor = 6.35 ms` (`157.5 tok/s`)** at `382.94 GB/s` D2D (`5.43 ms` at theoretical `448 GB/s`).
- **`PP512` Logical Work**: `12,233.15 MB`, `3,440.1 GFLOPs` -> **BF16 TC floor = `70.25 ms` (`7,288 tok/s`)**.
- **v0 Amdahl Bottlenecks Identified by Bilateral SASS+NCU Diff**:
  1. **Decode Smoking Gun #1 (`57.0%` of v0 Decode in 4 MoE kernels at `37.3 GB/s`)**: Placing `c_iq2xs_grid`, `c_iq2s_grid`, `c_iq3xxs_grid` in `__constant__` triggered 32-way constant-cache serialization (`LDC.64 c[0x3][R]`), driving `short_scoreboard` to **`81.62%` (`IQ2_XS`) / `91.80%` (`IQ2_S`)**!
  2. **Decode Smoking Gun #2 (Scalar FP32 Dequant vs INT8 `IDP.4A.S8.S8` `dp4a`)**: v0 ran `0` `__dp4a`, `28` `I2F`/`I2FP`, `16` `FSEL`, `2` `POPC`, and 4× larger FP32 activation loads.
  3. **Decode Secondary Wins**: Scalar 1-byte `Q6_K`, un-coalesced `Q5_K`, and `~200+` tiny HC/Router/Shared-Expert-Gate launches per token.
  4. **`PP512` Bottlenecks (`90.9%` in Top-5)**: Scalar MoE grouped kernels (`75.4%`) + un-promoted scalar `Q8_0` `hc_down_inject` GEMV (`15.5%`).

---

## 3. Iterative Optimization Progression (Track B Decode + Track A Prefill)

| Iteration | Key Architectural Change | Decode EN Wall / GPU (`ms/tok`) | `PP512` (`ms`) | Verified Root-Cause Impact |
|---|---|---:|---:|---|
| **v0 Baseline** (`run_qwen4_real`) | Scalar FP32 dequant + `__constant__` IQ2/IQ3 LUTs + 4×128 prefill chunks | `57.2 tok/s` (`17.48 ms`) | `408 tok/s` (`1,253 ms`) | `short_scoreboard = 81.6%–91.8%` on MoE; `37.3 GB/s` MoE |
| **v1a** (DP4A + `Q8_1` + `__constant__`) | Fused `BlockQ8_1` (40 B) + 128B-coalesced `Q6_K`/`Q5_K` + 2-Graph PLE overlap | `47.1 tok/s` (`21.2 ms`) | — | LMHead jumped to `1.04 ms` (`390+ GB/s`), but MoE still `15.0 ms` due to `__constant__`! |
| **v1b** (`__device__ const` + `__ldg` LUTs) | Moved `iq2xs/iq2s/iq3xxs/ksigns64` (`14,336 B`) to `__device__ const` `__ldg` + `#pragma unroll 1` on 8-expert Down | `111.13 / 114.10 tok/s` (`8.76 ms`) | — | **MoE slashed `15.00 -> 3.84 ms` (`3.9×`)!** Beat `ik_llama.cpp` (`95.97 tok/s`) by `+15.8%`! |
| **v1c** (`Q5_K` `u.s` + 0-SMEM MoE Down) | Precomputed `BlockQ8_1.s` eliminates `4× dp4a` in `Q5_K`; removed `5.76 KB` SMEM copy & barrier in MoE Down | `112.20 / 114.45 tok/s` (`8.74 ms`) | — | MoE dropped to `2.07 ms` (`294–333 GB/s`); `Q5_K` hit `47.3 us` (`369 GB/s`) |
| **v2** (5-Way Launch Fusion) | Fused `shexp_gate` into `router_topk8`; fused `hc_up+gate+mean->Q8_1` (`-81` launches); fused `ssm_out/attn_out+hc_post` (`-40` launches); 1024-thread `hc_rmsnorm`; 1-CTA/head GDN/QSA | `121.11 / 123.27 tok/s` (`8.11 ms`) | — | **`-161` launches/token!** `hc_rmsnorm` `6.8 -> 3.7 us`; `Q5_K` `46.5 us` (`372.9 GB/s`); LMHead **`415.2 GB/s`**! |
| **v3** (`sm_120` 1536-thr/SM Occupancy Tuning) | Tuned `opt_hc_up_gate_mean_q8_kernel` to `<<<64, 512>>>` (`3` CTAs/SM = all 64 CTAs resident simultaneously!) + 5-warp parallel `router+shexp` | **`122.76 / 125.15 tok/s` (`7.99 ms`)** | — | **Broke sub-8 ms/tok (`7.99 ms` GPU = `79.5%` SoL)!** |
| **v3 + Track A Prefill** (`qwen4_real_prefill_opt`) | Integrated `@sass-nvfp4`'s fused 0-scratch TC dense (`hc_down` `21.8×`) + grouped TC MoE (`12.3–14.9×`) + `kMaxBatch=512` (`21.04 MiB` scratch, `-56 MiB` net VRAM!) | **`119.50–122.76 wall / 122.04–125.15 GPU`** | **`2,840.89 tok/s` (`180.23 ms`)** (`PP2048`: **`2,604.70 tok/s`**) | **`7.0×` `PP512` vs v0, `1.97×` vs `ik_llama.cpp`, `3.1×` faster TTFT (`46.6 ms`)!** |

---

## 4. White-Box Hardware Telemetry (Static SASS + Single-Pass NCU)

### 4.1 Per-Kernel NCU Bandwidth Verification (`build/run_qwen4_real_opt`, Locked Base Clock)
- `opt_lm_head_q6_k_stage1_kernel` (`417.3 MB`): **`1,005.0 us`** -> **`415.2 GB/s`** (**`92.7%` of `448 GB/s` theoretical GDDR7 peak!**)
- `fast_bf16_gemv_kernel` (`PLE`): **`389.2 GB/s`**
- `dp4a_q6_k_gemv_kernel<2, false>`: **`385.5 GB/s`**
- `dp4a_q5_k_gemv_kernel<2>` (`30× attn_qkv_gate`): **`46.5 us` avg -> `372.9 GB/s`** (beats `ik_llama.cpp`'s `46.95 us`!)
- `opt_moe_gate_up_silu_q8_kernel<IQ2_S, IQ2_S>`: **`22.3–23.2 us` avg -> `330–354 GB/s`** (`10.1×` faster than v0's `233.1 us`!)
- `opt_moe_gate_up_silu_q8_kernel<IQ2_XS, IQ2_XS>`: **`23.0–23.8 us` avg -> `300–310 GB/s`** (`7.4×` faster than v0's `173.6 us`!)
- `opt_moe_down_reduce_hc_kernel<IQ2_S>` / `<IQ3_XXS>`: **`16.7 us` / `17.8 us`** (`235–251 GB/s`, `8.4×` faster than v0's `140.4 us`!)

### 4.2 Static `sm_120a` SASS Fingerprints (`scripts/whitebox_diff.py sass`)
- `opt_moe_gate_up_silu_q8_kernel<IQ2_XS, IQ2_XS>`: `64 regs`, `0 B stack`, `0 spills`, **`64 IDP.4A.S8.S8` (`__dp4a`)**, **`32 LDG.E.64.CONSTANT`** (L1TEX LUTs, **0 divergent `LDC.64`**!)
- `opt_moe_down_reduce_hc_kernel<IQ2_S>`: `54 regs`, `0 B SMEM`, `0 BAR`, `0 B stack`, `0 spills`, **`16 IDP.4A.S8.S8`**, **`4 LDG.E.64.CONSTANT`**
- `dp4a_q5_k_gemv_kernel<2>`: `59 regs`, `0 B SMEM`, `0 BAR`, `0 B stack`, `0 spills`
- `opt_lm_head_q6_k_stage1_kernel`: `64 regs`, `0 B stack`, `0 spills`, **`16 IDP.4A.S8.S8`**, **`32 LDG.E.CONSTANT`**

---

## 5. Honesty Gate: Real Coherent EN & ZH Generation (Combined Track A + Track B)

Decoded directly from `GENERATED_IDS_1` and `GENERATED_IDS_2` of the combined `build/run_qwen4_real_opt` run (`TTFT = 46.6–50.8 ms`, `Decode = 118–125 tok/s`, greedy `argmax`):

### Prompt 1 (English — 28 prompt tokens -> 100 generated tokens, clean `<|im_end|>`)
> Tensor Cores are specialized hardware units designed to perform mixed-precision matrix multiply-accumulate (MMA) operations, processing small blocks of data (e.g., 16x16) in a single instruction. They achieve this by executing a fused multiply-add operation on entire matrix tiles simultaneously, drastically reducing the number of instructions and memory accesses required compared to standard CUDA cores. This massive parallelism within the silicon allows them to deliver significantly higher throughput and energy efficiency for deep learning workloads.<|im_end|>

### Prompt 2 (Chinese — 30 prompt tokens -> 128 generated tokens)
> # GPU共享内存与矩阵乘法加速
>
> ## 什么是共享内存？
>
> 共享内存（Shared Memory）是GPU上一种**片上高速缓存**，位于每个流式多处理器（SM）内部，容量通常为几十到几百KB。它的核心特点是：
>
> - **速度快**：访问延迟远低于全局内存（DRAM），接近寄存器级别
> - **容量小**：相比全局内存的GB级容量，共享内存通常只有几十KB
> - **线程块内共享**：同一个线程块（Thread Block）中的所有线程可以访问同一块共享内存
> - **可编程**：程序员可以显式地将

---

## 6. Hard-Invariant Audit & Reproducible Build/Run Commands

### 6.1 Hard-Invariant Verification
- **`ptxas -v`**: `26/26` kernels in `kernels/qwen4_real_decode_opt.cu` (`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`) + `0` spills in `kernels/qwen4_real_prefill_opt.cu` and `bench/run_qwen4_real_opt.cu`.
- **`ldd build/run_qwen4_real_opt`**: ONLY `libstdc++.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libm.so.6` (+ static `libcudart`). Zero `cuBLAS`/`cuDNN`/`CUTLASS`/`FlashInfer`/`ggml`/`llama`/`torch`.
- **`nm -u`**: Zero references to forbidden libraries across `qwen4_real_decode_opt.o`, `qwen4_real_prefill_opt.o`, `run_qwen4_real_opt.o`.
- **Memory & Safety**: GPU VRAM = `13.299 / 15.928 GiB` (`2.629 GiB` free); Peak Host `VmHWM = 141.3 MiB`; `/sys/fs/cgroup/init.scope/memory.events` -> `oom_kill 0`.
- **Untouched Baseline & Read-Only Safety**: `kernels/qwen4_real_kernels.cu`, `bench/run_qwen4_real.cu`, and `$QWEN4_BENCH_DIR/` remain 100% untouched.

### 6.2 Exact Build & Run Commands (WSL2 Ubuntu 26.04)
```bash
source $QWEN4_BENCH_DIR/env.sh
cd $QWEN4_ROOT

# Compile Track B Decode + Track A Prefill + E2E Runner (zero 3rd-party GPU libs!)
flock /tmp/gpu_5060ti.lock bash -lc '
  source $QWEN4_BENCH_DIR/env.sh
  nvcc -O3 -std=c++20 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -I. \
    -c kernels/qwen4_real_decode_opt.cu -o build/qwen4_real_decode_opt.o
  nvcc -O3 -std=c++20 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -I. \
    -c kernels/qwen4_real_prefill_opt.cu -o build/qwen4_real_prefill_opt.o
  nvcc -O3 -std=c++20 -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v -Iinclude -Ikernels -I. \
    -c bench/run_qwen4_real_opt.cu -o build/run_qwen4_real_opt.o
  nvcc -O3 -std=c++20 -arch=sm_120a -ccbin /usr/bin/g++-14 \
    build/run_qwen4_real_opt.o build/qwen4_real_decode_opt.o build/qwen4_real_prefill_opt.o \
    build/qwen4_real_kernels.o build/gdn_prefill_wb.o build/libqwen4_sm120.a \
    -o build/run_qwen4_real_opt
'

# Run Full E2E: Coherent EN + ZH (128 tok) + PP512 + PP2048
flock /tmp/gpu_5060ti.lock ./build/run_qwen4_real_opt \
  --max-tokens 128 --bench-pp 512 --bench-pp2 2048 \
  --prompt-ids "248045,846,198,814,20139,1204,52965,25204,3422,408,41365,5979,44896,303,220,18,61446,22157,13,248046,198,248045,74455,198,248068,271,248069,271" \
  --prompt2-ids "248045,846,198,139054,110123,114709,99986,98682,108829,48213,95726,100659,108777,98404,96540,98832,95847,103806,110976,124158,1710,248046,198,248045,74455,198,248068,271,248069,271"
```
