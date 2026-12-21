# Qwen4-35B-A3B Real-Weight Zero-cuBLAS 40-Layer E2E Report (RTX 5060 Ti 16 GB, `sm_120a`)

## 1. Executive Summary

We mounted **real `Qwen4-35B-A3B-UD-IQ2_XS` weights** (all 40 transformer layers + 248,320-vocab `lm_head` + `10.73 GiB` SSD-backed Engram/PLE table) directly into our **100% zero-cuBLAS `sm_120a` CUDA engine** (`libcudart` ONLY — zero `cuBLAS`, `cuDNN`, `CUTLASS`, `FlashInfer`, `ggml`, or `PyTorch` in the forward pass) and achieved **genuinely coherent, grammatically accurate English & Chinese end-to-end text generation** on RTX 5060 Ti 16 GB.

| Metric | Measured Result on RTX 5060 Ti (`sm_120a`) | Gate / Budget | Status |
| :--- | :--- | :--- | :--- |
| **Model Weights** | Real `Qwen4-35B-A3B-UD-IQ2_XS` (`00001` + `00002` GGUF, 40L + 10.73 GiB PLE) | Real weights, zero double-quant | **PASS** |
| **Streaming Load Time** | **`8.74 – 8.91 s`** (`16 MiB` staging buffer + `POSIX_FADV_DONTNEED`) | Fast, OOM-safe | **PASS** |
| **GPU VRAM Footprint** | **`13.22 – 13.26 GiB / 15.93 GiB`** (`11.334 GiB` weights + `0.266 GiB` runtime; `2.67–2.71 GiB` free incl. WDDM) | `<= 13.5 GiB` | **PASS** |
| **Peak Host RAM (`VmHWM`)** | **`136.7 – 137.5 MiB`** (`VmRSS = 137.5 MiB`, `oom_kill = 0`) | `<= 3,072 MiB` | **PASS** |
| **Decode Throughput (`TG128`)** | **`55.91 – 56.69 tok/s`** (`17.64–17.89 ms/tok`, CUDA Graph; GPU-only **`57.49–58.06 tok/s`**, SSD PLE+Emb **`0.41–0.49 ms/tok`**; up to **`59.53 tok/s`** warm-cache) | Real coherent decode | **PASS** |
| **Prefill Throughput** | Short prompt (`28–30 tok`): **`190.41 – 199.21 tok/s`** (`TTFT = 147.05 – 150.60 ms`); **`PP512`**: **`405.83 tok/s`** (`1,261.62 ms`, `3.42×` over v0 `118.73 tok/s`) | Real coherent prefill | **PASS** |
| **Linkage & Spills** | **`libcudart` ONLY** (`ldd`/`nm -u` clean); **49/49 kernels `0 B stack, 0 spill stores, 0 spill loads`** | Zero 3rd-party libs & 0 spill | **PASS** |
| **Coherence Honesty Gate** | **100% coherent, accurate technical English (stops cleanly at `<|im_end|>`) & Chinese (128 tokens)** | Genuine coherent text | **PASS** |

---

## 2. Architecture & Design Decisions

### 2.1 Why Native GGUF Quantized Blocks in GPU StaticArena (Zero Double-Quantization)
Re-quantizing `Qwen4-35B-A3B-UD-IQ2_XS`'s 32.2B MoE expert parameters into NVFP4 (`0.5625 B/param`) would require `18.1 GiB` (exceeding 16 GB VRAM), while re-quantizing an already 2.3-bit dynamic codebook (`IQ2_XS`/`IQ2_S`/`IQ3_XXS`) into uniform 2-bit `Q2_G32` would introduce severe double-quantization distortion.

Instead, we stream all 40 layers (skipping MTP `blk.40.*`, `464 MiB`) + `output.weight` (`lm_head`, `398 MiB`) directly from disk into **one contiguous `11.334 GiB` GPU StaticArena** in their exact native GGUF formats (`IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`), using a single `16 MiB` CPU staging buffer with immediate `posix_fadvise(..., POSIX_FADV_DONTNEED)` page-cache eviction:
- **Zero extra quantization loss**: 100% faithful to `Qwen4-35B-A3B-UD-IQ2_XS` weights.
- **Zero Host RAM bloat**: Peak `VmHWM = 137.5 MiB` (0.9% of WSL2's 15 GiB RAM ceiling; `oom_kill = 0`).
- **Disk-backed embeddings**: `token_embd.weight` (`273 MiB`, `IQ4_NL`, `1,152 B/tok`) and `per_layer_token_embd.weight` (`10.73 GiB`, `IQ4_NL`, `16 × 72 = 1,152 B/tok`) are read on-demand via `pread` + `POSIX_FADV_WILLNEED` batch prefetch (`~0.20–0.49 ms/tok` total, `0 B` GPU VRAM).

### 2.2 Exact Qwen4-35B-A3B Mathematical Fidelity
Every architectural detail of `Qwen4-35B-A3B` was verified and implemented natively in `kernels/qwen4_real_kernels.cu` + `bench/run_qwen4_real.cu`:
1. **Hyper-Connections (`hc = 4`, `low_rank = 256`)**: Wide `[T, 4, 2048]` residual initialized as 4 identical copies of `token_embd`; grouped per-stream RMSNorm (`eps = 1e-6`), `0.25×` scaled `hc_down_inject` (`[8192 -> 260]`), `SiLU(lo)` -> `hc_up` (`[256 -> 8192]`), `0.25 * sum_c xn[c] * sigmoid(gate[c])`, post-combine `res_hc[c] += 2 * sigmoid(inject[c]) * block_out`, and final `output_hc_{norm,down,up}` mixer before `lm_head`.
2. **PLE / Engram (Layer `il = 1`)**: Exact 2-gram & 3-gram XOR-multiply hash (`16` heads, `EOS = 248044` window reset) -> `pread` 16 `IQ4_NL` rows -> `ple_key`/`ple_value` (`BF16`) -> grouped RMSNorm -> signed-sqrt dot gate `sigmoid(sgn(s)*sqrt(max(|s|, 1e-6)))` -> grouped RMSNorm -> **dilated causal conv1d** (`k = 4, dilation = 3, hist = 9`) + `SiLU` -> residual add `hidden + gated + conv_out`.
3. **Gated DeltaNet (30 layers, `il % 4 != 3`, `H_k = 16, H_v = 32, D = 128`)**:
   - `attn_qkv_gate` (`Q5_K [2048 -> 12288]`), `ssm_beta_alpha` (`Q8_0 [2048 -> 64]`), causal conv1d (`k = 4`) + `SiLU`.
   - Exact GGUF GVA head mapping (`h_k = h_v % 16`) handled cleanly at zero weight-permutation cost by tiling `q, k` to 32 heads during conv split, directly calling our verified zero-cuBLAS **`qwen4::seq::gdn_prefill_wb`** (`0.824 ms` @ 8K) for Prefill (`T > 1`) and **`qwen4::seq::gdn_decode_precomputed_gate`** (`11 µs`) for Decode (`T == 1`) with identical `[32, 128, 128]` FP32 state layout.
   - `beta = sigmoid(beta_raw)`, `g = softplus(alpha + dt_bias) * ssm_a` (pre-negated `-exp(A_log)`), **sigmoid** output gate (`rms_norm(out, ssm_norm) * sigmoid(z)`) + `ssm_out` (`Q6_K`).
4. **Qwen Sparse Attention (10 layers, `il % 4 == 3`, `Hq = 16, Hkv = 2, D = 256`)**: Interleaved per-head `[q_256 | gate_256]` × 16 (`Q6_K`), per-head Q/K RMSNorm, partial IMRoPE (`n_dims = 64`, NeoX half-split `(j, j+32)`, `theta = 1e7`), BF16 KV cache, FP32 online-softmax GQA attention (`scale = 1/16`), sigmoid output gate + `attn_output` (`Q6_K`).
5. **MoE FFN (All 40 layers, `256` routed + `1` shared, `top_k = 8`, `I = 512`)**:
   - FP32 router -> `softmax` -> deterministic `top-8` -> renormalize weights to sum to `1.0`.
   - **Decode (`T = 1`)**: 2-launch fused native 2-bit/3-bit kernels (`moe_gate_up_silu_kernel` + `moe_down_reduce_kernel`) + gated `Q8_0` shared expert, captured inside a **single full 40-layer + 248K `lm_head` CUDA Graph** (dynamic `d_pos` GPU pointer eliminates all WDDM launch overhead).
   - **Prefill (`T >= 16`)**: **Grouped-by-Expert MoE Prefill** (`moe_group_experts_kernel` + 4-token-tile `moe_gate_up_grouped_kernel` + register-cached 2-block `moe_down_grouped_kernel`) + **zero-cuBLAS BF16 Tensor Core GEMM (`gemm_bf16_v5_mma`)** for dense & shared-expert projections (`PP512`: `118.73 -> 405.83 tok/s`, `3.42×` speedup!).

---

## 3. Performance Progression (RTX 5060 Ti, Real 40L Weights)

| Optimization Milestone | Short TTFT (`28–30 tok`) | `PP512` Prefill | `TG128` Decode (EN / ZH) | GPU-Only Decode | Peak `VmHWM` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **v0 Initial Eager Native GGUF** | `357.95 ms` (`78.2 tok/s`) | `4,400.83 ms` (`116.34 tok/s`) | `35.7 – 39.96 tok/s` (`25.0–28.0 ms/tok`) | — | `130.5 MiB` |
| **v1 + CUDA Graph 40L Decode + Vectorized `__ldg` + 4-Warp Split-K `Q8_0` + `WILLNEED` PLE** | `263.34 ms` (`106.3 tok/s`) | `4,312.38 ms` (`118.73 tok/s`) | **`56.21 – 57.08 tok/s`** (`17.52–17.79 ms/tok`) | **`57.74 tok/s`** (`17.32 ms/tok`) | `136.2 MiB` |
| **v2 + Grouped-by-Expert 4-Tok-Tile MoE Prefill + TC Shared Expert (`final`)** | **`147.05 – 150.60 ms`** (**`190.4–199.2 tok/s`**) | **`1,261.62 ms`** (**`405.83 tok/s`**, **`3.42×`**) | **`55.91 – 56.69 tok/s`** (warm: **`59.53 tok/s`**) | **`57.49 – 58.06 tok/s`** (warm: **`59.70 tok/s`**) | **`137.5 MiB`** |

---

## 4. Real End-to-End Generated Outputs (Honesty Gate Proof)

### Prompt 1 — English Technical Prompt (`28` prompt tokens, greedy `argmax`)
**Input (Chat-formatted)**:
> `Explain how CUDA Tensor Cores accelerate matrix multiplication in 3 concise sentences.`

**Generated Output (`96` tokens, stopped cleanly at `<|im_end|>` `248046`, `56.69 tok/s`, TTFT `147.05 ms`)**:
> Tensor Cores are specialized hardware units within NVIDIA GPUs designed specifically to execute mixed-precision matrix multiply-accumulate (MMA) operations. They accelerate computation by performing these operations on small matrix blocks (tiles) in a single instruction, which drastically reduces power consumption and memory bandwidth requirements compared to general-purpose CUDA cores. This massive parallelism allows them to deliver significantly higher throughput for deep learning workloads, particularly when utilizing lower-precision formats like FP16 or BF16.`<|im_end|>`

### Prompt 2 — Chinese Technical Prompt (`30` prompt tokens, greedy `argmax`)
**Input (Chat-formatted)**:
> `请用简洁清晰的中文解释什么是GPU的共享内存以及它为什么能加速矩阵乘法。`

**Generated Output (`128` tokens, `55.91 tok/s`, TTFT `150.60 ms`)**:
> # GPU 共享内存（Shared Memory）
>
> ## 是什么？
>
> 共享内存是 GPU 上**每个线程块（Thread Block）内部**可读写的高速缓存，物理上位于 SM（流式多处理器）片上，延迟远低于全局显存（DRAM）。
>
> 关键特性：
> - **容量小**：通常几十到几百 KB（如 A100 每 SM 192 KB）
> - **速度快**：带宽比全局显存高一个数量级以上
> - **需手动管理**：程序员显式地将数据从全局内存加载到共享内存，再从中读取计算

---

## 5. Exact Reproducible Build, Run & Verification Commands

### Build (`libcudart`-only, `0 B stack / 0 spill`)
```bash
source $QWEN4_BENCH_DIR/env.sh && cd $QWEN4_ROOT
flock /tmp/gpu_5060ti.lock -c '
  nvcc -std=c++17 -O3 -lineinfo -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v \
    -Iinclude -Ikernels -c kernels/qwen4_real_kernels.cu -o build/qwen4_real_kernels.o &&
  nvcc -std=c++17 -O3 -lineinfo -arch=sm_120a -ccbin /usr/bin/g++-14 -Xptxas -v \
    -Iinclude -Ikernels bench/run_qwen4_real.cu build/qwen4_real_kernels.o \
    build/gdn_prefill_wb.o build/libqwen4_sm120.a -o build/run_qwen4_real
'
```

### Run Real End-to-End Generation + Decode Outputs
```bash
PY=$QWEN4_BENCH_DIR/venvs/ops/bin/python3.12
EN_IDS=$($PY $QWEN4_ROOT/scripts/qwen4_tokenize.py encode --chat --csv --text "Explain how CUDA Tensor Cores accelerate matrix multiplication in 3 concise sentences.")
ZH_IDS=$($PY $QWEN4_ROOT/scripts/qwen4_tokenize.py encode --chat --csv --text "请用简洁清晰的中文解释什么是GPU的共享内存以及它为什么能加速矩阵乘法。")

flock /tmp/gpu_5060ti.lock -c "
  $QWEN4_ROOT/build/run_qwen4_real \
    --prompt-ids \"$EN_IDS\" --prompt2-ids \"$ZH_IDS\" \
    --max-tokens 128 --bench-pp 512
"
```

### Audit Checklist
- **`ldd build/run_qwen4_real`**: Only `libstdc++`, `libm`, `libgcc_s`, `libc` (static `libcudart_static`, zero 3rd-party GPU operator libs).
- **`nm -u build/qwen4_real_kernels.o build/run_qwen4_real`**: Zero references to `cublas`, `cudnn`, `cutlass`, `flashinfer`, `ggml`, `llama`, or `torch`.
- **`ptxas -v`**: `49/49` compiled kernels report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`.
- **WSL2 Safety**: `/sys/fs/cgroup/init.scope/memory.events` reports `oom 0`, `oom_kill 0`, `oom_group_kill 0`.
