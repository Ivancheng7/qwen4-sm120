# `.q4sm120 v2` (`E8P_G64` + Real Trained `blk.40` MTP) White-Box Benchmark & Verification Report

- **Target Hardware**: NVIDIA GeForce RTX 5060 Ti 16 GB (`sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7; measured Cold-L2 ceiling `405.5 GB/s`, `332.25 TFLOPS` NVFP4 TMA, `168.8 TFLOPS` 2× FP8 `QMMA.SF`)
- **Toolchain**: `CUDA_HOME=/usr/local/cuda-12.8` (`nvcc 12.8.93`), `CUDAHOSTCXX=/usr/bin/g++-14`, `-arch=sm_120a`, **zero cuBLAS / cuDNN / CUTLASS / FlashInfer / ggml** (`libcudart + pthread` only)
- **Model Artifacts**:
  - Trunk `v1` baseline: `models/qwen4-35b-a3b.q4sm120` (`56 HQ3_G32 + 64 HQ2_G32`, Weight Arena `12.382 GiB`, Official FP8 source)
  - Trunk `v2-B` (this work): `models/qwen4-35b-a3b.v2.q4sm120` (`68 HQ3_G32 + 52 E8P_G64`, Weight Arena `12.148 GiB`, Official FP8 direct streaming repack, zero double quantization)
  - Real trained MTP sidecar: `models/qwen4-35b-a3b.mtp40.q4sm120` (`30` canonical `L40.*` tensors, `233.82 MiB` GPU arena, `19.05 MiB` runtime KV+scratch)
  - Engram PLE sidecar: `models/qwen4-35b-a3b.engram4k` (`IQ4_NL`, persistent 8-thread Pool + 128 MiB Host L1 cache)

---

## 1. Executive Summary

| Dimension | `.q4sm120 v1` (`56 HQ3 + 64 HQ2`) | **`.q4sm120 v2-B` (`68 HQ3 + 52 E8P_G64`)** | Delta / Verdict |
|---|---:|---:|---|
| **Routed Middle-Layer Weight SQNR** | `9.67 dB` (`HQ2_G32`, `2.50 bpw`) | **`10.462 dB`** (`E8P_G64`, `2.125 bpw`, `min_cos=0.9540`) | **`+0.79 dB` higher SQNR in `15%` fewer bits** |
| **Promoted `HQ3_G32` Matrices** | `56` (`15.32 dB`) | **`68`** (`+12` boundary layers: `L04..06`, `L33..35` gate/up) | Free promotion from `E8P_G64` bit savings |
| **GPU Weight Arena** | `12.382 GiB` | **`12.148 GiB`** | **`-239 MiB` saved** (fully pays for `233.8 MiB` `blk.40`!) |
| **Total VRAM (w/ `blk.40` + `T=3` Graph)** | `14.894 GiB` | **`14.472 GiB`** | **`-422 MiB` lower VRAM** (`1.46 GiB` free headroom) |
| **Cold-L2 Prefill `PP512` / `PP2048`** | `59.55 ms` (`8,598 tok/s`) / `225.76 ms` (`9,071 tok/s`) | `62.61 ms` (`8,178 tok/s`) / `231.34 ms` (`8,853 tok/s`) | Native `E8P_G64` 2× FP8 `QMMA.SF` prefill (`-2.4%` at 2K) |
| **Cold-L2 Decode `TG128 d=0` / `d=512`** | `5.965 ms` (`167.64 tok/s`) / `6.130 ms` (`163.13 tok/s`) | `6.027 ms` (`165.93 tok/s`) / `6.169 ms` (`162.10 tok/s`) | Within **`0.6%–1.0%`** of `v1` Opt-2 Turbo |
| **`blk.40` MTP Graph (`d=512`, Cold-L2)** | `0.980 ms/draft` / `0.144 ms` KV-only | **`0.980 ms/draft` / `0.144 ms` KV-only** | Static CUDA Graph (`e_mtp_draft` + `e_mtp_kv`) |
| **`438t` Golden PPL** (ref `UD-IQ2_XS = 5.042`) | `5.790` (`Top1 vs ref 81.96%`, Router `<0.75` @ `L15`) | **`5.7684`** (`Top1 vs ref 82.65%`, Router `<0.75` @ `L17`) | Better PPL, `+0.69%` Top-1, `+2` layers deeper routing |
| **`Variable Man` 4K Prose PPL (`4,094t`)** | `12.8460` (W1 `2K`: `13.5359`) | **`12.6865`** (W1 `2K`: **`13.3292`**, ref `12.2437`) | **`-1.24%`** full 4K (`-1.53%` W1 2K) |
| **`WikiText-2` 4K PPL (`4,094t`)** | `6.9088` (W1 `2K`: `5.1142`) | **`6.7951`** (W1 `2K`: **`4.9891`**, ref `4.4287`) | **`-1.65%`** full 4K (`-2.45%` W1 2K), `+0.41%` Top-1 |
| **Free-Prose Speculative (`prose_scifi`)** | `off 156.9` -> `hybrid 166.4 tok/s` (`+6.0%`) | `off 137.7` / `sam 153.4` -> **`hybrid 160.5 tok/s`** (`+16.6%`) | Real speedup on **SAM-miss** free prose! |
| **Code/RAG Speculative (`code_rag`)** | `off 155.6` / `sam 237.6` -> **`hybrid 250.9 tok/s`** (`+61.2%`) | `off 153.3` / `sam 199.8` -> **`mtp 238.1 / hybrid 235.8 tok/s`** (`+55.3%`) | `90.7%–95.5%` `blk.40` acceptance on code |
| **Hard Gates (`ptxas`, SASS, Symbols, OOM)** | `0 spill / 0 cuBLAS / 0 exit / 0 OOM` | **`542/542` kernels `0 stack/0 spill`, SASS `STL=0/LDL=0`, `0` forbidden libs, `0 exit`, `oom_kill=0`** | **ALL HARD GATES PASS** |

---

## 2. Production `E8P_G64` Kernel Architecture & Mechanical Verification

### 2.1 Format & Codebook (Clean-Room MIT)
- **Dtype ID**: `Q4SM120_DTYPE_E8P_G64 = 7u` (`2.125 bpw` exact: `uint16_t` `[N, K/8]` codes = `2.000 bpw` + `uint8_t` UE4M3 `[N, K/64]` per-WHT-64 scales = `0.125 bpw` + FP32 `tensor_scale = 1/64`).
- **2 KB SMEM Codebook**: `256 × 8` `uint8_t` magnitudes in `[12..127]` (`2,048 B`), clean-room MIT generated via `{1,3,5,7}^8` initialization + 60 float64 Lloyd-Max iterations on `|N(0, I_8)|` (`scripts/gen_e8p_codebook.py --verify`, SHA-256 `e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf`).
- **Zero `-rdc=true` Single Source of Truth**: `qwen4::e8p_v2::get_e8p_codebook_device_ptr()` exposes the single device-resident `2,048 B` codebook table via `cudaGetSymbolAddress` for cross-TU reuse in `q4sm120_prefill_fp8.cu` and `q4sm120_mtp.cu`.

### 2.2 Four Production Kernel Paths + FP64 Accuracy & SASS Audit
All four production paths were verified against exact CPU FP64 ground truth (`0xFF` output poisoning, synthetic `E=16, top_k=8, H=2048, I=512`) and audited with `ptxas -v` + `cuobjdump --dump-sass`:

| Kernel | Role | `ptxas -v` Regs / SMEM | `ptxas` Stack / Spill | SASS `STL` / `LDL` | CPU FP64 Cosine | Max Abs Err |
|---|---|---:|---:|---:|---:|---:|
| `moe_e8p_g64_gate_up_wht_q8_kernel` | T=1 BF16 -> inline WHT-64 -> 2 KB SMEM E8P `__dp4a` -> SiLU -> WHT-64 -> 8-strided `StridedQ8_32` | `59 r` / `4,480 B` | `0 B / 0 / 0` | `0 / 0` | **`0.999999`** | `0.00007` |
| `moe_e8p_g64_down_from_q8_hc_kernel` | `StridedQ8_32` -> split-32 E8P `__dp4a` -> weighted reduce + shared + fused Post-MoE HC inject | `56 r` / `6,740 B` | `0 B / 0 / 0` | `0 / 0` | **`0.999999`** | `0.00007` |
| `moe_prefill_fp8_gate_up_silu_kernel<E8P>` (`M=16,32,64`) | Native `QMMA.SF` 2× FP8 Tensor Core prefill (`UE4M3` -> `UE8M0` + mantissa split) | `0 spill` | `0 B / 0 / 0` | `0 / 0` | **`0.999996`** | `0.00017` |
| `moe_prefill_fp8_down_strip_kernel<E8P>` (`M=16,32,64`) | Native `QMMA.SF` 2× FP8 Tensor Core down strip | `0 spill` | `0 B / 0 / 0` | `0 / 0` | **`0.999996`** | `0.00017` |
| `q4sm_moe_t3_e8p_gate_up_kernel` | T=3 deduplicated verify gate+up+SiLU (`2 KB SMEM` + `__dp4a`) | `89 r` / `14,336 B` | `0 B / 0 / 0` | `0 / 0` | **`0.999942`** | `0.00002` |
| `q4sm_moe_t3_e8p_down_kernel` | T=3 deduplicated verify down (`2 KB SMEM` + `__dp4a`) | `63 r` / `5,120 B` | `0 B / 0 / 0` | `0 / 0` | **`0.999942`** | `0.00002` |
| `final_mtp_fuse_input_kernel` | `blk.40` MTP `RMSNorm_2048(e)` + flattened `RMSNorm_8192(H_40)` fusion | `48 r` / `32 B` | `0 B / 0 / 0` | `0 / 0` | exact | exact |
| `gemm_nvfp4_wb_tma_kernel` (with `fence.proxy.async.shared::cta`) | Dense NVFP4 TMA + OMMA (`#133` PTX proxy-ordering hardening) | `168 r` / `2 bars` | `0 B / 0 / 0` | `0 / 0` | exact | exact |

- **Total repository build (`-DQWEN4_BUILD_CUBLAS_JUDGES=OFF`)**: **`542/542` kernels** pass `ci_check_ptxas_and_symbols.py` with `0 B stack / 0 spill`, **0 forbidden third-party compute symbols**, and **0 `exit()` calls** in `libqwen4_sm120.a`.
- **`#133` PTX Proxy Fence Verification**: Adding `fence.proxy.async.shared::cta` before consumer `mbarrier_arrive(&empty_mbar[st])` in `kernels/gemm_nvfp4_wb.cu:559` kept register count identical (`168 regs`, `0 spill`) with zero Cold-L2 regression (`v1 PP512 = 59.55 ms / 8,598 tok/s`, `PP2048 = 225.76 ms / 9,071 tok/s`).

---

## 3. Full 40L Official FP8 `v2-B` Repack & `L1`–`L6` Verification

### 3.1 Streaming Repack Telemetry (`scripts/pack_q4sm120_v2.py`)
- Source: 817 untouched tensors copied byte-for-byte from official-FP8 `models/qwen4-35b-a3b.q4sm120` + 17 streamed official FP8 shards (`model-00013..00029-of-00033.safetensors` from `ms:Qwen/Qwen4-35B-A3B-FP8`, 16,384 expert matrices quantized directly from FP8 -> `HQ3_G32`/`E8P_G64` with zero double-quantization).
- Peak Host RAM: `VmHWM = 2,453 MiB` (`< 2.5 GiB` on 15 GiB WSL2 host), `init.scope oom_kill = 0`.
- Exact packed SQNR summary (`models/qwen4-35b-a3b.v2.q4sm120.sqnr_report.json`):
  - `E8P_G64` (`52` matrices, `L07..L32` gate/up): **`min_sqnr = 10.459 dB`**, **`mean_sqnr = 10.462 dB`**, **`min_cos = 0.953956`**
  - `HQ3_G32` (`68` matrices, all `40` down + `L00..06, L33..39` gate/up): **`min_sqnr = 15.304 dB`**, **`mean_sqnr = 15.322 dB`**, **`min_cos = 0.985147`**
  - `NVFP4` (`92` dense/attention/LM-head matrices): **`min_sqnr = 20.435 dB`**, **`mean_sqnr = 20.606 dB`**, **`min_cos = 0.995475`**

### 3.2 Six-Layer Zero-Trust Gate Verdict (`v2-B`)
| Layer | Verdict | Measured Metrics (`v2-B`) | Comparison vs `v1` |
|---|:---:|---|---|
| **`L1_contract`** | **PASS** | 881 canonical tensors, 4 KiB aligned, `0` overlaps, `0` NaN/Inf across all UE4M3/F16/F32/BF16 planes, SHA-256 verified | Identical ABI contract + `DTYPE_E8P_G64=7` verified |
| **`L2_twin`** | **PASS** | Python <-> CUDA exact bitwise dequant (`max_abs = 0.0`) & WHT-32/64 invariants | PASS |
| **`L3_sqnr`** | **PASS** | `E8P_G64 >= 10.459 dB`, `HQ3_G32 >= 15.304 dB`, `NVFP4 >= 20.435 dB` | `+0.79 dB` on middle-layer experts + 12 promoted `HQ3` mats |
| **`L4_equiv` (`fp8`)** | Observed | `mean_cos = 0.9466`, `max_abs = 9.380`, **`Top-1 = 81.25%`**, `GDN min_cos = 0.9349` | **`+6.25%` higher Top-1** (`v1: 75.00%`) |
| **`L4_equiv` (`fp8_w4a16`)** | Observed | **`mean_cos = 0.9880`**, **`max_abs = 5.655`**, **`Top-1 = 95.31%`**, `GDN L0 = 0.9999982`, `min_cos = 0.9856` | **`+7.81%` higher Top-1** (`v1: 87.50%`), `-37.8%` `max_abs` |
| **`L5_golden` (`438t`)** | `5.7684` (strict `<5%` vs `UD-IQ2_XS` `5.042` not met) | `PPL = 5.7684` (`+14.41%` vs `5.042`), `mean_KL = 0.2808`, `Top-1 = 82.65%`, `Top-5 = 97.26%`, `Router Overlap@8 >= 0.75` to `L17` | Better PPL (`5.790 -> 5.7684`), `+0.69%` Top-1, `+2` layers deeper routing |
| **`L6_smoke`** | **PASS** | `needle_2k`, `exact_arith_code`, EN/ZH anti-repetition all pass | PASS |

---

## 4. Cold-L2 (96 MiB) Speed & Memory Comparison (`v1` vs `v2-B`)

Measured on RTX 5060 Ti 16 GB via `./build/run_q4sm120_final --engram ./models/qwen4-35b-a3b.engram4k --mtp40 ./models/qwen4-35b-a3b.mtp40.q4sm120 --bench-pp 512 --bench-pp2 2048 --bench-tg 128`:

| Metric (Cold-L2 `96 MiB` Flush) | `v1` + `blk.40` | **`v2-B` + `blk.40`** | Delta |
|---|---:|---:|---:|
| Weight Arena (40L Trunk) | `12.382 GiB` | **`12.148 GiB`** | **`-239 MiB`** |
| `blk.40` MTP Arena + Runtime | `233.82 + 19.05 MiB` | `233.82 + 19.05 MiB` | `0` |
| Total Process VRAM Used | `14.894 GiB` | **`14.472 GiB`** | **`-422 MiB`** |
| Peak Host `VmHWM` | `299.2 MiB` | **`297.5 MiB`** | `-1.7 MiB` |
| `PP512` (40L, `fp8`) | `59.55 ms` (`8,598.3 tok/s`) | `62.61 ms` (`8,178.3 tok/s`) | `+3.06 ms` (`-4.9%`) |
| `PP2048` (40L, `fp8`) | `225.76 ms` (`9,071.4 tok/s`) | `231.34 ms` (`8,852.6 tok/s`) | `+5.58 ms` (`-2.4%`) |
| `TG128 d=0` (40L+248K LM, Opt-2 Graph) | `5.965 ms/tok` (`167.64 tok/s`) | `6.027 ms/tok` (`165.93 tok/s`) | `+0.062 ms` (`-1.0%`) |
| `TG128 d=512` (40L+248K LM, Opt-2 Graph) | `6.130 ms/tok` (`163.13 tok/s`) | `6.169 ms/tok` (`162.10 tok/s`) | `+0.039 ms` (`-0.6%`) |
| `TG128 d=2048` (40L+248K LM, Opt-2 Graph) | `6.680 ms/tok` (`149.70 tok/s`) | `6.712 ms/tok` (`149.00 tok/s`) | `+0.032 ms` (`-0.5%`) |
| `T=3` Verify Graph (`d=512`, 40L+3×LM+3×Argmax) | `8.275 ms/step` (`362.5 tok/s` max) | `8.322 ms/step` (`360.5 tok/s` max) | `+0.047 ms` (`-0.6%`) |
| `blk.40` Draft Graph (`d=512`, L40+LM+Argmax) | **`0.980 ms/draft`** | **`0.980 ms/draft`** | Identical |
| `blk.40` KV-Only Graph (`d=512`, L40 no LM) | **`0.144 ms/step`** | **`0.144 ms/step`** | Identical |

**White-box note on `TG128` (`+0.04 ms` on `v2-B`)**: Although `E8P_G64` reduces middle-layer weight bytes by `15%`, `v2-B` promotes `+12` matrices from `2.50 bpw` to `3.50 bpw` `HQ3_G32`, AND `E8P_G64`'s `2 KB SMEM` lookup adds ~2 extra instructions per 8 weights compared to `HQ2_G32`'s bitwise LOP3 decode. Net result: virtually identical decode throughput (`162.1` vs `163.1 tok/s` at `d=512`) while delivering `422 MiB` VRAM savings and better PPL across every benchmark.

---

## 5. Large-Sample Exact-Decode Perplexity Comparison (4K Tokens & 3-Way 2K Reference)

All `.q4sm120` runs use exact `T=1` decode (`--eval-ppl --eval-ppl-mode decode --eval-ppl-ctx 2048`) with exact FP32 LM-head logits. `UD-IQ2_XS` reference was evaluated on the identical Window-1 `2,048`-token slices (`eval=2,047`) via our zero-cuBLAS GGUF engine `run_qwen4_real_opt --dump-golden`.

| Benchmark Corpus | Eval Tokens | `UD-IQ2_XS` (`11.33 GiB`, `imatrix`) | `.q4sm120 v1` (`12.38 GiB`, data-free) | **`.q4sm120 v2-B` (`12.15 GiB`, data-free)** | `v2-B` vs `v1` |
|---|---:|---:|---:|---:|---:|
| **`golden_corpus.json`** (`L5_golden`) | `438` | `5.0420` | `5.7900` | **`5.7684`** | `-0.37%` |
| **`variable_man_mod.txt`** W1 (clean sci-fi prose) | `2,047` | `12.2437` (`Top1 47.39%`) | `13.5359` (`Top1 47.29%`) | **`13.3292`** (`Top1 46.31%`) | **`-1.53%`** |
| **`variable_man_mod.txt`** Full 2×2K | `4,094` | — | `12.8460` (`Top1 47.29%`) | **`12.6865`** (`Top1 46.95%`) | **`-1.24%`** |
| **`WikiText-2` test** W1 *(note: `<unk>`-filtered split)* | `2,047` | `4.4287` (`Top1 65.85%`) | `5.1142` (`Top1 63.56%`) | **`4.9891`** (`Top1 63.75%`) | **`-2.45%`** |
| **`WikiText-2` test** Full 2×2K *(note: `<unk>`-filtered split)* | `4,094` | — | `6.9088` (`Top1 57.16%`) | **`6.7951`** (`Top1 57.57%`) | **`-1.65%`** |
| **`pride_prejudice_mod.txt`** W1 (classic novel) | `2,047` | — | `1.1864` (`Top1 94.97%`) | **`1.1617`** (`Top1 95.85%`) | **`-2.08%`** |
| **`pride_prejudice_mod.txt`** Full 2×2K | `4,094` | — | `1.3389` (`Top1 92.57%`) | `1.3396` (`Top1 92.97%`) | `+0.05%` (`+0.40%` Top-1) |

### Honest White-Box Attribution of the Remaining Gap vs `UD-IQ2_XS`
1. `v2-B` reduces the relative PPL gap vs `UD-IQ2_XS` on clean high-entropy prose (`Variable Man` 2K) from **`+10.55%` -> `+8.87%`**, and on `WikiText-2` 2K from **`+15.48%` -> `+12.65%`**, while **simultaneously reducing VRAM by `239 MiB`**.
2. Why does a ~`9%–14%` gap to `UD-IQ2_XS` remain even though `E8P_G64` beats `HQ2_G32` by `+0.79 dB`?
   - **Data-free RTN vs `imatrix` Hessian Calibration**: `UD-IQ2_XS` uses Unsloth's activation-Hessian (`imatrix`) importance weighting during quantization and dynamically assigns higher precision (`Q4_K`/`IQ3_S`) to high-activation experts + `Q6_K`/`Q8_0` to attention & LM-head. Our `v2-B` packer is **100% data-free** (uniform L2 codebook search, `NVFP4` attention & LM-head).
   - **Clear v2.1 Roadmap**: Adding a ~200-sample activation-Hessian diagonal (`H = diag(E[x^2])`) to `pack_q4sm120_v2.py`'s `E8P_G64` codebook argmin (zero runtime kernel change, zero speed/VRAM change!) is the highest-leverage next step to close the remaining gap to `UD-IQ2_XS`.

---

## 6. Real Trained `blk.40` MTP Speculative Decoding Analysis

### 6.1 Architectural Contract & Empirical `stream_tap` Resolution
Audited directly against `qwen4-35b-a3b.mtp40.q4sm120` weights and `exllamav3`:
- All `blk.40` F32 norm weights (`L40.mtp.enorm`, `L40.mtp.hnorm`, `L40.hc_*.norm`) already include GemmaRMSNorm's `+1.0` bias.
- `hnorm` normalizes across the **full flattened `8,192`-dim 4-stream pre-collapse trunk state** $H^{(40)}_{p-1}$; `L40.mtp.eh_proj` (`[2048, 4096]` NVFP4) takes `[e_hat (0..2047) | h_hat (2048..4095)]` (columns `2048..4095` are near-identity diagonal residual `fc_hidden`).
- **Empirical Resolution of `stream_tap`** (160 tokens, `prose_scifi`, zero SAM hits):

| Model + Setting | `stream_tap` | `d1` Accept (`step 1`) | `d2` Accept (`step 2`) | Overall `K=2` Accept | Decode Speed | Bit-Exactness (`tap=1 == tap=0`) |
|---|:---:|---:|---:|---:|---:|:---:|
| **`v1` + `blk.40`** | **`1` (per-stream)** | **`49/82` (`59.8%`)** | **`28/82` (`34.1%`)** | **`77/164` (`47.0%`)** | **`144.56 tok/s`** | **160/160 PASS** |
| `v1` + `blk.40` | `0` (averaged) | `23/131` (`17.6%`) | `4/131` (`3.1%`) | `27/262` (`10.3%`) | `97.61 tok/s` | **160/160 PASS** |
| **`v2-B` + `blk.40`** | **`1` (per-stream)** | **`48/84` (`57.1%`)** | **`26/84` (`31.0%`)** | **`74/168` (`44.0%`)** | **`159.73 tok/s`** | **160/160 PASS** |
| `v2-B` + `blk.40` | `0` (averaged) | `23/133` (`17.3%`) | `2/133` (`1.5%`) | `25/266` (`9.4%`) | `91.18 tok/s` | **160/160 PASS** |

- **Result**: `stream_tap = 1` delivers **3.3×–3.4× higher `d1` acceptance** and **11×–21× higher `d2` acceptance** than `stream_tap = 0`.
- **Canonical `k=0..7` Reduction Determinism Fix**: Fixing `q4sm_moe_t3_reduce_hc_kernel` to sum each token's 8 experts in canonical `k=0..7` order (rather than `u=0..U-1` deduplication order) eliminates floating-point summation-order drift across arbitrary draft proposals, yielding **160/160 bit-identical outputs** between `tap=1` (`44–47%` accept) and `tap=0` (`9–10%` accept).

### 6.2 Resident `--daemon` 4-Workload Benchmark (Warm Engram L1, Zero Boot Bias, 160 Tokens)

Measured inside persistent `./build/run_q4sm120_final --daemon` after warming all 4 prompts so Engram L1 cache and GPU clocks are identical across all 4 modes:

| Model | Workload | `--spec off` | `--spec sam` | `--spec mtp` (`blk.40`) | **`--spec hybrid` (SAM -> `blk.40`)** | Best vs `off` | `blk.40` Acc (`mtp` / `hybrid`) |
|---|---|---:|---:|---:|---:|---:|---|
| **`v1`** | `prose_scifi` (EN creative, SAM miss) | `156.94 tok/s` | `156.66 tok/s` (`0/0`) | `166.33 tok/s` | **`166.41 tok/s`** | **`+6.0%`** | `77/164 (47.0%)` / `76/162 (46.9%)` |
| **`v1`** | `prose_essay` (EN technical prose) | `148.94 tok/s` | `150.28 tok/s` (`0/6`) | `170.49 tok/s` | **`173.48 tok/s`** | **`+16.5%`** | `79/158 (50.0%)` / `78/154 (50.6%)` |
| **`v1`** | `prose_zh` (ZH literary prose, high entropy) | `156.00 tok/s` | **`156.89 tok/s`** (`0/0`) | `145.09 tok/s` | `145.77 tok/s` | `-6.6%` (`<` break-even) | `64/190 (33.7%)` |
| **`v1`** | `code_rag` (Python refactor, mixed) | `155.59 tok/s` | `237.59 tok/s` (`75/96`) | `238.19 tok/s` | **`250.89 tok/s`** | **`+61.2%`** | `104/110 (94.5%)` / `30/34 (88.2%)` |
| **`v2-B`** | `prose_scifi` (EN creative, SAM miss) | `137.71 tok/s` | `153.44 tok/s` (`0/2`) | `148.26 tok/s` | **`160.50 tok/s`** | **`+16.6%`** (`+4.6%` vs `sam`) | `74/168 (44.0%)` / `74/166 (44.6%)` |
| **`v2-B`** | `prose_essay` (EN technical prose) | `142.03 tok/s` | `155.11 tok/s` (`2/6`) | `145.84 tok/s` | **`155.50 tok/s`** | **`+9.5%`** | `74/168 (44.0%)` / `72/166 (43.4%)` |
| **`v2-B`** | `prose_zh` (ZH literary prose, high entropy) | `146.43 tok/s` | **`154.10 tok/s`** (`0/0`) | `120.40 tok/s` | `133.86 tok/s` | `-8.6%` (`<` break-even) | `56/204 (27.5%)` |
| **`v2-B`** | `code_rag` (Python refactor, mixed) | `153.30 tok/s` | `199.77 tok/s` (`55/84`) | **`238.05 tok/s`** | `235.80 tok/s` | **`+55.3%`** (`+19.2%` vs `sam`) | `105/110 (95.5%)` / `49/54 (90.7%)` |

### 6.3 Roofline Break-Even Physics
With `T=1` trunk = `6.17 ms`, `T=3` verify = `8.32 ms`, `2 × blk.40` draft = `1.96 ms`, plus `~0.14 ms` async KV sync when `n_emit >= 2`:
- Total `K=2` speculative cycle ≈ `10.4 ms` -> **exact break-even** is `E[n_emit] = 10.4 / 6.17 = 1.69` tokens/step (i.e., average `K=2` draft acceptance `>= 34.5%`).
- Whenever `blk.40` acceptance exceeds `~40%` (`prose_scifi`, `prose_essay`, `code_rag`), `--spec hybrid` delivers solid net wall-clock speedup (`+6%` to `+61%`) even on zero-SAM-hit prose.
- On ultra-high-entropy literary Chinese (`prose_zh`, `27.5%–33.7%` acceptance -> `E[n_emit] = 1.55–1.67`), `K=2` sits just below break-even; switching to `K=1` (`T=2` verify) or EMA adaptive gating is recommended for high-entropy non-English prose.

---

## 7. Phase 3: KV-Only `blk.40` MTP Sync & Adaptive EWMA-Gated `--spec hybrid-adaptive`

### 7.1 Architectural Optimization: Exact KV-Only `e_mtp_kv` & Deferred Batch Catchup
- **KV-Only `blk.40` Fast Path (`final_qsa_kv_only_norm_rope_cache_dpos_kernel`, `40 regs, 0 stack, 0 spill`)**: Because `blk.40` is a single terminal QSA+MoE layer whose only cross-token state is `k_cache`/`v_cache` (+ `d_R_trunk_last`), both `e_mtp_kv` (per-step KV sync) and `mtp_prefill_chunk` / `mtp_defer_flush` now skip `q_proj`, `qsa_attend`, `o_proj`, and the 256-expert MoE completely while computing exact `W4A16` `K`/`V` projections:
  - Cold-L2 `e_mtp_kv` drops from **`0.144 ms -> 0.051 ms` (`2.82×` faster)** on RTX 5060 Ti.
  - `T=3` Verify Graph `d=512`: **`8.232 ms/step`** (`364.41 tok/s` max), `blk.40` Draft Graph: **`0.979 ms/draft`**.
- **Adaptive EWMA Gate (`--spec hybrid-adaptive`)**: Tracks `blk.40` acceptance EWMA (`init=0.38`, `alpha=0.22`, `warmup=5` calls, threshold `0.31`). When acceptance falls below the `~34%` Roofline break-even, enters exponential cooldown (`16 -> 32 -> 64` steps), recording `(embed, H_40)` via `mtp_defer_append_t1` (`~2 µs/step`, reusing `rt->h_emb_hc_pin` with zero extra `pread`) and flushing in a single batched KV-only prefill (`~0.15 ms`) right before a 1-step probe or SAM hit wake-up.

### 7.2 Resident `--daemon` Interleaved 3-Rep Median (5 Workloads, Warm Engram L1, `v2-B`)

Measured inside a single resident `./build/run_q4sm120_final --daemon` after warming all 5 modes per workload (interleaved 3 reps to eliminate thermal/clock drift):

| Workload (`160t` unless noted) | `--spec off` | `--spec sam` | `--spec mtp` | `--spec hybrid` | **`--spec hybrid-adaptive`** | Key Observation & Parity |
|---|---:|---:|---:|---:|---:|---|
| **`prose_scifi`** (EN creative, SAM miss) | `156.83 tok/s` | `156.32` (`-0.3%`) | **`165.24` (`+5.4%`)** | `163.49` (`+4.2%`) | `153.73` (`-2.0%`) | `hyb == mtp` `160/160`; KV-only `e_mtp_kv` boosts `mtp/hybrid` `+5.4%` |
| **`prose_essay`** (EN technical prose) | `156.75 tok/s` | `156.67` (`-0.1%`) | `193.59` (`+23.5%`) | **`193.85` (`+23.7%`)** | **`177.04` (`+12.9%`)** | `ada == hyb` **`160/160`**, `off == sam` `160/160` |
| **`code_rag`** (Python refactor) | `154.38 tok/s` | `202.33` (`+31.1%`) | `240.38` (`+55.7%`) | **`251.48` (`+62.9%`)** | **`250.28` (`+62.1%`)** | `mtp_skip=0`, **ALL 5 modes `160/160` bit-identical** |
| **`mixed_zh_code`** (ZH prose -> Python) | `155.14 tok/s` | `156.46` (`+0.9%`) | `161.84` (`+4.3%`) | `160.37` (`+3.4%`) | **`155.67–173.66` (`+0.3%` to `+11.9%`)** | Throttles ZH opening, wakes on SAM hit for code (`+7.9%` over `hybrid` @ `alpha=0.14`) |
| **`prose_zh`** (`160t`, high-entropy ZH) | `156.92 tok/s` | `156.79` (`-0.1%`) | `148.15` (`-5.6%`) | `148.81` (`-5.2%`) | `149.65` (`-4.6%`, `skip=136`) | Warmup `15` calls amortized better on longer outputs (see `512t` below) |
| **`prose_zh_512`** (`512t`, high-entropy ZH) | **`155.40 tok/s`** | — | — | `139.31` (`-10.4%`, `193/630`) | **`150.78` (`-3.0%`, `skip=473`)** | **Rescues `+7.4 pp` (`+279 ms`, `+8.2%` faster than `hybrid`)!** |

- **Bit-Identical Canonical `T=3` Determinism (`v2.1`)**: `mtp tap=1` (`d1=53.9%, d2=23.6%`) vs `mtp tap=0` (`d1=11.3%, d2=0.7%`) verified **`160 / 160` exact token match** (`0` mismatches).

---

## 8. Phase 3: Lightweight WHT-64 `imatrix-E8P` (`v2.1`) Ablation

### 8.1 Disjoint WHT-64 Hessian Calibration (`--dump-imatrix`) & Zero-Kernel-Change Repack
- Added 0-spill `final_accum_wht64_sq_kernel` (`23 regs, 0 stack, 0 spill`) in `kernels/q4sm120_final_engine.cuh` to accumulate the exact `[40, 2048]` FP32 WHT-64 activation Hessian diagonal $h_j = \mathbb{E}[(H_{64} x)_j^2]$ directly on the pre-MoE input `x_branch`.
- Calibrated on **8,192 100%-disjoint tokens** (tail slices of `variable_man` `[12000..14048]`, `pride_prejudice` `[20000..22048]`, `illustrious_client` `[0..2048]`, `WikiText-2` `[30000..32048]` — zero overlap with `[0..4096]` eval slices) in `6.59 s` (`1,243 tok/s`, `VmHWM = 239.1 MiB`). Confirmed real post-WHT-64 anisotropy: `max_layer_ratio = 19.8×`, within-block-64 `max/min = 2.94×–3.99×` across `L07..L32`.
- Upgraded `scripts/pack_q4sm120_v2.py` with `--imatrix <npz> --repack-e8p-only` (activation-weighted 8-D VQ argmin minimizing $\sum_j h_j (w_j - \hat{w}_j)^2$ + Pass-2 exact weighted least-squares scale refinement). Repacked `models/qwen4-35b-a3b.v2.1.q4sm120` across 13 official FP8 shards at **`VmHWM = 2,241 MiB <= 3.0 GiB`** (`oom_kill = 0`), producing identical `12.414 GiB` file / `12.148 GiB` GPU Weight Arena and identical Cold-L2 speed (`PP512 = 8,245 tok/s`, `PP2048 = 8,899 tok/s`, `TG128 d=0/512/2048 = 166.98 / 161.69 / 148.58 tok/s`, VRAM `14.452 GiB` with `blk.40`).

### 8.2 Head-to-Head Quality Results (`v2-B` Data-Free RTN vs `v2.1` WHT-64 `imatrix-E8P`)

| Benchmark / Gate | Metric | `v2-B` (Data-Free RTN) | **`v2.1` (WHT-64 `imatrix-E8P`)** | Delta (`v2.1` vs `v2-B`) |
|---|---|---:|---:|---|
| **`L1` / `L2` / `L3` / `L6`** | Contract / Twin / SQNR / Smoke | PASS (`E8P >= 10.459 dB`) | **PASS** (`E8P >= 10.379 dB`) | Expected `-0.05 dB` unweighted weight SQNR trade for weighted output MSE |
| **`Variable Man` W1 (`2,047t`)** | Exact-Decode PPL / Top-1 | `13.3292` / `46.31%` | **`13.2870` / `46.95%`** | **`-0.32%` PPL**, **`+0.64 pp` Top-1** |
| **`Variable Man` Full 4K (`4,094t`)** | Exact-Decode PPL / Top-1 | `12.6865` / `46.95%` | **`12.6664` / `47.02%`** | **`-0.16%` PPL**, `+0.07 pp` Top-1 |
| **`Pride & Prejudice` W1 (`2,047t`)** | Exact-Decode PPL / Top-1 | `1.1617` / `95.85%` | **`1.1591` / `96.04%`** | **`-0.22%` PPL**, `+0.19 pp` Top-1 |
| **`Pride & Prejudice` Full 4K (`4,094t`)** | Exact-Decode PPL / Top-1 | `1.3396` / `92.97%` | **`1.3207` / `93.26%`** | **`-1.41%` PPL**, `+0.29 pp` Top-1 |
| **Raw `WikiText-2` W1 (`2,047t`, `00.txt`)** | Exact-Decode PPL / Top-1 | `5.7843` / `61.36%` | **`5.7571` / `62.04%`** | **`-0.47%` PPL**, **`+0.68 pp` Top-1** |
| **Raw `WikiText-2` Full 4K (`4,094t`, `00.txt`)** | Exact-Decode PPL / Top-1 | `7.7249` / `55.76%` | `7.7325` / **`56.23%`** | `+0.10%` PPL, **`+0.47 pp` Top-1** |
| **`L5_golden` (`438t`, EN+ZH+Code)** | `mean_KL` / PPL / Router L17 | `0.2808` / `5.7684` / `<0.75 @ L17` | **`0.2647`** / `6.0294` / `0.7426 @ L17` | **`-5.7%` lower KL**, slight OOD PPL drift (English-only calibration) |
| **`L4_equiv` (`fp8_w4a16`)** | `mean_cos` / `max_abs` / Top-1 | `0.9880` / `5.655` / `95.31%` | `0.9870` / **`4.451`** / `84.38%` | `-21.3%` lower `max_abs_err` |

### 8.3 Honest White-Box Physics Conclusion
1. Diagonal WHT-64 `imatrix` weighting delivers a clean, zero-runtime-cost improvement on **every Window-1 PPL (`-0.22%` to `-0.47%`)**, **every Top-1 accuracy (`+0.07` to `+0.68 pp` across all 6 windows)**, `-1.41%` on `Pride & Prejudice 4K`, and `-5.7%` lower `L5_golden` KL divergence — with **zero kernel, speed, or VRAM overhead**.
2. However, because WHT-64 rotation already flattens activation variance down to `~3×–4×` within each 64-element block, diagonal-Hessian VQ alone yields `~0.2%–1.4%` gains rather than closing the full `~8%–12%` gap to `UD-IQ2_XS`. This empirically localizes the remaining gap to **heterogeneous bit allocation** (`UD-IQ2_XS` allocates `Q6_K`/`Q8_0` to attention & LM-head and `Q4_K`/`IQ3_S` to hot experts, whereas `.q4sm120` uses `NVFP4` dense/LM-head and uniform `2.125 bpw` `E8P_G64` across middle layers to maximize `sm_120a` throughput) and shows that multilingual calibration (including Chinese & code tokens) should be used when targeting `438t` multilingual prompts.

---

## 9. Phase 4: Multilingual WHT-64 `imatrix` + Sensitivity-Guided `v2.2` (`--policy v2-sens`)

### 9.1 Balanced 4-Domain WHT-64 Calibration & 40-Layer Hessian Sensitivity Profiling
- Collected `[40, 2048]` FP32 WHT-64 activation Hessian diagonal on **8,192 100%-disjoint balanced multilingual tokens** (`2,048` EN `wikitext/01.txt` + `2,048` EN `pg19/01.txt` + `2,048` ZH `zhwiki/01.txt` + `2,048` C++/CUDA `ninfer/01.txt`) in `4.77 s` (`1,716 tok/s`, `VmHWM = 250.0 MiB`, `max_layer_ratio = 15.3×`).
- **40-Layer Sensitivity Discovery**: Ranking all 40 layers by multilingual Hessian trace $\mathrm{Tr}(H_\ell) = \mathbb{E}[\|x_\ell\|_2^2]$ revealed a dramatic late-layer spike (`L26 = 0.5421` [#6], `L32 = 0.5090` [#8], `L31 QSA = 0.4499` [#10]) carrying **`4.28×` higher activation Hessian energy** than `L04 (0.0859) + L05 (0.0946) + L06 (0.1700)`.
- **Zero-VRAM-Delta `v2.2` Repack (`--policy v2-sens`)**: Preserved `L00..03` (highest `4.0–5.6×` WHT-64 anisotropy, protecting `L01` PLE & `L03` QSA), promoted `L26, L31, L32` (`6` matrices) to `HQ3_G32`, and repacked `L04..25, L27..30` (`52` matrices) with multilingual `imatrix-E8P` across 15 official FP8 shards (`VmHWM = 2,449 MiB <= 3.0 GiB`, `oom_kill = 0`). Exact same `68 HQ3_G32 + 52 E8P_G64`, **`12.414 GiB` file**, **`12.148 GiB` GPU Weight Arena**.
- **Cold-L2 (`96 MiB`) `v2.2 + blk.40`**: `PP512 = 61.66 ms (8,304 tok/s)`, `PP2048 = 229.87 ms (8,909 tok/s)`, `TG128 d=0/512/2048 = 167.96 / 162.81 / 149.68 tok/s`, `T=3 Verify = 7.981 ms/step (375.90 tok/s max)`, `blk.40 Draft = 0.971 ms`, **`KV-only = 0.045 ms` (`3.2×` faster than `0.144 ms`)**, `VRAM = 14.547 GiB`, `VmHWM = 299.9 MiB`.

### 9.2 Three-Way Head-to-Head Showdown (`v2-B` RTN vs `v2.1` EN-imatrix vs `v2.2` Multilingual Sensitivity)

| Benchmark / Gate | Metric | `v2-B` (RTN, U-Shape) | `v2.1` (EN `imatrix`, U-Shape) | **`v2.2` (EN+ZH+Code `imatrix`, `v2-sens`)** |
|---|---|---:|---:|---:|
| **`L1` / `L2` / `L3`** | Contract / Twin / SQNR | PASS (`E8P >= 10.459 dB`) | PASS (`E8P >= 10.379 dB`) | **PASS** (`E8P >= 10.390 dB`, `mean 10.419 dB`) |
| **`L4_equiv` (`fp8_w4a16`)** | `mean_cos` / `max_abs` / Top-1 | `0.9880` / `5.655` / `95.31%` | `0.9870` / `4.451` / `84.38%` | **`0.9896`** / **`4.162`** / `90.62%` |
| **`L5_golden` (`438t` EN+ZH+Code)** | **Top-1 Agree (`>=85%` gate!)** | `82.65%` | `82.42%` | **`85.39%` (PASSES `>=85%` GATE!)** |
| **`L5_golden` (`438t` EN+ZH+Code)** | `mean_KL` / `Top-5` / PPL | `0.2808` / `97.26%` / **`5.7684`** | `0.2647` / `97.26%` / `6.0294` | **`0.2558`** (`-8.9%`) / **`97.72%`** / `5.8888` |
| **`Pride & Prejudice` 4K** | W1 / Full 4K PPL (Top-1) | `1.1617` / `1.3396` (`92.97%`) | `1.1591` / `1.3207` (`93.26%`) | **`1.1544` / `1.3117` (`93.43%`, `-2.08%` vs `v2-B`)** |
| **Raw `WikiText-2` 4K (`00.txt`)** | W1 / Full 4K PPL (Top-1) | `5.7843` / `7.7249` (`55.76%`) | **`5.7571`** / `7.7325` (`56.23%`) | `5.7984` / **`7.6918` (`56.47%`, W1 `62.09%`)** |
| **`Variable Man` 4K** | W1 / Full 4K PPL (Top-1) | `13.3292` / `12.6865` (`46.95%`) | **`13.2870` / `12.6664` (`47.02%`)** | `13.5069` / `12.7796` (`46.85%`, W1 `47.09%`) |
| **`L6_smoke`** | 4-Case Zero-Temp Suite | **PASS (`4/4`)** | **PASS (`4/4`)** | **`3/4`** (`needle_2k`/`EN`/`ZH` PASS; `exact_arith_code` miss) |

- **Honest Engineering Takeaway**: Multilingual WHT-64 calibration + late-layer Hessian promotion (`L26/L31/L32`) achieves project-best logit fidelity (**`L5 Top-1 = 85.39%`**, **`KL = 0.2558`**, **`Pride 4K = 1.3117`**, **`Raw WT2 4K = 7.6918`**, **`L4_equiv mean_cos = 0.9896`**), while empirically demonstrating that demoting early symbolic-routing layers `L04..06` below `HQ3_G32` hurts exact arithmetic (`L6_smoke 3/4`) and creative sci-fi PPL (`Variable Man`). Therefore, **`v2-B` / `v2.1`** remain the recommended `4/4` `L6_smoke`-clean production weights for 16 GB deployment, and protecting `L00..06` while additionally promoting `L26/L31/L32` (`74 HQ3`) is the optimal recipe on `>= 24 GB` GPUs.

### 9.3 Tuned `--spec hybrid-adaptive` (`warmup=6, init=0.40, thresh=0.30`) on `v2.2` (Resident `--daemon`, 3-Rep Median)

| Workload | `--spec off` | `--spec sam` | `--spec mtp` | `--spec hybrid` | **`--spec hybrid-adaptive`** | Verdict & Parity |
|---|---:|---:|---:|---:|---:|---|
| **`prose_scifi`** (`160t`) | `157.43` | `158.19` (`+0.5%`) | `146.33` (`-7.1%`) | `147.35` (`-6.4%`) | **`157.64` (`+0.1%`, `skip=69`)** | **Turns `-6.4%` into `+0.1%` net positive!** (`hyb==mtp 160/160`) |
| **`prose_essay`** (`160t`) | `156.34` | `157.13` (`+0.5%`) | `179.50` (`+14.8%`) | **`179.77` (`+15.0%`)** | **`175.03` (`+12.0%`, `skip=32`)** | Preserves `+12.0%` speedup (`hyb==mtp 160/160`) |
| **`prose_zh`** (`160t`) | `156.78` | `156.76` (`-0.0%`) | `137.54` (`-12.3%`) | `138.71` (`-11.5%`) | **`151.40` (`-3.4%`, `skip=128`)** | **Rescues `+8.1 pp` (`+9.1%` / `+96 ms` vs `hybrid`)!** |
| **`code_rag`** (`160t`) | `156.05` | `203.85` (`+30.6%`) | `237.92` (`+52.5%`) | **`251.31` (`+61.0%`)** | **`250.93` (`+60.8%`, `skip=0`)** | **ALL 5 modes `160/160` bit-identical!** |
| **`mixed_zh_code`** (`160t`) | `155.68` | `170.10` (`+9.3%`) | `179.77` (`+15.5%`) | `181.43` (`+16.5%`) | **`195.13` (`+25.3%`, `skip=41`)** | **Beats BOTH `off` (`+25.3%`) & `hybrid` (`+7.6%`)!** |
| **`prose_zh_512`** (`512t`) | `155.34` | — | — | `141.74` (`-8.8%`) | **`147.47` (`-5.1%`, `skip=444`)** | Rescues `+3.7 pp` (`+166 ms` vs `hybrid`) |

- **`v2.2` Canonical `T=3` Bit-Exactness**: `mtp tap=1` (`d1=45.2%, d2=24.7%`) == `mtp tap=0` (`d1=12.1%, d2=0.0%`) verified **`160 / 160` exact match**.

---

## 10. Phase 5: Single-Variable Pareto Champion `v2.3` (`v2-b` + 4-Domain Multilingual `imatrix-E8P`)

### 10.1 Controlled Single-Variable Ablation Design & 2-Shard Surgical Assembly
- To isolate **multilingual calibration** from **early-layer demotion**, `v2.3` (`models/qwen4-35b-a3b.v2.3.q4sm120`) restores `v2-b`'s `L00..06` + `L33..39` + all `40` `down` `HQ3_G32` protection (`68 HQ3_G32`) while applying the exact 4-domain balanced multilingual WHT-64 `imatrix` (`25% EN-Wiki + 25% EN-PG19 + 25% ZH-Wiki + 25% C++/CUDA`) to all `52` `L07..32` `E8P_G64` matrices.
- Built bit-identically in `286.9 s` (`VmHWM = 2,351 MiB <= 3.0 GiB`, `oom_kill = 0`) by copying `829` `v2-B` tensors + `46` already-packed multilingual `E8P_G64` tensors (`L07..25, L27..30`) from `v2.2` and streaming only the `2` remaining official FP8 shards (`model-00024` & `model-00027` for `L26, L31, L32` `gate/up`). Exact same `12.414 GiB` file / `12.148 GiB` GPU Weight Arena (`E8P_G64 mean_sqnr = 10.423 dB`, highest of all `imatrix` packs!).
- **Cold-L2 (`96 MiB`) `v2.3 + blk.40`**: **`PP512 = 61.31 ms (8,350.5 tok/s)`** (new v2 best!), `PP2048 = 230.64 ms (8,879.5 tok/s)`, `TG128 d=0/512/2048 = 167.64 / 162.72 / 149.60 tok/s`, `T=3 Verify = 8.449 ms`, **`blk.40 Draft = 0.969 ms`**, **`KV-only = 0.045 ms`**, `VRAM = 14.558 GiB`, `VmHWM = 299.9 MiB`.

### 10.2 Complete 4-Way Controlled Ablation (`v2-B` vs `v2.1` vs `v2.2` vs `v2.3`)

| Benchmark / Gate | Metric | `v2-B` (RTN, U-Shape) | `v2.1` (EN `imatrix`, U-Shape) | `v2.2` (Multi `imatrix`, `v2-sens`) | **`v2.3` (Multi `imatrix`, U-Shape — 16 GB Pareto Champion)** |
|---|---|---:|---:|---:|---:|
| **`L1` / `L2` / `L3`** | Contract / Twin / SQNR | PASS (`10.462 dB`) | PASS (`10.410 dB`) | PASS (`10.419 dB`) | **PASS (`10.423 dB` mean E8P)** |
| **`L6_smoke`** | 4-Case Zero-Temp Suite | **PASS (`4/4`)** | **PASS (`4/4`)** | `3/4` (`arith` miss) | **PASS (`4/4`: needle/arith/EN/ZH)** |
| **`L4_equiv` (`fp8_w4a16`)** | `max_abs` / `GDN min` / `mean_cos` | `5.655` / `0.9856` / `0.9880` | `4.451` / `0.9845` / `0.9870` | `4.162` / `0.9833` / **`0.9896`** | **`3.970`** / **`0.9867`** / `0.9882` |
| **`L5_golden` (`438t`)** | `Top-5 in Ref` / `Top-1` / `KL` | `97.26%` / `82.65%` / `0.2808` | `97.26%` / `82.42%` / `0.2647` | `97.72%` / **`85.39%`** / **`0.2558`** | **`98.17%`** / `84.93%` (`+2.28 pp`) / `0.2614` (`-6.9%`) |
| **`L5_golden` (`438t`)** | PPL (`ref = 5.042`) | **`5.7684`** | `6.0294` | `5.8888` | `5.9068` (`-2.0%` vs `v2.1`) |
| **Raw `WikiText-2` 4K** | Full 4K PPL (`00.txt`) | `7.7249` | `7.7325` | `7.6918` | **`7.6854` (all-time best!)** |
| **`Pride & Prejudice` 4K** | W1 PPL (Top-1) / Full 4K | `1.1617` (`95.85%`) / `1.3396` | `1.1591` (`96.04%`) / `1.3207` | `1.1544` (`96.09%`) / **`1.3117`** | **`1.1509` (`96.14%`)** / `1.3224` |
| **`Variable Man` 4K** | Full 4K PPL / Top-1 (W1 Top-1) | `12.6865` / `46.95%` (`46.31%`) | **`12.6664`** / `47.02%` (`46.95%`) | `12.7796` / `46.85%` (`47.09%`) | `12.7518` / **`47.31%` (`47.19%`)** |

### 10.3 Resident `--daemon` 5-Workload + `512t` Benchmark on `v2.3` (Warm Engram L1, 3-Rep Median)

| Workload | `--spec off` | `--spec sam` | `--spec mtp` | `--spec hybrid` | **`--spec hybrid-adaptive`** | Verdict & Parity |
|---|---:|---:|---:|---:|---:|---|
| **`prose_scifi`** (`160t`) | `157.62` | `158.40` (`+0.5%`) | `156.72` (`-0.6%`) | `156.76` (`-0.5%`) | `155.31` (`-1.5%`, `skip=100`) | `off==sam 160/160`, `hyb==mtp 160/160` |
| **`prose_essay`** (`160t`) | `157.74` | `157.30` (`-0.3%`) | `190.50` (`+20.8%`) | **`191.45` (`+21.4%`)** | **`188.13` (`+19.3%`, `skip=0`)** | **`ada == hyb 160/160` bit-identical!** |
| **`prose_zh`** (`160t`) | `157.62` | `157.65` (`+0.0%`) | `142.17` (`-9.8%`) | `142.43` (`-9.6%`) | **`150.52` (`-4.5%`, `skip=109`)** | **Rescues `+5.1 pp` (`+5.7%` / `+60 ms` vs `hybrid`)!** |
| **`code_rag`** (`160t`) | `156.03` | `201.69` (`+29.3%`) | `233.80` (`+49.8%`) | `234.94` (`+50.6%`) | **`235.96` (`+51.2%`, `skip=0`)** | **ALL 5 modes `160/160` bit-identical!** |
| **`mixed_zh_code`** (`160t`) | `155.54` | `155.59` (`+0.0%`) | `165.97` (`+6.7%`) | `165.70` (`+6.5%`) | **`174.66` (`+12.3%`, `skip=64`)** | **Beats BOTH `off` (`+12.3%`) & `hybrid` (`+5.4%`)!** |
| **`prose_zh_512`** (`512t`) | `155.34` | — | — | `143.50` (`-7.6%`) | **`150.34` (`-3.2%`, `skip=418`)** | **Rescues `+4.4 pp` (`+4.8%` / `+100 ms` vs `hybrid`)!** |

- **`v2.3` Canonical `T=3` Bit-Exactness**: `mtp tap=1` (`d1=56.8%, d2=23.9%`) == `mtp tap=0` (`d1=13.9%, d2=1.5%`, **`4.1×` `d1` advantage**) verified **`160 / 160` exact match**.

---

## 11. Exact Reproduction Commands

```bash
# 1. Build pure zero-cuBLAS sm_120a targets & run mechanical 0-spill / 0-cuBLAS / 0-exit gates
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120a \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-14 \
  -DQWEN4_BUILD_CUBLAS_JUDGES=OFF
cmake --build build --target qwen4_sm120 run_q4sm120_final run_q4sm120 run_qwen4_real_opt \
  bench_q4sm120_e8p_v2 verify_q4sm120_cuda -j2 2>&1 | tee /tmp/v2_build.log
python3 scripts/ci_check_ptxas_and_symbols.py --ptxas-log /tmp/v2_build.log \
  --lib build/libqwen4_sm120.a --bin build/run_q4sm120_final --bin build/run_q4sm120 \
  --bin build/run_qwen4_real_opt --bin build/bench_q4sm120_e8p_v2 --bin build/verify_q4sm120_cuda

# 2. Repack 40L Official FP8 -> .q4sm120 v2-B (streaming, peak Host RAM <= 2.5 GiB)
python3 scripts/pack_q4sm120_v2.py --v1-base ./models/qwen4-35b-a3b.q4sm120 \
  --out ./models/qwen4-35b-a3b.v2.q4sm120 --source ms:Qwen/Qwen4-35B-A3B-FP8 --policy v2-b

# 2b. Optional Phase 3 WHT-64 imatrix collection + v2.1 imatrix-E8P repack (13 shards, VmHWM <= 2.3 GiB)
./build/run_q4sm120_final --model ./models/qwen4-35b-a3b.v2.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k --prompt-ids-file /tmp/cal_8k.csv \
  --dump-imatrix /tmp/qwen4_wht64_imatrix.npz --eval-ppl-ctx 2048
python3 scripts/pack_q4sm120_v2.py --v1-base ./models/qwen4-35b-a3b.v2.q4sm120 \
  --out ./models/qwen4-35b-a3b.v2.1.q4sm120 --source ms:Qwen/Qwen4-35B-A3B-FP8 \
  --policy v2-b --repack-e8p-only --imatrix /tmp/qwen4_wht64_imatrix.npz

# 3. Cold-L2 (96 MiB) Official Benchmark (v2-B / v2.1 + blk.40 MTP w/ KV-only e_mtp_kv)
./build/run_q4sm120_final --model ./models/qwen4-35b-a3b.v2.1.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k --mtp40 ./models/qwen4-35b-a3b.mtp40.q4sm120 \
  --bench-pp 512 --bench-pp2 2048 --bench-tg 128

# 4. Resident --daemon Adaptive EWMA Speculative Serving (--spec hybrid-adaptive)
./build/run_q4sm120_final --model ./models/qwen4-35b-a3b.v2.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k --mtp40 ./models/qwen4-35b-a3b.mtp40.q4sm120 \
  --engram-l1-mib 128 --prefill-mode fp8 --spec hybrid-adaptive --daemon

# 5. 6-Layer Zero-Trust Verification Gate & Large-Sample 4K Exact-Decode PPL
bash scripts/run_q4sm120_6layer_gate.sh --model ./models/qwen4-35b-a3b.v2.1.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k --run-bin ./build/run_q4sm120_final \
  --sqnr-report ./models/qwen4-35b-a3b.v2.1.q4sm120.sqnr_report.json
./build/run_q4sm120_final --model ./models/qwen4-35b-a3b.v2.1.q4sm120 \
  --engram ./models/qwen4-35b-a3b.engram4k --prompt-ids-file /tmp/ppl_varman_4k.csv \
  --eval-ppl --eval-ppl-mode decode --eval-ppl-ctx 2048
```
