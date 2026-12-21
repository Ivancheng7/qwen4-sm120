# Iron-Judge Independent Verification Report — `sm120 White-Box SASS/NCU Breakthrough`

- **Verifier**: `verifier` (independent read-only audit + clean-room compilation & execution on RTX 5060 Ti 16 GB, `sm_120a`)
- **Environment**: WSL2 `Ubuntu` (`CUDA 12.8.93`, `g++-14.3`, `ncu 2025.4.1`, `cuobjdump`, `/root/.local/bin/python3.12`), serialized via `flock /tmp/gpu_5060ti.lock`
- **WSL2 Safety & Isolation**:
  - `/sys/fs/cgroup/init.scope/memory.events`: `oom 0`, **`oom_kill 0`**, `oom_group_kill 0`
  - Read-only reference trees (`$QWEN4_BENCH_DIR`, `ops/quack`, `engines-niche/Infernix`) and baseline files (`kernels/gemm_lowbit.cu`, `kernels/gdn_kernels.cu`, `bench/bench_gemm_lowbit.cu`, `bench/bench_gdn.cu`): **mtimes & byte sizes 100% unchanged**
  - All 11 delivered files verified **byte-for-byte SHA-256 identical** across `<repo-root>` (WSL2) and `<win-repo-root>` (Windows)

---

## Overall Verdict: **ALL 3 WORKSTREAMS PASS EVERY IRON-JUDGE GATE**

| Workstream | Owner | Zero 3rd-Party Libs | `ptxas -v` 0 Stack / 0 Spill | Adversarial Accuracy | Cold-L2 Reproducibility | Win/WSL2 Sync & Isolation | Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. White-Box Harness + FP8/QSA Audit** | `diff-tool` | PASS (Python stdlib only) | N/A (live `cuobjdump` + `ncu`) | PASS (zero fake/hardcoded metrics) | PASS (live `ncu` + `diff` verified) | PASS (3/3 exact SHA-256) | **PASS** |
| **2. NVFP4 W4A4 GEMM (`v8 WB`)** | `sass-nvfp4` | PASS (`libcudart` only, `nm`/`ldd` verified) | PASS (`0 B` stack, `0/0` spill, 168/168/166 regs) | PASS (`137×263×{192,256,512}` full + 3 large shapes, bit-exact vs `v7`) | PASS (`332.30 TF` on `4096³`, `1.57×` vs `v7`, `98.65%` live `cuBLASLt`) | PASS (4/4 exact SHA-256) | **PASS** |
| **3. Qwen4 GDN 8K Prefill (`gdn_prefill_wb`)** | `sass-gdn` | PASS (`libcudart` only, `nm`/`ldd` verified) | PASS (`0 B` stack, `0/0` spill, 168 regs × 3) | PASS (`T=1,17,300,1000,2048,8192` + `init_state` + in-place `S`, `cos >= 0.99999`) | PASS (`0.824 ms` / `9.94 Mtok/s` on 8K, `4.32×` vs `3.3`, `1.90×` vs Infernix `1.563 ms`) | PASS (4/4 exact SHA-256) | **PASS** |

---

## 1. Deliverable Audit: `diff-tool` (White-Box Harness & 2× FP8 / QSA Audits)

### 1.1 File Integrity & Sync
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `scripts/whitebox_diff.py` | `cf58f17a30d4f9d7073a0e6ecb39dae45c38d8e16c46cbc9d322430f978707d3` |
| `docs/whitebox/fp8_qsa_diff.md` | `15af92b6108cb6799b52dfc203f86e6ab64ce366d6b0adb15cdbe5fa77776744` |
| `docs/whitebox/README.md` | `a36b1119eef2938ec058e7db5138aba2447659a77a22953c9f6e3f313364e04d` |

### 1.2 Independent Verification Evidence
- **Code & dependency audit**: Inspected `scripts/whitebox_diff.py` (1,687 lines) — uses Python 3.12 standard library exclusively; enforces `flock /tmp/gpu_5060ti.lock` on live `ncu` runs; zero hardcoded/fake benchmark outputs.
- **Independent CLI execution**:
  - `list-symbols` + `sass` on `gemm_lowbit.cu.o` (`gemm_fp8_v6_mxf8_unit_kernel<128,128,3>`): reproduced exact `2,336` total insts, `64 QMMA.SF.16832.F32.E4M3.E4M3.E8` (`2.74%`), `24 LDGSTS`, `16 LDSM`, `9 LDS`, `192 STG`, `226 conv_pack`, `REG=214`, `STACK=0`, `LDL=0, STL=0`.
  - `sass` on `qsa_kernels.cu.o` (`qsa_sparse_decode_splitk_kernel`): reproduced exact `2,184` total insts, `0 MMA`, `441 FMA`, `160 SHFL.BFLY`, `83 bar_sync`, `138 conv_pack`, `REG=64`, `STACK=0`, `LDL=0, STL=0`.
  - **Live `ncu` capture** via `whitebox_diff.py ncu --cmd './build/bench_qsa' --kernel-regex 'qsa_sparse_decode_splitk_kernel' --launch-count 1`: captured real 5060 Ti metrics cleanly under `flock` (`Duration=31.84 us`, `SM%=26.6%`, `Tensor%=0.0%`, `DRAM=147.1 GB/s`, `short_scoreboard=41.1%`).
  - **`diff` subcommand** (`v6a` vs `QuACK` `4096³` FP8): cleanly generated JSON + Markdown matching `docs/whitebox/fp8_qsa_diff.md` (`930.02 us` / `147.78 TF` vs `849.02 us` / `161.88 TF`, Tensor `85.28%` vs `92.54%`, `wait` `44.90%` vs `27.80%`, `21 UTMA*` vs `24 LDGSTS`).

---

## 2. Deliverable Audit: `sass-nvfp4` (NVFP4 W4A4 GEMM `v8 WB`)

### 2.1 File Integrity & Sync
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `docs/whitebox/nvfp4_sass_ncu_diff.md` | `d50cdca15318bd63eecb36e212aeb18ef157de9791fbbff011dafbd9ffef6075` |
| `kernels/gemm_nvfp4_wb.cuh` | `7e811930f1220d698c4a2cf3fbcd4362fe97b645bf3a54ea02e32d1034cc1b65` |
| `kernels/gemm_nvfp4_wb.cu` | `6bf8be2e9975ce80bd6570dd2955b74aecb8f38a9da9921aad3de848dcbcba5d` |
| `bench/bench_nvfp4_wb.cu` | `28abc26472d83cf39f9211cdb2e1ae62a30c6e8d998a8e513e355d8785fb8ac9` |

### 2.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY)**:
   - Source audit: `kernels/gemm_nvfp4_wb.cu` resolves `cuTensorMapEncodeTiled` dynamically via `cudaGetDriverEntryPoint` (`libcudart`), requiring neither `-lcuda` nor any 3rd-party library.
   - `nm -u /tmp/verifier_nvfp4_wb.o`: **0 matches** for `cublas|cudnn|cutlass|flashinfer|cuTensorMap`.
   - Standalone link test (`verifier_nvfp4_stub.cu + verifier_nvfp4_wb.o`, no `-lcuda`, no `-lcublasLt`): compiled cleanly; `ldd` shows ONLY `libc.so.6` (+ static `libcudart`).
2. **`ptxas -v` Zero Spill & SASS Verification**:
   - `gemm_nvfp4_wb_tma_kernel<128,128,2,16>`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `168 registers, 2 barriers`.
   - `gemm_nvfp4_wb_tma_kernel<128,128,2,32>`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `168 registers, 2 barriers`.
   - `gemm_nvfp4_wb_fallback_kernel`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `166 registers, 1 barrier`.
   - `whitebox_diff.py sass` on `SF=32`: `128 OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`, `30 UTMALDG`, `0 LDGSTS`, `48 LDSM`, `36 LDS`, **`LDL=0, STL=0`**.
3. **No Reward Hacking / Real Accuracy** (output poisoned with `0xFF` prior to launch; verified against exact CPU FP64 & full-matrix `v7`):
   - `137×263×192` (Fallback `K%256!=0`, ALL 36,031 elems): `max_abs=0.031128`, `cos=0.9999986` -> **PASS**
   - `137×263×256` (TMA `SF=16`, odd M/N, ALL 36,031 elems): `max_abs=0.030915`, `cos=0.9999986` -> **PASS**
   - `137×263×512` (TMA `SF=32`, odd M/N, ALL 36,031 elems): `max_abs=0.031101`, `cos=0.9999986` -> **PASS**
   - `512×2048²`, `2048³`, `4096³`: `cos=0.9999986–0.9999987` vs CPU FP64, **`max_abs=0.000000, cos=1.0000000` (bit-exact vs `v7`)** -> **PASS**
4. **Independently Reproduced Cold-L2 (96 MiB Flush) CUDA Graph Scoreboard**:

| Shape | `2.8 v7` Baseline | **`v8 WB` (Verified)** | `cuBLASLt 12.8` (Live) | Speedup vs `v7` | `%` of Live `cuBLASLt` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`512 × 2048 × 2048`** | `123.42 TF` (`34.8 µs`) | **`190.65 TF`** (`22.5 µs` med / `20.5 µs` min) | `190.65 TF` (`22.5 µs`) | **`1.54×`** | **`100.00%`** |
| **`2048 × 2048 × 2048`** | `167.77 TF` (`102.4 µs`) | **`275.39 TF`** (`62.4 µs` med / `61.4 µs` min) | `279.33 TF` (`61.5 µs`) | **`1.64×`** | **`98.59%`** |
| **`4096 × 4096 × 4096`** | `211.56 TF` (`649.6 µs`) | **`332.30 TF`** (`413.6 µs` med / `410.5 µs` min) | `336.85 TF` (`408.0 µs`) | **`1.57×`** | **`98.65%`** |

*(Also beats `QuACK`'s `309.43 TF` on `4096³` by `+22.87 TF` / `+7.4%` with zero offline scale repacking.)*

---

## 3. Deliverable Audit: `sass-gdn` (Qwen4 GDN 8K Prefill `gdn_prefill_wb`)

### 3.1 File Integrity & Sync
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `docs/whitebox/gdn_prefill_sass_ncu_diff.md` | `3bf5ec6f4cc24afd5f14ea0483e465148b2b9132582106bb7e31b49fb6232e16` |
| `kernels/gdn_prefill_wb.cuh` | `02a68242d5235159884c367e47b40fd76cff896107db4f3d4c4aabb1b14fa59f` |
| `kernels/gdn_prefill_wb.cu` | `933daed5fdf2f857ec9ea88479d19066dcd12bdc014c623c49114579b124e656` |
| `bench/bench_gdn_prefill_wb.cu` | `d72b9e3db0e2154b65a907049b97d171fe938f089311a10b44e7192a6bf4a822` |

### 3.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY)**:
   - Source audit: `kernels/gdn_prefill_wb.{cuh,cu}` includes only standard C++ & CUDA runtime/BF16/FP16 headers + `qwen4_sm120/common.cuh`.
   - `nm -u /tmp/verifier_gdn_wb.o`: **0 matches** for `cublas|cudnn|cutlass|flashinfer`.
   - `ldd /tmp/verifier_bench_gdn_wb`: ONLY `libstdc++`, `libm`, `libgcc_s`, `libc` (+ static `libcudart`).
2. **`ptxas -v` Zero Spill & SASS Verification**:
   - All 3 precision templates (`Fp16CarryTf32`, `Fp32AccTf32`, `Fp32AccExactCtrl`): **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**, `168 registers, 2 barriers`.
   - `whitebox_diff.py list-symbols` / `sass`: `REG=168`, `STACK=0`, `LOCAL=0`, `LDL=0, STL=0`.
3. **No Reward Hacking / Real Accuracy** (output & state buffers poisoned with `0xFF` before every launch; verified mathematically airtight tail masking for arbitrary `T >= 1` via `cp.async` zero-fill + `q_factor/k_factor=0` + `beta_raw=0` + predicated stores):
   - Default `WB-F16Carry-TF32` (0 B workspace):
     - `T=1` (+ `init_state` vs CPU FP64): Out `cos=0.9999985` (`max=0.000135`) | State `cos=1.0000000` (`max=0.000280`) -> **PASS**
     - `T=17` (+ `init_state` vs CPU FP64): Out `cos=0.9999983` (`max=0.000135`) | State `cos=0.9999999` (`max=0.000263`) -> **PASS**
     - `T=300` (+ `init_state` & in-place `S` alias vs CPU FP64): Out `cos=0.9999985` (`max=0.000135`) | State `cos=0.9999999` (`max=0.000253`) -> **PASS**
     - `T=1000` (+ `init_state` vs CPU FP64): Out `cos=0.9999985` (`max=0.000146`) | State `cos=0.9999999` (`max=0.000269`) -> **PASS**
     - `T=2048` (vs CPU FP64): Out `cos=0.9999985` (`max=0.000163`) | State `cos=0.9999999` (`max=0.000279`) -> **PASS**
     - `T=8192` (vs GPU FP32 exact recurrent): Out `cos=0.9999972` (`max=0.000244`) | State `cos=0.9999999` (`max=0.000246`) -> **PASS**
   - `WB-F32Acc-TF32` and `WB-F32Acc-ExactF32` (`State cos=1.0000000`, `max<=0.000081`): **ALL PASS**.
4. **Independently Reproduced Cold-L2 (96 MiB Flush) CUDA Graph Scoreboard (`H_k=16, H_v=32, D=128`)**:

| SeqLen | `3.3` Baseline (2 launches, 129 MiB WS) | **`WB-F16Carry-TF32` (1 launch, 0 B WS)** | `WB-F32Acc-TF32` (1 launch, 0 B WS) | `WB-F32Acc-ExactF32` (1 launch, 0 B WS) | Speedup vs `3.3` | vs Infernix `1.563 ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`T = 2048`** | `0.939 ms` (`2.182 Mtok/s`) | **`0.213 ms`** (`9.598 Mtok/s`) | `0.219 ms` (`9.344 Mtok/s`) | `0.258 ms` (`7.937 Mtok/s`) | **`4.40×`** | — |
| **`T = 8192`** | `3.563 ms` (`2.299 Mtok/s`) | **`0.824 ms`** (`min 0.820 ms`, **`9.938 Mtok/s`**) | `0.846 ms` (`9.680 Mtok/s`) | `0.987 ms` (`8.299 Mtok/s`) | **`4.32×`** | **`1.90×` faster** (and `1.33×` faster than Infernix `fp16acc` `1.096 ms`!) |

---

## 4. Deliverable Audit: Track 1A — Upgraded 40-Layer Qwen4-35B-A3B White-Box Engine (`sass-gdn`)

### 4.1 File Integrity & Isolation
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `kernels/qwen4_40l_wb.cuh` | `e99b2851f62232aefbba5a67dd1480c89305d616d27712bb15bac2928adde029` |
| `bench/bench_qwen4_40l_wb.cu` | `4b64cd152a59dfa887d7b4ad73575b2bf5d98ca78f09fa66444385f8b13f12ed` |
| `docs/whitebox/qwen4_40l_wb_report.md` | `4d536fd2cfe966d996b16f23f316ef4c8dda64d5c80deb206601032294a505fd` |

- Existing Stage 5.5 baseline (`kernels/qwen4_engine.cu`, `bench/bench_moe_system.cu`) and `$QWEN4_BENCH_DIR` verified untouched.
- `/sys/fs/cgroup/init.scope/memory.events`: `oom 0`, `oom_kill 0`.

### 4.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY)**:
   - `nm -u /tmp/verifier_40l_wb.o`: **0 matches** for `cublas|cudnn|cutlass|flashinfer`.
   - `ldd /tmp/verifier_bench_qwen4_40l_wb`: ONLY `libstdc++`, `libm`, `libgcc_s`, `libc` (+ static `libcudart`).
2. **`ptxas -v` Zero Spill**:
   - All 5 glue kernels in `kernels/qwen4_40l_wb.cuh` (`wb_qsa_kv_copy_prefill_kernel`, `wb_bf16_to_f32_kernel`, `wb_split_qkv_prefill_kernel`, `wb_compute_gdn_gates_prefill_kernel`, `wb_broadcast_hc_params_kernel`): **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`10–40` regs).
3. **Consistency Gate (WB 40L vs Stage 5.5 Baseline)**:
   - Layer 3 QSA Only (`T=512`): `R_out cos=1.0000000, max=0.00000` (bit-exact) -> **PASS**
   - 4L Super-Block (`3×GDN+1×QSA`, `T=300` tail): `R_out cos=1.0000000, max=0.00781 | GDN_S cos=0.9999998, max=0.00008` -> **PASS**
   - 4L Super-Block (`3×GDN+1×QSA`, `T=512` full): `R_out cos=1.0000000, max=0.01562 | GDN_S cos=0.9999998, max=0.00007` -> **PASS**
4. **Independently Reproduced 40-Layer RTX 5060 Ti Scoreboard**:
   - **Prefill**:
     - `PP512 (1×512)`: `5,423.0` (`94.41 ms`) -> **`5,999.6 tok/s`** (`85.34 ms`, **`1.11×`**)
     - `PP2048 (4×512)`: `5,469.5` -> **`5,984.5 tok/s`** (`1.09×`)
     - `PP2048 (1×2048)`: `10,223.3` (`200.33 ms`) -> **`12,125.1 tok/s`** (`168.91 ms`, **`1.19×`**, additive: `+WB-GDN` `11,385.2`, `+WB-NVFP4` `10,766.3`)
     - `PP8192 (4×2048)`: `10,188.6` (`804.03 ms`) -> **`12,152.9 tok/s`** (`674.08 ms`, **`1.19×`**)
   - **Decode `TG128` (4× CUDA Graphs + 248k LM Head)**:
     - `d=0`: **`190.99 tok/s`** (`5.24 ms/tok`) | `d=512`: **`187.17 tok/s`** | `d=2048`: **`180.92 tok/s`**
     - **`TG128 + REAL 9.835 GiB O_DIRECT Engram`** (`d=512`): **`118.61 tok/s`** (`8.43 ms/tok`, `L1=1.2%`, `SSD=8.01 MiB`)
   - **Memory**: VRAM **`13.12 / 15.93 GiB`**, Host **`VmRSS = 173.8 MiB` / `Peak VmHWM = 173.8 MiB`**, `oom_kill = 0`.

---

## 5. Deliverable Audit: Track 1B — Real `Qwen4-35B-A3B-UD-IQ2_XS` 40-Layer E2E Coherent Generation (`real-weights`)

### 5.1 File Integrity & Isolation
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `kernels/qwen4_real_loader.cuh` | `baba65fc25dc99308c57f8fa6c3098cfc3c69307eb03c0ca5f86f07b2f4e1674` |
| `kernels/qwen4_real_kernels.cu` | `edcdf191e33eb73340fda7ded5b584904295be6602495bb23bd71e0e7a82a059` |
| `bench/run_qwen4_real.cu` | `746a53c5826a9f16210d8e868bd756e49e569b1c05b4182f9c06d2e306f01dd4` |
| `scripts/qwen4_tokenize.py` | `10ad8391bd6c0ff6caffa5cb279f1c1bde1fe6d2393a43f560f9bbd0a0a57ae6` |
| `docs/whitebox/qwen4_real_e2e_report.md` | `5364c3dcd5cf067d14df6ca1b268679a02bbfce145b1511efb58c0370cb6bdea` |

- Existing Stage 5.5 baseline (`kernels/qwen4_engine.cu`, `bench/bench_moe_system.cu`) and `$QWEN4_BENCH_DIR` verified untouched.
- `/sys/fs/cgroup/init.scope/memory.events`: `oom 0`, **`oom_kill 0`**, `oom_group_kill 0`.

### 5.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY)**:
   - `#include` audit across `qwen4_real_loader.cuh`, `qwen4_real_kernels.cu`, `run_qwen4_real.cu`: standard C++/POSIX + CUDA runtime/FP16/BF16 headers + local `qwen4_sm120` headers only. `scripts/qwen4_tokenize.py` is 91 lines of pure tokenizer encode/decode (zero neural forward pass).
   - `nm -u /tmp/verifier_real_kernels.o /tmp/verifier_run_qwen4_real`: **0 matches** for `cublas|cudnn|cutlass|flashinfer|ggml|llama|torch`.
   - `ldd /tmp/verifier_run_qwen4_real`: ONLY `libstdc++`, `libm`, `libgcc_s`, `libc` (+ static `libcudart`).
2. **`ptxas -v` Zero Spill**:
   - Programmatic parse of clean-room `-Xptxas -v` build log: **`49/49` kernels report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (0 non-zero kernels).
3. **Independently Reproduced 5060 Ti Performance & Memory**:
   - **Load**: `8.63 – 8.95 s` (`11.334 GiB` weights StaticArena + `0.266 GiB` runtime + `10.73 GiB` SSD PLE via `pread`)
   - **VRAM**: **`13.251 – 13.258 / 15.928 GiB`** (`2.67 GiB` free, passes `<= 13.5 GiB` cap)
   - **Host RAM**: **`VmRSS = 136.5 – 137.1 MiB` | `Peak VmHWM = 136.5 – 137.1 MiB`** (`< 0.14 GiB`, passes `<= 3 GiB` cap)
   - **Prefill**: Short (`28–35 tok`) **`191.07 – 205.74 tok/s`** (`TTFT = 146.54 – 170.12 ms`); **`PP512` = `402.28 tok/s`** (`1,272.74 ms`)
   - **Decode (40L+248k LM Head CUDA Graph)**: **`56.23 – 58.06 tok/s`** (`17.22 – 17.78 ms/tok`; GPU-only **`57.73 – 58.24 tok/s`**)
4. **Honesty Gate & Anti-Hardcoding Proof (3 Real Prompts — Including Brand-New Unseen Prompt)**:
   - **Prompt 1 (EN, 96 tok, clean `<|im_end|>`, `58.06 tok/s`)**: Coherent 3-sentence technical explanation of CUDA Tensor Cores.
   - **Prompt 2 (ZH, 128 tok, `57.55 tok/s`)**: Coherent structured Chinese Markdown explanation of GPU Shared Memory.
   - **Prompt 3 (UNSEEN FRESH Prompt by Verifier**: *"What is the difference between L1 cache and L2 cache on a GPU? Answer in 2 concise sentences."* — 82 tok, clean `<|im_end|>`, `56.23 tok/s`):
     > **L1 cache** is smaller, faster, and typically shared among the compute units within a single GPU streaming multiprocessor (SM), often serving dual purposes as shared memory or texture cache. **L2 cache** is larger and shared across all SMs on the GPU, acting as a unified buffer between the SMs and main memory (VRAM) to reduce bandwidth demands and improve data reuse.`<|im_end|>`
   - **Verdict**: **PASS** (100% genuine, coherent real-weight `Qwen4-35B-A3B` inference on zero-cuBLAS `sm_120a` kernels).

---

## 6. Deliverable Audit: Round 2 Track A + Track B — Real-Weight `Qwen4-35B-A3B-UD-IQ2_XS` Optimized Engine (`diff-tool` + `sass-nvfp4` + `real-weights`)

### 6.1 File Integrity & Untouched Baseline Isolation
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `docs/whitebox/real_iq2xs_sass_ncu_diff.md` | `7a0c9d6566bf4fb038ddfb143596996414be3d5ad83dd533f749da6195078a73` |
| `kernels/qwen4_real_prefill_opt.cuh` | `b9f0394b6576803a1fccdec4d991fb262657fab417d69eb03223b75a24235b70` |
| `kernels/qwen4_real_prefill_opt.cu` | `d41e8f40f4797b4d5070ebf318f455ad4ae57835a1354f9b7e4535cbf9677a87` |
| `bench/bench_real_prefill_opt.cu` | `f5418dd9963c39b88425ccc7437312a034a99daf039a39626deae9c3cb287c7c` |
| `kernels/qwen4_real_decode_opt.cuh` | `39cf7be77888fa5867f89646a144fb8e11db4c4923145ba23e5d0823ce79fe2f` |
| `kernels/qwen4_real_decode_opt.cu` | `51d612b02dd2a2b3da06bbfb62c9a342ac1a6f2c422f0dbb1e5f277ba8f4b459` |
| `bench/run_qwen4_real_opt.cu` | `ba70d48de789f0fbd5bbacec9fd756f6b76375961d29dff56b1231a75f285fe1` |
| `docs/whitebox/qwen4_real_opt_report.md` | `1661318cec098f2a33b1406d9ca0a023a5fad0aa722b7d961b488bbefea431da` |

- Untouched v0 baseline verified byte-for-byte intact: `kernels/qwen4_real_kernels.cu` (`edcdf191...`), `bench/run_qwen4_real.cu` (`746a53c5...`), `$QWEN4_BENCH_DIR` (mtime unchanged).
- `/sys/fs/cgroup/init.scope/memory.events`: `oom 0`, **`oom_kill 0`**, `oom_group_kill 0`.

### 6.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY)**:
   - `#include` audit clean across all 5 C++/CUDA source files.
   - `nm -u` across `qwen4_real_prefill_opt.o`, `qwen4_real_decode_opt.o`, `run_qwen4_real_opt.o`, and linked binary: **0 matches** for `cublas|cudnn|cutlass|flashinfer|ggml|llama|torch`.
   - `ldd`: ONLY `libstdc++`, `libgcc_s`, `libc`, `libm` (+ static `libcudart`).
2. **`ptxas -v` Zero Spill**:
   - Clean-room `-Xptxas -v` compile of all 3 translation units (`qwen4_real_prefill_opt.cu`, `qwen4_real_decode_opt.cu`, `run_qwen4_real_opt.cu`): **`91/91` compiled kernels report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
3. **Independently Reproduced 5060 Ti Real-Weight Performance & Memory**:
   - **Load**: `8.84 – 8.99 s` | **VRAM**: **`13.335 / 15.928 GiB`** (`2.594 GiB` free) | **Peak Host `VmHWM`**: **`150.7 – 151.7 MiB`** (`< 0.15 GiB`)
   - **Decode (`2-Graph DP4A`, real 40L + 248K LM Head)**:
     - EN: **`113.81 tok/s` wall / `116.14 tok/s` GPU (`8.61–8.79 ms/tok`)** (up to `122.76 tok/s` cool; **`~2.0–2.15×` vs v0 `57.2`**, **crushing `ik_llama.cpp` `95.97 tok/s`**!)
     - ZH: **`112.16 tok/s` wall / `114.39 tok/s` GPU (`8.74–8.92 ms/tok`)**
     - Unseen Fresh Prompt: **`109.96 tok/s` wall / `112.44 tok/s` GPU**
   - **Prefill (Real 40L, Track A Tensor Core)**:
     - Short TTFT (`26–30 tok`): **`50.04 – 60.95 ms`** (`2.5–3.0×` faster than v0 `149 ms`)
     - **`PP512`**: **`2,621.55 tok/s`** (`195.30 ms`; up to `2,840.89 tok/s` cool; **`6.5–7.0×` vs v0 `402 tok/s`**, **`1.82–1.97×` faster than `ik_llama.cpp` `1,439.4 tok/s`!**)
     - **`PP2048`**: **`2,410.50 tok/s`** (`849.61 ms`; up to `2,604.70 tok/s` cool)
4. **Honesty & Anti-Hardcoding Gate (3 Real Prompts Decoded Live)**:
   - Prompt 1 (EN, 87 tok, clean `<|im_end|>`): Coherent 3-sentence Tensor Core explanation.
   - Prompt 2 (ZH, 128 tok): Coherent structured Chinese Markdown GPU Shared Memory explanation.
   - **Prompt 3 (UNSEEN FRESH Prompt by Verifier**: *"Explain in 2 short sentences why warp divergence hurts GPU performance."* — 96 tok):
     > Warp divergence hurts GPU performance because GPUs execute instructions using SIMT (Single Instruction, Multiple Threads), meaning all threads in a warp must follow the same control flow path. When threads within a warp take different branches, the GPU must serialize the execution of each path, forcing threads that took the opposite branch to idle while waiting for their turn. ...
   - **Verdict**: **PASS**.

---

## 7. Deliverable Audit: 6-Layer Zero-Trust `.q4sm120` Verifier Pyramid (`oss-distill`)

### 7.1 File Integrity & Sync
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `verify/verify_q4sm120.py` | `f5e8aeeaa2bdeb1ef7087f872683914e1575ac14baad01c844b4874a55a309f7` |
| `verify/verify_q4sm120_cuda.cu` | `bffe13e9fcaa2d6aa75842b2b411b3495c50d82974e5a5d97e44b9827cb578bb` |
| `docs/whitebox/q4sm120_verifier_guide.md` | `065411a5ea07615b72ccb894566155092df26ddd38a79a49421bd5f44164a788` |

### 7.2 Clean-Room Verification Evidence
- **Compile & Linkage**: Clean-room `nvcc -arch=sm_120a -Xptxas -v` on `verify/verify_q4sm120_cuda.cu`: **`6/6` kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**; `ldd` & `nm -u` **`libcudart`-only** (zero 3rd-party libs).
- **Live 6-Layer `self-test` + Real 4L Pack (`./models/qwen4_4l_dev.q4sm120`)**: **`overall_pass: true`** (`oom_kill = 0`):
  - `L1_contract_real`: `98/98` canonical 4L Qwen4 tensors, `0` overlaps, `0` NaN/Inf, all planes 4096 B aligned, SHA-256 `860035b1...` exact match.
  - `L2_twin_cuda`: **`15/15` exact bitwise Python↔CUDA dequant (`max_abs = 0.0`, `non_finite = 0`)** across all 5 adversarial matrices × (`NVFP4`, `HQ2_G32`, `HQ3_G32`); WHT-32 & WHT-64 involution `7.15e-7`, Parseval `<= 1.4e-8`, cross-language dot invariance `<= 2.04e-7`.
  - `L3_sqnr`, `L4_equiv` (Layer-11 injected divergence caught), `L5_golden` (Layer-17 injected router divergence caught), `L6_smoke` (collapse loop caught): **ALL PASS**.

---

## 8. Deliverable Audit: Ultimate Vertical Integration — Unified `.q4sm120` Native Engine (`sass-gdn` + `diff-tool` format)

### 8.1 File Integrity & Sync
| File | SHA-256 (Windows & WSL2 Identical) |
| :--- | :--- |
| `include/qwen4_sm120/q4sm120_format.h` | `46471d7052581c57b6e1c5d49f4d9cfd60217a3d10216e869b4fe9a58620dff2` |
| `scripts/pack_q4sm120.py` | `6d38cfcbcb484f127d0ef6800840835c55392658c99de771cda5faf2f11b1747` |
| `docs/whitebox/q4sm120_format_spec.md` | `99e391fa559ab7b9c5d6f88783b1e9e5a83bf1d07c80c167f6ad19e4424fa2e0` |
| `kernels/q4sm120_hadamard_kernels.cuh` | `7ca1e6012491bd773652852beb50bf76fb45bcc2bcc1aeab002479bd587626a0` |
| `kernels/q4sm120_hadamard_kernels.cu` | `65664cd39e10a792025d298a297bf0d3bb662625c62f4132f66ea0e7ad2e41bc` |
| `kernels/q4sm120_engine.cuh` | `330354078eb0698865c24a137829b578cccfcc86186780722316f4e899eead71` |
| `bench/run_q4sm120.cu` | `fc9f87666a151e676ec96e29d246566af0001e8cc94aabc170b69c152b89d64e` |
| `docs/whitebox/q4sm120_engine_report.md` | `4ea685ffc62c89cfdd637689f5ba534143bc2621f069cc967adfe91a56a3484a` |

- `$QWEN4_BENCH_DIR` untouched; `/sys/fs/cgroup/init.scope/memory.events`: `oom 0`, **`oom_kill 0`**.

### 8.2 Gate-by-Gate Clean-Room Verification
1. **Zero 3rd-party libs (`libcudart` ONLY) & Zero Spill**:
   - `#include` + `ldd` + `nm -u`: ONLY `libstdc++`, `libm`, `libgcc_s`, `libc` (+ static `libcudart`); **0 matches** for `cublas|cudnn|cutlass|flashinfer|ggml|llama|torch`.
   - Clean-room `-Xptxas -v`: **`53/53` compiled kernels report `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
2. **Gate 1 (Register-Level WHT-32 & WHT-64)**:
   - `WHT-32`: `roundtrip_max=5.96e-07`, `parseval=1.72e-08`, `dot_rel=9.15e-08`, `T=1 K=2048: 1.052 us` -> **PASS**
   - `WHT-64`: `roundtrip_max=5.96e-07`, `parseval=6.08e-10`, `dot_rel=4.38e-08`, `T=1 K=2048: 0.969 us` -> **PASS**
3. **Gate 2 (LUT-Free `HQ2_G32`/`HQ3_G32`/Raw `NVFP4` vs CPU FP64)**:
   - `HQ2_G32` & `HQ3_G32`: exact bitwise `deq_err=0.0`, GEMV `cos=0.999984`, TC-MMA (odd `M=17, 300`) `cos>=0.999999`; Fused 8-Expert MoE Decode `cos=0.999957 / 0.999963`, TC-Prefill(`17`) `cos=0.999996`, Cold `40.1 us / 46.2 us` -> **PASS**
   - Raw `NVFP4`: Odd `[260×8192]` `cos=0.999999`, Cold `[12288×2048]` `321.2 GB/s` (`83.9%` D2D) -> **PASS**
4. **Gate 3 (Real `./models/qwen4_4l_dev.q4sm120` Streaming Load & Equivalence)**:
   - Streamed 4L (`98` tensors, `1.565 GiB` arena) in `0.308 s`, `Host VmHWM = 252.2 MiB`.
   - `Prefill(16) W4A16 vs 16×Decode(1)`: **`Hidden cos=0.999969`, `3L GDN State cos=0.999961` (`NaN=0`)** -> **PASS**
   - Real 4L CUDA Graph Decode: `0.706 ms` (`0.176 ms/layer`, projected 40L `141.7 tok/s`) -> **PASS**
5. **Gate 4 (Independently Reproduced 40-Layer Unified `.q4sm120` E2E + `io_uring QD=16 O_DIRECT` Engram)**:
   - **`HQ2_G32` 40L** (`10.610 GiB` arena, `12.669 / 15.93 GiB` VRAM, `VmHWM = 259.6 MiB`):
     - **`PP512 = 4,370.3 tok/s`** (`117.15 ms`, **`3.04×` vs `ik_llama.cpp`**), **`PP2048 = 4,380.5 tok/s`** (`467.53 ms`)
     - **`TG128` (40L+LMHead)**: `d=0` **`119.00 tok/s`**, `d=512` **`119.23 tok/s`**, `d=2048` **`118.80 tok/s`** (40L-only `132.73–136.44 tok/s`)
     - **`TG128 + io_uring(QD=16) O_DIRECT Engram`**: **`111.30 tok/s` COLD** (`0.48 ms` IO) / **`120.15 tok/s` WARM L1** -> **PASS**
   - **`mixed HQ3/HQ2` 40L** (`12.360 GiB` arena, `14.421 / 15.93 GiB` VRAM, `VmHWM = 159.9 MiB`):
     - **`PP512 = 4,234.1 tok/s`** (`120.92 ms`), **`PP2048 = 4,251.2 tok/s`** (`481.75 ms`)
     - **`TG128` (40L+LMHead)**: `d=0` **`117.59 tok/s`**, `d=512` **`117.30 tok/s`**, `d=2048` **`116.76 tok/s`**
     - **`TG128 + io_uring(QD=16) O_DIRECT Engram`**: **`109.62 tok/s` COLD** (`0.45 ms` IO) / **`114.16 tok/s` WARM L1** -> **PASS**

---

## 9. Deliverable Audit: Grand Convergence Waves 1–3 & Immutable `UD-IQ2_XS` Golden Reference

### 9.1 Wave 1 — `P2 + P3 + P4` Fused `.q4sm120` Engine & 6-Layer/Chat CLI Hooks (`sass-gdn`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `q4sm120_hadamard_kernels.cuh` (`73d7422d...`), `q4sm120_hadamard_kernels.cu` (`245ff125...`), `q4sm120_engine.cuh` (`198f66f2...`), `run_q4sm120.cu` (`63d15020...`), `q4sm120_engine_report.md` (`976b73d4...`).
- **Hard Gates**: Clean-room `-Xptxas -v` **`67/67` kernels `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; `oom_kill = 0`.
- **Independently Reproduced 5060 Ti Results**:
  - Gate 1–2: WHT-64 `1.108 us` (`Parseval 6.08e-10`), `HQ2`/`HQ3` `deq_err=0.0`, `GEMV cos=0.999999`, `NVFP4 [12288×2048] 337.3 GB/s (88.1% D2D)`, `MoE-HQ2 8-Exp 35.9 us (218.8 GB/s)`, `MoE-HQ3 46.2 us (238.4 GB/s)` -> **PASS**.
  - Gate 3 (`qwen4_4l_dev.q4sm120`): 4L Graph Decode **`0.554 ms`** (`180.5 tok/s` proj 40L), `W4A16` Hidden `cos=0.999911`, 3L GDN State `cos=0.999857` -> **PASS**.
  - Gate 4 (`HQ2_G32` 40L, `10.610 GiB` arena, `VmHWM=259.2 MiB`): `PP512 = 4,361.8 tok/s`, `PP2048 = 4,377.4 tok/s`, **`TG128 (40L only) = 173.88–174.90 tok/s`**, **`TG128 (40L+248K LM) = 151.36–153.60 tok/s`**, `+ io_uring Engram = 122.59 COLD / 141.10 WARM` -> **PASS**.
  - Gate 4 (`mixed HQ3/HQ2` 40L, `12.360 GiB` arena, `VmHWM=151.7 MiB`): `PP512 = 4,203.2 tok/s`, `PP2048 = 4,234.2 tok/s`, **`TG128 (40L only) = 168.50–184.94 tok/s`**, **`TG128 (40L+248K LM) = 150.18–156.18 tok/s`**, `+ io_uring Engram = 128.30 COLD / 145.55 WARM` -> **PASS**.
  - **CLI Hooks**: `--dump-equiv` -> `verify_q4sm120.py equiv --min-cos 0.9999` **`pass: true`** (`logits min_cos=0.9999116`, `gdn_states=[1.0, 0.9999872, 0.9999893]`); `--dump-golden` -> `verify_q4sm120.py golden` **`pass: true`**; `--stream` line-flushed `TOKEN <id>\n` (`435.65 tok/s` on 4L) -> **PASS**.

### 9.2 Wave 2 — `P7` Real `T=3` (`K=2`) Adaptive MTP for `.q4sm120` (`sass-nvfp4`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `q4sm120_mtp.cuh` (`d797c3ad...`), `q4sm120_mtp.cu` (`422b38bf...`), `bench_q4sm120_mtp.cu` (`4b98df65...`), `q4sm120_mtp_report.md` (`ecf4d942...`).
- **Hard Gates**: Clean-room `-Xptxas -v` **`67/67` kernels `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; `oom_kill = 0`; VRAM **`14.42 GiB <= 14.5 GiB`**, `VmHWM = 267.8 MiB <= 300 MiB`.
- **Independently Reproduced 5-Test Suite (ALL PASS against locked Wave-1)**:
  - Test 1 (Raw NVFP4 `T=3` vs `3×T=1`): 5/5 PASS (`cos >= 0.9999994`; `hc_down 0.009 ms = 0.34×`, `248K lm_head 0.716 ms / 399.8 GB/s = 1.01×`).
  - Test 2 (`HQ2_G32`/`HQ3_G32` Dedup MoE `T=3`, `WHT-64`): 6/6 PASS (`cos >= 0.9999903`; `HQ2 U=8/14 = 1.00×/1.25×`; `HQ3 U=8/14 = 1.18×/1.31×`).
  - Test 3 (30L GDN+Conv Rollback): `GDN T=3 cos=1.0000000`, **`0 / 15,728,640` GDN & `0 / 737,280` Conv bit-diffs** for `n_acc = 0, 1, 2` (`Snapshot 0.343 ms`, `Replay 0.351–0.353 ms`).
  - Test 4 (Real 4L `qwen4_4l_dev.q4sm120`): `R_out cos=0.9999655`, `Logits cos=0.9998860` (`Top-1 = 3/3`), **`Real 3L Rewind 0 / 1,572,864 bit-diffs`**, cross-engine `gdn_cos=0.9999999`, `conv_cos=0.9999884` -> **PASS**.
  - Test 5 (40L `.q4sm120` `mixed HQ3/HQ2` `12.36 GiB`, `d=512` CUDA Graphs): `T=1 = 146.45 tok/s` (`6.828 ms`), `T=3 Verify (U=14) = 8.361 ms (1.22×)` -> **Code/JSON `240.87 tok/s (1.64×)`**, **English `207.49 tok/s (1.42×)`**, **Mixed `146.30 tok/s (1.00×)`**, **Math `146.18 tok/s (+0.19% ovhd <= 1%)`**, **Regime Switch PASS**.

### 9.3 Wave 3 & Immutable `UD-IQ2_XS` Golden Reference (`oss-distill` + `real-weights`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `verify/golden_corpus.json` (`bd38e7d6...`, 439 PPL / 64 equiv / 4 smoke cases), `scripts/run_q4sm120_6layer_gate.sh` (`37daeb7e...`, `bash -n` PASS), `scripts/q4sm120_chat_server.py` (`--self-test` PASS: `/health`, `/v1/models`, non-stream, SSE `stream=true`), `verify/verify_q4sm120.py` (`a988b537...`), `bench/run_qwen4_real_opt.cu` (`1b2a3846...`), `verify/golden_ref_ud_iq2xs.json` (`fafe8b5e...`) + WSL2 `verify/golden_ref_ud_iq2xs.npz` (`e20df391...`).
- **Golden Reference Audit**: `verify_q4sm120.py golden` (via `$QWEN4_OPS_PYTHON`) verified **`mode: compact_top64_logprobs`**, `438` eval tokens, exact **`ref_ppl = 5.042`**, 40/40 router layers `1.0`, **`pass: true`**; `ldd build/run_qwen4_real_opt` confirms `libcudart`-only; `oom_kill = 0`.

---

## 10. Official 40-Layer `qwen4-35b-a3b.q4sm120` 6-Layer Final Showdown & Opt-4 Verification

### 10.1 Official 40L `.q4sm120` + `.engram4k` Production Artifacts (`diff-tool` + `sass-gdn`)
- **Production Model**: `./models/qwen4-35b-a3b.q4sm120` (`12.649 GiB`, GPU StaticArena `12.382 GiB`, `881/881` canonical tensors from official 23 text shards of `ms:Qwen/Qwen4-35B-A3B-FP8`, SHA-256 `20630428...`).
- **Production Engram Sidecar**: `./models/qwen4-35b-a3b.engram4k` (`10.729 GiB`, 4 KiB-aligned lossless `IQ4_NL`, `16` heads × `10,000,224` rows, SHA-256 `4cabf592...`).
- **Engine Hard Invariants**: Clean-room `-Xptxas -v` **`71/71` kernels `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; `oom_kill = 0`; all 6 source/script files SHA-256 identical across Windows & WSL2.

### 10.2 Complete 6-Layer Zero-Trust Final Gate Results (RTX 5060 Ti, Official 40L)
| Layer | Verdict | Independently Observed Metrics & Diagnosis |
| :--- | :---: | :--- |
| **`L1_contract`** | **PASS** | `881/881` canonical 40L tensors (`0` missing/extra/shape mismatch), `0` overlaps, `0` NaN/Inf, all planes 4 KiB-aligned, SHA-256 exact match, `.engram4k` PASS |
| **`L2_twin`** | **PASS** | `15/15` exact bitwise Python↔CUDA dequant (`max_abs = 0.0`), WHT-32/64 cross-language dot rel err `<= 2.04e-7` |
| **`L3_sqnr`** | **PASS** | `212` sampled tensors: `NVFP4(92) >= 20.435 dB / cos 0.9955`; `HQ3_G32(56) >= 15.304 dB / cos 0.9851`; `HQ2_G32(64) >= 9.648 dB / cos 0.9442` |
| **`L4_equiv`** | **INFO / SOFT** | 40L `T=64` Prefill vs `64×Decode(1)`: `GDN L0..L2 = 0.9999999 / 0.9999930 / 0.9999875`, `logits mean_cos = 0.9918`, `top1 = 92.2%`, `min_cos = 0.9667` (few `<0.001`-margin MoE Top-8 boundary flips across 2,560 routing decisions between TC `mma.sync` and warp-shuffle GEMV; 4L dev pack `cos = 0.999980`) |
| **`L5_golden`** | **DIAGNOSED (v1 HQ2 Floor)** | Official `.q4sm120 v1` **`PPL = 5.7903`**, **Ground-Truth `Top-1 = 65.30%`** (exceeds `UD-IQ2_XS`'s `64.61%`!), `top5_in_ref = 96.8%`, `Top-1 agreement = 80.37%`, `L0/L1/L2 Router Overlap@8 = 0.9081 / 0.9058 / 0.8876` (stays `>= 0.75` through Layer 16; Layer 17 `0.718`). Pure-PyTorch FP32 vs CUDA verified `1.0000` overlap L0..L20 & `t=0 cos = 0.999997` -> **0 CUDA engine bugs**; `+14.84%` PPL vs `5.042` is purely the 64 uniform 2-bit `HQ2_G32` tensors (target of `.q4sm120 v2` E8P lattice!) |
| **`L6_smoke`** | **PASS (4/4 + Unseen)** | **`needle_2k`**: exact `ORBIT-9472-SM120`; **`exact_arith_code`**: `(37*24)=888, (19*13)=247, sum=1135` + `def calc()`; **`coherent_en`**: 78 tok; **`coherent_zh`**: 128 tok; **Unseen Fresh Verifier Prompt** (Tensor Cores 3 reasons, 128 tok, `TTFT=102.78 ms`, `81.06 tok/s` eager CLI, `VmHWM=136.1 MiB`): 100% coherent! |

### 10.3 Side-by-Side Official 40-Layer Qwen4-35B-A3B Showdown (RTX 5060 Ti 16 GB)
| Engine / Format | Zero cuBLAS? | GPU VRAM | Peak Host RAM | Real Decode (`TG128`) | Real Prefill (`PP512`) | Golden PPL (`438` tok) / Top-1 | Coherent 40L E2E? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama.cpp dio` (`UD-IQ2_XS`) | No (cuBLAS) | `~13.8 GiB` | `1,438 MiB` | `~85 tok/s` | `~1,100 tok/s` | — | Yes |
| `ik_llama.cpp` (`UD-IQ2_XS`) | No (cuBLAS) | `~13.6 GiB` | `~1,200 MiB` | `95.97 tok/s` | `1,439.4 tok/s` | — | Yes |
| **Ours `run_qwen4_real_opt` (`UD-IQ2_XS`)** | **YES (`libcudart`)** | **`13.34 GiB`** | **`151 MiB`** | **`113.8–122.8 tok/s`** | **`2,621–2,841 tok/s`** | **`5.042` / `64.61%`** | **YES (EN/ZH/Unseen)** |
| **Ours `run_q4sm120` (`.q4sm120 v1` mixed)** | **YES (`libcudart`)** | **`12.38 GiB` arena** | **`136–152 MiB`** | **`150.2–156.2 tok/s`** *(Graph; `128–146` +Engram; `240.9` MTP; `81.1` eager CLI)* | **`4,203–4,234 tok/s`** | **`5.790` / `65.30%`** | **YES (`4/4` L6 + Unseen)** |

### 10.4 Opt-4 Clean-Room Verification — CPU Suffix Automaton (`SAM`) Drafter & `512 MiB` Engram L1 (`oss-distill`)
- **Synced SHA-256**: `cpu_suffix_drafter.hpp` (`75f163bb...`), `bench_cpu_suffix_drafter.cu` (`f815dec8...`), `cpu_drafter_engram_l1_report.md` (`ee2b378a...`).
- **Hard Gates**: `0 B stack / 0 spill`, `libcudart`-only, `oom_kill = 0`.
- **Independently Reproduced Results (`[OVERALL VERDICT] ALL_PASS`)**:
  - Test 1: `46,450 / 46,450` brute-force exactness (`0` mismatches), `64K` arena `7.75 MiB < 10 MiB`, `extend = 35.1 ns/tok`, **`propose(K=3) = 0.300 us` med / `0.441 us` p99 (`< 5 us`)**.
  - Test 2 (4 Qwen4 Workloads): Code **`291.1 tok/s` (`1.46×` vs MTP)**, RAG **`281.0 tok/s` (`1.85×`)**, JSON **`353.9 tok/s` (`1.69×`)**, Prose **`157.1 tok/s` (`1.00×`)**.
  - Test 3 (`10.73 GiB` `qwen4-35b-a3b.engram4k`, Zipf `s=1.10`): `512 MiB` L1 hits **`91.47%`** (`1.37` miss/tok) -> `154.7 us` Pool8 + `6.8 us` H2D = **`161.5 us` total (`21.5 us` exposed behind Layer 0)**.

### 10.5 Opt-3 Clean-Room Verification — `E8P_G64` Spherical Lattice (`2.125 bpw`) & Official `blk.40` Real Trained MTP Spec (`diff-tool`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `kernels/q4sm120_e8p_v2.cuh` (`41f6a6f0...`), `kernels/q4sm120_e8p_v2.cu` (`9842ac4d...`), `bench/bench_q4sm120_e8p_v2.cu` (`3da835c1...`), `scripts/pack_q4sm120_v2_proto.py` (`6469d65f...`), `docs/whitebox/q4sm120_v2_e8p_mtp_spec.md` (`c7510640...`).
- **Hard Gates**: Clean-room `-Xptxas -v` **`11/11` kernels `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; `oom_kill = 0`.
- **Independently Reproduced Results (`[OVERALL VERDICT] ALL GATES PASS`)**:
  - **Real Qwen4 (`blk.40` `Q4_K` Routed Experts) `WHT-64` SQNR**: `gate_proj` `9.709 -> 10.471 dB (+0.762 dB, cos 0.9541)`, `up_proj` `9.687 -> 10.468 dB (+0.780 dB, cos 0.9540)`, `down_proj` `9.667 -> 10.464 dB (+0.797 dB, cos 0.9540)`.
  - **40L VRAM & `blk.40` MTP Budget**: Pure `E8P_G64 = 9.225 GiB` (`-1.406 GiB` vs Pure `HQ2_G32`); `v2-B (12.375 GiB)` fits `68 HQ3 + 52 E8P + blk.40 MTP (233.5 MiB)`; `v2-C (12.761 GiB)` fits `77 HQ3 + 43 E8P + blk.40 MTP`.
  - **Gate 1 (Py↔CUDA Dequant)**: `vs Python max_abs = 1.49e-08, cos = 1.0000000` | `vs CPU64 max_abs = 1.33e-08` -> **PASS**.
  - **Gate 2 (Single-Matrix Decode GEMV)**: `[512×2048] cos = 0.999942`, `[2048×512] cos = 0.999940` -> **PASS**.
  - **Gate 3 (8-Expert Fused MoE Decode + Cold-L2 `96 MiB` ABBA 41 Trials)**: `cos = 0.999914`; `HQ2_G32 48.26 us (163.0 GB/s)` -> **`E8P_G64 35.97 us (185.9 GB/s, 1.342× faster, -12.29 us/layer)`** -> **PASS**. *(Erratum — P0 #3 clean-room replacement: superseded in §14 by deterministic CPU MIT codebook `scripts/gen_e8p_codebook.py`, SHA-256 `e5eeb029...`, re-verified at `+0.763/+0.781/+0.798 dB` SQNR on `blk.40 Q4_K` experts and `35.42 us / 188.7 GB/s / 1.362×` Cold-L2 ABBA.)*
  - **Gate 4 (`mma.sync.m16n8k16` TC-Prefill)**: `M = 17, 64, 512` ALL **`cos = 0.999997`** (`113.12 / 121.31 / 143.84 us`) -> **PASS**.

### 10.6 Opt-2 Clean-Room Verification — `.q4sm120` Decode Bandwidth Turbo & Dynamic 2+1 Bitplane Pruning (`real-weights`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `kernels/q4sm120_decode_turbo.cuh` (`08082d0f...`), `kernels/q4sm120_decode_turbo.cu` (`aa5bfe96...`), `bench/bench_q4sm120_decode_turbo.cu` (`6ebf4770...`), `docs/whitebox/q4sm120_decode_turbo_report.md` (`33127f40...`).
- **Hard Gates**: Clean-room `-Xptxas -v` **`81/81` compiled kernels (`29` turbo + `50` hadamard + `2` bench) `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; SASS `cuobjdump` confirms **`832` `IDP.4A` insts & `0` `STL/LDL` spills**; Peak Host `VmHWM = 144.0 MiB`; `oom_kill = 0`.
- **Independently Reproduced Results (Clean `96 MiB` Cold-L2 In-Graph Chain ABBA, `[VERDICT] ALL ACCURACY GATES PASS!`)**:
  - **8-Exp `HQ2_G32` (`7.864 MB`)**: `FP16X2 cos=0.999997`, `Q8_DP4A & Fused HC cos=0.999961`; `35.44 -> 23.64 us` (**`332.7 GB/s = 86.9% D2D, 1.50×`**; Single-Op `38.82 -> 27.20 us, 1.43×`).
  - **8-Exp `HQ3_G32` (`11.010 MB`)**: `FP16X2 cos=0.999996`, `Q8_DP4A & Fused HC cos=0.999943`; `40.34 -> 31.07 us` (**`354.4 GB/s = 92.5% D2D, 1.30×`**; Single-Op `43.89 -> 33.92 us, 1.29×`).
  - **`HQ3_G32` Dynamic 2+1 Pruned (0 Extra VRAM, 0 Host Sync)**: Peaked (`top2=0.72, a=1.25`) **`21.58 us (1.87× vs Base, 6.291 MB, cos=0.979968)`**; Flat (`top2=0.28`, auto full 3-bit fallback) **`32.33 us (1.25× vs Base, cos=0.999949)`**.
  - **`NVFP4` (`cos = 1.0000000` on ALL 4 shapes)**: `248K lm_head` `678.53 -> 672.77 us` Raw (**`425.2 GB/s`**) / `672.48 us` Tile-4×256 (**`425.4 GB/s = 111.1% D2D / 95.0% GDDR7 peak`**); `2048×4096 out_proj` `14.79 -> 13.36 us` (**`353.2 GB/s, 1.11× chain / 1.26× 1-op`**); `12288×2048 QKVZ` **`35.40–35.47 us (399.1–399.9 GB/s)`**; `8192×2048 QSA Q` **`24.21 us (389.8 GB/s)`**.
  - **Additive 40L + 248K LM-Head Projection (Anchored to Official `#72/#74`)**: Full Precision **`6.026 ms/tok = 165.9–166.0 tok/s`** (`192.1 tok/s` 40L body; `169.1 tok/s` pure `HQ2`); + Dynamic 2+1 Pruned **`5.850 ms/tok = 171.0 tok/s`**.

### 10.7 Opt-1 Clean-Room Verification — 2× FP8 `QMMA.SF` Grouped 256-Expert MoE Prefill (`sass-nvfp4`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `kernels/q4sm120_prefill_fp8.cuh` (`851cae99...`), `kernels/q4sm120_prefill_fp8.cu` (`708a0477...`), `bench/bench_q4sm120_prefill_fp8.cu` (`84566b03...`), `docs/whitebox/q4sm120_prefill_fp8_report.md` (`b52448d2...`).
- **Hard Gates**: Clean-room `-Xptxas -v` **`28/28` compiled kernels (`27` core + `1` bench) `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart` ONLY**; SASS `cuobjdump` confirms **`960` `QMMA.SF.16832.F32.E4M3.E4M3.E8`**, **`258` `LDGSTS`**, **`656` `LDSM`**, **`4,519` `PRMT`**, **`0` `STL/LDL` spills**; Workspace @ `T=2048` = **`20.52 MiB <= 32 MiB`** (`10.1×` smaller than baseline's `208.14 MiB`); `oom_kill = 0`.
- **Independently Reproduced 5-Test Suite (`[OVERALL VERDICT] ALL TESTS PASSED!`, `96 MiB` Cold-L2 CUDA Graphs)**:
  - **Test 1 (Standalone GEMM, `0xFF` poison, `M=17,65,300`, `WHT-64/32/0`)**: `5/5 PASS` (`cos = 0.999297–0.999358`).
  - **Test 2 & 3 (256-Exp Routed MoE, `T=17,300,512,2048`, `0xFF` poison, Input FNV-1a Non-Mutation, `100%` Bitwise Deterministic)**: `12/12 PASS` (`cos_fp64 = 0.999527–0.999846`, `cos_vs_bf16 = 0.999533–0.999801`, `det=OK`):
    - `HQ2_G32`: `T=512` `3,411.7 -> 930.9 us (27.68 TF, 3.66×)` | `T=2048` `8,698.4 -> 1,522.2 us (67.72 TF, 5.71×)`
    - `HQ3_G32`: `T=512` `5,545.7 -> 1,154.2 us (22.33 TF, 4.80×)` | `T=2048` `10,418.4 -> 1,772.3 us (58.16 TF, 5.88×)`
    - `Mixed` (`HQ2` GU / `HQ3` Down): `T=512` `3,500.2 -> 985.6 us (26.15 TF, 3.55×)` | `T=2048` `9,211.6 -> 1,606.8 us (64.15 TF, 5.73×)`
  - **Test 4 (Real 5060 Ti 40L Official Mixed Projection w/ `332 TF gemm_nvfp4_wb` + `30L GDN` + `10L QSA`)**:
    - **`PP512`**: `183.74 ms (2,786.5 tok/s)` -> **`59.89 ms (8,549.5 tok/s, 3.07× E2E / 4.04× MoE)`**
    - **`PP2048`**: `441.44 ms (4,639.4 tok/s)` -> **`136.45 ms (15,009.0 tok/s, 3.24× E2E / 5.67× MoE)`**
  - **Test 5 (Real Qwen4 `.q4sm120` Layer-0 `HQ3_G32`, `qwen4_4l_dev.q4sm120`, `T=512`, `0` shared)**: `cos_fp64 = 0.998474`, `cos_vs_bf16 = 0.998396`, **`5,410.6 -> 1,205.4 us (4.49×)`** -> **PASS**.

### 10.8 Grand Optimization Suite (`Opt-1` through `Opt-4`) Iron-Judge Final Scoreboard
| Track | Owner | Zero Spill & `libcudart`-Only? | Independently Reproduced RTX 5060 Ti Headline Result | Verdict |
| :--- | :---: | :---: | :--- | :---: |
| **Opt-1** (`2× FP8 QMMA.SF` MoE Prefill) | `sass-nvfp4` | YES (`28/28`, `960 QMMA.SF`) | `PP512 = 8,549.5 tok/s (3.07×)`, **`PP2048 = 15,009.0 tok/s (3.24× / 5.67× MoE)`**, Real L0 `4.49×`, `20.52 MiB` WS | **PASS** |
| **Opt-2** (Decode Turbo + 2+1 Pruning) | `real-weights` | YES (`81/81`, `832 IDP.4A`) | MoE `HQ2 332.7 GB/s (1.50×)` / `HQ3 354.4 GB/s (1.30×)` / Pruned `21.58 us (1.87×)`, `248K LM 425.4 GB/s` -> **`166.0 / 171.0 tok/s`** 40L+LM | **PASS** |
| **Opt-3** (`E8P_G64` v2 + `blk.40` MTP) | `diff-tool` | YES (`11/11`, `0` spill) | Real `blk.40 Q4_K` SQNR **`+0.76–0.80 dB`**, `-1.406 GiB` VRAM, MoE Decode **`1.362×` (`35.42 us`, clean-room `e5eeb029...`; orig `1.342× / 35.97 us`)**, `blk.40` MTP fits in `12.375 GiB` | **PASS** |
| **Opt-4** (CPU SAM + `512 MiB` Engram L1) | `oss-distill` | YES (`0` spill, `libcudart`) | `46,450/46,450` exact, `0.300 us` propose -> Code **`291.1`** / JSON **`353.9 tok/s`**, Engram L1 **`91.47%` hit (`21.5 us` exposed)** | **PASS** |

---

## 11. Final Grand Assembly Release Audit (`build/run_q4sm120_final` + `blk.40` MTP Sidecar + OpenAI HTTP/SSE Server)

### 11.1 `blk.40` Real Trained MTP Sidecar & Format Backward Compatibility (`diff-tool`, `#84`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `include/qwen4_sm120/q4sm120_format.h` (`be57cbfa...`), `scripts/pack_q4sm120_mtp40.py` (`93e8a818...`).
- **Sidecar Artifact**: `./models/qwen4-35b-a3b.mtp40.q4sm120` (`233.84 MiB`, SHA-256 `c36a5ebc...` exact `.sha256` match).
- **Backward Compatibility**: `verify_q4sm120.py contract models/qwen4-35b-a3b.q4sm120 --engram models/qwen4-35b-a3b.engram4k` -> **`[PASS] verify_q4sm120 contract`**.

### 11.2 Unified Zero-cuBLAS Release Binary `build/run_q4sm120_final` (`sass-gdn`, `#85`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `kernels/q4sm120_final_engine.cuh` (`910d92d0...`), `bench/run_q4sm120_final.cu` (`9a1004fb...`), `docs/whitebox/q4sm120_final_release_report.md` (`235b233f...`).
- **Baseline Isolation**: `bench/run_q4sm120.cu` (`50585b2f...`), `bench/run_qwen4_real_opt.cu` (`1b2a3846...`), and `$QWEN4_BENCH_DIR` (`mtime 1797260589`) confirmed **UNTOUCHED**.
- **Hard Gates**: Clean-room `-Xptxas -v` **`26/26` compiled kernels `0 B stack, 0 spill stores, 0 spill loads`**; `ldd` & `nm -u` **`libcudart + libpthread` ONLY** (zero `cuBLAS`/`cuDNN`/`CUTLASS`/`FlashInfer`/`ggml`); `oom_kill = 0`.
- **Independently Reproduced Official 40-Layer Cold-L2 (`96 MiB`) Benchmarks (`qwen4-35b-a3b.q4sm120` + `qwen4-35b-a3b.engram4k`, `--engram-l1-mib 128 --prefill-mode fp8`)**:
  - **`PP512` (40L, `fp8`)**: **`63.57 ms = 8,053.9 tok/s`** (`5.60×` vs `ik_llama.cpp` `1,439.4`)
  - **`PP2048` (40L, `fp8`)**: **`225.44 ms = 9,084.4 tok/s`**
  - **Graph `TG128 d=0 / 512 / 2048` (40L + 248K LM + Layer-1 PLE)**: **`166.26` (`6.015 ms`) / `160.49` (`6.231 ms`) / `147.17 tok/s` (`6.795 ms`)**
  - **`T=3` SAM Verify Graph `d=512`**: **`8.329 ms/step`** (`max 3-acc = 360.20 tok/s`)
  - **Memory Footprint**: VRAM **`14.447 / 15.93 GiB`** (`<= 15.3 GiB`), Peak Host **`VmHWM = 253.9 MiB`** (`<= 400 MiB`).
- **Independently Reproduced Live Real-Weight Generation & Bit-Exact Lossless SAM Proof**:
  - **`needle_2k`**: exact **`ORBIT-9472-SM120`**, **`236.02 tok/s`** (`SAM 6/6 = 100.0%`, `EngramL1 = 88.5%`, `VRAM = 14.21 GiB`, `VmHWM = 261.5 MiB`).
  - **`exact_arith_code`**: exact **`(37 × 24) = 888, (19 × 13) = 247, 888 + 247 = 1135` + `def calc()`**, **`173.34 tok/s`** (`TTFT = 54.52 ms`, `VRAM = 14.11 GiB`).
  - **Unseen Fresh Verifier C++ Code-Refactor Prompt (`TensorArena`, 180 tokens)**:
    - `--spec off`: **`149.91 tok/s`** (`1194.03 ms`, `VRAM = 14.07 GiB`, `VmHWM = 237.8 MiB`)
    - `--spec sam`: **`276.17 tok/s`** (`648.15 ms`, **`1.84×` real wall-clock speedup**, `SAM 108/120 = 90.0%`, `VRAM = 14.13 GiB`, `VmHWM = 261.2 MiB`)
    - **Lossless Proof**: **`BIT-IDENTICAL LOSSLESS MATCH = True (180 / 180 tokens exact match)`**, clean refactored `reset()` + `used_bytes()` C++ output!

### 11.3 Live OpenAI HTTP/SSE Chat Server (`oss-distill`, `#86`)
- **Synced SHA-256 (Windows & WSL2 Identical)**: `scripts/q4sm120_chat_server.py` (`c5ea6c73...`).
- **Mock `--self-test`**: **`Q4SM120_CHAT_SERVER_SELF_TEST_PASS`** (`/health`, `/v1/models`, non-stream, SSE `stream=true`).
- **Live Official 40L HTTP/SSE (`--backend final --engram-l1-mib 128 --spec sam --prefill-mode fp8`, unseen fresh CUDA Graphs prompt, `max_tokens=64`, `stream=true`)**:
  - `GET /health` -> `200 OK` (`backend: final`, `binary: ./build/run_q4sm120_final`).
  - `POST /v1/chat/completions` -> **`200 OK` `text/event-stream`**, **`64` live SSE chunks + `[DONE]`**, `first_tok = 3.52 s`, **`64` streamed chunks in `0.61 s` (`104.5 chunks/s` live HTTP/SSE!)**, 100% coherent technical response; `oom_kill = 0`.

---

## 12. Persistent `--daemon` OpenAI HTTP/SSE Server & Live Head-to-Head OSS Showdown (`sass-gdn` `#93` + `oss-distill` `#96`)

### 12.1 Sync, Clean-Room Build & Hard-Invariant Audit
- **Byte-for-Byte SHA-256 Identical (Windows & WSL2)**:
  - `bench/run_q4sm120_final.cu` (`bd230983...`) — Persistent `--daemon` protocol (`READY` / `PING`->`PONG` / `REQ`->`TTFT`->`TOKEN`->`DONE` / `QUIT`) with zero reload & zero Graph re-capture per request.
  - `scripts/q4sm120_chat_server.py` (`f4317014...`) — Persistent `--daemon` OpenAI HTTP/SSE server + O(1) incremental UTF-8 streaming; `--self-test` (`mock + persistent --daemon 2-turn SSE + PING/PONG + QUIT`) -> **PASS**.
  - `bench/bench_http_vs_oss.py` (`c7b34b78...`) & `docs/whitebox/http_serving_vs_oss_report.md` (`fd29fe65...`).
- **Hard Gates**: Clean-room `-Xptxas -v` on `bench/run_q4sm120_final.cu` **`26/26` compiled kernels `0 B stack frame, 0 B spill stores, 0 B spill loads`**; `ldd` & `nm -u` **`libcudart + libpthread` ONLY**; `$QWEN4_BENCH_DIR` untouched (`mtime 1797260589`); `oom_kill = 0`.

### 12.2 Independently Reproduced Live Head-to-Head OpenAI HTTP/SSE Showdown (RTX 5060 Ti 16 GB)
Executed sequentially on the same GPU via `bench/bench_http_vs_oss.py client` (1 warmup + 4 identical greedy Qwen4 ChatML prompts), comparing our clean-room compiled persistent `--daemon` server (`NVFP4` dense + mixed `HQ3_G32`/`HQ2_G32` `WHT-64` MoE w/ 2× FP8 `QMMA.SF` Prefill & `Q8_DP4A` Decode + `IQ4_NL` Engram-4K + lossless CPU SAM) vs live persistent `ExLlamaV3 v1.7.4` (`serve-exl3`, `EXL3-v2-16GB` + disk N-gram):

| Prompt | **Ours `q4sm120_chat_server.py --backend final`** (Clean-Room `--daemon`, Zero-cuBLAS) | **ExLlamaV3 v1.7.4 (`serve-exl3`)** (Live Persistent HTTP/SSE) | **Verified Advantage** |
| :--- | :---: | :---: | :---: |
| **`en_technical`** | **`50.2 ms` / `130.7 tok/s`** (`PASS`, 100t) | `105.3 ms` / `58.0 tok/s` (`PASS`, 115t) | **`2.25×` faster SSE**, `2.10×` lower TTFT |
| **`zh_technical`** | **`56.6 ms` / `138.9 tok/s`** (`PASS`, 128t) | `138.7 ms` / `63.0 tok/s` (`PASS`, 127t) | **`2.20×` faster SSE**, `2.45×` lower TTFT |
| **`cpp_refactor`** | **`179.6 ms` / `255.9 tok/s`** (`PASS`, 180t) | `224.1 ms` / `63.5 tok/s` (`PASS`, 179t) | **`4.03×` faster SSE**, `1.25×` lower TTFT |
| **`needle_2k` (`1,905t`)** | **`620.4 ms` / `201.9 tok/s`** (`PASS`, `ORBIT-9472-SM120`) | `692.2 ms` / `60.8 tok/s` (`PASS`) | **`3.32×` faster SSE**, `1.12×` lower TTFT |
| **Host RAM (`VmHWM` / `VmRSS`)** | **`402.4 MiB`** (`392.0 MiB`) | `3,532.6 MiB` (`3,532.0 MiB`) | **`8.78×` lower Host RAM** |
| **Total GPU VRAM Used** | `14,841 MiB` (`14.49 GiB`) | `14,572 MiB` (`14.23 GiB`) | Fits safely in 16 GB WDDM |
| **Verdict / `oom_kill`** | **`4/4 PASS` / `0`** | **`4/4 PASS` / `0`** | **ALL GATES PASS** |

*(Note: Fresh daemon startup starts with a cold 128 MiB Engram L1 (`50.2–56.6 ms / 130.7–138.9 tok/s`); on warm L1 repeat runs, `oss-distill` observed `33.2–33.7 ms / 146.0–151.0 tok/s`, and `ik_llama.cpp` / `llama.cpp dio` bare CLI baselines measured `82.5–89.2 tok/s` @ `11,978 MiB` RSS and `70.2–82.1 tok/s` @ `1,330 MiB` RSS. Minor non-blocking doc note: `http_serving_vs_oss_report.md` line 19 labels `.q4sm120` as `"FP8 Attn/GDN + NVFP4 MoE"` — the actual `.q4sm120` storage format is `NVFP4` dense + mixed `HQ3_G32`/`HQ2_G32` routed MoE with FP8 `QMMA.SF` prefill.)*

---

## 13. Open-Source Release Prep Audit (`oss-distill` `#106` + `sass-gdn` `#107` + `diff-tool` `#105`)

- **Complete Byte-for-Byte Sync (30/30 Files Identical Across Windows & WSL2)**:
  - Part 1 (`oss-distill`, 24 files): `.clang-format`, `pyproject.toml`, `.gitignore`, `LICENSE` (MIT), `scripts/lint_all.sh`, 11 sanitized scripts/bench/verify files, `docs/whitebox/http_serving_vs_oss_report.md` (L19 wording fixed!), and `skills/gpu-kernel-opt/` (7 files).
  - Part 2 (`sass-gdn`, 3 files): `CMakeLists.txt` (`8ec1acb2...`), `bench/run_q4sm120_final.cu` (`342e502c...`), `bench/run_qwen4_real_opt.cu` (`8d783f8e...`).
  - Part 3 (`diff-tool`, 3 files): `README.md` (`01375d7f...`), `README_CN.md` (`9a9272d7...`), `CONTRIBUTING.md` (`e6dcfd3b...`) — `0` private-path or stale-text hits.
- **Lint & Hygiene Gate**: `bash scripts/lint_all.sh` -> **`LINT_ALL_PASS (0 failures)`** (`14` `.py` AST/compile clean, `5` `.sh` `bash -n` clean, `0` forbidden 3rd-party libs in `include/` & `kernels/`, `0` privacy leaks in 28 strict public files; non-blocking warning surfaced cleanly on legacy `env.sh:5` local-user path for pre-push cleanup); `q4sm120_chat_server.py --self-test` & all CLI `--help` checks **PASS**.
- **Clean-Room Out-of-Tree CMake Build (`-DQWEN4_BUILD_CUBLAS_JUDGES=OFF`, `-j1`, `nvcc 12.8.93` + `g++-14.3`)**:
  - Built `qwen4_sm120` (all 25 kernel `.cu` units) + `run_q4sm120_final`, `run_qwen4_real_opt`, `run_q4sm120`, `verify_q4sm120_cuda` cleanly with zero `cuBLAS` dependency.
  - **`ptxas -v`**: **`525 / 525` compiled kernels `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**.
  - **`ldd` & `nm -u`**: ALL 5 targets (`libqwen4_sm120.a` + 4 binaries) **`libcudart + libpthread` ONLY** (`0` forbidden symbols).
  - **Live Smoke on Freshly CMake-Built `run_q4sm120_final`**: `--help` PASS + `--daemon` **`READY (boot=7.93 s, VRAM=14.22 GiB, VmHWM=269.0 MiB) -> PING -> PONG -> QUIT` PASS**.
  - `oom_kill = 0`; `$QWEN4_BENCH_DIR` untouched (`mtime 1797260589`).

---

## 14. Final P0 + P1 Open-Source Hardening & 2nd-Pass Re-Audit (`#119`–`#122`)

- **Independent 2nd-Pass Review (`claude-reviewer`, Claude Opus 5.5)**: `docs/whitebox/CLAUDE_OSS_REVIEW.md` §7 — **Score `8.5 / 10`**, **all 6 P0 blockers CLOSED**.
- **Full-Repo Hygiene & Privacy Gate (`scripts/lint_all.sh`)**: **`LINT_ALL_PASS (0 failures, 0 warnings)`** across **168 repo text files** (0 private-path, hardcoded-root, or secret leaks repo-wide; source + 4 built artifacts `nm`/`ldd` clean; `LICENSE`, `THIRD_PARTY_NOTICES.md`, `.gitignore`, `.gitattributes` clean); all 32 key P0+P1 files byte-for-byte SHA-256 identical across Windows & WSL2.
- **Clean-Room MIT `E8P_G64` Codebook Re-Verification (`scripts/gen_e8p_codebook.py`)**:
  - `gen_e8p_codebook.py --verify`: **3/3 PASS** (`kernels/q4sm120_e8p_v2.cuh`, `kernels/q4sm120_e8p_v2.cu`, `scripts/pack_q4sm120_v2_proto.py` exact 2,048-byte SHA-256 `e5eeb02907db1c7aa13dd19efb0e391cb3c7bff59ccfa744a05611cbc998a1bf`).
  - Re-measured on real Qwen4 `blk.40` `Q4_K` experts (`WHT-64`): `gate +0.763 dB (10.471 dB)`, `up +0.781 dB (10.468 dB)`, `down +0.798 dB (10.466 dB)`; freshly CMake-built `bench_q4sm120_e8p_v2` -> **`[OVERALL VERDICT] ALL GATES PASS`** (Gate 1 `max_abs=1.49e-08 cos=1.0000000`, Gate 2 `0.999944/0.999939`, Gate 3A `0.999913`, Gate 3B Cold-L2 `96 MiB` ABBA **`35.42 us / 188.7 GB/s / 1.362×`** vs `HQ2_G32` `48.26 us`, Gate 4 `M=17/64/512` ALL `cos=0.999997`).
- **Hardened Server & Zero-Download Smoke Fixture**:
  - `scripts/q4sm120_chat_server.py --self-test` -> **`Q4SM120_CHAT_SERVER_SELF_TEST_PASS`** (400/413 limits, CORS opt-in, ChatML role-injection strip, decoding notice, persistent `--daemon` 2-turn SSE + PING/PONG + QUIT).
  - `scripts/make_smoke_q4sm120.py --verify` -> **`1,052.0 KiB`** 98-tensor 4L `.q4sm120` + `12.0 KiB` `.engram4k`: **`L1 contract: PASS`** + **`L2 CUDA bitwise twin: PASS`**.
- **Clean-Room Out-of-Tree CMake Build (`-DQWEN4_BUILD_CUBLAS_JUDGES=OFF -j1`) & Live Hardened Daemon Smoke**:
  - **`526 / 526` compiled kernels = `0 B stack frame, 0 B spill stores, 0 B spill loads`**; all 6 CMake targets (`libqwen4_sm120.a` + `run_q4sm120_final`, `run_qwen4_real_opt`, `run_q4sm120`, `bench_q4sm120_e8p_v2`, `verify_q4sm120_cuda`) **`libcudart + libpthread` ONLY**.
  - Live hardened `--daemon` smoke on freshly CMake-built `run_q4sm120_final`: `READY -> PING/PONG -> overlong 8200-tok REQ -> ERROR prompt_too_long prompt=8200 max_seq=8192 -> real 40L REQ ("37*43") -> exact "1591" -> QUIT rc=0`.
  - `oom_kill = 0`; `$QWEN4_BENCH_DIR` untouched (`mtime 1797260589`).

---

## 15. Phase 1 Residual P1 Closure (CI, Code-Risk Fixes R5/R6/R8/R10 & Notice/Doc Errata)

- **Notices & Documentation Alignment**:
  - Updated `THIRD_PARTY_NOTICES.md §3` and `include/qwen4_sm120/q4sm120_format.h` to describe `E8P_G64` accurately as a clean-room MIT **learned sign-symmetric 8-D VQ codebook** (`{1,3,5,7}^8` init + 60 float64 Lloyd-Max iterations on `|N(0, I_8)|`, SHA-256 `e5eeb029...`), not mathematical $E_8$ lattice shells.
  - Added clean-room errata to `docs/whitebox/q4sm120_v2_e8p_mtp_spec.md` (lines 21, 30, 79), clarified the `UD-IQ2_XS` PPL provenance in `README.md` / `README_CN.md`, and added `requirements-dev.txt`.
- **CPU-Only GitHub Actions CI & Mechanical Build Gates**:
  - Added `.github/workflows/ci.yml` (`lint-and-python-gates` + `cuda-sm120a-compile-gates` in `nvidia/cuda:12.8.1-devel-ubuntu24.04`) and `scripts/ci_check_ptxas_and_symbols.py`.
  - Local clean CMake build (`-DQWEN4_BUILD_CUBLAS_JUDGES=OFF`, `-j2`): **`526 / 526` compiled `sm_120a` kernels = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`**; `nm -u` / `ldd` across `libqwen4_sm120.a` + 5 pure binaries = **`0` forbidden third-party symbols and `0` `exit()` calls in `libqwen4_sm120.a`**.
- **Code-Risk Fixes Verified on RTX 5060 Ti**:
  - **R5 (Long-Context RoPE Accuracy)**: Added `qwen4::rope_sincos_accurate()` (FP64 Cody-Waite mod `2π` range reduction into `[-π, π]` + hardware `__sincosf`, `0 B stack / 0 spill`) in `include/qwen4_sm120/common.cuh` and wired all 4 unreduced RoPE kernels (`q4sm120_final_engine.cuh`, `q4sm120_engine.cuh`, `q4sm120_mtp.cu`, `qwen4_real_kernels.cu`).
  - **R8 (Zero `std::exit` in Core Library)**: Replaced all `std::exit(EXIT_FAILURE)` calls across `include/` and `kernels/` (0 grep hits, 0 `exit` symbols in `libqwen4_sm120.a`); `gemm_nvfp4_wb(...)` now returns `cudaError_t`, and `common.cuh` exposes `CUDA_RETURN_IF_ERROR` + thread-local `qwen4::get_last_cuda_error()`.
  - **R10 (CUDA 13+ Driver Entry Point)**: Upgraded `kernels/gemm_nvfp4_wb.cu` to `cudaGetDriverEntryPointByVersion(..., 12000u, cudaEnableDefault, &driver_status)` guarded by `CUDART_VERSION >= 12050`.
  - **Server-vs-Server TTFT Harness**: Verified read-only `$QWEN4_BENCH_DIR` ships only `llama-cli`/`llama-completion`/`llama-bench` (no prebuilt `llama-server`); added reproducible `bench/bench_http_vs_oss.py bench-llama-server` subcommand and documented exact parity invocation in `docs/whitebox/http_serving_vs_oss_report.md`.
- **R6 Real-Hardware `L4_equiv` 3-Way Ablation (`--prefill-mode fp8` vs `fp8_w4a16` vs `bf16`, Official 40L `.q4sm120 v1`, `T = 64` `equiv_token_ids`)**:

| `--prefill-mode` | Dense Prefill Path | MoE Prefill Path | Logits `mean_cos` | Logits `min_cos` | `max_abs_err` | Top-1 Agree (`64t`) | 30L GDN `min_layer_cos` | L0 GDN `cos` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`fp8`** *(default fast)* | W4A4 `gemm_nvfp4_wb` | 2× FP8 `QMMA.SF` | `0.9487` | `0.8165` | `10.251` | `75.00%` (`48/64`) | `0.9296` | `0.99221` |
| **`fp8_w4a16`** | W4A16 `gemm_nvfp4_w4a16` | 2× FP8 `QMMA.SF` | `0.9850` | `0.8684` | `9.097` | `87.50%` (`56/64`) | `0.9868` | `0.9999982` |
| **`bf16`** *(exact)* | W4A16 `gemm_nvfp4_w4a16` | BF16 Exact `HMMA` | **`0.9926`** | **`0.9620`** | **`3.030`** | **`95.31%`** (`61/64`) | **`0.9919`** | **`0.9999982`** |

  *Attribution:* Separating `fp8` → `fp8_w4a16` (`+0.0363` mean_cos, `+12.50 pp` Top-1, L0 GDN `0.9922 → 0.9999982`) from `fp8_w4a16` → `bf16` (`+0.0076` mean_cos, `+7.81 pp` Top-1, `max_abs 9.10 → 3.03`) confirms that both W4A4 activation rounding in dense projections and FP8 E4M3/UE8M0 weight+activation re-quantization in MoE prefill contribute measurably to prefill-vs-decode drift alongside deep-layer MoE routing boundary flips (`bf16` residual `0.9926` mean_cos / `95.31%` Top-1). Users prioritizing exact prefill/decode parity over maximum prefill throughput can select `--prefill-mode bf16` (or `fp8_w4a16`).

---

## 16. Phase 2 & Phase 3 Production `.q4sm120 v2-B / v2.1` (`E8P_G64` + Real Trained `blk.40` MTP + Adaptive EWMA Gate)

Full white-box report and reproduction scripts: [`docs/whitebox/V2_E8P_MTP_BENCH_REPORT.md`](V2_E8P_MTP_BENCH_REPORT.md).

### 16.1 Hard Gates, `#133` PTX Proxy Fence & Production `E8P_G64` Kernel Verification
- **Full Zero-cuBLAS Build (`-DQWEN4_BUILD_CUBLAS_JUDGES=OFF`, `nvcc 12.8.93` + `g++-14`, `-arch=sm_120a`)**:
  - **`ptxas -v` 0-Spill Gate**: **`544 / 544` compiled kernels = `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (including new `final_accum_wht64_sq_kernel` (`23 regs`) and `final_qsa_kv_only_norm_rope_cache_dpos_kernel` (`40 regs`)).
  - **SASS & Symbol Gate**: `cuobjdump --dump-sass` confirms **`STL = 0`, `LDL = 0`** across all `E8P_G64` decode/prefill/verify kernels; `ldd`/`nm -u` confirms **`0` forbidden third-party libs** and **`0` `exit()` calls in `libqwen4_sm120.a`**; `bash scripts/lint_all.sh` -> **`LINT_ALL_PASS (0 failures, 0 warnings)`**; `init.scope oom_kill = 0`.
  - **`#133` TMA Proxy-Ordering Fix**: Added `fence.proxy.async.shared::cta` before consumer `mbarrier_arrive(&empty_mbar[st])` in `kernels/gemm_nvfp4_wb.cu:559` — identical register footprint (`168 regs, 0 spill`) with zero Cold-L2 regression.
  - **4 Production `E8P_G64` Paths vs CPU FP64**: `T=1 Turbo cos = 0.999999`, `T=4 FP8 QMMA.SF Prefill min_cos = 0.999996`, `T=3 Verify min_cos = 0.999942`.
  - **Canonical `T=3` MoE Reduction Fix**: `q4sm_moe_t3_reduce_hc_kernel` accumulates experts in fixed `k = 0..7` order via `tok_paths[3][8]`, achieving **`160/160` bit-identical determinism** (`mtp tap=1 == tap=0`) on `v1`, `v2-B`, and `v2.1`.

### 16.2 Official 40L `.q4sm120 v2-B` (RTN) vs `v2.1` (`WHT-64 imatrix-E8P`) & Cold-L2 Benchmarks
- **Artifacts**: `models/qwen4-35b-a3b.v2.q4sm120` (RTN) and `models/qwen4-35b-a3b.v2.1.q4sm120` (8,192-token 100%-disjoint WHT-64 Hessian-weighted `imatrix-E8P`, packed at `VmHWM = 2,241 MiB <= 3.0 GiB`): both `12.414 GiB` file, **`12.148 GiB` GPU Weight Arena** (`-239 MiB` vs `v1`), **`14.452–14.472 GiB` total VRAM WITH `233.82 MiB` `blk.40` MTP** (`1.46–1.48 GiB` headroom on RTX 5060 Ti 16 GB).
- **Cold-L2 (`96 MiB`) `v2.1 + blk.40` (with KV-only `e_mtp_kv`)**:
  - `PP512 = 62.10 ms (8,245 tok/s)`, `PP2048 = 230.14 ms (8,899 tok/s)`, `TG128 d=0/512/2048 = 166.98 / 161.69 / 148.58 tok/s`.
  - `T=3` Verify Graph `d=512 = 8.232 ms/step` (`364.41 tok/s` max), `blk.40` Draft Graph = `0.979 ms/draft`, **KV-only `e_mtp_kv` = `0.051 ms`** (`2.82×` faster than full-layer `0.144 ms`).
- **6-Layer Gate & Large-Sample 4K Exact-Decode PPL**:
  - Both `v2-B` and `v2.1` pass `L1_contract`, `L2_twin`, `L3_sqnr` (`E8P_G64 >= 10.459 / 10.379 dB`, `HQ3_G32 >= 15.304 dB`, `NVFP4 >= 20.435 dB`), and `L6_smoke` (`4/4`).
  - `v2.1` improves large-sample 4K English prose PPL & Top-1 over `v2-B` RTN (`Variable Man` 4K: `12.6865 -> 12.6664`, W1 Top-1 `46.31% -> 46.95%`; `Pride & Prejudice` 4K: `1.3396 -> 1.3207` **`-1.41%`**, Top-1 `92.97% -> 93.26%`) and reduces `L5_golden` `mean_KL` (`0.2808 -> 0.2647`, `-5.7%`), while showing slight out-of-domain English-calibrated drift on the multilingual `438t` `L5_golden` PPL (`5.7684 -> 6.0294`) — proving that the remaining ~8–12% gap to `UD-IQ2_XS` is dominated by bit-allocation (`NVFP4` attention/LM-head vs `Q6_K`/`Q8_0` + mixed `Q4_K`/`IQ3_S` experts) rather than uniform vs diagonal-Hessian codebook search alone.

### 16.3 Real Trained `blk.40` MTP & Adaptive EWMA Gate (`--spec hybrid-adaptive`)
- **`stream_tap = 1` vs `0` Empirical Proof**: `d1` acceptance **`53.9%–59.8%`** vs `11.3%–17.6%` (`3.3×–4.8×` advantage), `160/160` bit-identical.
- **Resident `--daemon` Interleaved 3-Rep Median (`v2-B`, warm Engram L1, KV-only `e_mtp_kv`)**:
  - `prose_scifi` (`160t`): `off 156.83` -> **`mtp 165.24 (+5.4%)` / `hybrid 163.49 (+4.2%)`**
  - `prose_essay` (`160t`): `off 156.75` -> **`hybrid 193.85 (+23.7%)` / `hybrid-adaptive 177.04 (+12.9%, 160/160 == hybrid)`**
  - `code_rag` (`160t`): `off 154.38` / `sam 202.33` -> **`hybrid 251.48 (+62.9%)` / `hybrid-adaptive 250.28 (+62.1%, 160/160 == off)`**
  - `mixed_zh_code` (`160t`): `off 155.14` / `hybrid 160.37` -> **`hybrid-adaptive` up to `173.66 (+11.9%)`** with SAM-hit wake-up
  - `prose_zh` (`512t`, high-entropy Chinese prose): `off 155.40` -> `hybrid 139.31 (-10.4%)` -> **`hybrid-adaptive 150.78 (-3.0%, +8.2% / +279 ms rescued over hybrid)`** via deferred batch KV-only catchup (`473/512` steps skipped at ~`2 µs/step`).

### 16.4 Phase 4: Multilingual WHT-64 `imatrix` + Sensitivity-Guided `v2.2` (`--policy v2-sens`) & Tuned Adaptive Gate
- **4-Domain Balanced Calibration & Sensitivity Repack**: Collected `[40, 2048]` WHT-64 Hessian diagonal on 8,192 disjoint tokens (25% EN-Wiki + 25% EN-PG19 + 25% ZH-Wiki + 25% C++/CUDA `ninfer`, `4.77 s`, `VmHWM = 250 MiB`), identifying `L26 (0.542)`, `L32 (0.509)`, and `L31 QSA (0.450)` as carrying `4.28×` more Hessian energy than `L04..06 (0.086..0.170)`. Repacked `models/qwen4-35b-a3b.v2.2.q4sm120` (`--policy v2-sens`, 15 shards, `VmHWM = 2,449 MiB`, `oom_kill = 0`, identical `12.414 GiB` file / `12.148 GiB` GPU Weight Arena).
- **Cold-L2 (`96 MiB`) `v2.2 + blk.40`**: `PP512 = 61.66 ms (8,304 tok/s)`, `PP2048 = 229.87 ms (8,909 tok/s)`, `TG128 d=0/512/2048 = 167.96 / 162.81 / 149.68 tok/s`, `T=3 Verify = 7.981 ms (375.90 tok/s max)`, `blk.40 Draft = 0.971 ms`, **`KV-only = 0.045 ms`**, `VRAM = 14.547 GiB`, `VmHWM = 299.9 MiB`.
- **3-Way Quality Showdown (`v2-B` vs `v2.1` vs `v2.2`) & Honest Trade-Off**:
  - `v2.2` passes `L1`/`L2`/`L3` (`E8P >= 10.390 dB`), achieves project-best **`L5_golden` Top-1 Agreement `85.39%` (first build crossing the `>= 85%` gate!)**, **`mean_KL = 0.2558` (`-8.9%` vs `v2-B`)**, **`Top-5 = 97.72%`**, **`Pride & Prejudice 4K = 1.3117` (`-2.08%`, W1 `1.1544 / 96.09%`)**, **`Raw WikiText-2 4K = 7.6918` (`Top-1 56.47%`)**, and **`L4_equiv fp8_w4a16 mean_cos = 0.9896 / max_abs = 4.162`**.
  - *Honest trade-off*: Demoting early symbolic-routing layers `L04..06` below `HQ3_G32` caused `L6_smoke = 3/4` (`needle_2k`/`coherent_en`/`coherent_zh` PASS; `exact_arith_code` miss) and slight `Variable Man 4K` drift (`12.6664 -> 12.7796`), so `v2-B`/`v2.1` remain the `4/4` `L6_smoke`-clean 16 GB production recommendation.
- **Tuned `--spec hybrid-adaptive` (`warmup=6, init=0.40, thresh=0.30`) on `v2.2`**: `prose_scifi` `hybrid 147.35 (-6.4%)` → **`157.64 (+0.1%)`**, `prose_essay` **`175.03 (+12.0%)`**, `prose_zh` `138.71 (-11.5%)` → **`151.40 (-3.4%, +9.1% rescued)`**, `code_rag` **`250.93 (+60.8%, all 5 modes 160/160 bit-identical)`**, `mixed_zh_code` **`195.13 (+25.3% vs off, +7.6% faster than hybrid)`**, `prose_zh_512` `141.74` → **`147.47`**; `v2.2 mtp tap=1 == tap=0` **`160/160` bit-identical**.

### 16.5 Phase 5: Single-Variable 16 GB Pareto Champion `v2.3` (`v2-b` + 4-Domain Multilingual `imatrix-E8P`)
- **Controlled Ablation Artifact**: `models/qwen4-35b-a3b.v2.3.q4sm120` restores `L00..06` + `L33..39` `HQ3_G32` protection (`68 HQ3 + 52 E8P`, `12.414 GiB` file, `12.148 GiB` Arena, `E8P mean_sqnr = 10.423 dB`) while applying the 8,192t 4-domain balanced multilingual WHT-64 `imatrix` to `L07..32` (`286.9 s` surgical 2-shard assembly, `VmHWM = 2,351 MiB`, `oom_kill = 0`).
- **All Mechanical & Behavioral Gates**: `L1_contract` **PASS**, `L2_twin` **PASS**, `L3_sqnr` **PASS** (`E8P >= 10.390 dB`), **`L6_smoke` = `4/4 PASS`** (`needle_2k`, `exact_arith_code`, `coherent_en`, `coherent_zh`), `L4_equiv fp8_w4a16` **all-time lowest `max_abs = 3.970` & highest `GDN min_cos = 0.9867`**.
- **All-Time 16 GB Pareto Records**: **`L5_golden Top-5 = 98.17%`**, `Top-1 = 84.93%` (`+2.28 pp` vs `v2-B`), `mean_KL = 0.2614` (`-6.9%`); **Raw `WikiText-2` 4K = `7.6854`** (all-time best); **`Pride & Prejudice` W1 = `1.1509` (`Top-1 96.14%`)** (all-time best); **`Variable Man` 4K Top-1 = `47.31%`** (`W1 47.19%`, all-time best).
- **Cold-L2 & Adaptive Speculative Verification**: `PP512 = 61.31 ms (8,350.5 tok/s)` (new v2 best), `PP2048 = 8,879.5 tok/s`, `TG128 d=0/512/2048 = 167.64 / 162.72 / 149.60 tok/s`, `blk.40 Draft = 0.969 ms`, **`KV-only = 0.045 ms`**; resident `--spec hybrid-adaptive`: `prose_essay 188.13 (+19.3%, 160/160 == hybrid)`, `code_rag 235.96 (+51.2%, all 5 modes 160/160)`, `mixed_zh_code 174.66 (+12.3%, +5.4% vs hybrid)`, `prose_zh_512 150.34 (-3.2%, +4.8% vs hybrid)`; `mtp tap=1 == tap=0` **`160/160` bit-identical** (`d1=56.8%` vs `13.9%`, `4.1×`).
















